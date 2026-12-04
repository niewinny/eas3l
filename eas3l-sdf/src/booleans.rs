// Boolean operations for SDF evaluation.
// Ported from Python/NumPy (convert/sdf_eval/booleans.py, deleted in e52b0ee)

use crate::math_helpers::{clamp, smax, smin};
use eas3l_schema::booleans::{
    BOOL_OP_INTERSECT, BOOL_OP_SMOOTH_INTERSECT, BOOL_OP_SMOOTH_SUBTRACT, BOOL_OP_SMOOTH_UNION,
    BOOL_OP_SUBTRACT, BOOL_OP_UNION, HARD_BLEND_FLOOR_F64,
};

// ---------------------------------------------------------------------------
// Hard boolean operations
// ---------------------------------------------------------------------------

/// Hard union: min(d1, d2).
#[inline]
pub fn op_union(d1: f64, d2: f64) -> f64 {
    d1.min(d2)
}

/// Hard subtraction: max(d1, -d2).
#[inline]
pub fn op_subtract(d1: f64, d2: f64) -> f64 {
    d1.max(-d2)
}

/// Hard intersection: max(d1, d2).
#[inline]
pub fn op_intersect(d1: f64, d2: f64) -> f64 {
    d1.max(d2)
}

// ---------------------------------------------------------------------------
// Smooth (L2) boolean operations — quadratic polynomial
// ---------------------------------------------------------------------------

/// Smooth union (L2 norm - quadratic polynomial fillet).
#[inline]
pub fn op_smooth_union(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    d1.min(d2) - h * h * k * 0.25
}

/// Symmetric N-way smooth union (L2 norm — quadratic polynomial fillet).
///
/// The array neighbour merge. It is the quadratic-regularised minimum
///
/// ```text
///   f(v) = min over weights w on the simplex of  w·v + (k/2)·|w|²  −  k/2
/// ```
///
/// whose minimiser is the Euclidean projection of `−v/k` onto the simplex:
/// `w_i = max(τ − v_i, 0) / k`, with the threshold `τ` set so the weights sum
/// to one. For two values this IS [`op_smooth_union`] (same fillet, same
/// reach `k`), so a two-copy blend looks exactly as it always did. For more:
///
/// * symmetric — the multiset alone decides the result, so the fold may
///   relabel "centre" and "neighbour" at a cell bisector without a jump;
/// * C1 everywhere — the gradient is the weight vector, and the projection
///   is continuous. The form this replaced (`min − k/4·(Σh² − 1)`, every `h`
///   measured from the hard minimum) kinks wherever two values tie while a
///   third is still within `k`: a crease along every bisector of a blended
///   circle array once the blend reaches the copy after next;
/// * a convex combination — the weights are non-negative and sum to one, so
///   the merge of 1-Lipschitz fields is 1-Lipschitz. The old form's weight
///   on the minimum went negative past three near-equal values;
/// * bounded — N coincident values drop `k/2·(1 − 1/N)`, never more than
///   `k/2`. The old form dropped `k/4` per extra value, without limit, which
///   swelled overlapping copies and raised a blob in the middle of a ring;
/// * compactly supported — a value at or above `min + k` has zero weight.
///
/// `τ` is found by Michelot's iteration: start from every value under
/// `min + k`, set `τ` to `(k + Σ active) / count`, drop the values at or
/// above it, repeat until the count stops changing (`τ` only decreases, so
/// the active set is always "everything under the current threshold").
/// Everything is measured from the minimum, which keeps the arithmetic at
/// the scale of `k` however large the distances are. Byte-mirror of
/// `booleans/ops.wgsl::opSmoothUnionN`.
#[inline]
pub fn op_smooth_union_n(values: &[f64], k: f64) -> f64 {
    let projection = union_n_projection(values, k, HARD_BLEND_FLOOR_F64);
    union_n_value(values, k, projection)
}

/// Compiled N-way instructions compare against this exact encoded f32 floor.
/// The ordinary f64 helper above deliberately retains its original threshold.
pub const ENCODED_UNION_N_FLOOR: f32 = f32::from_bits(0x38d1_b717);

#[derive(Clone, Copy)]
struct UnionNProjection {
    minimum: f64,
    threshold: f64,
    active: usize,
}

#[inline]
fn union_n_projection(values: &[f64], k: f64, floor: f64) -> UnionNProjection {
    let mut m = f64::INFINITY;
    for &v in values {
        m = m.min(v);
    }
    if k < floor || values.len() < 2 {
        return UnionNProjection {
            minimum: m,
            threshold: 0.0,
            active: 1,
        };
    }
    let mut thr = k;
    let mut count_prev = 0usize;
    for _ in 0..values.len() {
        let mut sum = 0.0;
        let mut count = 0usize;
        for &v in values {
            let u = v - m;
            if u < thr {
                sum += u;
                count += 1;
            }
        }
        if count == count_prev {
            break;
        }
        count_prev = count;
        thr = (k + sum) / count as f64;
    }
    UnionNProjection {
        minimum: m,
        threshold: thr,
        active: count_prev,
    }
}

#[inline]
fn union_n_value(values: &[f64], k: f64, projection: UnionNProjection) -> f64 {
    let UnionNProjection {
        minimum: m,
        threshold: thr,
        active,
    } = projection;
    // Preserve the existing literal minimum and expression order.
    if active <= 1 {
        return m;
    }
    let mut sq = 0.0;
    for &v in values {
        let w = (thr - (v - m)).max(0.0);
        sq += w * w;
    }
    m + (thr - 0.5 * k - sq / (2.0 * k))
}

/// Scalar compiled-width path. No weights or per-query allocation are needed.
#[inline]
pub fn op_smooth_union_n_encoded(values: &[f64], width: f32) -> f64 {
    let k = f64::from(width);
    union_n_value(
        values,
        k,
        union_n_projection(values, k, f64::from(ENCODED_UNION_N_FLOOR)),
    )
}

/// Fixed-size projection weights for a checked 1..16-input instruction.
#[derive(Clone, Copy, Debug)]
pub struct EncodedUnionNWeights {
    pub value: f64,
    pub weights: [f64; 16],
    pub active: usize,
}

#[inline]
pub fn op_smooth_union_n_encoded_weights(values: &[f64], width: f32) -> EncodedUnionNWeights {
    assert!(
        !values.is_empty() && values.len() <= 16,
        "checked N-way input count"
    );
    let k = f64::from(width);
    let projection = union_n_projection(values, k, f64::from(ENCODED_UNION_N_FLOOR));
    let value = union_n_value(values, k, projection);
    let mut weights = [0.0; 16];
    if projection.active <= 1 {
        let selected = values
            .iter()
            .position(|v| *v == projection.minimum)
            .unwrap_or(0);
        weights[selected] = 1.0;
    } else {
        for (weight, v) in weights.iter_mut().zip(values) {
            *weight = (projection.threshold - (v - projection.minimum)).max(0.0) / k;
        }
    }
    EncodedUnionNWeights {
        value,
        weights,
        active: projection.active,
    }
}

/// Smooth subtraction (L2 norm).
#[inline]
pub fn op_smooth_subtract(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    let h = ((k - (d1 + d2).abs()).max(0.0)) / k;
    d1.max(-d2) + h * h * k * 0.25
}

/// Smooth intersection (L2 norm).
#[inline]
pub fn op_smooth_intersect(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    d1.max(d2) + h * h * k * 0.25
}

// ---------------------------------------------------------------------------
// Chamfer (L1) boolean operations
// ---------------------------------------------------------------------------

/// Chamfer union (L1 norm - flat 45 degree bevel).
#[inline]
pub fn op_chamfer_union(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    d1.min(d2).min((d1 + d2 - k) * 0.5)
}

/// Chamfer subtraction (L1 norm).
#[inline]
pub fn op_chamfer_subtract(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    d1.max(-d2).max((d1 - d2 + k) * 0.5)
}

/// Chamfer intersection (L1 norm).
#[inline]
pub fn op_chamfer_intersect(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    d1.max(d2).max((d1 + d2 + k) * 0.5)
}

// ---------------------------------------------------------------------------
// Sharp (L4-like smoothstep) boolean operations
// ---------------------------------------------------------------------------
//
// The out-of-band early returns mirror the opSharp* trio in booleans/,
// where they are load-bearing: a prim pruned by the per-tile/per-brick masks
// evaluates to a 1e10 sentinel, and the driver-chosen mix() lowering (lerp
// form x + t*(y-x)) cancels it to 0 in f32 — a phantom surface across every
// masked tile (the "floating bbox" artifact). The f64 mix here is exact at
// the clamp, so the guards return bit-identical values.

/// Sharp union - smoothstep h-remap for tighter fillet knees.
#[inline]
pub fn op_sharp_union(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    if d2 - d1 >= k {
        return d1;
    }
    if d1 - d2 >= k {
        return d2;
    }
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    d2 * (1.0 - hp) + d1 * hp - k * hp * (1.0 - hp)
}

/// Sharp subtraction - smoothstep h-remap for tighter knees.
#[inline]
pub fn op_sharp_subtract(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    if d1 + d2 >= k {
        return d1;
    }
    if -(d1 + d2) >= k {
        return -d2;
    }
    let h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    d1 * (1.0 - hp) + (-d2) * hp + k * hp * (1.0 - hp)
}

/// Sharp intersection - smoothstep h-remap for tighter knees.
#[inline]
pub fn op_sharp_intersect(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    if d2 - d1 >= k {
        return d2;
    }
    if d1 - d2 >= k {
        return d1;
    }
    let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    d2 * (1.0 - hp) + d1 * hp + k * hp * (1.0 - hp)
}

// ---------------------------------------------------------------------------
// Cubic polynomial (C2 continuous) boolean operations
// ---------------------------------------------------------------------------

/// Cubic union — C2 continuous, smoother normals in blend region.
#[inline]
pub fn op_cubic_union(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    d1.min(d2) - h * h * h * k / 6.0
}

/// Cubic subtraction.
#[inline]
pub fn op_cubic_subtract(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    let h = ((k - (d1 + d2).abs()).max(0.0)) / k;
    d1.max(-d2) + h * h * h * k / 6.0
}

/// Cubic intersection.
#[inline]
pub fn op_cubic_intersect(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    d1.max(d2) + h * h * h * k / 6.0
}

// ---------------------------------------------------------------------------
// Tight (degree-8) boolean operations — matches L8 norm in primitive rounding
// ---------------------------------------------------------------------------

/// Tight union — degree-8 polynomial, squared fillet with sharp knees.
#[inline]
pub fn op_tight_union(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    d1.min(d2) - h8 * k * 0.0625
}

/// Tight subtraction.
#[inline]
pub fn op_tight_subtract(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    let h = ((k - (d1 + d2).abs()).max(0.0)) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    d1.max(-d2) + h8 * k * 0.0625
}

/// Tight intersection.
#[inline]
pub fn op_tight_intersect(d1: f64, d2: f64, k: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    let h = ((k - (d1 - d2).abs()).max(0.0)) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    d1.max(d2) + h8 * k * 0.0625
}

// ---------------------------------------------------------------------------
// Smooth-chamfer boolean operations
// ---------------------------------------------------------------------------

/// Smoothed chamfer union - rounds the sharp edges where chamfer meets surfaces.
#[inline]
pub fn op_smooth_chamfer_union(d1: f64, d2: f64, k: f64, smooth_r: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.min(d2);
    }
    let chamfer = (d1 + d2 - k) * 0.5;
    let base = d1.min(d2);
    smin(base, chamfer, smooth_r)
}

/// Smoothed chamfer subtraction.
#[inline]
pub fn op_smooth_chamfer_subtract(d1: f64, d2: f64, k: f64, smooth_r: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(-d2);
    }
    let chamfer = (d1 - d2 + k) * 0.5;
    let base = d1.max(-d2);
    smax(base, chamfer, smooth_r)
}

/// Smoothed chamfer intersection.
#[inline]
pub fn op_smooth_chamfer_intersect(d1: f64, d2: f64, k: f64, smooth_r: f64) -> f64 {
    if k < HARD_BLEND_FLOOR_F64 {
        return d1.max(d2);
    }
    let chamfer = (d1 + d2 + k) * 0.5;
    let base = d1.max(d2);
    smax(base, chamfer, smooth_r)
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Apply boolean operation with profile support.
///
/// `op`: 0=union, 1=subtract, 2=intersect,
///       3=smooth_union, 4=smooth_subtract, 5=smooth_intersect.
///
/// `profile`: 0=smooth (L2), 1=chamfer (L1), 2=sharp (L4-like), 3=cubic (C2), 4=tight (degree-8).
///
/// Flattened dispatch: single match on (op, profile_class) to reduce branches.
#[inline]
pub fn apply_boolean_with_profile(
    d1: f64,
    d2: f64,
    op: u32,
    blend: f64,
    profile: f64,
    smooth_r: f64,
) -> f64 {
    // Hard operations (op 0-2) — profile doesn't matter
    if crate::profiles::is_custom_profile(profile) {
        match op {
            BOOL_OP_SMOOTH_UNION => {
                return crate::profiles::profile_min(d1, d2, blend, profile, smooth_r);
            }
            BOOL_OP_SMOOTH_SUBTRACT => {
                return crate::profiles::profile_max(d1, -d2, blend, profile, smooth_r);
            }
            BOOL_OP_SMOOTH_INTERSECT => {
                return crate::profiles::profile_max(d1, d2, blend, profile, smooth_r);
            }
            _ => {}
        }
    }
    // Smooth operations (op 3-5) — dispatch by (op, profile class)
    //   profile class: 0 = smooth (L2), 1 = chamfer (L1), 2 = sharp (L4-like), 3 = cubic (C2), 4 = tight (degree-8)
    let prof_class = if profile > 3.5 {
        4u32
    } else if profile > 2.5 {
        3
    } else if profile > 1.5 {
        2
    } else if profile < 0.5 {
        0
    } else {
        1
    };
    let smooth_chamfer = prof_class == 1 && smooth_r > 0.001;

    match (op, prof_class, smooth_chamfer) {
        (BOOL_OP_UNION, _, _) => op_union(d1, d2),
        (BOOL_OP_SUBTRACT, _, _) => op_subtract(d1, d2),
        (BOOL_OP_INTERSECT, _, _) => op_intersect(d1, d2),

        (BOOL_OP_SMOOTH_UNION, 0, _) => op_smooth_union(d1, d2, blend),
        (BOOL_OP_SMOOTH_SUBTRACT, 0, _) => op_smooth_subtract(d1, d2, blend),
        (BOOL_OP_SMOOTH_INTERSECT, 0, _) => op_smooth_intersect(d1, d2, blend),

        (BOOL_OP_SMOOTH_UNION, 1, false) => op_chamfer_union(d1, d2, blend),
        (BOOL_OP_SMOOTH_SUBTRACT, 1, false) => op_chamfer_subtract(d1, d2, blend),
        (BOOL_OP_SMOOTH_INTERSECT, 1, false) => op_chamfer_intersect(d1, d2, blend),

        (BOOL_OP_SMOOTH_UNION, 1, true) => op_smooth_chamfer_union(d1, d2, blend, smooth_r),
        (BOOL_OP_SMOOTH_SUBTRACT, 1, true) => op_smooth_chamfer_subtract(d1, d2, blend, smooth_r),
        (BOOL_OP_SMOOTH_INTERSECT, 1, true) => op_smooth_chamfer_intersect(d1, d2, blend, smooth_r),

        (BOOL_OP_SMOOTH_UNION | BOOL_OP_SMOOTH_SUBTRACT | BOOL_OP_SMOOTH_INTERSECT, 3, _) => {
            match op {
                BOOL_OP_SMOOTH_UNION => op_cubic_union(d1, d2, blend),
                BOOL_OP_SMOOTH_SUBTRACT => op_cubic_subtract(d1, d2, blend),
                _ => op_cubic_intersect(d1, d2, blend),
            }
        }

        (BOOL_OP_SMOOTH_UNION | BOOL_OP_SMOOTH_SUBTRACT | BOOL_OP_SMOOTH_INTERSECT, 4, _) => {
            match op {
                BOOL_OP_SMOOTH_UNION => op_tight_union(d1, d2, blend),
                BOOL_OP_SMOOTH_SUBTRACT => op_tight_subtract(d1, d2, blend),
                _ => op_tight_intersect(d1, d2, blend),
            }
        }

        (BOOL_OP_SMOOTH_UNION, _, _) => op_sharp_union(d1, d2, blend),
        (BOOL_OP_SMOOTH_SUBTRACT, _, _) => op_sharp_subtract(d1, d2, blend),
        (BOOL_OP_SMOOTH_INTERSECT, _, _) => op_sharp_intersect(d1, d2, blend),

        _ => d1,
    }
}

// ---------------------------------------------------------------------------
// Solidify
// ---------------------------------------------------------------------------

/// Solidify (onion) operation - creates a hollow shell going inward.
/// Outer surface at d=0, inner surface at d=-thickness.
#[inline]
pub fn op_solidify(d: f64, thickness: f64) -> f64 {
    d.max(-(d + thickness))
}

// ---------------------------------------------------------------------------
// Emboss (displacement)
// ---------------------------------------------------------------------------

/// Emboss/engrave using smooth boolean operations (distance-preserving).
/// Positive strength = emboss (smooth union with raised surface).
/// Negative strength = engrave (smooth subtract of depth-limited tool).
///
/// Two independently profiled edges:
/// - **Outer edge** (where the feature meets the base surface): controlled by
///   `outer_radius`, `outer_profile`, `outer_smooth`.
/// - **Inner edge** (the corner inside the feature itself — top of an emboss
///   bump or floor of an engrave cut): controlled by `inner_radius`,
///   `inner_profile`, `inner_smooth`.
///
/// `*_profile`: 0=smooth (L2), 1=chamfer (L1), 2=sharp (L4-like), 3=cubic (C2), 4=tight (degree-8).
/// `*_smooth`: edge smoothing for chamfer profile.
///
/// Both stages use only smooth booleans on valid SDFs, so gradient ≤ 1
/// everywhere. Safe for ray marching and mesh generation.
#[inline]
pub fn op_emboss(
    d_base: f64,
    d_target: f64,
    strength: f64,
    outer_radius: f64,
    outer_profile: u32,
    outer_smooth: f64,
    inner_radius: f64,
    inner_profile: u32,
    inner_smooth: f64,
) -> f64 {
    let outer_profile_f = outer_profile as f64;
    let inner_profile_f = inner_profile as f64;

    if strength > 0.0 {
        // Emboss: union of base with raised shape.
        // raised shape = intersection of (base offset outward) and (target interior).
        // Sharp .max() would give a hard top corner; smooth_intersect (op 5)
        // rounds that corner using the inner profile.
        let d_shape = apply_boolean_with_profile(
            d_base - strength,
            d_target,
            5,
            inner_radius,
            inner_profile_f,
            inner_smooth,
        );
        apply_boolean_with_profile(
            d_base,
            d_shape,
            3,
            outer_radius,
            outer_profile_f,
            outer_smooth,
        )
    } else if strength < 0.0 {
        // Engrave: subtract a depth-limited tool from base.
        // tool = intersection of target and region within |strength| of base surface.
        // Sharp .max() would give a hard floor corner; smooth_intersect (op 5)
        // rounds that corner using the inner profile.
        let abs_s = strength.abs();
        let d_tool = apply_boolean_with_profile(
            d_target,
            -(d_base + abs_s),
            5,
            inner_radius,
            inner_profile_f,
            inner_smooth,
        );
        apply_boolean_with_profile(
            d_base,
            d_tool,
            4,
            outer_radius,
            outer_profile_f,
            outer_smooth,
        )
    } else {
        d_base
    }
}

// ---------------------------------------------------------------------------
// Tests: measure how far chamfer / smooth-chamfer push the zero-isosurface
// OUTSIDE the union bbox of the operand primitives. convert-to-mesh hard-clips
// the field at the meshing-domain boundary, so any part of the isosurface that
// lands beyond `union(prim_bbox) + pad` is sliced off into a flat face. These
// tests find the exact `pad` needed, as a function of k (blend) and smooth_r.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod chamfer_extent_tests {
    use super::*;

    /// Signed distance to an axis-aligned box centered at `c` with half-size `h`.
    fn sd_box(p: [f64; 3], c: [f64; 3], h: [f64; 3]) -> f64 {
        let mut q = [0.0f64; 3];
        for i in 0..3 {
            q[i] = (p[i] - c[i]).abs() - h[i];
        }
        let outside =
            ((q[0].max(0.0)).powi(2) + (q[1].max(0.0)).powi(2) + (q[2].max(0.0)).powi(2)).sqrt();
        let inside = q[0].max(q[1]).max(q[2]).min(0.0);
        outside + inside
    }

    /// Signed distance to a sphere centered at `c`, radius `r`.
    fn sd_sphere(p: [f64; 3], c: [f64; 3], r: f64) -> f64 {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - r
    }

    /// Brute-force the maximum signed distance (per +axis) by which the
    /// field-<=0 region of `f(d1,d2)` extends beyond the box `[bmin,bmax]`.
    /// Returns the largest single-axis overrun across all 6 faces (this is the
    /// uniform pad the meshing bbox needs). Scans a dense 3D grid in the padded
    /// region around the bbox.
    fn max_overrun<F: Fn(f64, f64) -> f64>(
        prim1: &dyn Fn([f64; 3]) -> f64,
        prim2: &dyn Fn([f64; 3]) -> f64,
        bmin: [f64; 3],
        bmax: [f64; 3],
        f: F,
        scan_pad: f64,
    ) -> f64 {
        // Per-axis grid over the padded box. 96 keeps the whole module ~7s
        // (vs ~90s at 220) for `cargo test --workspace`; the bound the
        // invariant test checks (k + smooth_r) sits ~4x above the actual
        // overrun, so the coarser grid's quantization slack is non-binding.
        let n = 96usize;
        let lo = [bmin[0] - scan_pad, bmin[1] - scan_pad, bmin[2] - scan_pad];
        let hi = [bmax[0] + scan_pad, bmax[1] + scan_pad, bmax[2] + scan_pad];
        let mut overrun = 0.0f64;
        for ix in 0..=n {
            let x = lo[0] + (hi[0] - lo[0]) * ix as f64 / n as f64;
            for iy in 0..=n {
                let y = lo[1] + (hi[1] - lo[1]) * iy as f64 / n as f64;
                for iz in 0..=n {
                    let z = lo[2] + (hi[2] - lo[2]) * iz as f64 / n as f64;
                    let p = [x, y, z];
                    if f(prim1(p), prim2(p)) <= 0.0 {
                        // outward overrun past each face (positive only)
                        let o = (bmin[0] - x)
                            .max(x - bmax[0])
                            .max(bmin[1] - y)
                            .max(y - bmax[1])
                            .max(bmin[2] - z)
                            .max(z - bmax[2]);
                        if o > overrun {
                            overrun = o;
                        }
                    }
                }
            }
        }
        overrun
    }

    // --- Two boxes sharing a face: box A spans x in [-2,0], box B x in [0,2];
    //     both y,z in [-1,1]. union(prim bbox) = [-2,-1,-1]..[2,1,1]. A smooth
    //     UNION fillets/chamfers the shared seam and bulges OUT in +/-y,+/-z.
    fn two_boxes() -> (
        Box<dyn Fn([f64; 3]) -> f64>,
        Box<dyn Fn([f64; 3]) -> f64>,
        [f64; 3],
        [f64; 3],
    ) {
        let a = Box::new(|p: [f64; 3]| sd_box(p, [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]));
        let b = Box::new(|p: [f64; 3]| sd_box(p, [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]));
        (a, b, [-2.0, -1.0, -1.0], [2.0, 1.0, 1.0])
    }

    #[test]
    fn report_chamfer_union_box_overrun() {
        println!("\n=== CHAMFER UNION — two boxes sharing a face ===");
        println!("(overrun = how far isosurface escapes union(prim bbox))");
        let (a, b, bmin, bmax) = two_boxes();
        for &k in &[0.1f64, 0.25, 0.5, 1.0] {
            let ov = max_overrun(
                &*a,
                &*b,
                bmin,
                bmax,
                |d1, d2| op_chamfer_union(d1, d2, k),
                k * 2.0 + 0.5,
            );
            println!("k={k:.3}  overrun={ov:.4}  (overrun/k = {:.4})", ov / k);
        }
    }

    #[test]
    fn report_smooth_chamfer_union_box_overrun() {
        println!("\n=== SMOOTH-CHAMFER UNION — two boxes sharing a face ===");
        let (a, b, bmin, bmax) = two_boxes();
        for &k in &[0.25f64, 0.5, 1.0] {
            for &sr in &[0.0f64, 0.1, 0.25, 0.5, 1.0] {
                let ov = max_overrun(
                    &*a,
                    &*b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_union(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                let beyond_k = ov - k;
                println!(
                    "k={k:.3} smooth_r={sr:.3}  overrun={ov:.4}  beyond_k={beyond_k:.4}  beyond_k/sr={:.3}",
                    if sr > 0.0 { beyond_k / sr } else { 0.0 }
                );
            }
        }
    }

    #[test]
    fn report_chamfer_subtract_intersect_box_overrun() {
        // Subtract: keep A, remove B (tool). Intersect: keep A∩B. Both should
        // carve inward — but chamfer/smin can round outward at the cut seam.
        // Measure overrun past union(prim bbox). For subtract the relevant
        // bbox is A's own box; we still scan the full union box to catch any
        // outward escape.
        println!("\n=== CHAMFER SUBTRACT / INTERSECT — two boxes sharing a face ===");
        let (a, b, bmin, bmax) = two_boxes();
        for &k in &[0.25f64, 0.5, 1.0] {
            let sub = max_overrun(
                &*a,
                &*b,
                bmin,
                bmax,
                |d1, d2| op_chamfer_subtract(d1, d2, k),
                k * 2.0 + 0.5,
            );
            let isect = max_overrun(
                &*a,
                &*b,
                bmin,
                bmax,
                |d1, d2| op_chamfer_intersect(d1, d2, k),
                k * 2.0 + 0.5,
            );
            println!("k={k:.3}  subtract overrun={sub:.4}   intersect overrun={isect:.4}");
        }
    }

    #[test]
    fn report_smooth_chamfer_subtract_intersect_box_overrun() {
        println!("\n=== SMOOTH-CHAMFER SUBTRACT / INTERSECT — two boxes ===");
        let (a, b, bmin, bmax) = two_boxes();
        for &k in &[0.5f64, 1.0] {
            for &sr in &[0.0f64, 0.25, 0.5, 1.0] {
                let sub = max_overrun(
                    &*a,
                    &*b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_subtract(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                let isect = max_overrun(
                    &*a,
                    &*b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_intersect(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                println!("k={k:.3} smooth_r={sr:.3}  subtract overrun={sub:.4}  intersect overrun={isect:.4}");
            }
        }
    }

    // Two boxes meeting at a CORNER (overlapping in one octant): box A centered
    // at origin, box B shifted by +1.5 on x AND +1.5 on y. The seam is a 3D
    // edge/corner — the worst case for chamfer bulge (the (d1+d2-k)/2 plane is
    // approached along the body diagonal). union bbox = [-1,-1,-1]..[2.5,2.5,1].
    fn two_boxes_corner() -> (
        Box<dyn Fn([f64; 3]) -> f64>,
        Box<dyn Fn([f64; 3]) -> f64>,
        [f64; 3],
        [f64; 3],
    ) {
        let a = Box::new(|p: [f64; 3]| sd_box(p, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]));
        let b = Box::new(|p: [f64; 3]| sd_box(p, [1.5, 1.5, 0.0], [1.0, 1.0, 1.0]));
        (a, b, [-1.0, -1.0, -1.0], [2.5, 2.5, 1.0])
    }

    #[test]
    fn report_chamfer_union_corner_overrun() {
        println!("\n=== CHAMFER & SMOOTH-CHAMFER UNION — two boxes meeting at a corner ===");
        let (a, b, bmin, bmax) = two_boxes_corner();
        for &k in &[0.25f64, 0.5, 1.0] {
            let cham = max_overrun(
                &*a,
                &*b,
                bmin,
                bmax,
                |d1, d2| op_chamfer_union(d1, d2, k),
                k * 2.0 + 0.5,
            );
            println!(
                "k={k:.3}  CHAMFER overrun={cham:.4}  (overrun/k={:.3})",
                cham / k
            );
            for &sr in &[0.25f64, 0.5, 1.0] {
                let sc = max_overrun(
                    &*a,
                    &*b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_union(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                println!(
                    "    smooth_r={sr:.3}  overrun={sc:.4}  (overrun/(k+sr)={:.3})  vs k+sr={:.3}",
                    sc / (k + sr),
                    k + sr
                );
            }
        }
    }

    #[test]
    fn report_smooth_chamfer_crossover() {
        // Decisive test for the bug: does smooth-chamfer union overrun exceed
        // the CURRENT `k`-only bbox pad? Sweep smooth_r >> k. If overrun > k for
        // any (k, smooth_r), the current expansion clips it (=> flat-cut faces).
        // Compare overrun against the proposed pad `k + smooth_r`.
        println!(
            "\n=== SMOOTH-CHAMFER UNION crossover: overrun vs current pad(k) vs proposed(k+sr) ==="
        );
        let (a, b, bmin, bmax) = two_boxes();
        for &k in &[0.1f64, 0.25, 0.5] {
            for &sr in &[0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0] {
                let ov = max_overrun(
                    &*a,
                    &*b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_union(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                let clipped_by_k = ov > k + 1e-6;
                let safe_under_k_plus_sr = ov <= k + sr + 1e-6;
                println!(
                    "k={k:.3} sr={sr:.3}  overrun={ov:.4}  pad_k={k:.3} CLIPPED_BY_K={clipped_by_k}  pad_k+sr={:.3} SAFE={safe_under_k_plus_sr}",
                    k + sr
                );
            }
        }
    }

    #[test]
    fn report_chamfer_union_two_spheres_overrun() {
        // Two unit spheres, centers at +/-0.9 on x (overlapping). union bbox =
        // [-1.9,-1,-1]..[1.9,1,1]. Smooth/chamfer union bulges out the bridge.
        println!("\n=== CHAMFER & SMOOTH-CHAMFER UNION — two overlapping spheres ===");
        let a = |p: [f64; 3]| sd_sphere(p, [-0.9, 0.0, 0.0], 1.0);
        let b = |p: [f64; 3]| sd_sphere(p, [0.9, 0.0, 0.0], 1.0);
        let bmin = [-1.9, -1.0, -1.0];
        let bmax = [1.9, 1.0, 1.0];
        for &k in &[0.25f64, 0.5, 1.0] {
            let cham = max_overrun(
                &a,
                &b,
                bmin,
                bmax,
                |d1, d2| op_chamfer_union(d1, d2, k),
                k * 2.0 + 0.5,
            );
            println!("k={k:.3}  CHAMFER overrun={cham:.4}");
            for &sr in &[0.25f64, 0.5, 1.0] {
                let sc = max_overrun(
                    &a,
                    &b,
                    bmin,
                    bmax,
                    |d1, d2| op_smooth_chamfer_union(d1, d2, k, sr),
                    (k + sr) * 2.0 + 0.5,
                );
                println!(
                    "    smooth_r={sr:.3}  overrun={sc:.4}  beyond_chamfer={:.4}",
                    sc - cham
                );
            }
        }
    }

    /// INVARIANT GUARD (the one that actually asserts): the smooth-chamfer
    /// union isosurface never escapes the operand bbox by more than
    /// `blend + smooth_r`. This is the bound the convert-to-mesh bbox pad
    /// relies on (build.py / scene_collector.py expand by blend + blend_smooth).
    /// If this assert ever fires, the meshing domain is too small again and
    /// smooth-chamfer booleans will get sliced into flat faces.
    #[test]
    fn invariant_overrun_bounded_by_blend_plus_smooth() {
        // grid-quantization slack: max_overrun samples on a 96^3 grid, so the
        // measured overrun can read up to ~one cell high (worst-case cell here
        // is (span + 2*scan_pad)/96 ~= 0.16). The bound (k+smooth_r) sits ~4x
        // above the actual overrun, so slack is comfortably non-binding.
        let slack = 0.2;
        let cases: Vec<(
            &str,
            Box<dyn Fn([f64; 3]) -> f64>,
            Box<dyn Fn([f64; 3]) -> f64>,
            [f64; 3],
            [f64; 3],
        )> = vec![
            {
                let (a, b, mn, mx) = two_boxes();
                ("boxes-face", a, b, mn, mx)
            },
            {
                let (a, b, mn, mx) = two_boxes_corner();
                ("boxes-corner", a, b, mn, mx)
            },
            (
                "spheres",
                Box::new(|p: [f64; 3]| sd_sphere(p, [-0.9, 0.0, 0.0], 1.0)),
                Box::new(|p: [f64; 3]| sd_sphere(p, [0.9, 0.0, 0.0], 1.0)),
                [-1.9, -1.0, -1.0],
                [1.9, 1.0, 1.0],
            ),
        ];

        for (name, a, b, bmin, bmax) in &cases {
            for &k in &[0.1f64, 0.25, 0.5, 1.0] {
                for &sr in &[0.0f64, 0.25, 0.5, 1.0, 2.0] {
                    let ov = max_overrun(
                        &**a,
                        &**b,
                        *bmin,
                        *bmax,
                        |d1, d2| op_smooth_chamfer_union(d1, d2, k, sr),
                        (k + sr) * 2.0 + 0.5,
                    );
                    let bound = k + sr;
                    assert!(
                        ov <= bound + slack,
                        "[{name}] smooth-chamfer union overrun {ov:.4} exceeded blend+smooth bound {bound:.4} (k={k}, smooth_r={sr}); meshing bbox pad would clip it",
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod smooth_union_n_tests {
    use super::*;

    /// Deterministic pseudo-random f64 in [0, 1) (LCG — no rand dep).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// The N-way symmetric smooth union must reduce EXACTLY to the
    /// pairwise op_smooth_union for two values — this is what keeps every
    /// existing 2-instance array blend byte-identical after the merge
    /// rework (the array-tear fix).
    #[test]
    fn smooth_union_n_matches_pairwise_for_two() {
        let mut rng = Lcg(0x1234_5678);
        for _ in 0..200_000 {
            let d1 = rng.next() * 8.0 - 4.0;
            let d2 = rng.next() * 8.0 - 4.0;
            let k = rng.next() * 3.0 + 2e-4;
            let a = op_smooth_union(d1, d2, k);
            let b = op_smooth_union_n(&[d1, d2], k);
            assert!(
                (a - b).abs() < 1e-12,
                "N=2 reduction mismatch: d1={d1} d2={d2} k={k}: pairwise={a} n-way={b}"
            );
        }
    }

    /// Order independence: any permutation of the candidates produces the
    /// same value (this is the property the old chained-pairwise merge
    /// lacked, and exactly what tears at array bisectors).
    #[test]
    fn smooth_union_n_is_symmetric() {
        let mut rng = Lcg(0xdead_beef);
        for _ in 0..50_000 {
            let a = rng.next() * 6.0 - 3.0;
            let b = rng.next() * 6.0 - 3.0;
            let c = rng.next() * 6.0 - 3.0;
            let k = rng.next() * 2.0 + 2e-4;
            let r1 = op_smooth_union_n(&[a, b, c], k);
            let r2 = op_smooth_union_n(&[c, a, b], k);
            let r3 = op_smooth_union_n(&[b, c, a], k);
            assert!((r1 - r2).abs() < 1e-12 && (r1 - r3).abs() < 1e-12);
        }
    }

    /// Sanity: result is never above the plain min (it's a union), never
    /// deeper than min - k/2 * (1 - 1/N), and a single candidate passes
    /// through.
    #[test]
    fn smooth_union_n_bounds() {
        let mut rng = Lcg(0x0bad_cafe);
        for _ in 0..50_000 {
            let n = 1 + (rng.next() * 6.9) as usize;
            let mut vals = [0.0f64; 7];
            for v in vals.iter_mut().take(n) {
                *v = rng.next() * 6.0 - 3.0;
            }
            let k = rng.next() * 2.0 + 2e-4;
            let m = vals[..n].iter().cloned().fold(f64::INFINITY, f64::min);
            let r = op_smooth_union_n(&vals[..n], k);
            assert!(r <= m + 1e-12, "above min: {r} > {m}");
            assert!(
                r >= m - k * 0.5 * (1.0 - 1.0 / n as f64) - 1e-12,
                "too deep: {r} < {m} - k/2*(1-1/n)"
            );
            if n == 1 {
                assert!((r - m).abs() < 1e-15);
            }
        }
    }

    /// N coincident values drop exactly k/2 * (1 - 1/N): the blend of
    /// overlapping copies is bounded however many of them meet.
    #[test]
    fn smooth_union_n_coincident_drop_is_bounded() {
        for n in 1..=7usize {
            for &k in &[0.05f64, 0.4, 2.0] {
                let vals = [0.7f64; 7];
                let r = op_smooth_union_n(&vals[..n], k);
                let want = 0.7 - 0.5 * k * (1.0 - 1.0 / n as f64);
                assert!((r - want).abs() < 1e-12, "n={n} k={k}: {r} vs {want}");
            }
        }
    }

    /// A value at or beyond min + k has no say: adding it changes nothing.
    #[test]
    fn smooth_union_n_has_compact_support() {
        let mut rng = Lcg(0x5eed_0001);
        for _ in 0..50_000 {
            let n = 2 + (rng.next() * 3.9) as usize;
            let mut vals = [0.0f64; 7];
            for v in vals.iter_mut().take(n) {
                *v = rng.next() * 2.0 - 1.0;
            }
            let k = rng.next() * 1.5 + 2e-4;
            let m = vals[..n].iter().cloned().fold(f64::INFINITY, f64::min);
            let base = op_smooth_union_n(&vals[..n], k);
            vals[n] = m + k + rng.next() * 3.0;
            let with_far = op_smooth_union_n(&vals[..n + 1], k);
            assert!((base - with_far).abs() < 1e-12);
        }
    }

    /// The merge is a convex combination of its inputs: every partial
    /// derivative lies in [0, 1] and they sum to one. That is what keeps the
    /// merge of 1-Lipschitz fields 1-Lipschitz (the form this replaced put a
    /// negative weight on the minimum once three other values came close).
    #[test]
    fn smooth_union_n_weights_are_a_convex_combination() {
        let mut rng = Lcg(0x5eed_0002);
        let h = 1e-6;
        for _ in 0..20_000 {
            let n = 2 + (rng.next() * 5.9) as usize;
            let k = rng.next() * 1.5 + 0.05;
            let mut vals = [0.0f64; 7];
            for v in vals.iter_mut().take(n) {
                // Clustered inside the blend reach, so several are active.
                *v = rng.next() * k * 1.2;
            }
            let mut total = 0.0;
            for i in 0..n {
                let mut up = vals;
                let mut dn = vals;
                up[i] += h;
                dn[i] -= h;
                let w =
                    (op_smooth_union_n(&up[..n], k) - op_smooth_union_n(&dn[..n], k)) / (2.0 * h);
                assert!(
                    (-1e-4..=1.0 + 1e-4).contains(&w),
                    "weight {w} out of [0,1]: n={n} k={k} vals={:?}",
                    &vals[..n]
                );
                total += w;
            }
            assert!((total - 1.0).abs() < 1e-3, "weights sum to {total}");
        }
    }

    /// C1 across a tie: where two values swap which one is the minimum, the
    /// one-sided derivatives agree even while a third value is inside the
    /// blend reach. The old `min - k/4*(sum h^2 - 1)` form jumped there by
    /// half the third value's `h`, which is the crease a blended circle
    /// array showed along every sector bisector.
    #[test]
    fn smooth_union_n_is_c1_across_a_tie_with_a_third_value_active() {
        let k = 1.0;
        let h = 1e-6;
        for &third in &[0.1f64, 0.3, 0.6, 0.9] {
            // a = t, b = -t: they tie at t = 0; c sits `third` above the tie.
            let f = |t: f64| op_smooth_union_n(&[t, -t, third], k);
            let left = (f(0.0) - f(-2.0 * h)) / (2.0 * h);
            let right = (f(2.0 * h) - f(0.0)) / (2.0 * h);
            assert!(
                (left - right).abs() < 1e-4,
                "third={third}: slope {left} before the tie, {right} after"
            );
        }
    }
}

#[cfg(test)]
mod blend_split_tests {
    use super::*;

    /// The CPU evaluator's side of `eas3l_schema::booleans::HARD_BLEND_SPLIT`:
    /// it compares the widened blend in f64, so f32(0.0001) is a HARD join
    /// here while the compiler and the GPU run it smooth (eas3l-compile's
    /// `the_blend_split_value_compiles_smooth`). Kept as is; the next f32 up
    /// is smooth on both sides.
    #[test]
    fn the_blend_split_value_is_hard_in_the_cpu_evaluator() {
        use eas3l_schema::booleans::HARD_BLEND_SPLIT;
        let (a, b) = (0.3, 0.300_01);
        assert_eq!(
            op_smooth_union(a, b, f64::from(HARD_BLEND_SPLIT)),
            a,
            "hard min"
        );
        let above = f64::from(f32::from_bits(HARD_BLEND_SPLIT.to_bits() + 1));
        assert!(
            op_smooth_union(a, b, above) < a,
            "smooth dips below the min"
        );
    }
}
