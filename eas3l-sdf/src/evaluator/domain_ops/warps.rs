//! The point warps the register VM dispatches: twist, bend, revolve, elongate.
//!
//! The f64 bodies are BYTE-MIRRORS of the WGSL (`texture_helpers/` /
//! `booleans/`), pinned by `renderer/tests/vm_parity.rs`: move, never reflow.

/// Inverse radial taper over a finite axial window. Within the source-radius
/// cylinder this is precisely q_perp = p_perp / (1 - amount*t). Outside,
/// radial translation extends the same surface continuously with a bounded
/// global inverse Jacobian, so distant samples cannot overstep thin geometry.
pub(in crate::evaluator) fn op_taper(
    p: [f64; 3],
    amount: f64,
    axis: usize,
    lower: f64,
    upper: f64,
    radius: f64,
) -> [f64; 3] {
    let width = upper - lower;
    if amount == 0.0 || width <= 1e-9 || radius <= 0.0 {
        return p;
    }
    let axis = axis.min(2);
    let a = (axis + 1) % 3;
    let b = (axis + 2) % 3;
    let amount = amount.clamp(-1.0, 0.99);
    let t = ((p[axis] - lower) / width).clamp(0.0, 1.0);
    let scale = 1.0 - amount * t;
    let r = (p[a] * p[a] + p[b] * p[b]).sqrt();
    let inv = if r <= scale * radius {
        1.0 / scale
    } else {
        1.0 + (1.0 - scale) * radius / r
    };
    let mut q = p;
    q[a] *= inv;
    q[b] *= inv;
    q
}

/// Global spectral-norm upper bound by diagonal plus axial shear. The
/// radial extension above bounds the axial shear by |amount|*radius/width.
pub(in crate::evaluator) fn taper_w(amount: f64, lower: f64, upper: f64, radius: f64) -> f64 {
    let width = upper - lower;
    if amount == 0.0 || width <= 1e-9 || radius <= 0.0 {
        return 1.0;
    }
    let amount = amount.clamp(-1.0, 0.99);
    (1.0 - amount).min(1.0) / (1.0 + amount.abs() * radius / width)
}

/// The step factor of a Twist or a Bend: f64 mirror of the WGSL `deformW`.
///
/// Read through either warp a field changes faster than distance, by a ratio
/// that grows with `|k|` times the distance from the deform axis. `reach` is
/// the content's largest distance from that axis, stamped on the op by
/// `eas3l_compile::deform_reach`. A twist then stretches by at most
/// `sqrt(1 + m^2/2 + m sqrt(1 + m^2/4))` and a bend by at most `1 + m`, with
/// `m = |k| * reach`, and the factor is the inverse
/// (`proofs/ChiselProofs/StepFactors.lean`: `twist_content_radius_step`,
/// `bend_content_radius_step`).
///
/// With no reach (`<= 0`: bounds not exact, a frame that is not orthonormal,
/// a hand-built tape) the factor is the one used before reach existed,
/// `1 / (1 + |k|)`. That one is safe only within about a unit of the axis.
pub(in crate::evaluator) fn deform_w(twist: bool, strength: f64, reach: f64) -> f64 {
    let k = strength.abs();
    if reach.is_nan() || reach <= 0.0 {
        return 1.0 / (1.0 + k);
    }
    let m = k * reach;
    if twist {
        1.0 / (1.0 + 0.5 * m * m + m * (1.0 + 0.25 * m * m).sqrt()).sqrt()
    } else {
        1.0 / (1.0 + m)
    }
}

/// Twist domain around an axis: rotates the perpendicular plane proportional
/// to distance along the axis.
pub(in crate::evaluator) fn op_twist(p: [f64; 3], k: f64, axis: usize) -> [f64; 3] {
    match axis {
        0 => {
            // Twist around X: rotates YZ
            let t = k * p[0];
            let (s, c) = t.sin_cos();
            [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]]
        }
        1 => {
            // Twist around Y: rotates XZ
            let t = k * p[1];
            let (s, c) = t.sin_cos();
            [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]]
        }
        _ => {
            // Twist around Z: rotates XY
            let t = k * p[2];
            let (s, c) = t.sin_cos();
            [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
        }
    }
}

/// Bend domain along an axis: curves the axis toward the next perpendicular axis.
///
/// `limits` (`Some([lower, upper])` — the slot's `flip_flags` bit 0, with the
/// bounds in the spare `origin.w` / `_pad5` lanes) clamps the axial
/// coordinate the bend ANGLE reads, `t = k * clamp(p_axis, lower, upper)`.
/// The warp stays a rotation about the frame's perpendicular axis, so it
/// stays norm-preserving and continuous; beyond a limit the material
/// carries on rigidly, turned by that limit's angle. `None` is the
/// unbounded bend, bit for bit.
pub(in crate::evaluator) fn op_bend(
    p: [f64; 3],
    k: f64,
    axis: usize,
    limits: Option<[f64; 2]>,
) -> [f64; 3] {
    match axis {
        0 => {
            // Bend along X: curves toward Y
            let t = k * bend_reach(p[0], limits);
            let (s, c) = t.sin_cos();
            [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
        }
        1 => {
            // Bend along Y: curves toward Z
            let t = k * bend_reach(p[1], limits);
            let (s, c) = t.sin_cos();
            [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]]
        }
        _ => {
            // Bend along Z: curves toward X
            let t = k * bend_reach(p[2], limits);
            let (s, c) = t.sin_cos();
            [s * p[2] + c * p[0], p[1], c * p[2] - s * p[0]]
        }
    }
}

/// The axial coordinate a bend's angle reads: `x` clamped into the limits
/// when they are on. `max` then `min` (not `f64::clamp`, which panics on an
/// inverted or NaN window) — the WGSL `bendReach` is `min(max(x, lo), hi)`.
#[inline]
fn bend_reach(x: f64, limits: Option<[f64; 2]>) -> f64 {
    match limits {
        Some([lower, upper]) => x.max(lower).min(upper),
        None => x,
    }
}

/// Revolve (lathe) domain around an axis: keep the axis coordinate, put
/// (radial distance − `w`) on the first non-axis coordinate in XYZ order,
/// zero the other. The child field is only ever sampled on its profile
/// half-plane, whose zero-set slice sweeps 360° around the axis. The map
/// is 1-Lipschitz (radial fold + plane slice), so unlike twist/bend the
/// composed field needs no Lipschitz step correction.
pub(in crate::evaluator) fn op_revolve(p: [f64; 3], w: f64, axis: usize) -> [f64; 3] {
    match axis {
        0 => {
            // Revolve around X: radial in YZ → Y, profile plane XY
            let r = (p[1] * p[1] + p[2] * p[2]).sqrt();
            [p[0], r - w, 0.0]
        }
        1 => {
            // Revolve around Y: radial in XZ → X, profile plane XY
            let r = (p[0] * p[0] + p[2] * p[2]).sqrt();
            [r - w, p[1], 0.0]
        }
        _ => {
            // Revolve around Z: radial in XY → X, profile plane XZ
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            [r - w, 0.0, p[2]]
        }
    }
}

/// Elongate domain along an axis: clamp the axis coordinate to a window
/// (`[0, len]` one-sided when `mode == 0`, `[-len, len]` symmetric when
/// `mode == 1`) and subtract the clamp. The child shape is cut at the
/// anchor plane and a straight section is inserted; geometry entirely off
/// the window rides along rigidly. Per-axis clamp subtraction is
/// non-expansive, so the map is 1-Lipschitz and the composed field needs
/// no step correction (the field may under-estimate across the inserted
/// gap — safe for sphere tracing and brick classify, like revolve's
/// off-plane under-estimate).
///
/// `taper` (`<= 0` means 1 — the zero-default slot value is identity)
/// scales the cross-section along the window: the two perpendicular
/// coordinates are divided by `s(t) = 1 + (taper − 1)·t` with `t` the
/// window position, so the inserted section blends the shape from its own
/// size at the window start to `taper ×` at the end. `taper == 1` is
/// bit-identical to the untapered map; `taper != 1` is no longer
/// 1-Lipschitz — the marcher's `deformW` applies a twist-style shrink.
pub(in crate::evaluator) fn op_elongate(
    p: [f64; 3],
    len: f64,
    axis: usize,
    mode: u32,
    taper: f64,
) -> [f64; 3] {
    let len = len.max(0.0);
    // Window per mode: 0 = [0, len], 1 = [-len, len], 2 = [-len, 0]
    // (the loft's target-side collapse).
    let (lo, hi) = match mode {
        1 => (-len, len),
        2 => (-len, 0.0),
        _ => (0.0, len),
    };
    let a = axis.min(2);
    let mut q = p;
    let u = p[a].clamp(lo, hi);
    q[a] = p[a] - u;
    let k = if taper <= 0.0 { 1.0 } else { taper };
    let denom = hi - lo;
    let t = if denom > 0.0 { (u - lo) / denom } else { 0.0 };
    let s = 1.0 + (k - 1.0) * t;
    let inv = 1.0 / s.max(1e-4);
    q[(a + 1) % 3] *= inv;
    q[(a + 2) % 3] *= inv;
    q
}
