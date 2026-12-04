//! THE one chain bbox-expansion (render == convert == bake authority). Unifies
//! the THREE v3 copies (`scene_collector.build_chain_data`,
//! `chain_transforms._update_chain_transforms`, `convert/build.compute_bbox`)
//! into a single innermost-first expansion shared by render + convert + bake.
//!
//! Ported from the AUTHORITATIVE full path (`scene_collector.build_chain_data`,
//! which `chain_transforms` truncated to SMOOTH_UNION-only — the v3 latent bug;
//! this unification IS the fix, preserving the full
//! behavior):
//!   1. union of per-prim world AABBs
//!   2. smooth-boolean pad by `max(blend + blend_smooth)` over SMOOTH_* ops
//!      (`blend_smooth` rounds the chamfer plane
//!      OUT past `blend`)
//!   3. emboss pad by `strength*2 + emboss_radius + emboss_inner_radius`
//!   4. scope mirrors/arrays/circle-arrays/deforms, innermost-first (= reversed
//!      instruction_mirrors), each followed by an array-smooth pad
//!
//! f64 internally (matches the CPython math); stored f32 with directed outward
//! rounding so a large-coordinate cast can never shrink the culling bound.
//! `expanded` is true iff any expansion fired ([`chain_bbox_expanded`] reads
//! it without expanding). No production code reads either.

use crate::compile::RawModifier;
use crate::ir::{PrimIR, ScopeEntry, ScopeKind};
use crate::rounding::{ceil_to_f32, floor_to_f32};
use crate::transform::BBOX_PADDING;

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const MOD_EMBOSS: i32 = eas3l_schema::modifiers::MOD_EMBOSS as i32;
const BOOL_OP_SMOOTH_UNION: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32;
const BOOL_OP_SMOOTH_SUBTRACT: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT as i32;
const BOOL_OP_SMOOTH_INTERSECT: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT as i32;

#[inline]
fn is_smooth_op(op: i32) -> bool {
    matches!(
        op,
        BOOL_OP_SMOOTH_UNION | BOOL_OP_SMOOTH_SUBTRACT | BOOL_OP_SMOOTH_INTERSECT
    )
}

/// Result of a chain bbox expansion.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChainBbox {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub expanded: bool,
    /// The per-axis LATTICE pad this expansion actually added per side
    /// (summed over stacked cages, support-clipped like the inflation
    /// itself). The sizing consumers must deflate by EXACTLY this —
    /// recomputing it from the payload drifts both ways (all-controls vs
    /// box-reaching subset over-deflates; max-over-heads vs the
    /// sequential sum under-deflates on stacked cages).
    pub lattice_pad: [f32; 3],
}

/// The 8 corners of an AABB (f64).
fn corners(bmin: [f64; 3], bmax: [f64; 3]) -> [[f64; 3]; 8] {
    [
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]],
        [bmax[0], bmin[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]],
        [bmax[0], bmax[1], bmax[2]],
    ]
}

/// Mirror expansion — covers all enabled mirror octants
/// (`prim_data.expand_bbox_for_mirror`). `origin_inv`/`origin` are the scope
/// frame; `flags` bits select axes.
fn expand_for_mirror(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    let mirror_x = (e.flags & 1) != 0;
    let mirror_y = (e.flags & 2) != 0;
    let mirror_z = (e.flags & 4) != 0;
    if !(mirror_x || mirror_y || mirror_z) {
        return;
    }
    // origin_matrix columns = axis_x, axis_y, axis_z, origin (3x4) + (0,0,0,1).
    let om = origin_matrix(e);
    let oi = match invert4(&om) {
        Some(m) => m,
        None => return,
    };
    let base = corners(*bmin, *bmax);
    let mut all: Vec<[f64; 3]> = base.to_vec();
    for octant in 1..8u32 {
        let flip_x = (octant & 1) != 0 && mirror_x;
        let flip_y = (octant & 2) != 0 && mirror_y;
        let flip_z = (octant & 4) != 0 && mirror_z;
        if !(flip_x || flip_y || flip_z) {
            continue;
        }
        for c in &base {
            let mut local = mul_point(&oi, c);
            if flip_x {
                local[0] = -local[0];
            }
            if flip_y {
                local[1] = -local[1];
            }
            if flip_z {
                local[2] = -local[2];
            }
            all.push(mul_point(&om, &local));
        }
    }
    for a in 0..3 {
        bmin[a] = all.iter().map(|c| c[a]).fold(f64::INFINITY, f64::min);
        bmax[a] = all.iter().map(|c| c[a]).fold(f64::NEG_INFINITY, f64::max);
    }
}

/// Line-array expansion (`prim_data.expand_bbox_for_array`). `offset` is the
/// per-copy world shift (`axis_x`); `count` from `flags`; `is_mirrored` when
/// `flip_flags == 2`.
fn expand_for_array(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    let count = e.flags;
    if count <= 1 {
        return;
    }
    let offset = e.axis_x;
    let mut lo = *bmin;
    let mut hi = *bmax;
    if e.flip_flags == 2 {
        // Diagonal mirror can rotate non-cubic shapes — pad to max half-extent.
        let half = [
            (hi[0] - lo[0]) * 0.5,
            (hi[1] - lo[1]) * 0.5,
            (hi[2] - lo[2]) * 0.5,
        ];
        let max_half = half[0].max(half[1]).max(half[2]);
        let center = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        for a in 0..3 {
            lo[a] = center[a] - max_half;
            hi[a] = center[a] + max_half;
        }
    }
    let max_shift = [
        (count as f64 - 1.0) * offset[0],
        (count as f64 - 1.0) * offset[1],
        (count as f64 - 1.0) * offset[2],
    ];
    for a in 0..3 {
        bmin[a] = lo[a].min(lo[a] + max_shift[a]) - BBOX_PADDING;
        bmax[a] = hi[a].max(hi[a] + max_shift[a]) + BBOX_PADDING;
    }
}

/// Circle-array expansion. `radius` from `blend_radius`; `count` from
/// `flags`; the array frame from `origin` + `axis_x` (rotation axis),
/// `axis_y` (zero-angle direction u) and `axis_z` (bitangent v).
///
/// The kernel (`mirror.wgsl` `applyArrayFold`, circle branch) folds a query
/// point by rotating it about the SLOT ORIGIN and shifting it inward by
/// `radius` along u, so the copy of a source point q sits at
///
/// ```text
///   p_k = origin + R(k*sa) * (q_u + radius, q_v) + q_h * axis
/// ```
///
/// for k in 0..count. Every copy therefore lies on a circle about the
/// origin, and its in-plane distance from the origin is |(q_u + radius,
/// q_v)| — nothing to do with the box's own centre. Inflating the box about
/// ITSELF (what this did) is not a superset unless the box happens to be
/// centred on the pivot, which is exactly what a Circular Array is not:
/// chain_build places the operand at the owner's position and the array
/// spins it around a separate origin. The copies then fell outside the
/// operand's own box and were CLIPPED — a UNION operand's copies vanished
/// from `chain.output_bbox()` (render, brick placement, convert domain) and
/// a SUBTRACT cutter's copies k >= 1 were dropped by the PrimMetaEntry cull,
/// the VOI binner and the localize pass, so only the home copy carved.
/// Slack a circle-array image carries, shared by the union bound and the
/// per-copy images so every image stays inside the union.
fn circle_array_margin(radius: f64) -> f64 {
    (radius.abs() * 0.1).max(BBOX_PADDING)
}

/// Whether a circle scope's `(u, v, axis)` frame is orthonormal enough for the
/// per-copy rotation to be an isometry.
///
/// `chain_build` normalizes the owner's basis columns independently and never
/// orthogonalizes them, so a sheared owner yields a frame whose "rotation" is
/// affine but not rigid — the per-copy corner map would then under-cover.
/// Callers fall back to the union cylinder, which is what the whole-chain
/// expansion has always used.
fn circle_frame_orthonormal(e: &ScopeEntry) -> bool {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (axis, u, v) = (e.axis_x, e.axis_y, e.axis_z);
    const TOL: f64 = 1e-6;
    (dot(u, u) - 1.0).abs() < TOL
        && (dot(v, v) - 1.0).abs() < TOL
        && (dot(axis, axis) - 1.0).abs() < TOL
        && dot(u, v).abs() < TOL
        && dot(u, axis).abs() < TOL
        && dot(v, axis).abs() < TOL
}

/// Map one world point through circle-array copy `k`.
///
/// This is the kernel's fold read forwards: a point at in-plane offset
/// `(qu, qv)` and axial height `qh` from the scope origin lands at
/// `origin + R(k·2π/count)·(qu + radius, qv) + qh·axis`. It matches the
/// per-copy transforms `convert/build.py::extract_array_copies` emits (which
/// the proxy/convert parity tests pin against the evaluator) and the
/// `ru = qu + radius` convention [`expand_for_circle_array`] measures with.
///
/// SET semantics: `{R(+kθ)}` and `{R(-kθ)}` enumerate the same copies, so an
/// image list is correct as a set. Do not attribute an image to a specific k.
fn circle_array_copy_point(p: [f64; 3], e: &ScopeEntry, k: usize, count: usize) -> [f64; 3] {
    let (axis, u, v) = (e.axis_x, e.axis_y, e.axis_z);
    let radius = e.blend_radius as f64;
    let rel = [p[0] - e.origin[0], p[1] - e.origin[1], p[2] - e.origin[2]];
    let qu = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2] + radius;
    let qv = rel[0] * v[0] + rel[1] * v[1] + rel[2] * v[2];
    let qh = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
    let theta = (k as f64) * std::f64::consts::TAU / (count as f64);
    let (s, c) = theta.sin_cos();
    let au = qu * c - qv * s;
    let av = qu * s + qv * c;
    [
        e.origin[0] + au * u[0] + av * v[0] + qh * axis[0],
        e.origin[1] + au * u[1] + av * v[1] + qh * axis[1],
        e.origin[2] + au * u[2] + av * v[2] + qh * axis[2],
    ]
}

/// AABB of one circle-array copy of the box, padded like the union bound.
fn circle_array_copy_box(
    lo: [f64; 3],
    hi: [f64; 3],
    e: &ScopeEntry,
    k: usize,
    count: usize,
) -> ([f64; 3], [f64; 3]) {
    let margin = circle_array_margin(e.blend_radius as f64);
    let mut out_lo = [f64::INFINITY; 3];
    let mut out_hi = [f64::NEG_INFINITY; 3];
    for c in corners(lo, hi) {
        let q = circle_array_copy_point(c, e, k, count);
        for a in 0..3 {
            out_lo[a] = out_lo[a].min(q[a]);
            out_hi[a] = out_hi[a].max(q[a]);
        }
    }
    for a in 0..3 {
        out_lo[a] -= margin;
        out_hi[a] += margin;
    }
    (out_lo, out_hi)
}

fn expand_for_circle_array(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    let count = e.flags;
    if count <= 1 {
        return;
    }
    let radius = e.blend_radius as f64;
    let axis = e.axis_x;
    let u = e.axis_y;
    let v = e.axis_z;
    // Degenerate frame (an all-zero axis lane from an older wire): fall back
    // to a sphere about the origin big enough for any rotation of the box.
    let axis_len2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    let u_len2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let v_len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];

    // In-plane reach and axial span of the SOURCE box in the array frame.
    let mut rho_max: f64 = 0.0;
    let mut h_lo = f64::INFINITY;
    let mut h_hi = f64::NEG_INFINITY;
    for c in corners(*bmin, *bmax) {
        let rel = [c[0] - e.origin[0], c[1] - e.origin[1], c[2] - e.origin[2]];
        let qu = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2];
        let qv = rel[0] * v[0] + rel[1] * v[1] + rel[2] * v[2];
        let qh = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
        // The fold shifts inward by `radius`, so the copy's in-plane radius
        // is measured from (qu + radius, qv).
        let ru = qu + radius;
        rho_max = rho_max.max((ru * ru + qv * qv).sqrt());
        h_lo = h_lo.min(qh);
        h_hi = h_hi.max(qh);
    }
    if !rho_max.is_finite() || !h_lo.is_finite() || !h_hi.is_finite() {
        return;
    }
    let margin = circle_array_margin(radius);

    if axis_len2 < 1e-12 || u_len2 < 1e-12 || v_len2 < 1e-12 {
        let reach = rho_max + h_hi.abs().max(h_lo.abs()) + margin;
        for a in 0..3 {
            bmin[a] = e.origin[a] - reach;
            bmax[a] = e.origin[a] + reach;
        }
        return;
    }

    // The union over k of the rotated copies is contained in the solid
    // cylinder {in-plane radius <= rho_max} x {h in [h_lo, h_hi]}. Its world
    // AABB: the disc projects onto axis `a` as +-rho_max*hypot(u_a, v_a) and
    // the axial segment as the span of h*axis_a.
    for a in 0..3 {
        let disc = rho_max * (u[a] * u[a] + v[a] * v[a]).sqrt();
        let e0 = h_lo * axis[a];
        let e1 = h_hi * axis[a];
        bmin[a] = e.origin[a] - disc + e0.min(e1) - margin;
        bmax[a] = e.origin[a] + disc + e0.max(e1) + margin;
    }
}

const BEND_PLANES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

/// Deform (twist/bend) origin-aware swept AABB
/// (`prim_data._expand_bbox_for_deform_entry`).
fn expand_for_deform(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    // Transform corners into the deform's local frame.
    let axes = [e.axis_x, e.axis_y, e.axis_z];
    let origin = e.origin;
    let mut local: Vec<[f64; 3]> = Vec::with_capacity(8);
    for c in corners(*bmin, *bmax) {
        let rel = [c[0] - origin[0], c[1] - origin[1], c[2] - origin[2]];
        local.push([
            rel[0] * axes[0][0] + rel[1] * axes[0][1] + rel[2] * axes[0][2],
            rel[0] * axes[1][0] + rel[1] * axes[1][1] + rel[2] * axes[1][2],
            rel[0] * axes[2][0] + rel[1] * axes[2][1] + rel[2] * axes[2][2],
        ]);
    }
    let mut lmin = [f64::INFINITY; 3];
    let mut lmax = [f64::NEG_INFINITY; 3];
    for p in &local {
        for a in 0..3 {
            lmin[a] = lmin[a].min(p[a]);
            lmax[a] = lmax[a].max(p[a]);
        }
    }
    let axis = (e.flags.clamp(0, 2)) as usize;
    let is_twist = matches!(e.kind, ScopeKind::Twist);
    let (r0, r1) = if is_twist {
        // The two axes != the twist axis.
        let mut it = (0..3).filter(|&i| i != axis);
        (it.next().unwrap(), it.next().unwrap())
    } else {
        BEND_PLANES[axis]
    };
    let radius = local
        .iter()
        .map(|p| (p[r0] * p[r0] + p[r1] * p[r1]).sqrt())
        .fold(0.0f64, f64::max);
    let mut swept_min = lmin;
    let mut swept_max = lmax;
    for &i in &[r0, r1] {
        swept_min[i] = -radius;
        swept_max[i] = radius;
    }
    // Local swept AABB back to world.
    let mut wmin = [f64::INFINITY; 3];
    let mut wmax = [f64::NEG_INFINITY; 3];
    for c in corners(swept_min, swept_max) {
        let world = [
            origin[0] + c[0] * axes[0][0] + c[1] * axes[1][0] + c[2] * axes[2][0],
            origin[1] + c[0] * axes[0][1] + c[1] * axes[1][1] + c[2] * axes[2][1],
            origin[2] + c[0] * axes[0][2] + c[1] * axes[1][2] + c[2] * axes[2][2],
        ];
        for a in 0..3 {
            wmin[a] = wmin[a].min(world[a]);
            wmax[a] = wmax[a].max(world[a]);
        }
    }
    *bmin = wmin;
    *bmax = wmax;
}

/// Revolve (lathe) reshaped AABB (`prim_data._expand_bbox_for_revolve_entry`).
///
/// The revolve map keeps the axis coordinate and replaces the perpendicular
/// pair with (radial − offset, 0), so a surface point's radius satisfies
/// `r − offset ∈ [smin, smax]` of the child box's radial-source extent (the
/// first non-axis coordinate in XYZ order — the coordinate `op_revolve`
/// lands `r − w` on). Reachable radii: `[max(0, smin+w), smax+w]`; the
/// output box is `±R` on BOTH perpendicular axes with `R = max(0, smax+w)`,
/// axis extent kept. This is a RESHAPE — deliberately NOT a superset of the
/// child box: points of the child field off the profile half-plane do not
/// exist in the revolved output, and `smax + w ≤ 0` means no reachable
/// profile at all (degenerate box on the axis).
fn expand_for_revolve(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    let axes = [e.axis_x, e.axis_y, e.axis_z];
    let origin = e.origin;
    let mut lmin = [f64::INFINITY; 3];
    let mut lmax = [f64::NEG_INFINITY; 3];
    for c in corners(*bmin, *bmax) {
        let rel = [c[0] - origin[0], c[1] - origin[1], c[2] - origin[2]];
        let local = [
            rel[0] * axes[0][0] + rel[1] * axes[0][1] + rel[2] * axes[0][2],
            rel[0] * axes[1][0] + rel[1] * axes[1][1] + rel[2] * axes[1][2],
            rel[0] * axes[2][0] + rel[1] * axes[2][1] + rel[2] * axes[2][2],
        ];
        for a in 0..3 {
            lmin[a] = lmin[a].min(local[a]);
            lmax[a] = lmax[a].max(local[a]);
        }
    }
    let axis = (e.flags.clamp(0, 2)) as usize;
    // Radial-source coordinate: where op_revolve lands `r − w` (the first
    // non-axis coordinate in XYZ order); (r0, r1) = both perpendicular axes.
    let s = if axis == 0 { 1 } else { 0 };
    let mut it = (0..3).filter(|&i| i != axis);
    let (r0, r1) = (it.next().unwrap(), it.next().unwrap());
    let w = f64::from(e.blend_radius);
    let radius = (lmax[s] + w).max(0.0);
    let mut swept_min = lmin;
    let mut swept_max = lmax;
    for &i in &[r0, r1] {
        swept_min[i] = -radius;
        swept_max[i] = radius;
    }
    // Local swept AABB back to world.
    let mut wmin = [f64::INFINITY; 3];
    let mut wmax = [f64::NEG_INFINITY; 3];
    for c in corners(swept_min, swept_max) {
        let world = [
            origin[0] + c[0] * axes[0][0] + c[1] * axes[1][0] + c[2] * axes[2][0],
            origin[1] + c[0] * axes[0][1] + c[1] * axes[1][1] + c[2] * axes[2][1],
            origin[2] + c[0] * axes[0][2] + c[1] * axes[1][2] + c[2] * axes[2][2],
        ];
        for a in 0..3 {
            wmin[a] = wmin[a].min(world[a]);
            wmax[a] = wmax[a].max(world[a]);
        }
    }
    *bmin = wmin;
    *bmax = wmax;
}

/// Elongate (extrude) stretched AABB.
///
/// The elongate map subtracts `clamp(c, lo, len)` from the deform-local
/// axis coordinate, so every output point lies between its child position
/// and its child position shifted by the inserted window — the swept solid
/// is contained in `child ∪ (child + window·axis)`. Stretch the local axis
/// interval by the window (`[0, len]` one-sided, `[-len, len]` symmetric)
/// and corner-map back to world. Unlike revolve this is a strict SUPERSET
/// of the child box (off-window geometry rides along rigidly).
fn expand_for_elongate(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    let axes = [e.axis_x, e.axis_y, e.axis_z];
    let origin = e.origin;
    let mut lmin = [f64::INFINITY; 3];
    let mut lmax = [f64::NEG_INFINITY; 3];
    for c in corners(*bmin, *bmax) {
        let rel = [c[0] - origin[0], c[1] - origin[1], c[2] - origin[2]];
        let local = [
            rel[0] * axes[0][0] + rel[1] * axes[0][1] + rel[2] * axes[0][2],
            rel[0] * axes[1][0] + rel[1] * axes[1][1] + rel[2] * axes[1][2],
            rel[0] * axes[2][0] + rel[1] * axes[2][1] + rel[2] * axes[2][2],
        ];
        for a in 0..3 {
            lmin[a] = lmin[a].min(local[a]);
            lmax[a] = lmax[a].max(local[a]);
        }
    }
    let axis = (e.flags.clamp(0, 2)) as usize;
    let len = f64::from(e.blend_radius).max(0.0);
    lmax[axis] += len;
    if e.flip_flags == 1 {
        lmin[axis] -= len;
    }
    // Taper (rides array_smooth, <= 0 means 1): the cross-section scales
    // by up to max(1, k) about the axis through the frame origin — grow
    // both perpendicular extents by that factor (superset).
    let taper = f64::from(e.array_smooth);
    let grow = if len > 0.0 && taper > 0.0 {
        taper.max(1.0)
    } else {
        1.0
    };
    if grow > 1.0 {
        for i in 0..3 {
            if i != axis {
                // Scaling is about the deform-frame axis. Keep the union
                // of the original and scaled intervals: multiplying both
                // endpoints alone would drop the thin end whenever the
                // child box lies wholly on one side of the axis.
                lmin[i] = lmin[i].min(lmin[i] * grow);
                lmax[i] = lmax[i].max(lmax[i] * grow);
            }
        }
    }
    let mut wmin = [f64::INFINITY; 3];
    let mut wmax = [f64::NEG_INFINITY; 3];
    for c in corners(lmin, lmax) {
        let world = [
            origin[0] + c[0] * axes[0][0] + c[1] * axes[1][0] + c[2] * axes[2][0],
            origin[1] + c[0] * axes[0][1] + c[1] * axes[1][1] + c[2] * axes[2][1],
            origin[2] + c[0] * axes[0][2] + c[1] * axes[1][2] + c[2] * axes[2][2],
        ];
        for a in 0..3 {
            wmin[a] = wmin[a].min(world[a]);
            wmax[a] = wmax[a].max(world[a]);
        }
    }
    *bmin = wmin;
    *bmax = wmax;
}

/// Every source point's transverse coordinates scale between 1 and
/// 1-amount about the modifier axis. Mapping both scale extrema for every
/// corner encloses shrinking, widening and offset source boxes alike.
fn expand_for_taper(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    if e.blend_radius == 0.0 {
        return;
    }
    let axis = e.flags.clamp(0, 2) as usize;
    let axes = [e.axis_x, e.axis_y, e.axis_z];
    let mut out_min = [f64::INFINITY; 3];
    let mut out_max = [f64::NEG_INFINITY; 3];
    for c in corners(*bmin, *bmax) {
        let rel: [f64; 3] = std::array::from_fn(|k| c[k] - e.origin[k]);
        let local: [f64; 3] = std::array::from_fn(|a| (0..3).map(|k| rel[k] * axes[a][k]).sum());
        for scale in [1.0, 1.0 - f64::from(e.blend_radius).clamp(-1.0, 0.99)] {
            let q: [f64; 3] =
                std::array::from_fn(|a| local[a] * if a == axis { 1.0 } else { scale });
            for k in 0..3 {
                let world = e.origin[k] + (0..3).map(|a| q[a] * axes[a][k]).sum::<f64>();
                out_min[k] = out_min[k].min(world);
                out_max[k] = out_max[k].max(world);
            }
        }
    }
    *bmin = out_min;
    *bmax = out_max;
}

/// Largest distance from `origin` to a corner of the world-space box.
///
/// A path sweep rotates its child section about HOME, so its source reach is
/// measured about that point rather than about the AABB centre.
fn box_corner_radius_about(bmin: [f64; 3], bmax: [f64; 3], origin: [f64; 3]) -> f64 {
    let mut d = [0.0; 3];
    for a in 0..3 {
        d[a] = (bmin[a] - origin[a]).abs().max((bmax[a] - origin[a]).abs());
    }
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Union one path-sweep section cube into the accumulated world box.
fn expand_for_path_location(
    bmin: &mut [f64; 3],
    bmax: &mut [f64; 3],
    base_radius: f64,
    loc: &ScopeEntry,
) {
    let r = base_radius + f64::from(loc.blend_radius.max(0.0));
    for a in 0..3 {
        bmin[a] = bmin[a].min(loc.origin[a] - r);
        bmax[a] = bmax[a].max(loc.origin[a] + r);
    }
}

/// Fail-safe for hand-built or decoded legacy scope lists where every path
/// slot used `PathSweep` and no explicit `PathSweepHome` delimiter exists.
///
/// Canonical old lists included HOME among these entries, but its bytes can be
/// indistinguishable from a path node. Taking the largest child-corner radius
/// about ANY entry therefore covers whichever one was HOME (at the cost of a
/// deliberately loose box for a long path). Flush before crossing another
/// scope so this fallback still respects innermost-first composition order.
fn flush_legacy_path_locations(
    bmin: &mut [f64; 3],
    bmax: &mut [f64; 3],
    path_nodes: &mut Vec<&ScopeEntry>,
) {
    if path_nodes.is_empty() {
        return;
    }
    let child_min = *bmin;
    let child_max = *bmax;
    let base_radius = path_nodes
        .iter()
        .map(|loc| box_corner_radius_about(child_min, child_max, loc.origin))
        .fold(0.0f64, f64::max);
    for loc in path_nodes.drain(..).rev() {
        expand_for_path_location(bmin, bmax, base_radius, loc);
    }
}

/// 4×4 from a scope entry's `(axis_x, axis_y, axis_z, origin)` columns.
/// Row-major access via `m[row][col]`; stored row-major here.
fn origin_matrix(e: &ScopeEntry) -> [[f64; 4]; 4] {
    [
        [e.axis_x[0], e.axis_y[0], e.axis_z[0], e.origin[0]],
        [e.axis_x[1], e.axis_y[1], e.axis_z[1], e.origin[1]],
        [e.axis_x[2], e.axis_y[2], e.axis_z[2], e.origin[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mul_point(m: &[[f64; 4]; 4], p: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Invert a 4×4 (row-major) via nalgebra; `None` if singular (matches the v3
/// `Identity(4)` fallback only when used as origin_matrix_inv → caller returns
/// early, leaving the bbox unexpanded, matching `expand_bbox_for_mirror`).
fn invert4(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    use nalgebra::Matrix4;
    let mat = Matrix4::new(
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1],
        m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3],
    );
    mat.try_inverse().map(|inv| {
        let mut out = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = inv[(r, c)];
            }
        }
        out
    })
}

/// The uniform per-axis pad `expand_chain_bbox` adds around the prim AABB union
/// for smooth-boolean blends (`max(blend + blend_smooth)` over smooth ops — the
/// chamfer fix) and emboss (`|strength|*2 + emboss_radius + emboss_inner_radius`,
/// cumulative per emboss modifier). Exposed so the brick smart-cap can recover
/// the CORE (un-padded) bbox for its shell-surface estimate — measuring the
/// shell area on the already-padded bbox double-counts the blend and coarsens
/// simple blended chains far past their real bake cost.
#[must_use]
pub fn chain_bbox_pad(modifiers: &[RawModifier]) -> f64 {
    let mut max_union_blend = 0.0f64;
    for m in modifiers {
        if is_smooth_op(m.operation) {
            let reach = m.blend as f64 + m.blend_smooth as f64;
            max_union_blend = max_union_blend.max(reach);
        }
    }
    let mut pad = max_union_blend;
    for m in modifiers {
        if m.modifier_type == MOD_EMBOSS {
            let strength = (m.blend as f64).abs();
            let emboss_expand =
                strength * 2.0 + m.emboss_radius as f64 + m.emboss_inner_radius as f64;
            if emboss_expand > 0.0 {
                pad += emboss_expand;
            }
        }
        // Carve: a positive offset (the spare emboss_radius float on a
        // boolean) widens the target's sublevel by exactly that much
        // beyond the prim-union box (the smooth reach is already covered
        // by the `is_smooth_op` loop). Cumulative like emboss: stacked
        // carves stack their reach. Classic booleans carry offset 0 —
        // no pad change.
        if m.modifier_type == MOD_BOOLEAN {
            let off = (m.emboss_radius as f64).max(0.0);
            if off > 0.0 {
                pad += off;
            }
        }
    }
    pad
}

/// The `expanded` flag [`expand_chain_bbox`] returns — a positive uniform
/// smooth/emboss/carve pad, or any scope — without running the expansion. It
/// reads the modifiers and scopes only, never the prims, so a
/// topology-preserving primitive patch cannot change it.
#[must_use]
pub fn chain_bbox_expanded(modifiers: &[RawModifier], scopes: &[ScopeEntry]) -> bool {
    chain_bbox_pad(modifiers) > 0.0 || !scopes.is_empty()
}

/// THE chain bbox expansion. `scopes` is the `instruction_mirrors` list
/// in OUTERMOST-FIRST order (as `compile_instructions` emits it); the
/// innermost-first expansion iterates it reversed. The shared render==convert
/// ==bake authority.
#[must_use]
pub fn expand_chain_bbox(
    prims: &[PrimIR],
    modifiers: &[RawModifier],
    scopes: &[ScopeEntry],
) -> ChainBbox {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in prims {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p.bbox_min[a] as f64);
            bmax[a] = bmax[a].max(p.bbox_max[a] as f64);
        }
    }
    let mut expanded = false;

    // 2+3. Uniform smooth-boolean + emboss pad (see `chain_bbox_pad`).
    let pad = chain_bbox_pad(modifiers);
    if pad > 0.0 {
        expanded = true;
        for a in 0..3 {
            bmin[a] -= pad;
            bmax[a] += pad;
        }
    }

    // Array/mirror/circle/deform synthesize geometry outside per-prim AABBs.
    if !scopes.is_empty() {
        expanded = true;
    }

    // 4. scopes innermost-first (= reversed outermost-first list).
    let (nmin, nmax, lattice_pad) = expand_box_for_scopes_with_pad(bmin, bmax, scopes, true);
    (bmin, bmax) = (nmin, nmax);

    ChainBbox {
        min: [
            floor_to_f32(bmin[0]),
            floor_to_f32(bmin[1]),
            floor_to_f32(bmin[2]),
        ],
        max: [
            ceil_to_f32(bmax[0]),
            ceil_to_f32(bmax[1]),
            ceil_to_f32(bmax[2]),
        ],
        expanded,
        lattice_pad: [
            lattice_pad[0] as f32,
            lattice_pad[1] as f32,
            lattice_pad[2] as f32,
        ],
    }
}

/// Expand one f64 world AABB through a captured point-scope path, returning it
/// with the summed per-axis LATTICE pad the walk applied (zero when no cage
/// contributed) — the chain-bbox caller stores it so sizing deflation inverts
/// the inflation exactly.
///
/// `scopes` is OUTERMOST-FIRST, matching the canonical tape's active scope
/// order; inverse images are applied innermost-first. Bounds analysis inflates
/// a leaf sublevel in field space before calling this function, so it passes
/// `include_array_smooth=false` after accounting for N-way smoothing in the
/// leaf term. Legacy callers pass `true` to retain the historical `2*k` pad.
pub fn expand_box_for_scopes_with_pad(
    bmin: [f64; 3],
    bmax: [f64; 3],
    scopes: &[ScopeEntry],
    include_array_smooth: bool,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    // The full compiled table contains sibling copy frames. Applying all of
    // them sequentially is not an expression bound; only captured occurrence
    // paths may transfer a FieldFrame.
    if scopes
        .iter()
        .any(|s| matches!(s.kind, ScopeKind::FieldFrame { .. }))
    {
        return ([f64::NAN; 3], [f64::NAN; 3], [f64::NAN; 3]);
    }
    expand_box_for_scope_path(bmin, bmax, scopes.iter(), include_array_smooth)
}

/// [`expand_box_for_scopes_with_pad`] over any OUTERMOST-FIRST run of borrowed
/// entries, so the bounds analyzer can walk a term's captured slot path
/// straight through the scope table instead of copying each entry out first.
pub(crate) fn expand_box_for_scope_path<'a>(
    mut bmin: [f64; 3],
    mut bmax: [f64; 3],
    scopes: impl DoubleEndedIterator<Item = &'a ScopeEntry>,
    include_array_smooth: bool,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let mut lattice_pad = [0.0f64; 3];
    // Path nodes buffer until their HOME arrives. The canonical scope list is
    // outermost-first as [home, node0, ...], so the reversed walk sees the
    // nodes first. Delaying their expansion gives every sweep group ONE child
    // snapshot while still resetting between nested/adjacent sweeps.
    let mut path_nodes: Vec<&ScopeEntry> = Vec::new();
    // Lattice payload entries (bit 6) buffered until their HEAD arrives —
    // the list is outermost-first with each cage's head BEFORE its payload,
    // so the reversed walk sees payload first. The buffer resets per head.
    let mut lattice_payload: Vec<&ScopeEntry> = Vec::new();
    for e in scopes.rev() {
        // Old serialized/hand-built scopes used PathSweep for HOME too. If
        // such an unmarked run reaches another scope, flush it BEFORE that
        // outer scope is applied instead of carrying it across the boundary.
        if !matches!(e.kind, ScopeKind::PathSweep | ScopeKind::PathSweepHome) {
            flush_legacy_path_locations(&mut bmin, &mut bmax, &mut path_nodes);
        }
        match e.kind {
            ScopeKind::FieldFrame { .. } => {
                let Some((lo, hi)) = field_frame_bounds(bmin, bmax, e) else {
                    return ([f64::NAN; 3], [f64::NAN; 3], [f64::NAN; 3]);
                };
                bmin = lo;
                bmax = hi;
            }
            // Twist/Bend share the origin-aware swept-AABB path (v3 `is_deform`),
            // which is the `if` branch — NO trailing array-smooth pad.
            ScopeKind::Twist | ScopeKind::Bend => expand_for_deform(&mut bmin, &mut bmax, e),
            ScopeKind::Taper => expand_for_taper(&mut bmin, &mut bmax, e),
            // The node run is expanded as a group when its HOME appears.
            ScopeKind::PathSweep => path_nodes.push(e),
            ScopeKind::PathSweepHome => {
                // Radius is about the HOME/path axis, not about the child
                // AABB's centre. That distinction is load-bearing for an
                // off-centre profile: the sweep re-orients the section about
                // the path, so its centre offset can land on any transverse
                // world axis. The farthest AABB corner is a sound source
                // radius.
                let base_radius = box_corner_radius_about(bmin, bmax, e.origin);

                // Include the home location itself (the historical bound did)
                // and every buffered fence node, all from the SAME child
                // radius so nodes cannot compound one another.
                for loc in std::iter::once(e).chain(path_nodes.drain(..).rev()) {
                    expand_for_path_location(&mut bmin, &mut bmax, base_radius, loc);
                }
            }
            // Revolve RESHAPES the box (profile radial reach swept 360°).
            ScopeKind::Revolve => expand_for_revolve(&mut bmin, &mut bmax, e),
            // Elongate STRETCHES the box along the deform axis (superset).
            ScopeKind::Elongate => expand_for_elongate(&mut bmin, &mut bmax, e),
            // Array/circle/mirror are the v3 `else` branch — followed by the
            // array-smooth pad.
            ScopeKind::CircleArray => {
                expand_for_circle_array(&mut bmin, &mut bmax, e);
                if include_array_smooth {
                    apply_array_smooth(&mut bmin, &mut bmax, e);
                }
            }
            ScopeKind::Array => {
                expand_for_array(&mut bmin, &mut bmax, e);
                if include_array_smooth {
                    apply_array_smooth(&mut bmin, &mut bmax, e);
                }
            }
            ScopeKind::Mirror => {
                expand_for_mirror(&mut bmin, &mut bmax, e);
                if include_array_smooth {
                    apply_array_smooth(&mut bmin, &mut bmax, e);
                }
            }
            // A planar cut only removes material (smooth-intersect overrun is
            // 0 for every profile — see booleans.rs chamfer_extent_tests), so
            // the accumulated box needs no expansion.
            ScopeKind::Bisect | ScopeKind::Infill => {}
            // Lattice cage: the blended warp moves nothing further than the
            // max control displacement — but a box far from the DISPLACED
            // controls moves far less, and the difference decides whether a
            // boolean operand under a stretched cage refines a thin shell
            // or the entire chain (the pool-wall / edit-cost class). Payload
            // entries (flip_flags bit 6; world displacement vectors in the
            // geometry lanes, u-fastest) buffer until the head arrives; the
            // head then inflates the box by the max displacement of the
            // controls whose basis support actually reaches it (overshoot
            // included), clamped by the global bound in `array_smooth`.
            // With no payload in the path (hand-built fixtures, legacy
            // callers) the flat global bound applies unchanged.
            ScopeKind::Lattice => {
                if e.flip_flags & 64 != 0 {
                    lattice_payload.push(e);
                } else {
                    let global = f64::from(e.array_smooth.max(0.0));
                    // The reversed walk buffered the payload back-to-front;
                    // restore list order so lane indexing reads control
                    // (i, j, k) from the entry the marshal packed it into.
                    lattice_payload.reverse();
                    let d = lattice_box_displacement_bound(e, &lattice_payload, bmin, bmax).map_or(
                        [global; 3],
                        |tight| {
                            [
                                tight[0].min(global),
                                tight[1].min(global),
                                tight[2].min(global),
                            ]
                        },
                    );
                    lattice_payload.clear();
                    for a in 0..3 {
                        if d[a] > 0.0 {
                            bmin[a] -= d[a];
                            bmax[a] += d[a];
                            lattice_pad[a] += d[a];
                        }
                    }
                }
            }
        }
    }
    // Also cover an outermost orphan/legacy run that reaches EOF.
    flush_legacy_path_locations(&mut bmin, &mut bmax, &mut path_nodes);
    (bmin, bmax, lattice_pad)
}

/// Preimage of the actual stored query `R^T (p-t)`. Stored f32 columns are
/// close to a proper rotation, but using R itself as the inverse can shrink a
/// bound after quantization. This transfer inverts that exact stored matrix.
fn field_frame_bounds(
    lo: [f64; 3],
    hi: [f64; 3],
    frame: &ScopeEntry,
) -> Option<([f64; 3], [f64; 3])> {
    use nalgebra::{Matrix3, Vector3};
    let r = Matrix3::from_columns(&[
        Vector3::from(frame.axis_x),
        Vector3::from(frame.axis_y),
        Vector3::from(frame.axis_z),
    ]);
    let gram = r.transpose() * r;
    if (0..3).any(|a| {
        (0..3).any(|b| {
            (gram[(a, b)] - if a == b { 1.0 } else { 0.0 }).abs() > 16.0 * f64::from(f32::EPSILON)
        })
    }) || (r.determinant() - 1.0).abs() > 32.0 * f64::from(f32::EPSILON)
    {
        return None;
    }
    let forward = r.transpose().try_inverse()?;
    if forward
        .iter()
        .chain(frame.origin.iter())
        .any(|v| !v.is_finite())
    {
        return None;
    }
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let q = Vector3::from(std::array::from_fn::<_, 3, _>(|a| {
            if corner & (1 << a) == 0 {
                lo[a]
            } else {
                hi[a]
            }
        }));
        let p = forward * q + Vector3::from(frame.origin);
        for a in 0..3 {
            if !p[a].is_finite() {
                return None;
            }
            // Cover the f64 inverse/product error before final directed f32
            // rounding, without an absolute model-unit epsilon or unit floor.
            let error = 32.0
                * f64::EPSILON
                * (frame.origin[a].abs()
                    + (0..3).map(|j| (forward[(a, j)] * q[j]).abs()).sum::<f64>());
            minimum[a] = minimum[a].min(p[a] - error);
            maximum[a] = maximum[a].max(p[a] + error);
        }
    }
    Some((minimum, maximum))
}

/// Max displacement the cage can apply to any point of the world AABB —
/// the PER-BOX refinement of the flat `d_max` bound: only controls whose
/// 4-tap basis support overlaps the box's (clamped) grid range can move
/// its points, so a box far from the dragged controls inflates by ~their
/// (zero) displacement instead of the global maximum. Cardinal-family
/// basis overshoot compounds per axis (1.355 for Blender Cardinal,
/// 1.25 for Catmull-Rom), matching the marshal's global bound. `None`
/// when the payload is absent or does not
/// match the head's resolution — the caller then applies the flat bound.
pub fn lattice_box_displacement_bound(
    head: &ScopeEntry,
    payload: &[&ScopeEntry],
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> Option<[f64; 3]> {
    let n = [
        (head.flags & 0xff) as usize,
        ((head.flags >> 8) & 0xff) as usize,
        ((head.flags >> 16) & 0xff) as usize,
    ];
    let count = n[0].checked_mul(n[1])?.checked_mul(n[2])?;
    if count == 0 || payload.len() * 4 < count {
        return None;
    }
    if bmin
        .iter()
        .chain(bmax.iter())
        .any(|v| !v.is_finite() || v.abs() > 1.0e30)
    {
        return None; // far-field / degenerate box: flat bound
    }

    // Box range in CAGE coords ([-0.5, 0.5] across the cage): rows are the
    // inverse-frame rows, so the AABB maps via center + abs-row extents.
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let half = [
        0.5 * (bmax[0] - bmin[0]).max(0.0),
        0.5 * (bmax[1] - bmin[1]).max(0.0),
        0.5 * (bmax[2] - bmin[2]).max(0.0),
    ];
    let rows = [head.axis_x, head.axis_y, head.axis_z];
    let rel = [
        center[0] - head.origin[0],
        center[1] - head.origin[1],
        center[2] - head.origin[2],
    ];
    let mut lo_ctl = [0usize; 3];
    let mut hi_ctl = [0usize; 3];
    for j in 0..3 {
        let c = rows[j][0] * rel[0] + rows[j][1] * rel[1] + rows[j][2] * rel[2];
        let ext =
            rows[j][0].abs() * half[0] + rows[j][1].abs() * half[1] + rows[j][2].abs() * half[2];
        // Cage coord -> grid coord, CLAMPED (the kernels clamp the basis
        // outside the cage, so exterior boxes answer to the face controls).
        let steps = (n[j].max(1) - 1) as f64;
        let g_lo = ((c - ext + 0.5) * steps).clamp(0.0, steps);
        let g_hi = ((c + ext + 0.5) * steps).clamp(0.0, steps);
        // 4-tap support window: grid position g reads controls
        // floor(g)-1 ..= floor(g)+2.
        lo_ctl[j] = (g_lo.floor() as isize - 1).max(0) as usize;
        hi_ctl[j] = ((g_hi.floor() as isize + 2).max(0) as usize).min(n[j] - 1);
    }

    let lane = |idx: usize| -> Option<[f64; 3]> {
        let e = payload.get(idx / 4)?;
        Some(match idx % 4 {
            0 => e.origin,
            1 => e.axis_x,
            2 => e.axis_y,
            _ => e.axis_z,
        })
    };
    // PER-AXIS, not the euclidean magnitude: the warp displacement at a point
    // is `lambda * sum_ijk w_ijk * d_ijk` with `sum |w| <= overshoot`, so each
    // axis is bounded by that axis's own max control displacement. A cage that
    // stretches along ONE axis then inflates the box along that axis only —
    // the euclidean bound applied isotropically padded the other two by the
    // full magnitude, and that empty padding is what drove the brick page-cell
    // estimate (and with it the anti-TDR cap's voxel coarsening).
    let mut max_abs = [0.0f64; 3];
    for k in lo_ctl[2]..=hi_ctl[2] {
        for j in lo_ctl[1]..=hi_ctl[1] {
            for i in lo_ctl[0]..=hi_ctl[0] {
                let d = lane(i + j * n[0] + k * n[0] * n[1])?;
                for a in 0..3 {
                    max_abs[a] = max_abs[a].max(d[a].abs());
                }
            }
        }
    }
    // Per-axis L1 basis bound at t=.5.  For the cardinal-family basis it
    // is 1 + fc/2: Blender Cardinal has fc=.71; Catmull-Rom has fc=.5.
    let mut overshoot = 1.0f64;
    for shift in [0, 2, 4] {
        let code = (head.flip_flags >> shift) & 0x3;
        overshoot *= match code {
            1 => 1.355,
            3 => 1.25,
            _ => 1.0,
        };
    }
    Some([
        max_abs[0] * overshoot,
        max_abs[1] * overshoot,
        max_abs[2] * overshoot,
    ])
}

/// Smooth-union between array copies inflates the surface by up to `k`
/// (the v3 `arr_smooth * 2.0` pad applied after array/mirror/circle).
fn apply_array_smooth(bmin: &mut [f64; 3], bmax: &mut [f64; 3], e: &ScopeEntry) {
    if e.array_smooth > 0.0 {
        let pad = e.array_smooth as f64 * 2.0;
        for a in 0..3 {
            bmin[a] -= pad;
            bmax[a] += pad;
        }
    }
}

mod replicate;
pub use replicate::{
    replicate_box_for_scopes, replicate_box_images, scopes_replicable, MAX_REPLICATE_IMAGES,
};

#[cfg(test)]
mod replicate_tests;
