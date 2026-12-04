// SDF primitive functions for single-point evaluation.
// Ported from Python/NumPy (convert/sdf_eval/primitives.py, deleted in e52b0ee)

use crate::math_helpers::{clamp, smax, CHAMFER_CORNER, INV_SQRT2};
use crate::profiles::{is_custom_profile, profile_max};
use std::f64::consts::PI;

// Primitive type constants — single source of truth in `schema`.
pub use eas3l_schema::primitives::{
    PRIM_BOX, PRIM_CAPSULE, PRIM_CONE, PRIM_CURVE, PRIM_CURVE_RAIL, PRIM_CURVE_REVOLVE,
    PRIM_CURVE_TUBE, PRIM_CYLINDER, PRIM_MESH, PRIM_NGON, PRIM_OBLONG, PRIM_PRISM, PRIM_SCREW,
    PRIM_SPHERE, PRIM_TEXT, PRIM_TORUS, PRIM_TRAPEZOID,
};

mod screw;
pub use screw::{screw_rows_f64, sd_screw};

mod curve_rail;
pub use curve_rail::{
    rail_section_distance, rail_section_distance_slid, sd_curve_rail, RAIL_TUBE_PAD,
};

mod tapered_box;
pub use tapered_box::sd_tapered_box;

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// 2D chamfer distance for orthogonal surfaces (90 degree angle).
///
/// `dpos`: exterior components `[max(q0, 0), max(q1, 0)]`.
/// `c`: chamfer size (rounding).
/// `s`: smooth radius for blending edges.
#[inline]
pub fn sd_rounded_chamfer_2d(dpos: [f64; 2], c: f64, s: f64) -> f64 {
    let chamfer_dist = (dpos[0] + dpos[1]) * INV_SQRT2;

    if s < 0.001 {
        // Pure chamfer - hard max
        return dpos[0].max(dpos[1]).max(chamfer_dist);
    }

    // When smooth >= half the chamfer size, transitions dominate so use pure round
    if s >= c * 0.5 {
        return (dpos[0] * dpos[0] + dpos[1] * dpos[1]).sqrt();
    }

    // Smooth chamfer - blend edges with smax
    smax(smax(dpos[0], dpos[1], s), chamfer_dist, s)
}

// ---------------------------------------------------------------------------
// Primitive SDF functions
// ---------------------------------------------------------------------------

/// Sphere SDF: distance to sphere of radius `r` centred at origin.
#[inline]
pub fn sd_sphere(p: [f64; 3], r: f64) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r
}

/// Box SDF with rounding support.
///
/// `b`: half-extents.
/// `rounding_type`: 0=L2 (round), 1=L1 (chamfer), 2=L4 (sharp), 3=L3 (cubic), 4=L8 (circular).
#[inline]
pub fn sd_box(
    p: [f64; 3],
    b: [f64; 3],
    rounding: f64,
    rounding_type: f64,
    smooth_radius: f64,
) -> f64 {
    // No rounding: standard box SDF
    if rounding < 0.0001 {
        let qx = p[0].abs() - b[0];
        let qy = p[1].abs() - b[1];
        let qz = p[2].abs() - b[2];
        let interior = qx.max(qy.max(qz)).min(0.0);
        let qpx = qx.max(0.0);
        let qpy = qy.max(0.0);
        let qpz = qz.max(0.0);
        return interior + (qpx * qpx + qpy * qpy + qpz * qpz).sqrt();
    }

    if is_custom_profile(rounding_type) {
        let dx = p[0].abs() - b[0];
        let dy = p[1].abs() - b[1];
        let dz = p[2].abs() - b[2];
        let xy = profile_max(dx, dy, rounding, rounding_type, smooth_radius);
        let yz = profile_max(dy, dz, rounding, rounding_type, smooth_radius);
        let xz = profile_max(dx, dz, rounding, rounding_type, smooth_radius);
        return xy.max(yz).max(xz);
    }

    let qx = p[0].abs() - b[0] + rounding;
    let qy = p[1].abs() - b[1] + rounding;
    let qz = p[2].abs() - b[2] + rounding;

    let interior = qx.max(qy.max(qz)).min(0.0);

    let qpx = qx.max(0.0);
    let qpy = qy.max(0.0);
    let qpz = qz.max(0.0);

    // Sort components for exterior distance
    let a = qpx.min(qpy.min(qpz)); // smallest
    let c = qpx.max(qpy.max(qpz)); // largest
    let m = qpx + qpy + qpz - a - c; // middle

    if rounding_type > 3.5 {
        // Circular - L8 norm
        let x2 = qpx * qpx;
        let y2 = qpy * qpy;
        let z2 = qpz * qpz;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        let z4 = z2 * z2;
        return interior + (x4 * x4 + y4 * y4 + z4 * z4).sqrt().sqrt().sqrt() - rounding;
    }

    if rounding_type > 2.5 {
        // Cubic - L3 norm
        let x3 = qpx * qpx * qpx;
        let y3 = qpy * qpy * qpy;
        let z3 = qpz * qpz * qpz;
        return interior + (x3 + y3 + z3).cbrt() - rounding;
    }

    if rounding_type > 1.5 {
        // Sharp - L4 supercircle norm
        let x2 = qpx * qpx;
        let y2 = qpy * qpy;
        let z2 = qpz * qpz;
        return interior + (x2 * x2 + y2 * y2 + z2 * z2).sqrt().sqrt() - rounding;
    }

    if rounding_type < 0.5 {
        // Pure round - L2 norm
        return interior + (qpx * qpx + qpy * qpy + qpz * qpz).sqrt() - rounding;
    }

    // Chamfer mode - edge bevels + corner triangles
    let corner3 = (a + m + c) * CHAMFER_CORNER;

    if smooth_radius < 0.001 {
        // Pure chamfer - hard max
        let edge2 = (c + m) * INV_SQRT2;
        return interior + c.max(edge2.max(corner3)) - rounding;
    }

    if smooth_radius >= rounding * 0.5 {
        // Smooth dominates, use pure round
        return interior + (qpx * qpx + qpy * qpy + qpz * qpz).sqrt() - rounding;
    }

    // Smooth chamfer - blend individual edge planes for smooth triangle tips
    let exy = (qpx + qpy) * INV_SQRT2;
    let eyz = (qpy + qpz) * INV_SQRT2;
    let exz = (qpx + qpz) * INV_SQRT2;
    let edge2 = smax(exy, smax(eyz, exz, smooth_radius), smooth_radius);
    let exterior = smax(c, smax(edge2, corner3, smooth_radius), smooth_radius);
    interior + exterior - rounding
}

/// Cylinder SDF along Z axis.
///
/// `r`: cylinder radius, `h`: half-height.
#[inline]
pub fn sd_cylinder(
    p: [f64; 3],
    r: f64,
    h: f64,
    rounding: f64,
    rounding_type: f64,
    smooth_radius: f64,
) -> f64 {
    let r_xy = (p[0] * p[0] + p[1] * p[1]).sqrt();

    // No rounding: standard capped cylinder SDF
    if rounding < 0.0001 {
        let dx = r_xy - r;
        let dy = p[2].abs() - h;
        let interior = dx.max(dy).min(0.0);
        let dpx = dx.max(0.0);
        let dpy = dy.max(0.0);
        return interior + (dpx * dpx + dpy * dpy).sqrt();
    }

    if is_custom_profile(rounding_type) {
        return profile_max(
            r_xy - r,
            p[2].abs() - h,
            rounding,
            rounding_type,
            smooth_radius,
        );
    }

    let dx = r_xy - r + rounding;
    let dy = p[2].abs() - h + rounding;

    let interior = dx.max(dy).min(0.0);
    let dpx = dx.max(0.0);
    let dpy = dy.max(0.0);

    if rounding_type > 3.5 {
        // Circular - L8 norm (2D)
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return interior + (x4 * x4 + y4 * y4).sqrt().sqrt().sqrt() - rounding;
    }

    if rounding_type > 2.5 {
        // Cubic - L3 norm (2D)
        let x3 = dpx * dpx * dpx;
        let y3 = dpy * dpy * dpy;
        return interior + (x3 + y3).cbrt() - rounding;
    }

    if rounding_type > 1.5 {
        // Sharp - L4 supercircle norm (2D)
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return interior + (x2 * x2 + y2 * y2).sqrt().sqrt() - rounding;
    }

    if rounding_type < 0.5 {
        // Pure round
        return interior + (dpx * dpx + dpy * dpy).sqrt() - rounding;
    }

    // Chamfer with optional smooth - use 2D rounded chamfer
    interior + sd_rounded_chamfer_2d([dpx, dpy], rounding, smooth_radius) - rounding
}

/// Capped cone (frustum) SDF.
///
/// Trapezoid-style approach: perpendicular distances to original cone faces,
/// shrunk frustum for closest-point exterior distance.
///
/// `h`: half-height, `r1`: bottom radius, `r2`: top radius.
#[inline]
pub fn sd_cone(
    p: [f64; 3],
    h: f64,
    r1: f64,
    r2: f64,
    rounding: f64,
    rounding_type: f64,
    smooth_radius: f64,
    cone_n_x: f64,
    cone_n_y: f64,
) -> f64 {
    let q_r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let q_z = p[2];

    // No rounding: standard IQ capped cone SDF
    if rounding < 0.0001 {
        let k1x = r2;
        let k1y = h;
        let k2x = r2 - r1;
        let k2y = 2.0 * h;
        let k2_dot = k2x * k2x + k2y * k2y;

        let r_cap = if q_z < 0.0 { r1 } else { r2 };
        let ca_x = q_r - q_r.min(r_cap);
        let ca_y = q_z.abs() - h;
        let d2_ca = ca_x * ca_x + ca_y * ca_y;

        let k1mq_x = k1x - q_r;
        let k1mq_y = k1y - q_z;
        let t = clamp((k1mq_x * k2x + k1mq_y * k2y) / k2_dot.max(1e-20), 0.0, 1.0);
        let cb_x = q_r - k1x + t * k2x;
        let cb_y = q_z - k1y + t * k2y;
        let d2_cb = cb_x * cb_x + cb_y * cb_y;

        let d2_min = d2_ca.min(d2_cb);
        let s = if cb_x < 0.0 && ca_y < 0.0 { -1.0 } else { 1.0 };
        return s * d2_min.sqrt();
    }

    // Perpendicular signed distances to original faces (+ rounding offset)
    let d_cone = (q_r - r1) * cone_n_x + (q_z - (-h)) * cone_n_y + rounding;
    let d_cap = q_z.abs() - h + rounding;

    if is_custom_profile(rounding_type) {
        return profile_max(
            d_cone - rounding,
            d_cap - rounding,
            rounding,
            rounding_type,
            smooth_radius,
        );
    }

    // Interior (exact for convex polytope)
    let interior = d_cone.max(d_cap).min(0.0);

    // Slant length for frustum shrinking
    let k2x = r2 - r1;
    let k2y = 2.0 * h;
    let l = (k2x * k2x + k2y * k2y).sqrt();

    // Perpendicular-shrunk frustum
    let hr = (h - rounding).max(0.001);
    let r1s = (r1 - rounding * (l + r1 - r2) / (2.0 * h)).max(0.001);
    let r2s = (r2 - rounding * (l + r2 - r1) / (2.0 * h)).max(0.0);

    // Closest point on shrunk frustum (IQ formula with perpendicular-shrunk radii)
    let k1x = r2s;
    let k1y = hr;
    let k2x_s = r2s - r1s;
    let k2y_s = 2.0 * hr;
    let k2_dot = k2x_s * k2x_s + k2y_s * k2y_s;

    let r_cap = if q_z < 0.0 { r1s } else { r2s };
    let ca_x = q_r - q_r.min(r_cap);
    let ca_y = q_z.abs() - hr;
    let d2_ca = ca_x * ca_x + ca_y * ca_y;

    let k1mq_x = k1x - q_r;
    let k1mq_y = k1y - q_z;
    let t = clamp(
        (k1mq_x * k2x_s + k1mq_y * k2y_s) / k2_dot.max(1e-20),
        0.0,
        1.0,
    );
    let cb_x = q_r - k1x + t * k2x_s;
    let cb_y = q_z - k1y + t * k2y_s;
    let d2_cb = cb_x * cb_x + cb_y * cb_y;

    let d2_min = d2_ca.min(d2_cb);

    if interior < 0.0 {
        // Interior: L2 distance (same for all rounding profiles)
        let mut result = -d2_min.sqrt() - rounding;
        // Sharp tip fix
        if r2 < 0.001 {
            let raw_cone = d_cone.max(d_cap) - rounding;
            result = result.max(raw_cone);
        }
        return result;
    }

    // Exterior
    let result;
    if rounding_type > 3.5 {
        // L8 circular on perpendicular face distances
        let e_cap = d_cap.max(0.0);
        let e_cone = d_cone.max(0.0);
        let x2 = e_cap * e_cap;
        let y2 = e_cone * e_cone;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        result = (x4 * x4 + y4 * y4).sqrt().sqrt().sqrt() - rounding;
    } else if rounding_type > 2.5 {
        // L3 cubic on perpendicular face distances
        let e_cap = d_cap.max(0.0);
        let e_cone = d_cone.max(0.0);
        let x3 = e_cap * e_cap * e_cap;
        let y3 = e_cone * e_cone * e_cone;
        result = (x3 + y3).cbrt() - rounding;
    } else if rounding_type > 1.5 {
        // L4: supercircle on perpendicular face distances
        let e_cap = d_cap.max(0.0);
        let e_cone = d_cone.max(0.0);
        let x2 = e_cap * e_cap;
        let y2 = e_cone * e_cone;
        result = (x2 * x2 + y2 * y2).sqrt().sqrt() - rounding;
    } else if rounding_type < 0.5 {
        // L2 round: Euclidean distance to shrunk frustum
        result = d2_min.sqrt() - rounding;
    } else {
        // Chamfer - angle-aware factor using original cone geometry
        let e_cap = d_cap.max(0.0);
        let e_cone = d_cone.max(0.0);

        // cap normal depends on which cap we are near
        let cap_ny = if q_z < 0.0 { -1.0 } else { 1.0 };
        // cap_n = [0, cap_ny], cone_n = [cone_n_x, cone_n_y]
        let cos_angle = cap_ny * cone_n_y; // dot of [0, cap_ny] and [cone_n_x, cone_n_y]
        let cos_half_angle = ((1.0 + cos_angle) * 0.5).sqrt();
        let chamfer_factor = (0.5 / cos_half_angle.max(0.001)).min(f64::MAX);
        let chamfer_dist = (e_cap + e_cone) * chamfer_factor;

        if smooth_radius < 0.001 {
            result = e_cap.max(e_cone).max(chamfer_dist) - rounding;
        } else {
            result = smax(
                smax(e_cap, e_cone, smooth_radius),
                chamfer_dist,
                smooth_radius,
            ) - rounding;
        }
    }

    // Sharp tip: when r2=0, clip with raw cone to keep tip unrounded
    if r2 < 0.001 {
        let raw_cone = d_cone.max(d_cap) - rounding;
        return result.max(raw_cone);
    }

    result
}

/// Torus SDF. Major radius on XZ plane, spun around Y axis.
#[inline]
pub fn sd_torus(p: [f64; 3], major_r: f64, minor_r: f64) -> f64 {
    let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt() - major_r;
    (r_xz * r_xz + p[1] * p[1]).sqrt() - minor_r
}

/// Capsule SDF along Z axis.
#[inline]
pub fn sd_capsule(p: [f64; 3], r: f64, h: f64) -> f64 {
    let clamped_z = p[2] - clamp(p[2], -h, h);
    (p[0] * p[0] + p[1] * p[1] + clamped_z * clamped_z).sqrt() - r
}

/// Lp-norm 2D corner distance with chamfer factor for non-orthogonal edges.
///
/// `dpos`: positive exterior components `[max(d0, 0), max(d1, 0)]`.
/// `profile`: rounding profile (0=round, 1=chamfer, 2=sharp/L4, 3=cubic/L3, 4=circular/L8).
/// `rounding`: the bevel amount (acts as the "radius" to subtract).
/// `smooth`: smooth radius for blending chamfer edges.
/// `chamfer_factor`: `0.5 / cos(half_angle)` between the two meeting edges.
#[inline]
fn lp_norm_2d(
    dpos: [f64; 2],
    profile: f64,
    rounding: f64,
    smooth: f64,
    chamfer_factor: f64,
) -> f64 {
    let dpx = dpos[0];
    let dpy = dpos[1];

    if profile > 3.5 {
        // Circular - L8 norm
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return (x4 * x4 + y4 * y4).sqrt().sqrt().sqrt();
    }

    if profile > 2.5 {
        // Cubic - L3 norm
        let x3 = dpx * dpx * dpx;
        let y3 = dpy * dpy * dpy;
        return (x3 + y3).cbrt();
    }

    if profile > 1.5 {
        // Sharp - L4 supercircle norm
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return (x2 * x2 + y2 * y2).sqrt().sqrt();
    }

    if profile < 0.5 {
        // Pure round - L2 norm
        return (dpx * dpx + dpy * dpy).sqrt();
    }

    // Chamfer with angle-aware factor
    let chamfer_dist = (dpx + dpy) * chamfer_factor;

    if smooth < 0.001 {
        return dpx.max(dpy).max(chamfer_dist);
    }

    // Saturate the seam smoothing at half the bevel: growing `smooth` past it
    // freezes the shape (continuous) rather than switching construction. (An
    // earlier `smooth >= rounding/2 -> L2` fallback popped discontinuously and
    // the L2 lives in the SKEWED edge frame — only a true round at 90 degree
    // corners, visibly wrong on non-orthogonal ngon/prism corners.)
    let s_eff = smooth.min(rounding * 0.5);
    smax(smax(dpx, dpy, s_eff), chamfer_dist, s_eff)
}

/// Cap (extrusion) norm: 2D distance combining cross-section distance and Z distance.
///
/// `dpos`: `[d2d_beveled, dz]` exterior components `[max(..., 0), max(..., 0)]`.
/// `profile`: cap rounding profile (0=round, 1=chamfer, 2=sharp, 3=cubic, 4=circular).
/// `rounding`: cap rounding amount.
/// `smooth`: cap smooth radius.
#[inline]
fn cap_norm_2d(dpos: [f64; 2], profile: f64, rounding: f64, smooth: f64) -> f64 {
    let dpx = dpos[0];
    let dpy = dpos[1];

    if profile > 3.5 {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return (x4 * x4 + y4 * y4).sqrt().sqrt().sqrt();
    }

    if profile > 2.5 {
        let x3 = dpx * dpx * dpx;
        let y3 = dpy * dpy * dpy;
        return (x3 + y3).cbrt();
    }

    if profile > 1.5 {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return (x2 * x2 + y2 * y2).sqrt().sqrt();
    }

    if profile < 0.5 {
        return (dpx * dpx + dpy * dpy).sqrt();
    }

    // Chamfer (orthogonal cap-to-cross-section = 90 degrees, factor = INV_SQRT2)
    sd_rounded_chamfer_2d([dpx, dpy], rounding, smooth)
}

// ----------------------------------------------------------------------------
// The bevel family's shared core (Chisel 6). PRISM (3 and N sides),
// TRAPEZOID and OBLONG are each a 2D profile extruded along Z in two stages:
// Stage 1, the profile's 2D distance with its Side Rounding (one function per
// profile below), then Stage 2, the Cap Rounding, ONCE (`bevel_stage_2`).
// Each member's arithmetic is the one its own function had, and the WGSL's
// (primitives/analytic.wgsl): the GPU keeps one formula per type
// (`sdTriPrismBeveled`, `sdNgonPrism`, `sdTrapezoid`, `sdOblong`), because one
// Stage 2 for the family moved the driver's register strategy on the
// bevel-only march kernels (80 registers became 113-115, the march 1.7x
// slower). vm_parity holds the two to each other.
// ----------------------------------------------------------------------------

/// The smallest a tapered shape's cross-section scales to (at a pointed
/// top): the slice stays a hair wide, so the 2D distance can divide by it.
/// Mirror of the WGSL `TAPER_MIN_SCALE`.
pub const TAPER_MIN_SCALE: f64 = 1e-3;

/// The cross-section scale of a shape with its own Taper (Chisel 6: PRISM,
/// NGON, an Outline's CURVE, TEXT) at local height `z`: 1 at the bottom
/// (`-hz`), `1 - taper` at the top (`+hz`), linear between and held beyond
/// (the caps), never below `TAPER_MIN_SCALE`. The profile scales round the
/// prim's local origin (its bbox centre). Mirror of the WGSL `taperSlice`.
#[inline]
pub fn taper_slice(taper: f64, z: f64, hz: f64) -> f64 {
    let h = ((z + hz) / (2.0 * hz).max(1e-6)).clamp(0.0, 1.0);
    (1.0 - taper * h).max(TAPER_MIN_SCALE)
}

/// The Lipschitz correction of a tapered extrusion. The slice distance
/// `s(z) * f(q / s(z))` changes along Z by at most `m` per unit height
/// (`m = |s'| * R`, `R` bounding `|f(q) - grad f(q) . q|`: the profile's
/// radius about its centre, more for a bevelled prism's corner norms); the
/// cap stage then combines it with the height distance, whose gradient is
/// no longer orthogonal to it. The worst case of `|a grad d2 + b z|` over the
/// cap norm's unit `(a, b)` is `sqrt(1 + m^2 / 2 + m sqrt(1 + m^2 / 4))`;
/// this returns its inverse (1 at `m = 0`). Mirror of the WGSL
/// `taperLipschitz`.
#[inline]
pub fn taper_lipschitz(m: f64) -> f64 {
    1.0 / (1.0 + 0.5 * m * m + m * (1.0 + 0.25 * m * m).sqrt()).sqrt()
}

/// What a bevel-family member's Stage 1 hands Stage 2.
#[derive(Clone, Copy, Debug)]
struct BevelStage {
    /// The profile's 2D distance after its Side Rounding (the plain N-gon
    /// prism: its face distance; see `extra_max`).
    d2d: f64,
    /// The Cap Rounding radius, as this member clamps it.
    cap: f64,
    /// The cap edge's chamfer factor, rounded by `lp_norm_2d` (the
    /// rectangles); `None` rounds it with `cap_norm_2d` (the prisms).
    cap_factor: Option<f64>,
    /// The whole field's Lipschitz correction (1: none).
    lip: f64,
    /// A distance the field is intersected with after Stage 2: the plain
    /// N-gon prism's lateral cut, which keeps its vertical edges sharp.
    extra_max: Option<f64>,
}

/// Stage 2, the Cap Rounding where the sides meet the top and bottom, for
/// every member of the bevel family.
#[inline]
fn bevel_stage_2(s: BevelStage, pz: f64, hz: f64, cap_profile: f64, cap_smooth: f64) -> f64 {
    if s.cap >= 0.0001 && is_custom_profile(cap_profile) {
        let d = profile_max(s.d2d, pz.abs() - hz, s.cap, cap_profile, cap_smooth) * s.lip;
        return s.extra_max.map_or(d, |m| d.max(m));
    }
    let d2d_s = s.d2d + s.cap;
    let dz_s = pz.abs() - hz + s.cap;

    let cap_int = d2d_s.max(dz_s).min(0.0);
    let dpx = d2d_s.max(0.0);
    let dpy = dz_s.max(0.0);

    let cap_ext = match s.cap_factor {
        Some(factor) => lp_norm_2d([dpx, dpy], cap_profile, s.cap, cap_smooth, factor),
        None => cap_norm_2d([dpx, dpy], cap_profile, s.cap, cap_smooth),
    };
    let d = (cap_int + cap_ext - s.cap) * s.lip;
    match s.extra_max {
        Some(m) => d.max(m),
        None => d,
    }
}

/// PRISM, 3 sides: an isosceles triangle in XY. `half_ext[0]` = apex
/// distance (X), `half_ext[1]` = flat-edge half-width (Y). Uses perpendicular
/// distances to the 3 edges with bevel (edge rounding in the 2D
/// cross-section).
#[inline]
fn bevel_triangle(
    p: [f64; 3],
    half_ext: [f64; 3],
    bevel: f64,
    bevel_profile: f64,
    bevel_smooth: f64,
    cap_rounding: f64,
) -> BevelStage {
    // halfExt[0] = apex distance (X), halfExt[1] = flat-edge half-width (Y)
    let ha = half_ext[0];
    let hb = half_ext[1];

    // Triangle vertices: v0=(-ha,0), v1=(+ha,+hb), v2=(+ha,-hb) — apex along -X
    let side_len = (4.0 * ha * ha + hb * hb).sqrt();
    let inv_side = 1.0 / side_len.max(1e-20);

    // CCW outward normals: for edge dir (dx,dy), out = (-dy, dx)/len
    // v0→v1: dir=(2ha,hb), out=(-hb,2ha)/sideLen
    let n0x = -hb * inv_side;
    let n0y = 2.0 * ha * inv_side;
    // v1→v2: dir=(0,-2hb), out=(1,0)
    let n1x = 1.0_f64;
    let n1y = 0.0_f64;
    // v2→v0: dir=(-2ha,hb), out=(-hb,-2ha)/sideLen
    let n2x = -hb * inv_side;
    let n2y = -2.0 * ha * inv_side;

    let px = p[0];
    let py = p[1];

    let bev = bevel.max(0.0);

    // Signed perpendicular distances (positive = outside), shifted by bevel
    let d0 = (px + ha) * n0x + py * n0y + bev; // top-left edge, ref v0=(-ha,0)
    let d1 = px - ha + bev; // flat edge at x=+ha
    let d2 = (px + ha) * n2x + py * n2y + bev; // bottom-left edge, ref v0=(-ha,0)

    if bev >= 0.0001 && is_custom_profile(bevel_profile) {
        let a = d0 - bev;
        let b = d1 - bev;
        let c = d2 - bev;
        let ab = profile_max(a, b, bev, bevel_profile, bevel_smooth);
        let bc = profile_max(b, c, bev, bevel_profile, bevel_smooth);
        let ca = profile_max(c, a, bev, bevel_profile, bevel_smooth);
        return BevelStage {
            d2d: ab.max(bc).max(ca),
            cap: cap_rounding.max(0.0),
            cap_factor: None,
            lip: 1.0,
            extra_max: None,
        };
    }

    // Interior = min(max(d0, d1, d2), 0)
    let max_d = d0.max(d1.max(d2));
    let interior_2d = max_d.min(0.0);

    // Corner detection: which 2 of 3 edges have positive distance?
    let e0 = d0.max(0.0);
    let e1 = d1.max(0.0);
    let e2 = d2.max(0.0);

    // Chamfer factors from angles between edge normals.
    // factor = 0.5 / cos(half_angle) scales the chamfer plane to meet adjacent
    // faces exactly. Capped at 2.0 to prevent blow-up when edges are nearly
    // parallel (cos → -1), which would push the chamfer plane to infinity.
    // cos(angle_01) = dot(n0, n1)
    let cos_01 = n0x * n1x + n0y * n1y;
    let factor_01 = (0.5 / ((1.0 + cos_01) * 0.5).sqrt().max(0.001)).min(2.0);

    // cos(angle_12) = dot(n1, n2)
    let cos_12 = n1x * n2x + n1y * n2y;
    let factor_12 = (0.5 / ((1.0 + cos_12) * 0.5).sqrt().max(0.001)).min(2.0);

    // cos(angle_20) = dot(n2, n0)
    let cos_20 = n2x * n0x + n2y * n0y;
    let factor_20 = (0.5 / ((1.0 + cos_20) * 0.5).sqrt().max(0.001)).min(2.0);

    // Bevel exterior distance — computed per profile type.
    let ext2d;
    if bevel_profile > 0.5 && bevel_profile < 1.5 {
        // Chamfer profile: use UNCLAMPED chamfer plane distances (d0+d1)*cf
        // instead of (max(d0,0)+max(d1,0))*cf.  Unclamped distances naturally
        // go negative in face regions (where one face distance is negative),
        // preventing chamfer bleed for corners with cf > 1.
        let ch01 = ((d0 + d1) * factor_01).max(0.0);
        let ch12 = ((d1 + d2) * factor_12).max(0.0);
        let ch20 = ((d2 + d0) * factor_20).max(0.0);

        if bevel_smooth < 0.001 {
            ext2d = e0.max(e1).max(e2).max(ch01.max(ch12).max(ch20));
        } else if bevel_smooth >= bev * 0.5 {
            // Full smooth → round fallback
            let ext01 = (e0 * e0 + e1 * e1).sqrt();
            let ext12 = (e1 * e1 + e2 * e2).sqrt();
            let ext20 = (e2 * e2 + e0 * e0).sqrt();
            ext2d = ext01.max(ext12).max(ext20);
        } else {
            let sm = bevel_smooth;
            let e_max = smax(smax(e0, e1, sm), e2, sm);
            let c_max = smax(smax(ch01, ch12, sm), ch20, sm);
            ext2d = smax(e_max, c_max, sm);
        }
    } else {
        // Non-chamfer profiles (round, squircle, etc.): max of all pairs.
        // For these profiles lp_norm_2d([eA, 0]) == eA, so no overestimation.
        let ext01 = lp_norm_2d([e0, e1], bevel_profile, bev, bevel_smooth, factor_01);
        let ext12 = lp_norm_2d([e1, e2], bevel_profile, bev, bevel_smooth, factor_12);
        let ext20 = lp_norm_2d([e2, e0], bevel_profile, bev, bevel_smooth, factor_20);
        ext2d = ext01.max(ext12.max(ext20));
    };

    // Lip-1 correction: scale by 1/max_cf so the SDF is Lipschitz-1 at bevel
    // corners with cf > 1, preventing ray-march overshoot.
    let max_cf = factor_01.max(factor_12.max(factor_20));
    BevelStage {
        d2d: interior_2d + ext2d - bev,
        cap: cap_rounding.max(0.0),
        cap_factor: None,
        lip: 1.0 / max_cf.max(1.0),
        extra_max: None,
    }
}

/// PRISM, 4+ sides: a regular N-gon of circumradius `circum_radius` in XY,
/// folded into one sector (flat edge at +X, centred on the face) so a single
/// edge and its corner stand for all.
#[inline]
fn bevel_ngon(
    p: [f64; 3],
    sides: i32,
    circum_radius: f64,
    bevel: f64,
    bevel_profile: f64,
    bevel_smooth: f64,
    cap_rounding: f64,
) -> BevelStage {
    let n = sides as f64;
    let an = PI / n; // half sector angle

    // Fold point into first sector — flat edge at +X, centered on face.
    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let angle = p[1].atan2(p[0]);
    // Fold angle into [-an, an] with +an offset so face center maps to 0
    let two_an = 2.0 * an;
    let folded = (((angle + an) % two_an) + two_an) % two_an - an;
    let qx = r * folded.cos();
    let qy = (r * folded.sin()).abs();

    // halfExt carries circumradius; derive inradius
    let circum_r = circum_radius;
    let in_r = circum_r * an.cos();

    // Stage 1: 2D polygon with bevel
    let bev = bevel.max(0.0);
    let in_r_s = in_r - bev;
    let edge_half_s = (in_r_s * an.tan()).max(0.001);

    // Perpendicular distance to the shrunk edge and lateral distance
    let d_perp = qx - in_r_s;
    let d_lat = qy - edge_half_s;

    let cap = cap_rounding.max(0.0);
    if bev >= 0.0001 && is_custom_profile(bevel_profile) {
        let a = qx - in_r;
        let b = qx * (2.0 * an).cos() + qy * (2.0 * an).sin() - in_r;
        return BevelStage {
            d2d: profile_max(a, b, bev, bevel_profile, bevel_smooth),
            cap,
            cap_factor: None,
            lip: 1.0,
            extra_max: None,
        };
    }
    if bev < 0.001 {
        // No bevel: the cap rounds each face (its distance `d_perp`) and the
        // lateral boundary (`d_lat`) intersects the result after it, keeping
        // the vertical edges sharp — and no Lipschitz correction.
        return BevelStage {
            d2d: d_perp,
            cap,
            cap_factor: None,
            lip: 1.0,
            extra_max: Some(d_lat),
        };
    }

    // Interior 2D
    let interior_2d = d_perp.max(d_lat).min(0.0);

    // Bevel active: perpendicular distances to adjacent faces + Lp rounding
    let cos2an = (2.0 * an).cos();
    let sin2an = (2.0 * an).sin();
    let e_face_a = d_perp.max(0.0);
    let e_face_b = (d_perp * cos2an + d_lat * sin2an).max(0.0);
    let chamfer_factor = 0.5 / an.cos().max(0.001);
    let ext2d = lp_norm_2d(
        [e_face_a, e_face_b],
        bevel_profile,
        bev,
        bevel_smooth,
        chamfer_factor,
    );
    BevelStage {
        d2d: interior_2d + ext2d - bev,
        cap,
        cap_factor: None,
        lip: 1.0 / (std::f64::consts::SQRT_2 * an.cos()).max(1.0),
        extra_max: None,
    }
}

/// TRAPEZOID (and the round-profile OBLONG, `cap_ratio` 1): a rectangle
/// frustum, the top `cap_ratio` of the bottom. Stage 1 bevels the corners
/// between the two (slanted) walls; it also picks Stage 2's angle-aware cap
/// factor.
#[inline]
fn bevel_rectangle(
    p: [f64; 3],
    half_ext: [f64; 3],
    cap_ratio: f64,
    bevel: f64,
    bevel_profile: f64,
    bevel_smooth: f64,
    cap_rounding: f64,
) -> BevelStage {
    let bx = half_ext[0];
    let by = half_ext[1];
    let hz = half_ext[2];

    let tx = bx * cap_ratio;
    let ty = by * cap_ratio;

    let qx = p[0].abs();
    let qy = p[1].abs();
    let qz = p[2];

    // Wall geometry
    let dx_wall = bx - tx;
    let dy_wall = by - ty;
    let dz_span = (2.0 * hz).max(0.0001);
    let len_x = (dx_wall * dx_wall + dz_span * dz_span).sqrt().max(0.0001);
    let len_y = (dy_wall * dy_wall + dz_span * dz_span).sqrt().max(0.0001);

    // Perpendicular signed distances to frustum walls (raw, no offset)
    let dx_raw = ((qx - bx) * dz_span + (qz + hz) * dx_wall) / len_x;
    let dy_raw = ((qy - by) * dz_span + (qz + hz) * dy_wall) / len_y;

    // ---- Stage 1: 2D Bevel (X-wall ∩ Y-wall corners) ----
    let bev = bevel.max(0.0);
    let dx_b = dx_raw + bev;
    let dy_b = dy_raw + bev;

    let interior2d = dx_b.max(dy_b).min(0.0);
    let ex = dx_b.max(0.0);
    let ey = dy_b.max(0.0);

    let ext2d = if bev >= 0.0001 && is_custom_profile(bevel_profile) {
        profile_max(dx_raw, dy_raw, bev, bevel_profile, bevel_smooth) - interior2d + bev
    } else if ex > 0.0 && ey > 0.0 {
        // At XY corner: apply bevel profile with angle-aware chamfer factor
        let cos_xy = dx_wall * dy_wall / (len_x * len_y);
        let cf_xy = (0.5 / ((1.0 + cos_xy) * 0.5).sqrt().max(0.001)).min(2.0);
        lp_norm_2d([ex, ey], bevel_profile, bev, bevel_smooth, cf_xy)
    } else {
        ex.max(ey)
    };

    // Cap chamfer factor: angle-aware for slanted walls
    let cap_sign = if qz >= 0.0 { 1.0 } else { -1.0 };
    let cos_xz = cap_sign * dx_wall / len_x;
    let cos_yz = cap_sign * dy_wall / len_y;
    let factor_xz = (0.5 / ((1.0 + cos_xz) * 0.5).sqrt().max(0.001)).min(2.0);
    let factor_yz = (0.5 / ((1.0 + cos_yz) * 0.5).sqrt().max(0.001)).min(2.0);

    let cap_factor = if ex > 0.0 && ey > 0.0 {
        factor_xz.max(factor_yz)
    } else if dx_raw < dy_raw {
        factor_yz
    } else {
        factor_xz
    };

    // Lip-1: slanted walls make ∇d2d·∇dz ≠ 0, so naive Lp norms overestimate
    // at the wall-cap diagonal.  Worst-case |∇| = sqrt((1+2c)/2) where
    // c = max wall-cap cosine (top cap only; bottom is obtuse → safe).
    // lip1 bounds worst-case |∇| at the 3-way corner (wall-X ∩ wall-Y ∩ cap)
    // where bevel and cap gradients combine.  box→1, cap0.5→~0.84, pyramid→~0.74.
    let max_cos = (dx_wall / len_x).max(dy_wall / len_y);
    BevelStage {
        d2d: interior2d + ext2d - bev,
        cap: cap_rounding.max(0.0),
        cap_factor: Some(cap_factor),
        lip: 1.0 / (1.0 + max_cos * (std::f64::consts::SQRT_2 + max_cos)).sqrt(),
        extra_max: None,
    }
}

/// OBLONG with a chamfer bevel: the cross-section is a convex polygon
/// (box-face planes + a corner chamfer plane) so the chamfered corners GROW
/// until they meet and the flat box-faces vanish — an octagon at partial
/// bevel that closes into a diamond (square) / hexagon (rectangle) at max
/// bevel. `bev` and `cap` arrive clamped. Its cap is the trapezoid's box
/// case: chamfer factor INV_SQRT2, no Lipschitz correction.
#[inline]
fn bevel_oblong_chamfer(
    p: [f64; 3],
    half_ext: [f64; 3],
    bev: f64,
    bevel_smooth: f64,
    cap: f64,
) -> BevelStage {
    let bx = half_ext[0];
    let by = half_ext[1];
    let qx = p[0].abs();
    let qy = p[1].abs();
    let fx = qx - bx;
    let fy = qy - by;
    let cc = bx + by - bev; // corner chamfer-plane constant
    let d2d = if bevel_smooth < 1e-6 {
        // Pure chamfer: sharp octagon → diamond.
        fx.max(fy).max((qx + qy - cc) * INV_SQRT2)
    } else {
        // Smooth-abs inside the chamfer term rounds the cap TIP (the two
        // chamfer planes meeting at the |x|/|y| crease) as one curve.
        let s = bevel_smooth;
        let ch = (smax(p[0], -p[0], s) + smax(p[1], -p[1], s) - cc) * INV_SQRT2;
        smax(smax(fx, fy, s), ch, s)
    };
    BevelStage {
        d2d,
        cap,
        cap_factor: Some(INV_SQRT2),
        lip: 1.0,
        extra_max: None,
    }
}

/// The bevel family's SDF (PRISM / TRAPEZOID / OBLONG): Stage 1 by profile,
/// then Stage 2 once. The WGSL's per-type formulas compute the same
/// arithmetic (see the section note above).
///
/// OBLONG: a rectangular box whose 4 vertical edges bevel-round seamlessly
/// into a cylinder (square section) / stadium (rectangular) and STOP there,
/// with independently rounded top/bottom caps — a trapezoid with no taper
/// (`cap_ratio = 1`), with the bevel clamped to `min(bx, by)` and the cap to
/// `hz`. At `bevel = min(bx, by)` the four corner arcs meet tangentially and
/// the cross-section becomes a perfect circle/stadium (no seam); combined with
/// `cap = hz` on a cube it collapses to a perfect sphere. Round + the smooth
/// non-round profiles (sharp L4 / cubic L3 / circular L8) keep their own
/// PROFILE-BASED cross-section: a rectangle's fully beveled short end forms a
/// profile-shaped cap, not a forced circle.
#[inline]
pub fn sd_bevel_family(
    p_type: u32,
    p: [f64; 3],
    half_ext: [f64; 3],
    shape_param: f64,
    bevel: f64,
    bevel_profile: f64,
    bevel_smooth: f64,
    cap_rounding: f64,
    cap_profile: f64,
    cap_smooth: f64,
    taper: f64,
) -> f64 {
    let stage = if p_type == PRIM_PRISM {
        let sides = (shape_param + 0.5) as i32;
        let sides = sides.max(3);
        // The own Taper scales the profile toward the top: Stage 1 reads
        // the point in the slice's base frame and its distance is scaled
        // back (the Side Rounding scales with the profile; the Cap Rounding
        // does not).
        let tz = if taper > 0.0 {
            taper_slice(taper, p[2], half_ext[2])
        } else {
            1.0
        };
        let q = if taper > 0.0 {
            [p[0] / tz, p[1] / tz, p[2]]
        } else {
            p
        };
        let mut st = if sides == 3 {
            bevel_triangle(
                q,
                half_ext,
                bevel,
                bevel_profile,
                bevel_smooth,
                cap_rounding,
            )
        } else {
            let c_r = half_ext[0].min(half_ext[1]);
            bevel_ngon(
                q,
                sides,
                c_r,
                bevel,
                bevel_profile,
                bevel_smooth,
                cap_rounding,
            )
        };
        if taper > 0.0 {
            // R bounds |f - grad f . q| of the bevelled profile: twice its
            // radius (the corner norms' weights add up to 2 after the
            // member's own Lipschitz correction) plus the bevel's shift.
            let r = if sides == 3 {
                (half_ext[0] * half_ext[0] + half_ext[1] * half_ext[1]).sqrt()
            } else {
                half_ext[0].min(half_ext[1])
            };
            let m = taper * (2.0 * r + 3.0 * bevel.max(0.0)) / (2.0 * half_ext[2]).max(1e-6);
            let k = taper_lipschitz(m);
            st.d2d *= tz;
            st.lip *= k;
            st.extra_max = st.extra_max.map(|e| e * tz * k);
        }
        st
    } else if p_type == PRIM_OBLONG {
        let bev = bevel.clamp(0.0, half_ext[0].min(half_ext[1]));
        let cap = cap_rounding.clamp(0.0, half_ext[2]);
        if (0.5..1.5).contains(&bevel_profile) {
            bevel_oblong_chamfer(p, half_ext, bev, bevel_smooth, cap)
        } else {
            bevel_rectangle(p, half_ext, 1.0, bev, bevel_profile, bevel_smooth, cap)
        }
    } else {
        bevel_rectangle(
            p,
            half_ext,
            shape_param,
            bevel,
            bevel_profile,
            bevel_smooth,
            cap_rounding,
        )
    };
    bevel_stage_2(stage, p[2], half_ext[2], cap_profile, cap_smooth)
}

/// Extrude a 2D signed distance `d2d` along Z by half-height `h`, applying
/// `rounding` (with its `rounding_type` / `chamfer_smooth`) exactly as the
/// curve / prism prims do. Factored out so the rounded-polygon faces
/// profile (`sd_curve_faces`) shares one byte-identical extrude tail with
/// the WGSL `extrude2DWithRounding`.
#[inline]
pub(crate) fn extrude_2d_with_rounding(
    d2d: f64,
    pz: f64,
    h: f64,
    rounding: f64,
    rounding_type: f64,
    chamfer_smooth: f64,
) -> f64 {
    if rounding >= 0.0001 && is_custom_profile(rounding_type) {
        return profile_max(d2d, pz.abs() - h, rounding, rounding_type, chamfer_smooth);
    }
    // Extrusion + rounding
    let d_xy = d2d + rounding;
    let d_z = pz.abs() - h + rounding;
    let interior = d_xy.max(d_z).min(0.0);
    let dpx = d_xy.max(0.0);
    let dpy = d_z.max(0.0);

    if rounding_type > 3.5 {
        // Circular - L8 norm (2D)
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return interior + (x4 * x4 + y4 * y4).sqrt().sqrt().sqrt() - rounding;
    }

    if rounding_type > 2.5 {
        // Cubic - L3 norm (2D)
        let x3 = dpx * dpx * dpx;
        let y3 = dpy * dpy * dpy;
        return interior + (x3 + y3).cbrt() - rounding;
    }

    if rounding_type > 1.5 {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return interior + (x2 * x2 + y2 * y2).sqrt().sqrt() - rounding;
    }

    if rounding_type < 0.5 {
        return interior + (dpx * dpx + dpy * dpy).sqrt() - rounding;
    }

    // Chamfer with optional smooth
    interior + sd_rounded_chamfer_2d([dpx, dpy], rounding, chamfer_smooth) - rounding
}

/// 2D signed distance to the v3 CURVE (depth) ROUNDED-POLYGON profile —
/// point-to-point straight faces joined by curvature-sized tangent arcs. The
/// WGSL `sdCurveFaces2D` ports this byte-for-byte for CPU/GPU parity.
///
/// `data` layout (built by `eas3l_compile::curve::build_rounded_polygon_buffer_profiled`):
/// a header slot `(vertexCount, 0, 0, 0)` then 3 slots per vertex `i`:
///   * `3i+1 = (Tprev_i.x, Tprev_i.y, Tnext_i.x, Tnext_i.y)` — tangent points
///   * `3i+2 = (O_i.x, O_i.y, r_eff_i, reflexSign_i)`        — arc centre/radius
///   * `3i+3` — corner-kind row, polymorphic on `.w` (cornerKind): kind 0 =
///     sharp vertex (no fillet) / 1 = round tangent arc pack the wedge
///     `(arcMidDir.xy, cosHalf, kind)`; kinds 3/4/5 = the analytic
///     PLANE-BLEND profiles sharp/soft/tight (one C1 `smax` fillet of the
///     two edge planes — 1-Lipschitz and seam-exact at any corner angle)
///     pack `(blendWidthK, 0, 0, kind)` instead — their wedge test derives
///     from na/nb, and the smoothing delta is surface-attenuated at eval
///     (see the blend branch below).
///     Kind 2 (ex-chamfer) is never emitted: CHAMFER and its
///     per-vertex smooth are LOWERED at build time by
///     `expand_corner_profiles` into a chord cut with round junction arcs.
///     The header packs `[n, cx, cy, r]`: `n` = vertex count; `(cx, cy, r)`
///     = an optional bounding circle (r = 0 → none) the multi-contour walk
///     uses to skip far contours EXACTLY.
///
/// MULTI-CONTOUR (TEXT 14): `data` may hold several such polygons back to
/// back (each `1 + 3n` rows). ONE parity and ONE nearest piece are
/// accumulated across all of them — the even-odd fill of the union of the
/// contours, the builder orienting holes clockwise so their pieces carry the
/// outside sign. A single polygon is the degenerate case and evaluates
/// byte-identically to the pre-TEXT walk.
///
/// Magnitude = min over the straight face `Tnext_i -> Tprev_{i+1}` (clamped; a
/// degenerate face collapses to its point), each round corner's in-wedge arc
/// `|len-r|`, and each blend corner's in-wedge `smax` value.
/// Sign: a face INTERIOR (CCW outward normal), an in-wedge ARC (radial sign,
/// `reflexSign*(len-r)`) or an in-wedge BLEND gives a confident sign for the
/// nearest piece; else fall back to the even-odd winding of the 2N
/// tangent-point polygon. 1-Lipschitz, no interior inflation (sign decoupled
/// from radius -> no holes).
/// Returns `>= 1e30` when the buffer holds no valid vertices.
pub fn sd_curve_faces_2d(p: [f64; 2], data: &[[f64; 4]]) -> f64 {
    let total = data.len();
    if total < 4 {
        return 1e30;
    }
    // The FIRST contour's validity is the single-contour contract: a
    // malformed / empty buffer is the 1e30 sentinel, unchanged.
    let n0 = data[0][0].max(0.0) as usize;
    if n0 < 3 || 1 + 3 * n0 > total {
        return 1e30;
    }

    // Pass 1 — headers only. `upper` = min over the contours carrying a
    // bounding circle of (|p - c| + r): each such contour has a face
    // candidate no farther than that, so the final best distance is <= upper,
    // and a contour whose circle lies entirely beyond it (|p - c| - r > upper)
    // cannot win — nor flip the parity, since p is outside it. Exact for the
    // corner kinds TEXT emits (0/1: every candidate is a true distance to a
    // piece inside the vertex hull); the builder writes r = 0 (never cull)
    // for a contour carrying a plane-blend corner.
    let mut upper = f64::INFINITY;
    let mut cursor = 0usize;
    while cursor < total {
        let n = data[cursor][0].max(0.0) as usize;
        if n < 3 || cursor + 1 + 3 * n > total {
            break;
        }
        let rc = data[cursor][3];
        if rc > 0.0 {
            let d = ((p[0] - data[cursor][1]).powi(2) + (p[1] - data[cursor][2]).powi(2)).sqrt();
            upper = upper.min(d + rc);
        }
        cursor += 1 + 3 * n;
    }

    // A contour of passes 2 and 3 at `cursor`: `None` ends the walk (as
    // pass 1), else `(n, next, culled)` — culled = its circle lies entirely
    // beyond `upper`.
    let contour = |cursor: usize| -> Option<(usize, usize, bool)> {
        let n = data[cursor][0].max(0.0) as usize;
        if n < 3 || cursor + 1 + 3 * n > total {
            return None;
        }
        let rc = data[cursor][3];
        let culled = rc > 0.0 && {
            let d = ((p[0] - data[cursor][1]).powi(2) + (p[1] - data[cursor][2]).powi(2)).sqrt();
            d - rc > upper
        };
        Some((n, cursor + 1 + 3 * n, culled))
    };

    // Pass 2 — the pieces. ONE nearest piece across every contour: the
    // nearest piece of any contour carries the sign (the builder orients
    // holes clockwise, so their pieces read "outside"). A lone contour walks
    // exactly as before.
    let mut best_abs = 1e30_f64;
    let mut best_signed: Option<f64> = None;
    cursor = 0;
    while cursor < total {
        let Some((n, next, culled)) = contour(cursor) else {
            break;
        };
        if culled {
            cursor = next;
            continue;
        }
        let base0 = cursor;

        for i in 0..n {
            let base = base0 + 1 + 3 * i;
            let tnext = [data[base][2], data[base][3]];
            let o = [data[base + 1][0], data[base + 1][1]];
            let r = data[base + 1][2];
            let s = data[base + 1][3];
            let amd = [data[base + 2][0], data[base + 2][1]];
            let cos_half = data[base + 2][2];
            let kind = data[base + 2][3];
            // The next piece's first row (the last piece wraps to row 0).
            let nb = if i + 1 < n { base + 3 } else { base0 + 1 };
            let tprev_next = [data[nb][0], data[nb][1]];

            let (ax, ay) = (tnext[0], tnext[1]);
            let (dx, dy) = (tprev_next[0] - ax, tprev_next[1] - ay);
            let l2 = dx * dx + dy * dy;
            if l2 > 1e-18 {
                let t = (((p[0] - ax) * dx + (p[1] - ay) * dy) / l2).clamp(0.0, 1.0);
                let (cx, cy) = (ax + t * dx, ay + t * dy);
                let d = ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
                if d < best_abs {
                    best_abs = d;
                    if t > 0.0 && t < 1.0 {
                        let nl = l2.sqrt();
                        best_signed = Some((p[0] - cx) * (dy / nl) + (p[1] - cy) * (-dx / nl));
                    } else {
                        best_signed = None;
                    }
                }
            } else {
                let d = ((p[0] - ax).powi(2) + (p[1] - ay).powi(2)).sqrt();
                if d < best_abs {
                    best_abs = d;
                    best_signed = None;
                }
            }

            if kind > 2.5 {
                // PLANE-BLEND profile corner (kind 3/4/5 = sharp/soft/tight): ONE
                // analytic C1 `smax` fillet of the two edge planes, gated to the
                // corner's wedge. The gradient is a convex mix of the two unit
                // edge normals -> exactly 1-Lipschitz at ANY corner angle; outside
                // the blend band the value EQUALS the edge planes (= the faces) so
                // the seam is exact by construction. The blend width `k` is
                // PRECOMPUTED by the builder into this row's first slot (the
                // wedge amd/cos_half are unused for this kind); the wedge test is
                // two cross products against na/nb — same boundary rays, no sqrt.
                // A REFLEX corner is the convex corner of the complement
                // ((T-O)/r are then the complement's outward normals), so the
                // same blend applies negated by the reflex sign.
                if r > 1e-9 {
                    let k = amd[0]; // slot 3i+3.x = blend width for kind > 2.5
                    let tprev = [data[base][0], data[base][1]];
                    let na = [(tprev[0] - o[0]) / r, (tprev[1] - o[1]) / r];
                    let nb = [(tnext[0] - o[0]) / r, (tnext[1] - o[1]) / r];
                    let (dvx, dvy) = (p[0] - o[0], p[1] - o[1]);
                    let w = na[0] * nb[1] - na[1] * nb[0];
                    let c1 = na[0] * dvy - na[1] * dvx;
                    let c2 = dvx * nb[1] - dvy * nb[0];
                    if c1 * w >= 0.0 && c2 * w >= 0.0 {
                        let ea = (p[0] - tprev[0]) * na[0] + (p[1] - tprev[1]) * na[1];
                        let eb = (p[0] - tnext[0]) * nb[0] + (p[1] - tnext[1]) * nb[1];
                        // Attenuated smax: the smoothing delta `smax - max`
                        // (<= k/4) IS the fillet near the zero level, but it
                        // stays active along the whole bisector band at ANY depth
                        // — deep in the wedge it inflates the field, and wherever
                        // it is still nonzero on the gate boundary (whose outside
                        // neighbour is the face's plane-equal value) it lands as
                        // a hard jump that smooth booleans and the cap roll then
                        // consume (the pre-fix cliffs measured up to 360x |grad|).
                        // Two attenuations, both exact-1 over the zero level:
                        //  * depth: the zero level only lives where |max| <= k/4,
                        //    so fade the delta out over |max| in [k/2, 2k] — deep
                        //    field returns to pure plane-max (a true distance
                        //    while the corner edges are the closest features).
                        //  * gate proximity: c1/c2 (unit-normal crosses) ARE the
                        //    perpendicular distances to the two gate rays, so
                        //    fade the delta to zero within 0.15k of either ray —
                        //    the boundary value is then EXACTLY the plane-max the
                        //    outside face equals, at every depth. The zero level
                        //    is unaffected: within 0.15k of a ray it sits by
                        //    construction in the |ea - eb| >= k margin where the
                        //    delta is already zero (SOFT at very obtuse corners
                        //    nudges by <~2% of k in a sliver — invisible).
                        let m = ea.max(eb);
                        let delta = if is_custom_profile(kind - 1.0) {
                            profile_max(ea, eb, k, kind - 1.0, data[base + 2][1]) - m
                        } else {
                            smax(ea, eb, k) - m
                        };
                        let cv = if k > 1e-12 {
                            let plateau = if is_custom_profile(kind - 1.0) {
                                1.25
                            } else {
                                0.5
                            };
                            let atten_m = 1.0 - ((m.abs() / k - plateau) / 1.5).clamp(0.0, 1.0);
                            let sw = if w >= 0.0 { 1.0 } else { -1.0 };
                            let b_min = (c1 * sw).min(c2 * sw);
                            let atten_b = (b_min / (0.15 * k)).clamp(0.0, 1.0);
                            s * (m + delta * atten_m * atten_b)
                        } else {
                            s * (m + delta)
                        };
                        let d = cv.abs();
                        if d < best_abs {
                            best_abs = d;
                            // Same locality band as the arc: confident sign near
                            // the corner only; far field defers to winding.
                            best_signed = if d <= 2.0 * r { Some(cv) } else { None };
                        }
                    }
                }
            } else if kind > 0.5 {
                let (dvx, dvy) = (p[0] - o[0], p[1] - o[1]);
                let ln = (dvx * dvx + dvy * dvy).sqrt();
                if ln > 1e-12 && (dvx / ln * amd[0] + dvy / ln * amd[1]) >= cos_half {
                    let d = (ln - r).abs();
                    if d < best_abs {
                        best_abs = d;
                        // Band-guard: only trust the arc's confident sign within ~2r of
                        // the centre. A near-degenerate/runaway fillet (tiny r, wide
                        // wedge) otherwise yields s*(ln-r) ~ -ln, a phantom interior far
                        // from the curve -> smooth-union surface outside the chain bbox
                        // -> gaps. Far field defers to winding (correct +/- there).
                        best_signed = if ln <= 2.0 * r {
                            Some(s * (ln - r))
                        } else {
                            None
                        };
                    }
                }
            }
        }

        cursor = next;
    }

    if let Some(v) = best_signed {
        return v;
    }

    // Pass 3 — ONE parity, walked only when the nearest piece left the sign
    // open: the crossing count of the union of the 2N tangent-point polygons
    // is the even-odd fill. It skips the contours pass 2 skipped (p lies
    // outside a culled contour, so it flips nothing). The flips commute, so
    // each contour goes row by row: row v holds T_{2v} = Tprev_v and
    // T_{2v+1} = Tnext_v, the edges T_k -> T_{k-1} for k = 2v+1 and (with the
    // previous row's Tnext, the last row's for v = 0) k = 2v.
    let flips = |a: [f64; 2], b: [f64; 2]| -> bool {
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let (wx, wy) = (p[0] - a[0], p[1] - a[1]);
        let ca = p[1] >= a[1];
        let cb = p[1] < b[1];
        let cc = ex * wy > ey * wx;
        (ca && cb && cc) || (!ca && !cb && !cc)
    };
    let mut sw = 1.0_f64;
    cursor = 0;
    while cursor < total {
        let Some((n, next, culled)) = contour(cursor) else {
            break;
        };
        if !culled {
            let last = data[cursor + 3 * n - 2];
            let mut tnext_prev = [last[2], last[3]];
            for v in 0..n {
                let row = data[cursor + 1 + 3 * v];
                if flips([row[0], row[1]], tnext_prev) {
                    sw = -sw;
                }
                if flips([row[2], row[3]], [row[0], row[1]]) {
                    sw = -sw;
                }
                tnext_prev = [row[2], row[3]];
            }
        }
        cursor = next;
    }
    sw * best_abs
}

/// Extruded rounded-polygon curve profile (the v3 CURVE depth prim).
pub fn sd_curve_faces(
    p: [f64; 3],
    half_ext: [f64; 3],
    rounding: f64,
    rounding_type: f64,
    chamfer_smooth: f64,
    faces: &[[f64; 4]],
) -> f64 {
    let d2d = sd_curve_faces_2d([p[0], p[1]], faces);
    if d2d >= 1e29 {
        return 1e10;
    }
    extrude_2d_with_rounding(
        d2d,
        p[2],
        half_ext[2],
        rounding,
        rounding_type,
        chamfer_smooth,
    )
}

/// `sd_curve_faces` with the Field's own Taper (Chisel 6: NGON, an Outline's
/// CURVE, TEXT). A Scale (`taper` above 0): each cross-section is the outline
/// scaled by `taper_slice` round the prim's local origin, its distance scaled
/// back, the whole field corrected by `taper_lipschitz(taper R / 2hz)` (the
/// outline's radius about its centre is at most the half-diagonal of its box).
/// A Draft (`taper` below 0: minus the tangent of its angle; a Text's or
/// an Outline's): every wall moves in by `tan` per unit of height above the
/// bottom, `d2d + tan * clamp(z + hz, 0, 2hz)`, corrected by
/// `taper_lipschitz(tan)` — the walls' slope alone asks for
/// `1 / sqrt(1 + tan^2)`, the cap roll's rim (where a wall and the top meet
/// with normals closer than a right angle) for the full factor. `taper` 0 is
/// `sd_curve_faces` exactly. Mirror of the taper arm of the WGSL
/// `evalBasePrim` (`sdTaperedFacesTail`).
pub fn sd_curve_faces_tapered(
    p: [f64; 3],
    half_ext: [f64; 3],
    rounding: f64,
    rounding_type: f64,
    chamfer_smooth: f64,
    taper: f64,
    faces: &[[f64; 4]],
) -> f64 {
    if taper == 0.0 {
        return sd_curve_faces(p, half_ext, rounding, rounding_type, chamfer_smooth, faces);
    }
    let (tz, draft) = if taper > 0.0 {
        (taper_slice(taper, p[2], half_ext[2]), 0.0)
    } else {
        (1.0, -taper)
    };
    let d2d = sd_curve_faces_2d([p[0] / tz, p[1] / tz], faces);
    if d2d >= 1e29 {
        return 1e10;
    }
    let m = if taper > 0.0 {
        let r = (half_ext[0] * half_ext[0] + half_ext[1] * half_ext[1]).sqrt();
        taper * r / (2.0 * half_ext[2]).max(1e-6)
    } else {
        draft
    };
    let lift = (p[2] + half_ext[2]).clamp(0.0, 2.0 * half_ext[2]);
    extrude_2d_with_rounding(
        d2d * tz + draft * lift,
        p[2],
        half_ext[2],
        rounding,
        rounding_type,
        chamfer_smooth,
    ) * taper_lipschitz(m)
}

/// The last stretch before a full turn over which a revolve's side rounding
/// shrinks to nothing: 30 degrees. A slot a hair wide with full fillets on
/// its two rims would be a groove twice the rounding wide that vanishes
/// when the angle snaps to a full turn.
pub const REVOLVE_SIDE_FADE: f64 = std::f64::consts::FRAC_PI_6;

/// The larger of two distances, with the edge between their surfaces
/// rounded by `rho`: `max(a, b)` wherever they differ by `rho` or more, and
/// in between the function whose zero set is the quarter circle of radius
/// `rho` tangent to both surfaces (exactly, where the two meet square).
///
/// It is `(a + b) / 2 + f(a - b)` with `|f'| <= 1/2`, so its two partial
/// derivatives are never negative and always add up to 1: for ANY two
/// 1-Lipschitz fields the result is 1-Lipschitz, whatever the angle between
/// their gradients. (The usual round intersection, `length(max(a + rho, b +
/// rho, 0)) - rho`, has partials on the unit circle and overshoots by up to
/// sqrt(2) where the gradients are not square.) It is never below `max(a,
/// b)`: rounding only takes away.
#[inline]
fn round_max(a: f64, b: f64, rho: f64) -> f64 {
    let s = a - b;
    if s.abs() >= rho {
        return a.max(b);
    }
    0.5 * (a + b) + rho - (0.5 * rho * rho - 0.25 * s * s).sqrt()
}

/// Revolve a 2D profile around the local Z axis.
///
/// Folds 3D→2D via `q = (length(p.xy), p.z)` — the distance from the axis
/// and the height — reads the profile's rounded-outline rows there
/// (`sd_curve_faces_2d`), and optionally clips to a partial revolution
/// angle. `eas3l_compile::curve::revolve_buffer` builds the rows: the profile as
/// arcs and straight runs, closed round the FAR side of the axis, so a
/// point inside the solid measures to the surface and never to the axis.
///
/// `rounding` rounds the edges a partial turn's cut makes (the Lathe's Side
/// Rounding): where each flat cut face meets the turned surface, and the
/// edge the two faces share on the axis while they bound a convex wedge. It
/// does nothing to the profile and nothing at a full turn; at 0 the field
/// is bit for bit `max(profile, wedge)`. It is taken as given: what holds a
/// rounding to a size that fits the slice is the builder's
/// (`eas3l_compile::curve::revolve_side_rounding`).
///
/// `notch` is the rounding of that same edge PAST half a turn, where the two
/// faces meet in a notch: 0 leaves the notch sharp, and with a rounding of 0
/// it is not read at all. It is the builder's to give
/// (`eas3l_compile::curve::revolve_notch_rounding`): the kernel cannot tell a solid,
/// whose notch is an edge of it, from a profile that stays off the axis and
/// has no edge there to round.
/// WGSL `sdCurveRevolve` is the byte-mirror.
pub fn sd_curve_revolve(
    p: [f64; 3],
    angle: f64,
    rounding: f64,
    notch: f64,
    rows: &[[f64; 4]],
) -> f64 {
    // Zero sweep = no solid.  Without this, angle -> 0 leaves a
    // degenerate zero-thickness sheet (max(-y, ~+y) == ~|y| sliced by
    // the profile) that sphere-tracing grazes — sparkles instead of a
    // clean disappearance.  Threshold matches WGSL ``sdCurveRevolve``.
    if angle < 1e-3 {
        return 1e10;
    }

    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let d2d = sd_curve_faces_2d([r, p[2]], rows);
    if d2d >= 1e29 {
        return 1e10;
    }

    // Full-circle early-out threshold matches WGSL ``sdCurveRevolve``
    // (6.2831) so the mesher and the viewport flip to "full" at the
    // exact same slider value. This is a DELIBERATE just-below-TAU magic
    // number (NOT ``TAU``) — the byte-match with the shader literal is the
    // contract ([`eas3l_schema::primitives::REVOLVE_FULL_TURN`]).
    if angle >= eas3l_schema::primitives::REVOLVE_FULL_TURN_F64 {
        return d2d;
    }

    // Partial angle — ONE-SIDED lathe sweep: keep azimuth in [0, angle].
    // The sweep STARTS at the profile half-plane (azimuth 0 — where the
    // drawn curve lives) and opens toward +Y in prim space (= minus the
    // profile plane's normal; reversing the curve direction reverses the
    // sweep side).  Cut faces: the start plane at azimuth 0
    // (d_start = -y) and the end plane at azimuth `angle`
    // (d_end = r*sin(azimuth - angle)).  They bound a CONVEX wedge only
    // up to 180°: intersect their half-spaces (max).  Past 180° the
    // wedge is REFLEX — the kept region is the complement of a convex
    // slice, i.e. the UNION of the two half-spaces (min); max there
    // would shrink the kept wedge back down (270° rendered as 90°),
    // which broke the angle slider past half a turn.  At exactly 180°
    // both faces coincide, so the branch switch is continuous.  min of
    // two plane distances is exact outside the union and 1-Lipschitz.
    let sin_a = angle.sin();
    let cos_a = angle.cos();
    let d_start = -p[1];
    let d_end = -p[0] * sin_a + p[1] * cos_a;
    let reflex = angle > std::f64::consts::PI;
    let d_wedge = if reflex {
        d_start.min(d_end)
    } else {
        d_start.max(d_end)
    };
    if rounding <= 0.0 {
        return d2d.max(d_wedge);
    }

    // Side rounding. Three edges: each cut face against the turned surface,
    // and the two faces against each other on the axis.
    //
    // REFLEX (past half a turn): the faces meet in a notch, and what is cut
    // away is a CONVEX slot with its corner on the axis. Every rounding
    // here shrinks to nothing over the last `REVOLVE_SIDE_FADE` before a
    // full turn. The wedge has to be measured EXACTLY: `min` of the two
    // planes is right beside either face, but behind the notch — where
    // neither face is nearer than the axis — it is the distance to a
    // plane's extension through the solid, which a rounding would take for
    // a face and round the turned surface against (a hollow over the far
    // side of every cap, as wide as the angle is near a full turn). There
    // the distance is to the axis.
    //
    // With a `notch` rounding the notch is filleted: the slot's corner is
    // rounded — the slot moved in by a radius and grown back by it, the
    // convex case below seen from the other side — and the solid is what
    // that leaves. The distance stays exact (it is still the distance to a
    // set), so behind the notch it is to the moved slot's corner, less the
    // radius: the fillet's own circles, and no longer the axis's, which
    // come to a point on it. The radius mirrors the convex one — `notch`
    // while the SLOT is a right angle or wider, `notch * tan(slot / 2)`
    // below — so the fillet ends no further than `notch` along a face, and
    // there is nothing of it at half a turn, where the slot is a half space.
    //
    // CONVEX: the wedge is rounded along the axis first, exactly — it is
    // two planes, so the rounded wedge is the wedge moved in by a radius
    // and grown back by it: beyond the moved wedge's corner the distance is
    // to that corner. The radius is `rounding` from a right angle up — its
    // fillet ends `rounding / tan(angle / 2)` from the axis, nothing left
    // at half a turn, where the faces are one plane — and `rounding *
    // tan(angle / 2)` below it, so the fillet never reaches further along a
    // face than the rounding.
    //
    // In the wedge's own frame — x along its bisector, y across it, folded —
    // that corner sits `rounding / max(sin, cos)` of half the angle out.
    // The frame is used UNNORMALISED: `(c, s)` is the bisector scaled by
    // twice that max (either `(1 + cos a, sin a)` or `(sin a, 1 - cos a)`,
    // whichever is not a small difference), which puts the corner at
    // `2 * rounding` and leaves a sample outside the corner's reach — nearly
    // all of them — with products, sums and one comparison. Only beyond the
    // corner does it take a root and a division or two.
    let (wedge, rho) = if reflex {
        // Behind the notch: the cone about the kept side's bisector, in the
        // same unnormalised frame as below (scaled by twice the larger of
        // half the angle's sine and minus its cosine) — from the axis, or
        // from the corner of the slot moved in by the notch's radius, which
        // sits `2 * notch` down that frame's x.
        let (c, s) = if cos_a >= 0.0 {
            (-(1.0 + cos_a), -sin_a)
        } else {
            (sin_a.min(0.0), 1.0 - cos_a)
        };
        let left = (std::f64::consts::TAU - angle) / REVOLVE_SIDE_FADE;
        let fade = left.min(1.0);
        let held = notch.max(0.0) * fade;
        let x = p[0] * c + p[1] * s + 2.0 * held;
        let y = (p[1] * c - p[0] * s).abs();
        let wedge = if x * c + y * s < 0.0 {
            if held > 0.0 {
                // (Never a division by zero: `c` is at most -1 where it
                // divides.)
                let radius = if cos_a >= 0.0 { held * s / -c } else { held };
                radius - ((x * x + y * y) / (c * c + s * s)).sqrt()
            } else {
                -r
            }
        } else {
            d_wedge
        };
        (wedge, rounding * fade)
    } else {
        // (`sin a` is never negative here but for the rounding of pi itself.)
        let (c, s) = if cos_a >= 0.0 {
            (1.0 + cos_a, sin_a)
        } else {
            (sin_a.max(0.0), 1.0 - cos_a)
        };
        let x = p[0] * c + p[1] * s - 2.0 * rounding;
        let y = (p[1] * c - p[0] * s).abs();
        let rounded = if x * c + y * s < 0.0 {
            let radius = if cos_a >= 0.0 {
                rounding * s / c
            } else {
                rounding
            };
            ((x * x + y * y) / (c * c + s * s)).sqrt() - radius
        } else {
            d_wedge
        };
        (rounded, rounding)
    };

    // The rims: the profile's distance and the wedge's are both 1-Lipschitz,
    // but their gradients are square to each other only ON a cut face — off
    // it the profile's turns with the azimuth, most of all near the axis —
    // so the rounding is the one that is 1-Lipschitz at any angle.
    round_max(d2d, wedge, rho)
}

// --- CURVE_TUBE (9) — the swept-sphere tube ----------------------------------
//
// The tube is the union of the spheres centred on the path with the path's
// radius: `min over t of |p - C(t)| - R(t)`. A min of sphere distances is the
// exact distance outside the tube and 1-Lipschitz everywhere, so the field
// carries no safety factor. `eas3l_compile::curve::tube` packs the rows this walks
// (header, group bounding boxes, 5 rows per tame piece — see its module
// doc); WGSL `sdCurveTube` is the byte-mirror, pinned by `vm_parity`.
//
// Where the builder marked pieces with blend nodes the tube is then joined
// to ITSELF with a smooth union (`tube_blend`): the crease of a tube fatter
// than its bend, or folded back against itself, becomes a fillet.

/// Rows per group box / per piece in the tube buffer.
const TUBE_GROUP_ROWS: usize = 2;
const TUBE_PIECE_ROWS: usize = 5;
/// Newton steps on the closest point of a piece.
const TUBE_FOOT_STEPS: usize = 2;
/// One more when the radius is constant — there the closest point IS the answer.
const TUBE_FOOT_STEPS_FLAT: usize = 3;
/// Newton steps on `|p - C(t)| - R(t)` after the cone shift.
const TUBE_SPHERE_STEPS: usize = 3;
/// The first refinement step's reach, half the seed spacing; it halves each step.
const TUBE_STRIDE: f64 = 0.125;
/// A Newton step is taken only where the function is this convex relative to
/// the squared speed; elsewhere the walk keeps its parameter (the piece's two
/// ends are always candidates, so a minimum at an end needs no step).
const TUBE_CONVEX_MIN: f64 = 1e-4;
/// Interior starts tried against the cone-shifted closest point: far from a
/// piece whose radius swells, the two can sit in different valleys.
const TUBE_SEEDS: [f64; 3] = [0.25, 0.5, 0.75];
/// The cone shift's slope clamp: past it the spheres nest and the minimum
/// runs to the fat end.
const TUBE_SLOPE_MAX: f64 = 0.98;
/// The self blend leaves `ln N` alone up to `X0` — a straight run reads 0,
/// the inside of a bend at three times the tube's radius 0.2 — eases in over
/// `RAMP`, and from there follows it one for one. A crease is born reading
/// about `ln 1.65` (the flat valley of a bend just folding, at the builder's
/// strength) and reads more as it deepens: always past the ramp, which is
/// what cancels it whole.
const TUBE_BLEND_X0: f64 = 0.2;
const TUBE_BLEND_RAMP: f64 = 0.25;
/// How round the corner is where a node's weight stops following its valley
/// and takes a straight run's instead (as a share of a straight run's).
const TUBE_BLEND_FLAT: f64 = 0.2;
/// A node this many of its own reaches above the nearest sphere adds nothing:
/// its weight is `exp(-x) - exp(-REACH)`, which runs out there without a step.
const TUBE_BLEND_REACH: f64 = 8.0;
/// The blend lowers the field by at most `CAP` reaches. It is worked out
/// within `FAR` reaches of the surface; beyond, the field is the plain walk
/// less that most — eased in from `NEAR` — so a far sample never reads MORE
/// than its distance to the blended surface (the bake prunes on that) and
/// costs nothing extra.
const TUBE_BLEND_CAP: f64 = 1.0;
const TUBE_BLEND_NEAR: f64 = 1.5;
const TUBE_BLEND_FAR: f64 = 5.0;
/// The builder's most nodes on one piece.
const TUBE_BLEND_NODES: usize = 32;

#[inline]
fn tube_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `|p - C(t)| - radius * R(t)` minimised over one tame piece.
///
/// `q` is the sample relative to the piece's `P0`, `e` its chord; the piece
/// is `C(t) = t(c1 + t(c2 + t c3))`, `R(t) = r[0] + t(r[1] + t(r[2] + t r[3]))`
/// and `t` starts at the chord projection. The two ends are candidates
/// outright (and, where the radius varies, starts). The interior candidate
/// takes a fixed number of clamped steps
/// (static loop bounds for the GPU twin):
///
/// 1. the closest point, Newton on the polynomial `|q - C(t)|^2`;
/// 2. the cone shift — on a straight run with a linear radius the sphere that
///    touches `q` sits `y + x m / sqrt(1 - m^2)` along the path from `C(t)`,
///    `y` / `x` the sample's axial / radial offsets and `m` the radius slope.
///    Exact for that case, and second-order close on a tame piece;
/// 3. Newton on `|q - C(t)| - radius * R(t)` to polish. Starting from the
///    cone shift keeps it well-conditioned down to the centre line.
#[allow(clippy::too_many_arguments)]
#[inline]
fn tube_piece(
    q: [f64; 3],
    e: [f64; 3],
    mut t: f64,
    c1: [f64; 3],
    c2: [f64; 3],
    c3: [f64; 3],
    r: [f64; 4],
    varies: bool,
    radius: f64,
) -> f64 {
    let at = |t: f64| -> ([f64; 3], [f64; 3], [f64; 3]) {
        let mut d = [0.0; 3];
        let mut v1 = [0.0; 3];
        let mut v2 = [0.0; 3];
        for k in 0..3 {
            d[k] = q[k] - t * (c1[k] + t * (c2[k] + t * c3[k]));
            v1[k] = c1[k] + t * (2.0 * c2[k] + 3.0 * t * c3[k]);
            v2[k] = 2.0 * c2[k] + 6.0 * t * c3[k];
        }
        (d, v1, v2)
    };
    let rad = |t: f64| -> f64 { (r[0] + t * (r[1] + t * (r[2] + t * r[3]))).max(0.0) };

    let foot_steps = if varies {
        TUBE_FOOT_STEPS
    } else {
        TUBE_FOOT_STEPS_FLAT
    };
    for _ in 0..foot_steps {
        let (d, v1, v2) = at(t);
        let vv = tube_dot(v1, v1);
        let den = vv - tube_dot(d, v2);
        if den > TUBE_CONVEX_MIN * vv {
            t = clamp(t + tube_dot(d, v1) / den, 0.0, 1.0);
        }
    }
    let value = |t: f64| -> f64 {
        let (d, _, _) = at(t);
        tube_dot(d, d).sqrt() - radius * rad(t)
    };
    let d1 = [q[0] - e[0], q[1] - e[1], q[2] - e[2]];
    let end0 = tube_dot(q, q).sqrt() - radius * rad(0.0);
    let end1 = tube_dot(d1, d1).sqrt() - radius * rad(1.0);
    if !varies {
        return value(t).min(end0).min(end1);
    }
    let mut seed;
    {
        let (d, v1, _) = at(t);
        let vv = tube_dot(v1, v1).max(1e-24);
        let speed = vv.sqrt();
        let y = tube_dot(d, v1) / speed;
        let x = (tube_dot(d, d) - y * y).max(0.0).sqrt();
        let m = clamp(
            radius * (r[1] + t * (2.0 * r[2] + 3.0 * t * r[3])) / speed,
            -TUBE_SLOPE_MAX,
            TUBE_SLOPE_MAX,
        );
        t = clamp(t + (y + x * m / (1.0 - m * m).sqrt()) / speed, 0.0, 1.0);
        // The best start of six: the cone-shifted closest point, three
        // interior seeds and the two ends (a minimum just inside an end is
        // nearer the end than any seed).
        seed = value(t);
        for s in TUBE_SEEDS {
            let hs = value(s);
            if hs < seed {
                seed = hs;
                t = s;
            }
        }
        if end0 < seed {
            seed = end0;
            t = 0.0;
        }
        if end1 < seed {
            seed = end1;
            t = 1.0;
        }
        // Where the function is not convex the step is a shrinking stride
        // downhill, so a start one valley-width off still lands.
        let mut stride = TUBE_STRIDE;
        for _ in 0..TUBE_SPHERE_STEPS {
            let (d, v1, v2) = at(t);
            let dist = tube_dot(d, d).sqrt().max(1e-12);
            let a = tube_dot(d, v1);
            let vv = tube_dot(v1, v1);
            let rd = r[1] + t * (2.0 * r[2] + 3.0 * t * r[3]);
            let rdd = 2.0 * r[2] + 6.0 * t * r[3];
            // h(t) = dist - radius * R(t); h1 = dist * h', h2 = dist * h''.
            let h1 = -a - radius * rd * dist;
            let h2 = vv - tube_dot(d, v2) - a * a / (dist * dist) - radius * rdd * dist;
            let step = if h2 > TUBE_CONVEX_MIN * vv {
                clamp(-h1 / h2, -stride, stride)
            } else if h1 < 0.0 {
                stride
            } else {
                -stride
            };
            let next = clamp(t + step, 0.0, 1.0);
            let hn = value(next);
            if hn < seed {
                seed = hn;
                t = next;
            }
            stride *= 0.5;
        }
    }
    seed
}

/// The `(sample - P0, chord, chord parameter, distance to the chord)` of
/// piece rows `a0` / `a1` — what both the capsule bounds and the solve's
/// start need.
#[inline]
fn tube_chord(p: [f64; 3], a0: [f64; 4], a1: [f64; 4]) -> ([f64; 3], [f64; 3], f64, f64) {
    let q = [p[0] - a0[0], p[1] - a0[1], p[2] - a0[2]];
    let e = [a1[0], a1[1], a1[2]];
    let t0 = clamp(tube_dot(q, e) / tube_dot(e, e).max(1e-20), 0.0, 1.0);
    let off = [q[0] - e[0] * t0, q[1] - e[1] * t0, q[2] - e[2] * t0];
    (q, e, t0, tube_dot(off, off).sqrt())
}

/// Distance from `p` to the group box at rows `lo` / `hi` (0 inside).
#[inline]
fn tube_box_dist(p: [f64; 3], lo: [f64; 4], hi: [f64; 4]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let d = (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0);
        d2 += d * d;
    }
    d2.sqrt()
}

/// How far the tube's smooth union with ITSELF lowers the exact value `best`
/// at `p` (0 where one stretch of the path is plainly the nearest).
///
/// `N` counts the separate stretches of the path that are nearly as close as
/// the closest sphere:
///
/// ```text
/// N = sum over nodes of  sqrt(f'' / (2 pi k)) exp(-(f - best) / k) dt
///     f = dist - R,  k = strength * R,  f'' = its second derivative along
///     the piece at the node (the Newton step's `h2 / dist`)
/// ```
///
/// Along one stretch `f` is a valley `best + f'' (t - t*)^2 / 2`, and the sum
/// is that bell's integral: 1 — except that `f''` never counts for less than
/// a straight run's, so a valley flatter than that (the inside of a bend)
/// reads more than 1, more the nearer the bend is to folding. Two stretches
/// that tie read at least 2, and an open end's sphere counts as one more.
/// The field drops by `k psi(ln N)`, `psi` 0 up to a little over one stretch
/// and `ln N` less a constant from well below two: the log-sum-exp smooth
/// union of the stretches, in which the kink of `best` across a crease
/// cancels. The nodes are midpoints in each marked piece's own parameter;
/// they sit closer than the bell is wide, where a midpoint sum is the
/// integral.
#[allow(clippy::too_many_arguments)]
fn tube_blend(
    p: [f64; 3],
    radius: f64,
    rows: &[[f64; 4]],
    best: f64,
    strength: f64,
    n_pieces: usize,
    n_groups: usize,
    group_size: usize,
) -> f64 {
    // The strength's sign says whether the path has ends (a loop has none).
    let open = strength > 0.0;
    let strength = strength.abs();
    let pad_all = radius * rows[0][3];
    let k_max = strength * pad_all;
    if k_max <= 0.0 {
        return 0.0;
    }
    let cap = TUBE_BLEND_CAP * k_max;
    let (near, far) = (TUBE_BLEND_NEAR * k_max, TUBE_BLEND_FAR * k_max);
    if best >= far {
        return cap;
    }
    let u = clamp((best - near) / (far - near), 0.0, 1.0);
    let floor = cap * u * u * (3.0 - 2.0 * u);
    let reach = best + TUBE_BLEND_REACH * k_max;
    let piece_base = 1 + TUBE_GROUP_ROWS * n_groups;
    let (mut sum, mut sum_k) = (0.0f64, 0.0f64);
    for g in 0..n_groups {
        if tube_box_dist(p, rows[1 + 2 * g], rows[2 + 2 * g]) - pad_all > reach {
            continue;
        }
        let first = g * group_size;
        let last = (first + group_size).min(n_pieces);
        for i in first..last {
            let b = piece_base + TUBE_PIECE_ROWS * i;
            let a4 = rows[b + 4];
            let nodes = (0.5 * a4[2]).floor();
            if nodes < 1.0 {
                continue;
            }
            let (a0, a1) = (rows[b], rows[b + 1]);
            let (q, e, _, cap) = tube_chord(p, a0, a1);
            if cap - a0[3] - radius * a1[3] > reach {
                continue;
            }
            let (a2, a3) = (rows[b + 2], rows[b + 3]);
            let c1 = [a2[0], a2[1], a2[2]];
            let c2 = [a3[0], a3[1], a3[2]];
            let c3 = [
                e[0] - c1[0] - c2[0],
                e[1] - c1[1] - c2[1],
                e[2] - c1[2] - c2[2],
            ];
            let r = [a2[3], a3[3], a4[0], a4[1]];
            // An open path's two end spheres.
            if open && (i == 0 || i + 1 == n_pieces) {
                let (d, rel) = if i == 0 {
                    (q, r[0])
                } else {
                    (
                        [q[0] - e[0], q[1] - e[1], q[2] - e[2]],
                        r[0] + r[1] + r[2] + r[3],
                    )
                };
                let rad = radius * rel.max(0.0);
                let k = strength * rad;
                if k > 1e-6 * k_max {
                    let x = (tube_dot(d, d).sqrt() - rad - best) / k;
                    if x < TUBE_BLEND_REACH {
                        let term = (-x).exp() - (-TUBE_BLEND_REACH).exp();
                        sum += term;
                        sum_k += term * k;
                    }
                }
            }
            for m in 0..(nodes as usize).min(TUBE_BLEND_NODES) {
                let t = (m as f64 + 0.5) / nodes;
                let mut d = [0.0; 3];
                for a in 0..3 {
                    d[a] = q[a] - t * (c1[a] + t * (c2[a] + t * c3[a]));
                }
                let rad = radius * (r[0] + t * (r[1] + t * (r[2] + t * r[3]))).max(0.0);
                let k = strength * rad;
                // Too thin to blend (a radius tapering to nothing), or out
                // of reach — most nodes are, and go on the squared distance.
                let dd = tube_dot(d, d);
                let limit = best + rad + TUBE_BLEND_REACH * k;
                if k <= 1e-6 * k_max || limit <= 0.0 || dd > limit * limit {
                    continue;
                }
                let dist = dd.sqrt();
                let x = (dist - rad - best) / k;
                let mut v1 = [0.0; 3];
                let mut v2 = [0.0; 3];
                for a in 0..3 {
                    v1[a] = c1[a] + t * (2.0 * c2[a] + 3.0 * t * c3[a]);
                    v2[a] = 2.0 * c2[a] + 6.0 * t * c3[a];
                }
                // dist * f'' in the piece's parameter, as in the piece solve;
                // deep inside the tube the bell keeps the width it has at
                // half the radius.
                let along = tube_dot(d, v1);
                let vv = tube_dot(v1, v1);
                let wide = dist.max(0.5 * rad);
                let rdd = 2.0 * r[2] + 6.0 * t * r[3];
                let h2 = vv - tube_dot(d, v2) - along * along / (wide * wide) - radius * rdd * wide;
                // The larger of the node's own valley and a straight run's
                // (`vv`), the corner between the two rounded off.
                let flat = TUBE_BLEND_FLAT * vv;
                let sharp = 0.5 * (h2 + vv + ((h2 - vv) * (h2 - vv) + flat * flat).sqrt());
                let term = (sharp / (std::f64::consts::TAU * k * wide)).sqrt() / nodes
                    * ((-x).exp() - (-TUBE_BLEND_REACH).exp());
                sum += term;
                sum_k += term * k;
            }
        }
    }
    if sum <= 0.0 {
        return floor;
    }
    let x = sum.ln() - TUBE_BLEND_X0;
    let y = if x <= 0.0 {
        0.0
    } else if x <= TUBE_BLEND_RAMP {
        x * x / (2.0 * TUBE_BLEND_RAMP)
    } else {
        x - 0.5 * TUBE_BLEND_RAMP
    };
    (sum_k / sum * y).min(cap).max(floor)
}

/// Signed distance to a swept-sphere tube. `rows` is the packed tube buffer
/// (`eas3l_compile::curve::tube_buffer`), `radius` the prim's `tube_radius`.
///
/// The walk visits the group whose box is nearest first, so the running best
/// is already the neighbourhood's value when the other groups are tested.
/// Inside a group a first sweep takes each piece's capsule UPPER bound and a
/// second solves only the pieces whose capsule LOWER bound still beats it —
/// one or two near a tube, whatever its length. Every bound is exact, so the
/// result is the full minimum — lowered by [`tube_blend`] where the builder
/// marked the tube as meeting itself (the first group row's spare slot).
pub fn sd_curve_tube(p: [f64; 3], radius: f64, rows: &[[f64; 4]]) -> f64 {
    if rows.len() < 1 + TUBE_GROUP_ROWS + TUBE_PIECE_ROWS {
        return 1e10;
    }
    let n_pieces = rows[0][0] as usize;
    let n_groups = rows[0][1] as usize;
    let group_size = rows[0][2] as usize;
    let pad_all = radius * rows[0][3];
    let piece_base = 1 + TUBE_GROUP_ROWS * n_groups;
    if n_pieces == 0 || group_size == 0 || rows.len() < piece_base + TUBE_PIECE_ROWS * n_pieces {
        return 1e10;
    }

    let box_dist = |g: usize| -> f64 { tube_box_dist(p, rows[1 + 2 * g], rows[2 + 2 * g]) };
    let mut nearest = 0;
    let mut nearest_d = f64::MAX;
    for g in 0..n_groups {
        let d = box_dist(g);
        if d < nearest_d {
            nearest_d = d;
            nearest = g;
        }
    }

    let mut best = f64::MAX;
    // `n_groups + 1` turns: the nearest group, then every group in order
    // (the nearest one skipped the second time).
    for turn in 0..=n_groups {
        let g = if turn == 0 { nearest } else { turn - 1 };
        if turn > 0 && (g == nearest || box_dist(g) - pad_all > best) {
            continue;
        }
        let first = g * group_size;
        let last = (first + group_size).min(n_pieces);
        for i in first..last {
            let b = piece_base + TUBE_PIECE_ROWS * i;
            let (_, _, _, cap) = tube_chord(p, rows[b], rows[b + 1]);
            best = best.min(cap + rows[b][3] - radius * rows[b + 4][3]);
        }
        for i in first..last {
            let b = piece_base + TUBE_PIECE_ROWS * i;
            let (a0, a1) = (rows[b], rows[b + 1]);
            let (q, e, t0, cap) = tube_chord(p, a0, a1);
            if cap - a0[3] - radius * a1[3] > best {
                continue;
            }
            let (a2, a3, a4) = (rows[b + 2], rows[b + 3], rows[b + 4]);
            let c1 = [a2[0], a2[1], a2[2]];
            let c2 = [a3[0], a3[1], a3[2]];
            let c3 = [
                e[0] - c1[0] - c2[0],
                e[1] - c1[1] - c2[1],
                e[2] - c1[2] - c2[2],
            ];
            let r = [a2[3], a3[3], a4[0], a4[1]];
            // The mark is `varies + 2 * nodes`.
            let varies = (0.5 * a4[2]).fract() > 0.25;
            let d = tube_piece(q, e, t0, c1, c2, c3, r, varies, radius);
            if d < best {
                best = d;
            }
        }
    }
    let strength = rows[1][3];
    if strength != 0.0 {
        best -= tube_blend(
            p, radius, rows, best, strength, n_pieces, n_groups, group_size,
        );
    }
    best
}

/// Dispatch to the correct primitive SDF based on type.
///
/// Note: `PRIM_CURVE` requires its packed faces buffer and is handled
/// separately via `sd_curve_faces`.
#[inline]
pub fn eval_primitive(
    p_type: u32,
    p: [f64; 3],
    rounding: f64,
    rounding_type: f64,
    chamfer_smooth: f64,
    shape_param: f64,
    half_ext: [f64; 3],
    precomp_cone_n_x: f64,
    precomp_cone_n_y: f64,
    bevel: f64,
    bevel_profile: f64,
    bevel_chamfer_smooth: f64,
    taper: f64,
) -> f64 {
    match p_type {
        PRIM_SPHERE => {
            let r = half_ext[0].min(half_ext[1].min(half_ext[2]));
            sd_sphere(p, r)
        }
        PRIM_BOX => sd_box(p, half_ext, rounding, rounding_type, chamfer_smooth),
        PRIM_CYLINDER => {
            let r = half_ext[0].min(half_ext[1]);
            sd_cylinder(p, r, half_ext[2], rounding, rounding_type, chamfer_smooth)
        }
        PRIM_CONE => {
            let r = half_ext[0].min(half_ext[1]);
            let top_radius = r * shape_param;
            let d = sd_cone(
                p,
                half_ext[2],
                r,
                top_radius,
                rounding,
                rounding_type,
                chamfer_smooth,
                precomp_cone_n_x,
                precomp_cone_n_y,
            );
            // Clip to bbox
            let bx = (p[0].abs() - half_ext[0])
                .max(p[1].abs() - half_ext[1])
                .max(p[2].abs() - half_ext[2]);
            d.max(bx)
        }
        PRIM_TORUS => {
            let max_xz = half_ext[0].min(half_ext[2]);
            let minor_r = half_ext[1].min(max_xz * 0.5);
            let major_r = max_xz - minor_r;
            sd_torus(p, major_r, minor_r)
        }
        PRIM_CAPSULE => {
            let r = half_ext[0].min(half_ext[1]);
            let h = (half_ext[2] - r).max(0.0);
            sd_capsule(p, r, h)
        }
        PRIM_PRISM | PRIM_TRAPEZOID | PRIM_OBLONG => sd_bevel_family(
            p_type,
            p,
            half_ext,
            shape_param,
            bevel,
            bevel_profile,
            bevel_chamfer_smooth,
            rounding,
            rounding_type,
            chamfer_smooth,
            // A Trapezoid / Oblong tapers by its type (cap_ratio), never by
            // `taper` (the marshal sends 0 for them).
            if p_type == PRIM_PRISM { taper } else { 0.0 },
        ),
        _ => 1e10,
    }
}

#[cfg(test)]
mod oblong_tests;

#[cfg(test)]
mod curve_faces_tests;

#[cfg(test)]
mod taper_tests;

#[cfg(test)]
mod curve_revolve_tests;
