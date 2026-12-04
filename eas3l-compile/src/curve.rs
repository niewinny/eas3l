//! Rounded-polygon / Bézier curve geometry numeric core + Newell plane-frame
//! Byte-parity port of `engine/curve_faces.py`
//! (`compute_plane_frame`, `build_rounded_polygon_buffer`, `_vertex_fillet`,
//! `_corner_buffer`, `build_faces_from_bezier`, `sd_rounded_polygon_2d_ref`).
//!
//! Spline EXTRACTION stays Python (irreducibly bpy); this consumes the
//! Python-extracted cubic Bézier control points (`RawCurveSpline`). The packed
//! buffer is a header + 3 vec4/vtx, byte-mirrored by WGSL `sdCurveFaces` and
//! Rust `sd_curve_faces_2d`, so the field unpacks identically across all three.
//!
//! ## Curve-type coverage on the delta path
//!
//! * CURVE (8) — the outline as circular arcs and straight runs.
//!   `outline::outline_buffer` fits the 2D cubic-Bézier `segments` with arcs
//!   that meet tangent to tangent, keeps the path's corners exactly and
//!   rounds the convex ones with the cap rounding (see `outline.rs`), packed
//!   in the rounded-faces rows the `sdCurveFaces` shader consumes.
//!   `build_chain` (lib.rs) assigns the per-prim `curve_vert_start/count`
//!   after complete, context-checked construction with the prim's `bbox_center`.
//!   Excess complete output refuses instead of consuming a fitting budget.
//!   (`faces_from_bezier_oriented` below — a rounded polygon
//!   circumscribing the curve — was this prim's builder and is TEXT's.)
//!
//! * CURVE_REVOLVE (10) — `outline::revolve_buffer`: the profile's 2D
//!   segments (already in the revolve plane frame — Python projects them
//!   through `revolve_frame_from_flat` / XZ: x the distance from the axis,
//!   y the height) built into the SAME rounded-faces rows as CURVE, of the
//!   solid's cross-section on one side of the axis. Where the profile
//!   closes along or beyond the axis it is closed round the far side
//!   instead, so the walk never measures to the axis. Heights are centred
//!   on `bbox_center[2]`, the axis stays at x = 0; the spline's rounding
//!   rounds the profile's convex corners. `sdCurveRevolve` reads the rows
//!   at (distance from the axis, height). A Lathe that turns its SECTION
//!   ships a polygon instead (an NGON spline): `revolve_polygon_buffer`
//!   packs it with the NGON's own packer, its heights centred the same way.
//!
//! * CURVE_TUBE (9) — the swept-sphere tube. `tube::tube_buffer` turns the 3D
//!   cubic-Bézier `segments_3d` + per-segment endpoint radii into arc-length
//!   radius cubics, splits them into tame pieces and packs a header, group
//!   bounding boxes and 5 rows per piece for `sdCurveTube` (see `tube.rs`).
//!
//! * CURVE_RAIL (15) — a closed section swept along a 3D path.
//!   `rail::rail_buffer` turns the `segments_3d`, the per-segment endpoint
//!   scales (`seg_radii`) and twists (`seg_twists`) and the section's line
//!   into the section's edges, tame pieces with their frames and joints, and
//!   packs a header, the edges, group bounding boxes and 8 rows per piece
//!   for `sdCurveRail` (see `rail.rs`).
//!
//! CURVE, CURVE_REVOLVE, NGON and TEXT share the rounded-faces row layout in
//! the `curveVerts` SSBO (binding 32); the tube's rows and the rail's are
//! their own. A
//! degenerate / explicitly empty curve remains empty
//! (`curve_vert_count = 0`).

use crate::ir::RawTextContour;

mod checked;
mod outline;
mod rail;
mod tube;
pub use crate::scene_build::build_chain_with_checked_curves;
pub use checked::{
    check_chain_curves, check_curve, is_curve_primitive, CheckedCurve, CheckedCurveInputs,
    CheckedCurveTable, CurveCheckError,
};
pub use outline::{
    outline_buffer, revolve_buffer, revolve_holds_axis, revolve_notch_rounding, revolve_side_fit,
    revolve_side_rounding,
};
pub use rail::{
    rail_buffer, rail_end_rounding, rail_extent, rail_keep_slide, rail_keep_width,
    rail_outline_distance, rail_reach, rail_rings, rail_section_joints, rail_section_outline,
    rail_section_round, RailSection, JOINT_CORNER, JOINT_NONE, JOINT_SMOOTH, RAIL_GROUP_ROWS,
    RAIL_HEAD_ROWS, RAIL_OUTLINE_POINTS, RAIL_PIECE_ROWS, RAIL_SECTION_POINTS,
};
pub use tube::{
    tube_buffer, tube_extent, tube_radius_profile, tube_self_blend, TUBE_GROUP_ROWS,
    TUBE_PIECE_ROWS,
};

const EPS: f64 = 1e-9;

/// Plane-blend corner tightness `c_p = 4*(1 - 2^(-1/p))` for the analytic
/// SHARP/SOFT/TIGHT profiles — calibrated so the bisector cut depth at a
/// 90-degree corner matches the box-bevel L4/L3/L8 superellipse depths
/// (0.2250r / 0.2918r / 0.1174r).
const BLEND_C: [f64; 3] = [0.6364143, 0.8251979, 0.3319838]; // sharp, soft, tight

/// Best-fit plane frame for a 3D planar curve (Newell's method).
/// `(origin, x_axis, y_axis, z_axis)` orthonormal plane→local frame, or `None`
/// when degenerate (<3 points, collinear / zero-area loop) — the caller then
/// falls back to the local-XY identity frame. A flat local-XY CCW curve yields
/// EXACTLY the identity frame (legacy bit-for-bit path).
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneFrame {
    pub origin: [f64; 3],
    pub x_axis: [f64; 3],
    pub y_axis: [f64; 3],
    pub z_axis: [f64; 3],
}

#[must_use]
pub fn plane_frame(points: &[[f64; 3]]) -> Option<PlaneFrame> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    let (mut nx, mut ny, mut nz) = (0.0, 0.0, 0.0);
    let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let [x0, y0, z0] = points[i];
        let [x1, y1, z1] = points[(i + 1) % n];
        nx += (y0 - y1) * (z0 + z1);
        ny += (z0 - z1) * (x0 + x1);
        nz += (x0 - x1) * (y0 + y1);
        cx += x0;
        cy += y0;
        cz += z0;
    }
    let ln = (nx * nx + ny * ny + nz * nz).sqrt();
    if ln < EPS {
        return None;
    }
    nx /= ln;
    ny /= ln;
    nz /= ln;
    let dist = (cx * nx + cy * ny + cz * nz) / n as f64;
    let origin = [dist * nx, dist * ny, dist * nz];
    let (ax, ay, az) = if nx.abs() > 0.9 {
        (0.0, 1.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };
    let d = ax * nx + ay * ny + az * nz;
    let (mut ux, mut uy, mut uz) = (ax - d * nx, ay - d * ny, az - d * nz);
    let ul = (ux * ux + uy * uy + uz * uz).sqrt();
    if ul < EPS {
        return None;
    }
    ux /= ul;
    uy /= ul;
    uz /= ul;
    let vx = ny * uz - nz * uy;
    let vy = nz * ux - nx * uz;
    let vz = nx * uy - ny * ux;
    Some(PlaneFrame {
        origin,
        x_axis: [ux, uy, uz],
        y_axis: [vx, vy, vz],
        z_axis: [nx, ny, nz],
    })
}

fn signed_area(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut s = 0.0;
    for i in 0..n {
        let [x0, y0] = poly[i];
        let [x1, y1] = poly[(i + 1) % n];
        s += x0 * y1 - x1 * y0;
    }
    0.5 * s
}

/// Per-vertex fillet geometry. Returns
/// `(tprev, tnext, o, r_eff, reflex_sign, arc_mid_dir, cos_half, has_arc)`.
///
/// `min_convex` raises a CONVEX corner's radius to at least this value
/// (reflex corners keep the caller's radius — their interior offsets grow,
/// never pinch). Used by the cap-rounding roll: the extrude tail follows
/// interior offsets of the 2D field, and a convex corner whose radius is
/// below the cap rounding pinches those offsets into a degenerate cone
/// inside the roll band (visible shading artifact). Raising the radius to
/// the cap gives the Minkowski-closing surface — smooth through the whole
/// roll, tangent at the top face — the same semantics as the rounded BOX.
type Fillet = ([f64; 2], [f64; 2], [f64; 2], f64, f64, [f64; 2], f64, f64);

fn vertex_fillet(vp: [f64; 2], v: [f64; 2], vn: [f64; 2], r: f64, min_convex: f64) -> Fillet {
    let straight = (v, v, v, 0.0, 0.0, [1.0, 0.0], 1.0, 0.0);
    let ein = [v[0] - vp[0], v[1] - vp[1]];
    let eout = [vn[0] - v[0], vn[1] - v[1]];
    let lin = ein[0].hypot(ein[1]);
    let lout = eout[0].hypot(eout[1]);
    if lin < EPS || lout < EPS {
        return straight;
    }
    let uin = [ein[0] / lin, ein[1] / lin];
    let uout = [eout[0] / lout, eout[1] / lout];
    let dot = (uin[0] * uout[0] + uin[1] * uout[1]).clamp(-1.0, 1.0);
    let cross = uin[0] * uout[1] - uin[1] * uout[0];
    let theta = dot.acos();
    if theta < EPS || cross.abs() < EPS {
        return straight;
    }
    let s = if cross > 0.0 { 1.0 } else { -1.0 };
    let r = if s > 0.0 { r.max(min_convex) } else { r };
    let th2 = 0.5 * theta;
    let tan_th2 = th2.tan();
    let mut tdist = r * tan_th2;
    let cap = 0.5 * lin.min(lout);
    if tdist > cap {
        tdist = cap;
    }
    let r_eff = tdist / tan_th2;
    if r_eff < EPS || tdist < EPS {
        return straight;
    }
    let tprev = [v[0] - tdist * uin[0], v[1] - tdist * uin[1]];
    let tnext = [v[0] + tdist * uout[0], v[1] + tdist * uout[1]];
    let (mut bx, mut by) = (uout[0] - uin[0], uout[1] - uin[1]);
    let bl = bx.hypot(by);
    if bl < EPS {
        return straight;
    }
    bx /= bl;
    by /= bl;
    let off = r_eff / th2.cos();
    let o = [v[0] + bx * off, v[1] + by * off];
    let (amx, amy) = (v[0] - o[0], v[1] - o[1]);
    let aml = amx.hypot(amy);
    let amd = if aml > EPS {
        [amx / aml, amy / aml]
    } else {
        [1.0, 0.0]
    };
    let cos_half = th2.cos();
    (tprev, tnext, o, r_eff, s, amd, cos_half, 1.0)
}

/// Lower CHAMFER corners into exact outline geometry and pass the analytic
/// profiles through.
///
/// * CHAMFER (1): the corner becomes the classic chord cut — two new vertices
///   at the tangent points, profile 0. The vertex's `smooths[i]` becomes each
///   junction vertex's ROUND radius, so growing it melts the chamfer
///   continuously toward round at ANY angle (the junction arcs self-cap at
///   half their adjacent edges).
/// * SHARP/SOFT/TIGHT (2..4): pass through as single corners — the packer
///   emits them as analytic PLANE-BLEND corner kinds (one C1 `smax` fillet of
///   the two edge planes, exact at any angle; see `sd_curve_faces_2d`).
/// * ROUND (0) / degenerate corners pass through untouched (exact arc /
///   sharp vertex at eval).
///
/// The chamfer tangent setback matches `vertex_fillet` (`r·tan(theta/2)`
/// capped at half the shorter adjacent edge), so drag-clamp semantics stay
/// 1:1. `max_rows` bounds the packed size (`1 + 3n` rows): if the chamfer
/// expansion (+1 vertex per chamfered corner) exceeds it, chamfers degrade to
/// round (the analytic profiles never add rows). Returns per-vertex
/// `(points, radii, profiles)` for the packer.
///
/// `min_convex` is the packer's cap-rounding radius floor: a CONVEX chamfer
/// corner cuts its chord at `max(r, min_convex)` — without it a zero-radius
/// CHAMFER corner falls through the `r <= EPS` gate as ROUND, the packer
/// raise turns it into an arc, and switching the vertex's Corner Profile
/// visibly does nothing while the cap rounding is active. The junction
/// vertices keep `smooths[i]` here; the packer raise lifts them to the cap
/// (they are convex), keeping the roll pinch-free. `pts` is already CCW
/// (the caller orients first), so `cross > 0` = convex.
fn expand_corner_profiles(
    pts: &[[f64; 2]],
    rad: &[f64],
    prof: &[u32],
    smooths: &[f64],
    max_rows: usize,
    min_convex: f64,
) -> (Vec<[f64; 2]>, Vec<f64>, Vec<u32>, Vec<f64>) {
    let n = pts.len();
    let keep_smooth = prof
        .iter()
        .any(|&p| eas3l_sdf::profiles::is_custom_profile(f64::from(p)));
    // level 0: chamfers lower to chord cuts; level 1 (budget fallback): they
    // degrade to round. Sharp/soft/tight pass through at BOTH levels (they
    // cost no extra rows).
    for level in 0..=1usize {
        let mut out_p: Vec<[f64; 2]> = Vec::with_capacity(n * 2);
        let mut out_r: Vec<f64> = Vec::with_capacity(n * 2);
        let mut out_prof: Vec<u32> = Vec::with_capacity(n * 2);
        let mut out_smooth = if keep_smooth {
            Vec::with_capacity(n * 2)
        } else {
            Vec::new()
        };
        for i in 0..n {
            let v = pts[i];
            let r = rad[i];
            let pr = prof[i];
            if pr != 1 || level >= 1 {
                out_p.push(v);
                out_r.push(r);
                out_prof.push(if pr == 1 { 0 } else { pr });
                if keep_smooth {
                    out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
                }
                continue;
            }
            let vp = pts[(i + n - 1) % n];
            let vn = pts[(i + 1) % n];
            let ein = [v[0] - vp[0], v[1] - vp[1]];
            let eout = [vn[0] - v[0], vn[1] - v[1]];
            let lin = ein[0].hypot(ein[1]);
            let lout = eout[0].hypot(eout[1]);
            if lin < EPS || lout < EPS {
                out_p.push(v);
                out_r.push(r);
                out_prof.push(0);
                if keep_smooth {
                    out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
                }
                continue;
            }
            let uin = [ein[0] / lin, ein[1] / lin];
            let uout = [eout[0] / lout, eout[1] / lout];
            let dot = (uin[0] * uout[0] + uin[1] * uout[1]).clamp(-1.0, 1.0);
            let cross = uin[0] * uout[1] - uin[1] * uout[0];
            // Convex chamfers cut at the raised radius (the cap floor), so a
            // zero-radius CHAMFER still chords while cap rounding is active.
            let r = if cross > 0.0 { r.max(min_convex) } else { r };
            let theta = dot.acos();
            if r <= EPS || theta < EPS || cross.abs() < EPS {
                out_p.push(v);
                out_r.push(r);
                out_prof.push(0);
                if keep_smooth {
                    out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
                }
                continue;
            }
            let th2 = 0.5 * theta;
            let mut tdist = r * th2.tan();
            let cap = 0.5 * lin.min(lout);
            if tdist > cap {
                tdist = cap;
            }
            if tdist < EPS {
                out_p.push(v);
                out_r.push(r);
                out_prof.push(0);
                if keep_smooth {
                    out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
                }
                continue;
            }
            // CHAMFER: chord cut; the junction verts' round radius is this
            // vertex's smooth (self-capped by the round builder's fillet).
            let sm = smooths.get(i).copied().unwrap_or(0.0).max(0.0);
            out_p.push([v[0] - tdist * uin[0], v[1] - tdist * uin[1]]);
            out_r.push(sm);
            out_prof.push(0);
            if keep_smooth {
                out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
            }
            out_p.push([v[0] + tdist * uout[0], v[1] + tdist * uout[1]]);
            out_r.push(sm);
            out_prof.push(0);
            if keep_smooth {
                out_smooth.push(smooths.get(i).copied().unwrap_or(0.0));
            }
        }
        let rows_needed = 1 + 3 * out_p.len(); // the (1 + 3N) × 4 buffer rows
        if rows_needed <= max_rows || level == 1 {
            return (out_p, out_r, out_prof, out_smooth);
        }
    }
    unreachable!("level 1 always returns");
}

/// Pack the rounded-polygon `(1 + 3N) × 4` f32 buffer, choosing a fillet
/// PROFILE per corner. `vertices` is the ordered closed-loop (auto-oriented to
/// CCW); `radii` the per-vertex desired fillet radius; `profiles` the
/// per-vertex corner profile 0..4 (round/chamfer/sharp/soft/tight — an empty
/// or wrong-length list means all-ROUND); `smooths` the per-vertex chamfer
/// smooth; `max_rows` the caller's curve-vert budget. `None` if < 3 verts.
///
/// CHAMFER corners are LOWERED at build time by [`expand_corner_profiles`]
/// into plain vertices (a chord cut with round junction arcs — the smooth is
/// consumed here, per vertex, not packed); SHARP/SOFT/TIGHT pack as the
/// analytic PLANE-BLEND corner kinds 3/4/5 (a C1 `smax` fillet of the two
/// edge planes, exact at any angle). The header keeps the 4-slot
/// `[n, 0, 0, 0]` layout.
///
/// `min_convex_radius` (the prim's CAP rounding, 0 = off) raises every
/// convex corner's effective radius to at least that value — including the
/// round junction arcs a lowered chamfer emits (the chamfer CHORD itself
/// keeps the user's size: the raise happens per emitted corner, after
/// lowering). Without it the cap roll pinches at any convex corner tighter
/// than the cap (see `vertex_fillet`). Reflex corners are untouched.
#[must_use]
pub fn build_rounded_polygon_buffer_profiled(
    vertices: &[[f64; 2]],
    radii: &[f64],
    profiles: &[u32],
    smooths: &[f64],
    max_rows: usize,
    min_convex_radius: f64,
) -> Option<Vec<[f32; 4]>> {
    build_rounded_polygon_buffer_oriented(
        vertices,
        radii,
        profiles,
        smooths,
        max_rows,
        min_convex_radius,
        false,
    )
}

/// [`build_rounded_polygon_buffer_profiled`] with the loop's ORIENTATION
/// under the caller's control. `keep_orientation = false` normalises the
/// polygon to CCW (every solid outline). `true` packs the vertices in the
/// order given: the field's sign conventions are orientation-relative
/// (material on the LEFT of travel — face interiors, the arcs' radial signs,
/// and `vertex_fillet`'s convex/reflex split with its `min_convex_radius`
/// floor), so a HOLE contour passed clockwise reads as a hole, with the floor
/// on the glyph-convex corners, and the walk needs no per-contour sign flag.
/// Used by `text_faces_buffer`.
#[must_use]
pub fn build_rounded_polygon_buffer_oriented(
    vertices: &[[f64; 2]],
    radii: &[f64],
    profiles: &[u32],
    smooths: &[f64],
    max_rows: usize,
    min_convex_radius: f64,
    keep_orientation: bool,
) -> Option<Vec<[f32; 4]>> {
    let n = vertices.len();
    if n < 3 {
        return None;
    }
    let mut pts: Vec<[f64; 2]> = vertices.to_vec();
    let mut rad: Vec<f64> = radii.iter().map(|r| r.max(0.0)).collect();
    // Per-vertex profiles come straight off the wire. Clamp to the profiles
    // that exist: `kind = 1 + prof` selects `BLEND_C[prof - 2]` for the three
    // analytic plane-blends below, so an out-of-range value indexed a
    // 3-entry table out of bounds and PANICKED across the FFI boundary
    // instead of degrading — the same fail-soft the decoder's other wire
    // counts get.
    let mut prof: Vec<u32> = if profiles.len() == n {
        profiles
            .iter()
            .map(|&p| {
                if p <= 4 || eas3l_sdf::profiles::is_custom_profile(f64::from(p)) {
                    p
                } else {
                    0
                }
            })
            .collect()
    } else {
        vec![0; n]
    };
    let mut smo: Vec<f64> = if smooths.len() == n {
        smooths.to_vec()
    } else {
        vec![0.0; n]
    };
    if !keep_orientation && signed_area(&pts) < 0.0 {
        pts.reverse();
        rad.reverse();
        prof.reverse();
        smo.reverse();
    }
    if prof.iter().any(|&p| p != 0) {
        let (ep, er, eprof, esmooth) = expand_corner_profiles(
            &pts,
            &rad,
            &prof,
            &smo,
            max_rows,
            min_convex_radius.max(0.0),
        );
        pts = ep;
        rad = er;
        prof = eprof;
        if !esmooth.is_empty() {
            smo = esmooth;
        }
    } else {
        prof = vec![0; pts.len()];
    }
    let n = pts.len();
    let mut rows: Vec<[f32; 4]> = Vec::with_capacity(1 + 3 * n);
    rows.push([n as f32, 0.0, 0.0, 0.0]);
    for i in 0..n {
        let vp = pts[(i + n - 1) % n];
        let v = pts[i];
        let vn = pts[(i + 1) % n];
        let (tprev, tnext, o, r_eff, s, amd, cos_half, has_arc) =
            vertex_fillet(vp, v, vn, rad[i], min_convex_radius.max(0.0));
        // Corner KIND: 0 = sharp vertex, 1 = round arc, 3/4/5 = the analytic
        // PLANE-BLEND profiles sharp/soft/tight (kind = 1 + profile; kind 2 =
        // ex-chamfer is never emitted — chamfer lowers to a chord cut with
        // round junction arcs in expand_corner_profiles).
        let kind: f64 = if has_arc > 0.5 {
            if prof[i] == 0 {
                1.0
            } else {
                1.0 + f64::from(prof[i])
            }
        } else {
            0.0
        };
        rows.push([
            tprev[0] as f32,
            tprev[1] as f32,
            tnext[0] as f32,
            tnext[1] as f32,
        ]);
        rows.push([o[0] as f32, o[1] as f32, r_eff as f32, s as f32]);
        if kind > 2.5 {
            // Blend corners don't use the wedge (amd, cos_half) at eval — the
            // gate is two cross products against na/nb — so the slot carries
            // the PRECOMPUTED blend width `k = c_p * tdist * sin(interior)`
            // instead (tdist = |V - Tprev|; sin(interior) = sin(turn) =
            // 2 * cos_half * sqrt(1 - cos_half^2)).
            let tdist = ((v[0] - tprev[0]).powi(2) + (v[1] - tprev[1]).powi(2)).sqrt();
            let sin_th2 = (1.0 - cos_half * cos_half).max(0.0).sqrt();
            let c = if prof[i] <= 4 {
                BLEND_C[(prof[i] - 2) as usize]
            } else {
                0.25
            };
            let k = c * tdist * 2.0 * cos_half * sin_th2;
            let smooth = if prof[i] >= 5 {
                smo[i].max(0.0).min(k * 0.5)
            } else {
                0.0
            };
            rows.push([k as f32, smooth as f32, 0.0, kind as f32]);
        } else {
            rows.push([amd[0] as f32, amd[1] as f32, cos_half as f32, kind as f32]);
        }
    }
    Some(rows)
}

/// Pack a CURVE_REVOLVE (10) profile given as a POLYGON — a Lathe that turns
/// its section (a star, a polygon, a rectangle) rather than its points: the
/// faces packer's rows of `vertices` ([`build_rounded_polygon_buffer_profiled`],
/// every corner filleted by its radius with its profile, the arcs exact: the
/// rows a Section's extrusion reads), in the revolve plane — x the distance
/// from the axis, y the height — the heights centred on `center_y` (the
/// prim's `bbox_center`), the axis left at x = 0.
///
/// The kernel reads the rows at a distance from the axis, never below zero,
/// so what of the polygon lies beyond the axis is turned by nothing: one
/// that stays off the axis turns whole (a ring of that section); one
/// centred on it turns its own half (a ball) — the field the distance to the
/// turned surface wherever the polygon mirrors itself about the axis, and
/// never more than it where it does not (the far half's edges are measured
/// too). `None` for fewer than three vertices, or more rows than `max_rows`
/// (the chain's curve budget left).
#[must_use]
pub fn revolve_polygon_buffer(
    vertices: &[[f64; 2]],
    radii: &[f64],
    profiles: &[u32],
    smooths: &[f64],
    center_y: f64,
    max_rows: usize,
) -> Option<Vec<[f32; 4]>> {
    let n = vertices.len();
    if n < 3 || 1 + 3 * n > max_rows {
        return None;
    }
    let shifted: Vec<[f64; 2]> = vertices.iter().map(|v| [v[0], v[1] - center_y]).collect();
    build_rounded_polygon_buffer_profiled(&shifted, radii, profiles, smooths, max_rows, 0.0)
}

// --- Bézier → circumscribing rounded polygon -------------------------------

type Pt = [f64; 2];
type Seg = [Pt; 4];

fn cubic_eval(seg: &Seg, t: f64) -> Pt {
    let [p0, p1, p2, p3] = seg;
    let u = 1.0 - t;
    let a = u * u * u;
    let b = 3.0 * u * u * t;
    let c = 3.0 * u * t * t;
    let d = t * t * t;
    [
        a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
        a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    ]
}

fn cubic_deriv(seg: &Seg, t: f64) -> (Pt, Pt) {
    let [p0, p1, p2, p3] = seg;
    let u = 1.0 - t;
    let b1x =
        3.0 * (u * u * (p1[0] - p0[0]) + 2.0 * u * t * (p2[0] - p1[0]) + t * t * (p3[0] - p2[0]));
    let b1y =
        3.0 * (u * u * (p1[1] - p0[1]) + 2.0 * u * t * (p2[1] - p1[1]) + t * t * (p3[1] - p2[1]));
    let b2x = 6.0 * (u * (p2[0] - 2.0 * p1[0] + p0[0]) + t * (p3[0] - 2.0 * p2[0] + p1[0]));
    let b2y = 6.0 * (u * (p2[1] - 2.0 * p1[1] + p0[1]) + t * (p3[1] - 2.0 * p2[1] + p1[1]));
    ([b1x, b1y], [b2x, b2y])
}

fn curvature_radius(seg: &Seg, t: f64) -> f64 {
    let ([b1x, b1y], [b2x, b2y]) = cubic_deriv(seg, t);
    let speed = b1x.hypot(b1y);
    let cross = (b1x * b2y - b1y * b2x).abs();
    if speed < EPS || cross < 1e-12 {
        1e9
    } else {
        speed * speed * speed / cross
    }
}

fn tangent_at(seg: &Seg, t: f64) -> Pt {
    let ([b1x, b1y], _) = cubic_deriv(seg, t);
    let ln = b1x.hypot(b1y);
    if ln > EPS {
        return [b1x / ln, b1y / ln];
    }
    let (dx, dy) = (seg[3][0] - seg[0][0], seg[3][1] - seg[0][1]);
    let ln = dx.hypot(dy);
    if ln > EPS {
        [dx / ln, dy / ln]
    } else {
        [1.0, 0.0]
    }
}

fn line_intersect(p: Pt, d: Pt, q: Pt, e: Pt) -> Option<Pt> {
    let denom = d[0] * e[1] - d[1] * e[0];
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / denom;
    Some([p[0] + t * d[0], p[1] + t * d[1]])
}

fn corner_buffer(
    segs: &[Seg],
    seg_ts: &[Vec<f64>],
    cen: Pt,
    min_convex: f64,
    keep_orientation: bool,
) -> Option<Vec<[f32; 4]>> {
    let mut samples: Vec<(Pt, Pt)> = Vec::new();
    let mut span_rad: Vec<f64> = Vec::new();
    for (i, seg) in segs.iter().enumerate() {
        let ts = &seg_ts[i];
        for (idx, &t) in ts.iter().enumerate() {
            samples.push((cubic_eval(seg, t), tangent_at(seg, t)));
            let t_next = if idx + 1 < ts.len() { ts[idx + 1] } else { 1.0 };
            let rmid = curvature_radius(seg, 0.5 * (t + t_next));
            // A span is STRAIGHT when its curvature radius dwarfs the span
            // itself, not only past an absolute 1e8. Blender's float32
            // VECTOR handles sit ~1e-9 off the chord, which reads as a radius
            // of 1e5..1e6 — "curved" under the absolute rule — and the fillet
            // builder then parks an arc centre a million units away whose
            // confident-sign band (2r) covers the whole plane: every point
            // along the edge's extension read "inside" (text glyphs are
            // mostly straight VECTOR spans; "X" exploded, 2026-09-22). At
            // 1e3× the span an arc's sagitta is span/8000, far under the fit
            // tolerance, so nothing visible changes for real curves.
            let pa = cubic_eval(seg, t);
            let pb = cubic_eval(seg, t_next);
            let span = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
            span_rad.push(if rmid >= 1e8 || rmid > 1e3 * span {
                0.0
            } else {
                rmid
            });
        }
    }
    let n = samples.len();
    if n < 3 {
        return None;
    }
    let mut verts: Vec<Pt> = Vec::with_capacity(n);
    let mut rads: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let (pi, ti) = samples[i];
        let (pj, tj) = samples[j];
        let mid = [0.5 * (pi[0] + pj[0]), 0.5 * (pi[1] + pj[1])];
        let q = match line_intersect(pi, ti, pj, tj) {
            None => mid,
            Some(q) => {
                let span = (pj[0] - pi[0]).hypot(pj[1] - pi[1]);
                if (q[0] - mid[0]).hypot(q[1] - mid[1]) > 50.0 * (span + EPS) {
                    mid
                } else {
                    q
                }
            }
        };
        verts.push([q[0] - cen[0], q[1] - cen[1]]);
        rads.push(span_rad[i]);
    }
    build_rounded_polygon_buffer_oriented(
        &verts,
        &rads,
        &[],
        &[],
        usize::MAX,
        min_convex,
        keep_orientation,
    )
}

/// Build the circumscribing rounded polygon for 2D cubic Bézier `segments`
/// (`build_faces_from_bezier`). Iterative tolerance refinement against the
/// built field. Returns the packed `(1 + 3N) × 4` buffer, or `None`.
///
/// This is the fit of a TEXT prim's glyph contours (`text_faces_buffer`).
/// The CURVE prim was built with it too and now has its own builder
/// (`outline::outline_buffer`): this one reads tangents at segment starts
/// only, so a curve that runs into a corner loses the corner, and its
/// fillets share polygon edges by halves, which leaves flats and bumps
/// along a curve.
///
/// `min_convex_radius` (the prim's cap rounding, 0 = off) floors the
/// generated convex-corner radii before the shared extrude tail. NGON does not
/// use this floor: its independent per-vertex radii own the side silhouette.
/// The refinement loop fits the UNRAISED polygon to the
/// Bézier (its dynamics stay byte-identical to the floor-less build); the
/// floor is applied once, on the FINAL buffer, after convergence. Where the
/// samples sit dense (continuously tight curvature) the raise saturates at
/// half the local edge — the floor fully fixes isolated sharp corners
/// between longer spans, which is the visible artifact case.
///
/// The loop ORIENTATION is under the caller's control
/// (see [`build_rounded_polygon_buffer_oriented`]): `false` normalises to
/// CCW, `true` keeps the segments' own direction — `text_faces_buffer` passes
/// holes clockwise so the shared field reads them as holes.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn faces_from_bezier_oriented(
    segments: &[Seg],
    is_cyclic: bool,
    center: Option<Pt>,
    max_points: usize,
    tol: Option<f64>,
    max_passes: usize,
    min_convex_radius: f64,
    keep_orientation: bool,
) -> Option<Vec<[f32; 4]>> {
    if segments.is_empty() {
        return None;
    }
    let mut segs: Vec<Seg> = segments.to_vec();
    if !is_cyclic {
        let a = segs[segs.len() - 1][3];
        let b = segs[0][0];
        if (b[0] - a[0]).hypot(b[1] - a[1]) > EPS {
            let p1 = [a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0];
            let p2 = [
                a[0] + 2.0 * (b[0] - a[0]) / 3.0,
                a[1] + 2.0 * (b[1] - a[1]) / 3.0,
            ];
            segs.push([a, p1, p2, b]);
        }
    }
    if segs.len() < 2 {
        return None;
    }

    let pts: Vec<Pt> = segs.iter().flat_map(|s| s.iter().copied()).collect();
    let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
    let xmin = xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ymin = ys.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut diag = (xmax - xmin).hypot(ymax - ymin);
    if diag == 0.0 {
        diag = 1.0;
    }
    let tol = tol.unwrap_or(0.004 * diag);
    let cen = center.unwrap_or([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)]);

    let mut seg_ts: Vec<Vec<f64>> = segs.iter().map(|_| vec![0.0]).collect();
    while seg_ts.iter().map(Vec::len).sum::<usize>() < 3 {
        // Index of the segment with the FEWEST samples (Python `min(..., key=len)`).
        let i = (0..segs.len()).min_by_key(|&k| seg_ts[k].len()).unwrap();
        let mut bounds = seg_ts[i].clone();
        bounds.push(1.0);
        let gi = (0..seg_ts[i].len())
            .max_by(|&a, &b| {
                (bounds[a + 1] - bounds[a])
                    .partial_cmp(&(bounds[b + 1] - bounds[b]))
                    .unwrap()
            })
            .unwrap();
        seg_ts[i].push(0.5 * (bounds[gi] + bounds[gi + 1]));
        seg_ts[i].sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    let mut buf = corner_buffer(&segs, &seg_ts, cen, 0.0, keep_orientation);
    for _ in 0..max_passes {
        let cur = buf.as_ref()?.clone();
        let total: usize = seg_ts.iter().map(Vec::len).sum();
        if total >= max_points {
            break;
        }
        let mut inserted = false;
        let mut running_total = total;
        for (i, seg) in segs.iter().enumerate() {
            let ts = seg_ts[i].clone();
            let mut adds: Vec<f64> = Vec::new();
            for idx in 0..ts.len() {
                let t0 = ts[idx];
                let t1 = if idx + 1 < ts.len() { ts[idx + 1] } else { 1.0 };
                let mut dev = 0.0;
                for f in [0.25, 0.5, 0.75] {
                    let p = cubic_eval(seg, t0 + (t1 - t0) * f);
                    let d = sd_rounded_polygon_2d_ref([p[0] - cen[0], p[1] - cen[1]], &cur).abs();
                    if d > dev {
                        dev = d;
                    }
                }
                if dev > tol && running_total + adds.len() < max_points {
                    adds.push(0.5 * (t0 + t1));
                }
            }
            if !adds.is_empty() {
                running_total += adds.len();
                let mut merged = ts;
                merged.extend(adds);
                merged.sort_by(|a, b| a.partial_cmp(b).unwrap());
                seg_ts[i] = merged;
                inserted = true;
            }
        }
        if !inserted {
            break;
        }
        buf = corner_buffer(&segs, &seg_ts, cen, 0.0, keep_orientation);
    }
    if min_convex_radius > 0.0 {
        // One raised rebuild from the CONVERGED sample set — the refinement
        // fitted the true outline; the floor is the intentional deviation.
        return corner_buffer(&segs, &seg_ts, cen, min_convex_radius, keep_orientation);
    }
    buf
}

/// Reference rounded-polygon SDF (mirrors Rust `sd_curve_faces_2d` / WGSL
/// `sdCurveFaces2D` / Python `sd_rounded_polygon_2d_ref`). `data` is the
/// packed `(1 + 3N) × 4` buffer.
#[must_use]
pub fn sd_rounded_polygon_2d_ref(p: [f64; 2], data: &[[f32; 4]]) -> f64 {
    let n = data[0][0].round() as usize;
    // Winding over the 2N tangent-point polygon.
    let mut tp: Vec<[f64; 2]> = Vec::with_capacity(2 * n);
    for i in 0..n {
        let b = 1 + 3 * i;
        tp.push([data[b][0] as f64, data[b][1] as f64]);
        tp.push([data[b][2] as f64, data[b][3] as f64]);
    }
    let m = tp.len();
    let mut sw = 1.0f64;
    for k in 0..m {
        let [ax, ay] = tp[k];
        let [bx, by] = tp[(k + m - 1) % m];
        let (ex, ey) = (bx - ax, by - ay);
        let (wx, wy) = (p[0] - ax, p[1] - ay);
        let ca = p[1] >= ay;
        let cb = p[1] < by;
        let cc = ex * wy > ey * wx;
        if (ca && cb && cc) || (!ca && !cb && !cc) {
            sw = -sw;
        }
    }

    let mut best_abs = 1e30f64;
    let mut best_signed: Option<f64> = None;
    for i in 0..n {
        let base = 1 + 3 * i;
        let tnext = [data[base][2] as f64, data[base][3] as f64];
        let o = [data[base + 1][0] as f64, data[base + 1][1] as f64];
        let r = data[base + 1][2] as f64;
        let s = data[base + 1][3] as f64;
        let amd = [data[base + 2][0] as f64, data[base + 2][1] as f64];
        let cos_half = data[base + 2][2] as f64;
        let kind = data[base + 2][3] as f64;
        let nb = 1 + 3 * ((i + 1) % n);
        let tprev_next = [data[nb][0] as f64, data[nb][1] as f64];

        let (ax, ay) = (tnext[0], tnext[1]);
        let (dx, dy) = (tprev_next[0] - ax, tprev_next[1] - ay);
        let l2 = dx * dx + dy * dy;
        if l2 > 1e-18 {
            let t = (((p[0] - ax) * dx + (p[1] - ay) * dy) / l2).clamp(0.0, 1.0);
            let (cx, cy) = (ax + t * dx, ay + t * dy);
            let d = (p[0] - cx).hypot(p[1] - cy);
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
            let d = (p[0] - ax).hypot(p[1] - ay);
            if d < best_abs {
                best_abs = d;
                best_signed = None;
            }
        }

        // Round arc for any fillet. This reference oracle's only live use is the
        // Bezier corner refinement (`corner_buffer`) + `curve_parity`,
        // whose corners are ALWAYS round; the ngon profile corners (kind >= 2)
        // are evaluated only by the CPU (`sd_curve_faces_2d`) / GPU pair, so the
        // oracle deliberately treats every filleted corner as round.
        if kind > 0.5 {
            let (dvx, dvy) = (p[0] - o[0], p[1] - o[1]);
            let ln = dvx.hypot(dvy);
            if ln > 1e-12 && (dvx / ln * amd[0] + dvy / ln * amd[1]) >= cos_half {
                let d = (ln - r).abs();
                if d < best_abs {
                    best_abs = d;
                    best_signed = if ln <= 2.0 * r {
                        Some(s * (ln - r))
                    } else {
                        None
                    };
                }
            }
        }
    }
    best_signed.unwrap_or(sw * best_abs)
}

// --- TEXT (14) — glyph outlines: many contours, one buffer ------------------

/// Coarse polygon of a contour (8 samples per cubic segment), orientation
/// preserving — for the nesting test only.
fn contour_polygon(segs: &[Seg]) -> Vec<Pt> {
    let mut poly = Vec::with_capacity(segs.len() * 8);
    for seg in segs {
        for k in 0..8 {
            poly.push(cubic_eval(seg, f64::from(k) / 8.0));
        }
    }
    poly
}

fn polygon_bbox(poly: &[Pt]) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in poly {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    b
}

/// Even-odd point-in-polygon (crossing parity) — the same fill rule the
/// field's winding applies, so nesting depth and rendered fill agree.
fn point_in_polygon(p: Pt, poly: &[Pt]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        if (yi > p[1]) != (yj > p[1]) {
            let x = xi + (p[1] - yi) * (xj - xi) / (yj - yi);
            if p[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Rewrite a packed single-contour buffer's header to `(n, cx, cy, r)`: the
/// bounding circle of every point the contour's pieces can reach — each
/// vertex's two tangent points and the vertex itself (recovered from the arc
/// centre for round corners) — plus slack for the f32 store. The faces are
/// chords between tangent points and every fillet arc lies inside its
/// vertex/tangent triangle, so no candidate of the contour lies outside the
/// circle and the walk may skip the contour EXACTLY. A plane-blend corner
/// (kind > 2.5) breaks that bound (its candidate is a plane value, not a
/// distance), so such a contour gets `r = 0` = never culled.
fn contour_header(rows: &[[f32; 4]]) -> [f32; 4] {
    let n = rows[0][0].max(0.0) as usize;
    let mut pts: Vec<Pt> = Vec::with_capacity(3 * n);
    let mut blend = false;
    for i in 0..n {
        let r1 = rows[1 + 3 * i];
        let r2 = rows[2 + 3 * i];
        let r3 = rows[3 + 3 * i];
        pts.push([f64::from(r1[0]), f64::from(r1[1])]);
        pts.push([f64::from(r1[2]), f64::from(r1[3])]);
        let kind = f64::from(r3[3]);
        if kind > 2.5 {
            blend = true;
        }
        if kind > 0.5 {
            let (ox, oy, re) = (f64::from(r2[0]), f64::from(r2[1]), f64::from(r2[2]));
            let (ax, ay, ch) = (f64::from(r3[0]), f64::from(r3[1]), f64::from(r3[2]));
            if ch > EPS {
                let off = re / ch;
                pts.push([ox + ax * off, oy + ay * off]);
            }
        }
    }
    if blend || pts.is_empty() {
        return [n as f32, 0.0, 0.0, 0.0];
    }
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &pts {
        xmin = xmin.min(p[0]);
        xmax = xmax.max(p[0]);
        ymin = ymin.min(p[1]);
        ymax = ymax.max(p[1]);
    }
    let c = [0.5 * (xmin + xmax), 0.5 * (ymin + ymax)];
    let mut r: f64 = 0.0;
    for p in &pts {
        r = r.max((p[0] - c[0]).hypot(p[1] - c[1]));
    }
    // Slack: the f32 store of c / r and the walk's f32 length must never
    // shrink the circle below a true candidate.
    r = r * (1.0 + 1e-4) + 1e-6;
    [n as f32, c[0] as f32, c[1] as f32, r as f32]
}

/// Pack a TEXT (14) prim: every glyph contour's rounded polygon
/// (`faces_from_bezier_oriented`, its tolerance rule and cap-rounding floor)
/// concatenated into ONE buffer, each with its `(n, cx, cy, r)` header, all
/// centred on the prim `bbox_center` like CURVE.
///
/// * Orientation by NESTING DEPTH — the crossing parity of the contour's own
///   points against every other contour, majority of three (a point can sit
///   ON another contour's edge, where parity is arbitrary): even = a solid
///   outline, packed CCW; odd = a hole, packed CW. The shared field's sign
///   conventions are orientation-relative (material on the left of travel),
///   so a clockwise hole reads as a hole and `vertex_fillet`'s convex floor
///   lands on the glyph-convex corners of the hole — no per-contour flag in
///   the walk. Outlines pack before holes, and a hole packs only once an
///   outline containing it has — a lone clockwise polygon would invert the
///   field, so it is skipped instead.
/// * Exact budget: every contour needs at least `1 + 3·segments` rows (the
///   fit never samples below one point per segment) and the surplus is split
///   evenly as extra refinement points, so `Σ(1 + 3·segments) <= max_rows`
///   GUARANTEES every contour packs; past that, contours drop WHOLE from the
///   first that overflows (a truncated polygon would be a different shape),
///   and the Python side flags exactly that case. A degenerate contour is
///   skipped, never fails the prim.
#[must_use]
pub fn text_faces_buffer(
    contours: &[RawTextContour],
    center: Pt,
    max_rows: usize,
    min_convex_radius: f64,
) -> Option<Vec<[f32; 4]>> {
    let live: Vec<&RawTextContour> = contours.iter().filter(|c| !c.segments.is_empty()).collect();
    if live.is_empty() || max_rows < 4 {
        return None;
    }
    let n_c = live.len();
    let polys: Vec<Vec<Pt>> = live.iter().map(|c| contour_polygon(&c.segments)).collect();
    let boxes: Vec<[f64; 4]> = polys.iter().map(|p| polygon_bbox(p)).collect();
    let contains = |j: usize, p: Pt| -> bool {
        let b = boxes[j];
        polys[j].len() >= 3
            && p[0] >= b[0]
            && p[0] <= b[2]
            && p[1] >= b[1]
            && p[1] <= b[3]
            && point_in_polygon(p, &polys[j])
    };
    let reps: Vec<[Pt; 3]> = polys
        .iter()
        .map(|p| [p[0], p[p.len() / 3], p[(2 * p.len()) / 3]])
        .collect();
    let depths: Vec<usize> = (0..n_c)
        .map(|i| {
            let counts =
                reps[i].map(|rep| (0..n_c).filter(|&j| j != i && contains(j, rep)).count());
            let want_odd = counts.iter().filter(|&&c| !c.is_multiple_of(2)).count() >= 2;
            counts
                .into_iter()
                .find(|c| c.is_multiple_of(2) != want_odd)
                .unwrap_or(0)
        })
        .collect();
    let mut order: Vec<usize> = (0..n_c).collect();
    order.sort_by_key(|&i| depths[i]);
    let rows_min: usize = live.iter().map(|c| 1 + 3 * c.segments.len()).sum();
    let surplus = max_rows.saturating_sub(rows_min) / 3 / n_c;
    let mut rows: Vec<[f32; 4]> = Vec::new();
    let mut packed = vec![false; n_c];
    for &i in &order {
        let c = live[i];
        let is_hole = !depths[i].is_multiple_of(2);
        if is_hole {
            let has_outer = reps[i].iter().any(|&rep| {
                (0..n_c)
                    .any(|j| j != i && packed[j] && depths[j].is_multiple_of(2) && contains(j, rep))
            });
            if !has_outer {
                continue;
            }
        }
        let is_ccw = signed_area(&polys[i]) > 0.0;
        let mut segs: Vec<Seg> = c.segments.clone();
        if is_hole == is_ccw {
            segs.reverse();
            for s in &mut segs {
                s.reverse();
            }
        }
        let Some(mut buf) = faces_from_bezier_oriented(
            &segs,
            c.is_cyclic,
            Some(center),
            c.segments.len() + surplus,
            None,
            7,
            min_convex_radius,
            true,
        ) else {
            continue;
        };
        if rows.len() + buf.len() > max_rows {
            break;
        }
        buf[0] = contour_header(&buf);
        rows.extend_from_slice(&buf);
        packed[i] = true;
    }
    if rows.len() < 4 {
        None
    } else {
        Some(rows)
    }
}

// --- f64 CPU-mesher emitters (convert / bake mesher path) -------------------
//
// The viewport RENDER path packs curve geometry into the f32 `CurveVert` SSBO
// via the builders above. The convert-to-mesh CPU mesher (sdf)
// wants the SAME geometry in its f64 `Primitive` representation: it widens the
// f32 rows of those builders, never a parallel f64 build, so the mesher's curve
// is the viewport's byte for byte (`check_curve`, then `cpu::canonical_curve_rows`).
