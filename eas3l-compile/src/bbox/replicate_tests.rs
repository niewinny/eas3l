use super::*;
use crate::ir::{MeshGridRef, ObjectId};

fn prim_with_bbox(value: f32) -> PrimIR {
    PrimIR {
        obj: ObjectId(1),
        inv_matrix: [0.0; 16],
        prim_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [0.0; 3],
        bbox_min: [value; 3],
        bbox_max: [value; 3],
        min_scale: 1.0,
        dist_fidelity: 1.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [1.0; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: MeshGridRef::default(),
    }
}

fn scope(kind: ScopeKind, flags: i32, flip: i32, offset: [f64; 3]) -> ScopeEntry {
    ScopeEntry {
        kind,
        origin: [0.0; 3],
        axis_x: offset, // Array reads the per-copy shift from axis_x
        axis_y: [0.0, 1.0, 0.0],
        axis_z: [0.0, 0.0, 1.0],
        flags,
        flip_flags: flip,
        blend_radius: 0.0,
        array_smooth: 0.0,
        pad5: 0,
    }
}

fn expand_box_for_scopes(
    bmin: [f64; 3],
    bmax: [f64; 3],
    scopes: &[ScopeEntry],
    include_array_smooth: bool,
) -> ([f64; 3], [f64; 3]) {
    let (lo, hi, _) = expand_box_for_scopes_with_pad(bmin, bmax, scopes, include_array_smooth);
    (lo, hi)
}

fn mirror_x() -> ScopeEntry {
    let mut e = scope(ScopeKind::Mirror, 1, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0]; // identity frame at the origin
    e
}

#[test]
fn mirror_replicates_off_center_box_exactly() {
    // Box [1,2]³ mirrored across x=0 → covers its image [-2,-1] on x too.
    let (lo, hi) = replicate_box_for_scopes([1.0; 3], [2.0; 3], &[mirror_x()]).unwrap();
    assert!((lo[0] + 2.0).abs() < 1e-9 && (hi[0] - 2.0).abs() < 1e-9);
    assert!((lo[1] - 1.0).abs() < 1e-9 && (hi[1] - 2.0).abs() < 1e-9);
}

/// A circle scope with an orthonormal frame about +Z and a real radius,
/// which is the only shape production emits (`array_radius` min is 0.001,
/// and `blend_radius > 0` is what selects `ScopeKind::CircleArray`).
fn circle_z(count: i32, radius: f32) -> ScopeEntry {
    let mut e = scope(ScopeKind::CircleArray, count, 0, [0.0, 0.0, 1.0]);
    e.axis_x = [0.0, 0.0, 1.0]; // rotation axis
    e.axis_y = [1.0, 0.0, 0.0]; // zero-angle direction (u)
    e.axis_z = [0.0, 1.0, 0.0]; // in-plane bitangent (v)
    e.blend_radius = radius;
    e
}

#[test]
fn circle_array_images_are_the_rotated_copies() {
    // Radius 0 keeps the arithmetic hand-checkable: the box sits at
    // x∈[3,4], y∈[1,2] and the four copies are quarter turns of it about
    // the origin, so the image set is the box plus its 90/180/270 images.
    let e = circle_z(4, 0.0);
    let imgs = replicate_box_images([3.0, 1.0, -0.5], [4.0, 2.0, 0.5], &[e]).unwrap();
    assert_eq!(imgs.len(), 4);
    let m = circle_array_margin(0.0);
    let want = [
        ([3.0, 1.0], [4.0, 2.0]),
        ([-2.0, 3.0], [-1.0, 4.0]),
        ([-4.0, -2.0], [-3.0, -1.0]),
        ([1.0, -4.0], [2.0, -3.0]),
    ];
    for (wlo, whi) in want {
        assert!(
            imgs.iter().any(|(lo, hi)| {
                (lo[0] - (wlo[0] - m)).abs() < 1e-9
                    && (lo[1] - (wlo[1] - m)).abs() < 1e-9
                    && (hi[0] - (whi[0] + m)).abs() < 1e-9
                    && (hi[1] - (whi[1] + m)).abs() < 1e-9
            }),
            "no image matches x{wlo:?}..{whi:?}; got {imgs:?}"
        );
    }
}

#[test]
fn circle_array_images_cover_every_copy_of_every_corner() {
    // The property the dirty-region use actually needs, on an off-pivot
    // box with a real radius and a count that is not a divisor of 360°.
    let e = circle_z(7, 2.0);
    let (lo, hi) = ([1.3, -0.4, -0.2], [2.1, 0.6, 0.9]);
    let imgs = replicate_box_images(lo, hi, std::slice::from_ref(&e)).unwrap();
    assert_eq!(imgs.len(), 7);
    for k in 0..7usize {
        for c in corners(lo, hi) {
            let q = circle_array_copy_point(c, &e, k, 7);
            assert!(
                imgs.iter().any(
                    |(ilo, ihi)| (0..3).all(|a| q[a] >= ilo[a] - 1e-9 && q[a] <= ihi[a] + 1e-9)
                ),
                "copy {k} of corner {c:?} -> {q:?} is in no image"
            );
        }
    }
}

#[test]
fn circle_array_images_stay_inside_the_union_box() {
    // The image list must never reach outside what the whole-chain
    // expansion already claims, or a partial bake could under-cover
    // relative to the bounds the renderer allocated from.
    let e = circle_z(6, 1.5);
    let (lo, hi) = ([0.8, -0.3, -0.4], [1.6, 0.5, 0.7]);
    let imgs = replicate_box_images(lo, hi, std::slice::from_ref(&e)).unwrap();
    let (ulo, uhi) = replicate_box_for_scopes(lo, hi, &[e]).unwrap();
    for (ilo, ihi) in &imgs {
        for a in 0..3 {
            assert!(
                ilo[a] >= ulo[a] - 1e-9 && ihi[a] <= uhi[a] + 1e-9,
                "image {ilo:?}..{ihi:?} escapes the union {ulo:?}..{uhi:?}"
            );
        }
    }
}

#[test]
fn circle_array_past_the_image_cap_collapses_to_the_union() {
    let e = circle_z(40, 1.0);
    let imgs = replicate_box_images([1.0; 3], [2.0; 3], std::slice::from_ref(&e)).unwrap();
    assert_eq!(imgs.len(), 1, "40 copies must collapse, not enumerate");
    let (ulo, uhi) = replicate_box_for_scopes([1.0; 3], [2.0; 3], &[e]).unwrap();
    assert!((imgs[0].0[0] - ulo[0]).abs() < 1e-9);
    assert!((imgs[0].1[0] - uhi[0]).abs() < 1e-9);
}

#[test]
fn a_sheared_circle_frame_falls_back_to_the_union() {
    // chain_build normalizes basis columns independently, so a sheared
    // owner can hand us a non-orthogonal frame. The per-copy rotation is
    // then not an isometry and must not be used.
    let mut e = circle_z(4, 1.0);
    e.axis_z = [0.6, 0.8, 0.0]; // v no longer perpendicular to u
    assert!(!circle_frame_orthonormal(&e));
    let imgs = replicate_box_images([1.0; 3], [2.0; 3], &[e]).unwrap();
    assert_eq!(imgs.len(), 1);
}

#[test]
fn array_sweeps_copies() {
    // 3 copies at +2.0 x steps: box [0,1] sweeps to ~[0, 5] (+BBOX_PADDING).
    let e = scope(ScopeKind::Array, 3, 0, [2.0, 0.0, 0.0]);
    let (lo, hi) = replicate_box_for_scopes([0.0; 3], [1.0; 3], &[e]).unwrap();
    assert!(lo[0] <= 0.0 && lo[0] > -0.1);
    assert!(hi[0] >= 5.0 && hi[0] < 5.1);
    assert!(hi[1] >= 1.0 && hi[1] < 1.1);
}

/// Where the circle kernel actually puts a source point.
///
/// Inverts `mirror.wgsl` `applyArrayFold`'s circle branch: the fold maps
/// a query p to `origin + (newU - radius)*u + newV*v + h*axis` with
/// (newU, newV) = R(-k*sa) * (pu, pv), so the copy of a source point q is
/// `origin + R(k*sa) * (q_u + radius, q_v) + q_h * axis`.
fn circle_copy(e: &ScopeEntry, q: [f64; 3], k: i32) -> [f64; 3] {
    let radius = e.blend_radius as f64;
    let rel = [q[0] - e.origin[0], q[1] - e.origin[1], q[2] - e.origin[2]];
    let dot = |a: [f64; 3]| rel[0] * a[0] + rel[1] * a[1] + rel[2] * a[2];
    let (qu, qv, qh) = (dot(e.axis_y), dot(e.axis_z), dot(e.axis_x));
    let ru = qu + radius;
    let ang = 2.0 * std::f64::consts::PI * (k as f64) / (e.flags as f64);
    let (c, s) = (ang.cos(), ang.sin());
    let pu = ru * c - qv * s;
    let pv = ru * s + qv * c;
    let mut out = [0.0f64; 3];
    for a in 0..3 {
        out[a] = e.origin[a] + pu * e.axis_y[a] + pv * e.axis_z[a] + qh * e.axis_x[a];
    }
    out
}

fn circle_scope(count: i32, radius: f32, origin: [f64; 3]) -> ScopeEntry {
    let mut e = scope(ScopeKind::CircleArray, count, 1, [0.0, 0.0, 1.0]);
    e.origin = origin;
    e.axis_x = [0.0, 0.0, 1.0]; // rotation axis
    e.axis_y = [1.0, 0.0, 0.0]; // zero-angle direction u
    e.axis_z = [0.0, 1.0, 0.0]; // bitangent v
    e.blend_radius = radius;
    e
}

/// WR-11: the box must be a SUPERSET of every rotated copy, including
/// when the operand is nowhere near the array pivot — which is the
/// normal case, since chain_build places the operand at the owner's
/// position and the array spins it about its own origin.
#[test]
fn circle_array_contains_every_copy_off_pivot() {
    for (count, radius, origin, lo, hi) in [
        // Operand well away from the pivot, on every side.
        (
            6,
            2.0f32,
            [0.0, 0.0, 0.0],
            [3.0, 1.0, -0.5],
            [4.0, 2.0, 0.5],
        ),
        (
            4,
            0.0f32,
            [1.0, -2.0, 0.5],
            [-3.0, -1.0, 0.0],
            [-2.0, 0.0, 1.0],
        ),
        (
            3,
            -1.5f32,
            [0.0, 0.0, 0.0],
            [0.5, 0.5, -2.0],
            [1.5, 2.5, -1.0],
        ),
        (
            12,
            5.0f32,
            [-4.0, 7.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ),
        // Pivot-centred: the case the old about-its-own-centre inflation
        // did happen to cover — it must still hold.
        (
            8,
            3.0f32,
            [0.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
        ),
    ] {
        let e = circle_scope(count, radius, origin);
        let (bmin, bmax) = expand_box_for_scopes(lo, hi, std::slice::from_ref(&e), false);
        for k in 0..count {
            for q in corners(lo, hi) {
                let p = circle_copy(&e, q, k);
                for a in 0..3 {
                    assert!(
                        p[a] >= bmin[a] && p[a] <= bmax[a],
                        "copy {k} corner {q:?} axis {a} at {} outside \
                         [{}, {}] (count={count}, radius={radius}, \
                         origin={origin:?})",
                        p[a],
                        bmin[a],
                        bmax[a],
                    );
                }
            }
        }
    }
}

/// A rotated array frame is carried by the axis lanes, not assumed.
#[test]
fn circle_array_respects_a_tilted_frame() {
    let inv = 1.0 / 2.0f64.sqrt();
    let mut e = circle_scope(5, 1.5, [0.5, -0.25, 2.0]);
    e.axis_x = [0.0, inv, inv]; // rotation axis tilted 45° in YZ
    e.axis_y = [1.0, 0.0, 0.0];
    e.axis_z = [0.0, inv, -inv];
    let (lo, hi) = ([2.0, 1.0, 1.0], [3.0, 2.0, 1.5]);
    let (bmin, bmax) = expand_box_for_scopes(lo, hi, &[e.clone()], false);
    for k in 0..e.flags {
        for q in corners(lo, hi) {
            let p = circle_copy(&e, q, k);
            for a in 0..3 {
                assert!(
                    p[a] >= bmin[a] && p[a] <= bmax[a],
                    "tilted copy {k} axis {a} at {} outside [{}, {}]",
                    p[a],
                    bmin[a],
                    bmax[a],
                );
            }
        }
    }
}

#[test]
fn non_replicable_kinds_bail() {
    for e in [
        scope(ScopeKind::Twist, 2, 0, [1.0, 0.0, 0.0]),
        scope(ScopeKind::Bend, 0, 0, [1.0, 0.0, 0.0]),
        scope(ScopeKind::Revolve, 2, 0, [1.0, 0.0, 0.0]),
        scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]),
        scope(ScopeKind::Lattice, 0x030303, 0, [1.0, 0.0, 0.0]),
        scope(ScopeKind::Array, 3, 2, [1.0, 0.0, 0.0]), // flip-array
    ] {
        let scopes = [e];
        assert!(replicate_box_for_scopes([0.0; 3], [1.0; 3], &scopes).is_none());
        assert!(!scopes_replicable(&scopes));
    }
}

#[test]
fn lattice_inflates_by_displacement_bound_head_only() {
    // Head entry: max control displacement 0.4 rides `array_smooth`;
    // the child box inflates by exactly that on every axis (the band
    // fades motion, it adds none). A payload entry (flip_flags bit 6,
    // point data in the geometry lanes) must expand NOTHING even with
    // a garbage array_smooth lane.
    let mut head = scope(ScopeKind::Lattice, 0x030303, 0, [1.0, 0.0, 0.0]);
    head.array_smooth = 0.4;
    head.blend_radius = 0.8;
    let (lo, hi) = expand_box_for_scopes([0.0; 3], [1.0; 3], &[head], false);
    for a in 0..3 {
        // 1e-6: `array_smooth` is an f32 lane, 0.4 isn't exact in it.
        assert!((lo[a] + 0.4).abs() < 1e-6, "{lo:?}");
        assert!((hi[a] - 1.4).abs() < 1e-6, "{hi:?}");
    }

    let mut payload = scope(ScopeKind::Lattice, 0, 64, [7.0, -3.0, 2.0]);
    payload.array_smooth = 9.0; // garbage lane — must be ignored
    let (lo, hi) = expand_box_for_scopes([0.0; 3], [1.0; 3], &[payload], false);
    assert_eq!(
        (lo, hi),
        ([0.0; 3], [1.0; 3]),
        "payload entry expanded the box"
    );
}

#[test]
fn revolve_reshapes_to_radial_reach() {
    // Identity frame, axis Z (flags=2), offset 0. Box x∈[1,2], y∈[0,1],
    // z∈[3,4]: the radial-source coordinate is X (smax=2), so the revolved
    // box is ±2 on X and Y with the Z extent kept — a RESHAPE (y collapses
    // from [0,1] to [-2,2], x from [1,2] to [-2,2]), not a pad.
    let mut e = scope(ScopeKind::Revolve, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(
        (lo[0] + 2.0).abs() < 1e-9 && (hi[0] - 2.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] + 2.0).abs() < 1e-9 && (hi[1] - 2.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[2] - 3.0).abs() < 1e-9 && (hi[2] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn revolve_offset_grows_radius_and_empty_profile_collapses() {
    // Offset w=1.5 pushes the reach to smax+w = 3.5 on both perp axes.
    let mut e = scope(ScopeKind::Revolve, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 1.5;
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(
        (hi[0] - 3.5).abs() < 1e-9 && (lo[1] + 3.5).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    // smax + w ≤ 0 (whole profile behind the axis): degenerate box ON the
    // axis — no reachable radius, axis extent kept.
    let mut e = scope(ScopeKind::Revolve, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = -5.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(lo[0].abs() < 1e-9 && hi[0].abs() < 1e-9, "{lo:?} {hi:?}");
    assert!(
        (lo[2] - 3.0).abs() < 1e-9 && (hi[2] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn elongate_stretches_axis_superset() {
    // Identity frame, axis Z (flags=2), len 2, one-sided (flip=0): the
    // box z∈[3,4] stretches to z∈[3,6]; x/y untouched — a strict
    // SUPERSET of the child box, unlike revolve's reshape.
    let mut e = scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(
        (lo[2] - 3.0).abs() < 1e-9 && (hi[2] - 6.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[0] - 1.0).abs() < 1e-9 && (hi[0] - 2.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] - 0.0).abs() < 1e-9 && (hi[1] - 1.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn elongate_taper_grows_perpendicular_extents() {
    // Taper 2 (rides array_smooth) on a one-sided Z elongate: the
    // cross-section doubles toward the window end, so both
    // perpendicular extents grow ×2; the axis stretch is unchanged.
    let mut e = scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    e.array_smooth = 2.0;
    let (lo, hi) = expand_box_for_scopes([-1.0, -0.5, 3.0], [1.0, 0.5, 4.0], &[e], false);
    assert!(
        (lo[0] + 2.0).abs() < 1e-9 && (hi[0] - 2.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] + 1.0).abs() < 1e-9 && (hi[1] - 1.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[2] - 3.0).abs() < 1e-9 && (hi[2] - 6.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    // Shrinking taper (k < 1) must NOT shrink the box (superset).
    let mut e = scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    e.array_smooth = 0.5;
    let (lo, hi) = expand_box_for_scopes([-1.0, -0.5, 3.0], [1.0, 0.5, 4.0], &[e], false);
    assert!(
        (lo[0] + 1.0).abs() < 1e-9 && (hi[0] - 1.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );

    // An off-axis child must keep BOTH the thin and fat ends. Merely
    // multiplying [1, 2] by 2 would produce [2, 4] and clip [1, 2].
    let mut e = scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    e.array_smooth = 2.0;
    let mut zero = e.clone();
    zero.blend_radius = 0.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], &[e], false);
    assert!(
        (lo[0] - 1.0).abs() < 1e-9 && (hi[0] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] - 2.0).abs() < 1e-9 && (hi[1] - 6.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );

    // A zero-length elongate is identity even when stale/direct input
    // carries a non-default taper.
    let (lo, hi) = expand_box_for_scopes([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], &[zero], false);
    assert_eq!(lo, [1.0, 2.0, 3.0]);
    assert_eq!(hi, [2.0, 3.0, 4.0]);
}

#[test]
fn path_sweep_section_cube_uses_child_radius_plus_pad() {
    // Child box [-1,1]^3 about a HOME at the origin → corner radius √3.
    // A path node at (5,0,0) unions a cube of that radius around itself,
    // and the `blend_radius` segment pad rides on top of it.
    let hd = 3.0_f64.sqrt();
    let mut home = scope(ScopeKind::PathSweepHome, 2, 4, [1.0, 0.0, 0.0]);
    home.origin = [0.0, 0.0, 0.0];
    let mut e = scope(ScopeKind::PathSweep, 0, 4, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.origin = [5.0, 0.0, 0.0];
    let (lo, hi) = expand_box_for_scopes([-1.0; 3], [1.0; 3], &[home.clone(), e.clone()], false);
    assert!(
        (hi[0] - (5.0 + hd)).abs() < 1e-9 && (lo[0] + hd).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] + hd).abs() < 1e-9 && (hi[2] - hd).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    e.blend_radius = 0.75;
    let (lo, hi) = expand_box_for_scopes([-1.0; 3], [1.0; 3], &[home, e], false);
    assert!((hi[0] - (5.0 + hd + 0.75)).abs() < 1e-6, "{lo:?} {hi:?}");
    assert!(
        (lo[1] + hd + 0.75).abs() < 1e-6 && (hi[2] - (hd + 0.75)).abs() < 1e-6,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn path_sweep_bounds_off_center_profile_about_home() {
    // The child is only 2 units wide but sits 10 units away from HOME.
    // The sweep reads section coordinates in the entity frame and
    // re-applies them in the HOME frame, so that centre offset can land
    // on any transverse axis and half-diagonal-about-box-centre (√3) is
    // unsound. The bound must use the farthest child corner ABOUT HOME:
    // √(11²+1²+1²).
    let child_lo = [9.0, -1.0, -1.0];
    let child_hi = [11.0, 1.0, 1.0];
    let mut home = scope(ScopeKind::PathSweepHome, 2, 4, [1.0, 0.0, 0.0]);
    home.origin = [0.0, 0.0, 0.0];
    let mut node = scope(ScopeKind::PathSweep, 0, 4, [1.0, 0.0, 0.0]);
    node.origin = [0.0, 20.0, 0.0];

    let (lo, hi) = expand_box_for_scopes(child_lo, child_hi, &[home, node], false);
    let radius = 123.0_f64.sqrt();
    assert!((hi[1] - (20.0 + radius)).abs() < 1e-9, "{lo:?} {hi:?}");
    assert!((lo[2] + radius).abs() < 1e-9, "{lo:?} {hi:?}");
}

#[test]
fn legacy_path_sweep_without_home_marker_flushes_conservatively() {
    // Pre-marker scope tables labelled HOME and every node PathSweep.
    // The child is off-centre so a half-diagonal-about-box-centre is not
    // enough. The fallback takes the largest corner radius about either
    // legacy entry and must also flush before applying the outer array.
    let child_lo = [9.0, -1.0, -1.0];
    let child_hi = [11.0, 1.0, 1.0];
    let mut legacy_home = scope(ScopeKind::PathSweep, 2, 4, [1.0, 0.0, 0.0]);
    legacy_home.origin = [0.0, 0.0, 0.0];
    let mut legacy_node = scope(ScopeKind::PathSweep, 0, 4, [1.0, 0.0, 0.0]);
    legacy_node.origin = [0.0, 20.0, 0.0];
    let outer_array = scope(ScopeKind::Array, 2, 0, [50.0, 0.0, 0.0]);

    let (inner_lo, inner_hi) = expand_box_for_scopes(
        child_lo,
        child_hi,
        &[legacy_home.clone(), legacy_node.clone()],
        false,
    );
    let (expected_lo, expected_hi) = expand_box_for_scopes(
        inner_lo,
        inner_hi,
        std::slice::from_ref(&outer_array),
        false,
    );
    let (lo, hi) = expand_box_for_scopes(
        child_lo,
        child_hi,
        &[outer_array, legacy_home, legacy_node],
        false,
    );

    assert!(
        inner_lo[0] < -10.0 && inner_hi[1] > 30.0,
        "{inner_lo:?} {inner_hi:?}"
    );
    assert_eq!(lo, expected_lo, "legacy sweep crossed its outer scope");
    assert_eq!(hi, expected_hi, "legacy sweep crossed its outer scope");
}

#[test]
fn nested_path_sweeps_reset_child_radius_per_group() {
    // Scope order is OUTERMOST first. The inner sweep moves the child
    // before the outer sweep sizes its own section cubes. Reusing one
    // global √3 base radius would cap the outer node near 101.7 and clip
    // the nested result; it must use the inner sweep's expanded box.
    let mut inner_home = scope(ScopeKind::PathSweepHome, 2, 4, [1.0, 0.0, 0.0]);
    inner_home.origin = [0.0, 0.0, 0.0];
    let mut inner_node = scope(ScopeKind::PathSweep, 0, 4, [1.0, 0.0, 0.0]);
    inner_node.origin = [10.0, 0.0, 0.0];
    let inner = [inner_home.clone(), inner_node.clone()];
    let (inner_lo, inner_hi) = expand_box_for_scopes([-1.0; 3], [1.0; 3], &inner, false);

    let mut outer_home = scope(ScopeKind::PathSweepHome, 2, 4, [1.0, 0.0, 0.0]);
    outer_home.origin = [0.0, 0.0, 0.0];
    let mut outer_node = scope(ScopeKind::PathSweep, 0, 4, [1.0, 0.0, 0.0]);
    outer_node.origin = [100.0, 0.0, 0.0];
    let scopes = [outer_home, outer_node, inner_home, inner_node];
    let (lo, hi) = expand_box_for_scopes([-1.0; 3], [1.0; 3], &scopes, false);

    let far = [
        inner_lo[0].abs().max(inner_hi[0].abs()),
        inner_lo[1].abs().max(inner_hi[1].abs()),
        inner_lo[2].abs().max(inner_hi[2].abs()),
    ];
    let outer_radius = (far[0] * far[0] + far[1] * far[1] + far[2] * far[2]).sqrt();
    assert!(
        (hi[0] - (100.0 + outer_radius)).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        hi[0] > 110.0,
        "nested sweep reused the original child radius: {hi:?}"
    );
}

#[test]
fn elongate_rotated_frame_stretches_along_the_frame_axis() {
    // Sweep-style frame: axis_z = world X (ax=(0,1,0), ay=(0,0,1),
    // az=(1,0,0) — right-handed). Elongating local z by 2 must stretch
    // the WORLD X interval: [1,2]→[1,4]; y/z untouched.
    let mut e = scope(ScopeKind::Elongate, 2, 0, [0.0, 1.0, 0.0]);
    e.axis_x = [0.0, 1.0, 0.0];
    e.axis_y = [0.0, 0.0, 1.0];
    e.axis_z = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 3.0, 5.0], [2.0, 4.0, 6.0], &[e], false);
    assert!(
        (lo[0] - 1.0).abs() < 1e-9 && (hi[0] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[1] - 3.0).abs() < 1e-9 && (hi[1] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    assert!(
        (lo[2] - 5.0).abs() < 1e-9 && (hi[2] - 6.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn elongate_symmetric_stretches_both_ways_and_negative_len_is_identity() {
    // Symmetric mode (flip=1), len 2: z∈[3,4] → z∈[1,6].
    let mut e = scope(ScopeKind::Elongate, 2, 1, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = 2.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(
        (lo[2] - 1.0).abs() < 1e-9 && (hi[2] - 6.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
    // Negative length clamps to zero → identity box.
    let mut e = scope(ScopeKind::Elongate, 2, 0, [1.0, 0.0, 0.0]);
    e.axis_x = [1.0, 0.0, 0.0];
    e.blend_radius = -3.0;
    let (lo, hi) = expand_box_for_scopes([1.0, 0.0, 3.0], [2.0, 1.0, 4.0], &[e], false);
    assert!(
        (lo[2] - 3.0).abs() < 1e-9 && (hi[2] - 4.0).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

#[test]
fn image_list_keeps_mirror_pair_separate() {
    // The images come back as SEPARATE boxes (the
    // union expander would span [-2,2]; the pair localizes tighter).
    let imgs = replicate_box_images([1.0; 3], [2.0; 3], &[mirror_x()]).unwrap();
    assert_eq!(imgs.len(), 2, "{imgs:?}");
    let covers = |x: f64| imgs.iter().any(|(lo, hi)| lo[0] <= x && x <= hi[0]);
    assert!(covers(1.5) && covers(-1.5));
    assert!(!covers(0.0), "the gap between the pair must stay uncovered");
}

#[test]
fn image_list_arrays_and_explosion_fallback() {
    // 3 copies → 3 separate boxes.
    let e = scope(ScopeKind::Array, 3, 0, [5.0, 0.0, 0.0]);
    let imgs = replicate_box_images([0.0; 3], [1.0; 3], &[e]).unwrap();
    assert_eq!(imgs.len(), 3, "{imgs:?}");
    // A count past MAX_REPLICATE_IMAGES falls back to ONE union box that
    // still covers every copy.
    let big = scope(ScopeKind::Array, 40, 0, [5.0, 0.0, 0.0]);
    let imgs = replicate_box_images([0.0; 3], [1.0; 3], &[big]).unwrap();
    assert_eq!(imgs.len(), 1, "{imgs:?}");
    assert!(imgs[0].1[0] >= 39.0 * 5.0 + 1.0 - 1e-6);
}

#[test]
fn mixed_mirror_then_array_composes() {
    let arr = scope(ScopeKind::Array, 2, 0, [3.0, 0.0, 0.0]);
    let (lo, hi) = replicate_box_for_scopes([1.0; 3], [2.0; 3], &[arr, mirror_x()]).unwrap();
    // Innermost (mirror) first: [-2,2]; then swept +3: [-2, 5] (+pad).
    assert!(lo[0] <= -2.0 && lo[0] > -2.1);
    assert!(hi[0] >= 5.0 && hi[0] < 5.1);
}

#[test]
fn expanded_chain_bbox_rounds_large_coordinate_pad_outward() {
    let value = 1_000_000.0f32;
    let smooth = RawModifier {
        operation: BOOL_OP_SMOOTH_UNION,
        blend: 0.01,
        ..Default::default()
    };
    let out = expand_chain_bbox(&[prim_with_bbox(value)], &[smooth], &[]);
    let true_min = f64::from(value) - 0.01;
    let true_max = f64::from(value) + 0.01;
    assert!(
        f64::from(out.min[0]) <= true_min,
        "expanded lower bound rounded inward: {:?}",
        out.min,
    );
    assert!(
        f64::from(out.max[0]) >= true_max,
        "expanded upper bound rounded inward: {:?}",
        out.max,
    );
}

#[test]
fn cardinal_lattice_bound_uses_blenders_point_seven_one_tension() {
    // Blender CARDINAL uses fc=.71.  At t=.5 the negative outer
    // lobes make sum|B| = 1 + fc/2 = 1.355 per axis, and a 3D tensor
    // cage compounds that three times.  The old shared 1.25 constant
    // was only correct for Catmull-Rom and under-covered this cage.
    let head = scope(
        ScopeKind::Lattice,
        2 | (2 << 8) | (2 << 16),
        1 | (1 << 2) | (1 << 4),
        [1.0, 0.0, 0.0],
    );
    let payload_entry = || {
        let mut e = scope(ScopeKind::Lattice, 0, 64, [1.0, 0.0, 0.0]);
        e.origin = [1.0, 0.0, 0.0];
        e.axis_x = [1.0, 0.0, 0.0];
        e.axis_y = [1.0, 0.0, 0.0];
        e.axis_z = [1.0, 0.0, 0.0];
        e
    };
    let p0 = payload_entry();
    let p1 = payload_entry();
    let got = lattice_box_displacement_bound(&head, &[&p0, &p1], [-0.5; 3], [0.5; 3])
        .expect("complete 2x2x2 payload");
    assert!((got[0] - 1.355f64.powi(3)).abs() < 1e-12, "{got:?}");
    assert_eq!(got[1], 0.0);
    assert_eq!(got[2], 0.0);
}

/// Far-from-displacement boxes on a HIGH-RES cage inflate by (near) zero:
/// the per-box bound at work.
#[test]
fn lattice_bound_answers_to_the_controls_near_the_box() {
    let head = scope(ScopeKind::Lattice, 0x050505, 0, [1.0, 0.0, 0.0]);
    // 5x5x5 payload: only the +x control plane (i == 4) displaced.
    let mut lanes: Vec<[f64; 3]> = Vec::new();
    for _k in 0..5 {
        for _j in 0..5 {
            for i in 0..5 {
                lanes.push(if i == 4 { [2.0, 0.0, 0.0] } else { [0.0; 3] });
            }
        }
    }
    while !lanes.len().is_multiple_of(4) {
        lanes.push([0.0; 3]);
    }
    let entries: Vec<ScopeEntry> = lanes
        .chunks(4)
        .map(|c4| {
            let mut e = scope(ScopeKind::Lattice, 0, 64, [0.0, 0.0, 0.0]);
            e.origin = c4[0];
            e.axis_x = c4[1];
            e.axis_y = c4[2];
            e.axis_z = c4[3];
            e
        })
        .collect();
    let payload: Vec<&ScopeEntry> = entries.iter().collect();
    // Head frame: identity rows over a unit cage (spans [-0.5, 0.5]).
    // A small box near the -x face: its support excludes the displaced
    // +x plane on a 5-point axis.
    let far =
        lattice_box_displacement_bound(&head, &payload, [-0.45, -0.1, -0.1], [-0.35, 0.1, 0.1])
            .expect("complete 5x5x5 payload");
    assert_eq!(far, [0.0; 3], "far box inflated by the displaced plane");
    // A box AT the +x face takes (up to) the displaced-plane bound.
    let near = lattice_box_displacement_bound(&head, &payload, [0.4, -0.1, -0.1], [0.5, 0.1, 0.1])
        .expect("complete 5x5x5 payload");
    assert!(near[0] >= 2.0, "near box missed the displacement: {near:?}");
}
