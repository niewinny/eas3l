//! Rounded-polygon radius-floor regression (2026-07-06).
//!
//! The extrude tail (`extrude_2d_with_rounding`) rolls the cap by following
//! INTERIOR OFFSETS of the 2D polygon field (`d2d + cap`). Interior offsets of
//! a convex corner pinches sharp once the offset depth exceeds the sampled
//! profile's local fillet radius. A Bezier outline has no separately editable
//! vertex radius channel, so its cap may explicitly floor those generated
//! radii.
//!
//! `build_rounded_polygon_buffer_profiled(min_convex_radius)` remains the
//! explicit radius-floor primitive of the tangent-polygon fit
//! (`faces_from_bezier_oriented`), which TEXT is built with. The CURVE prim has its
//! own builder, whose floor — a fillet of the cap radius on every convex
//! corner and every bend tighter than it — `outline_fit.rs` pins. NGON no
//! longer supplies its cap radius here: NGon's primitive cap and per-vertex
//! side-wall rounding are independent controls, covered by
//! `ngon_cap_rounding.rs` and `ir_delta.rs`.

use eas3l_compile::curve::{
    build_rounded_polygon_buffer_profiled, faces_from_bezier_oriented, sd_rounded_polygon_2d_ref,
};

fn hexagon(r: f64) -> Vec<[f64; 2]> {
    (0..6)
        .map(|i| {
            let a = (i as f64) * std::f64::consts::PI / 3.0;
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

/// FD gradient of the 2D reference field.
fn grad(buf: &[[f32; 4]], p: [f64; 2]) -> [f64; 2] {
    let h = 1e-5;
    let gx = (sd_rounded_polygon_2d_ref([p[0] + h, p[1]], buf)
        - sd_rounded_polygon_2d_ref([p[0] - h, p[1]], buf))
        / (2.0 * h);
    let gy = (sd_rounded_polygon_2d_ref([p[0], p[1] + h], buf)
        - sd_rounded_polygon_2d_ref([p[0], p[1] + -h], buf))
        / (2.0 * h);
    [gx, gy]
}

fn angle_between(a: [f64; 2], b: [f64; 2]) -> f64 {
    let la = a[0].hypot(a[1]);
    let lb = b[0].hypot(b[1]);
    let d = (a[0] * b[0] + a[1] * b[1]) / (la * lb).max(1e-12);
    d.clamp(-1.0, 1.0).acos()
}

/// Walk inward along the corner bisector until the field reaches `depth`.
fn bisector_point_at_depth(buf: &[[f32; 4]], depth: f64) -> [f64; 2] {
    // Hexagon corner 0 at (1.4, 0); interior bisector = -X.
    let mut t = 0.0;
    while t < 1.0 {
        let p = [1.4 - t, 0.0];
        if sd_rounded_polygon_2d_ref(p, buf) <= -depth {
            return p;
        }
        t += 1e-3;
    }
    panic!("bisector never reached depth {depth}");
}

/// The interior offset at a depth between the per-vertex radius (0.15) and
/// the cap (0.35) must be SMOOTH across the corner bisector once the convex
/// radii are raised to the cap — and provably KINKED without the raise (the
/// bug), so the assertion is known to be sensitive.
#[test]
fn convex_corner_offset_smooth_at_cap_depth() {
    let verts = hexagon(1.4);
    let radii = vec![0.15; 6];
    let cap = 0.35;
    let depth = 0.25; // between r_v (0.15) and cap (0.35): the pinch band

    let old = build_rounded_polygon_buffer_profiled(&verts, &radii, &[], &[], 4096, 0.0)
        .expect("unraised buffer");
    let new = build_rounded_polygon_buffer_profiled(&verts, &radii, &[], &[], 4096, cap)
        .expect("raised buffer");

    let probe = |buf: &[[f32; 4]]| -> f64 {
        let p = bisector_point_at_depth(buf, depth);
        // Straddle the bisector (bisector = X axis, so offset in ±Y). The
        // span must be TIGHT: on a smooth offset arc the gradient direction
        // legitimately rotates ~span/arc_radius, so a wide straddle reads
        // curvature as a kink. A true kink stays constant as the span
        // shrinks; smooth rotation vanishes (0.004/0.1 rad ~ 2.3 degrees).
        let d = 0.002;
        let g0 = grad(buf, [p[0], p[1] - d]);
        let g1 = grad(buf, [p[0], p[1] + d]);
        angle_between(g0, g1).to_degrees()
    };

    let kink_old = probe(&old);
    let kink_new = probe(&new);
    assert!(
        kink_old > 30.0,
        "sensitivity guard: the unraised field must show the pinch kink \
         (got {kink_old:.1} degrees; hexagon corner turn is 60)"
    );
    assert!(
        kink_new < 5.0,
        "raised field still kinked across the corner bisector at roll depth: \
         {kink_new:.1} degrees"
    );
}

/// Raised rows: every convex corner packs a ROUND arc with r_eff == cap;
/// radii already above the cap keep their own (bigger) radius.
#[test]
fn raise_respects_larger_user_radii() {
    let verts = hexagon(1.4);
    let radii = vec![0.5; 6];
    let cap = 0.35;
    let raised = build_rounded_polygon_buffer_profiled(&verts, &radii, &[], &[], 4096, cap)
        .expect("raised buffer");
    let plain = build_rounded_polygon_buffer_profiled(&verts, &radii, &[], &[], 4096, 0.0)
        .expect("plain buffer");
    assert_eq!(
        raised, plain,
        "radii above the cap must be untouched by min_convex_radius"
    );
}

/// A Bézier outline fitted with `faces_from_bezier_oriented` (a TEXT glyph) shares
/// the extrude tail and gets the same convex floor via its
/// `min_convex_radius` — applied once on the final buffer, after the fit
/// refinement converges. A square profile (sharp corners between long
/// straight spans) is the visible artifact case: the floored field must be
/// smooth across a corner bisector at roll depth.
#[test]
fn curve_square_profile_floored_smooth() {
    // Square outline from 4 linear cubic segments, corners at (+-1, +-1).
    let corners = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    let segs: Vec<[[f64; 2]; 4]> = (0..4)
        .map(|i| {
            let a: [f64; 2] = corners[i];
            let b: [f64; 2] = corners[(i + 1) % 4];
            let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            [a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]
        })
        .collect();
    let cap = 0.3;
    let plain = faces_from_bezier_oriented(&segs, true, Some([0.0, 0.0]), 200, None, 7, 0.0, false)
        .expect("plain curve buffer");
    let floored =
        faces_from_bezier_oriented(&segs, true, Some([0.0, 0.0]), 200, None, 7, cap, false)
            .expect("floored curve buffer");
    assert_ne!(plain, floored, "the floor must change the packed rows");

    // Probe the corner at (1, 1): walk the interior diagonal to roll depth
    // 0.2 (inside the floor 0.3), straddle the bisector perpendicular.
    let probe = |buf: &[[f32; 4]]| -> f64 {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let mut t = 0.0;
        let p = loop {
            assert!(t < 2.0, "bisector never reached depth");
            let p = [1.0 - t * s, 1.0 - t * s];
            if sd_rounded_polygon_2d_ref(p, buf) <= -0.2 {
                break p;
            }
            t += 1e-3;
        };
        let d = 0.002;
        let g0 = grad(buf, [p[0] - d * s, p[1] + d * s]);
        let g1 = grad(buf, [p[0] + d * s, p[1] - d * s]);
        angle_between(g0, g1).to_degrees()
    };
    let kink_plain = probe(&plain);
    let kink_floored = probe(&floored);
    assert!(
        kink_plain > 45.0,
        "sensitivity guard: the unfloored square field must kink ~90 deg at \
         the corner offset (got {kink_plain:.1})"
    );
    assert!(
        kink_floored < 5.0,
        "floored curve field still kinked at roll depth: {kink_floored:.1} deg"
    );
}

/// Reflex corners keep the caller's radius (their interior offsets never
/// pinch); convex corners of the same outline are raised.
#[test]
fn reflex_corner_not_raised() {
    // L-shape: 5 convex corners + 1 reflex corner at (0.4, 1.0).
    let verts: Vec<[f64; 2]> = vec![
        [-1.8, -1.0],
        [1.8, -1.0],
        [1.8, 1.0],
        [0.4, 1.0],
        [0.4, 2.2],
        [-1.8, 2.2],
    ];
    let radii = vec![0.0; 6];
    let cap = 0.3;
    let buf = build_rounded_polygon_buffer_profiled(&verts, &radii, &[], &[], 4096, cap)
        .expect("L-shape buffer");
    let n = buf[0][0] as usize;
    assert_eq!(n, 6);
    let mut raised_round = 0;
    let mut sharp = 0;
    for i in 0..n {
        let r_eff = f64::from(buf[1 + 3 * i + 1][2]);
        let s = f64::from(buf[1 + 3 * i + 1][3]);
        let kind = f64::from(buf[1 + 3 * i + 2][3]);
        if kind < 0.5 {
            // Sharp vertex — only legal for the reflex corner here.
            assert!(r_eff == 0.0, "sharp row {i} carries a radius");
            sharp += 1;
        } else {
            assert!(s > 0.0, "raised row {i} must be convex (s=+1), got {s}");
            assert!(
                (r_eff - cap).abs() < 1e-6,
                "convex corner {i} not raised to the cap: r_eff {r_eff}"
            );
            raised_round += 1;
        }
    }
    assert_eq!(sharp, 1, "exactly the reflex corner stays sharp");
    assert_eq!(raised_round, 5, "all five convex corners raised");
}

/// CL-7: a per-vertex profile arrives straight off the wire, and the three
/// analytic plane-blends index a 3-entry table with `profile - 2`. An
/// out-of-range value indexed it out of bounds and PANICKED across the FFI
/// boundary instead of degrading — the decoder's other wire counts all fail
/// soft.
#[test]
fn an_out_of_range_wire_profile_does_not_panic() {
    let verts = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let radii = [0.3_f64; 4];
    let smooths = [0.0_f64; 4];
    for profile in [0u32, 2, 3, 4, 5, 9, 255, u32::MAX] {
        let profiles = [profile; 4];
        let rows =
            build_rounded_polygon_buffer_profiled(&verts, &radii, &profiles, &smooths, 4096, 0.0);
        assert!(
            rows.is_some(),
            "profile {profile} produced no buffer at all",
        );
        for row in rows.unwrap() {
            for value in row {
                assert!(
                    value.is_finite(),
                    "profile {profile} emitted a non-finite row value",
                );
            }
        }
    }
}

#[test]
fn spherical_and_step_corner_zeroes_survive_the_wedge_and_depth_gates() {
    let radius = 0.5_f64;
    for degrees in [15.0_f64, 45.0, 90.0, 135.0, 165.0] {
        let theta = degrees.to_radians();
        let (sin, cos) = theta.sin_cos();
        let verts = [[-10.0, 0.0], [0.0, 0.0], [10.0 * cos, 10.0 * sin]];
        let radii = [0.0, radius, 0.0];
        let k = 0.25 * radius * (1.0 - cos);
        for profile in (5_u32..=13).chain(32..=63) {
            for fraction in [0.0_f64, 0.1, 0.5, 2.0] {
                let smooth = fraction * k;
                let rows = build_rounded_polygon_buffer_profiled(
                    &verts,
                    &radii,
                    &[0, profile, 0],
                    &[0.0, smooth, 0.0],
                    4096,
                    0.0,
                )
                .unwrap();
                assert_eq!(rows[6][3], (profile + 1) as f32);
                assert!((f64::from(rows[6][0]) - k).abs() < 1e-7);
                let data: Vec<[f64; 4]> = rows.iter().map(|r| r.map(f64::from)).collect();
                let support = k + 2.0 * smooth.min(k * 0.5);
                for sample in 0..=40 {
                    let difference = support * (f64::from(sample) / 20.0 - 1.0);
                    let drop = -eas3l_sdf::profiles::profile_min(
                        difference * 0.5,
                        -difference * 0.5,
                        k,
                        f64::from(profile),
                        smooth,
                    );
                    let ea = -drop + difference * 0.5;
                    let eb = -drop - difference * 0.5;
                    let y = -ea;
                    let point = [(eb + cos * y) / sin, y];
                    let value = eas3l_sdf::primitives::sd_curve_faces_2d(point, &data);
                    assert!(value.abs()<1e-5,
                        "theta={degrees} p={profile} smooth={smooth} d={difference}: point={point:?}, f={value}");
                }
            }
        }
    }
}

#[test]
fn mixed_chamfer_and_custom_corners_keep_their_own_smooth() {
    let vertices = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let rows = build_rounded_polygon_buffer_profiled(
        &vertices,
        &[0.3; 4],
        &[1, 7, 1, 6],
        &[0.003, 0.012, 0.004, 0.024],
        4096,
        0.0,
    )
    .unwrap();
    let corners: Vec<_> = rows
        .iter()
        .skip(3)
        .step_by(3)
        .filter(|row| row[3] >= 5.5)
        .collect();
    assert_eq!(corners.len(), 2);
    assert!((corners[0][1] - 0.012).abs() < 1e-6);
    assert!((corners[1][1] - 0.024).abs() < 1e-6);
}
