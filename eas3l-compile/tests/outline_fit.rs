//! The CURVE prim's outline: `eas3l_compile::curve::outline_buffer` rows walked by
//! `eas3l_sdf::primitives::sd_curve_faces_2d`.
//!
//! The builder turns a closed loop of cubic Béziers into arcs and straight
//! runs. What it promises is pinned here against the curve itself (dense
//! samples, a point-in-polygon test, a polyline distance — none of which
//! share code with the builder or the kernel):
//!
//! * the built outline stays within the fit tolerance of the curve;
//! * a corner of the path is a point of the built outline, exactly;
//! * pieces meet tangent to tangent everywhere else;
//! * the field has the outline's sign and distance, with no cracks;
//! * the cap rounding rounds what bends outward tighter than it — corners and
//!   tight curves alike — takes nothing else away and adds nothing, and the
//!   solid's rolled cap does not crease over what it rounded in full;
//! * it moves no corner or tip further than it moves a right angle: a
//!   sharper point is blunted that far and keeps its arm, a plate whose
//!   corners carry their own smaller rounding comes out as the old Curve made
//!   it, and nothing jumps when a straight side picks up a curve;
//! * that budget is the cap rounding's alone: a point's own rounding is not
//!   held to it, and neither is the revolve's Profile Rounding;
//! * the fit does not depend on the outline's scale, place or direction,
//!   and never costs more vertices than pinned;
//! * the reference scene's ear, which the tangent-polygon fit tore, is whole.

mod outline_fixtures;

use eas3l_compile::curve::{
    faces_from_bezier_oriented, outline_buffer, revolve_buffer, text_faces_buffer,
};
use eas3l_compile::ir::RawTextContour;
use eas3l_sdf::primitives::{sd_curve_faces, sd_curve_faces_2d};
use outline_fixtures::{
    angle, bbox, corners, diagonal, dist, eval, inside, outline, outlines, placed, polygon,
    polyline_distance, profiles, reversed, sampled, smooth_loop, stretches, vertices, widen, Lcg,
    Pt, Seg,
};

/// The builder's tolerance, as a share of the outline's diagonal
/// (`curve::outline::FIT_SHARE`).
const FIT_SHARE: f64 = 5.0e-4;
/// The most two pieces may disagree on the tangent where they meet, away
/// from the path's corners. An arc too flat for the kernel is packed as its
/// chord, half of `FLAT_TURN` off the arc's tangent at either end; two such
/// chords in a row meet a whole `FLAT_TURN` apart at most (a wider angle
/// between straight pieces is eased with an arc).
const KINK_MAX: f64 = 0.0055;
const KINK_MAX_STRAIGHT: f64 = 0.0101;
/// The furthest the cap rounding may move a corner or a tip, as a share of
/// the rounding: what it moves a right angle (`curve::outline::MOVE_SHARE`).
const MOVE_SHARE: f64 = std::f64::consts::SQRT_2 - 1.0;
const BUDGET: usize = 5461;

fn build(segs: &[Seg], rounding: f64) -> Vec<[f32; 4]> {
    outline_buffer(segs, true, Some([0.0, 0.0]), BUDGET, None, rounding).expect("outline rows")
}

fn field(rows: &[[f32; 4]]) -> impl Fn(Pt) -> f64 {
    let rows = widen(rows);
    move |p| sd_curve_faces_2d(p, &rows)
}

/// Every outline the tests walk: the fixtures, and what they do not cover —
/// a clockwise loop, wavy and nearly straight curves, a lens of two arcs,
/// and the arch tiny, huge and far from the origin.
fn all_outlines() -> Vec<(String, Vec<Seg>)> {
    let mut out: Vec<(String, Vec<Seg>)> = outlines().into_iter().collect();
    let arch = outline("arch");
    out.push(("arch_clockwise".into(), reversed(&arch)));
    out.push(("arch_tiny".into(), placed(&arch, 1.0e-3, [0.0, 0.0])));
    out.push(("arch_huge".into(), placed(&arch, 1.0e3, [0.0, 0.0])));
    out.push(("arch_far".into(), placed(&arch, 1.0, [40.0, -25.0])));
    // An S along every side: two inflections a segment.
    let wave: Vec<Pt> = (0..12)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 12.0;
            let r = if i % 2 == 0 { 1.5 } else { 1.0 };
            [r * a.cos(), r * a.sin()]
        })
        .collect();
    out.push(("wave".into(), smooth_loop(&wave)));
    // A long sliver whose sides bow out by a hundredth of its length.
    out.push((
        "sliver".into(),
        vec![
            [[-2.0, 0.0], [-0.7, -0.027], [0.7, -0.027], [2.0, 0.0]],
            [[2.0, 0.0], [0.7, 0.027], [-0.7, 0.027], [-2.0, 0.0]],
        ],
    ));
    // Two quarter turns back to back: two arcs and two corners.
    let h = 0.5523;
    out.push((
        "lens".into(),
        vec![
            [[1.0, 0.0], [1.0, h], [h, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0 - h], [1.0 - h, 0.0], [1.0, 0.0]],
        ],
    ));
    out.push(("slipper".into(), slipper()));
    out
}

/// A lopsided curve that flows out of one straight side and into another
/// (no tangent break at either end), closed by a third side with two
/// corners.
fn slipper() -> Vec<Seg> {
    let line = |a: Pt, b: Pt| -> Seg {
        let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
    };
    vec![
        line([-1.0, 0.0], [1.0, 0.0]),
        [[1.0, 0.0], [2.0, 0.0], [2.6, 0.9], [1.2, 1.6]],
        line([1.2, 1.6], [-0.2, 2.3]),
        line([-0.2, 2.3], [-1.0, 0.0]),
    ]
}

#[test]
fn the_built_outline_follows_the_curve() {
    for (name, segs) in all_outlines() {
        let diag = diagonal(&segs);
        let sd = field(&build(&segs, 0.0));
        let worst = sampled(&segs, 600)
            .into_iter()
            .map(|p| sd(p).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= FIT_SHARE * diag,
            "{name}: the curve strays {:.4} % of the diagonal from the built outline",
            100.0 * worst / diag
        );
    }
}

#[test]
fn corners_of_the_path_are_points_of_the_outline() {
    let mut seen = 0;
    for (name, segs) in all_outlines() {
        let diag = diagonal(&segs);
        let rows = build(&segs, 0.0);
        let sd = field(&rows);
        let verts = vertices(&rows);
        for (at, turn) in corners(&segs, 0.02) {
            seen += 1;
            assert!(
                sd(at).abs() <= 2.0e-6 * diag,
                "{name}: corner {at:?} (turning {turn:.3}) is {} off the outline",
                sd(at)
            );
            // ... and a piece ends there: no arc rounds it off.
            let nearest = verts
                .iter()
                .flat_map(|v| [v.tprev, v.tnext])
                .map(|p| dist(p, at))
                .fold(f64::INFINITY, f64::min);
            assert!(
                nearest <= 2.0e-6 * diag,
                "{name}: no piece ends at corner {at:?} (nearest {nearest})"
            );
        }
    }
    assert!(seen >= 30, "the outlines hold corners ({seen} seen)");
}

#[test]
fn pieces_meet_tangent_to_tangent() {
    for (name, segs) in all_outlines() {
        let diag = diagonal(&segs);
        let rows = build(&segs, 0.0);
        let path_corners = corners(&segs, 1.0e-3);
        let chain = stretches(&rows, 1.0e-7 * diag);
        for (i, here) in chain.iter().enumerate() {
            let next = chain[(i + 1) % chain.len()];
            assert!(
                dist(here.to, next.from) <= 1.0e-6 * diag,
                "{name}: a gap after stretch {i}"
            );
            if path_corners
                .iter()
                .any(|(at, _)| dist(*at, here.to) <= 2.0e-6 * diag)
            {
                continue;
            }
            let kink = angle(here.arrive, next.leave).abs();
            let most = if here.is_arc || next.is_arc {
                KINK_MAX
            } else {
                KINK_MAX_STRAIGHT
            };
            assert!(
                kink <= most,
                "{name}: the outline turns {kink:.4} rad at {:?}, between stretches {i} and {}",
                here.to,
                i + 1
            );
            // Two ARCS agree to the rows' own precision.
            if here.is_arc && next.is_arc {
                assert!(
                    kink <= 2.0e-4,
                    "{name}: arcs meet {kink:.6} rad apart at {:?}",
                    here.to
                );
            }
        }
    }
}

#[test]
fn a_curve_flows_into_a_straight_side_without_a_kink() {
    // Where the path runs on smoothly from a straight segment into a curve
    // (or back), the arc there leaves along the line: the plate's rounded
    // corners, and the slipper's lopsided curve — which takes two arcs at
    // least, one arc cannot leave along one line and arrive along another.
    for (name, segs) in [("plate", outline("plate")), ("slipper", slipper())] {
        let diag = diagonal(&segs);
        let rows = build(&segs, 0.0);
        let chain = stretches(&rows, 1.0e-7 * diag);
        let breaks = corners(&segs, 1.0e-3);
        let mut joins = 0;
        for (i, here) in chain.iter().enumerate() {
            let next = chain[(i + 1) % chain.len()];
            if here.is_arc == next.is_arc
                || breaks
                    .iter()
                    .any(|(at, _)| dist(*at, here.to) <= 2.0e-6 * diag)
            {
                continue;
            }
            // A straight SEGMENT of the path on one side of the joint.
            let on_a_side = segs.iter().any(|seg| {
                let line = [seg[3][0] - seg[0][0], seg[3][1] - seg[0][1]];
                let straight = [seg[1], seg[2]].iter().all(|h| {
                    (line[0] * (h[1] - seg[0][1]) - line[1] * (h[0] - seg[0][0])).abs() < 1.0e-9
                });
                straight
                    && (dist(seg[0], here.to) < 1.0e-6 * diag
                        || dist(seg[3], here.to) < 1.0e-6 * diag)
            });
            if on_a_side {
                joins += 1;
                let kink = angle(here.arrive, next.leave).abs();
                assert!(
                    kink <= 2.0e-4,
                    "{name}: a kink of {kink} where a curve meets a side at {:?}",
                    here.to
                );
            }
        }
        assert!(
            joins >= 2,
            "{name}: {joins} smooth joins with a straight side"
        );
    }
    let arcs = vertices(&build(&slipper(), 0.0))
        .iter()
        .filter(|v| v.kind == 1)
        .count();
    assert!(arcs >= 2);
}

#[test]
fn the_field_is_the_outlines() {
    for (name, segs) in all_outlines() {
        let diag = diagonal(&segs);
        let rows = build(&segs, 0.0);
        let sd = field(&rows);
        let poly = sampled(&segs, 400);
        let (lo, hi) = bbox(&segs);
        let pad = 0.1 * diag;
        let band = 2.0 * FIT_SHARE * diag;
        let n = 150;
        let mut checked = 0;
        for iy in 0..n {
            for ix in 0..n {
                let p = [
                    lo[0] - pad + (hi[0] - lo[0] + 2.0 * pad) * (ix as f64 + 0.37) / n as f64,
                    lo[1] - pad + (hi[1] - lo[1] + 2.0 * pad) * (iy as f64 + 0.41) / n as f64,
                ];
                let far = polyline_distance(p, &poly);
                let d = sd(p);
                // The distance is the outline's everywhere, to the fit ...
                assert!(
                    (d.abs() - far).abs() <= band,
                    "{name}: |field| {} at {p:?}, the outline is {far} away",
                    d.abs()
                );
                // ... and clear of the fit so is the sign: no crack runs in
                // from a corner, no sliver of outside inside.
                if far > band {
                    checked += 1;
                    assert_eq!(
                        d < 0.0,
                        inside(p, &poly),
                        "{name}: wrong side at {p:?} (field {d})"
                    );
                }
            }
        }
        assert!(
            checked > 15_000,
            "{name}: {checked} points clear of the fit"
        );
    }
}

#[test]
fn the_field_holds_round_every_corner() {
    // A fan of rays round each corner, where a folded outline shows first.
    for (name, segs) in all_outlines() {
        let diag = diagonal(&segs);
        let sd = field(&build(&segs, 0.0));
        let poly = sampled(&segs, 600);
        let band = 2.0 * FIT_SHARE * diag;
        for (at, _) in corners(&segs, 0.02) {
            for ray in 0..360 {
                let a = (ray as f64).to_radians();
                for step in 1..=24 {
                    let reach = 0.2 * diag * (step as f64 / 24.0).powi(2);
                    let p = [at[0] + reach * a.cos(), at[1] + reach * a.sin()];
                    let far = polyline_distance(p, &poly);
                    let d = sd(p);
                    assert!(
                        (d.abs() - far).abs() <= band,
                        "{name}: |field| {} vs {far} at {p:?}",
                        d.abs()
                    );
                    if far > band {
                        assert_eq!(d < 0.0, inside(p, &poly), "{name}: wrong side at {p:?}");
                    }
                }
            }
        }
    }
}

/// On a grid over `segs`' box: how far the deepest point on the wrong side
/// of the field lies from the true outline, and the largest difference
/// between |field| and the distance to the true outline.
fn worst_of_field(segs: &[Seg], rows: &[[f32; 4]], n: usize) -> (f64, f64) {
    let diag = diagonal(segs);
    let sd = field(rows);
    let poly = sampled(segs, 100);
    let (lo, hi) = bbox(segs);
    let pad = 0.1 * diag;
    let (mut deepest, mut apart) = (0.0_f64, 0.0_f64);
    for iy in 0..n {
        for ix in 0..n {
            let p = [
                lo[0] - pad + (hi[0] - lo[0] + 2.0 * pad) * (ix as f64 + 0.37) / n as f64,
                lo[1] - pad + (hi[1] - lo[1] + 2.0 * pad) * (iy as f64 + 0.41) / n as f64,
            ];
            let far = polyline_distance(p, &poly);
            let d = sd(p);
            apart = apart.max((d.abs() - far).abs());
            if (d < 0.0) != inside(p, &poly) {
                deepest = deepest.max(far);
            }
        }
    }
    (deepest, apart)
}

#[test]
fn the_reference_scenes_ear_is_not_torn() {
    // `ear`: the ear of tests/blend/metal_moon_child.blend as an Outline —
    // 23 SMOOTH points, among them a nearly straight stretch that bends one
    // way and then the other. The tangent-polygon fit folds there (the
    // tangent lines of two starts of such a span cross BEHIND it): a wedge
    // of "outside" reaches 0.45 into a shape 2.5 across, a torn wall in the
    // viewport. `ear_curve` is the old Curve the points were fitted to,
    // five long segments, which that fit happened to follow.
    let ear = outline("ear");
    let diag = diagonal(&ear);
    let folded =
        faces_from_bezier_oriented(&ear, true, Some([0.0, 0.0]), BUDGET, None, 7, 0.0, false)
            .unwrap();
    let (deepest, _) = worst_of_field(&ear, &folded, 160);
    assert!(
        deepest > 0.4,
        "sensitivity guard: the tangent-polygon fit tears the ear (deepest wrong-side point {deepest})"
    );
    for name in ["ear", "ear_curve"] {
        let segs = outline(name);
        for rounding in [0.0, 0.0772082656621933] {
            let (deepest, apart) = worst_of_field(&segs, &build(&segs, rounding), 160);
            // The wrong side never reaches past the fit, and the field is
            // the distance to the outline to the fit as well: 0.001 here.
            // The scene's rounding takes a hair more off the old Curve's
            // lobe, which bends a little tighter than it.
            let most = FIT_SHARE * diag + 0.01 * rounding;
            assert!(
                deepest <= most && apart <= most,
                "{name}, rounding {rounding}: wrong side {deepest} deep, |field| {apart} off the distance"
            );
        }
    }
}

#[test]
fn vertex_counts_are_pinned() {
    // What the kernel pays per sample is linear in these. (Before this
    // builder the same outlines took 10 / 19 / 4 / 14 / 24 / 14 / 6 / 14 /
    // 13 / 14 / 40 / 25 vertices, at four to twenty times the deviation —
    // and the ear torn.)
    let want = [
        ("arch", 12),
        ("blob", 20),
        ("circle", 4),
        ("d", 10),
        ("ear", 26),
        ("ear_curve", 18),
        ("ell", 6),
        ("kidney", 21),
        ("mix", 15),
        ("plate", 12),
        ("star", 40),
        ("star_sharp", 30),
    ];
    let got: Vec<(String, usize)> = outlines()
        .iter()
        .map(|(name, segs)| (name.clone(), vertices(&build(segs, 0.0)).len()))
        .collect();
    let want: Vec<(String, usize)> = want.iter().map(|(n, c)| (n.to_string(), *c)).collect();
    assert_eq!(got, want);
}

#[test]
fn a_circle_is_four_arcs_and_a_polygon_its_corners() {
    let rows = build(&outline("circle"), 0.0);
    let verts = vertices(&rows);
    assert_eq!(verts.len(), 4);
    for v in &verts {
        assert_eq!(v.kind, 1);
        assert!(
            (v.r - 1.0).abs() < 1.0e-6 && dist(v.o, [0.0, 0.0]) < 1.0e-6,
            "{v:?}"
        );
        assert!((v.cos_half - std::f64::consts::FRAC_PI_4.cos()).abs() < 1.0e-6);
    }
    let ell = outline("ell");
    let verts = vertices(&build(&ell, 0.0));
    assert_eq!(verts.len(), 6);
    for (v, seg) in verts.iter().zip(&ell) {
        assert_eq!(v.kind, 0);
        // Straight segment k ends in sharp vertex k.
        assert!(dist(v.tprev, seg[3]) < 1.0e-6 && dist(v.tnext, seg[3]) < 1.0e-6);
    }
}

#[test]
fn float32_straight_handles_stay_straight() {
    // Blender hands straight (VECTOR) spans over with float32 handles that
    // sit a few 1e-9 off the chord (the "text explodes on X" report,
    // `text_faces.rs`): an X of twelve such sides is its twelve corners,
    // never a ring of arcs with centres a million units away.
    let corners: [Pt; 12] = [
        [0.333, 0.382],
        [0.215, 0.382],
        [0.002, 0.122],
        [-0.212, 0.382],
        [-0.331, 0.382],
        [-0.058, 0.053],
        [-0.352, -0.3],
        [-0.233, -0.3],
        [0.002, -0.018],
        [0.234, -0.3],
        [0.352, -0.3],
        [0.061, 0.053],
    ];
    let single = |v: f64| f64::from(v as f32);
    let segs: Vec<Seg> = (0..12)
        .map(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 12]);
            let at = |t: f64| {
                [
                    single(a[0] + (b[0] - a[0]) * t),
                    single(a[1] + (b[1] - a[1]) * t),
                ]
            };
            [at(0.0), at(1.0 / 3.0), at(2.0 / 3.0), at(1.0)]
        })
        .collect();
    assert!(
        segs.iter().any(|s| {
            let chord = [s[3][0] - s[0][0], s[3][1] - s[0][1]];
            (chord[0] * (s[1][1] - s[0][1]) - chord[1] * (s[1][0] - s[0][0])).abs() > 0.0
        }),
        "the handles are meant to sit off their chords"
    );
    let rows = build(&segs, 0.0);
    let verts = vertices(&rows);
    assert_eq!(verts.len(), 12);
    assert!(
        verts.iter().all(|v| v.kind == 0),
        "every vertex a sharp corner"
    );
    // ... and with a rounding every corner that turns left gets its fillet,
    // none of them a runaway radius.
    for v in vertices(&build(&segs, 0.01)) {
        assert!(v.r <= 0.0101, "a vertex with radius {}", v.r);
    }
}

#[test]
fn the_fit_ignores_scale_place_and_direction() {
    let arch = outline("arch");
    let base = build(&arch, 0.0);
    let count = vertices(&base).len();
    for (scale, by) in [
        (1.0e-3, [0.0, 0.0]),
        (1.0e3, [0.0, 0.0]),
        (1.0, [40.0, -25.0]),
    ] {
        let moved =
            outline_buffer(&placed(&arch, scale, by), true, Some(by), BUDGET, None, 0.0).unwrap();
        assert_eq!(vertices(&moved).len(), count, "scale {scale} by {by:?}");
        for (a, b) in base.iter().skip(1).zip(moved.iter().skip(1)).step_by(3) {
            // Tangent points scale with the outline.
            for k in 0..4 {
                let want = f64::from(a[k]) * scale;
                assert!(
                    (f64::from(b[k]) - want).abs() <= 1.0e-5 * scale,
                    "scale {scale}: {} vs {want}",
                    b[k]
                );
            }
        }
    }
    // The other way round is the same outline, built from the other end.
    let back = build(&reversed(&arch), 0.0);
    assert_eq!(vertices(&back).len(), count);
    let (sd, sd_back) = (field(&base), field(&back));
    let diag = diagonal(&arch);
    let mut rng = Lcg(0x0A2C_0001);
    for _ in 0..4000 {
        let p = [3.0 * rng.next() - 1.5, 3.0 * rng.next() - 1.5];
        assert!(
            (sd(p) - sd_back(p)).abs() <= 2.0 * FIT_SHARE * diag,
            "at {p:?}: {} one way, {} the other",
            sd(p),
            sd_back(p)
        );
    }
}

#[test]
fn an_open_spline_is_closed_with_a_chord() {
    let arch = outline("arch");
    // The arch without its base: the chord back to the start is the base.
    let open: Vec<Seg> = arch.iter().skip(1).copied().collect();
    let closed = outline_buffer(&open, false, Some([0.0, 0.0]), BUDGET, None, 0.0).unwrap();
    assert_eq!(closed, build(&arch, 0.0));
}

#[test]
fn the_cap_rounding_rounds_convex_corners() {
    // A square: every corner a quarter arc of the rounding.
    let square = polygon(&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]);
    let verts = vertices(&build(&square, 0.3));
    assert_eq!(verts.len(), 4);
    for v in &verts {
        assert!(
            v.kind == 1 && v.side > 0.0 && (v.r - 0.3).abs() < 1.0e-6,
            "{v:?}"
        );
    }
    // The arch: a curve leaves one base corner and runs into the other.
    // Both get a fillet tangent to the base on one side and to the curve's
    // own arc on the other. The corners turn 94 degrees — a hair sharper
    // than a right angle, which the whole radius would move a little
    // further than a right angle is moved — so the fillet is the largest
    // that moves them just that far: nine tenths of the radius.
    let arch = outline("arch");
    for rounding in [0.05, 0.1, 0.25] {
        let rows = build(&arch, rounding);
        let sd = field(&rows);
        // The arcs that stand on the base (the line y = -1).
        let fillets: Vec<_> = vertices(&rows)
            .into_iter()
            .filter(|v| v.kind == 1 && v.side > 0.0 && (v.o[1] + 1.0 - v.r).abs() < 1.0e-6)
            .collect();
        assert_eq!(fillets.len(), 2, "rounding {rounding}: two fillets");
        let path = sampled(&arch, 2000);
        for v in &fillets {
            assert!(
                v.r > 0.85 * rounding && v.r < 0.95 * rounding,
                "rounding {rounding}: a fillet of {}",
                v.r
            );
            // Its centre is its radius away from the curve, within the fit.
            let off = polyline_distance(v.o, &path);
            assert!(
                (off - v.r).abs() <= FIT_SHARE * diagonal(&arch),
                "rounding {rounding}: the fillet's centre is {off} from the outline"
            );
        }
        for (at, turn) in corners(&arch, 0.02) {
            // The whole radius would stand the corner point about
            // r (1/cos(turn/2) - 1) off its fillet; it stands what a right
            // angle's would.
            assert!(rounding * (1.0 / (0.5 * turn).cos() - 1.0) > MOVE_SHARE * rounding);
            assert!(
                (sd(at) - MOVE_SHARE * rounding).abs() < 2.0e-5,
                "rounding {rounding}: corner {at:?} is {} off, a right angle's is {}",
                sd(at),
                MOVE_SHARE * rounding
            );
        }
        // The fillets join what they round tangent to tangent.
        let chain = stretches(&rows, 1.0e-7);
        for (i, here) in chain.iter().enumerate() {
            let kink = angle(here.arrive, chain[(i + 1) % chain.len()].leave).abs();
            assert!(
                kink <= KINK_MAX,
                "rounding {rounding}: a kink of {kink} after stretch {i}"
            );
        }
    }
}

#[test]
fn the_cap_rounding_leaves_reflex_corners_and_wider_curves_alone() {
    // The L: five convex corners rounded, the inner one sharp.
    let ell = outline("ell");
    let rows = build(&ell, 0.25);
    let sd = field(&rows);
    assert!(
        sd([1.0, 1.0]).abs() < 1.0e-6,
        "the L's inner corner stays sharp"
    );
    let want = 0.25 * (std::f64::consts::SQRT_2 - 1.0);
    assert!((sd([0.0, 0.0]) - want).abs() < 1.0e-5);
    // The plate's tab: its two inner corners (a curve meets a straight
    // edge) are reflex and stay points of the outline.
    let plate = outline("plate");
    let sd = field(&build(&plate, 0.12));
    for at in [[0.6, 1.0], [-0.6, 1.0]] {
        assert!(sd(at).abs() < 1.0e-5, "tab corner {at:?}: {}", sd(at));
    }
    // A curve that bends wider than the rounding is left as fitted: the
    // unit circle, the kidney (0.47 at its tightest) and the blob.
    for (name, rounding) in [("circle", 0.4), ("kidney", 0.2), ("blob", 0.2)] {
        let segs = outline(name);
        assert_eq!(build(&segs, rounding), build(&segs, 0.0), "{name}");
    }
    // So is a loop tighter than the rounding all the way round: there is
    // nothing for a fillet to end on.
    let circle = outline("circle");
    assert_eq!(build(&circle, 1.5), build(&circle, 0.0));
}

#[test]
fn a_fillet_takes_no_more_than_half_a_run() {
    // A 2 x 0.4 slab with a rounding of 0.5: each corner gets the largest
    // radius that leaves its short side's other corner the same — 0.2.
    let slab = polygon(&[[-1.0, -0.2], [1.0, -0.2], [1.0, 0.2], [-1.0, 0.2]]);
    let verts = vertices(&build(&slab, 0.5));
    assert_eq!(verts.len(), 4);
    for v in &verts {
        assert!(v.kind == 1 && (v.r - 0.2).abs() < 1.0e-6, "{v:?}");
    }
    // The lens: two arcs meeting in two corners sharper than a right angle.
    // A fillet rolls along both arcs — as far as moves the tip what a right
    // angle would be moved, and four vertices in all.
    let lens = &all_outlines()
        .into_iter()
        .find(|(n, _)| n == "lens")
        .unwrap()
        .1;
    let rows = build(lens, 0.1);
    let sd = field(&rows);
    let tips = corners(lens, 0.02);
    assert_eq!(tips.len(), 2);
    for (at, _turn) in tips {
        assert!(
            (sd(at) - MOVE_SHARE * 0.1).abs() < 2.0e-5,
            "lens: the tip {at:?} moved {}",
            sd(at)
        );
    }
    let fillets = vertices(&rows)
        .into_iter()
        .filter(|v| v.kind == 1 && v.r < 0.1 - 1.0e-6)
        .count();
    assert_eq!(fillets, 2);
    let chain = stretches(&rows, 1.0e-7);
    for (i, here) in chain.iter().enumerate() {
        let kink = angle(here.arrive, chain[(i + 1) % chain.len()].leave).abs();
        assert!(kink <= 2.0e-4, "lens: a kink of {kink} after stretch {i}");
    }
}

/// FD gradient of the field.
fn grad(sd: &impl Fn(Pt) -> f64, p: Pt) -> Pt {
    let h = 1.0e-5;
    [
        (sd([p[0] + h, p[1]]) - sd([p[0] - h, p[1]])) / (2.0 * h),
        (sd([p[0], p[1] + h]) - sd([p[0], p[1] - h])) / (2.0 * h),
    ]
}

#[test]
fn the_cap_roll_does_not_pinch_where_a_curve_meets_a_corner() {
    // The extrude tail rolls the cap along INTERIOR offsets of this field
    // (`curve_cap_pinch.rs`): inside a corner tighter than the roll they
    // crease. The arch's base corners, half a rounding deep: creased
    // without the rounding, smooth with it.
    let arch = outline("arch");
    let rounding = 0.2;
    for (at, turn) in corners(&arch, 0.02) {
        // The bisector of the corner's interior angle.
        let seg_in = arch.iter().find(|s| dist(s[3], at) < 1.0e-9).unwrap();
        let arrive = outline_fixtures::end_tangent(seg_in, true).unwrap();
        let (sin, cos) = (0.5 * (std::f64::consts::PI + turn)).sin_cos();
        let inward = [
            arrive[0] * cos - arrive[1] * sin,
            arrive[0] * sin + arrive[1] * cos,
        ];
        let across = [-inward[1], inward[0]];
        let crease = |sd: &dyn Fn(Pt) -> f64| {
            let sd = |p: Pt| sd(p);
            let mut t = 0.0;
            let p = loop {
                assert!(t < 1.0, "the bisector never reached the depth");
                let p = [at[0] + t * inward[0], at[1] + t * inward[1]];
                if sd(p) <= -0.5 * rounding {
                    break p;
                }
                t += 1.0e-3;
            };
            let d = 0.002;
            let g0 = grad(&sd, [p[0] - d * across[0], p[1] - d * across[1]]);
            let g1 = grad(&sd, [p[0] + d * across[0], p[1] + d * across[1]]);
            angle(g0, g1).abs().to_degrees()
        };
        let plain = crease(&field(&build(&arch, 0.0)));
        let rolled = crease(&field(&build(&arch, rounding)));
        assert!(
            plain > 30.0,
            "corner {at:?}: the sharp corner creases ({plain:.1} deg)"
        );
        assert!(
            rolled < 5.0,
            "corner {at:?}: still creased with the rounding ({rolled:.1} deg)"
        );
    }
}

/// A `2w x 2h` plate whose corners are quarter circles of radius `r`: four
/// straight sides and four curves that run on smoothly from them — no
/// corner anywhere.
fn rounded_plate(w: f64, h: f64, r: f64) -> Vec<Seg> {
    let k = 0.552_284_749_830_793_4 * r;
    let side = |a: Pt, b: Pt| -> Seg {
        let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
    };
    vec![
        side([-w + r, -h], [w - r, -h]),
        [[w - r, -h], [w - r + k, -h], [w, -h + r - k], [w, -h + r]],
        side([w, -h + r], [w, h - r]),
        [[w, h - r], [w, h - r + k], [w - r + k, h], [w - r, h]],
        side([w - r, h], [-w + r, h]),
        [[-w + r, h], [-w + r - k, h], [-w, h - r + k], [-w, h - r]],
        side([-w, h - r], [-w, -h + r]),
        [
            [-w, -h + r],
            [-w, -h + r - k],
            [-w + r - k, -h],
            [-w + r, -h],
        ],
    ]
}

/// A leaf: smooth all the way round, and tight at its two tips (they bend
/// with a radius of 0.034).
fn leaf() -> Vec<Seg> {
    smooth_loop(&[[-1.5, 0.0], [0.0, -0.45], [1.5, 0.0], [0.0, 0.45]])
}

/// The tightest any arc of `rows` bends outward.
fn tightest_convex(rows: &[[f32; 4]]) -> f64 {
    vertices(rows)
        .iter()
        .filter(|v| v.kind == 1 && v.side > 0.0)
        .map(|v| v.r)
        .fold(f64::INFINITY, f64::min)
}

/// The sharpest turn, in degrees, of the SOLID's surface normal between two
/// points of the cap roll `step` apart in plan, over the square of half-side
/// `half` about `centre`. The solid is `rows` extruded to a half depth of
/// 0.5 and rolled by `rounding` (`sd_curve_faces`, the kernel's own extrude
/// tail). A smooth roll turns by `step` over its radius or so; a crease
/// turns by its angle however close the two points are.
fn sharpest_turn_of_the_roll(
    rows: &[[f32; 4]],
    rounding: f64,
    centre: Pt,
    half: f64,
    step: f64,
) -> f64 {
    let wide = widen(rows);
    let depth = 0.5;
    let solid = |p: [f64; 3]| sd_curve_faces(p, [0.0, 0.0, depth], rounding, 0.0, 0.0, &wide);
    // The normal of the roll above `p`, where the roll is: between a tenth
    // of the rounding inside the outline and nearly all of it.
    let normal = |p: Pt| -> Option<[f64; 3]> {
        let inside = -sd_curve_faces_2d(p, &wide);
        if !(inside > 0.1 * rounding && inside < 0.97 * rounding) {
            return None;
        }
        let (mut lo, mut hi) = (depth - rounding, depth + 1.0e-3);
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if solid([p[0], p[1], mid]) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // The rows are f32: where two pieces meet the field can step by
        // 1e-8 or so, which a difference over 1e-6 reads as a degree.
        let (z, e) = (0.5 * (lo + hi), 1.0e-5);
        let g = [
            solid([p[0] + e, p[1], z]) - solid([p[0] - e, p[1], z]),
            solid([p[0], p[1] + e, z]) - solid([p[0], p[1] - e, z]),
            solid([p[0], p[1], z + e]) - solid([p[0], p[1], z - e]),
        ];
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        (l > 0.0).then(|| [g[0] / l, g[1] / l, g[2] / l])
    };
    let n = (2.0 * half / step).round() as usize;
    let grid: Vec<Option<[f64; 3]>> = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| (i, j)))
        .map(|(i, j)| {
            normal([
                centre[0] - half + step * i as f64,
                centre[1] - half + step * j as f64,
            ])
        })
        .collect();
    let mut sharpest = 0.0_f64;
    for j in 0..=n {
        for i in 0..=n {
            let Some(a) = grid[j * (n + 1) + i] else {
                continue;
            };
            for (di, dj) in [(1, 0), (0, 1)] {
                if i + di > n || j + dj > n {
                    continue;
                }
                if let Some(b) = grid[(j + dj) * (n + 1) + i + di] {
                    let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    sharpest = sharpest.max(cos.clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
        }
    }
    sharpest
}

#[test]
fn a_bend_tighter_than_the_cap_rounding_is_rounded_like_a_corner() {
    // A plate whose corners are already round, tighter than the rounding,
    // ends up as the plate with sharp corners does: four arcs of the
    // rounding and four straight sides.
    let (w, h, rounding) = (1.5, 1.0, 0.3);
    let sharp = polygon(&[[-w, -h], [w, -h], [w, h], [-w, h]]);
    let want = field(&build(&sharp, rounding));
    for own in [0.02, 0.1, 0.2] {
        let rows = build(&rounded_plate(w, h, own), rounding);
        let verts = vertices(&rows);
        assert_eq!(verts.len(), 4, "corners of {own}: {verts:?}");
        for v in &verts {
            assert!(
                v.kind == 1 && v.side > 0.0 && (v.r - rounding).abs() < 1.0e-6,
                "corners of {own}: {v:?}"
            );
        }
        let sd = field(&rows);
        for j in 0..=40 {
            for i in 0..=40 {
                let p = [
                    1.2 * w * (f64::from(i) / 20.0 - 1.0),
                    1.2 * h * (f64::from(j) / 20.0 - 1.0),
                ];
                assert!(
                    (sd(p) - want(p)).abs() < 1.0e-5,
                    "corners of {own}: {} at {p:?}, the sharp plate has {}",
                    sd(p),
                    want(p)
                );
            }
        }
    }
    // A bend as wide as the rounding, or wider, is left as fitted.
    for own in [0.3, 0.45] {
        let plate = rounded_plate(w, h, own);
        assert_eq!(
            build(&plate, rounding),
            build(&plate, 0.0),
            "corners of {own}"
        );
    }
}

#[test]
fn a_plate_with_rounded_corners_comes_out_as_the_old_curve_made_it() {
    // The old Curve shipped the tangent polygon (`faces_from_bezier_oriented`, TEXT's
    // fit to this day) with the Rounding as a floor under its convex
    // vertices, and on a plate whose corners carry their own, smaller
    // rounding that made every corner a fillet of the Rounding. So does this
    // builder — the budget does not bind there, the fillet moves the corner
    // by (sqrt 2 - 1) (rounding - own). Same corner inset, same field; and
    // the solid's roll turns over the corner as it does over a sharp plate's,
    // by the step over the rounding and no more.
    let (w, h) = (1.5, 1.0);
    for (own, rounding) in [(0.05, 0.3), (0.1, 0.3), (0.2, 0.3), (0.1, 0.2), (0.05, 0.1)] {
        let plate = rounded_plate(w, h, own);
        let old = faces_from_bezier_oriented(
            &plate,
            true,
            Some([0.0, 0.0]),
            BUDGET,
            None,
            7,
            rounding,
            false,
        )
        .expect("the old Curve's rows");
        let rows = build(&plate, rounding);
        let (was, is) = (field(&old), field(&rows));
        // The corner of the plate's box stands off the outline by what a
        // fillet of the rounding leaves of a right angle.
        let inset = is([w, h]);
        assert!(
            (inset - MOVE_SHARE * rounding).abs() < 1.0e-5 && (inset - was([w, h])).abs() < 1.0e-5,
            "corners of {own} under {rounding}: the corner stands {inset} off, the old Curve's {}",
            was([w, h])
        );
        for j in 0..=50 {
            for i in 0..=50 {
                let p = [
                    w - 2.0 * rounding + 2.5 * rounding * f64::from(i) / 50.0,
                    h - 2.0 * rounding + 2.5 * rounding * f64::from(j) / 50.0,
                ];
                assert!(
                    (is(p) - was(p)).abs() < 1.0e-5,
                    "corners of {own} under {rounding}: {} at {p:?}, the old Curve has {}",
                    is(p),
                    was(p)
                );
            }
        }
        // The roll over the corner, two points a 150th of the rounding
        // apart: 0.38 degrees along the roll, 0.86 where it is steepest (a
        // tenth of the rounding in from the wall).
        let (centre, half) = ([w - 0.55 * rounding, h - 0.55 * rounding], 0.55 * rounding);
        let turn = sharpest_turn_of_the_roll(&rows, rounding, centre, half, rounding / 150.0);
        assert!(
            turn < 1.0,
            "corners of {own} under {rounding}: the roll turns {turn:.2} deg"
        );
        if own == 0.1 && rounding == 0.3 {
            // Half the step, half the turn: it is the roll's own curve, not
            // a crease. The old Curve's rows read the same; the outline as
            // fitted, its corners still 0.1, creases by 30 degrees.
            let finer = sharpest_turn_of_the_roll(&rows, rounding, centre, half, rounding / 300.0);
            assert!(
                (finer - 0.5 * turn).abs() < 0.02,
                "{turn:.3} deg, {finer:.3} at half the step"
            );
            let before = sharpest_turn_of_the_roll(&old, rounding, centre, half, rounding / 150.0);
            assert!(
                (turn - before).abs() < 0.01,
                "the roll turns {turn:.3} deg, the old Curve's {before:.3}"
            );
            let fitted = build(&plate, 0.0);
            let creased =
                sharpest_turn_of_the_roll(&fitted, rounding, centre, half, rounding / 150.0);
            assert!(
                creased > 25.0,
                "sensitivity guard: the fitted plate creases by {creased:.1} deg"
            );
        }
    }
}

#[test]
fn a_point_is_blunted_no_further_than_a_right_angle() {
    // (outline, rounding, the tip, the radius the tip ends up with, how far
    // it stands off the rounded outline), pinned as measured. A rounding
    // that would move the tip less than it moves a right angle is given
    // whole; a larger one gets the largest fillet that moves it that far —
    // 0.124 for a rounding of 0.3 — and the arm stays.
    let cases: [(&str, Vec<Seg>, f64, Pt, f64, f64); 5] = [
        ("star", outline("star"), 0.16, [0.0, 1.3444], 0.16, 0.0188),
        ("star", outline("star"), 0.3, [0.0, 1.3444], 0.1938, 0.1243),
        ("leaf", leaf(), 0.1, [-1.5, 0.0], 0.1, 0.0278),
        ("leaf", leaf(), 0.3, [-1.5, 0.0], 0.1796, 0.1247),
        ("leaf", leaf(), 0.6, [-1.5, 0.0], 0.2484, 0.2490),
    ];
    for (name, segs, rounding, tip, radius, stands) in cases {
        let plain = build(&segs, 0.0);
        let own = tightest_convex(&plain);
        assert!(
            own < 0.99 * rounding,
            "{name}: the fixture is tighter than {rounding}"
        );
        let rows = build(&segs, rounding);
        let tightest = tightest_convex(&rows);
        let off = field(&rows)(tip);
        assert!(
            off <= MOVE_SHARE * rounding + 5.0e-4,
            "{name}, rounding {rounding}: the tip moved {off}, a right angle moves {}",
            MOVE_SHARE * rounding
        );
        assert!(
            (off - stands).abs() < 2.0e-3,
            "{name}, rounding {rounding}: the tip stands {off} off, pinned {stands}"
        );
        assert!(
            tightest > own && tightest <= rounding + 1.0e-6,
            "{name}, rounding {rounding}: the tip bends at {tightest} (its own {own})"
        );
        assert!(
            (tightest - radius).abs() < 1.0e-3,
            "{name}, rounding {rounding}: the tip bends at {tightest}, pinned {radius}"
        );
        // The fillets join what they round tangent to tangent.
        let chain = stretches(&rows, 1.0e-7);
        for (i, here) in chain.iter().enumerate() {
            let kink = angle(here.arrive, chain[(i + 1) % chain.len()].leave).abs();
            assert!(
                kink <= KINK_MAX,
                "{name}, rounding {rounding}: a kink of {kink} after stretch {i}"
            );
        }
    }
}

/// How far the outline of `sd` reaches from `from` along the unit `dir`.
fn reach(sd: &impl Fn(Pt) -> f64, from: Pt, dir: Pt) -> f64 {
    let at = |t: f64| [from[0] + dir[0] * t, from[1] + dir[1] * t];
    let (mut t, step) = (3.0, 1.0e-3);
    while t > 0.0 && sd(at(t)) > 0.0 {
        t -= step;
    }
    let (mut lo, mut hi) = (t, t + step);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if sd(at(mid)) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Five arms: points alternately `outer` and `inner` from the origin, the
/// first straight up.
fn ring(outer: f64, inner: f64) -> Vec<Pt> {
    (0..10)
        .map(|i| {
            let a = std::f64::consts::FRAC_PI_2 + f64::from(i) * std::f64::consts::PI / 5.0;
            let r = if i % 2 == 0 { outer } else { inner };
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

#[test]
fn an_arm_narrower_than_the_rounding_stays_an_arm() {
    // Stars, a leaf and a flower under a rounding wider than their arms are
    // at the tip. Each arm ends within what the rounding moves a right angle
    // of where it ended.
    //
    // The same outlines turned as profiles are the guard, and the other half
    // of the rule: the revolve reads this builder WITHOUT the budget (a
    // Profile Rounding is the shape's own and is given whole), and there a
    // fillet of the full radius takes two and a half to six times as much
    // of every arm.
    let cases: [(&str, Vec<Seg>, Pt); 4] = [
        ("star", outline("star"), [0.0, 1.0]),
        ("star_sharp", outline("star_sharp"), [0.0, 1.0]),
        ("leaf", leaf(), [-1.0, 0.0]),
        ("flower", smooth_loop(&ring(1.5, 0.6)), [0.0, 1.0]),
    ];
    for (name, segs, dir) in cases {
        let full = reach(&field(&build(&segs, 0.0)), [0.0, 0.0], dir);
        let turned = placed(&segs, 1.0, [4.0, 0.0]);
        for rounding in [0.3, 0.6] {
            let budget = MOVE_SHARE * rounding;
            let lost = full - reach(&field(&build(&segs, rounding)), [0.0, 0.0], dir);
            let whole = revolve_buffer(&turned, true, 0.0, BUDGET, None, rounding)
                .unwrap_or_else(|| panic!("{name}: no profile rows"));
            let lost_whole = full - reach(&field(&whole), [4.0, 0.0], dir);
            assert!(
                lost > 0.95 * budget && lost <= budget + 1.0e-3,
                "{name}, rounding {rounding}: the arm lost {lost}, a right angle moves {budget}"
            );
            assert!(
                lost_whole > 2.0 * budget,
                "{name}, rounding {rounding}: as a profile the arm lost {lost_whole}"
            );
        }
    }
}

#[test]
fn a_points_own_rounding_is_not_capped() {
    // What a point is rounded by on its own is in the path before the
    // builder sees it, and the cap rounding's budget does not reach it. A
    // plate whose corners carry a rounding of 0.6 stands 0.25 off its box's
    // corner — twice what a cap rounding of 0.3 may move a point, six times
    // a rounding of 0.1 — and is left as fitted under both.
    let (w, h, own) = (1.5, 1.0, 0.6);
    let plate = rounded_plate(w, h, own);
    let plain = build(&plate, 0.0);
    let stands = field(&plain)([w, h]);
    assert!((stands - MOVE_SHARE * own).abs() < FIT_SHARE * diagonal(&plate));
    for rounding in [0.1, 0.3] {
        assert!(stands > 1.9 * MOVE_SHARE * rounding);
        assert_eq!(build(&plate, rounding), plain, "rounding {rounding}");
    }
    // The star's tips, rounded 0.15 on their own, under a cap rounding of
    // 0.1: as fitted.
    let star = outline("star");
    assert_eq!(build(&star, 0.1), build(&star, 0.0));
}

#[test]
fn the_cap_rounding_moves_the_outline_no_further_than_a_right_angle() {
    // Everywhere, not only at the tips looked at above: no point of the
    // fitted outline stands further off the rounded one than the rounding
    // moves a right angle. (The corners and tips of what it rounds are
    // where it is furthest.)
    let mut all = all_outlines();
    all.push(("leaf".into(), leaf()));
    all.push(("plate_round".into(), rounded_plate(1.5, 1.0, 0.1)));
    let mut rng = Lcg(0x00B1_D6E7);
    for k in 0..120 {
        all.push((format!("random_{k}"), random_outline(&mut rng)));
    }
    for (name, segs) in &all {
        let diag = diagonal(segs);
        let plain = build(segs, 0.0);
        // The fitted outline itself: its tangent points, and its arcs' mids.
        let mut on: Vec<Pt> = Vec::new();
        for v in vertices(&plain) {
            on.push(v.tprev);
            on.push(v.tnext);
        }
        on.extend(sampled(segs, 24));
        for share in [0.01, 0.03, 0.1, 0.25] {
            let rounding = share * diag;
            let sd = field(&build(segs, rounding));
            for p in &on {
                assert!(
                    sd(*p) <= MOVE_SHARE * rounding + FIT_SHARE * diag,
                    "{name}, rounding {share} of the diagonal: {p:?} stands {} off, a right angle {}",
                    sd(*p),
                    MOVE_SHARE * rounding
                );
            }
        }
    }
}

#[test]
fn a_slightly_curved_side_is_no_cliff() {
    // A plate with sharp corners, its sides straight, bulging out by a
    // hundredth of their length, and bowed in by as much. The corners turn
    // 90, 85 and 95 degrees: the first two take the whole radius, the last
    // — a hair sharper than a right angle — nine tenths of it. Nothing
    // jumps when a straight side picks up a curve.
    let rounding = 0.3;
    // `sides` 4: every side curves; 1: only the top one.
    let plate = |bulge: f64, sides: usize| -> Vec<Seg> {
        let corners = [[-1.5, -1.0], [1.5, -1.0], [1.5, 1.0], [-1.5, 1.0]];
        (0..4)
            .map(|i| {
                let (a, b): (Pt, Pt) = (corners[i], corners[(i + 1) % 4]);
                let along = [b[0] - a[0], b[1] - a[1]];
                // Outward of a counter-clockwise loop: to the right of travel.
                let out = [along[1], -along[0]];
                let lift = if i == 2 || sides == 4 {
                    bulge * 4.0 / 3.0
                } else {
                    0.0
                };
                let at = |t: f64| {
                    [
                        a[0] + along[0] * t + out[0] * lift,
                        a[1] + along[1] * t + out[1] * lift,
                    ]
                };
                [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
            })
            .collect()
    };
    // The sweep: one side, then all four, from bowed in by 3 % of their
    // length to bulging out by as much, in steps of 0.02 %. From one step to
    // the next the corner ends up no further apart than the fit's own grain
    // (a side is straight to the fit until it bulges 0.06 %), and its fillet
    // three times that: measured 0.0010 and 0.0025 at most, of 0.124 and
    // 0.3. With all four sides curved the old Curve's polygon dropped the
    // corner's fillet from 0.3 to 0.19 between 0.05 % and 0.1 %, and to 0.05
    // by 0.5 %.
    let grain = FIT_SHARE * diagonal(&plate(0.0, 1));
    for sides in [1, 4] {
        let mut last: Option<(f64, f64)> = None;
        for k in -150..=150 {
            let bulge = f64::from(k) * 2.0e-4;
            let rows = build(&plate(bulge, sides), rounding);
            let sd = field(&rows);
            let moved = sd([1.5, 1.0]);
            let fillet = vertices(&rows)
                .into_iter()
                .filter(|v| {
                    v.kind == 1
                        && v.side > 0.0
                        && v.r <= rounding + 1.0e-6
                        && v.o[0] > 0.0
                        && v.o[1] > 0.0
                })
                .map(|v| v.r)
                .fold(f64::INFINITY, f64::min);
            assert!(
                moved <= MOVE_SHARE * rounding + 1.0e-5 && moved > 0.6 * MOVE_SHARE * rounding,
                "{sides} side(s), bulge {bulge}: the corner moved {moved}"
            );
            assert!(
                fillet > 0.65 * rounding && fillet <= rounding + 1.0e-6,
                "{sides} side(s), bulge {bulge}: a fillet of {fillet}"
            );
            if let Some((m, f)) = last {
                assert!(
                    (moved - m).abs() < grain && (fillet - f).abs() < 3.0 * grain,
                    "{sides} side(s), bulge {bulge}: the corner moved {m} then {moved}, its fillet {f} then {fillet}"
                );
            }
            last = Some((moved, fillet));
        }
    }
    let corner_of = |bulge: f64| {
        let segs = plate(bulge, 4);
        let rows = build(&segs, rounding);
        let fillet = vertices(&rows)
            .into_iter()
            .filter(|v| v.kind == 1 && v.side > 0.0 && v.r <= rounding + 1.0e-6)
            .map(|v| v.r)
            .fold(f64::INFINITY, f64::min);
        (fillet, field(&rows)([1.5, 1.0]))
    };
    let (straight, moved) = corner_of(0.0);
    assert!((straight - rounding).abs() < 1.0e-6 && (moved - MOVE_SHARE * rounding).abs() < 1.0e-5);
    let (out, moved_out) = corner_of(0.01);
    assert!(
        (out - rounding).abs() < 1.0e-6,
        "bulging out: a fillet of {out}"
    );
    assert!(
        moved_out < moved && moved_out > 0.8 * moved,
        "bulging out: moved {moved_out}"
    );
    let (inward, moved_in) = corner_of(-0.01);
    assert!(
        inward > 0.85 * rounding && inward < rounding,
        "bowed in: a fillet of {inward}"
    );
    assert!(
        (moved_in - moved).abs() < 1.0e-4,
        "bowed in: moved {moved_in}"
    );
}

#[test]
fn the_cap_roll_does_not_crease_over_a_bend_it_rounds_in_full() {
    // The solid itself, not the plan: the normal of the rolled cap near a
    // bend tighter than the roll. With the outline as fitted the roll
    // creases along the bend's bisector (the sensitivity guard: the rows of
    // rounding 0 under the same roll); with the bend rounded to the roll it
    // turns smoothly — by the step over the roll's radius, a degree or so.
    let rounding = 0.3;
    let plate = rounded_plate(1.5, 1.0, 0.1);
    let centre = [1.5 - 0.25, -1.0 + 0.25];
    let creased = sharpest_turn_of_the_roll(&build(&plate, 0.0), rounding, centre, 0.33, 0.006);
    let rolled = sharpest_turn_of_the_roll(&build(&plate, rounding), rounding, centre, 0.33, 0.006);
    assert!(
        creased > 30.0,
        "sensitivity guard, the roll over the fitted plate turns {creased:.1} deg"
    );
    assert!(
        rolled < 4.0,
        "the roll still turns {rolled:.1} deg between two points 0.006 apart"
    );
    // A point sharper than a right angle is blunted, not rounded to the
    // roll: past its fillet the roll keeps the ridge any roll has along a
    // feature narrower than twice itself. That is the price of the arm.
    for (name, segs, centre) in [
        ("star", outline("star"), [0.0, 1.05]),
        ("leaf", leaf(), [-1.2, 0.0]),
    ] {
        let ridge =
            sharpest_turn_of_the_roll(&build(&segs, rounding), rounding, centre, 0.33, 0.006);
        assert!(ridge > 30.0, "{name}: the roll turns {ridge:.1} deg");
    }
}

#[test]
fn the_cap_rounding_only_takes_away() {
    // A fillet lies inside the outline it rounds: with a rounding the
    // field is nowhere deeper than without, beyond what packing a nearly
    // flat arc as its chord costs. (A fillet that reaches PAST a side to
    // end on the one behind it would add a slice of 2.5 % of the diagonal
    // to random outline 183 here.)
    let mut all = all_outlines();
    all.push(("leaf".into(), leaf()));
    all.push(("plate_round".into(), rounded_plate(1.5, 1.0, 0.1)));
    let mut rng = Lcg(23);
    for k in 0..200 {
        all.push((format!("random_{k}"), random_outline(&mut rng)));
    }
    for (name, segs) in &all {
        let diag = diagonal(segs);
        let plain = field(&build(segs, 0.0));
        let (lo, hi) = bbox(segs);
        for share in [0.01, 0.03, 0.1, 0.25] {
            let rounding = share * diag;
            let rows = outline_buffer(segs, true, Some([0.0, 0.0]), BUDGET, None, rounding)
                .unwrap_or_else(|| panic!("{name}: no rows with a rounding of {rounding}"));
            let sd = field(&rows);
            for j in 0..=24 {
                for i in 0..=24 {
                    let p = [
                        lo[0] + (hi[0] - lo[0]) * f64::from(i) / 24.0,
                        lo[1] + (hi[1] - lo[1]) * f64::from(j) / 24.0,
                    ];
                    assert!(
                        plain(p) - sd(p) <= 0.5 * FIT_SHARE * diag,
                        "{name}, rounding {share} of the diagonal: the outline grew by {} at {p:?}",
                        plain(p) - sd(p)
                    );
                }
            }
        }
    }
}

#[test]
fn a_budget_makes_the_fit_coarser_and_corners_always_pack() {
    let kidney = outline("kidney");
    let full = vertices(&build(&kidney, 0.0)).len();
    let tight = outline_buffer(&kidney, true, Some([0.0, 0.0]), 12, None, 0.0).unwrap();
    let count = vertices(&tight).len();
    assert!(
        count <= 12 && count < full,
        "{count} vertices in a budget of 12 (unbudgeted {full})"
    );
    // Coarser, still the kidney: within a hundredth of its diagonal.
    let sd = field(&tight);
    let diag = diagonal(&kidney);
    let worst = sampled(&kidney, 200)
        .into_iter()
        .map(|p| sd(p).abs())
        .fold(0.0, f64::max);
    assert!(
        worst <= 0.01 * diag,
        "the budgeted kidney strays {}",
        worst / diag
    );
    // A polygon cannot be made coarser: its corners pack whatever the budget.
    let ell = outline("ell");
    let rows = outline_buffer(&ell, true, Some([0.0, 0.0]), 3, None, 0.0).unwrap();
    assert_eq!(vertices(&rows).len(), 6);
}

#[test]
fn an_explicit_tolerance_is_kept() {
    let blob = outline("blob");
    let diag = diagonal(&blob);
    let mut last = usize::MAX;
    for share in [1.0e-4, 1.0e-3, 4.0e-3] {
        let rows = outline_buffer(
            &blob,
            true,
            Some([0.0, 0.0]),
            BUDGET,
            Some(share * diag),
            0.0,
        )
        .unwrap();
        let sd = field(&rows);
        let worst = sampled(&blob, 600)
            .into_iter()
            .map(|p| sd(p).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= share * diag,
            "tolerance {share}: strays {}",
            worst / diag
        );
        let count = vertices(&rows).len();
        assert!(count <= last, "a looser fit takes no more vertices");
        last = count;
    }
}

#[test]
fn bad_outlines_do_not_panic() {
    let none = |segs: &[Seg], cyclic: bool| outline_buffer(segs, cyclic, None, BUDGET, None, 0.1);
    assert!(none(&[], true).is_none());
    // A point, a line there and back, a single straight segment.
    assert!(none(&[[[1.0, 1.0]; 4]; 3], true).is_none());
    let there: Seg = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    let back: Seg = [[3.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
    assert!(none(&[there, back], true).is_none());
    assert!(none(&[there], false).is_none());
    // Not a number, and too big to square.
    let nan: Seg = [[0.0, 0.0], [f64::NAN, 1.0], [1.0, 1.0], [1.0, 0.0]];
    assert!(none(&[nan, back], true).is_none());
    let vast = placed(&outline("arch"), 1.0e200, [0.0, 0.0]);
    if let Some(rows) = none(&vast, true) {
        assert!(rows.iter().flatten().all(|v| v.is_finite()));
    }
    // A loop of one segment, a figure of eight, a cusp: rows or none, all
    // finite, and the kernel walks them.
    let drop: Seg = [[0.0, 0.0], [2.0, 1.0], [-2.0, 1.0], [0.0, 0.0]];
    let eight = smooth_loop(&[[-1.0, -0.5], [1.0, 0.5], [1.0, -0.5], [-1.0, 0.5]]);
    let cusp: Vec<Seg> = vec![
        [[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]],
        [[2.0, 0.0], [1.5, -1.0], [0.5, -1.0], [0.0, 0.0]],
    ];
    for segs in [vec![drop], eight, cusp] {
        if let Some(rows) = none(&segs, true) {
            assert!(rows.iter().flatten().all(|v| v.is_finite()));
            assert!(vertices(&rows).len() >= 3);
            assert!(sd_curve_faces_2d([0.3, 0.2], &widen(&rows)).is_finite());
        }
    }
}

/// A random closed outline: points round a wobbly ring, joined by cubics.
/// Some sides are straight; a point is either smooth — the curve runs
/// through it, or flows out of / into a straight side there — or a corner.
fn random_outline(rng: &mut Lcg) -> Vec<Seg> {
    let n = 3 + (rng.next() * 6.0) as usize;
    let scale = 10f64.powf(4.0 * rng.next() - 2.0);
    let points: Vec<Pt> = (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 + 0.6 * rng.next()) / n as f64;
            let r = scale * (0.6 + 0.8 * rng.next());
            [r * a.cos(), r * a.sin()]
        })
        .collect();
    let straight: Vec<bool> = (0..n).map(|_| rng.next() < 0.25).collect();
    let corner: Vec<bool> = (0..n).map(|_| rng.next() < 0.33).collect();
    let toward = |a: Pt, b: Pt, t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let mut segs = smooth_loop(&points);
    for i in 0..n {
        if straight[i] {
            let (a, b) = (points[i], points[(i + 1) % n]);
            segs[i][1] = toward(a, b, 1.0 / 3.0);
            segs[i][2] = toward(a, b, 2.0 / 3.0);
        }
    }
    // Point i ends side `before` and starts side i.
    for i in 0..n {
        let before = (i + n - 1) % n;
        let (prev, at, next) = (points[before], points[i], points[(i + 1) % n]);
        match (straight[before], straight[i]) {
            (true, true) => {}
            // A curve flows out of a straight side: its handle runs on
            // along the side.
            (true, false) if !corner[i] => {
                let reach = dist(at, next) / (3.0 * dist(prev, at));
                segs[i][1] = toward(at, prev, -reach);
            }
            (false, true) if !corner[i] => {
                let reach = dist(prev, at) / (3.0 * dist(at, next));
                segs[before][2] = toward(at, next, -reach);
            }
            // A corner between two curves: one handle points along its leg.
            (false, false) if corner[i] => segs[i][1] = toward(at, next, 1.0 / 3.0),
            _ => {}
        }
    }
    segs
}

#[test]
fn random_outlines_are_followed_too() {
    let mut rng = Lcg(0x0A2C_F17E);
    let mut walked = 0;
    for round in 0..300 {
        let segs = random_outline(&mut rng);
        let diag = diagonal(&segs);
        let rows = build(&segs, 0.0);
        assert!(
            rows.iter().flatten().all(|v| v.is_finite()),
            "round {round}"
        );
        let sd = field(&rows);
        let poly = sampled(&segs, 200);
        let worst = poly.iter().map(|p| sd(*p).abs()).fold(0.0, f64::max);
        assert!(
            worst <= FIT_SHARE * diag,
            "round {round}: strays {:.4} % of the diagonal",
            100.0 * worst / diag
        );
        // The corners: on the outline.
        for (at, _) in corners(&segs, 0.02) {
            assert!(
                sd(at).abs() <= 2.0e-6 * diag,
                "round {round}: corner {at:?} off by {}",
                sd(at)
            );
        }
        // The sign, clear of the fit.
        let band = 2.0 * FIT_SHARE * diag;
        for _ in 0..300 {
            let p = [diag * (rng.next() - 0.5), diag * (rng.next() - 0.5)];
            if polyline_distance(p, &poly) > band {
                walked += 1;
                assert_eq!(
                    sd(p) < 0.0,
                    inside(p, &poly),
                    "round {round}: wrong side at {p:?}"
                );
            }
        }
    }
    assert!(walked > 50_000);
}

/// FNV-1a over the rows' bits.
fn fingerprint(rows: &[[f32; 4]]) -> u64 {
    rows.iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
            v.to_bits()
                .to_le_bytes()
                .iter()
                .fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
        })
}

#[test]
fn the_tangent_polygon_fit_text_uses_is_untouched() {
    // TEXT still fits glyph outlines with `faces_from_bezier_oriented`; this builder
    // is the CURVE prim's alone. Rows of that fit and of a text buffer made
    // with it, as the commit before the outline builder packed them
    // (6cc2339c, fingerprinted there).
    let want = [
        ("arch", 0.0, 0x3c0d_9901_47c0_3427_u64),
        ("blob", 0.0, 0x593c_0d32_4da8_0e9f),
        ("circle", 0.0, 0xad6e_6fd1_e98c_9a25),
        ("kidney", 0.08, 0xbc93_3323_af9a_302e),
        ("star", 0.05, 0x477c_926a_7f5b_61d7),
    ];
    for (name, rounding, hash) in want {
        let rows = faces_from_bezier_oriented(
            &outline(name),
            true,
            Some([0.0, 0.0]),
            200,
            None,
            7,
            rounding,
            false,
        )
        .unwrap();
        assert_eq!(
            fingerprint(&rows),
            hash,
            "{name}: {:#018x}",
            fingerprint(&rows)
        );
    }
    let contours: Vec<RawTextContour> = ["blob", "circle"]
        .iter()
        .map(|name| RawTextContour {
            is_cyclic: true,
            segments: outline(name),
        })
        .collect();
    let rows = text_faces_buffer(&contours, [0.0, 0.0], 4096, 0.03).unwrap();
    assert_eq!(
        fingerprint(&rows),
        0x4743_fa66_b2c0_3971,
        "text: {:#018x}",
        fingerprint(&rows)
    );
}

#[test]
fn the_revolves_rows_are_what_they_were_before_the_budget() {
    // CURVE_REVOLVE reads this builder too, with its Profile Rounding given
    // whole. Its rows for every fixture profile, as the commit before the
    // cap rounding's budget packed them (12d60f55, fingerprinted there).
    let want: [(&str, u64); 10] = [
        ("bowl", 0x49f4_d245_fb94_8285),
        ("can", 0x2272_ba73_4d1d_bbd1),
        ("cone", 0xa6d6_7d7a_726c_73cc),
        ("cup", 0xdc23_e8f2_b7ac_71b9),
        ("dome", 0x9fdd_508e_4224_e0cd),
        ("ring", 0x6cc5_d1ba_ac92_3da8),
        ("steps_filleted", 0x5b77_e793_fda8_0ef7),
        ("steps_sharp", 0x8772_b026_f601_8160),
        ("stock", 0x41a3_f983_4d45_917d),
        ("vase", 0x3c48_2658_2f95_2420),
    ];
    let all = profiles();
    assert_eq!(all.len(), want.len());
    for (name, hash) in want {
        let p = &all[name];
        let rows = revolve_buffer(&p.segments, p.cyclic, 0.0, BUDGET, None, 0.1).unwrap();
        assert_eq!(
            fingerprint(&rows),
            hash,
            "{name}: {:#018x}",
            fingerprint(&rows)
        );
    }
}

#[test]
fn eval_is_what_the_fixtures_say() {
    // The helpers' own sanity: a segment starts and ends on its end points.
    let arch = outline("arch");
    for seg in &arch {
        assert_eq!(eval(seg, 0.0), seg[0]);
        assert_eq!(eval(seg, 1.0), seg[3]);
    }
    assert_eq!(corners(&arch, 0.02).len(), 2);
}
