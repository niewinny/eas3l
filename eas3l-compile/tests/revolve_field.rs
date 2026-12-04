//! The CURVE_REVOLVE prim's profile: `eas3l_compile::curve::revolve_buffer` rows,
//! read at (distance from the axis, height) by `eas3l_sdf::primitives::
//! sd_curve_faces_2d` and turned round the axis by `sd_curve_revolve`.
//!
//! The rows are the CURVE prim's (`outline_fit.rs` pins how a curve becomes
//! arcs and straight runs). What is the revolve's own is pinned here against
//! the profile itself — dense samples, a point-in-polygon test, a polyline
//! distance, none of which share code with the builder or the kernel:
//!
//! * the built profile stays within the fit tolerance of the curve, and a
//!   corner of the path is a point of it, exactly;
//! * the field is the distance to the SURFACE all the way to the axis: what
//!   closes a profile along the axis, or beyond it, is no surface, whoever
//!   closed it and however;
//! * a profile that meets the axis level leaves it level, and a tip on the
//!   axis is the point it is;
//! * the builder's rounding (a chain Smooth's radius: a Lathe's own
//!   Rounding no longer reaches it) rounds the profile's convex corners on
//!   its own side of the axis, and nothing on the axis;
//! * the kernel's rounding (the Lathe's Side Rounding) rounds the edges a
//!   partial turn's cut makes and nothing else: each cut face against the
//!   turned surface by its radius, and the edge the two faces share on the
//!   axis under half a turn. It only takes away; at 0 the field is bit for
//!   bit what it was, and away from the cut edges it is at any radius; it
//!   is continuous through half a turn and gone by a full one; what is
//!   thinner than it ends in a ridge;
//! * past half a turn that edge is a notch, and the kernel's NOTCH rounding
//!   fillets it: a circle tangent to both faces that ends no further along
//!   either than the rounding, nothing of it at half a turn and nothing by
//!   a full one; where it meets a lid the lid's rim runs round it as it
//!   runs along a face. It adds — inside the notch only, within the
//!   rounding of the axis — and never past the full turn's solid, which is
//!   what the shape's stored box is taken from. With no notch rounding the
//!   rounded field is bit for bit what it was (the notch sharp, its end on
//!   a lid the hollow a rolled ball leaves), as it is under half a turn
//!   whatever the notch rounding;
//! * the builder gives a notch rounding to a solid — a profile that holds a
//!   stretch of its axis — and none to a profile that stays off the axis,
//!   which has no edge there (`revolve_notch_rounding`);
//! * the builder holds that rounding to the largest ball that fits the
//!   slice (`revolve_side_rounding`), so that no setting takes the solid
//!   away: unheld, a rounding a few times the slice's size leaves nothing;
//! * the field is 1-Lipschitz — the license for carrying no march shrink:
//!   the walk is, the fold `(length(xy), z)` is, so are the sweep wedge's
//!   two planes, and so is the rounding of the edges between them, the axis
//!   included;
//! * the rows a profile costs are pinned.

mod outline_fixtures;

use eas3l_compile::curve::{
    revolve_buffer, revolve_holds_axis, revolve_notch_rounding, revolve_side_fit,
    revolve_side_rounding,
};
use eas3l_sdf::primitives::{sd_curve_faces_2d, sd_curve_revolve};
use outline_fixtures::{
    angle, bbox, corners, diagonal, dist, inside, profile, profiles, sampled, stretches, vertices,
    widen, Lcg, Profile, Pt, Seg,
};

/// The builder's tolerance, as a share of the profile's diagonal
/// (`curve::outline::FIT_SHARE`).
const FIT_SHARE: f64 = 5.0e-4;
const BUDGET: usize = 5461;

fn build(p: &Profile, rounding: f64) -> Vec<[f32; 4]> {
    revolve_buffer(&p.segments, p.cyclic, 0.0, BUDGET, None, rounding).expect("profile rows")
}

/// The profile's field in its own half-plane.
fn field(rows: &[[f32; 4]]) -> impl Fn(Pt) -> f64 {
    let rows = widen(rows);
    move |p| sd_curve_faces_2d(p, &rows)
}

fn line(a: Pt, b: Pt) -> Seg {
    let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
}

/// A profile of straight sides through `points`, open or a loop.
fn straight(points: &[Pt], cyclic: bool) -> Profile {
    let n = points.len();
    let sides = if cyclic { n } else { n - 1 };
    Profile {
        cyclic,
        segments: (0..sides)
            .map(|i| line(points[i], points[(i + 1) % n]))
            .collect(),
    }
}

/// A post whose shoulder is a quarter circle of radius 0.6 that meets the
/// axis level: flat foot, sharp rim, straight wall, dome.
fn post() -> Profile {
    let k = 0.552_284_749_830_793_6 * 0.6;
    Profile {
        cyclic: false,
        segments: vec![
            line([0.0, -0.8], [0.7, -0.8]),
            line([0.7, -0.8], [0.6, 0.2]),
            [[0.6, 0.2], [0.6, 0.2 + k], [k, 0.8], [0.0, 0.8]],
        ],
    }
}

/// Whether the profile's two ends are both on the axis.
fn ends_on_axis(p: &Profile) -> bool {
    let (first, last) = (p.segments[0][0], p.segments[p.segments.len() - 1][3]);
    first[0].abs() < 1.0e-9 && last[0].abs() < 1.0e-9
}

/// The SURFACE of the solid in the half-plane, as an open polyline: the
/// profile's own curves — and the chord that closes it, unless that chord
/// lies on the axis (turning a stretch of the axis sweeps nothing).
fn surface(p: &Profile, per_seg: usize) -> Vec<Pt> {
    let mut pts = sampled(&p.segments, per_seg);
    pts.push(p.segments[p.segments.len() - 1][3]);
    if p.cyclic || !ends_on_axis(p) {
        pts.push(p.segments[0][0]);
    }
    pts
}

/// Distance from `q` to the open polyline `pts`.
fn path_distance(q: Pt, pts: &[Pt]) -> f64 {
    pts.windows(2)
        .map(|w| {
            let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            let l2 = d[0] * d[0] + d[1] * d[1];
            let t = if l2 > 0.0 {
                (((q[0] - w[0][0]) * d[0] + (q[1] - w[0][1]) * d[1]) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            dist(q, [w[0][0] + t * d[0], w[0][1] + t * d[1]])
        })
        .fold(f64::INFINITY, f64::min)
}

/// Every profile the tests walk: the fixtures, and the post.
fn all_profiles() -> Vec<(String, Profile)> {
    let mut out: Vec<(String, Profile)> = profiles().into_iter().collect();
    out.push(("post".into(), post()));
    out
}

#[test]
fn the_built_profile_follows_the_curve() {
    for (name, p) in all_profiles() {
        let diag = diagonal(&p.segments);
        let sd = field(&build(&p, 0.0));
        let worst = sampled(&p.segments, 400)
            .into_iter()
            .map(|q| sd(q).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= FIT_SHARE * diag,
            "{name}: the profile stands {} of its diagonal off the curve",
            worst / diag
        );
    }
}

#[test]
fn corners_of_the_path_are_points_of_the_profile() {
    for (name, p) in all_profiles() {
        let diag = diagonal(&p.segments);
        let sd = field(&build(&p, 0.0));
        // The path's own corners, and its two ends (corners of the closed
        // profile, whatever closes it).
        let n = p.segments.len();
        let mut points: Vec<Pt> = (0..n - 1)
            .filter_map(|i| {
                let turn = angle(
                    outline_fixtures::end_tangent(&p.segments[i], true)?,
                    outline_fixtures::end_tangent(&p.segments[i + 1], false)?,
                );
                (turn.abs() > 1.0e-3).then_some(p.segments[i][3])
            })
            .collect();
        points.push(p.segments[0][0]);
        points.push(p.segments[n - 1][3]);
        for at in points {
            assert!(
                sd(at).abs() <= 2.0e-6 * diag,
                "{name}: the corner {at:?} is {} off the built profile",
                sd(at)
            );
        }
    }
}

#[test]
fn the_field_is_the_distance_to_the_surface_all_the_way_to_the_axis() {
    // Sign from the cross-section (the profile closed straight from its last
    // point to its first), distance from the SURFACE alone: near the axis,
    // inside the solid, the field must not fall to nothing.
    for (name, p) in all_profiles() {
        let diag = diagonal(&p.segments);
        let sd = field(&build(&p, 0.0));
        let solid = sampled(&p.segments, 200)
            .into_iter()
            .chain([p.segments[p.segments.len() - 1][3]])
            .collect::<Vec<Pt>>();
        let skin = surface(&p, 200);
        let (lo, hi) = bbox(&p.segments);
        let pad = 0.15 * diag;
        let n = 96;
        for j in 0..n {
            for i in 0..n {
                let q = [
                    (hi[0] + pad) * (i as f64 + 0.37) / n as f64,
                    lo[1] - pad + (hi[1] - lo[1] + 2.0 * pad) * (j as f64 + 0.41) / n as f64,
                ];
                let far = path_distance(q, &skin);
                let d = sd(q);
                assert!(
                    (d.abs() - far).abs() <= FIT_SHARE * diag,
                    "{name}: |field| {} at {q:?}, the surface is {far} away",
                    d.abs()
                );
                if far > FIT_SHARE * diag {
                    assert_eq!(
                        d < 0.0,
                        inside(q, &solid),
                        "{name}: the field's side at {q:?} ({d})"
                    );
                }
            }
        }
        // ON the axis, between the ends of a profile that starts and ends
        // there: as deep as the surface is far, never zero.
        if !p.cyclic && ends_on_axis(&p) {
            for k in 1..20 {
                let t = f64::from(k) / 20.0;
                let q = [0.0, lo[1] + (hi[1] - lo[1]) * t];
                let far = path_distance(q, &skin);
                if far > 4.0 * FIT_SHARE * diag && inside([1.0e-9, q[1]], &solid) {
                    assert!(
                        (sd(q) + far).abs() <= FIT_SHARE * diag,
                        "{name}: on the axis at height {} the field is {}, the surface {far} away",
                        q[1],
                        sd(q)
                    );
                }
            }
        }
    }
}

#[test]
fn a_stretch_of_the_axis_is_not_a_surface() {
    // (0,0) -> (1,0) -> (0,1), closing through the axis. Deep inside and
    // close to the axis the nearest surface is the slope x + y = 1, at
    // (1 - x - y) / sqrt(2) — measuring to the axis would read 0.05.
    let cone = straight(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], false);
    let sd = field(&build(&cone, 0.0));
    let q = [0.05, 0.5];
    let want = -(1.0 - q[0] - q[1]) / 2.0_f64.sqrt();
    assert!((sd(q) - want).abs() < 1.0e-6, "{} vs {want}", sd(q));
    for q in [[0.2, 0.2], [0.05, 0.5], [0.5, 0.2], [0.9, 0.05], [0.0, 0.4]] {
        assert!(sd(q) < 0.0, "{q:?} is inside ({})", sd(q));
    }
    for q in [[1.5, 0.5], [0.2, -0.5], [0.9, 0.9], [2.0, 2.0], [0.0, 1.2]] {
        assert!(sd(q) > 0.0, "{q:?} is outside ({})", sd(q));
    }
    // A profile that never meets the axis keeps every side: the centre of a
    // square section is half a side from each.
    let ring = straight(&[[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]], true);
    let sd = field(&build(&ring, 0.0));
    assert!((sd([1.5, 0.0]) + 0.5).abs() < 1.0e-6, "{}", sd([1.5, 0.0]));
    assert!((sd([0.6, 0.0]) - 0.4).abs() < 1.0e-6, "{}", sd([0.6, 0.0]));
}

#[test]
fn whatever_closes_a_profile_along_the_axis_is_dropped() {
    // The same solid four ways: the open profile (the builder closes it),
    // the same closed by a segment ON the axis (a Curve Revolve's default),
    // closed round a far point beyond the axis (what the Lathe sent the
    // polygon kernel), and a loop that starts in the middle of the wall.
    for name in ["stock", "steps_sharp", "dome", "cone"] {
        let p = profile(name);
        let want = build(&p, 0.0);
        let (first, last) = (p.segments[0][0], p.segments[p.segments.len() - 1][3]);
        let mut on_axis = p.segments.clone();
        on_axis.push(line(last, first));
        let mut far = p.segments.clone();
        let beyond = [-16.0, 0.5 * (first[1] + last[1])];
        far.push(line(last, beyond));
        far.push(line(beyond, first));
        let mut turned = on_axis.clone();
        turned.rotate_left(2);
        for (how, segments) in [("on the axis", on_axis), ("far", far), ("turned", turned)] {
            let got = build(
                &Profile {
                    cyclic: true,
                    segments,
                },
                0.0,
            );
            // The same pieces; the loop may start elsewhere.
            let key = |rows: &[[f32; 4]]| {
                let mut v: Vec<[u32; 12]> = rows[1..]
                    .chunks(3)
                    .map(|c| {
                        let mut bits = [0u32; 12];
                        for (i, x) in c.iter().flatten().enumerate() {
                            bits[i] = x.to_bits();
                        }
                        bits
                    })
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(key(&got), key(&want), "{name}, closed {how}");
        }
    }
}

#[test]
fn a_profile_meets_the_axis_level() {
    // The post's dome is a quarter circle that reaches the axis level. Its
    // last arc is tangent to the closure there, which runs straight out
    // beyond the axis at the same height — so at the pole the surface is
    // level, with no pimple and no dimple, and the flat foot runs on into
    // its closure as one face.
    let rows = build(&post(), 0.0);
    let chain = stretches(&rows, 1.0e-9);
    let at_pole = chain
        .iter()
        .find(|s| s.is_arc && dist(s.to, [0.0, 0.8]) < 1.0e-6)
        .expect("an arc ends on the pole");
    assert!(
        angle(at_pole.arrive, [-1.0, 0.0]).abs() < 1.0e-6,
        "the dome arrives along {:?}",
        at_pole.arrive
    );
    // No vertex on the axis: neither end of the profile costs a row.
    for v in vertices(&rows) {
        assert!(
            !(v.kind == 0 && v.tprev[0].abs() < 1.0e-6),
            "a sharp vertex on the axis: {v:?}"
        );
    }
    // The field above the pole and below the foot is the height over them.
    let sd = field(&rows);
    for h in [0.01, 0.1, 0.4] {
        assert!(
            (sd([0.0, 0.8 + h]) - h).abs() < 1.0e-6,
            "{}",
            sd([0.0, 0.8 + h])
        );
        assert!(
            (sd([0.0, -0.8 - h]) - h).abs() < 1.0e-6,
            "{}",
            sd([0.0, -0.8 - h])
        );
        assert!(
            (sd([0.3, -0.8 - h]) - h).abs() < 1.0e-6,
            "{}",
            sd([0.3, -0.8 - h])
        );
    }
}

#[test]
fn a_tip_on_the_axis_is_a_point() {
    // The cone: its tip is a sharp vertex of the rows, on the axis.
    let cone = profile("cone");
    let tip = cone.segments[cone.segments.len() - 1][3];
    for rounding in [0.0, 0.2] {
        let rows = build(&cone, rounding);
        assert!(
            vertices(&rows)
                .iter()
                .any(|v| v.kind == 0 && dist(v.tprev, tip) < 1.0e-6),
            "rounding {rounding}: no sharp vertex at the tip"
        );
        assert!(field(&rows)(tip).abs() < 1.0e-6);
    }
}

#[test]
fn the_rounding_rounds_the_profile_on_its_own_side_of_the_axis() {
    // The can: four corners, two of them on the axis. The rim's two get the
    // fillet; the axis' two — the closure's — stay, so the lid and the base
    // stay flat right to the axis.
    let can = profile("can");
    let rounding = 0.3;
    let rows = build(&can, rounding);
    let arcs: Vec<_> = vertices(&rows)
        .into_iter()
        .filter(|v| v.kind == 1)
        .collect();
    assert_eq!(arcs.len(), 2, "{arcs:?}");
    for v in &arcs {
        assert!(
            v.side > 0.0 && (v.r - rounding).abs() < 1.0e-6 && v.o[0] > 0.0,
            "{v:?}"
        );
    }
    let sd = field(&rows);
    let off = rounding * (std::f64::consts::SQRT_2 - 1.0);
    assert!((sd([1.0, 1.0]) - off).abs() < 1.0e-5, "{}", sd([1.0, 1.0]));
    assert!(
        (sd([1.0, -1.0]) - off).abs() < 1.0e-5,
        "{}",
        sd([1.0, -1.0])
    );
    for pole in [[0.0, 1.0], [0.0, -1.0]] {
        assert!(sd(pole).abs() < 1.0e-6, "the pole {pole:?}: {}", sd(pole));
    }
    // The stepped post: its convex corners rounded, its reflex ones sharp.
    // The whole radius at every one of them — the rim's corner turns 117
    // degrees, and a profile's rounding is the shape's own: it is not held
    // to what a cap rounding may move a point (`outline_fit.rs`).
    let steps = profile("steps_sharp");
    let sd = field(&build(&steps, 0.1));
    for (at, turn) in corners(&steps.segments, 0.02) {
        let d = sd(at);
        if turn > 0.0 {
            let want = 0.1 * (1.0 / (0.5 * turn).cos() - 1.0);
            assert!(
                (d - want).abs() < 1.0e-5,
                "convex corner {at:?}: {d}, want {want}"
            );
        } else {
            assert!(d.abs() < 1.0e-5, "reflex corner {at:?}: {d}");
        }
    }
    // A corner too near the axis for the whole fillet takes the largest
    // that ends on its own side of the axis: here the lid is 0.2 wide, so
    // the fillet's radius is 0.2 and it ends ON the axis.
    let pin = straight(&[[0.0, -1.0], [0.2, -1.0], [0.2, 1.0], [0.0, 1.0]], false);
    let rows = build(&pin, 0.5);
    let arcs: Vec<_> = vertices(&rows)
        .into_iter()
        .filter(|v| v.kind == 1)
        .collect();
    assert_eq!(arcs.len(), 2);
    for v in &arcs {
        assert!(
            (v.r - 0.2).abs() < 1.0e-6 && v.tprev[0] >= -1.0e-6 && v.tnext[0] >= -1.0e-6,
            "{v:?}"
        );
    }
}

#[test]
fn a_feature_thinner_than_twice_the_rounding_keeps_what_fits() {
    // A can with a flange 0.2 thick standing 0.6 out of its wall, and a
    // rounding of 0.3. An opening by 0.3 — what moving the profile in by the
    // rounding and back out would be, taken all the way — has no room in
    // the flange and removes it. Here each of its two outer corners takes
    // the largest fillet that leaves the other the same, half the
    // thickness: the flange stays, its edge a half round.
    let flanged = straight(
        &[
            [0.0, -1.0],
            [1.0, -1.0],
            [1.0, -0.1],
            [1.6, -0.1],
            [1.6, 0.1],
            [1.0, 0.1],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        false,
    );
    let rows = build(&flanged, 0.3);
    let sd = field(&rows);
    assert!(
        sd([1.6, 0.0]).abs() < 1.0e-6,
        "the flange's edge: {}",
        sd([1.6, 0.0])
    );
    assert!(
        sd([1.3, 0.0]) < -0.09,
        "inside the flange: {}",
        sd([1.3, 0.0])
    );
    let edge: Vec<_> = vertices(&rows)
        .into_iter()
        .filter(|v| v.kind == 1 && v.o[0] > 1.2)
        .collect();
    assert_eq!(edge.len(), 2, "{edge:?}");
    for v in &edge {
        assert!(v.side > 0.0 && (v.r - 0.1).abs() < 1.0e-6, "{v:?}");
    }
    // The can's own rims have the room and take the whole radius.
    let rims = vertices(&rows)
        .into_iter()
        .filter(|v| v.kind == 1 && v.side > 0.0 && (v.r - 0.3).abs() < 1.0e-6)
        .count();
    assert_eq!(rims, 2);
}

#[test]
fn the_rounding_only_takes_away() {
    // On the profile's side of the axis the rounded solid is inside the
    // sharp one.
    for (name, p) in all_profiles() {
        let diag = diagonal(&p.segments);
        let plain = field(&build(&p, 0.0));
        let (lo, hi) = bbox(&p.segments);
        for share in [0.01, 0.05, 0.2] {
            let sd = field(&build(&p, share * diag));
            for j in 0..=40 {
                for i in 0..=40 {
                    let q = [
                        hi[0] * 1.1 * f64::from(i) / 40.0,
                        lo[1] + (hi[1] - lo[1]) * f64::from(j) / 40.0,
                    ];
                    assert!(
                        plain(q) - sd(q) <= 0.5 * FIT_SHARE * diag,
                        "{name}, rounding {share} of the diagonal: grew by {} at {q:?}",
                        plain(q) - sd(q)
                    );
                }
            }
        }
    }
}

#[test]
fn vertex_counts_are_pinned() {
    // What a profile costs the walk: three rows a vertex and a header row
    // (the stock Lathe: 43). The polygon kernel this replaced walked 48
    // rows a segment, closure included (the stock Lathe: 432). Two of every
    // count but the ring's are the far corners of the closure.
    let pinned = [
        ("bowl", 6),
        ("can", 4),
        ("cone", 4),
        ("cup", 4),
        ("dome", 11),
        ("ring", 4),
        ("steps_filleted", 7),
        ("steps_sharp", 7),
        ("stock", 14),
        ("vase", 12),
        ("post", 4),
    ];
    let got: Vec<(String, usize)> = all_profiles()
        .into_iter()
        .map(|(name, p)| (name, vertices(&build(&p, 0.0)).len()))
        .collect();
    let want: Vec<(String, usize)> = pinned.iter().map(|(n, c)| (n.to_string(), *c)).collect();
    assert_eq!(got, want);
}

#[test]
fn a_budget_makes_the_fit_coarser() {
    let vase = profile("vase");
    let full = vertices(&build(&vase, 0.0)).len();
    let tight = revolve_buffer(&vase.segments, vase.cyclic, 0.0, 9, None, 0.0).unwrap();
    let count = vertices(&tight).len();
    assert!(
        count <= 9 && count < full,
        "{count} vertices of {full} in a budget of 9"
    );
    let sd = field(&tight);
    let diag = diagonal(&vase.segments);
    let worst = sampled(&vase.segments, 200)
        .into_iter()
        .map(|q| sd(q).abs())
        .fold(0.0, f64::max);
    assert!(
        worst <= 0.01 * diag,
        "the budgeted vase strays {}",
        worst / diag
    );
}

#[test]
fn heights_are_centred_and_the_axis_stays() {
    // The prim's box centre: heights are packed relative to it, x is not.
    let stock = profile("stock");
    let lifted: Vec<Seg> = stock
        .segments
        .iter()
        .map(|s| s.map(|p| [p[0], p[1] + 3.25]))
        .collect();
    let rows = revolve_buffer(&lifted, false, 3.25, BUDGET, None, 0.0).unwrap();
    let want = build(&stock, 0.0);
    assert_eq!(rows.len(), want.len());
    for (a, b) in rows.iter().flatten().zip(want.iter().flatten()) {
        assert!((a - b).abs() <= 2.0e-5, "{a} vs {b}");
    }
}

#[test]
fn profiles_with_nothing_to_turn_build_nothing() {
    assert!(revolve_buffer(&[], false, 0.0, BUDGET, None, 0.0).is_none());
    // All of it on the axis, or beyond it.
    let on_axis = [line([0.0, -1.0], [0.0, 1.0])];
    assert!(revolve_buffer(&on_axis, false, 0.0, BUDGET, None, 0.0).is_none());
    let beyond = straight(&[[-1.0, 0.0], [-2.0, 0.0], [-2.0, 1.0]], true);
    assert!(revolve_buffer(&beyond.segments, true, 0.0, BUDGET, None, 0.0).is_none());
    // A point.
    let point = [[[0.5, 0.5]; 4]];
    assert!(revolve_buffer(&point, true, 0.0, BUDGET, None, 0.0).is_none());
    // Non-finite input does not panic.
    let bad = [line([0.0, f64::NAN], [1.0, 0.0])];
    let _ = revolve_buffer(&bad, false, 0.0, BUDGET, None, 0.0);
}

/// A random open profile from the axis out and back: 3 to 8 points, some
/// sides straight, at a random scale; a third of them end off the axis.
fn random_profile(rng: &mut Lcg) -> Profile {
    let n = 3 + (rng.next() * 6.0) as usize;
    let scale = 10f64.powf(4.0 * rng.next() - 2.0);
    let off_axis = rng.next() < 0.33;
    let points: Vec<Pt> = (0..n)
        .map(|i| {
            let ends = i == 0 || i + 1 == n;
            let x = if ends && !off_axis {
                0.0
            } else {
                scale * (0.25 + 0.75 * rng.next())
            };
            [
                x,
                scale * (2.0 * (i as f64 + 0.5 * rng.next()) / n as f64 - 1.0),
            ]
        })
        .collect();
    let segments = (0..n - 1)
        .map(|i| {
            let (a, b) = (points[i], points[i + 1]);
            if rng.next() < 0.4 {
                return line(a, b);
            }
            // Handles a third of the way along, pushed sideways — never
            // past the axis.
            let bulge = scale * 0.25 * (2.0 * rng.next() - 1.0);
            let h = |t: f64| {
                [
                    (a[0] + (b[0] - a[0]) * t + bulge).max(0.0),
                    a[1] + (b[1] - a[1]) * t,
                ]
            };
            [a, h(1.0 / 3.0), h(2.0 / 3.0), b]
        })
        .collect();
    Profile {
        cyclic: false,
        segments,
    }
}

#[test]
fn random_profiles_are_followed_too() {
    let mut rng = Lcg(0x1A7E_0B17);
    for round in 0..300 {
        let p = random_profile(&mut rng);
        let diag = diagonal(&p.segments);
        let rows = build(&p, 0.0);
        assert!(
            rows.iter().flatten().all(|v| v.is_finite()),
            "round {round}"
        );
        let sd = field(&rows);
        let worst = sampled(&p.segments, 200)
            .into_iter()
            .map(|q| sd(q).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= 1.2 * FIT_SHARE * diag,
            "round {round}: the profile stands {} of its diagonal off the curve",
            worst / diag
        );
        // The field near the axis is the distance to the surface.
        let skin = surface(&p, 200);
        let (lo, hi) = bbox(&p.segments);
        for k in 0..40 {
            let q = [
                hi[0] * 0.2 * rng.next(),
                lo[1] + (hi[1] - lo[1]) * (f64::from(k) + 0.5) / 40.0,
            ];
            let far = path_distance(q, &skin);
            assert!(
                (sd(q).abs() - far).abs() <= 1.2 * FIT_SHARE * diag,
                "round {round}: |field| {} at {q:?}, the surface is {far} away",
                sd(q).abs()
            );
        }
    }
}

#[test]
fn the_revolve_field_is_one_lipschitz() {
    // Every sweep: a sliver, under and over a right angle, either side of
    // half a turn, past it with a wide slot, a right-angled one and a
    // narrow one, inside the stretch where the roundings fade, a hair short
    // of a full turn, and a full one. With and without a side rounding (a
    // small one, and one wider than the profiles are), each of those with
    // and without the notch rounding that goes with it, and a third of the
    // pairs within two roundings of the AXIS: off a cut face the profile's
    // gradient turns with the azimuth and is not square to the face's, most
    // of all there — and there the notch's fillet is.
    let angles = [
        std::f64::consts::TAU,
        0.5 * std::f64::consts::PI,
        1.5 * std::f64::consts::PI,
        3.0_f64.to_radians(),
        50.0_f64.to_radians(),
        140.0_f64.to_radians(),
        179.9_f64.to_radians(),
        180.1_f64.to_radians(),
        200.0_f64.to_radians(),
        240.0_f64.to_radians(),
        300.0_f64.to_radians(),
        330.5_f64.to_radians(),
        345.0_f64.to_radians(),
        359.9_f64.to_radians(),
    ];
    let mut rng = Lcg(0x5EED_04E7);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    let mut worst = 0.0f64;
    for (name, p) in all_profiles() {
        let (lo, hi) = bbox(&p.segments);
        let reach = 1.3 * hi[0];
        let (low, high) = (lo[1] - 0.3 * reach, hi[1] + 0.3 * reach);
        for rounding in [0.0, 0.05] {
            let rows = widen(
                &revolve_buffer(&p.segments, p.cyclic, 0.0, BUDGET, None, rounding)
                    .expect("profile rows"),
            );
            for sweep in angles {
                for (side, notch) in [
                    (0.0, 0.0),
                    (0.07, 0.0),
                    (0.07, 0.07),
                    (0.6, 0.0),
                    (0.6, 0.6),
                ] {
                    for k in 0..600 {
                        let near_axis = side > 0.0 && k % 3 == 0;
                        let across = if near_axis { 2.0 * side } else { reach };
                        let a = [
                            range(-across, across),
                            range(-across, across),
                            range(low, high),
                        ];
                        // Near pairs see creases and seams, far ones the bound.
                        let step = if range(0.0, 1.0) < 0.5 { 1e-3 } else { 0.4 } * reach;
                        let b = [
                            a[0] + range(-step, step),
                            a[1] + range(-step, step),
                            a[2] + range(-step, step),
                        ];
                        let gap =
                            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                                .sqrt();
                        let (fa, fb) = (
                            sd_curve_revolve(a, sweep, side, notch, &rows),
                            sd_curve_revolve(b, sweep, side, notch, &rows),
                        );
                        worst = worst.max((fa - fb).abs() / gap.max(1e-12));
                        assert!(
                            (fa - fb).abs() <= gap * (1.0 + 1e-6) + 1e-7 * reach,
                            "{name} rounding={rounding} sweep={sweep} side={side} notch={notch}: \
                             |f(a)-f(b)| = {} over {gap} at {a:?}",
                            (fa - fb).abs()
                        );
                    }
                }
            }
        }
    }
    println!("largest |f(a) - f(b)| / |a - b| = {worst}");
}

// --- The side rounding: the kernel's rounding of a partial turn's cut edges ----

/// What the side rounding takes off a right-angled edge, at most, in the
/// field's value: 1 - 1/sqrt(2) of the radius.
const ROUND_TAKES: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;

/// The profile's rows as the kernel reads them, nothing rounded.
fn wide(p: &Profile) -> Vec<[f64; 4]> {
    widen(&build(p, 0.0))
}

/// A can: flat foot, straight wall, flat top, from the axis and back to it.
fn can(radius: f64, half: f64) -> Profile {
    straight(
        &[[0.0, -half], [radius, -half], [radius, half], [0.0, half]],
        false,
    )
}

/// The sweeps the side rounding's tests walk, in degrees.
const SWEEPS: [f64; 12] = [
    2.0, 20.0, 60.0, 90.0, 135.0, 179.5, 180.5, 240.0, 300.0, 335.0, 350.0, 359.5,
];

/// Where the ray from `from` along the unit `dir` first meets the solid of
/// `sd`, searched to `far`.
fn first_inside(sd: &impl Fn([f64; 3]) -> f64, from: [f64; 3], dir: [f64; 3], far: f64) -> f64 {
    let at = |t: f64| {
        [
            from[0] + dir[0] * t,
            from[1] + dir[1] * t,
            from[2] + dir[2] * t,
        ]
    };
    let step = far / 4000.0;
    let mut t = 0.0;
    while t < far && sd(at(t)) > 0.0 {
        t += step;
    }
    assert!(t > 0.0 && t < far, "the ray never crosses the surface");
    let (mut lo, mut hi) = (t - step, t);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if sd(at(mid)) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Whether `q` is behind the notch of a turn of `angle`: past half a turn,
/// where neither cut face is nearer than the axis (the cone about the kept
/// side's bisector, a right angle short of either face).
fn behind_the_notch(q: [f64; 3], angle: f64) -> bool {
    if angle <= std::f64::consts::PI {
        return false;
    }
    let (sin, cos) = (0.5 * angle).sin_cos();
    let along = q[0] * cos + q[1] * sin;
    let across = (q[1] * cos - q[0] * sin).abs();
    along * cos + across * sin < 0.0
}

/// The sharp solid's field with the wedge measured exactly: `sd_curve_revolve`
/// with no rounding, but behind the notch the distance to the axis where
/// that has the distance to a cut plane's extension through the solid.
fn sharp_exact(q: [f64; 3], angle: f64, rows: &[[f64; 4]]) -> f64 {
    if behind_the_notch(q, angle) {
        let r = q[0].hypot(q[1]);
        sd_curve_faces_2d([r, q[2]], rows).max(-r)
    } else {
        sd_curve_revolve(q, angle, 0.0, 0.0, rows)
    }
}

#[test]
fn the_side_rounding_only_takes_away() {
    // (The side rounding alone: no notch rounding. What the notch's fillet
    // adds is `a_notch_rounding_adds_inside_the_notch_and_nowhere_else`.)
    //
    // The rounded solid lies inside the solid without the rounding, so the
    // box stored for the shape and every bound taken from the sharp solid
    // stay valid: no point outside the sharp solid is inside the rounded
    // one, and the rounded field is never below the sharp solid's own.
    // (Behind the notch of a turn past half that is the EXACT sharp field:
    // the kernel's unrounded one has the distance to a cut plane's
    // extension there, less than the depth really is.)
    //
    // And it takes little: past half a turn never more than 0.29 of the
    // radius off the field's value anywhere; under it (where the axis edge
    // is rounded too) the rounded solid still holds every point 1.3 radii
    // deep in the sharp one.
    let mut rng = Lcg(0x51DE_0001);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        let reach = 1.3 * hi[0];
        let (low, high) = (lo[1] - 0.3 * reach, hi[1] + 0.3 * reach);
        for degrees in SWEEPS {
            let angle = degrees.to_radians();
            for side in [0.03, 0.2, 0.7] {
                for _ in 0..400 {
                    let q = [range(-reach, reach), range(-reach, reach), range(low, high)];
                    let sharp = sd_curve_revolve(q, angle, 0.0, 0.0, &rows);
                    let exact = sharp_exact(q, angle, &rows);
                    let round = sd_curve_revolve(q, angle, side, 0.0, &rows);
                    assert!(
                        round > 0.0 || sharp <= 0.0,
                        "{name}, {degrees} deg, rounding {side}: {q:?} is outside the sharp \
                         solid ({sharp}) and inside the rounded one ({round})"
                    );
                    assert!(
                        round >= exact,
                        "{name}, {degrees} deg, rounding {side}: the solid grew at {q:?} \
                         ({round} under {exact})"
                    );
                    let most = if angle > std::f64::consts::PI {
                        ROUND_TAKES * side
                    } else if sharp <= 0.0 {
                        (1.0 + ROUND_TAKES) * side
                    } else {
                        // Outside, beyond the axis edge, the rounded wedge's
                        // distance is to that edge: the sharp field's is to
                        // the nearer plane, any amount less.
                        f64::INFINITY
                    };
                    assert!(
                        round - exact <= most + 1.0e-12,
                        "{name}, {degrees} deg, rounding {side}: {} taken at {q:?}",
                        round - exact
                    );
                }
            }
        }
    }
}

/// FNV-1a over the field's bits on a 21 x 21 x 21 lattice of the profile's
/// padded box.
fn field_fingerprint(p: &Profile, rows: &[[f64; 4]], angle: f64, side: f64, notch: f64) -> u64 {
    let (lo, hi) = bbox(&p.segments);
    let reach = 1.25 * hi[0].max(1e-3);
    let (low, high) = (lo[1] - 0.2 * reach, hi[1] + 0.2 * reach);
    let n = 21;
    let at = |i: i32, a: f64, b: f64| a + (b - a) * f64::from(i) / f64::from(n - 1);
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let q = [at(i, -reach, reach), at(j, -reach, reach), at(k, low, high)];
                h = sd_curve_revolve(q, angle, side, notch, rows)
                    .to_bits()
                    .to_le_bytes()
                    .iter()
                    .fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3));
            }
        }
    }
    h
}

#[test]
fn with_no_side_rounding_the_field_is_what_it_was() {
    // The field of every fixture profile at a quarter and at two thirds of a
    // turn, on 9261 lattice points, as the commit before the side rounding
    // computed it (bced8d8f, fingerprinted there).
    let want: [(&str, u64, u64); 10] = [
        ("bowl", 0xea7e_2699_c538_c124, 0xa72c_1edc_2ae6_8de6),
        ("can", 0xc5ac_3099_7372_d2d2, 0xac72_fd87_8d7a_c581),
        ("cone", 0xf772_ea85_9005_20ef, 0xb4f7_cf40_5742_a883),
        ("cup", 0xf9d7_8fd2_b83c_d321, 0xadf2_ff5c_5916_d73e),
        ("dome", 0x7924_1db0_2f92_e068, 0xdece_843b_603d_ed06),
        ("ring", 0x6117_8c1d_cc5a_e0b2, 0x02d1_9a96_484e_b33a),
        (
            "steps_filleted",
            0x153f_c175_4b57_2e88,
            0xca69_3ff4_a0ba_e38b,
        ),
        ("steps_sharp", 0x6e8e_de19_5add_0490, 0x6950_ec24_71f5_5249),
        ("stock", 0x530c_9488_f1c8_ed26, 0xe257_813f_f369_3464),
        ("vase", 0x6b16_89d3_27cc_18b8, 0xd33d_738b_5063_ccae),
    ];
    let all = profiles();
    assert_eq!(all.len(), want.len());
    for (name, quarter, two_thirds) in want {
        let p = &all[name];
        let rows = wide(p);
        for (degrees, hash) in [(90.0_f64, quarter), (240.0, two_thirds)] {
            let got = field_fingerprint(p, &rows, degrees.to_radians(), 0.0, 0.0);
            assert_eq!(got, hash, "{name} at {degrees} deg: {got:#018x}");
        }
    }
}

#[test]
fn under_half_a_turn_and_without_a_notch_rounding_the_rounded_field_is_what_it_was() {
    // The ROUNDED field (a side rounding of 0.1) of every fixture profile at
    // a quarter and at two thirds of a turn, on 9261 lattice points, as the
    // commit before the notch rounding computed it (56b03ec9, fingerprinted
    // there). Under half a turn it is that whatever the notch rounding; past
    // half a turn it is that with none, which is what a profile off the axis
    // is handed — and a solid's, with the notch rounding it is handed, is
    // not: the lattice sees the fillet.
    let want: [(&str, u64, u64); 10] = [
        ("bowl", 0xdbc5_6791_e66a_be64, 0x5da8_f3c3_7dbd_3ee9),
        ("can", 0x51cb_3be7_dd26_b0b4, 0x9104_2b11_ee94_b80f),
        ("cone", 0x7c1c_72b6_f14a_1439, 0x3ead_6cd3_fe68_c1f5),
        ("cup", 0x86c1_8bd6_a2cd_286c, 0x8ab1_7b4d_f3d3_cecd),
        ("dome", 0x9310_da1c_5f39_268b, 0x9dfa_ba50_435a_0f08),
        ("ring", 0xaa57_8853_e783_14d8, 0xc208_d492_9512_f1e8),
        (
            "steps_filleted",
            0x853a_1633_8b4b_955c,
            0xcf06_0e41_c924_cef4,
        ),
        ("steps_sharp", 0xe736_e8ad_3a03_d938, 0x8949_782b_5d9b_0bee),
        ("stock", 0x8357_8088_ff62_2d0f, 0x3b9b_7a64_55f4_7b04),
        ("vase", 0x7065_094c_39a3_e35e, 0xf33a_558a_349c_44e3),
    ];
    let all = profiles();
    assert_eq!(all.len(), want.len());
    let (quarter_turn, two_thirds_turn) = (90.0_f64.to_radians(), 240.0_f64.to_radians());
    for (name, quarter, two_thirds) in want {
        let p = &all[name];
        let rows = wide(p);
        for notch in [0.0, 0.1] {
            let got = field_fingerprint(p, &rows, quarter_turn, 0.1, notch);
            assert_eq!(got, quarter, "{name} at 90 deg, notch {notch}: {got:#018x}");
        }
        let got = field_fingerprint(p, &rows, two_thirds_turn, 0.1, 0.0);
        assert_eq!(got, two_thirds, "{name} at 240 deg: {got:#018x}");
        let handed = revolve_notch_rounding(0.1, two_thirds_turn, &rows);
        let built = field_fingerprint(p, &rows, two_thirds_turn, 0.1, handed);
        assert_eq!(
            built == two_thirds,
            name == "cup" || name == "ring",
            "{name} at 240 deg as built"
        );
    }
}

#[test]
fn the_side_rounding_changes_nothing_away_from_the_cut_edges() {
    // Bit for bit the sharp field wherever the profile's distance and the
    // wedge's differ by the radius or more — on the turned surface a radius
    // from a cut face, on a cut face a radius from its rim, and everything
    // behind either — except where the rounded path measures the wedge
    // exactly and the sharp field does not: under half a turn beyond the
    // corner of the wedge moved in for its axis fillet (the distance to the
    // rounded edge, where the sharp field has the nearer plane's), and past
    // half a turn behind the notch (the distance to the axis, where the
    // sharp field has a plane's extension's). That leaves a third of space
    // for a sliver, whose far side is all beyond its corner, and for a turn
    // just short of full, most of which is behind its notch.
    let mut rng = Lcg(0x51DE_0002);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        let reach = 1.3 * hi[0];
        let (low, high) = (lo[1] - 0.3 * reach, hi[1] + 0.3 * reach);
        for degrees in SWEEPS {
            let angle = degrees.to_radians();
            let side = 0.1;
            let (mut same, mut all) = (0, 0);
            for _ in 0..1500 {
                let q = [range(-reach, reach), range(-reach, reach), range(low, high)];
                let d2d = sd_curve_faces_2d([q[0].hypot(q[1]), q[2]], &rows);
                let (start, end) = (-q[1], -q[0] * angle.sin() + q[1] * angle.cos());
                let reflex = angle > std::f64::consts::PI;
                let wedge = if reflex {
                    start.min(end)
                } else {
                    start.max(end)
                };
                let beyond_the_corner = !reflex && {
                    let (sin, cos) = (0.5 * angle).sin_cos();
                    let x = q[0] * cos + q[1] * sin - side / sin.max(cos);
                    let y = (q[1] * cos - q[0] * sin).abs();
                    x * cos + y * sin < 0.0
                };
                all += 1;
                if (d2d - wedge).abs() >= side && !beyond_the_corner && !behind_the_notch(q, angle)
                {
                    same += 1;
                    assert_eq!(
                        sd_curve_revolve(q, angle, side, 0.0, &rows).to_bits(),
                        sd_curve_revolve(q, angle, 0.0, 0.0, &rows).to_bits(),
                        "{name}, {degrees} deg: the field moved at {q:?}"
                    );
                }
            }
            let least = all / 4;
            assert!(
                same > least,
                "{name}, {degrees} deg: only {same} of {all} points are away from the edges"
            );
        }
    }
}

#[test]
fn the_side_rounding_rounds_a_cut_faces_rim_by_its_radius() {
    // A wide can cut open: its top meets a cut face square everywhere, so
    // that rim's fillet is the quarter circle exactly; its wall meets it
    // square ON the face and curves away across the fillet (by 0.0005 for
    // a radius of 0.2 on a wall of radius 40), so that one is the circle
    // within 0.4 % of the radius.
    let (radius, half, side) = (40.0, 1.0, 0.2);
    let rows = wide(&can(radius, half));
    for degrees in [90.0_f64, 240.0] {
        let angle = degrees.to_radians();
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
        // Both cut faces: `face` is a face's azimuth, `into` the turn that
        // leads from it into the kept side.
        for (face, into) in [(0.0, 1.0), (angle, -1.0)] {
            let (sin, cos) = face.sin_cos();
            // `along` the face from the axis, `across` it into the solid.
            let at = |along: f64, across: f64, z: f64| {
                [
                    along * cos - into * across * sin,
                    along * sin + into * across * cos,
                    z,
                ]
            };
            // The top rim, at mid radius: rays from the fillet's centre out
            // to the corner side, in the plane across the edge.
            for k in 0..=18 {
                let turn = std::f64::consts::FRAC_PI_2 * f64::from(k) / 18.0;
                let dir = (-turn.cos(), turn.sin());
                let from = at(0.5 * radius, side, half - side);
                let towards = at(0.0, dir.0, dir.1);
                let hit = side * 2.5
                    - first_inside(
                        &sd,
                        [
                            from[0] + 2.5 * side * towards[0],
                            from[1] + 2.5 * side * towards[1],
                            from[2] + 2.5 * side * towards[2],
                        ],
                        [-towards[0], -towards[1], -towards[2]],
                        2.5 * side,
                    );
                assert!(
                    (hit - side).abs() < 1.0e-9,
                    "{degrees} deg, face at {face}: the top rim's fillet is {hit} from its \
                     centre at ray {k}"
                );
            }
            // The wall's rim, at mid height.
            for k in 0..=18 {
                let turn = std::f64::consts::FRAC_PI_2 * f64::from(k) / 18.0;
                let dir = (turn.cos(), -turn.sin());
                let centre = (radius - side, side);
                let start = at(
                    centre.0 + 2.5 * side * dir.0,
                    centre.1 + 2.5 * side * dir.1,
                    0.0,
                );
                let back = at(-dir.0, -dir.1, 0.0);
                let hit = 2.5 * side - first_inside(&sd, start, back, 2.5 * side);
                assert!(
                    (hit - side).abs() < 0.004 * side,
                    "{degrees} deg, face at {face}: the wall rim's fillet is {hit} from its \
                     centre at ray {k}"
                );
            }
            // A radius from the rim the face is the flat plane again, and a
            // radius from the face the wall is the wall.
            assert!(sd(at(radius - 1.01 * side, 0.0, 0.0)).abs() < 1.0e-12);
            assert!(sd(at(radius - 0.5 * side, 0.0, 0.0)) > 0.01 * side);
            let wall = at(radius, 1.01 * side, 0.0);
            let scale = radius / wall[0].hypot(wall[1]);
            assert!(sd([wall[0] * scale, wall[1] * scale, 0.0]).abs() < 1.0e-12);
        }
    }
}

#[test]
fn the_axis_edge_is_rounded_under_half_a_turn_and_past_it_only_by_a_notch_rounding() {
    // Under half a turn the two cut faces bound a convex wedge and the edge
    // they share on the axis is rounded: by the radius from a right angle
    // up, and by radius x tan(half the angle) below it, so the fillet ends
    // a radius from the axis along each face at most — and nearer as the
    // angle opens, until at half a turn, where the faces are one plane,
    // nothing is left of it.
    let (side, z) = (0.2, 0.1);
    let rows = wide(&can(1.0, 1.0));
    for degrees in [20.0_f64, 60.0, 90.0, 120.0, 150.0, 178.0] {
        let angle = degrees.to_radians();
        let half = 0.5 * angle;
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
        let radius = side * half.tan().min(1.0);
        let centre = radius / half.sin();
        let reach = radius / half.tan();
        assert!(reach <= side + 1.0e-12 && (degrees > 90.0 || (reach - side).abs() < 1.0e-12));
        // The fillet: a circle about the point `centre` out on the bisector.
        let bisector = [half.cos(), half.sin()];
        let begins = first_inside(&sd, [0.0, 0.0, z], [bisector[0], bisector[1], 0.0], 0.9);
        assert!(
            (begins - (centre - radius)).abs() < 1.0e-9,
            "{degrees} deg: the solid begins {begins} out on the bisector, not {}",
            centre - radius
        );
        for k in -8..=8 {
            // Rays from the centre towards the axis, within the fillet's span.
            let turn = std::f64::consts::PI
                + half
                + (std::f64::consts::FRAC_PI_2 - half) * f64::from(k) / 9.0;
            let dir = [turn.cos(), turn.sin(), 0.0];
            let from = [
                centre * bisector[0] + 3.0 * radius * dir[0],
                centre * bisector[1] + 3.0 * radius * dir[1],
                z,
            ];
            let hit = 3.0 * radius - first_inside(&sd, from, [-dir[0], -dir[1], 0.0], 3.0 * radius);
            assert!(
                (hit - radius).abs() < 1.0e-9,
                "{degrees} deg: the axis fillet is {hit} from its centre at ray {k}, not {radius}"
            );
        }
        // Along the start face: outside the solid up to the fillet's end,
        // the flat face from there.
        assert!(sd([0.98 * reach, 0.0, z]) > 0.0, "{degrees} deg");
        assert_eq!(sd([1.02 * reach, 0.0, z]), 0.0, "{degrees} deg");
        // The axis itself is outside by what the fillet took.
        assert!((sd([0.0, 0.0, z]) - (centre - radius)).abs() < 1.0e-12);
    }
    // Under half a turn a notch rounding is not read: there is no notch.
    for degrees in [20.0_f64, 90.0, 178.0] {
        let angle = degrees.to_radians();
        for q in [
            [0.05, 0.02, z],
            [0.0, 0.0, z],
            [0.3, 0.3, 0.95],
            [-0.1, 0.0, z],
        ] {
            assert_eq!(
                sd_curve_revolve(q, angle, side, 0.7, &rows).to_bits(),
                sd_curve_revolve(q, angle, side, 0.0, &rows).to_bits(),
                "{degrees} deg at {q:?}"
            );
        }
    }
    // Past half a turn the faces meet in a notch, and with no notch rounding
    // (the side rounding alone) that stays the sharp edge it was: the axis
    // is on the surface.
    for degrees in [181.0_f64, 240.0, 330.0] {
        let angle = degrees.to_radians();
        assert_eq!(
            sd_curve_revolve([0.0, 0.0, z], angle, side, 0.0, &rows),
            0.0
        );
        // A hair into the kept side of the notch: inside, by that hair.
        let inside = [
            1.0e-4 * (0.5 * angle).cos(),
            1.0e-4 * (0.5 * angle).sin(),
            z,
        ];
        let d = sd_curve_revolve(inside, angle, side, 0.0, &rows);
        assert!(d < 0.0 && d > -1.01e-4, "{degrees} deg: {d}");
    }
}

#[test]
fn without_a_notch_rounding_the_notch_ends_in_a_hollow_of_the_roundings_radius() {
    // (The side rounding alone — what a profile off the axis is handed. A
    // solid's notch is filleted and ends otherwise:
    // `the_notch_fillet_meets_a_lid_in_a_flare`.)
    //
    // Where the notch meets a lid the two rims' fillets run into each other
    // round the back of it: a ball of the radius rolled along one rim, round
    // the notch's end and back along the other leaves a hollow about the
    // axis, as deep and as wide as the radius (a horn torus). Beyond it,
    // behind the notch, the lid is the flat lid — at 240 degrees, and at 350
    // too, where `min` of the two cut planes would have hollowed the lid out
    // to nearly four radii.
    let rows = wide(&can(1.0, 1.0));
    for (degrees, side) in [(240.0_f64, 0.2), (300.0, 0.1), (350.0, 0.2)] {
        let angle = degrees.to_radians();
        let radius = side * ((360.0 - degrees) / 30.0).min(1.0);
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
        let (sin, cos) = (0.5 * angle).sin_cos();
        for share in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 3.0] {
            // Down onto the lid, `share` radii out along the kept side's
            // bisector.
            let out = share * radius;
            let lid = 2.0 - first_inside(&sd, [out * cos, out * sin, 2.0], [0.0, 0.0, -1.0], 2.0);
            let want = if share < 1.0 {
                1.0 - radius + (radius * radius - (radius - out).powi(2)).sqrt()
            } else {
                1.0
            };
            assert!(
                (lid - want).abs() < 1.0e-7,
                "{degrees} deg: {share} radii behind the notch the lid is at {lid}, not {want}"
            );
        }
        // Mid height the notch itself is the sharp edge on the axis.
        assert_eq!(sd([0.0, 0.0, 0.0]), 0.0, "{degrees} deg");
    }
}

#[test]
fn the_rounded_field_is_continuous_through_half_a_turn() {
    // Either side of half a turn the two faces are all but one plane: the
    // axis fillet has run out on the one side, the notch has not opened on
    // the other — and its fillet, with a notch rounding, has not begun. The
    // field differs by what the end face moved, no more.
    let side = 0.2;
    let mut rng = Lcg(0x51DE_0003);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        let reach = 1.3 * hi[0];
        for eps in [1.0e-3, 1.0e-5, 1.0e-7] {
            for _ in 0..2000 {
                let q = [
                    range(-reach, reach),
                    range(-reach, reach),
                    range(lo[1] - 0.2, hi[1] + 0.2),
                ];
                for notch in [0.0, side] {
                    let under = sd_curve_revolve(q, std::f64::consts::PI - eps, side, notch, &rows);
                    let over = sd_curve_revolve(q, std::f64::consts::PI + eps, side, notch, &rows);
                    let moved = 2.0 * eps * (q[0].hypot(q[1]) + side);
                    assert!(
                        (under - over).abs() <= 1.05 * moved + 1.0e-12,
                        "{name}, notch rounding {notch}: {under} under half a turn by {eps}, \
                         {over} over it, at {q:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_side_rounding_is_gone_by_a_full_turn() {
    // Short of a full turn the cut is a slot. Its two rims keep the whole
    // radius while the slot is 30 degrees wide or wider; from there the
    // radius shrinks with the slot's angle, so that a slot a hair wide has a
    // hair of rounding and nothing is left to vanish when the angle reaches
    // the full turn (where the kernel drops the cut altogether).
    let side = 0.2;
    let fade = eas3l_sdf::primitives::REVOLVE_SIDE_FADE;
    assert!((fade - 30.0_f64.to_radians()).abs() < 1.0e-12);
    let rows = wide(&can(1.0, 1.0));
    let mut rng = Lcg(0x51DE_0004);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    // (The kernel calls 6.2831 a full turn: 8.5e-5 short of tau.)
    for left in [1.2, fade, 0.3, 0.1, 0.01, 1.0e-3, 1.0e-4] {
        let angle = std::f64::consts::TAU - left;
        let radius = side * (left / fade).min(1.0);
        // The most the rounding takes off the field's value, anywhere.
        let mut most = 0.0_f64;
        for _ in 0..4000 {
            let q = [range(-1.3, 1.3), range(-1.3, 1.3), range(-1.3, 1.3)];
            let taken = sd_curve_revolve(q, angle, side, 0.0, &rows) - sharp_exact(q, angle, &rows);
            assert!(
                (0.0..=ROUND_TAKES * radius + 1.0e-12).contains(&taken),
                "{left} short of a full turn: {taken} taken at {q:?}"
            );
            most = most.max(taken);
        }
        // And that much IS taken on the start face's rim: half a radius up
        // the top face from the corner, as far off the cut face.
        for k in 1..=40 {
            let t = radius * f64::from(k) / 40.0;
            let q = [0.5, t, 1.0 - t];
            most = most
                .max(sd_curve_revolve(q, angle, side, 0.0, &rows) - sharp_exact(q, angle, &rows));
        }
        assert!(
            most >= 0.999 * ROUND_TAKES * radius,
            "{left} short of a full turn: at most {most} taken, a radius of {radius} takes {}",
            ROUND_TAKES * radius
        );
        // The top rim's fillet ends `radius` from the corner on both faces.
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
        assert!(sd([0.5, 0.0, 1.0 - 0.9 * radius]) > 0.0 || radius < 1.0e-5);
        assert_eq!(sd([0.5, 0.0, 1.0 - 1.1 * radius]), 0.0);
    }
    // At the full turn itself the rounding is nothing at all.
    for q in [[0.5, 0.01, 0.99], [1.0, 0.0, 0.0], [0.3, -0.2, 0.5]] {
        assert_eq!(
            sd_curve_revolve(q, std::f64::consts::TAU, side, 0.0, &rows).to_bits(),
            sd_curve_revolve(q, std::f64::consts::TAU, 0.0, 0.0, &rows).to_bits()
        );
    }
}

#[test]
fn the_side_rounding_is_held_to_the_largest_ball_that_fits() {
    // The ball, where it can be worked out. A can of radius 1 and height 2:
    // past half a turn the ball sits between the wall and the notch, 0.5;
    // in a quarter of it between the wall and the two faces, 1 / (1 +
    // sqrt 2); in a ten degree slice 1 / (1 + 1 / sin 5 deg). A disc 0.1
    // thick: half its thickness. The grid finds each within a percent, and
    // never more than there is.
    let can_rows = wide(&can(1.0, 1.0));
    let slice = |degrees: f64| {
        let sin = (0.5 * degrees.to_radians()).sin();
        sin / (1.0 + sin)
    };
    for (rows, degrees, ball) in [
        (&can_rows, 240.0_f64, 0.5),
        (&can_rows, 181.0, 0.5),
        (&can_rows, 90.0, slice(90.0)),
        (&can_rows, 30.0, slice(30.0)),
        (&can_rows, 10.0, slice(10.0)),
        (&wide(&can(2.0, 0.05)), 240.0, 0.05),
        (&wide(&can(2.0, 0.05)), 20.0, 0.05),
    ] {
        let fit = revolve_side_fit(rows, degrees.to_radians());
        assert!(
            fit <= ball + 1.0e-9 && fit > 0.99 * ball,
            "{degrees} deg: the ball that fits is {ball}, found {fit}"
        );
    }
    // Every profile, against the deepest of 40 000 points of the slice's
    // own sharp solid (the exact one: `sharp_exact`).
    let mut rng = Lcg(0x51DE_0005);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        for degrees in [12.0_f64, 60.0, 150.0, 200.0, 300.0] {
            let angle = degrees.to_radians();
            let pts: Vec<[f64; 3]> = (0..40_000)
                .map(|_| {
                    let (r, turn) = (hi[0] * range(0.0, 1.0).sqrt(), range(0.0, angle));
                    [r * turn.cos(), r * turn.sin(), range(lo[1], hi[1])]
                })
                .collect();
            let deepest = pts
                .iter()
                .map(|q| -sharp_exact(*q, angle, &rows))
                .fold(0.0, f64::max);
            let fit = revolve_side_fit(&rows, angle);
            assert!(
                fit > 0.9 * deepest && fit < 1.05 * deepest + 1.0e-3 * hi[0],
                "{name}, {degrees} deg: the ball that fits is {fit}, the deepest point {deepest}"
            );
            // Held, the largest setting leaves the solid standing (six tenths
            // of it at the least, on these); unheld it leaves nothing.
            let held = revolve_side_rounding(50.0, angle, &rows);
            assert_eq!(held.to_bits(), fit.to_bits());
            let inside = |side: f64, notch: f64| {
                pts.iter()
                    .filter(|q| sd_curve_revolve(**q, angle, side, notch, &rows) < 0.0)
                    .count()
            };
            let (sharp, kept, unheld) = (inside(0.0, 0.0), inside(held, 0.0), inside(50.0, 0.0));
            assert!(
                sharp > 2000 && 2 * kept > sharp,
                "{name}, {degrees} deg: {kept} of {sharp} points left under the largest rounding"
            );
            assert_eq!(unheld, 0, "{name}, {degrees} deg");
            // With the notch rounding that goes with it, no less is left.
            let notch = revolve_notch_rounding(held, angle, &rows);
            assert!(inside(held, notch) >= kept, "{name}, {degrees} deg");
            // A rounding that fits is handed on as it is.
            let small = 0.5 * fit;
            assert_eq!(
                revolve_side_rounding(small, angle, &rows).to_bits(),
                small.to_bits()
            );
        }
        // No cut, nothing to hold, nothing looked for: a full turn, no sweep.
        for angle in [
            std::f64::consts::TAU,
            std::f64::consts::TAU - 8.0e-5,
            5.0e-4,
        ] {
            assert_eq!(revolve_side_rounding(50.0, angle, &rows), 50.0, "{name}");
        }
        assert_eq!(revolve_side_rounding(0.0, 2.0, &rows), 0.0);
        assert_eq!(revolve_side_rounding(-1.0, 2.0, &rows), 0.0);
    }
    assert_eq!(revolve_side_fit(&[], 2.0), 0.0);
}

#[test]
fn what_is_thinner_than_the_side_rounding_ends_in_a_ridge() {
    // (The kernel on its own, handed a rounding the builder would have held
    // to the ball that fits: 0.08 for the slice, 0.05 for the disc.)
    let side = 0.2;
    // A slice of ten degrees: at the wall it is 0.17 thick, less than one
    // radius, let alone two. The two rims' fillets meet on the slice's mid
    // plane; the wall pulls back there, by a fifth of the radius, and the
    // slice is still a slice.
    let rows = wide(&can(1.0, 1.0));
    let angle = 10.0_f64.to_radians();
    let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
    let (sin, cos) = (0.5 * angle).sin_cos();
    let ends = 2.0 - first_inside(&sd, [2.0 * cos, 2.0 * sin, 0.0], [-cos, -sin, 0.0], 2.0);
    assert!(
        ends < 1.0 - 0.15 * side && ends > 1.0 - 0.25 * side,
        "the slice ends {ends} out on its mid plane"
    );
    assert!(sd([0.6 * cos, 0.6 * sin, 0.0]) < -0.04);
    // A ridge: either side of the mid plane the wall leans the other way.
    let grad_across = |q: [f64; 3]| {
        let e = 1.0e-6;
        (sd([q[0] - e * sin, q[1] + e * cos, q[2]]) - sd([q[0] + e * sin, q[1] - e * cos, q[2]]))
            / (2.0 * e)
    };
    let off = 1.0e-3;
    let on_ridge = [ends * cos, ends * sin, 0.0];
    let left = grad_across([on_ridge[0] - off * sin, on_ridge[1] + off * cos, 0.0]);
    let right = grad_across([on_ridge[0] + off * sin, on_ridge[1] - off * cos, 0.0]);
    assert!(
        left > 0.2 && right < -0.2,
        "the wall's normal either side of the mid plane leans {left} and {right} across it"
    );

    // A disc 0.1 thick, a quarter of the radius, cut open: away from the cut
    // it is the disc; at the cut its two faces' fillets meet at mid
    // thickness and the cut face pulls back by a third of the radius there.
    let disc = can(2.0, 0.05);
    let rows = wide(&disc);
    let angle = 240.0_f64.to_radians();
    let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, 0.0, &rows);
    let back = first_inside(&sd, [1.0, -0.2, 0.0], [0.0, 1.0, 0.0], 0.6) - 0.2;
    assert!(
        back > 0.25 * side && back < 0.45 * side,
        "the disc's cut face pulled back {back} at mid thickness"
    );
    for q in [[1.0, 0.31, 0.02], [-1.2, 0.4, -0.03], [0.5, 1.0, 0.049]] {
        assert_eq!(
            sd(q).to_bits(),
            sd_curve_revolve(q, angle, 0.0, 0.0, &rows).to_bits(),
            "the disc away from its cut, at {q:?}"
        );
    }
}

// --- The notch rounding: the kernel's fillet of the notch past half a turn ----

/// The notch fillet of a turn of `angle` under the notch rounding `notch`:
/// the radius the rounding is held to (it fades over the last 30 degrees),
/// the fillet circle's radius, how far out on the SLOT's bisector that
/// circle's centre sits, and how far along either face the fillet ends.
fn notch_fillet(angle: f64, notch: f64) -> (f64, f64, f64, f64) {
    let left = (std::f64::consts::TAU - angle) / eas3l_sdf::primitives::REVOLVE_SIDE_FADE;
    let held = notch * left.min(1.0);
    let half = std::f64::consts::PI - 0.5 * angle;
    let radius = held * half.tan().min(1.0);
    (held, radius, radius / half.sin(), radius / half.tan())
}

/// The unit vector `turn` round from the bisector of the slot a turn of
/// `angle` leaves (the slot is what the cut takes away).
fn from_slot(angle: f64, turn: f64) -> [f64; 2] {
    let (sin, cos) = (0.5 * angle + std::f64::consts::PI + turn).sin_cos();
    [cos, sin]
}

/// Whether `q` is behind the corner of the slot moved in for its fillet:
/// where the fillet's own circles are the distance (see `notch_fillet`).
fn behind_the_fillet(q: [f64; 3], angle: f64, notch: f64, margin: f64) -> bool {
    let (_, _, centre, _) = notch_fillet(angle, notch);
    let (sin, cos) = (0.5 * angle).sin_cos();
    let half = std::f64::consts::PI - 0.5 * angle;
    let along = q[0] * cos + q[1] * sin + centre;
    let across = (q[1] * cos - q[0] * sin).abs();
    -along * half.cos() + across * half.sin() < margin
}

#[test]
fn past_half_a_turn_a_notch_rounding_fillets_the_notch() {
    // What the cut takes away past half a turn is a convex slot with its
    // corner on the axis; the solid's notch filleted is that corner rounded.
    // The fillet is a circle tangent to both faces, about a point out on the
    // slot's bisector: of the rounding's radius while the slot is a right
    // angle or wider (a turn up to 270 degrees), where it ends LESS than the
    // rounding along a face — nothing at half a turn, where the faces are
    // one plane — and of radius x tan(half the slot) below, where it ends
    // the rounding from the axis exactly. Over the last 30 degrees the
    // rounding itself runs out.
    let (side, z) = (0.2, 0.1);
    let rows = wide(&can(1.0, 1.0));
    for degrees in [181.0_f64, 200.0, 240.0, 270.0, 300.0, 330.0, 345.0, 359.0] {
        let angle = degrees.to_radians();
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, side, &rows);
        let (held, radius, centre, reach) = notch_fillet(angle, side);
        assert!((held - side * ((360.0 - degrees) / 30.0).min(1.0)).abs() < 1.0e-12);
        assert!(
            reach <= held + 1.0e-12 && (degrees < 270.0 || (reach - held).abs() < 1.0e-12),
            "{degrees} deg: the fillet ends {reach} along a face"
        );
        let half = std::f64::consts::PI - 0.5 * angle;
        let slot = from_slot(angle, 0.0);
        let middle = [centre * slot[0], centre * slot[1], z];
        // The circle: rays from its centre back towards the axis, across the
        // whole of its arc.
        for k in -8..=8 {
            let dir = from_slot(
                angle,
                std::f64::consts::PI + (std::f64::consts::FRAC_PI_2 - half) * f64::from(k) / 9.0,
            );
            let hit = first_inside(&sd, middle, [dir[0], dir[1], 0.0], 2.0 * radius);
            assert!(
                (hit - radius).abs() < 1.0e-9,
                "{degrees} deg: the notch fillet is {hit} from its centre at ray {k}, not {radius}"
            );
        }
        // The axis is inside the solid now, by what the fillet filled in,
        // and behind it the distance is to the fillet.
        assert!(
            (sd([0.0, 0.0, z]) - (radius - centre)).abs() < 1.0e-12,
            "{degrees} deg"
        );
        let behind = [-0.25 * slot[0], -0.25 * slot[1], z];
        assert!(
            (sd(behind) - (radius - centre - 0.25)).abs() < 1.0e-12,
            "{degrees} deg"
        );
        // Along the start face: solid up to the fillet's end, the flat face
        // from there (and so along the end face).
        for face in [0.0, angle] {
            let (sin, cos) = face.sin_cos();
            assert!(
                sd([0.98 * reach * cos, 0.98 * reach * sin, z]) < 0.0,
                "{degrees} deg"
            );
            assert!(
                sd([1.02 * reach * cos, 1.02 * reach * sin, z]).abs() < 1.0e-15,
                "{degrees} deg"
            );
        }
        // Where the circle runs into a face there is no crease: the field's
        // slope is the same either side of the last of the fillet's rays.
        let slope = |q: [f64; 3]| {
            let e = 1.0e-6 * held;
            [
                (sd([q[0] + e, q[1], q[2]]) - sd([q[0] - e, q[1], q[2]])) / (2.0 * e),
                (sd([q[0], q[1] + e, q[2]]) - sd([q[0], q[1] - e, q[2]])) / (2.0 * e),
            ]
        };
        for sign in [-1.0, 1.0] {
            let turn = std::f64::consts::PI + sign * (std::f64::consts::FRAC_PI_2 - half);
            let (dir, off) = (
                from_slot(angle, turn),
                from_slot(angle, turn + std::f64::consts::FRAC_PI_2),
            );
            let out = radius + 0.5 * held;
            let at = |across: f64| {
                [
                    middle[0] + out * dir[0] + across * off[0],
                    middle[1] + out * dir[1] + across * off[1],
                    z,
                ]
            };
            let (one, other) = (slope(at(-1.0e-4 * held)), slope(at(1.0e-4 * held)));
            assert!(
                (one[0] - other[0]).hypot(one[1] - other[1]) < 2.0e-3,
                "{degrees} deg: the slope turns from {one:?} to {other:?} where the fillet ends"
            );
            assert!((one[0].hypot(one[1]) - 1.0).abs() < 1.0e-4, "{degrees} deg");
        }
    }
    // At a full turn there is no cut and no notch: the rounding is not read.
    for q in [[0.0, 0.0, z], [0.05, -0.02, z], [0.3, 0.3, 0.95]] {
        assert_eq!(
            sd_curve_revolve(q, std::f64::consts::TAU, side, side, &rows).to_bits(),
            sd_curve_revolve(q, std::f64::consts::TAU, 0.0, 0.0, &rows).to_bits()
        );
        // And with no side rounding it is not read at any turn.
        assert_eq!(
            sd_curve_revolve(q, 4.0, 0.0, side, &rows).to_bits(),
            sd_curve_revolve(q, 4.0, 0.0, 0.0, &rows).to_bits()
        );
    }
}

#[test]
fn the_notch_fillet_meets_a_lid_in_a_flare() {
    // Where the filleted notch meets a lid the lid's rim runs round the
    // fillet as it runs along either face: across it the lid comes down in
    // the rims' quarter circle, from the flat lid a radius out from the
    // fillet to the fillet itself, the same on every ray from the fillet's
    // centre. Nothing dips below that, and nothing comes to a point: the
    // hollow about the axis the two rims' fillets left where they ran into
    // each other is gone.
    let rows = wide(&can(1.0, 1.0));
    for (degrees, side) in [(200.0_f64, 0.2), (240.0, 0.2), (300.0, 0.1), (350.0, 0.2)] {
        let angle = degrees.to_radians();
        let (held, radius, centre, _) = notch_fillet(angle, side);
        let sd = |q: [f64; 3]| sd_curve_revolve(q, angle, side, side, &rows);
        let half = std::f64::consts::PI - 0.5 * angle;
        let slot = from_slot(angle, 0.0);
        for share in [-0.8, -0.4, 0.0, 0.4, 0.8] {
            let dir = from_slot(
                angle,
                std::f64::consts::PI + share * (std::f64::consts::FRAC_PI_2 - half),
            );
            let mut below = 1.0 - held;
            for out in [0.05, 0.25, 0.5, 0.75, 1.0, 1.5] {
                // Down onto the lid, `out` radii off the fillet.
                let from = radius + out * held;
                let top = [
                    centre * slot[0] + from * dir[0],
                    centre * slot[1] + from * dir[1],
                    2.0,
                ];
                let lid = 2.0 - first_inside(&sd, top, [0.0, 0.0, -1.0], 2.0);
                let want = if out < 1.0 {
                    1.0 - held + (held * held - (held - out * held).powi(2)).sqrt()
                } else {
                    1.0
                };
                assert!(
                    (lid - want).abs() < 1.0e-7,
                    "{degrees} deg, ray {share}: {out} radii off the fillet the lid is at {lid}, \
                     not {want}"
                );
                assert!(lid >= below, "{degrees} deg, ray {share}: the lid dips");
                below = lid;
            }
        }
        // The axis, which the notch's edge ran down, is inside: mid height
        // by what the fillet filled in.
        assert!((sd([0.0, 0.0, 0.0]) - (radius - centre)).abs() < 1.0e-12);
    }
}

#[test]
fn a_notch_rounding_adds_inside_the_notch_and_nowhere_else() {
    // The fillet ADDS material, so "the rounding only takes away" is not
    // its rule. What holds instead, for every profile, sweep and radius:
    //
    // * the field is never below the FULL turn's (the profile's own
    //   distance), so the solid never leaves the full turn's solid — and
    //   the box stored for the shape, with every bound taken from it, is the
    //   full turn's whatever the sweep;
    // * against the side rounding alone it only adds (the field is never
    //   above), by no more than the rounding's held radius anywhere, and
    //   bit for bit nothing but behind the corner of the slot moved in for
    //   the fillet;
    // * a point it brings into the solid that the SHARP solid does not hold
    //   is inside the notch, no further from the axis than the fillet
    //   reaches along a face — the rounding's radius at most.
    let mut rng = Lcg(0x51DE_0006);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    let (mut added, mut moved) = (0, 0);
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        let reach = 1.3 * hi[0];
        let (low, high) = (lo[1] - 0.3 * reach, hi[1] + 0.3 * reach);
        for degrees in SWEEPS {
            let angle = degrees.to_radians();
            if angle <= std::f64::consts::PI {
                continue;
            }
            for side in [0.03, 0.2, 0.7] {
                let (held, _, _, ends) = notch_fillet(angle, side);
                for k in 0..600 {
                    let across = if k % 3 == 0 { 2.0 * side } else { reach };
                    let q = [
                        range(-across, across),
                        range(-across, across),
                        range(low, high),
                    ];
                    let r = q[0].hypot(q[1]);
                    let full = sd_curve_faces_2d([r, q[2]], &rows);
                    let alone = sd_curve_revolve(q, angle, side, 0.0, &rows);
                    let with = sd_curve_revolve(q, angle, side, side, &rows);
                    assert!(
                        with >= full - 1.0e-12,
                        "{name}, {degrees} deg, rounding {side}: {with} at {q:?}, under the \
                         full turn's {full}"
                    );
                    assert!(
                        with <= alone + 1.0e-12 && alone - with <= held + 1.0e-12,
                        "{name}, {degrees} deg, rounding {side}: {with} with the fillet, {alone} \
                         without, at {q:?}"
                    );
                    if !behind_the_fillet(q, angle, side, 1.0e-9) {
                        assert_eq!(
                            with.to_bits(),
                            alone.to_bits(),
                            "{name}, {degrees} deg, rounding {side}: the field moved at {q:?}"
                        );
                    } else if with != alone {
                        moved += 1;
                    }
                    let sharp = sd_curve_revolve(q, angle, 0.0, 0.0, &rows);
                    if with <= 0.0 && sharp > 0.0 {
                        added += 1;
                        assert!(
                            r <= ends * (1.0 + 1.0e-9) && full <= 0.0,
                            "{name}, {degrees} deg, rounding {side}: {q:?} is new to the solid, \
                             {r} from the axis; the fillet ends {ends} along a face"
                        );
                    }
                }
            }
        }
    }
    // (The walk does see the fillet: points it added, and points it moved.)
    assert!(added > 50 && moved > 5_000, "{added} added, {moved} moved");
}

#[test]
fn the_notch_fillet_is_gone_by_a_full_turn() {
    // Short of a full turn the slot is narrow, and the fillet is the round
    // end of it: no wider than the slot is at the rounding's reach, and the
    // reach itself shrinks with the slot's angle over the last 30 degrees.
    // So what the fillet does to the field — never more than the held
    // radius — runs out before the angle reaches the full turn, where the
    // kernel drops the cut altogether.
    let side = 0.2;
    let fade = eas3l_sdf::primitives::REVOLVE_SIDE_FADE;
    let rows = wide(&can(1.0, 1.0));
    let mut rng = Lcg(0x51DE_0007);
    let mut range = |lo: f64, hi: f64| lo + (hi - lo) * rng.next();
    // (The kernel calls 6.2831 a full turn: 8.5e-5 short of tau.)
    for left in [1.2, fade, 0.3, 0.1, 0.01, 1.0e-3, 1.0e-4] {
        let angle = std::f64::consts::TAU - left;
        let (held, radius, centre, ends) = notch_fillet(angle, side);
        assert!((held - side * (left / fade).min(1.0)).abs() < 1.0e-15);
        // The slot's round end is as wide as the slot is there.
        assert!(radius <= ends * (0.5 * left).tan() + 1.0e-15);
        let mut most = 0.0_f64;
        for k in 0..4000 {
            let across = if k % 2 == 0 { 2.0 * held } else { 1.3 };
            let q = [
                range(-across, across),
                range(-across, across),
                range(-1.3, 1.3),
            ];
            let filled = sd_curve_revolve(q, angle, side, 0.0, &rows)
                - sd_curve_revolve(q, angle, side, side, &rows);
            assert!(
                (-1.0e-12..=held + 1.0e-12).contains(&filled),
                "{left} short of a full turn: the fillet moved the field by {filled} at {q:?}"
            );
            most = most.max(filled);
        }
        // The most is on the axis: what the fillet filled in there.
        let on_axis = sd_curve_revolve([0.0, 0.0, 0.0], angle, side, 0.0, &rows)
            - sd_curve_revolve([0.0, 0.0, 0.0], angle, side, side, &rows);
        assert!((on_axis - (centre - radius)).abs() < 1.0e-12);
        assert!(most <= on_axis + 1.0e-12 && on_axis > 0.4 * held);
    }
}

#[test]
fn only_a_solid_is_given_a_notch_rounding() {
    // The notch is an edge of a solid: of a profile that holds a stretch of
    // its axis. A profile that stays off the axis — a bore down its middle,
    // or a ring — has its two cut faces end at the bore and no edge on the
    // axis, and the builder hands its kernel no notch rounding, whatever
    // the side rounding is. Told apart here by the profile's own points (a
    // point-in-polygon test a hair off the axis), not by the rows.
    let mut solids = 0;
    for (name, p) in all_profiles() {
        let rows = wide(&p);
        let (lo, hi) = bbox(&p.segments);
        let mut polygon = sampled(&p.segments, 200);
        polygon.push(p.segments[p.segments.len() - 1][3]);
        let size = hi[0].max(hi[1] - lo[1]);
        let holds = (0..64).any(|k| {
            let y = lo[1] + (f64::from(k) + 0.5) * (hi[1] - lo[1]) / 64.0;
            inside([1.0e-6 * size, y], &polygon)
        });
        assert_eq!(revolve_holds_axis(&rows), holds, "{name}");
        if !p.cyclic {
            assert_eq!(holds, ends_on_axis(&p), "{name}");
        }
        solids += usize::from(holds);
        for (angle, cut) in [
            (1.0, false),
            (std::f64::consts::PI - 1.0e-3, false),
            (std::f64::consts::PI, false),
            (std::f64::consts::PI + 1.0e-3, true),
            (4.0, true),
            (6.0, true),
            (std::f64::consts::TAU - 8.0e-5, false),
            (std::f64::consts::TAU, false),
        ] {
            let want = if holds && cut { 0.3 } else { 0.0 };
            assert_eq!(
                revolve_notch_rounding(0.3, angle, &rows),
                want,
                "{name} at {angle}"
            );
            assert_eq!(revolve_notch_rounding(0.0, angle, &rows), 0.0, "{name}");
            assert_eq!(revolve_notch_rounding(-1.0, angle, &rows), 0.0, "{name}");
        }
    }
    // (Both kinds are among the profiles.)
    assert!(
        solids >= 4 && solids + 2 <= all_profiles().len(),
        "{solids}"
    );
    assert!(!revolve_holds_axis(&[]));
    // More profiles off the axis: a funnel (a bore that widens), a hollow
    // vase (curved walls, a bore of 0.35), a loop that touches nothing. No
    // sweep and no rounding gives any of them a notch rounding.
    let funnel = straight(&[[0.2, -0.8], [0.9, -0.8], [1.1, 0.9], [0.55, 0.9]], false);
    let vase = Profile {
        cyclic: false,
        segments: vec![
            line([0.35, -1.0], [0.8, -1.0]),
            [[0.8, -1.0], [1.1, -0.6], [0.45, -0.1], [0.6, 0.4]],
            [[0.6, 0.4], [0.7, 0.75], [0.9, 0.9], [0.85, 1.0]],
            line([0.85, 1.0], [0.35, 1.0]),
        ],
    };
    let ring = straight(&[[0.3, -0.2], [0.7, -0.5], [0.9, 0.3], [0.5, 0.6]], true);
    for p in [funnel, vase, ring] {
        let rows = wide(&p);
        assert!(!revolve_holds_axis(&rows));
        for degrees in SWEEPS {
            for side in [0.03, 0.2, 0.7] {
                assert_eq!(
                    revolve_notch_rounding(side, degrees.to_radians(), &rows),
                    0.0
                );
            }
        }
    }
    // A bore however narrow is a bore: a tube whose inner wall is a
    // thousandth of its radius from the axis has no edge on it, and the
    // same tube with the wall ON the axis is a solid rod.
    let tube = |bore: f64| straight(&[[bore, -1.0], [1.0, -1.0], [1.0, 1.0], [bore, 1.0]], false);
    assert!(!revolve_holds_axis(&wide(&tube(1.0e-3))));
    assert!(revolve_holds_axis(&wide(&tube(0.0))));
}
