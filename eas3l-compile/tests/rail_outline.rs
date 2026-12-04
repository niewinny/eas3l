//! CURVE_RAIL — a free outline (`RailSection::is_outline`): one lobe and no
//! mirror, the section's line the closed outline itself, in section radii
//! (a Rectangle section, a Points section). Nothing of it is repeated or
//! folded: the kernels turn a sample by whole turns only, and walk the
//! outline's own edges. Pinned here, against an oracle that shares no code
//! with the builder:
//!
//! * the field of a rail with an outline section is the distance to that
//!   outline — convex, concave, off its centre, every corner rounded by the
//!   rounding with its profile, each arc a polygon fine enough to be the
//!   arc;
//! * the outline is taken counter-clockwise whichever way it is given, held
//!   inside the unit circle by its farthest point, and one of no area is the
//!   star; past `RAIL_OUTLINE_POINTS` points it is thinned, and says so;
//! * a section that is a lobe pattern is not one (a mirrored lobe, two
//!   unmirrored ones);
//! * what a Section draws from (`rail_section_joints`) and the display rings
//!   on the surface;
//! * a rail with an outline is as sound as any: one-Lipschitz, continuous.

mod rail_fixtures;

use eas3l_compile::curve::{
    self, rail_outline_distance, RailSection, JOINT_CORNER, JOINT_SMOOTH, RAIL_OUTLINE_POINTS,
};
use eas3l_sdf::primitives::sd_curve_rail;
use rail_fixtures::{
    band_points, decode_rows, flower, gear, s_curve, straight, straight_star, under_ceiling, Lcg,
    RailFixture,
};

/// The bar a section meets its outline with (`rail_field.rs`), the f32 rows'
/// rounding.
const NEAR_BAR: f64 = 2e-6;
/// The widest arc a corner is given, in section radii (the builder's
/// `ROUND_MAX`).
const WIDEST: f64 = 4.0;

const C: u8 = JOINT_CORNER;
const S: u8 = JOINT_SMOOTH;

/// A long straight rail of radius 1 along X whose section is the outline
/// `points`: at `x` near 0 the field is the section at `(z, -y)`.
fn outline_rail(points: &[[f64; 2]], round: f64, profile: u32) -> RailFixture {
    let mut fx = RailFixture::plain(
        "outline",
        vec![straight([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0])],
        false,
        1.0,
    );
    fx.line = points.to_vec();
    fx.sides = 1;
    fx.mirror = false;
    fx.inner = 0.0;
    fx.round = round;
    fx.profile = profile;
    fx
}

/// A rectangle whose corners are on the unit circle, `aspect` its height
/// over its width: counter-clockwise from its first quadrant's corner.
fn rectangle(aspect: f64) -> Vec<[f64; 2]> {
    let angle = aspect.atan();
    let (a, b) = (angle.cos(), angle.sin());
    vec![[a, b], [-a, b], [-a, -b], [a, -b]]
}

/// An L whose inside corner is the path's centre: the centre line runs
/// along the shape's edge.
fn ell() -> Vec<[f64; 2]> {
    vec![
        [-0.6, -0.6],
        [0.6, -0.6],
        [0.6, -0.1],
        [-0.1, -0.1],
        [-0.1, 0.6],
        [-0.6, 0.6],
    ]
}

/// A triangle off the centre: the path runs outside its section.
fn off_triangle() -> Vec<[f64; 2]> {
    vec![[0.3, 0.2], [0.9, 0.3], [0.5, 0.8]]
}

/// A star-shaped polygon of `n` points at random radii, counter-clockwise.
fn wobbly(n: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * (k as f64 + rng.range(-0.3, 0.3)) / n as f64;
            let r = rng.range(0.35, 1.0);
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

/// How far from the corner a profile's cut touches each edge, as a share of
/// the round fillet's setback (the Ngon's corners of those names).
fn reach(profile: u32) -> f64 {
    match profile {
        2 => 0.636_414_3,
        3 => 0.825_197_9,
        4 => 0.331_983_8,
        _ => 1.0,
    }
}

/// THE ORACLE: the closed outline `sharp` (counter-clockwise), every corner
/// filleted by `round` with `profile` and every smooth joint by the widest
/// Round arc its edges allow, as a polygon — each fillet worked out from its
/// corner's own angle (the centre on its bisector), its setback held to half
/// of each edge, the arc in chords that stray a twentieth of the bar from
/// it.
fn fine_outline(sharp: &[[f64; 2]], kinds: &[u8], round: f64, profile: u32) -> Vec<[f64; 2]> {
    let n = sharp.len();
    let mut out = Vec::new();
    for j in 0..n {
        let (before, at, after) = (sharp[(j + n - 1) % n], sharp[j], sharp[(j + 1) % n]);
        let (round, profile) = if kinds.get(j) == Some(&S) {
            (WIDEST, 0)
        } else {
            (round.min(WIDEST), profile)
        };
        let to = |q: [f64; 2]| {
            let (x, y) = (q[0] - at[0], q[1] - at[1]);
            let l = x.hypot(y);
            ([x / l, y / l], l)
        };
        let ((db, lb), (da, la)) = (to(before), to(after));
        let alpha = 0.5 * (db[0] * da[0] + db[1] * da[1]).clamp(-1.0, 1.0).acos();
        let turn = std::f64::consts::PI - 2.0 * alpha;
        if !(1e-3..=std::f64::consts::PI - 1e-3).contains(&turn) || round <= 0.0 {
            out.push(at);
            continue;
        }
        let setback = (round / alpha.tan()).min(0.5 * lb).min(0.5 * la) * reach(profile);
        let r = setback * alpha.tan();
        if r < 1e-5 {
            out.push(at);
            continue;
        }
        let a = [at[0] + db[0] * setback, at[1] + db[1] * setback];
        let b = [at[0] + da[0] * setback, at[1] + da[1] * setback];
        if profile == 1 {
            out.push(a);
            out.push(b);
            continue;
        }
        let bis = {
            let (x, y) = (db[0] + da[0], db[1] + da[1]);
            let l = x.hypot(y);
            [x / l, y / l]
        };
        let c = [
            at[0] + bis[0] * r / alpha.sin(),
            at[1] + bis[1] * r / alpha.sin(),
        ];
        let (a0, a1) = (
            (a[1] - c[1]).atan2(a[0] - c[0]),
            (b[1] - c[1]).atan2(b[0] - c[0]),
        );
        let mut sweep = a1 - a0;
        while sweep > std::f64::consts::PI {
            sweep -= std::f64::consts::TAU;
        }
        while sweep < -std::f64::consts::PI {
            sweep += std::f64::consts::TAU;
        }
        let step = 2.0 * (1.0 - 5e-8 / r.max(5e-8)).acos();
        let count = ((sweep.abs() / step).ceil() as usize).clamp(8, 20_000);
        for k in 0..=count {
            let t = a0 + sweep * k as f64 / count as f64;
            out.push([c[0] + r * t.cos(), c[1] + r * t.sin()]);
        }
    }
    out
}

/// `pts` counter-clockwise (twice the signed area positive).
fn counter_clockwise(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = pts.len();
    let area: f64 = (0..n)
        .map(|i| pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1])
        .sum();
    let mut out = pts.to_vec();
    if area < 0.0 {
        out.reverse();
    }
    out
}

/// The field at `(y, z)` across a long straight rail as the oracle has it:
/// the section's distance, handed over to the tube on the kernels' ramp —
/// or, for a section off its path, under their ceiling.
fn want_at(y: f64, z: f64, bound: f64, oracle: &[[f64; 2]]) -> f64 {
    let section = rail_outline_distance([z, -y], oracle);
    let (held, r) = (y.hypot(z) - bound, y.hypot(z));
    if rail_outline_distance([0.0, 0.0], oracle) > 0.0 {
        return under_ceiling(section, held, r, bound);
    }
    let from = 1.25 * bound;
    let x = ((r - from) / (2.0 * bound - from)).clamp(0.0, 1.0);
    let ramp = x * x * (3.0 - 2.0 * x);
    held.max(section + (held - section) * ramp)
}

fn shapes() -> Vec<(&'static str, Vec<[f64; 2]>)> {
    let mut out = vec![
        ("square", rectangle(1.0)),
        ("bar", rectangle(0.2)),
        ("plank", rectangle(4.0)),
        ("ell", ell()),
        ("off triangle", off_triangle()),
    ];
    for (n, seed) in [(5, 0x0071), (9, 0x0072), (17, 0x0073), (40, 0x0074)] {
        out.push(("wobbly", wobbly(n, seed)));
    }
    out
}

#[test]
fn an_outline_section_reads_as_its_outline() {
    let mut rng = Lcg(0x0E71_0001);
    let (mut worst, mut samples, mut arcs_seen) = (0.0f64, 0usize, 0usize);
    for (name, points) in shapes() {
        for round in [0.0, 0.03, 0.12, 50.0] {
            for profile in [0u32, 1, 3] {
                if round == 0.0 && profile != 0 {
                    continue;
                }
                let fx = outline_rail(&points, round, profile);
                let rows = fx.rows();
                let rail = decode_rows(&rows);
                assert_eq!(rows[1][1], -1.0, "{name}: one sector, no mirror");
                let bound = rail.pieces[0].bound;
                let sharp = counter_clockwise(&points);
                let oracle = fine_outline(&sharp, &[], round, profile);
                arcs_seen += rows[2 + rail.edges.len() + 1][3] as usize;
                for _ in 0..300 {
                    let (x, y, z) = (
                        rng.range(-0.5, 0.5),
                        rng.range(-1.4, 1.4),
                        rng.range(-1.4, 1.4),
                    );
                    let got = sd_curve_rail([x, y, z], 1.0, 0.0, 0.0, 0.0, &rows);
                    let want = want_at(y, z, bound, &oracle);
                    worst = worst.max((got - want).abs());
                    samples += 1;
                    assert!(
                        (got - want).abs() <= NEAR_BAR,
                        "{name} round {round} profile {profile}: at ({y}, {z}) walk {got} vs \
                         oracle {want}"
                    );
                }
            }
        }
    }
    assert!(arcs_seen > 100, "the cases pack arcs: {arcs_seen}");
    println!("worst |outline section - oracle|: {worst:e} over {samples} samples");
}

#[test]
fn an_outline_walks_its_own_edges() {
    // Sharp: one edge a side, the walk a loop.
    for (name, points) in shapes() {
        let rows = outline_rail(&points, 0.0, 0).rows();
        let rail = decode_rows(&rows);
        assert_eq!(rail.edges.len(), points.len(), "{name}");
        let edges = &rail.edges;
        for k in 0..edges.len() {
            let (a, b) = (edges[k], edges[(k + 1) % edges.len()]);
            assert!(
                (a[2] - b[0]).abs() < 1e-6 && (a[3] - b[1]).abs() < 1e-6,
                "{name}: edge {k} ends where the next begins"
            );
        }
    }
    // Rounded: an edge and an arc a corner — a rectangle's eight walk
    // steps, its four edges between four arcs.
    let rows = outline_rail(&rectangle(0.5), 0.1, 0).rows();
    let rail = decode_rows(&rows);
    let arcs = rows[2 + rail.edges.len() + 1][3] as usize;
    assert_eq!(arcs, 4);
    assert_eq!(rail.edges.len(), 4 + 2 * arcs);
}

#[test]
fn an_outline_is_taken_as_it_is_meant() {
    let ell = ell();
    let rows = |points: &[[f64; 2]]| outline_rail(points, 0.05, 0).rows();
    // Clockwise reads as counter-clockwise.
    let mut backwards = ell.clone();
    backwards.reverse();
    assert_eq!(rows(&backwards), rows(&ell));
    // A repeated point is one point.
    let mut doubled = ell.clone();
    doubled.insert(2, ell[2]);
    doubled.push(ell[0]);
    assert_eq!(rows(&doubled), rows(&ell));
    // Past the unit circle: held inside it by its farthest point.
    let big: Vec<[f64; 2]> = ell.iter().map(|p| [p[0] * 3.0, p[1] * 3.0]).collect();
    let reach = ell.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
    let held: Vec<[f64; 2]> = ell.iter().map(|p| [p[0] / reach, p[1] / reach]).collect();
    let (got, want) = (rows(&big), rows(&held));
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        for k in 0..4 {
            assert!((g[k] - w[k]).abs() < 1e-6, "{g:?} vs {w:?}");
        }
    }
    // No area, or fewer than three points: the star a section of no line
    // is.
    let star = {
        let mut fx = outline_rail(&[], 0.05, 0);
        fx.sides = 5;
        fx.inner = 0.5;
        fx.mirror = true;
        fx.rows()
    };
    for points in [
        vec![[0.2, 0.0], [0.5, 0.0], [0.9, 0.0]],
        vec![[0.2, 0.3], [0.5, 0.1]],
        vec![],
        vec![[f64::NAN, 0.0], [0.5, 0.5], [0.0, 0.5]],
    ] {
        assert_eq!(rows(&points), star, "{points:?}");
    }
    // A curved stretch's points are arcs on an outline too; NONE is a
    // corner there.
    let mut fx = outline_rail(&rectangle(1.0), 0.0, 0);
    fx.joints = vec![S, C, C, C];
    let rail_rows = fx.rows();
    assert_eq!(
        rail_rows[2 + decode_rows(&rail_rows).edges.len() + 1][3],
        1.0
    );
    let mut none = outline_rail(&rectangle(1.0), 0.0, 0);
    none.joints = vec![curve::JOINT_NONE; 4];
    assert_eq!(none.rows(), outline_rail(&rectangle(1.0), 0.0, 0).rows());
}

#[test]
fn a_lobe_pattern_is_no_outline() {
    let section = |sides: u32, mirror: bool| RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &[],
        sides,
        inner: 0.5,
        mirror,
        round: 0.0,
        profile: 0,
        joints: &[],
    };
    assert!(section(1, false).is_outline());
    assert!(!section(1, true).is_outline());
    assert!(!section(2, false).is_outline());
    assert!(!section(5, true).is_outline());
}

#[test]
fn too_many_points_are_thinned_and_say_so() {
    let n = 3 * RAIL_OUTLINE_POINTS;
    let points: Vec<[f64; 2]> = (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            let r = 0.8 + 0.15 * (5.0 * a).sin();
            [r * a.cos(), r * a.sin()]
        })
        .collect();
    let section = RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &points,
        sides: 1,
        inner: 0.0,
        mirror: false,
        round: 0.0,
        profile: 0,
        joints: &[],
    };
    let (_outline, coarse) = curve::rail_section_outline(&section);
    assert!(coarse);
    let (joints, kinds) = curve::rail_section_joints(&section);
    assert!(joints.len() <= RAIL_OUTLINE_POINTS && joints.len() >= 32);
    assert!(kinds.iter().all(|&k| k == C));
    // Every kept point is one of the given ones.
    for j in &joints {
        assert!(points
            .iter()
            .any(|p| (p[0] - j[0]).hypot(p[1] - j[1]) < 1e-12));
    }
    // Under the cap: kept whole, and not coarse.
    let few = &points[..RAIL_OUTLINE_POINTS];
    let section = RailSection {
        keep_height: false,
        smooth: 0.0,
        line: few,
        ..section
    };
    assert!(!curve::rail_section_outline(&section).1);
    assert_eq!(
        curve::rail_section_joints(&section).0.len(),
        RAIL_OUTLINE_POINTS
    );
}

#[test]
fn a_section_draws_an_outline_as_it_is() {
    for (name, points) in shapes() {
        let section = RailSection {
            keep_height: false,
            smooth: 0.0,
            line: &points,
            sides: 1,
            inner: 0.0,
            mirror: false,
            round: 0.0,
            profile: 0,
            joints: &[],
        };
        let (joints, kinds) = curve::rail_section_joints(&section);
        assert_eq!(joints, counter_clockwise(&points), "{name}");
        assert!(kinds.iter().all(|&k| k == C), "{name}");
    }
}

/// Whether an outline holds the path's centre line, or all but: its
/// distance at its own centre is at most 0.15 section radii (the ell's
/// inside corner is that close to it).
fn holds_the_path(points: &[[f64; 2]]) -> bool {
    rail_outline_distance([0.0, 0.0], &counter_clockwise(points)) <= 0.15
}

#[test]
fn an_outline_rail_is_sound() {
    // A level S with a turn on it and a scale that changes, every shape —
    // those off the path too (the next test takes one of them out to where
    // the section stops being read).
    for (name, points) in shapes() {
        for round in [0.0, 0.08] {
            let mut fx = s_curve();
            fx.line = points.clone();
            fx.sides = 1;
            fx.mirror = false;
            fx.round = round;
            fx.seg_twists = rail_fixtures::per_segment(&[0.0, 0.7, 1.4, 2.1], false);
            fx.seg_scales = rail_fixtures::per_segment(&[1.0, 0.7, 1.2, 0.9], false);
            let field = fx.evaluator();
            let mut rng = Lcg(0x0E71_0002);
            for a in band_points(&fx, 600, 0x0E71_0003) {
                // A near neighbour (continuity) and a far one (the bound).
                for reach in [1e-4, 0.3 * fx.radius] {
                    let b = [
                        a[0] + rng.range(-reach, reach),
                        a[1] + rng.range(-reach, reach),
                        a[2] + rng.range(-reach, reach),
                    ];
                    let (fa, fb) = (field(a), field(b));
                    let gap = rail_fixtures::dist(a, b);
                    assert!(
                        (fa - fb).abs() <= gap * (1.0 + 1e-6) + 4e-6,
                        "{name} round {round}: |f(a)-f(b)| = {} over {gap} at {a:?}",
                        (fa - fb).abs()
                    );
                }
            }
            // The display rings lie on the surface.
            let (rings, _closed) = fx.rings(6);
            for ring in &rings {
                for v in ring {
                    let off = field(*v).abs() / fx.radius;
                    assert!(
                        off <= 2e-5,
                        "{name} round {round}: a ring vertex {off} radii off"
                    );
                }
            }
        }
    }
}

/// `n` points round the rail: a point of the path pushed out between 0.2 and
/// `out` of its largest bound in a random direction, and one in four of them
/// past an end, along the end's tangent as far and off it as far again.
fn around(fx: &RailFixture, n: usize, out: f64, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = Lcg(seed);
    let reach = fx.radius * fx.max_scale();
    let (first, last) = (fx.segments[0], fx.segments[fx.segments.len() - 1]);
    let ends = [
        (
            first[0],
            rail_fixtures::unit(rail_fixtures::sub(first[0], first[1])),
        ),
        (
            last[3],
            rail_fixtures::unit(rail_fixtures::sub(last[3], last[2])),
        ),
    ];
    (0..n)
        .map(|k| {
            let dir = rail_fixtures::unit([
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ]);
            let r = reach * rng.range(0.2, out);
            if k % 4 == 3 && !fx.is_cyclic {
                let (at, tangent) = ends[k / 4 % 2];
                let along = reach * rng.range(0.0, out);
                return [
                    at[0] + tangent[0] * along + dir[0] * r,
                    at[1] + tangent[1] * along + dir[1] * r,
                    at[2] + tangent[2] * along + dir[2] * r,
                ];
            }
            let seg = &fx.segments[k % fx.segments.len()];
            let c = rail_fixtures::eval_bezier(seg, rng.next_f64());
            [c[0] + dir[0] * r, c[1] + dir[1] * r, c[2] + dir[2] * r]
        })
        .collect()
}

#[test]
fn an_outline_off_the_path_is_sound_in_the_far_field() {
    // A section that lies off the path reads, on the side away from it, the
    // bound and its centre's distance farther than the tube round the centre
    // line does, and the ramp to the tube let that out steeper than 1 (1.60
    // on the straight rail, 1.37 on the S: Chisel 6 Phase B1's known limit).
    // Under the ceiling (`sd_curve_rail`'s head) the field is one-Lipschitz
    // wherever it is read: all round the rail out past the two bounds where
    // the section stops being read, and past the flat ends; on a straight
    // rail and on a level S with a turn on it and a scale that changes,
    // sharp and rounded. And it is the outline's on the surface.
    let off = off_triangle();
    assert!(!holds_the_path(&off));
    let mut steepest = 0.0f64;
    for curved in [false, true] {
        for round in [0.0, 0.08] {
            let mut fx = if curved {
                s_curve()
            } else {
                outline_rail(&off, round, 0)
            };
            fx.line = off.clone();
            fx.sides = 1;
            fx.mirror = false;
            fx.round = round;
            if curved {
                fx.seg_twists = rail_fixtures::per_segment(&[0.0, 0.7, 1.4, 2.1], false);
                fx.seg_scales = rail_fixtures::per_segment(&[1.0, 0.7, 1.2, 0.9], false);
            }
            let rows = fx.rows();
            assert!(rows[1][3] > 0.0, "the section lies off its path");
            let field = fx.evaluator();
            let mut rng = Lcg(0x0E71_0005);
            for a in around(&fx, 6000, 2.6, 0x0E71_0006) {
                for reach in [1e-4, 0.3 * fx.radius, fx.radius] {
                    let b = [
                        a[0] + rng.range(-reach, reach),
                        a[1] + rng.range(-reach, reach),
                        a[2] + rng.range(-reach, reach),
                    ];
                    let gap = rail_fixtures::dist(a, b);
                    let slope = ((field(a) - field(b)).abs() - 4e-6).max(0.0) / gap;
                    assert!(
                        slope <= 1.0 + 1e-6,
                        "curved {curved} round {round}: slope {slope} from {a:?} to {b:?}"
                    );
                    steepest = steepest.max(slope);
                }
            }
            let (rings, _closed) = fx.rings(6);
            for ring in &rings {
                for v in ring {
                    let off = field(*v).abs() / fx.radius;
                    assert!(
                        off <= 2e-5,
                        "curved {curved} round {round}: a ring vertex {off} radii off"
                    );
                }
            }
        }
    }
    println!("an outline off its path: steepest sampled slope {steepest:.6}");
}

/// The rule the rims kept before a section's deepest point was searched:
/// `rounding` held to the depth at the section's centre, at the thinner end.
fn held_at_the_centre(rounding: f64, fx: &RailFixture, rows: &[[f64; 4]]) -> f64 {
    let rail = decode_rows(rows);
    let (first, last) = (rail.pieces[0], rail.pieces[rail.pieces.len() - 1]);
    let thinner = fx.radius * first.scale(0.0).min(last.scale(1.0));
    rounding.clamp(0.0, (thinner * (-rail.centre).max(0.0)).max(0.0))
}

/// Two squares joined by a thin bar, the path through the bar's middle: a
/// section that holds its path but is deepest in its two squares.
fn dumbbell() -> Vec<[f64; 2]> {
    vec![
        [-0.9, -0.3],
        [-0.3, -0.3],
        [-0.3, -0.05],
        [0.3, -0.05],
        [0.3, -0.3],
        [0.9, -0.3],
        [0.9, 0.3],
        [0.3, 0.3],
        [0.3, 0.05],
        [-0.3, 0.05],
        [-0.3, 0.3],
        [-0.9, 0.3],
    ]
}

#[test]
fn an_outline_rounds_its_rims_as_deep_as_it_is() {
    // The Rounding rounds a flat end's rim as far as the section is deep at
    // its deepest point — the centre of the largest circle inside it — at
    // the thinner end. A section off its path, no depth at its centre, kept
    // sharp rims before; it rounds them now, to its own incircle.
    let off = off_triangle();
    let fx = outline_rail(&off, 0.0, 0);
    let rows = fx.rows();
    assert!(rows[1][3] > 0.0, "the section lies off its path");
    let (a, b, c) = (off[0], off[1], off[2]);
    let side = |p: [f64; 2], q: [f64; 2]| (q[0] - p[0]).hypot(q[1] - p[1]);
    let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
    let incircle = 2.0 * area / (side(a, b) + side(b, c) + side(c, a));
    let held = curve::rail_end_rounding(1.0, 1.0, &rows);
    assert!(
        (held - incircle).abs() <= 2e-4,
        "held {held} against the incircle {incircle}"
    );
    assert_eq!(held_at_the_centre(1.0, &fx, &rows), 0.0, "as it was");
    // Under it a rounding is taken as given; none stays none.
    assert_eq!(curve::rail_end_rounding(0.1, 1.0, &rows), 0.1);
    assert_eq!(curve::rail_end_rounding(0.0, 1.0, &rows), 0.0);

    // By the rim the field is the rounded extrusion of the outline (the
    // slab's round corner: the outline's distance and the distance past the
    // end, each less the rounding), and one-Lipschitz.
    let mut rng = Lcg(0x0E71_0011);
    let (mut worst, mut steepest) = (0.0f64, 0.0f64);
    let field = |p: [f64; 3]| sd_curve_rail(p, 1.0, held, 0.0, 0.0, &rows);
    for k in 0..3000 {
        let (p, q) = (off[k % 3], off[(k + 1) % 3]);
        let t = rng.next_f64();
        let rim = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
        let (u, v) = (
            rim[0] + rng.range(-0.15, 0.15),
            rim[1] + rng.range(-0.15, 0.15),
        );
        let x = 6.0 + rng.range(-0.15, 0.15);
        // The section at (z, -y) across the rail along X.
        let at = [x, -v, u];
        let s = rail_outline_distance([u, v], &counter_clockwise(&off));
        let (dx, dy) = (s + held, x - 6.0 + held);
        let want = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - held;
        let got = field(at);
        worst = worst.max((got - want).abs());
        assert!(
            (got - want).abs() <= NEAR_BAR,
            "at {at:?}: walk {got} against the rounded rim {want}"
        );
        for reach in [1e-4, 0.05] {
            let b = [
                at[0] + rng.range(-reach, reach),
                at[1] + rng.range(-reach, reach),
                at[2] + rng.range(-reach, reach),
            ];
            let gap = rail_fixtures::dist(at, b);
            let slope = ((field(at) - field(b)).abs() - 4e-6).max(0.0) / gap;
            assert!(slope <= 1.0 + 1e-6, "slope {slope} from {at:?} to {b:?}");
            steepest = steepest.max(slope);
        }
    }
    println!(
        "an off-path outline's rim: rounding {held:.5} (incircle {incircle:.5}), worst {worst:e}, \
         steepest {steepest:.6}"
    );
}

#[test]
fn a_section_deeper_than_its_centre_rounds_its_rims_deeper() {
    // A dumbbell round its path at its waist (0.05 deep there) is 0.3 deep
    // in its squares: its rims take that, at the thinner end.
    let fx = outline_rail(&dumbbell(), 0.0, 0);
    let rows = fx.rows();
    assert!((rows[1][3] + 0.05).abs() < 1e-6, "the centre's depth");
    let held = curve::rail_end_rounding(1.0, 1.0, &rows);
    assert!((held - 0.3).abs() <= 2e-4, "held {held}");
    assert_eq!(curve::rail_end_rounding(0.04, 1.0, &rows), 0.04);
    // Scaled ends: the thinner one holds it.
    let mut thin = outline_rail(&dumbbell(), 0.0, 0);
    thin.seg_scales = vec![[1.0, 0.5]];
    let held = curve::rail_end_rounding(1.0, 1.0, &thin.rows());
    assert!((held - 0.15).abs() <= 1e-4, "tapered: held {held}");
}

#[test]
fn a_section_deepest_at_its_centre_keeps_its_rims_to_the_bit() {
    // A star, a flower, a gear and the outlines round their centres: the
    // search keeps the centre, so every rounding reads exactly what it read
    // when the rims were held to the centre's depth.
    let mut cases: Vec<(String, RailFixture)> = vec![
        ("star".into(), straight_star()),
        ("flower".into(), flower()),
        ("gear".into(), gear()),
    ];
    for (name, points) in shapes() {
        if rail_outline_distance([0.0, 0.0], &counter_clockwise(&points)) < -0.05
            && name != "wobbly"
        {
            cases.push((name.into(), outline_rail(&points, 0.0, 0)));
        }
    }
    let mut checked = 0;
    for (name, fx) in &cases {
        let rows = fx.rows();
        if fx.is_cyclic {
            continue;
        }
        for rounding in [0.01, 0.1, 0.4, 1.0, 5.0] {
            let rounding = rounding * fx.radius;
            assert_eq!(
                curve::rail_end_rounding(rounding, fx.radius, &rows),
                held_at_the_centre(rounding, fx, &rows),
                "{name}: rounding {rounding}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 25, "{checked}");
}
