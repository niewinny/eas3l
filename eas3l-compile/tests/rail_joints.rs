//! CURVE_RAIL — the section's joints (`RailSection::joints`).
//!
//! A point of the section's line is a CORNER, which the shape's rounding
//! rounds; a point of a curved stretch (SMOOTH: a flower's petal, a Custom
//! line's smooth handles), drawn as the widest arc it can take; or NONE: a
//! mirrored line's end on its axis in the middle of one straight run across
//! it (a gear's tooth tip and root), which leaves the corners at the run's
//! two ends the whole of it. Pinned here, against an oracle that shares no
//! code with the builder but the sharp outline:
//!
//! * the field of a section with joints is the distance to its outline with
//!   its NONE points left out, every smooth joint filleted by its widest arc
//!   and every corner by the rounding — each arc a polygon fine enough to be
//!   the arc;
//! * no joints is every point a corner, to the row, as is a list of joints
//!   that is not one a point; a NONE anywhere but a mirrored line's end is a
//!   corner; a line given backwards with its joints backwards is the same;
//! * what a Section draws from (`rail_section_joints`), the display outline
//!   (still begun on the first lobe's axis) and the display rings on the
//!   surface;
//! * a rail whose petals are arcs is as sound as any: one-Lipschitz,
//!   continuous.

mod rail_fixtures;

use eas3l_compile::curve::{
    self, rail_outline_distance, RailSection, JOINT_CORNER, JOINT_NONE, JOINT_SMOOTH,
};
use eas3l_sdf::primitives::sd_curve_rail;
use rail_fixtures::{
    band_points, bbox_points, decode_rows, dist, s_curve, straight, twisted, Lcg, RailFixture,
};

/// The bar a folded section meets its outline with (`rail_field.rs`), the
/// f32 rows' rounding.
const NEAR_BAR: f64 = 2e-6;
/// The widest arc a smooth joint is given, in section radii (the builder's
/// `ROUND_MAX`).
const WIDEST: f64 = 4.0;

const C: u8 = JOINT_CORNER;
const S: u8 = JOINT_SMOOTH;
const N: u8 = JOINT_NONE;

fn rail_at(p: [f64; 3], radius: f64, rows: &[[f64; 4]]) -> f64 {
    sd_curve_rail(p, radius, 0.0, 0.0, 0.0, rows)
}

/// The stock FLOWER line of `engine/rail_path.py`: a quarter circle from the
/// valley's axis to the lobe's, every 15 degrees, to six places.
fn flower_line() -> Vec<[f64; 2]> {
    let six = |v: f64| (v * 1e6).round() / 1e6;
    (0..7)
        .map(|i| {
            let a = (15.0 * f64::from(i)).to_radians();
            [six(a.cos()), six(a.sin())]
        })
        .collect()
}

/// Its joints: the petal's five points between the two axes a curve; its
/// valley and its tip corners (placed, the line meets its mirror image
/// there at an angle).
const FLOWER_JOINTS: [u8; 7] = [C, S, S, S, S, S, C];
/// The stock GEAR line, and its joints: the tooth's tip and root, each cut
/// in two by its axis, no joints.
const GEAR_LINE: [[f64; 2]; 4] = [[1.0, 0.0], [0.56, 0.0], [0.44, 1.0], [0.0, 1.0]];
const GEAR_JOINTS: [u8; 4] = [N, C, C, N];

/// A long straight rail of radius 1 along X: at `x` near 0 the field is the
/// section at `(z, -y)`.
fn long_straight(
    line: &[[f64; 2]],
    joints: &[u8],
    sides: u32,
    inner: f64,
    mirror: bool,
) -> RailFixture {
    let mut fx = RailFixture::plain(
        "long",
        vec![straight([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0])],
        false,
        1.0,
    );
    fx.line = line.to_vec();
    fx.joints = joints.to_vec();
    fx.sides = sides;
    fx.inner = inner;
    fx.mirror = mirror;
    fx
}

/// The section's outline as the builder places it, every point a corner and
/// none rounded, with the joint each point has — the line's, per lobe, for a
/// line no point of which is thinned away (checked).
fn sharp_with_joints(fx: &RailFixture) -> (Vec<[f64; 2]>, Vec<u8>) {
    let (outline, coarse) = curve::rail_section_outline(&RailSection {
        keep_height: false,
        smooth: 0.0,
        round: 0.0,
        joints: &[],
        ..fx.section()
    });
    assert!(!coarse);
    let k = fx.line.len();
    let mut joints = fx.joints.clone();
    if fx.line[0][0] > fx.line[k - 1][0] {
        joints.reverse();
    }
    let per_lobe: Vec<u8> = if fx.mirror {
        // The lobe's half, then its mirror image back to the next lobe's axis.
        let mut out = joints.clone();
        out.extend(joints[1..k - 1].iter().rev());
        out
    } else {
        joints.clone()
    };
    let kinds: Vec<u8> = (0..fx.sides).flat_map(|_| per_lobe.clone()).collect();
    assert_eq!(
        outline.len(),
        kinds.len(),
        "the builder kept every point of the line ({} sides, {} points)",
        fx.sides,
        k
    );
    // A NONE stands at a mirrored line's end only, where the run across its
    // axis turns less than 30 degrees; at a line's end a SMOOTH point is a
    // curve's only where the outline turns less than that too.
    let n = outline.len();
    let kinds = kinds
        .iter()
        .enumerate()
        .map(|(i, &kind)| {
            let at = i % per_lobe.len();
            let end = at == 0 || at == k - 1;
            let (a, p, b) = (outline[(i + n - 1) % n], outline[i], outline[(i + 1) % n]);
            let turn = {
                let (ix, iy, ox, oy) = (p[0] - a[0], p[1] - a[1], b[0] - p[0], b[1] - p[1]);
                (ix * oy - iy * ox).abs().atan2(ix * ox + iy * oy)
            };
            let gentle = turn < 30f64.to_radians();
            if (kind == N && !(fx.mirror && k >= 3 && end && gentle))
                || (kind == S && end && !gentle)
            {
                C
            } else {
                kind
            }
        })
        .collect();
    (outline, kinds)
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

/// THE ORACLE: `sharp` without its NONE points, every smooth joint filleted
/// by the widest Round arc its edges allow and every corner by `round` with
/// `profile`, as a polygon — each fillet worked out from its corner's own
/// angle (the centre on its bisector), the arc in chords that stray a
/// twentieth of the bar from it.
fn fine_outline(sharp: &[[f64; 2]], kinds: &[u8], round: f64, profile: u32) -> Vec<[f64; 2]> {
    let kept: Vec<([f64; 2], u8)> = sharp
        .iter()
        .zip(kinds)
        .filter(|(_, &kind)| kind != N)
        .map(|(p, &kind)| (*p, kind))
        .collect();
    let n = kept.len();
    let mut out = Vec::new();
    for j in 0..n {
        let (before, (at, kind), after) = (kept[(j + n - 1) % n].0, kept[j], kept[(j + 1) % n].0);
        let (round, profile) = if kind == S {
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

/// The field at `(y, z)` across a long straight rail as the oracle has it:
/// the section's distance, handed over to the tube on the kernels' ramp.
fn want_at(y: f64, z: f64, bound: f64, oracle: &[[f64; 2]]) -> f64 {
    let section = rail_outline_distance([z, -y], oracle);
    let (held, r) = (y.hypot(z) - bound, y.hypot(z));
    let from = 1.25 * bound;
    let x = ((r - from) / (2.0 * bound - from)).clamp(0.0, 1.0);
    let ramp = x * x * (3.0 - 2.0 * x);
    held.max(section + (held - section) * ramp)
}

fn smooth_bump() -> Vec<[f64; 2]> {
    vec![
        [0.0, 0.25],
        [0.2, 0.75],
        [0.45, 1.0],
        [0.7, 0.85],
        [1.0, 0.3],
    ]
}

/// (name, line, joints, sides, inner, mirror)
type Case = (&'static str, Vec<[f64; 2]>, Vec<u8>, u32, f64, bool);

fn cases() -> Vec<Case> {
    let mut out: Vec<Case> = Vec::new();
    for sides in [3, 5, 6, 8, 12] {
        for inner in [0.4, 0.6, 0.8] {
            out.push((
                "flower",
                flower_line(),
                FLOWER_JOINTS.to_vec(),
                sides,
                inner,
                true,
            ));
        }
    }
    for sides in [3, 5, 6, 12, 18, 30] {
        for inner in [0.3, 0.7, 0.86] {
            out.push((
                "gear",
                GEAR_LINE.to_vec(),
                GEAR_JOINTS.to_vec(),
                sides,
                inner,
                true,
            ));
        }
    }
    // A Custom line with smooth handles: the bump's three middle points.
    for (sides, mirror) in [(5, true), (8, true), (6, false), (3, false), (2, false)] {
        out.push((
            "bump",
            smooth_bump(),
            vec![C, S, S, S, C],
            sides,
            0.5,
            mirror,
        ));
    }
    // Random smooth points on random lines.
    let mut rng = Lcg(0x5E_C710);
    for sides in 2..=9u32 {
        for mirror in [true, false] {
            let n = 2 + (rng.next_f64() * 4.0) as usize;
            let mut line = vec![[0.0, rng.range(0.6, 1.0)]];
            let mut joints = vec![if rng.next_f64() < 0.5 { S } else { C }];
            for k in 1..n {
                line.push([k as f64 / n as f64, rng.range(0.0, 1.0)]);
                joints.push(if rng.next_f64() < 0.6 { S } else { C });
            }
            line.push([1.0, rng.range(0.0, 0.4)]);
            joints.push(if rng.next_f64() < 0.5 { S } else { C });
            out.push(("random", line, joints, sides, rng.range(0.2, 0.8), mirror));
        }
    }
    out
}

#[test]
fn a_section_with_joints_reads_as_its_arcs() {
    let mut rng = Lcg(0x0A2C_0001);
    let (mut worst, mut arcs_seen, mut samples) = (0.0f64, 0usize, 0usize);
    for (name, line, joints, sides, inner, mirror) in cases() {
        for round in [0.0, 0.03, 0.12, 50.0] {
            for profile in [0u32, 1, 3] {
                if round == 0.0 && profile != 0 {
                    continue;
                }
                let mut fx = long_straight(&line, &joints, sides, inner, mirror);
                fx.round = round;
                fx.profile = profile;
                let rows = fx.rows();
                let rail = decode_rows(&rows);
                let bound = rail.pieces[0].bound;
                let (sharp, kinds) = sharp_with_joints(&fx);
                let oracle = fine_outline(&sharp, &kinds, round, profile);
                arcs_seen += rows[2 + rail.edges.len() + 1][3] as usize;
                for _ in 0..200 {
                    let (x, y, z) = (
                        rng.range(-0.5, 0.5),
                        rng.range(-1.4, 1.4),
                        rng.range(-1.4, 1.4),
                    );
                    let got = rail_at([x, y, z], 1.0, &rows);
                    let want = want_at(y, z, bound, &oracle);
                    worst = worst.max((got - want).abs());
                    samples += 1;
                    assert!(
                        (got - want).abs() <= NEAR_BAR,
                        "{name} (sides {sides} mirror {mirror} inner {inner}) round {round} \
                         profile {profile}: at ({y}, {z}) walk {got} vs oracle {want}"
                    );
                }
            }
        }
    }
    assert!(arcs_seen > 1000, "the cases pack arcs: {arcs_seen}");
    println!(
        "worst |section with joints - oracle|: {worst:e} over {samples} samples, {arcs_seen} arcs"
    );
}

#[test]
fn a_petal_is_its_arcs_and_a_tooth_tip_one_run() {
    // A sharp flower: its petal's five joints between the axes are arcs, its
    // tip and its valley corners — no rounding, and still an arc a petal
    // joint.
    let flower = long_straight(&flower_line(), &FLOWER_JOINTS, 6, 0.6, true);
    let rows = flower.rows();
    let rail = decode_rows(&rows);
    let arcs = rows[2 + rail.edges.len() + 1][3] as usize;
    assert_eq!(
        arcs, 5,
        "a sharp flower's sector: its petal's five joints are arcs"
    );
    // (A smooth tip would be a corner all the same: placed, the petal meets
    // its mirror image at the lobe's axis at more than a curve's 30 degrees.)
    let smooth_tip = long_straight(&flower_line(), &[C, S, S, S, S, S, S], 6, 0.6, true);
    assert_eq!(smooth_tip.rows(), rows);
    // Every arc is tangent to the edges it joins: its two ends are on its
    // circle, and the next piece of the outline leaves it square to the
    // radius there.
    for arc in rail.edges[rail.edges.len() - 2 * arcs..].chunks(2) {
        let (a, b, c, r) = (
            [arc[0][0], arc[0][1]],
            [arc[0][2], arc[0][3]],
            [arc[1][0], arc[1][1]],
            arc[1][2],
        );
        for end in [a, b] {
            let off = (end[0] - c[0]).hypot(end[1] - c[1]) - r;
            assert!(off.abs() < 1e-6, "an arc's end is on its circle: {off}");
        }
        assert!(r > 0.0 && r <= WIDEST + 1e-6, "a petal joint's arc of {r}");
    }
    // Rounded: the petal's arcs are its own, and its two corners two more.
    let mut rounded = long_straight(&flower_line(), &FLOWER_JOINTS, 6, 0.6, true);
    rounded.round = 0.05;
    let rows = rounded.rows();
    let rail = decode_rows(&rows);
    assert_eq!(
        rows[2 + rail.edges.len() + 1][3] as usize,
        7,
        "and the tip's and the valley's corners"
    );

    // A gear's sector: the tooth's tip from the point beside the axis to its
    // mirror image, its flank, the root across the valley's axis — three
    // edges, where every point a corner walks five.
    let gear = long_straight(&GEAR_LINE, &GEAR_JOINTS, 18, 0.82, true);
    let corners = long_straight(&GEAR_LINE, &[C; 4], 18, 0.82, true);
    assert_eq!(decode_rows(&gear.rows()).edges.len(), 3);
    assert_eq!(decode_rows(&corners.rows()).edges.len(), 5);
    // The tip is one straight run: square to the lobe's axis, crossing it.
    let tip = decode_rows(&gear.rows()).edges[0];
    assert!(
        (tip[0] - tip[2]).abs() < 1e-9 && (tip[1] + tip[3]).abs() < 1e-9,
        "{tip:?}"
    );
    // ... so the tooth's corners take a rounding the halved tip refused: the
    // tip corner's arc (the one that turns most of all, the tooth's flank
    // standing square on its tip) is wider by most of the half it was held
    // to (the flank's own half holds it now).
    let mut wide = long_straight(&GEAR_LINE, &GEAR_JOINTS, 18, 0.82, true);
    wide.round = 50.0;
    let mut halved = long_straight(&GEAR_LINE, &[C; 4], 18, 0.82, true);
    halved.round = 50.0;
    let tip_corner = |fx: &RailFixture| {
        let rows = fx.rows();
        let rail = decode_rows(&rows);
        let arcs = rows[2 + rail.edges.len() + 1][3] as usize;
        rail.edges[rail.edges.len() - 2 * arcs..]
            .chunks(2)
            .map(|arc| {
                let (u, w) = (
                    [arc[0][0] - arc[1][0], arc[0][1] - arc[1][1]],
                    [arc[0][2] - arc[1][0], arc[0][3] - arc[1][1]],
                );
                let sweep = (u[0] * w[1] - u[1] * w[0])
                    .atan2(u[0] * w[0] + u[1] * w[1])
                    .abs();
                (sweep, arc[1][2])
            })
            .fold(
                (0.0f64, 0.0f64),
                |best, arc| if arc.0 > best.0 { arc } else { best },
            )
            .1
    };
    let (one_run, two_halves) = (tip_corner(&wide), tip_corner(&halved));
    assert!(
        one_run > 1.6 * two_halves,
        "the tooth's tip corner's arc: {one_run} with the tip one run, {two_halves} halved"
    );
}

#[test]
fn no_joints_is_every_point_a_corner_to_the_row() {
    let mut rng = Lcg(0xC0_2AE2);
    let mut lines: Vec<(Vec<[f64; 2]>, u32, f64, bool)> = vec![
        (vec![], 5, 0.5, true),
        (flower_line(), 6, 0.6, true),
        (GEAR_LINE.to_vec(), 18, 0.86, true),
        (smooth_bump(), 6, 0.5, false),
    ];
    for sides in 2..=6u32 {
        let line: Vec<[f64; 2]> = (0..=4)
            .map(|k| [f64::from(k) / 4.0, rng.range(0.0, 1.0)])
            .collect();
        lines.push((line, sides, 0.5, sides % 2 == 0));
    }
    for (line, sides, inner, mirror) in lines {
        for round in [0.0, 0.08] {
            let plain = {
                let mut fx = long_straight(&line, &[], sides, inner, mirror);
                fx.round = round;
                fx.rows()
            };
            let corners = vec![C; line.len()];
            let wrong_length = vec![S; line.len() + 1];
            for joints in [corners, wrong_length] {
                let mut fx = long_straight(&line, &joints, sides, inner, mirror);
                fx.round = round;
                assert_eq!(fx.rows(), plain, "{sides} sides, joints {joints:?}");
            }
        }
    }
}

#[test]
fn a_none_off_a_mirrored_end_is_a_corner() {
    // In the middle of the line, and on a line that is not mirrored, a NONE
    // is a corner.
    let line = vec![[0.0, 1.0], [0.3, 0.9], [0.6, 0.2], [1.0, 0.1]];
    for (joints, mirror) in [
        (vec![C, N, C, C], true),
        (vec![N, C, C, N], false),
        (vec![C, C, N, C], false),
    ] {
        let fx = long_straight(&line, &joints, 6, 0.5, mirror);
        let corners = long_straight(&line, &[C; 4], 6, 0.5, mirror);
        assert_eq!(
            fx.rows(),
            corners.rows(),
            "joints {joints:?} mirror {mirror}"
        );
    }
    // A mirrored line of two points has no point between its ends: its
    // NONE ends are corners.
    let star = long_straight(&[[0.0, 1.0], [1.0, 0.0]], &[N, N], 5, 0.5, true);
    let plain = long_straight(&[[0.0, 1.0], [1.0, 0.0]], &[], 5, 0.5, true);
    assert_eq!(star.rows(), plain.rows());
    // A star's tip stays a tip, and its valley a valley, whatever the
    // handles of a Custom line's ends (the outline turns there by more than
    // a curve's 30 degrees); a line's middle stays a curve's.
    for mirror in [true, false] {
        let star = long_straight(&[[0.0, 1.0], [1.0, 0.0]], &[S, S], 5, 0.5, mirror);
        let plain = long_straight(&[[0.0, 1.0], [1.0, 0.0]], &[], 5, 0.5, mirror);
        assert_eq!(star.rows(), plain.rows(), "mirror {mirror}");
    }
    // A gear of three teeth: its tips are too round to flatten — the run
    // across a tip's axis turns 30 degrees or more there — and its tip's and
    // root's middles stay corners, as a Section keeps them.
    for inner in [0.6, 0.86] {
        let few = long_straight(&GEAR_LINE, &GEAR_JOINTS, 3, inner, true);
        let corners = long_straight(&GEAR_LINE, &[C; 4], 3, inner, true);
        assert_eq!(
            few.rows(),
            corners.rows(),
            "a three-toothed gear, inner {inner}"
        );
    }
    // ... where eighteen have flat tips.
    let many = long_straight(&GEAR_LINE, &GEAR_JOINTS, 18, 0.86, true);
    let corners = long_straight(&GEAR_LINE, &[C; 4], 18, 0.86, true);
    assert_ne!(many.rows(), corners.rows());
}

#[test]
fn a_line_given_backwards_with_its_joints_is_the_same() {
    for (line, joints) in [
        (flower_line(), FLOWER_JOINTS.to_vec()),
        (GEAR_LINE.to_vec(), GEAR_JOINTS.to_vec()),
        (smooth_bump(), vec![C, S, S, S, C]),
    ] {
        let mut back = line.clone();
        back.reverse();
        let mut back_joints = joints.clone();
        back_joints.reverse();
        for round in [0.0, 0.06] {
            let mut fx = long_straight(&line, &joints, 7, 0.55, true);
            let mut bx = long_straight(&back, &back_joints, 7, 0.55, true);
            fx.round = round;
            bx.round = round;
            assert_eq!(fx.rows(), bx.rows());
        }
    }
}

#[test]
fn a_section_draws_from_the_joints_and_their_kinds() {
    // The flower: every lobe the line and its mirror image, the petal's
    // points smooth, its tip and its valley corners.
    let section = |line: &[[f64; 2]], joints: &[u8], sides: u32, inner: f64| {
        curve::rail_section_joints(&RailSection {
            keep_height: false,
            smooth: 0.0,
            line,
            sides,
            inner,
            mirror: true,
            round: 0.0,
            profile: 0,
            joints,
        })
    };
    let (points, kinds) = section(&flower_line(), &FLOWER_JOINTS, 6, 0.6);
    assert_eq!(points.len(), 6 * 12);
    assert_eq!(kinds.len(), points.len());
    assert_eq!(kinds.iter().filter(|&&k| k == S).count(), 6 * 10);
    assert_eq!(
        kinds.iter().filter(|&&k| k == C).count(),
        2 * 6,
        "the six tips and the six valleys"
    );
    // The sharp outline itself: the one the display has with no joints.
    let (sharp, _) = curve::rail_section_outline(&RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &flower_line(),
        sides: 6,
        inner: 0.6,
        mirror: true,
        round: 0.0,
        profile: 0,
        joints: &[],
    });
    assert_eq!(points, sharp);

    // The gear: its NONE points sit on their axes, on the straight run
    // between their neighbours.
    let (points, kinds) = section(&GEAR_LINE, &GEAR_JOINTS, 18, 0.86);
    let n = points.len();
    assert_eq!(n, 18 * 6);
    assert_eq!(kinds.iter().filter(|&&k| k == N).count(), 2 * 18);
    assert!(
        points[0][1].abs() < 1e-12 && points[0][0] > 0.0,
        "begins on the lobe's axis"
    );
    for i in (0..n).filter(|&i| kinds[i] == N) {
        let (a, p, b) = (points[(i + n - 1) % n], points[i], points[(i + 1) % n]);
        let cross = (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0]);
        assert!(cross.abs() < 1e-12, "NONE point {i} is on its run: {cross}");
        let half = ((p[0] - a[0]).hypot(p[1] - a[1]) - (b[0] - p[0]).hypot(b[1] - p[1])).abs();
        assert!(half < 1e-12, "NONE point {i} halves its run");
    }
    // The display outline still begins on the first lobe's axis.
    for round in [0.0, 0.05] {
        let (outline, _) = curve::rail_section_outline(&RailSection {
            keep_height: false,
            smooth: 0.0,
            line: &GEAR_LINE,
            sides: 18,
            inner: 0.86,
            mirror: true,
            round,
            profile: 0,
            joints: &GEAR_JOINTS,
        });
        assert!(
            outline[0][1].abs() < 1e-12 && outline[0][0] > 0.0,
            "round {round}: {:?}",
            outline[0]
        );
    }
}

/// Rails whose sections have joints along paths that bend and twist.
fn jointed_rails() -> Vec<RailFixture> {
    let mut out = Vec::new();
    for (mut fx, line, joints, sides, inner, round) in [
        (
            s_curve(),
            flower_line(),
            FLOWER_JOINTS.to_vec(),
            6,
            0.6,
            0.0,
        ),
        (
            twisted(),
            flower_line(),
            FLOWER_JOINTS.to_vec(),
            5,
            0.55,
            0.1,
        ),
        (
            s_curve(),
            GEAR_LINE.to_vec(),
            GEAR_JOINTS.to_vec(),
            12,
            0.75,
            0.06,
        ),
        (twisted(), smooth_bump(), vec![C, S, S, S, C], 6, 0.5, 0.0),
    ] {
        fx.line = line;
        fx.joints = joints;
        fx.sides = sides;
        fx.inner = inner;
        fx.round = round;
        out.push(fx);
    }
    out
}

#[test]
fn display_rings_of_a_jointed_rail_lie_on_its_surface() {
    let mut worst = 0.0f64;
    for fx in jointed_rails() {
        let eval = fx.evaluator();
        let (rings, _) = fx.rings(6);
        for ring in &rings {
            for p in ring {
                let got = eval(*p).abs() / fx.radius;
                worst = worst.max(got);
                assert!(
                    got <= 2e-5,
                    "{}: ring vertex {p:?} reads {got} radii off",
                    fx.name
                );
            }
        }
    }
    println!("worst |field| on a jointed ring vertex: {worst:e} radii");
}

#[test]
fn a_jointed_rail_is_one_lipschitz_and_continuous() {
    let mut steepest = 0.0f64;
    for (k, fx) in jointed_rails().iter().enumerate() {
        let eval = fx.evaluator();
        let mut pts = bbox_points(fx, 1500, 0x5EED + k as u64);
        pts.extend(band_points(fx, 2500, 0xBA2D + k as u64));
        let mut rng = Lcg(0xD00D + k as u64);
        for a in &pts {
            for reach in [1e-4, 0.3 * fx.radius] {
                let b = [
                    a[0] + rng.range(-reach, reach),
                    a[1] + rng.range(-reach, reach),
                    a[2] + rng.range(-reach, reach),
                ];
                let (fa, fb) = (eval(*a), eval(b));
                let gap = dist(*a, b);
                steepest = steepest.max(((fa - fb).abs() - 4e-6) / gap);
                assert!(
                    (fa - fb).abs() <= gap * (1.0 + 1e-6) + 4e-6,
                    "{} #{k}: |f(a)-f(b)| = {} over |a-b| = {gap} at {a:?}",
                    fx.name,
                    (fa - fb).abs()
                );
            }
        }
    }
    println!("steepest sampled slope of a jointed rail: {steepest}");
}
