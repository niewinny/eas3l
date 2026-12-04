//! CURVE_RAIL — the section's rounding (`RailSection::round`).
//!
//! The shape's rounding rounds the corners of the section — the edges that
//! run along the rail. The builder cuts every corner back by a fillet's
//! setback and packs an ARC for it, which the kernel measures as the circle
//! it is. Pinned here, against an oracle that shares no code with either:
//!
//! * the field of a rounded section is the distance to its outline with
//!   every corner filleted — this file's own fillet, each arc a polygon fine
//!   enough to be the arc — to the bar a sharp section meets its polygon
//!   with: an arc is read as an arc, not as the chords of one;
//! * the profiles: a chamfer is the arc's chord, sharp / soft / tight a
//!   tighter arc; a radius too large for a corner is held to half of each
//!   of its edges;
//! * no rounding packs the rows a section always had, and a rounding the
//!   arcs after the straight edges, their number where the kernels read it;
//! * the display outline begins on the first lobe's axis, winds outward and
//!   lies on the rounded outline; the display rings lie on the field;
//! * a rounded rail is as sound as a sharp one along a bent, twisted,
//!   tapered and mitred path: one-Lipschitz, continuous.

mod rail_fixtures;

use eas3l_compile::curve::{self, rail_outline_distance, RailSection};
use eas3l_sdf::primitives::sd_curve_rail;
use rail_fixtures::{
    band_points, bbox_points, corners, decode_rows, dist, flower, gear, ratchet, ring, s_curve,
    straight, taper, twisted, under_ceiling, Lcg, RailFixture,
};

/// The bar a folded section meets its outline with (`rail_field.rs`), the
/// f32 rows' rounding.
const NEAR_BAR: f64 = 2e-6;

fn rail_at(p: [f64; 3], radius: f64, rows: &[[f64; 4]]) -> f64 {
    sd_curve_rail(p, radius, 0.0, 0.0, 0.0, rows)
}

/// A long straight rail of radius 1 along X: at `x` near 0 the field is the
/// section at `(z, -y)`.
fn long_straight(
    line: Vec<[f64; 2]>,
    sides: u32,
    inner: f64,
    mirror: bool,
    round: f64,
    profile: u32,
) -> RailFixture {
    let mut fx = RailFixture::plain(
        "long",
        vec![straight([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0])],
        false,
        1.0,
    );
    fx.line = line;
    fx.sides = sides;
    fx.inner = inner;
    fx.mirror = mirror;
    fx.round = round;
    fx.profile = profile;
    fx
}

/// The section's outline with no rounding, no point on the one before it.
fn sharp_outline(fx: &RailFixture) -> Vec<[f64; 2]> {
    let (outline, _) = curve::rail_section_outline(&RailSection {
        keep_height: false,
        smooth: 0.0,
        round: 0.0,
        ..fx.section()
    });
    let mut out: Vec<[f64; 2]> = Vec::new();
    for p in outline {
        if out
            .last()
            .is_none_or(|l| (l[0] - p[0]).hypot(l[1] - p[1]) > 1e-9)
        {
            out.push(p);
        }
    }
    if out.len() > 1 {
        let (first, last) = (out[0], out[out.len() - 1]);
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-9 {
            out.pop();
        }
    }
    out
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

/// THE ORACLE: `sharp` with every corner rounded, as a polygon — the fillet
/// worked out from the corner's own angle (the centre on its bisector), the
/// arc in chords that stray a twentieth of the bar from it.
fn fine_outline(sharp: &[[f64; 2]], round: f64, profile: u32) -> Vec<[f64; 2]> {
    let round = round.min(4.0);
    let n = sharp.len();
    let mut out = Vec::new();
    for j in 0..n {
        let (before, at, after) = (sharp[(j + n - 1) % n], sharp[j], sharp[(j + 1) % n]);
        let to = |q: [f64; 2]| {
            let (x, y) = (q[0] - at[0], q[1] - at[1]);
            let l = x.hypot(y);
            ([x / l, y / l], l)
        };
        let ((db, lb), (da, la)) = (to(before), to(after));
        // Half the angle the corner's two edges enclose.
        let alpha = 0.5 * (db[0] * da[0] + db[1] * da[1]).clamp(-1.0, 1.0).acos();
        let turn = std::f64::consts::PI - 2.0 * alpha;
        if n < 3 || !(1e-3..=std::f64::consts::PI - 1e-3).contains(&turn) {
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

fn random_line(rng: &mut Lcg) -> Vec<[f64; 2]> {
    let n = 1 + (rng.next_f64() * 4.0) as usize;
    let mut line = vec![[0.0, 1.0]];
    for k in 1..n {
        line.push([k as f64 / n as f64, rng.next_f64()]);
    }
    line.push([1.0, 0.0]);
    line
}

#[test]
fn a_rounded_section_reads_as_its_arcs() {
    let mut rng = Lcg(0x0A2C_5EED);
    let hexagon = (std::f64::consts::PI / 6.0).cos();
    let gear_line = vec![[0.0, 1.0], [0.4, 1.0], [0.6, 0.0], [1.0, 0.0]];
    let bump = vec![[0.0, 0.2], [0.5, 1.0], [1.0, 0.2]];
    // (line, sides, inner, mirror)
    let mut sections: Vec<(Vec<[f64; 2]>, u32, f64, bool)> = vec![
        (vec![], 5, 0.5, true),        // a star: tips and valleys
        (vec![], 5, 0.9, true),        // a fat one: its valleys are corners that stand out
        (vec![], 6, hexagon, true),    // a polygon
        (vec![], 3, 0.5, true),        // a triangle
        (vec![], 2, 0.4, true),        // a rhombus
        (vec![], 1, 0.4, true),        // one mirrored lobe: a wide sector
        (vec![], 8, 0.7, false),       // a ratchet: a radial step
        (vec![], 3, 0.5, false),       // ... in a wide sector
        (vec![], 2, 0.5, false),       // ... two sectors, the whole outline
        (gear_line, 12, 0.75, true),   // a gear
        (bump.clone(), 6, 0.5, false), // no step: one corner ON the sector's axis
        (bump, 2, 0.5, false),         // ... and the walk a loop
    ];
    for sides in 2..=9u32 {
        for mirror in [true, false] {
            sections.push((random_line(&mut rng), sides, rng.range(0.15, 0.9), mirror));
        }
    }
    let (mut worst, mut arcs_seen) = (0.0f64, 0usize);
    for (k, (line, sides, inner, mirror)) in sections.iter().enumerate() {
        for round in [0.03, 0.12, 0.4, 50.0] {
            for profile in 0..=4u32 {
                let fx = long_straight(line.clone(), *sides, *inner, *mirror, round, profile);
                let rows = fx.rows();
                let rail = decode_rows(&rows);
                let bound = rail.pieces[0].bound;
                let oracle = fine_outline(&sharp_outline(&fx), round, profile);
                arcs_seen += rows[2 + rail.edges.len() + 1][3] as usize;
                for _ in 0..240 {
                    let (x, y, z) = (
                        rng.range(-0.5, 0.5),
                        rng.range(-1.4, 1.4),
                        rng.range(-1.4, 1.4),
                    );
                    let got = rail_at([x, y, z], 1.0, &rows);
                    let section = rail_outline_distance([z, -y], &oracle);
                    // The section hands over to the tube on a ramp, from the
                    // tube's pad past the bound to two bounds — or under the
                    // ceiling, off its path (one mirrored lobe can be).
                    let (held, r) = (y.hypot(z) - bound, y.hypot(z));
                    let from = 1.25 * bound;
                    let x = ((r - from) / (2.0 * bound - from)).clamp(0.0, 1.0);
                    let ramp = x * x * (3.0 - 2.0 * x);
                    let want = if rail.centre > 0.0 {
                        under_ceiling(section, held, r, bound)
                    } else {
                        held.max(section + (held - section) * ramp)
                    };
                    worst = worst.max((got - want).abs());
                    assert!(
                        (got - want).abs() <= NEAR_BAR,
                        "case {k} (sides {sides} mirror {mirror} inner {inner}) round {round} \
                         profile {profile}: at ({y}, {z}) walk {got} vs oracle {want}"
                    );
                }
            }
        }
    }
    assert!(arcs_seen > 1000, "the cases pack arcs: {arcs_seen}");
    println!("worst |rounded section - oracle|: {worst:e} over {arcs_seen} arcs");
}

#[test]
fn a_rounded_tip_is_a_circle_and_a_chamfered_one_its_chord() {
    // A star's tip: the side leaves the lobe's axis at `alpha`.
    let valley = [
        0.5 * (std::f64::consts::PI / 5.0).cos(),
        0.5 * (std::f64::consts::PI / 5.0).sin(),
    ];
    let side = (1.0 - valley[0]).hypot(valley[1]);
    let alpha = valley[1].atan2(1.0 - valley[0]);
    let round = 0.1;
    assert!(round / alpha.tan() < 0.5 * side, "the fillet fits the side");
    // The arc's centre is on the axis, `round / sin(alpha)` in from the tip.
    let centre = 1.0 - round / alpha.sin();
    let rows = long_straight(vec![], 5, 0.5, true, round, 0).rows();
    for k in 0..=40 {
        // Round the arc, and off it: the field is the circle's.
        let at = (std::f64::consts::FRAC_PI_2 - alpha) * (f64::from(k) / 20.0 - 1.0) * 0.98;
        for off in [-0.05, 0.0, 0.03] {
            let (z, y) = (centre + (round + off) * at.cos(), -(round + off) * at.sin());
            let got = rail_at([0.0, y, z], 1.0, &rows);
            assert!(
                (got - off).abs() <= NEAR_BAR,
                "on the tip's arc at {at}: {got} for {off}"
            );
        }
    }
    // The tip itself stands off the arc by what the fillet took.
    let tip = rail_at([0.0, 0.0, 1.0], 1.0, &rows);
    assert!(
        (tip - round * (1.0 / alpha.sin() - 1.0)).abs() <= NEAR_BAR,
        "the tip: {tip}"
    );
    // A chamfer: the chord between the arc's two ends, square to the axis.
    let rows = long_straight(vec![], 5, 0.5, true, round, 1).rows();
    let cut = round / alpha.tan() * alpha.cos();
    let tip = rail_at([0.0, 0.0, 1.0], 1.0, &rows);
    assert!(
        (tip - cut).abs() <= NEAR_BAR,
        "a chamfered tip: {tip} for {cut}"
    );
    // Sharp / soft / tight: a tighter arc, the tighter the nearer the tip.
    let mut last = round * (1.0 / alpha.sin() - 1.0);
    for (profile, share) in [(3, 0.825_197_9), (2, 0.636_414_3), (4, 0.331_983_8)] {
        let rows = long_straight(vec![], 5, 0.5, true, round, profile).rows();
        let tip = rail_at([0.0, 0.0, 1.0], 1.0, &rows);
        let want = share * round * (1.0 / alpha.sin() - 1.0);
        assert!(
            (tip - want).abs() <= NEAR_BAR,
            "profile {profile}: {tip} for {want}"
        );
        assert!(tip < last, "profile {profile} is tighter");
        last = tip;
    }
    // A radius no corner can take: each is held to half its side.
    let rows = long_straight(vec![], 5, 0.5, true, 1e6, 0).rows();
    let held = 0.5 * side * alpha.tan();
    let tip = rail_at([0.0, 0.0, 1.0], 1.0, &rows);
    assert!(
        (tip - held * (1.0 / alpha.sin() - 1.0)).abs() <= NEAR_BAR,
        "held: {tip}"
    );
}

#[test]
fn rows_carry_the_arcs_after_the_straight_edges() {
    // No rounding: the rows a section always had, to the bit.
    let sharp = long_straight(vec![], 5, 0.5, true, 0.0, 0).rows();
    for fx in [
        long_straight(vec![], 5, 0.5, true, 1e-7, 0),
        long_straight(vec![], 5, 0.5, true, -1.0, 0),
        long_straight(vec![], 5, 0.5, true, f64::NAN, 3),
    ] {
        assert_eq!(fx.rows(), sharp);
    }
    let rail = decode_rows(&sharp);
    assert_eq!(
        rail.edges.len(),
        3,
        "a mirrored star's sector: its side and one beyond either end"
    );
    assert_eq!(sharp[2 + 3 + 1][3], 0.0, "no arcs");
    // A rounded star: the three sides, and an arc at the tip and the valley.
    let round = long_straight(vec![], 5, 0.5, true, 0.1, 0).rows();
    let rail = decode_rows(&round);
    assert_eq!(rail.edges.len(), 3 + 2 * 2);
    assert_eq!(round[2 + 7 + 1][3], 2.0, "two arcs");
    assert_eq!(round.len(), sharp.len() + 4);
    for arc in rail.edges[3..].chunks(2) {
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
        assert!(r > 0.05 && arc[1][3] == 0.0);
    }
    // Everything else of the rail is what it was: its header, its group's
    // box (but for the number of arcs, in the upper row) and its pieces.
    assert_eq!(round[0], sharp[0]);
    assert_eq!(round[9], sharp[5]);
    assert_eq!(round[10][..3], sharp[6][..3]);
    assert_eq!(round[11..], sharp[7..]);
    // A chamfer packs no arc: its chord is a straight edge.
    let chamfer = long_straight(vec![], 5, 0.5, true, 0.1, 1).rows();
    assert_eq!(decode_rows(&chamfer).edges.len(), 5);
    assert_eq!(chamfer[2 + 5 + 1][3], 0.0);
    // The widest section still fits the kernels' walk: a line of the most
    // points a sector keeps, three sectors of it.
    let wild: Vec<[f64; 2]> = (0..=200)
        .map(|k| {
            [
                f64::from(k) / 200.0,
                0.5 + 0.45 * (f64::from(k) * 0.9).sin(),
            ]
        })
        .collect();
    let rows = long_straight(wild, 5, 0.3, false, 0.05, 0).rows();
    let rail = decode_rows(&rows);
    let arcs = rows[2 + rail.edges.len() + 1][3] as usize;
    assert!(
        arcs > 30 && rail.edges.len() - arcs <= 160,
        "{} rows, {arcs} arcs",
        rail.edges.len()
    );
}

#[test]
fn the_display_outline_is_the_rounded_one() {
    let mut rng = Lcg(0x0D15_C0DE);
    let cases = [
        long_straight(vec![], 5, 0.5, true, 0.12, 0),
        long_straight(vec![], 5, 0.5, true, 0.12, 1),
        long_straight(vec![], 8, 0.7, false, 0.3, 0),
        long_straight(
            vec![[0.0, 0.2], [0.5, 1.0], [1.0, 0.2]],
            6,
            0.5,
            false,
            0.08,
            0,
        ),
        long_straight(vec![], 6, (std::f64::consts::PI / 6.0).cos(), true, 0.2, 2),
        long_straight(random_line(&mut rng), 7, 0.6, true, 0.1, 0),
    ];
    for (k, fx) in cases.iter().enumerate() {
        let (outline, coarse) = curve::rail_section_outline(&fx.section());
        let sharp = sharp_outline(fx);
        assert!(
            !coarse && outline.len() > sharp.len(),
            "case {k}: {} points",
            outline.len()
        );
        // It begins on the first lobe's axis and winds outward.
        assert!(
            outline[0][1].abs() < 1e-9 && outline[0][0] > 0.0,
            "case {k}: begins at {:?}",
            outline[0]
        );
        let n = outline.len();
        let area: f64 = (0..n)
            .map(|i| {
                outline[i][0] * outline[(i + 1) % n][1] - outline[(i + 1) % n][0] * outline[i][1]
            })
            .sum();
        assert!(area > 0.0, "case {k}: winds the other way");
        // Its points lie on the rounded outline; a chord strays from an arc
        // by no more than the display's fit.
        let oracle = fine_outline(&sharp, fx.round, fx.profile);
        let rows = fx.rows();
        for i in 0..n {
            let (p, q) = (outline[i], outline[(i + 1) % n]);
            assert!(
                (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-9,
                "case {k}: a point twice"
            );
            let on = rail_outline_distance(p, &oracle).abs();
            assert!(
                on < 2e-7,
                "case {k}: outline point {i} is {on} off the rounded outline"
            );
            let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
            let off = rail_at([0.0, -mid[1], mid[0]], 1.0, &rows).abs();
            assert!(off <= 5.2e-4, "case {k}: a chord strays {off}");
        }
    }
}

/// Rails with a rounded section along paths that bend, twist, taper, loop
/// and turn a mitred corner.
fn rounded_rails() -> Vec<RailFixture> {
    let mut out = Vec::new();
    for (mut fx, round, profile) in [
        (s_curve(), 0.15, 0),
        (twisted(), 0.25, 0),
        (taper(), 0.1, 2),
        (corners(), 0.2, 0),
        (ring(), 0.3, 1),
        (flower(), 0.2, 0),
        (ratchet(), 0.12, 0),
        (gear(), 0.06, 0),
    ] {
        fx.round = round;
        fx.profile = profile;
        out.push(fx);
    }
    out
}

#[test]
fn display_rings_of_a_rounded_rail_lie_on_its_surface() {
    let mut worst = 0.0f64;
    for fx in rounded_rails() {
        let eval = fx.evaluator();
        let (rings, looped) = fx.rings(6);
        assert_eq!(looped, fx.is_cyclic, "{}", fx.name);
        let n = rings[0].len();
        let (sharp, _) = RailFixture {
            round: 0.0,
            ..clone(&fx)
        }
        .rings(6);
        assert!(
            n > sharp[0].len(),
            "{}: a rounded ring has its arcs' points",
            fx.name
        );
        for ring in &rings {
            assert_eq!(ring.len(), n, "{}: rings of one size", fx.name);
            for p in ring {
                let got = eval(*p).abs() / fx.radius;
                worst = worst.max(got);
                assert!(
                    got <= 2e-5,
                    "{}: ring vertex {p:?} reads {got} radii off the surface",
                    fx.name
                );
            }
        }
    }
    println!("worst |field| on a rounded ring vertex: {worst:e} radii");
}

fn clone(fx: &RailFixture) -> RailFixture {
    RailFixture {
        name: fx.name,
        segments: fx.segments.clone(),
        seg_scales: fx.seg_scales.clone(),
        seg_twists: fx.seg_twists.clone(),
        is_cyclic: fx.is_cyclic,
        radius: fx.radius,
        line: fx.line.clone(),
        sides: fx.sides,
        inner: fx.inner,
        mirror: fx.mirror,
        round: fx.round,
        profile: fx.profile,
        joints: fx.joints.clone(),
    }
}

#[test]
fn a_rounded_rail_is_one_lipschitz_and_continuous() {
    let mut steepest = 0.0f64;
    for (k, fx) in rounded_rails().iter().enumerate() {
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
                    "{} #{k}: |f(a)-f(b)| = {} over |a-b| = {gap} at {a:?} ({fa} / {fb})",
                    fx.name,
                    (fa - fb).abs()
                );
            }
        }
    }
    println!("steepest sampled slope of a rounded rail: {steepest}");
}

#[test]
fn the_prims_rounding_is_the_sections_in_section_radii() {
    assert_eq!(curve::rail_section_round(0.05, 0.25), 0.2);
    assert_eq!(curve::rail_section_round(0.05, -0.25), 0.2);
    for (rounding, radius) in [(0.0, 0.25), (-1.0, 0.25), (0.05, 0.0), (f64::NAN, 0.25)] {
        assert_eq!(curve::rail_section_round(rounding, radius), 0.0);
    }
}
