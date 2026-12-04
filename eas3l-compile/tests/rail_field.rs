//! The CURVE_RAIL field: `eas3l_compile::curve::rail_buffer` rows walked by
//! `eas3l_sdf::primitives::sd_curve_rail`.
//!
//! The rail is a closed section swept along a path, the union of the path's
//! pieces. Pinned here against oracles that share no code with the kernel:
//!
//! * the section the kernel folds a sample into one sector for is the whole
//!   outline's distance (a plain polygon walk);
//! * a straight rail is the exact prism, flat ends included;
//! * the walk returns the minimum over every piece of the piece's value as
//!   the field is DEFINED (a dense scan for the foot, the frame as the
//!   rotation it is, the outline unfolded);
//! * the display rings (`rail_rings`) lie on the field's surface, and the
//!   field never reads more than the distance to a dense cloud of them: it
//!   is conservative, twisted, scaled and bent;
//! * it is 1-Lipschitz and continuous, and a joint leaves no sheet inside.
//!
//! The builder's own promises (frames that agree across joints and come home
//! round a loop, the stretch bound, the reach, rows within budget) are
//! pinned after that.

mod rail_fixtures;

use eas3l_compile::curve::{self, rail_outline_distance, RailSection};
use eas3l_sdf::primitives::sd_curve_rail;
use rail_fixtures::{
    band_points, bbox_points, cross, decode_rows, dist, dot, fixtures, norm, sub, under_ceiling,
    unit, Decoded, Lcg, RailFixture, RowPiece,
};

/// The field with no rounding of its ends.
fn rail_at(p: [f64; 3], radius: f64, rows: &[[f64; 4]]) -> f64 {
    sd_curve_rail(p, radius, 0.0, 0.0, 0.0, rows)
}

/// Bars on `|walk - oracle|`, relative to `1 + |oracle|`. Where the section
/// is what the field reads the walk is the oracle to the f32 rows' rounding
/// (measured 3e-7); where the tube bound has taken over, the tube's own far
/// bar.
const NEAR_BAR: f64 = 2e-6;
/// The kernels' `RAIL_TUBE_PAD`, written out (the oracle shares no code).
const TUBE_PAD: f64 = 0.25;
const FAR_BAR: f64 = 2e-4;

/// The section's hand-over to the tube: a smoothstep from `RAMP_FROM`
/// bounds (the tube's pad past the bound) to two, of the distance to the
/// centre line.
fn ramp(to_line: f64, bound: f64) -> f64 {
    let from = (1.0 + TUBE_PAD) * bound;
    let x = ((to_line - from) / (2.0 * bound - from)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

// --- the section ---------------------------------------------------------------

/// A long straight rail of radius 1 along X: at `x` near 0 the field is the
/// section at `(z, -y)` — the frame of a level path is (Z, -Y) — held under
/// its bound and over the tube.
fn long_straight(line: Vec<[f64; 2]>, sides: u32, inner: f64, mirror: bool) -> RailFixture {
    let mut fx = RailFixture::plain(
        "long",
        vec![rail_fixtures::straight([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0])],
        false,
        1.0,
    );
    fx.line = line;
    fx.sides = sides;
    fx.inner = inner;
    fx.mirror = mirror;
    fx
}

fn random_line(rng: &mut Lcg) -> Vec<[f64; 2]> {
    let n = (rng.next_f64() * 5.0) as usize;
    let mut line = vec![[0.0, 1.0]];
    for k in 0..n {
        // Mostly forward, sometimes doubling back: the widget allows both.
        let x = (k as f64 + rng.range(-0.3, 1.3)) / n as f64;
        line.push([x.clamp(0.0, 1.0), rng.next_f64()]);
    }
    line.push([1.0, 0.0]);
    line
}

#[test]
fn folded_section_is_the_whole_outline() {
    let mut rng = Lcg(0x005E_C710);
    let mut cases: Vec<RailFixture> = vec![
        long_straight(vec![], 5, 0.5, true),
        long_straight(vec![], 5, 0.5, false),
        long_straight(vec![], 3, (std::f64::consts::PI / 3.0).cos(), true),
        long_straight(vec![], 2, 0.3, true),
        long_straight(vec![], 2, 0.3, false),
        long_straight(vec![], 7, 0.0, true),
        long_straight(
            vec![[0.0, 1.0], [0.3, 0.2], [0.7, 0.9], [1.0, 0.0]],
            1,
            0.4,
            true,
        ),
    ];
    for sides in 1..=9u32 {
        for mirror in [true, false] {
            for _ in 0..3 {
                cases.push(long_straight(
                    random_line(&mut rng),
                    sides,
                    rng.range(0.0, 0.95),
                    mirror,
                ));
            }
        }
    }
    let mut worst = 0.0f64;
    for (k, fx) in cases.iter().enumerate() {
        let rows = fx.rows();
        let (outline, _) = curve::rail_section_outline(&fx.section());
        let rail = decode_rows(&rows);
        let bound = rail.pieces[0].bound;
        for _ in 0..600 {
            let (x, y, z) = (
                rng.range(-0.5, 0.5),
                rng.range(-1.7, 1.7),
                rng.range(-1.7, 1.7),
            );
            let got = rail_at([x, y, z], 1.0, &rows);
            let section = rail_outline_distance([z, -y], &outline);
            let (held, r) = (y.hypot(z) - bound, y.hypot(z));
            // (One lobe, mirrored, can leave the centre outside it.)
            let want = if rail.centre > 0.0 {
                under_ceiling(section, held, r, bound)
            } else {
                held.max(section + (held - section) * ramp(r, bound))
            };
            worst = worst.max((got - want).abs());
            assert!(
                (got - want).abs() <= NEAR_BAR,
                "case {k} (sides {} mirror {}): at ({y}, {z}) walk {got} vs outline {want}",
                fx.sides,
                fx.mirror
            );
        }
        // The centre line itself, and a hair off it.
        for p in [[0.1, 0.0, 0.0], [0.1, 1e-9, -1e-9]] {
            let got = rail_at(p, 1.0, &rows);
            let want = rail_outline_distance([p[2], -p[1]], &outline);
            assert!(
                (got - want).abs() <= NEAR_BAR,
                "case {k}: on the centre line walk {got} vs outline {want}"
            );
        }
    }
    println!("worst |folded section - outline|: {worst:e}");
}

#[test]
fn default_section_is_the_five_pointed_star() {
    let (outline, coarse) = curve::rail_section_outline(&RailSection::STAR);
    assert!(!coarse);
    assert_eq!(outline.len(), 10);
    for (k, p) in outline.iter().enumerate() {
        let angle = std::f64::consts::PI * k as f64 / 5.0;
        let r = if k % 2 == 0 { 1.0 } else { 0.5 };
        assert!(
            (p[0] - r * angle.cos()).abs() < 1e-12 && (p[1] - r * angle.sin()).abs() < 1e-12,
            "vertex {k}: {p:?}"
        );
    }
    // The straight line at an inner radius of cos(pi / sides) is the regular
    // polygon: its valley points are the middles of its sides.
    let inner = (std::f64::consts::PI / 6.0).cos();
    let (hexagon, _) = curve::rail_section_outline(&RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &[],
        sides: 6,
        inner,
        mirror: true,
        round: 0.0,
        profile: 0,
        joints: &[],
    });
    for p in [[0.3, 0.2], [0.9, 0.1], [-0.2, 0.95], [0.0, 0.0]] {
        let apothem = (0..6)
            .map(|k| {
                let a = std::f64::consts::PI / 6.0 + std::f64::consts::PI / 3.0 * f64::from(k);
                p[0] * a.cos() + p[1] * a.sin() - inner
            })
            .fold(f64::NEG_INFINITY, f64::max);
        let got = rail_outline_distance(p, &hexagon);
        // (The apothem form is the exact distance inside and by a side.)
        if apothem <= 0.0 {
            assert!((got - apothem).abs() < 1e-12, "{p:?}: {got} vs {apothem}");
        }
    }
}

#[test]
fn the_lines_square_is_laid_on_the_stars_edge() {
    let mut rng = Lcg(0x5EC7_10A7);
    for sides in 1..=9u32 {
        for mirror in [true, false] {
            if sides == 1 && !mirror {
                continue;
            }
            let inner = rng.range(0.05, 0.95);
            let span = if mirror {
                std::f64::consts::PI / f64::from(sides)
            } else {
                std::f64::consts::TAU / f64::from(sides)
            };
            let spec = |line: &[[f64; 2]]| {
                curve::rail_section_outline(&RailSection {
                    keep_height: false,
                    smooth: 0.0,
                    line,
                    sides,
                    inner,
                    mirror,
                    round: 0.0,
                    profile: 0,
                    joints: &[],
                })
                .0
            };
            // Any line: inside the unit circle, and its two ends on the
            // lobe's axis and on the sector's far side at their own radii.
            let line = random_line(&mut rng);
            let (y0, y1) = (line[0][1], line[line.len() - 1][1]);
            let outline = spec(&line);
            for p in &outline {
                assert!(
                    p[0].hypot(p[1]) <= 1.0 + 1e-9,
                    "sides {sides}: {p:?} outside"
                );
            }
            let first = outline[0];
            assert!(
                first[1].abs() < 1e-9 && (first[0] - (inner + y0 * (1.0 - inner))).abs() < 1e-9,
                "sides {sides} mirror {mirror}: the line starts at {first:?}"
            );
            let want = inner + y1 * (1.0 - inner);
            assert!(
                outline.iter().any(|p| {
                    (p[0] - want * span.cos()).abs() < 1e-6
                        && (p[1] - want * span.sin()).abs() < 1e-6
                }),
                "sides {sides} mirror {mirror}: no point at radius {want} on the far axis"
            );
            if span > std::f64::consts::FRAC_PI_2 + 1e-9 {
                continue;
            }
            // The diagonal, however finely it is sampled: the star's
            // straight side, its two ends only.
            let diagonal: Vec<[f64; 2]> = (0..=50)
                .map(|k| [f64::from(k) / 50.0, 1.0 - f64::from(k) / 50.0])
                .collect();
            let (sampled, star) = (spec(&diagonal), spec(&[]));
            assert_eq!(sampled.len(), star.len(), "sides {sides} mirror {mirror}");
            for (a, b) in sampled.iter().zip(&star) {
                assert!((a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
            }
            // A point over the diagonal is outside the star, one under it
            // inside: the square is the right way up.
            let over = spec(&[[0.0, 1.0], [0.5, 0.9], [1.0, 0.0]]);
            let under = spec(&[[0.0, 1.0], [0.5, 0.1], [1.0, 0.0]]);
            assert!(rail_outline_distance(over[1], &star) > 0.0, "sides {sides}");
            assert!(
                rail_outline_distance(under[1], &star) < 0.0,
                "sides {sides}"
            );
        }
    }
}

#[test]
fn a_curved_line_keeps_few_points_and_a_straight_one_its_ends() {
    // A quarter circle sampled 200 times: thinned to what the fit needs.
    let arc: Vec<[f64; 2]> = (0..=200)
        .map(|k| {
            let a = std::f64::consts::FRAC_PI_2 * f64::from(k) / 200.0;
            [a.sin(), a.cos()]
        })
        .collect();
    let spec = RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &arc,
        sides: 4,
        inner: 0.4,
        mirror: true,
        round: 0.0,
        profile: 0,
        joints: &[],
    };
    let (outline, coarse) = curve::rail_section_outline(&spec);
    let per_sector = outline.len() / 4 / 2 + 1;
    assert!(!coarse);
    assert!(
        (4..=curve::RAIL_SECTION_POINTS).contains(&per_sector),
        "a quarter circle kept {per_sector} points"
    );
    // A straight line sampled 200 times: its two ends.
    let straight: Vec<[f64; 2]> = (0..=200)
        .map(|k| {
            let t = f64::from(k) / 200.0;
            [t, 1.0 - t]
        })
        .collect();
    let mut spec = spec;
    spec.line = &straight;
    // The square's diagonal is the star's straight side: its two ends.
    let (two, coarse) = curve::rail_section_outline(&spec);
    assert!(!coarse);
    assert_eq!(two.len(), 8);
    let (star, _) = curve::rail_section_outline(&RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &[],
        ..spec
    });
    for (a, b) in two.iter().zip(&star) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }
    // A line that wiggles past any fit is thinned to the cap, and says so.
    let mut rng = Lcg(7);
    let wild: Vec<[f64; 2]> = (0..=400)
        .map(|k| [f64::from(k) / 400.0, rng.next_f64()])
        .collect();
    spec.line = &wild;
    let (outline, coarse) = curve::rail_section_outline(&spec);
    assert!(coarse);
    assert!(outline.len() / 4 / 2 < curve::RAIL_SECTION_POINTS);
}

// --- the field -----------------------------------------------------------------

/// Sample points that matter: the padded box, the surface band, the centre
/// line itself and far away.
fn probe_points(fx: &RailFixture, seed: u64) -> Vec<[f64; 3]> {
    let mut pts = bbox_points(fx, 300, seed);
    pts.extend(band_points(fx, 400, seed ^ 0x11));
    let mut rng = Lcg(seed ^ 0x22);
    for seg in &fx.segments {
        for _ in 0..6 {
            let c = rail_fixtures::eval_bezier(seg, rng.next_f64());
            pts.push(c);
            pts.push([c[0] + 1e-7, c[1] - 1e-7, c[2] + 1e-7]);
        }
    }
    let (lo, hi) = fx.bounds(2.0);
    for _ in 0..40 {
        pts.push([
            rng.range(lo[0] - 20.0, hi[0] + 20.0),
            rng.range(lo[1] - 20.0, hi[1] + 20.0),
            rng.range(lo[2] - 20.0, hi[2] + 20.0),
        ]);
    }
    pts
}

#[test]
fn straight_rail_is_the_prism_with_flat_ends() {
    let fx = rail_fixtures::straight_star();
    let rows = fx.rows();
    let (outline, _) = curve::rail_section_outline(&fx.section());
    let bound = fx.radius * decode_rows(&rows).pieces[0].bound;
    for p in probe_points(&fx, 0x51DE) {
        let got = rail_at(p, fx.radius, &rows);
        let section =
            fx.radius * rail_outline_distance([p[2] / fx.radius, -p[1] / fx.radius], &outline);
        let past = p[0].abs() - 1.0;
        // The exact distance to a prism: the extrusion of an exact 2D one.
        let prism = section.max(past).min(0.0) + section.max(0.0).hypot(past.max(0.0));
        let to_line = (p[1] * p[1] + p[2] * p[2] + past.max(0.0).powi(2)).sqrt();
        // Past an end the tube is capped by the end's plane (the lid).
        let lid = if past > 0.0 {
            past.hypot((p[1].hypot(p[2]) - bound).max(0.0))
        } else {
            f64::NEG_INFINITY
        };
        let held = (to_line - bound).max(lid);
        let want = held.max(prism + (held - prism) * ramp(to_line, bound));
        assert!(
            (got - want).abs() <= NEAR_BAR * (1.0 + want.abs()),
            "p={p:?}: rail {got} vs prism {want}"
        );
        // Never more than the distance, and the distance itself by the
        // surface.
        assert!(got <= prism + 1e-6);
        if prism.abs() < 0.5 * fx.radius && to_line < (1.0 + TUBE_PAD) * bound {
            assert!((got - prism).abs() <= 1e-6, "p={p:?}: {got} vs {prism}");
        }
    }
    // A flat end is flat: on the axis the field is the distance to its plane,
    // however far past it (a bound and two bounds out included: the tube
    // alone read a whole bound short there).
    for past in [1e-4, 0.05, 0.2, 0.45, 0.75, 3.0] {
        let got = rail_at([1.0 + past, 0.0, 0.0], fx.radius, &rows);
        assert!((got - past).abs() <= 1e-6, "past the end by {past}: {got}");
        let got = rail_at([-1.0 - past, 0.0, 0.0], fx.radius, &rows);
        assert!(
            (got - past).abs() <= 1e-6,
            "past the start by {past}: {got}"
        );
    }
    for past in [1e-4, 0.05, 0.2] {
        let got = rail_at([-1.0 + past, 0.0, 0.0], fx.radius, &rows);
        assert!(
            (got + past.min(0.5 * fx.radius)).abs() <= 1e-6,
            "inside the end by {past}: {got}"
        );
    }
}

/// The closest parameter of `p` on `piece`: a dense scan, then golden-section
/// refinement round its best sample. An end stays exactly the end.
fn foot(piece: &RowPiece, p: [f64; 3]) -> f64 {
    const N: usize = 512;
    let h = |t: f64| dist(p, piece.point(t));
    let vals: Vec<f64> = (0..=N).map(|i| h(i as f64 / N as f64)).collect();
    let best = (0..=N)
        .min_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap();
    // An end is the foot when the distance still falls toward it.
    let toward = |t: f64, sign: f64| sign * dot(sub(p, piece.point(t)), piece.velocity(t));
    if best == 0 && toward(0.0, 1.0) <= 0.0 {
        return 0.0;
    }
    if best == N && toward(1.0, 1.0) >= 0.0 {
        return 1.0;
    }
    let (mut a, mut b) = (
        best.saturating_sub(1) as f64 / N as f64,
        (best + 1).min(N) as f64 / N as f64,
    );
    const G: f64 = 0.618_033_988_749_894_9;
    for _ in 0..70 {
        let (x1, x2) = (b - G * (b - a), a + G * (b - a));
        if h(x1) < h(x2) {
            b = x2;
        } else {
            a = x1;
        }
    }
    0.5 * (a + b)
}

/// One piece's value as the field is defined (see `sd_curve_rail`), from
/// the decoded rows and the UNFOLDED outline.
fn piece_value(
    piece: &RowPiece,
    rail: &Decoded,
    outline: &[[f64; 2]],
    p: [f64; 3],
    radius: f64,
) -> f64 {
    let t = foot(piece, p);
    let d = sub(p, piece.point(t));
    let (u, v) = (dot(d, piece.normal(t)), dot(d, piece.binormal(t)));
    let scale_at = |t: f64| radius * piece.scale(t).max(1e-6);
    let bound = radius * piece.bound;
    let ends = [(0.0, -1.0), (1.0, 1.0)];
    let past: Vec<f64> = ends
        .iter()
        .map(|&(at, sign)| sign * dot(sub(p, piece.point(at)), piece.tangent(at)))
        .collect();
    // Past a smooth joint the section is read with the scale and the twist
    // carried ON along the path at the end's own rates: to where the foot
    // would be on the piece's cubic carried on (the one Newton step past
    // the end), as far as the piece's bound along the path.
    let mut on = 0.0;
    for (k, &(at, sign)) in ends.iter().enumerate() {
        let smooth = !piece.cap[k] && piece.lean[k] == [0.0, 0.0];
        if !(smooth && t == at && past[k] > 0.0) {
            continue;
        }
        let v1 = piece.velocity(at);
        let mut v2 = [0.0; 3];
        for i in 0..3 {
            v2[i] = 2.0 * piece.c2[i] + 6.0 * at * piece.c3[i];
        }
        let vv = dot(v1, v1);
        let den = vv - dot(d, v2);
        if den > 1e-4 * vv {
            on = sign * (sign * dot(d, v1) / den).clamp(0.0, bound / vv.sqrt());
        }
    }
    let slope = |c: &[f64; 4]| c[1] + t * (2.0 * c[2] + 3.0 * t * c[3]);
    let scale = radius * (piece.scale(t) + on * slope(&piece.scale)).max(1e-6);
    let (sin, cos) = (piece.twist(t) + on * slope(&piece.twist)).sin_cos();
    let mut g = scale
        * rail_outline_distance(
            [(u * cos + v * sin) / scale, (v * cos - u * sin) / scale],
            outline,
        );

    // The flat ends first: a slab.
    let mut slab = f64::NEG_INFINITY;
    for (k, &(at, _)) in ends.iter().enumerate() {
        if piece.cap[k] {
            slab = slab.max(if t == at { past[k] } else { past[k].min(0.0) });
        }
    }
    if slab > f64::NEG_INFINITY {
        g = g.max(slab).min(0.0) + g.max(0.0).hypot(slab.max(0.0));
    }
    // Then the joints' planes.
    for (k, &(at, _)) in ends.iter().enumerate() {
        if piece.cap[k] {
            continue;
        }
        let h = piece.lean[k];
        let sin2 = h[0] * h[0] + h[1] * h[1];
        if sin2 == 0.0 {
            if t == at && past[k] > 0.0 {
                g = g.max(past[k]);
            }
            continue;
        }
        let rel = sub(p, piece.point(at));
        let lean = dot(rel, piece.normal(at)) * h[0] + dot(rel, piece.binormal(at)) * h[1];
        let cos_half = (1.0 - sin2).sqrt();
        let beyond = past[k] * cos_half - lean;
        if beyond > 0.0 {
            g = g.max(beyond);
        }
        if sin2 > 0.75 && past[k] > 0.0 {
            let sin_half = sin2.sqrt();
            g = g.max(past[k] * sin_half + lean / sin_half * cos_half - 2.0 * scale_at(at));
        }
    }
    // The tube the value is held over stands off the surface, by the
    // stretch: three sixteenths of the bound at the most stretched.
    let tube = bound * (1.0 + TUBE_PAD * (1.0 - rail.inv_lip).max(0.0));
    // Past a flat end, the lid: the distance to the cylinder round the end's
    // tangent as wide as the tube and the control polygon's stray from that
    // tangent, capped by the end's plane — read scaled by the stretch near
    // the surface and less the tube's pad further out.
    let hull = [
        piece.point(0.0),
        [
            piece.p0[0] + piece.c1[0] / 3.0,
            piece.p0[1] + piece.c1[1] / 3.0,
            piece.p0[2] + piece.c1[2] / 3.0,
        ],
        [
            piece.p0[0] + (piece.c2[0] + 2.0 * piece.c1[0]) / 3.0,
            piece.p0[1] + (piece.c2[1] + 2.0 * piece.c1[1]) / 3.0,
            piece.p0[2] + (piece.c2[2] + 2.0 * piece.c1[2]) / 3.0,
        ],
        piece.point(1.0),
    ];
    let off_line = |x: [f64; 3], at: [f64; 3], dir: [f64; 3]| {
        let rel = sub(x, at);
        norm(sub(
            rel,
            [
                dir[0] * dot(rel, dir),
                dir[1] * dot(rel, dir),
                dir[2] * dot(rel, dir),
            ],
        ))
    };
    let mut lid = f64::NEG_INFINITY;
    for (k, &(at, _)) in ends.iter().enumerate() {
        if piece.cap[k] && past[k] > 0.0 {
            let (end, dir) = (piece.point(at), piece.tangent(at));
            let stray = hull
                .iter()
                .map(|&c| off_line(c, end, dir))
                .fold(0.0, f64::max);
            lid = lid.max(past[k].hypot((off_line(p, end, dir) - tube - stray).max(0.0)));
        }
    }
    let lid = lid.min((lid * rail.inv_lip).max(lid - (tube - bound)));
    let held = (norm(d) - tube).max(lid);
    // The section hands over to that on a ramp, from the tube's pad past
    // the bound to two bounds.
    let near = g * rail.inv_lip;
    if rail.centre > 0.0 {
        // Or under the ceiling, for a section off its path.
        return lid.max(under_ceiling(near, norm(d) - tube, norm(d), bound));
    }
    held.max(near + (held - near) * ramp(norm(d), bound))
}

fn defined_field(rail: &Decoded, outline: &[[f64; 2]], p: [f64; 3], radius: f64) -> f64 {
    rail.pieces
        .iter()
        .map(|pc| piece_value(pc, rail, outline, p, radius))
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn walk_is_the_minimum_over_every_piece_as_defined() {
    let (mut worst_near, mut worst_far) = (0.0f64, 0.0f64);
    for (k, fx) in fixtures().iter().enumerate() {
        let rows = fx.rows();
        let rail = decode_rows(&rows);
        let (outline, _) = curve::rail_section_outline(&fx.section());
        let near = 0.9 * fx.radius * fx.max_scale();
        for p in probe_points(fx, 0xA11CE + k as u64) {
            let got = rail_at(p, fx.radius, &rows);
            let want = defined_field(&rail, &outline, p, fx.radius);
            let err = (got - want).abs() / (1.0 + want.abs());
            let (worst, bar) = if want.abs() <= near {
                (&mut worst_near, NEAR_BAR)
            } else {
                (&mut worst_far, FAR_BAR)
            };
            *worst = worst.max(err);
            assert!(
                err <= bar,
                "{} #{k}: p={p:?} walk={got} defined={want} err={err:e}",
                fx.name
            );
        }
    }
    println!("worst relative |walk - defined|: near {worst_near:e}, far {worst_far:e}");
}

/// A dense cloud of surface points: the display rings at a fine step, each
/// ring's edges subdivided, and the faces between neighbouring rings filled
/// in until their points are no further apart than `spacing` along the
/// path. (A piece that is straight and plain has its two end rings only,
/// and the faces between them are its surface.)
fn surface_cloud(fx: &RailFixture, steps: usize, per_edge: usize, spacing: f64) -> Vec<[f64; 3]> {
    let (rings, looped) = fx.rings(steps);
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let count = if looped { rings.len() } else { rings.len() - 1 };
    let mut cloud = Vec::new();
    for r in 0..=count {
        let (ring, next) = (&rings[r % rings.len()], &rings[(r + 1) % rings.len()]);
        let n = ring.len();
        let gap = (0..n)
            .map(|i| dist(ring[i], next[i]))
            .fold(0.0f64, f64::max);
        let fill = if r == count {
            1
        } else {
            (gap / spacing).ceil().max(1.0) as usize
        };
        for layer in 0..fill {
            let s = layer as f64 / fill as f64;
            for i in 0..n {
                let a = mix(ring[i], next[i], s);
                let b = mix(ring[(i + 1) % n], next[(i + 1) % n], s);
                for k in 0..per_edge {
                    cloud.push(mix(a, b, k as f64 / per_edge as f64));
                }
            }
        }
    }
    cloud
}

#[test]
fn display_rings_lie_on_the_surface() {
    let mut worst = 0.0f64;
    for fx in fixtures() {
        if fx.name == "fat_s" {
            // Folded: ring points on the inside of its bends are inside the
            // neighbouring sections.
            continue;
        }
        let eval = fx.evaluator();
        let (rings, looped) = fx.rings(6);
        assert_eq!(looped, fx.is_cyclic, "{}", fx.name);
        assert!(rings.len() >= 2, "{}", fx.name);
        let n = rings[0].len();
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
    println!("worst |field| on a ring vertex: {worst:e} radii");
}

#[test]
fn field_never_reads_more_than_the_distance() {
    for (k, fx) in fixtures().iter().enumerate() {
        let eval = fx.evaluator();
        // How far apart the cloud's points are, at most.
        let step = 0.05 * fx.radius;
        let cloud = surface_cloud(fx, 48, 12, step);
        let mut tight = (0.0f64, 0usize);
        for p in probe_points(fx, 0xC10D + k as u64) {
            let got = eval(p);
            let to_cloud = cloud
                .iter()
                .map(|c| dist(p, *c))
                .fold(f64::INFINITY, f64::min);
            // The cloud holds the solid's surface but for the middle of its
            // flat ends, so a sample's distance to it is at least its
            // distance to the surface: the field may not pass it, inside or
            // out.
            assert!(
                got.abs() <= to_cloud + step + 1e-6,
                "{} #{k}: p={p:?} reads {got}, the surface is within {to_cloud}",
                fx.name
            );
            if got > 0.0 && to_cloud < 0.6 * fx.radius && to_cloud > 0.05 * fx.radius {
                tight = (tight.0 + got / to_cloud, tight.1 + 1);
            }
        }
        println!(
            "{:<10} field / distance near the surface, outside: {:.3} (over {})",
            fx.name,
            tight.0 / tight.1.max(1) as f64,
            tight.1
        );
    }
}

// --- past a flat end ----------------------------------------------------------

/// An open fixture's two flat ends: `(the end, its outward unit tangent)`.
fn flat_ends(fx: &RailFixture) -> Vec<([f64; 3], [f64; 3])> {
    if fx.is_cyclic {
        return Vec::new();
    }
    let (a, b) = (fx.segments[0], fx.segments[fx.segments.len() - 1]);
    vec![(a[0], unit(sub(a[0], a[1]))), (b[3], unit(sub(b[3], b[2])))]
}

/// The surface cloud with the two flat ends filled in too: each end ring
/// fanned from its middle.
fn closed_cloud(fx: &RailFixture, spacing: f64) -> Vec<[f64; 3]> {
    let mut cloud = surface_cloud(fx, 48, 12, spacing);
    let (rings, looped) = fx.rings(48);
    if looped {
        return cloud;
    }
    for ring in [&rings[0], &rings[rings.len() - 1]] {
        let n = ring.len() as f64;
        let mut mid = [0.0; 3];
        for p in ring.iter() {
            for (m, c) in mid.iter_mut().zip(p) {
                *m += c / n;
            }
        }
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let rows = (dist(mid, a).max(dist(mid, b)) / spacing).ceil().max(1.0) as usize;
            for r in 0..=rows {
                let s = r as f64 / rows as f64;
                let (pa, pb) = (
                    [0, 1, 2].map(|k| mid[k] + (a[k] - mid[k]) * s),
                    [0, 1, 2].map(|k| mid[k] + (b[k] - mid[k]) * s),
                );
                let cols = (dist(pa, pb) / spacing).ceil().max(1.0) as usize;
                for c in 0..=cols {
                    let u = c as f64 / cols as f64;
                    cloud.push([0, 1, 2].map(|k| pa[k] + (pb[k] - pa[k]) * u));
                }
            }
        }
    }
    cloud
}

/// Past a flat end the tube alone read a whole bound short of the distance
/// on the end's axis (a round end's reading); the lid reads the distance to
/// the end's plane there, as far out as any sample goes — on a plain rail
/// exactly, on a stretched one less the tube's pad — and never more than the
/// distance anywhere past the end, on or off the axis, bent, twisted or
/// tapered.
#[test]
fn past_a_flat_end_the_field_reads_its_distance() {
    for (k, fx) in fixtures().iter().enumerate() {
        let ends = flat_ends(fx);
        if ends.is_empty() {
            continue;
        }
        let eval = fx.evaluator();
        let rail = decode_rows(&fx.rows());
        let reach = fx.radius * fx.max_scale();
        let step = 0.02 * fx.radius;
        let cloud = closed_cloud(fx, step);
        let (mut worst_axis, mut tight) = (0.0f64, (0.0f64, 0usize));
        for (e, (at, dir)) in ends.iter().enumerate() {
            // Square to the axis: two directions round it.
            let side = unit(cross(
                *dir,
                if dir[2].abs() < 0.9 {
                    [0.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0]
                },
            ));
            let up = cross(*dir, side);
            for s in [0.3, 0.8, 1.2, 1.7, 2.5, 4.0] {
                let p = [0, 1, 2].map(|i| at[i] + dir[i] * s * reach);
                let got = eval(p);
                let want = s * reach;
                // A plain rail reads the distance itself; a stretched one at
                // least the distance less the tube's pad.
                let pad = if rail.inv_lip < 1.0 {
                    TUBE_PAD * (1.0 - rail.inv_lip) * reach
                } else {
                    0.0
                };
                worst_axis = worst_axis.max((want - got) / want);
                assert!(
                    got <= want + 1e-6
                        && got >= want.min(want * rail.inv_lip).max(want - pad) - 1e-6,
                    "{} #{k} end {e}: {s} radii out on the axis reads {got}, the end is {want} away",
                    fx.name
                );
                for off in [0.4, 1.0, 1.6, 2.6] {
                    for turn in 0..6 {
                        let a = std::f64::consts::TAU * (turn as f64 + 0.3 * e as f64) / 6.0;
                        let (c, sn) = (a.cos() * off * reach, a.sin() * off * reach);
                        let q = [0, 1, 2].map(|i| p[i] + side[i] * c + up[i] * sn);
                        let got = eval(q);
                        let to_cloud = cloud
                            .iter()
                            .map(|c| dist(q, *c))
                            .fold(f64::INFINITY, f64::min);
                        assert!(
                            got <= to_cloud + step + 1e-6,
                            "{} #{k} end {e}: q={q:?} reads {got}, the surface is within {to_cloud}",
                            fx.name
                        );
                        if to_cloud > 0.0 {
                            tight = (tight.0 + got / to_cloud, tight.1 + 1);
                        }
                    }
                }
            }
        }
        println!(
            "{:<10} past its ends: worst short on the axis {:.4}, field / distance off it {:.3} (over {})",
            fx.name,
            worst_axis,
            tight.0 / tight.1.max(1) as f64,
            tight.1
        );
    }
}

/// A smooth join reads its operands as far out as its blend reaches: a
/// straight rail lying on a face with its flat end mid-face, blended into
/// the face wider than the rail, makes the fillet of the exact prism past
/// that end — not a terrace with a sharp rim a bound out (0.17 / 0.43 radii
/// high with the tube alone at blends of two / three radii).
#[test]
fn a_blend_past_a_flat_end_is_the_exact_ends_fillet() {
    let mut fx = RailFixture::plain(
        "lying",
        vec![rail_fixtures::straight([-8.0, 0.0, 0.0], [0.0, 0.0, 0.0])],
        false,
        1.0,
    );
    // A polygon of seven, a new Rail's section.
    fx.sides = 7;
    fx.inner = (std::f64::consts::PI / 7.0).cos();
    let rows = fx.rows();
    let (outline, _) = curve::rail_section_outline(&fx.section());
    // The axis 0.3 radii over the face z = 0.
    let lift = 0.3;
    let rail = |p: [f64; 3]| rail_at([p[0], p[1], p[2] - lift], 1.0, &rows);
    let prism = |p: [f64; 3]| {
        let s = rail_outline_distance([p[2] - lift, -p[1]], &outline);
        let past = p[0].max(-8.0 - p[0]);
        s.max(past).min(0.0) + s.max(0.0).hypot(past.max(0.0))
    };
    // The height of the joined surface over (x, y): the first crossing down.
    let height = |f: &dyn Fn([f64; 3]) -> f64, x: f64, y: f64| -> f64 {
        let (mut z, mut prev) = (2.0, f([x, y, 2.0]));
        while z > -0.05 {
            let v = f([x, y, z - 0.02]);
            if v <= 0.0 && prev > 0.0 {
                let (mut lo, mut hi) = (z - 0.02, z);
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    if f([x, y, m]) <= 0.0 {
                        lo = m;
                    } else {
                        hi = m;
                    }
                }
                return 0.5 * (lo + hi);
            }
            prev = v;
            z -= 0.02;
        }
        0.0
    };
    for (k, bar) in [(1.5, 0.01), (2.0, 0.02), (3.0, 0.06)] {
        let walk = |p: [f64; 3]| eas3l_sdf::booleans::op_smooth_union(rail(p), p[2], k);
        let exact = |p: [f64; 3]| eas3l_sdf::booleans::op_smooth_union(prism(p), p[2], k);
        let mut worst = (0.0f64, 0.0, 0.0);
        // Past the end, over its footprint (beside it the side's ramp has
        // its own test), out to past the blend's reach.
        for i in 1..=50 {
            let x = 0.1 * i as f64;
            for j in -10..=10 {
                let y = 0.1 * j as f64;
                let gap = (height(&walk, x, y) - height(&exact, x, y)).abs();
                if gap > worst.0 {
                    worst = (gap, x, y);
                }
            }
        }
        println!(
            "blend {k} radii: worst fillet height off the exact one past the end {:.4} at ({:.1}, {:.1})",
            worst.0, worst.1, worst.2
        );
        assert!(
            worst.0 <= bar,
            "blend {k}: the fillet past the flat end stands {} radii off the exact one at ({}, {})",
            worst.0,
            worst.1,
            worst.2
        );
    }
}

/// Beside the rail the section hands over to the tube on a ramp, not a
/// clamp: a rail standing on its flat end, blended into the face it stands
/// on wider than itself, makes a fillet with no crease round its foot. The
/// clamp read flat from one bound out and the tube a tenth of a radius
/// short off each face of seven: two kinks in every face's fillet, a crease
/// ring. Measured as the kink in the kernel's fillet over the exact
/// prism's, along radial lines: the jump in the slope of their difference
/// from one step (a fiftieth of a radius) to the next — 0.42 with the
/// clamp at a blend of two radii, 0.023 on the ramp, whose smoothstep
/// still bends its difference that much over a step.
/// Bent hard, the field never reads more than the distance either: random
/// level cubics bent unevenly and a straight run that turns a quarter in a
/// radius 1.7 sections wide (a tight hook), against a dense cloud of their
/// surface with the ends filled in, out to eight radii — through the
/// section's ramp to the tube and the lid. (Read past two bounds, a bent
/// piece's section reads up to 0.22 section radii over here: its foot need
/// not be the nearest past its least radius of curvature.)
#[test]
fn a_rail_bent_hard_never_reads_over_the_distance() {
    let mut rng = Lcg(0x91A7);
    let polygon = |fx: &mut RailFixture| {
        fx.sides = 7;
        fx.inner = (std::f64::consts::PI / 7.0).cos();
    };
    let mut cases: Vec<RailFixture> = Vec::new();
    for _ in 0..8 {
        let mut p = [[0.0; 3]; 4];
        for (k, c) in p.iter_mut().enumerate() {
            *c = [k as f64 * rng.range(0.3, 1.2), rng.range(-1.5, 1.5), 0.0];
        }
        let mut fx = RailFixture::plain("level", vec![p], false, rng.range(0.08, 0.25));
        polygon(&mut fx);
        cases.push(fx);
    }
    let k = 0.552_284_749_830_793_4 * 0.5;
    let mut hook = RailFixture::plain(
        "hook",
        vec![
            rail_fixtures::straight([-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            [
                [0.0, 0.0, 0.0],
                [k, 0.0, 0.0],
                [0.5, 0.5 - k, 0.0],
                [0.5, 0.5, 0.0],
            ],
        ],
        false,
        0.3,
    );
    polygon(&mut hook);
    cases.push(hook);
    for (c, fx) in cases.iter().enumerate() {
        let eval = fx.evaluator();
        let step = 0.03 * fx.radius;
        let cloud = closed_cloud(fx, step);
        let (lo, hi) = fx.bounds(8.0);
        let mut worst = f64::NEG_INFINITY;
        for _ in 0..1500 {
            let p = [
                rng.range(lo[0], hi[0]),
                rng.range(lo[1], hi[1]),
                0.3 * rng.range(lo[2], hi[2]),
            ];
            let got = eval(p);
            if got <= 0.0 {
                continue;
            }
            let to_cloud = cloud
                .iter()
                .map(|q| dist(p, *q))
                .fold(f64::INFINITY, f64::min);
            worst = worst.max((got - to_cloud) / fx.radius);
            assert!(
                got <= to_cloud + step + 1e-6,
                "{} #{c}: p={p:?} reads {got}, the surface is within {to_cloud}",
                fx.name
            );
        }
        println!(
            "{} #{c}: worst field - cloud {worst:+.5} section radii",
            fx.name
        );
    }
}

#[test]
fn a_blend_round_a_rails_foot_has_no_crease() {
    let mut fx = RailFixture::plain(
        "standing",
        vec![rail_fixtures::straight([0.0, 0.0, 0.0], [0.0, 0.0, 10.0])],
        false,
        1.0,
    );
    fx.sides = 7;
    fx.inner = (std::f64::consts::PI / 7.0).cos();
    let rows = fx.rows();
    let rail = decode_rows(&rows);
    let (outline, _) = curve::rail_section_outline(&fx.section());
    let n0 = rail.pieces[0].normal;
    let b0 = cross([0.0, 0.0, 1.0], n0);
    let prism = |p: [f64; 3]| {
        let s = rail_outline_distance([dot(p, n0), dot(p, b0)], &outline);
        let past = (-p[2]).max(p[2] - 10.0);
        s.max(past).min(0.0) + s.max(0.0).hypot(past.max(0.0))
    };
    // Above the face: the first crossing down.
    let height = |f: &dyn Fn([f64; 3]) -> f64, x: f64, y: f64| -> f64 {
        let (mut z, mut prev) = (3.5, f([x, y, 3.5]));
        while z > -0.05 {
            let v = f([x, y, z - 0.01]);
            if v <= 0.0 && prev > 0.0 {
                let (mut lo, mut hi) = (z - 0.01, z);
                for _ in 0..50 {
                    let m = 0.5 * (lo + hi);
                    if f([x, y, m]) <= 0.0 {
                        lo = m;
                    } else {
                        hi = m;
                    }
                }
                return 0.5 * (lo + hi);
            }
            prev = v;
            z -= 0.01;
        }
        0.0
    };
    let step = 0.02;
    for k in [2.0, 3.0] {
        let walk =
            |p: [f64; 3]| eas3l_sdf::booleans::op_smooth_union(rail_at(p, 1.0, &rows), p[2], k);
        let exact = |p: [f64; 3]| eas3l_sdf::booleans::op_smooth_union(prism(p), p[2], k);
        let (mut kink, mut gap) = (0.0f64, 0.0f64);
        for i in 0..14 {
            // Through the middle of a face and through a corner.
            let a = std::f64::consts::PI * f64::from(i) / 7.0;
            let dir = [
                n0[0] * a.cos() + b0[0] * a.sin(),
                n0[1] * a.cos() + b0[1] * a.sin(),
            ];
            let diff: Vec<f64> = (0..150)
                .map(|j| {
                    let r = 1.1 + step * f64::from(j);
                    let (x, y) = (r * dir[0], r * dir[1]);
                    height(&walk, x, y) - height(&exact, x, y)
                })
                .collect();
            for w in diff.windows(3) {
                kink = kink.max((w[2] - 2.0 * w[1] + w[0]).abs() / step);
                gap = gap.max(w[1].abs());
            }
        }
        println!("standing, blend {k} radii: kink {kink:.4}, off the exact fillet {gap:.4} radii");
        assert!(
            kink <= 0.05,
            "blend {k}: the fillet round the foot kinks by {kink} against the exact one"
        );
    }
}

#[test]
fn field_is_one_lipschitz_and_continuous() {
    let mut steepest = 0.0f64;
    for (k, fx) in fixtures().iter().enumerate() {
        let eval = fx.evaluator();
        let pts = probe_points(fx, 0xBEEF + k as u64);
        let mut rng = Lcg(0xD00D + k as u64);
        for a in &pts {
            // A near neighbour (continuity) and a far one (the global bound).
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
    println!("steepest sampled slope: {steepest}");
}

/// The S of ONE cubic two Free points make (a new Rail's), twisted end to
/// end: six pieces, five smooth joints, each with the twist running through.
fn twisted_s(twist: f64, radius: f64) -> RailFixture {
    let seg = [
        [0.0, 0.0, -1.5],
        [0.0, 1.2, -0.6],
        [0.0, -1.2, 0.6],
        [0.0, 0.0, 1.5],
    ];
    let mut fx = RailFixture::plain("twisted_s", vec![seg], false, radius);
    fx.seg_twists = vec![[0.0, twist]];
    fx
}

#[test]
fn a_twisted_rail_has_no_crease_along_a_joints_plane() {
    // Off the surface a piece past its end used to read the section as it is
    // AT the end, its neighbour the section turned on: where the frozen one
    // read lower the union took it, and the two met in a crease along the
    // joint's plane, touching the surface at the joint. The surface itself
    // was right; a normal taken with a finite step (a baked grid's, a
    // renderer's) was not, and every joint showed as a line across the
    // surface. Here: on the surface, either side of every joint, the normal
    // taken with a coarse step is the one taken with a fine one.
    let unit_grad = |f: &dyn Fn([f64; 3]) -> f64, p: [f64; 3], h: f64| -> [f64; 3] {
        let mut g = [0.0; 3];
        for k in 0..3 {
            let (mut a, mut b) = (p, p);
            a[k] += h;
            b[k] -= h;
            g[k] = (f(a) - f(b)) / (2.0 * h);
        }
        unit(g)
    };
    // The bars, in degrees. Measured with the section read frozen at the
    // end: 2.1 on the slim twisted rail, 10.3 on the fat one. (The fat one's
    // 0.9 is its own: the section reaches the bend's centre there, and the
    // same reads a centimetre and more from the joint.)
    for (radius, twist, bar) in [
        (0.3, 0.0, 0.1),
        (0.3, 3.5, 0.2),
        (0.7, 0.0, 0.1),
        (0.7, 3.5, 1.5),
    ] {
        let fx = twisted_s(twist, radius);
        let rows = fx.rows();
        let rail = decode_rows(&rows);
        assert!(rail.pieces.len() >= 4, "{} pieces", rail.pieces.len());
        let f = |p: [f64; 3]| rail_at(p, radius, &rows);
        // A point of a flank — half way from a lobe's tip to the valley
        // beside it — carried by the piece's own frame and twist.
        let half = std::f64::consts::PI / 5.0;
        let (mx, my) = (0.5 * (1.0 + 0.5 * half.cos()), 0.25 * half.sin());
        let surface = |pc: &RowPiece, t: f64| -> [f64; 3] {
            let (sin, cos) = pc.twist(t).sin_cos();
            let (u, v) = (mx * cos - my * sin, mx * sin + my * cos);
            let (at, n, b) = (pc.point(t), pc.normal(t), pc.binormal(t));
            let r = radius * pc.scale(t);
            [
                at[0] + r * (u * n[0] + v * b[0]),
                at[1] + r * (u * n[1] + v * b[1]),
                at[2] + r * (u * n[2] + v * b[2]),
            ]
        };
        let mut worst = 0.0f64;
        for pair in rail.pieces.windows(2) {
            assert_eq!(pair[0].lean[1], [0.0, 0.0], "a smooth joint");
            // From a millimetre and a half to a centimetre and a half,
            // either side.
            for k in 1..=10 {
                let step = 0.0015 * f64::from(k);
                for (pc, t) in [
                    (&pair[0], 1.0 - step / norm(pair[0].velocity(1.0))),
                    (&pair[1], step / norm(pair[1].velocity(0.0))),
                ] {
                    let p = surface(pc, t);
                    // (The rows are single precision.)
                    assert!(f(p).abs() < 1e-5, "on the surface: {}", f(p));
                    let (fine, coarse) = (unit_grad(&f, p, 1e-5), unit_grad(&f, p, 0.01));
                    worst = worst.max(dot(fine, coarse).clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
        }
        println!("radius {radius}, twist {twist}: a coarse step's normal is off by {worst:.3} deg");
        assert!(
            worst < bar,
            "radius {radius}, twist {twist}: {worst} degrees"
        );
    }
}

#[test]
fn a_grid_draws_a_ridge_evenly_through_a_joint() {
    // A baked grid finds the surface on the straight line between a sample
    // inside it and one outside. Inside a ridge the field is the section
    // scaled by `inv_lip` (a quarter here); outside one that touches its
    // piece's bounding tube it was the TUBE's distance, four times as steep
    // — so the grid drew the ridge a quarter of a cell low there, and on a
    // tapered rail "there" is each piece's fattest stretch, just before a
    // joint: a nick on every ridge at every joint. The tube stands off the
    // surface now (`RAIL_TUBE_PAD`). Here: where a grid of two cell sizes
    // draws a lobe's tip, 1 to 10 cm either side of every joint, is where
    // it draws it 20 cm before the joint.
    for (sides, inner) in [(12u32, 0.9), (5u32, 0.5)] {
        let radius = 0.8;
        let mut fx = twisted_s(6.0, radius);
        fx.seg_scales = vec![[0.3, 1.0]];
        fx.sides = sides;
        fx.inner = inner;
        let rows = fx.rows();
        let rail = decode_rows(&rows);
        assert!(rail.inv_lip < 0.5, "a stretched rail: {}", rail.inv_lip);
        assert!(rail.pieces.len() >= 4, "{} pieces", rail.pieces.len());
        let f = |p: [f64; 3]| rail_at(p, radius, &rows);
        let mut worst = 0.0f64;
        for cell in [0.02, 0.05] {
            // Where the grid draws lobe 0's tip at `t` of `pc`, in cells
            // off the true tip (negative: pulled in).
            let drawn = |pc: &RowPiece, t: f64| -> f64 {
                let (sin, cos) = pc.twist(t).sin_cos();
                let (at, n, bn) = (pc.point(t), pc.normal(t), pc.binormal(t));
                let r = radius * pc.scale(t);
                let on = |rr: f64| {
                    f([
                        at[0] + rr * (cos * n[0] + sin * bn[0]),
                        at[1] + rr * (cos * n[1] + sin * bn[1]),
                        at[2] + rr * (cos * n[2] + sin * bn[2]),
                    ])
                };
                let (fi, fo) = (on(r - 0.5 * cell), on(r + 0.5 * cell));
                assert!(fi < 0.0 && fo > 0.0, "the tip is between: {fi} {fo}");
                -0.5 + (-fi) / (fo - fi)
            };
            for pair in rail.pieces.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let before = |along: f64| (1.0 - along / norm(a.velocity(1.0))).max(0.0);
                let base = drawn(a, before(0.2));
                for along in [0.1, 0.05, 0.02, 0.01] {
                    worst = worst.max((drawn(a, before(along)) - base).abs());
                    let after = (along / norm(b.velocity(0.0))).min(1.0);
                    worst = worst.max((drawn(b, after) - base).abs());
                }
            }
        }
        println!("{sides} lobes: a grid's ridge moves {worst:.3} of a cell by a joint");
        // (Measured with the tube at the bound: 0.22 and 0.17.)
        assert!(worst < 0.02, "{sides} lobes: {worst} of a cell");
    }
}

#[test]
fn joints_leave_no_sheet_inside() {
    for fx in fixtures() {
        let rows = fx.rows();
        let rail = decode_rows(&rows);
        let (outline, _) = curve::rail_section_outline(&fx.section());
        // How deep the section's own centre lies, in section radii: the
        // rows carry it.
        let depth = -rail_outline_distance([0.0, 0.0], &outline);
        assert!(depth > 0.0);
        assert!((rail.centre + depth).abs() < 1e-6, "{}", fx.name);
        let n = rail.pieces.len();
        for (i, piece) in rail.pieces.iter().enumerate() {
            // The joint at the piece's end (not an open path's last end),
            // and a hair to either side of it along the path.
            if i + 1 == n && !fx.is_cyclic {
                continue;
            }
            let scale = fx.radius * piece.scale(1.0);
            if scale < 1e-3 * fx.radius {
                continue;
            }
            let (at, tan) = (piece.point(1.0), piece.tangent(1.0));
            for off in [-1e-3, -1e-6, 0.0, 1e-6, 1e-3] {
                let p = [
                    at[0] + off * scale * tan[0],
                    at[1] + off * scale * tan[1],
                    at[2] + off * scale * tan[2],
                ];
                let got = rail_at(p, fx.radius, &rows);
                assert!(
                    (got + depth * scale * rail.inv_lip).abs() <= 2e-3 * scale,
                    "{}: joint {i} at {off}: the centre line reads {got}, not -{}",
                    fx.name,
                    depth * scale * rail.inv_lip
                );
            }
        }
    }
}

#[test]
fn rounding_rounds_the_rims_of_the_flat_ends_and_nothing_else() {
    let fx = rail_fixtures::straight_star();
    let rows = fx.rows();
    // Held to the depth of the section's centre at the thinner end: half
    // the radius for the star.
    let held = curve::rail_end_rounding(1.0, fx.radius, &rows);
    assert!((held - 0.5 * fx.radius).abs() < 1e-6, "held {held}");
    assert_eq!(curve::rail_end_rounding(0.04, fx.radius, &rows), 0.04);
    let mut thin = rail_fixtures::taper();
    thin.seg_scales = vec![[1.0, 0.4]];
    let held = curve::rail_end_rounding(1.0, thin.radius, &thin.rows());
    assert!(
        (held - 0.5 * 0.4 * thin.radius).abs() < 1e-6,
        "tapered: held {held}"
    );
    // A loop has no ends to round.
    let ring = rail_fixtures::ring();
    assert_eq!(
        curve::rail_end_rounding(0.04, ring.radius, &ring.rows()),
        0.0
    );

    let round = 0.05;
    let (outline, _) = curve::rail_section_outline(&fx.section());
    for kind in [0.0, 1.0, 2.0, 3.0, 4.0] {
        let mut moved = 0;
        for p in probe_points(&fx, 0x20D + kind as u64) {
            let plain = rail_at(p, fx.radius, &rows);
            let got = sd_curve_rail(p, fx.radius, round, kind, 0.0, &rows);
            // Rounding only takes away: what was outside stays outside, and
            // the round profile (a Euclidean corner) never reads less.
            assert!(
                plain <= 1e-9 || got > 0.0,
                "kind {kind} p={p:?}: outside at {plain}, now {got}"
            );
            if kind == 0.0 {
                assert!(got >= plain - 1e-9, "p={p:?}: {got} under {plain}");
            }
            // More than the rounding inside either end plane, or in the
            // middle of an end's face, nothing changes.
            let past = p[0].abs() - 1.0;
            let section =
                fx.radius * rail_outline_distance([p[2] / fx.radius, -p[1] / fx.radius], &outline);
            if past <= -round || section <= -round {
                assert!(
                    (got - plain).abs() <= 1e-9,
                    "kind {kind} p={p:?}: {got} vs {plain} away from the rim"
                );
            } else if (got - plain).abs() > 1e-6 {
                moved += 1;
            }
        }
        assert!(moved > 10, "kind {kind}: the rim did not move ({moved})");
    }
    // A round rim (kind 0) is a quarter circle between the end's plane and
    // the section's wall: a point on the bisector of the two, `round * (1 -
    // 1 / sqrt 2)` in from each, is on the surface. The wall here: a lobe's
    // straight side, at its middle.
    let (a, b) = (outline[0], outline[1]);
    let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
    let l = ex.hypot(ey);
    let (nx, ny) = (ey / l, -ex / l);
    let inset = round * (1.0 - std::f64::consts::FRAC_1_SQRT_2);
    let (u, v) = (
        fx.radius * mid[0] - inset * nx,
        fx.radius * mid[1] - inset * ny,
    );
    let p = [1.0 - inset, -v, u];
    let got = sd_curve_rail(p, fx.radius, round, 0.0, 0.0, &rows);
    assert!(
        got.abs() < 1e-6,
        "the round rim misses its quarter circle by {got}"
    );
    assert!(rail_at(p, fx.radius, &rows) < -0.01);
}

// --- the builder ---------------------------------------------------------------

#[test]
fn a_plain_rail_is_not_stretched_and_a_worked_one_is_bounded() {
    for fx in fixtures() {
        let rail = decode_rows(&fx.rows());
        let plain = fx.seg_scales.iter().all(|s| s[0] == 1.0 && s[1] == 1.0)
            && fx.seg_twists.iter().all(|w| w[0] == 0.0 && w[1] == 0.0);
        let level = fx.segments.iter().flatten().all(|p| p[2] == 0.0);
        if plain && level {
            assert_eq!(rail.inv_lip, 1.0, "{}", fx.name);
        } else if plain {
            // Off its plane the pieces carry what one rotation leaves them
            // short of the fine frame, and a loop its way home: a hair.
            assert!(rail.inv_lip > 0.999 && rail.inv_lip <= 1.0, "{}", fx.name);
        } else {
            assert!(rail.inv_lip > 0.25 && rail.inv_lip < 1.0, "{}", fx.name);
        }
    }
    // One turn over a straight run of 2 at radius 0.3: the surface turns at
    // radius * rate = 0.3 * pi.
    let rail = decode_rows(&rail_fixtures::twisted().rows());
    let want = (1.0 + (0.3 * std::f64::consts::PI).powi(2)).sqrt();
    assert!(
        (1.0 / rail.inv_lip - want).abs() <= 0.06 * (want - 1.0) + 1e-6,
        "twist: 1 / inv_lip = {} vs {want}",
        1.0 / rail.inv_lip
    );
    // A taper from 0.3 to nothing over 2: a slope of 0.15.
    let rail = decode_rows(&rail_fixtures::taper().rows());
    let want = (1.0f64 + 0.15 * 0.15).sqrt();
    assert!(
        (1.0 / rail.inv_lip - want).abs() <= 0.06 * (want - 1.0) + 1e-6,
        "taper: 1 / inv_lip = {} vs {want}",
        1.0 / rail.inv_lip
    );
}

/// The section's two axes at `t` of `piece`, twist included.
fn section_axes(piece: &RowPiece, t: f64) -> ([f64; 3], [f64; 3]) {
    let (n, b) = (piece.normal(t), piece.binormal(t));
    let (sin, cos) = piece.twist(t).sin_cos();
    let mix = |a: f64, c: f64| {
        [
            a * n[0] + c * b[0],
            a * n[1] + c * b[1],
            a * n[2] + c * b[2],
        ]
    };
    (mix(cos, sin), mix(-sin, cos))
}

#[test]
fn frames_agree_across_joints_and_come_home_round_a_loop() {
    for fx in fixtures() {
        let rail = decode_rows(&fx.rows());
        let n = rail.pieces.len();
        for i in 0..n {
            let piece = &rail.pieces[i];
            // Unit, and square to the path.
            assert!((norm(piece.normal) - 1.0).abs() < 1e-6, "{}", fx.name);
            assert!(
                dot(piece.normal, piece.tangent(0.0)).abs() < 1e-6,
                "{}",
                fx.name
            );
            let j = if i + 1 < n {
                i + 1
            } else if fx.is_cyclic {
                0
            } else {
                assert!(piece.cap[1] && rail.pieces[0].cap[0], "{}", fx.name);
                continue;
            };
            let next = &rail.pieces[j];
            assert!(!piece.cap[1] && !next.cap[0], "{}", fx.name);
            assert!(
                dist(piece.point(1.0), next.point(0.0)) < 1e-5,
                "{}",
                fx.name
            );
            // The two sections' axes are mirror images in the joint's plane
            // (the plane square to the bisector of the two tangents) — the
            // same axes at a smooth joint.
            let (t1, t2) = (piece.tangent(1.0), next.tangent(0.0));
            let m = unit([t1[0] + t2[0], t1[1] + t2[1], t1[2] + t2[2]]);
            let mirror = |v: [f64; 3]| {
                let k = 2.0 * dot(v, m);
                [v[0] - k * m[0], v[1] - k * m[1], v[2] - k * m[2]]
            };
            let (a1, b1) = section_axes(piece, 1.0);
            let (a2, b2) = section_axes(next, 0.0);
            let tol = if i + 1 == n { 2e-5 } else { 5e-6 };
            assert!(
                dist(mirror(a1), a2) < tol && dist(mirror(b1), b2) < tol,
                "{}: the section turns across joint {i} by {}",
                fx.name,
                dist(mirror(a1), a2)
            );
            // Either piece's lean is the sine of half the turn toward the
            // outer side, in its own end's frame: the two say one plane, the
            // one square to the bisector.
            let sin_half = (0.5 * (1.0 - dot(t1, t2))).max(0.0).sqrt();
            let plane = |pc: &RowPiece, at: f64, lean: [f64; 2], sign: f64| {
                let (tan, nrm, bin) = (pc.tangent(at), pc.normal(at), pc.binormal(at));
                let cos = (1.0 - lean[0] * lean[0] - lean[1] * lean[1]).sqrt();
                let mut out = [0.0; 3];
                for a in 0..3 {
                    out[a] = cos * tan[a] + sign * (lean[0] * nrm[a] + lean[1] * bin[a]);
                }
                out
            };
            for (lean, normal) in [
                (piece.lean[1], plane(piece, 1.0, piece.lean[1], -1.0)),
                (next.lean[0], plane(next, 0.0, next.lean[0], 1.0)),
            ] {
                assert!(
                    (lean[0].hypot(lean[1]) - sin_half).abs() < 1e-5,
                    "{}: joint {i} leans {lean:?}, half turn sine {sin_half}",
                    fx.name
                );
                assert!(
                    dist(normal, m) < 2e-5,
                    "{}: joint {i}'s plane {normal:?} is not the bisector's {m:?}",
                    fx.name
                );
            }
        }
    }
}

/// The frame carried along `fx`'s whole path in fine steps by double
/// reflection (Wang et al.) from `start`: the rotation-minimising frame the
/// pieces' single rotations stand for. Returns the normal at each segment
/// end.
fn fine_frames(fx: &RailFixture, start: [f64; 3]) -> Vec<[f64; 3]> {
    const STEPS: usize = 400;
    let tangent = |seg: &rail_fixtures::Seg3, t: f64| {
        let u = 1.0 - t;
        let mut v = [0.0; 3];
        for k in 0..3 {
            v[k] = u * u * (seg[1][k] - seg[0][k])
                + 2.0 * u * t * (seg[2][k] - seg[1][k])
                + t * t * (seg[3][k] - seg[2][k]);
        }
        unit(v)
    };
    let mut normal = start;
    let mut out = Vec::new();
    let mut prev: Option<([f64; 3], [f64; 3])> = None;
    for seg in &fx.segments {
        for k in 0..=STEPS {
            let t = k as f64 / STEPS as f64;
            let (x, tan) = (rail_fixtures::eval_bezier(seg, t), tangent(seg, t));
            if let Some((x0, t0)) = prev {
                let v1 = sub(x, x0);
                let c1 = dot(v1, v1);
                let (mut rl, mut tl) = (normal, t0);
                if c1 > 1e-24 {
                    let (kr, kt) = (2.0 / c1 * dot(v1, normal), 2.0 / c1 * dot(v1, t0));
                    for a in 0..3 {
                        rl[a] = normal[a] - kr * v1[a];
                        tl[a] = t0[a] - kt * v1[a];
                    }
                }
                let v2 = sub(tan, tl);
                let c2 = dot(v2, v2);
                normal = rl;
                if c2 > 1e-24 {
                    let kr = 2.0 / c2 * dot(v2, rl);
                    for a in 0..3 {
                        normal[a] = rl[a] - kr * v2[a];
                    }
                }
            }
            prev = Some((x, tan));
        }
        out.push(normal);
    }
    out
}

#[test]
fn piece_frames_follow_the_rotation_minimising_frame() {
    // Smooth, untwisted paths: at every segment's end the section stands as
    // the fine frame does — on a loop, turned by the share of the frame's
    // own gap the builder spreads up to there, by length.
    let mut worst = 0.0f64;
    for fx in [
        rail_fixtures::s_curve(),
        rail_fixtures::s_curve_3d(),
        rail_fixtures::wire("wire24", 24),
        rail_fixtures::ring(),
        rail_fixtures::saddle(),
    ] {
        let rail = decode_rows(&fx.rows());
        let start = rail.pieces[0].normal;
        let fine = fine_frames(&fx, start);
        let n_seg = fx.segments.len();
        // The fine frame's gap after one turn of a loop (its tangent is the
        // start's again), and the path's length up to each segment's end.
        let gap = if fx.is_cyclic {
            let tan = rail.pieces[0].tangent(0.0);
            dot(fine[n_seg - 1], cross(tan, start)).atan2(dot(fine[n_seg - 1], start))
        } else {
            0.0
        };
        let mut upto = Vec::with_capacity(n_seg);
        let mut length = 0.0;
        for seg in &fx.segments {
            for k in 0..2000 {
                let (a, b) = (k as f64 / 2000.0, (k + 1) as f64 / 2000.0);
                length += dist(
                    rail_fixtures::eval_bezier(seg, a),
                    rail_fixtures::eval_bezier(seg, b),
                );
            }
            upto.push(length);
        }
        // The piece that ends each segment: the one whose end is that point.
        let mut seg = 0;
        for piece in &rail.pieces {
            if dist(piece.point(1.0), fx.segments[seg][3]) > 1e-5 {
                continue;
            }
            let (normal, binormal) = (piece.normal(1.0), piece.binormal(1.0));
            let off = dot(fine[seg], binormal).atan2(dot(fine[seg], normal));
            let want = off - gap * upto[seg] / length;
            let roll = (piece.twist(1.0) - want).abs();
            let roll = roll.min((roll - std::f64::consts::TAU).abs());
            worst = worst.max(roll);
            assert!(
                roll < 2e-4,
                "{}: segment {seg} ends {roll} rad off the fine frame",
                fx.name
            );
            seg += 1;
            if seg == n_seg {
                break;
            }
        }
        assert_eq!(seg, n_seg, "{}", fx.name);
        if fx.name == "saddle" {
            assert!(
                gap.abs() > 0.02,
                "the saddle's frame should not come home: {gap}"
            );
        } else if fx.name == "ring" {
            assert!(gap.abs() < 1e-9, "a level ring's frame comes home: {gap}");
        }
    }
    println!("worst roll against the fine frame: {worst:e} rad");
}

#[test]
fn reach_bounds_the_solid_and_the_field() {
    for (k, fx) in fixtures().iter().enumerate() {
        let reach = curve::rail_reach(
            &fx.segments,
            &fx.seg_scales,
            &fx.seg_twists,
            fx.is_cyclic,
            false,
        );
        let rail = decode_rows(&fx.rows());
        assert!(reach >= rail.bound_max, "{}", fx.name);
        // ... and the tube the field is held over, which stands off the
        // bound by the stretch.
        let tube = rail.bound_max * (1.0 + TUBE_PAD * (1.0 - rail.inv_lip));
        assert!(
            reach >= tube * (1.0 - 1e-6),
            "{}: {reach} < {tube}",
            fx.name
        );
        if rail.inv_lip >= 1.0 {
            // (A plain rail's is the bound itself.)
            assert!(
                reach <= rail.bound_max * (1.0 + 1e-5),
                "{}: {reach}",
                fx.name
            );
        }
        assert!(
            reach <= 2.24 * (1.0 + 0.75 * TUBE_PAD) * fx.max_scale() * (1.0 + 1e-5),
            "{}: {reach}",
            fx.name
        );
        // The path's exact box is inside its control hull; pad by the reach.
        let pad = fx.radius * reach;
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for seg in &fx.segments {
            for p in seg {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a] - pad);
                    hi[a] = hi[a].max(p[a] + pad);
                }
            }
        }
        let to_box = |p: [f64; 3]| {
            (0..3)
                .map(|a| (lo[a] - p[a]).max(p[a] - hi[a]).max(0.0).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let (rings, _) = fx.rings(12);
        for p in rings.iter().flatten() {
            assert!(
                to_box(*p) <= 1e-9,
                "{}: ring vertex {p:?} outside the box",
                fx.name
            );
        }
        let eval = fx.evaluator();
        for p in probe_points(fx, 0xB0C5 + k as u64) {
            let got = eval(p);
            assert!(
                to_box(p) == 0.0 || got >= to_box(p) - 1e-5,
                "{}: p={p:?} reads {got} at {} from the box",
                fx.name,
                to_box(p)
            );
        }
    }
}

#[test]
fn rows_stay_within_budget() {
    let fx = rail_fixtures::wire("wire64", 64);
    let full = fx.rows();
    let rail = decode_rows(&full);
    assert_eq!(
        rail.edges.len(),
        3,
        "a star's sector: its edge and a mirrored one either side"
    );
    // A tight budget: shallower splits, then fewer segments, never more
    // rows than asked.
    for budget in [full.len(), full.len() - 1, full.len() / 2, 200, 40, 16] {
        let rows = fx.rows_within(budget).expect("fits something");
        assert!(
            rows.len() <= budget,
            "{} rows in a budget of {budget}",
            rows.len()
        );
        let cut = decode_rows(&rows);
        assert!(!cut.pieces.is_empty());
        // Cut short it still ends in flat caps.
        assert!(cut.pieces[0].cap[0] && cut.pieces[cut.pieces.len() - 1].cap[1]);
        let p = [1.0, 0.0, 0.0];
        assert!(rail_at(p, fx.radius, &rows).is_finite());
    }
    assert!(fx.rows_within(12).is_none());
    // A loop cut short is no longer a loop: it has ends.
    let ring = rail_fixtures::ring();
    let rows = ring.rows_within(30).expect("fits something");
    let cut = decode_rows(&rows);
    assert!(cut.pieces[0].cap[0] && cut.pieces[cut.pieces.len() - 1].cap[1]);
    // Nothing to sweep along: no rows.
    let mut none = rail_fixtures::straight_star();
    none.segments = vec![[[0.5, 0.5, 0.5]; 4]];
    assert!(none.rows_within(usize::MAX).is_none());
    // A handle sitting on its point still has a frame.
    let mut pinched = rail_fixtures::s_curve();
    pinched.segments[1][1] = pinched.segments[1][0];
    pinched.segments[2][2] = pinched.segments[2][3];
    for row in pinched.rows() {
        assert!(row.iter().all(|v| v.is_finite()));
    }
    let _ = cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
}

/// The width of the thinnest lobe or gap of a section, read off a walk
/// round the circle half way between its innermost and outermost vertex:
/// the shortest run that stays inside the outline, or outside it, as a
/// chord. Shares nothing with the builder's own measure.
fn scanned_thin(section: &RailSection) -> f64 {
    let (outline, _) = curve::rail_section_outline(section);
    let radii = outline.iter().map(|p| p[0].hypot(p[1]));
    let hi = radii.clone().fold(0.0f64, f64::max);
    let lo = radii.fold(f64::INFINITY, f64::min);
    let mid = 0.5 * (hi + lo);
    let steps = 40_000usize;
    let inside: Vec<bool> = (0..steps)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / steps as f64;
            rail_outline_distance([mid * a.cos(), mid * a.sin()], &outline) < 0.0
        })
        .collect();
    // Start the walk on a change, so no run is cut in two by the seam.
    let start = (0..steps)
        .find(|&k| inside[k] != inside[(k + steps - 1) % steps])
        .expect("the mid circle crosses the outline");
    let (mut shortest, mut run) = (steps, 0usize);
    for k in 0..steps {
        let i = (start + k) % steps;
        run += 1;
        if inside[i] != inside[(i + 1) % steps] {
            shortest = shortest.min(run);
            run = 0;
        }
    }
    let angle = std::f64::consts::TAU * shortest as f64 / steps as f64;
    2.0 * mid * (0.5 * angle).sin()
}

#[test]
fn the_rows_note_how_thin_the_sections_thinnest_lobe_is() {
    let extent = |fx: &RailFixture| -> (f64, f64) {
        let rows: Vec<[f32; 4]> = fx
            .rows()
            .iter()
            .map(|r| [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32])
            .collect();
        let (length, half) =
            curve::rail_extent(rows.len(), |i| rows[i]).expect("a rail has an extent");
        (f64::from(length), f64::from(half))
    };

    // The default star: a point of it, half way down, is as wide as twice
    // the height of its edge there.
    let star = rail_fixtures::straight_star();
    let (length, half) = extent(&star);
    assert!((length - 2.0).abs() < 1e-5, "length {length}");
    let tip = [1.0f64, 0.0];
    let valley = [
        0.5 * 36f64.to_radians().cos(),
        0.5 * 36f64.to_radians().sin(),
    ];
    // Where the edge tip -> valley crosses radius 0.75.
    let d = [valley[0] - tip[0], valley[1] - tip[1]];
    let (a, b, c) = (
        d[0] * d[0] + d[1] * d[1],
        2.0 * tip[0] * d[0],
        1.0 - 0.75 * 0.75,
    );
    let t = (-b - (b * b - 4.0 * a * c).sqrt()) / (2.0 * a);
    let width = 2.0 * t * d[1];
    assert!((0.25..0.27).contains(&width), "the star's lobe {width}");
    assert!((2.0 * half - width).abs() < 1e-6, "{half} vs {width}");

    // Every fixture's section, against the walk round its mid circle.
    for fx in fixtures() {
        let (_, half) = extent(&fx);
        // The mean scale along the path, by arc length, off the pieces.
        let (mut weighted, mut total) = (0.0, 0.0);
        for piece in &decode_rows(&fx.rows()).pieces {
            for k in 0..32 {
                let t = (f64::from(k) + 0.5) / 32.0;
                let speed = norm(piece.velocity(t));
                weighted += speed * piece.scale(t).max(0.0);
                total += speed;
            }
        }
        let scale = weighted / total;
        let want = scanned_thin(&fx.section()) * scale;
        assert!(
            (2.0 * half - want).abs() < 2e-2 * want.max(0.05),
            "{}: noted {} against {want} scanned (scale {scale})",
            fx.name,
            2.0 * half
        );
    }

    // A tapered rail is as thin as its mean scale makes it.
    let (_, tapered) = extent(&rail_fixtures::taper());
    assert!((tapered - 0.5 * half).abs() < 1e-6, "{tapered} vs {half}");

    // Malformed rows have none.
    assert!(curve::rail_extent(0, |_| [0.0; 4]).is_none());
    assert!(curve::rail_extent(40, |_| [0.0; 4]).is_none());
}
