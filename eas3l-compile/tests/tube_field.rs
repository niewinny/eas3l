//! The CURVE_TUBE field: `eas3l_compile::curve::tube_buffer` rows walked by
//! `eas3l_sdf::primitives::sd_curve_tube`.
//!
//! The tube is the union of spheres along the path, so three things must hold
//! and are pinned here against oracles that share no code with the kernel:
//!
//! * the walk returns the true minimum of `|p - C(t)| - R(t)` over every
//!   piece (a dense scan + golden-section refinement of the same rows);
//! * the field is 1-Lipschitz and continuous (sampled point pairs);
//! * on the two shapes with a closed form — a capsule and a round cone — it
//!   is that closed form.
//!
//! The builder's own promises (radius C1 by arc length; no seam however
//! close the points; pieces tame; rows within budget) are pinned after
//! that, and the self blend — a tube that overlaps itself joins itself with
//! a fillet, and one that does not is not touched — at the end.

mod tube_fixtures;

use eas3l_compile::curve;
use eas3l_sdf::primitives::sd_curve_tube;
use tube_fixtures::{
    band_points, bbox_points, catmull_rom, decode_rows, fixtures, folded_fixtures, Lcg, RowPiece,
    Seg3, TubeFixture,
};

/// Relative bars on `|walk - oracle|`. Within half a radius of the surface —
/// where shading, blends and offsets read the field — the walk is the oracle
/// to rounding (measured 2.4e-10). Farther out a swelling radius gives a piece more than one
/// valley; two valleys of nearly equal depth (1.5e-4 apart in the worst case
/// found) can hand the walk the shallower one.
const NEAR_BAR: f64 = 1e-6;
const FAR_BAR: f64 = 2e-4;

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// `min over t in [0, 1]` of `|p - C(t)| - radius * R(t)` on one piece: a
/// dense scan, then golden-section refinement around every local minimum of
/// the scan.
fn brute_piece(piece: &RowPiece, p: [f64; 3], radius: f64) -> f64 {
    const N: usize = 256;
    let h = |t: f64| dist(p, piece.point(t)) - radius * piece.radius(t).max(0.0);
    let vals: Vec<f64> = (0..=N).map(|i| h(i as f64 / N as f64)).collect();
    let mut best = vals[0].min(vals[N]);
    for i in 0..=N {
        let lo = if i == 0 { vals[0] } else { vals[i - 1] };
        let hi = if i == N { vals[N] } else { vals[i + 1] };
        if vals[i] > lo || vals[i] > hi {
            continue;
        }
        let (mut a, mut b) = (
            (i.saturating_sub(1)) as f64 / N as f64,
            (i + 1).min(N) as f64 / N as f64,
        );
        const G: f64 = 0.618_033_988_749_894_9;
        for _ in 0..60 {
            let (x1, x2) = (b - G * (b - a), a + G * (b - a));
            if h(x1) < h(x2) {
                b = x2;
            } else {
                a = x1;
            }
        }
        best = best.min(h(0.5 * (a + b)));
    }
    best
}

fn brute_field(pieces: &[RowPiece], p: [f64; 3], radius: f64) -> f64 {
    pieces
        .iter()
        .map(|pc| brute_piece(pc, p, radius))
        .fold(f64::INFINITY, f64::min)
}

/// Random chains: wandering paths with bends of every tightness, radii from
/// hair-thin to fat with steep swells.
fn random_fixtures() -> Vec<TubeFixture> {
    let mut rng = Lcg(0xC0FF_EE00);
    let mut out = Vec::new();
    for case in 0..24 {
        let n = 2 + (rng.next_f64() * 7.0) as usize;
        let mut pts = vec![[0.0f64; 3]];
        for _ in 1..n {
            let last = *pts.last().unwrap();
            pts.push([
                last[0] + rng.range(-1.0, 1.0),
                last[1] + rng.range(-1.0, 1.0),
                last[2] + rng.range(-0.6, 0.6),
            ]);
        }
        let point_r: Vec<f64> = (0..n).map(|_| rng.range(0.0, 2.0)).collect();
        let segments = catmull_rom(&pts);
        let seg_radii = point_r.windows(2).map(|w| [w[0], w[1]]).collect();
        out.push(TubeFixture {
            name: "random",
            segments,
            seg_radii,
            is_cyclic: false,
            // Every third case is fat against its own length: steep radius
            // slopes and spheres that swallow their neighbours.
            radius: if case % 3 == 0 { 0.6 } else { 0.15 },
        });
    }
    out
}

/// Sample points that matter: the padded box, the surface band, the centre
/// line itself and far away.
fn probe_points(fx: &TubeFixture, seed: u64) -> Vec<[f64; 3]> {
    let mut pts = bbox_points(fx, 400, seed);
    pts.extend(band_points(fx, 400, seed ^ 0x11));
    let mut rng = Lcg(seed ^ 0x22);
    for seg in &fx.segments {
        for _ in 0..6 {
            let c = tube_fixtures::eval_bezier(seg, rng.next_f64());
            pts.push(c);
            pts.push([c[0] + 1e-7, c[1] - 1e-7, c[2] + 1e-7]);
        }
    }
    let (lo, hi) = fx.bounds();
    for _ in 0..60 {
        pts.push([
            rng.range(lo[0] - 20.0, hi[0] + 20.0),
            rng.range(lo[1] - 20.0, hi[1] + 20.0),
            rng.range(lo[2] - 20.0, hi[2] + 20.0),
        ]);
    }
    pts
}

#[test]
fn walk_is_the_true_minimum_over_every_piece() {
    let (mut worst_near, mut worst_far) = (0.0f64, 0.0f64);
    let mut all = fixtures();
    all.extend(random_fixtures());
    for (k, fx) in all.iter().enumerate() {
        // The plain union: the self blend is pinned on its own below.
        let rows = fx.rows_exact();
        let (pieces, _, _) = decode_rows(&rows);
        let near = 0.5 * fx.radius * fx.max_rel_radius();
        for p in probe_points(fx, 0xA11CE + k as u64) {
            let got = sd_curve_tube(p, fx.radius, &rows);
            let want = brute_field(&pieces, p, fx.radius);
            let err = (got - want).abs() / (1.0 + want.abs());
            let (worst, bar) = if want.abs() <= near {
                (&mut worst_near, NEAR_BAR)
            } else {
                (&mut worst_far, FAR_BAR)
            };
            *worst = worst.max(err);
            assert!(
                err <= bar,
                "{} #{k}: p={p:?} walk={got} oracle={want} err={err:e}",
                fx.name
            );
        }
    }
    println!("worst relative |walk - oracle|: near {worst_near:e}, far {worst_far:e}");
}

#[test]
fn field_is_one_lipschitz_and_continuous() {
    let mut all = fixtures();
    all.extend(random_fixtures());
    for (k, fx) in all.iter().enumerate() {
        let rows = fx.rows_exact();
        let pts = probe_points(fx, 0xBEEF + k as u64);
        let mut rng = Lcg(0xD00D + k as u64);
        for a in &pts {
            // A near neighbour (continuity) and a far one (the global bound).
            for reach in [1e-4, 0.3] {
                let b = [
                    a[0] + rng.range(-reach, reach),
                    a[1] + rng.range(-reach, reach),
                    a[2] + rng.range(-reach, reach),
                ];
                let (fa, fb) = (
                    sd_curve_tube(*a, fx.radius, &rows),
                    sd_curve_tube(b, fx.radius, &rows),
                );
                let gap = dist(*a, b);
                assert!(
                    (fa - fb).abs() <= gap * (1.0 + 1e-6) + 4e-6,
                    "{} #{k}: |f(a)-f(b)| = {} over |a-b| = {gap} at {a:?}",
                    fx.name,
                    (fa - fb).abs()
                );
            }
        }
    }
}

fn straight(a: [f64; 3], b: [f64; 3]) -> Seg3 {
    let at = |t: f64| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
}

/// Inigo Quilez's exact round cone between `a` (radius `r1`) and `b` (`r2`).
fn round_cone(p: [f64; 3], a: [f64; 3], b: [f64; 3], r1: f64, r2: f64) -> f64 {
    let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;
    let pa = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let y = pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2];
    let z = y - l2;
    let xv = [
        pa[0] * l2 - ba[0] * y,
        pa[1] * l2 - ba[1] * y,
        pa[2] * l2 - ba[2] * y,
    ];
    let x2 = xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2];
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        return (x2 + z2).sqrt() * il2 - r2;
    }
    if y.signum() * a2 * y2 < k {
        return (x2 + y2).sqrt() * il2 - r1;
    }
    ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
}

#[test]
fn straight_tubes_are_the_capsule_and_the_round_cone() {
    let (a, b) = ([-0.7, 0.1, 0.2], [0.9, -0.3, 0.4]);
    for (r1, r2) in [(1.0, 1.0), (0.4, 1.3), (1.6, 0.2), (0.0, 1.0)] {
        let fx = TubeFixture {
            name: "straight",
            segments: vec![straight(a, b)],
            seg_radii: vec![[r1, r2]],
            is_cyclic: false,
            radius: 0.3,
        };
        let rows = fx.rows();
        for p in probe_points(&fx, 0x51DE) {
            let got = sd_curve_tube(p, fx.radius, &rows);
            let want = round_cone(p, a, b, 0.3 * r1, 0.3 * r2);
            // The closed form is the exact distance OUTSIDE; inside, the
            // union-of-spheres value is a bound of it, equal on the surface.
            if want >= 0.0 {
                assert!(
                    (got - want).abs() <= 2e-6 * (1.0 + want),
                    "r=({r1},{r2}) p={p:?}: tube {got} vs round cone {want}"
                );
            } else {
                assert!(got < 2e-6, "r=({r1},{r2}) p={p:?}: inside but tube = {got}");
            }
        }
    }
}

// --- the builder -------------------------------------------------------------

/// Arc length of `piece` from 0 to `t`, by a fine midpoint rule.
fn piece_length(piece: &RowPiece) -> f64 {
    const N: usize = 400;
    (0..N)
        .map(|i| {
            let v = piece.velocity((i as f64 + 0.5) / N as f64);
            (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() / N as f64
        })
        .sum()
}

#[test]
fn radius_never_kinks_upward_and_gentle_ends_keep_their_radii() {
    let mut all = fixtures();
    all.extend(random_fixtures());
    for fx in &all {
        let (pieces, _, _) = decode_rows(&fx.rows());
        // Across every joint between consecutive pieces the radius is
        // continuous and its slope by arc length never jumps UP — that would
        // be a seam. It may drop: a fat point's own sphere showing.
        for w in pieces.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if dist(a.point(1.0), b.point(0.0)) > 1e-5 {
                continue;
            }
            assert!((a.radius(1.0) - b.radius(0.0)).abs() <= 1e-5);
            let speed = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let (sa, sb) = (speed(a.velocity(1.0)), speed(b.velocity(0.0)));
            if sa < 1e-6 || sb < 1e-6 {
                continue;
            }
            let (ma, mb) = (a.radius_rate(1.0) / sa, b.radius_rate(0.0) / sb);
            // The rows are f32: on a very short piece the rate is a small
            // difference of rounded coefficients over a small speed.
            let slack = 2e-4 * (1.0 + ma.abs()) + 1e-6 / sa.min(sb);
            assert!(
                mb - ma <= slack,
                "{}: radius slope jumps up at a joint: {ma} -> {mb}",
                fx.name
            );
        }
        // An open path's end radii are never lowered, and a gently tapering
        // path keeps them (a thin end right next to a fat point is rounded
        // up).
        let first = pieces.first().unwrap().radius(0.0);
        let last = pieces.last().unwrap().radius(1.0);
        let (want_first, want_last) = (fx.seg_radii[0][0], fx.seg_radii.last().unwrap()[1]);
        assert!(first >= want_first - 1e-5 && last >= want_last - 1e-5);
        if fx.name != "random" {
            assert!(
                (first - want_first).abs() <= 1e-5,
                "{}: first radius",
                fx.name
            );
            assert!((last - want_last).abs() <= 1e-5, "{}: last radius", fx.name);
        }
    }
}

// --- no seams ----------------------------------------------------------------

/// How a row of points along the x axis is joined.
enum Join<'a> {
    /// Straight segments at even speed.
    Even,
    /// The fixtures' Catmull-Rom (even gaps only: it folds back on itself
    /// where a long gap meets a short one).
    Smooth,
    /// Straight segments with handles of random length — the parameter runs
    /// unevenly along each, as a hand-edited curve's does.
    Uneven(&'a mut Lcg),
}

/// Points along the x axis with the given gaps, as a tube through them.
fn beads(
    name: &'static str,
    gaps: &[f64],
    point_radii: &[f64],
    radius: f64,
    join: Join,
) -> TubeFixture {
    let mut pts = vec![[0.0f64; 3]];
    for g in gaps {
        let x = pts.last().unwrap()[0] + g;
        pts.push([x, 0.0, 0.0]);
    }
    let segments = match join {
        Join::Even => pts.windows(2).map(|w| straight(w[0], w[1])).collect(),
        Join::Smooth => catmull_rom(&pts),
        Join::Uneven(rng) => pts
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0], w[1]);
                let (f0, f1) = (rng.range(0.08, 0.45), rng.range(0.08, 0.45));
                let at = |f: f64| [a[0] + (b[0] - a[0]) * f, 0.0, 0.0];
                [a, at(f0), at(1.0 - f1), b]
            })
            .collect(),
    };
    TubeFixture {
        name,
        segments,
        seg_radii: point_radii.windows(2).map(|w| [w[0], w[1]]).collect(),
        is_cyclic: false,
        radius,
    }
}

/// The sharpest turn of the tube's outline in the z = 0 plane, as `turn per
/// unit of outline, times the outline's height` — a size-free curvature. A
/// tube along the x axis is a surface of revolution, so its outline `y(x)`
/// is the whole surface. A fillet as round as its neck is thick reads 1 here;
/// a crease reads in the hundreds (a finite turn across one step).
fn sharpest_turn(fx: &TubeFixture) -> f64 {
    const H: f64 = 5e-4;
    let f = fx.evaluator();
    let (lo, hi) = fx.bounds();
    let top = (hi[1] - lo[1]).max(1.0);
    let mut outline: Vec<Option<(f64, f64)>> = Vec::new();
    let mut x = lo[0];
    while x <= hi[0] {
        if f([x, 0.0, 0.0]) >= 0.0 {
            outline.push(None);
        } else {
            let (mut a, mut b) = (0.0, top);
            for _ in 0..40 {
                let m = 0.5 * (a + b);
                if f([x, m, 0.0]) < 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            outline.push(Some((x, 0.5 * (a + b))));
        }
        x += H;
    }
    let mut worst = 0.0f64;
    for w in outline.windows(3) {
        let (Some(a), Some(b), Some(c)) = (w[0], w[1], w[2]) else {
            continue;
        };
        let (u, v) = ((b.0 - a.0, b.1 - a.1), (c.0 - b.0, c.1 - b.1));
        let (lu, lv) = (u.0.hypot(u.1), v.0.hypot(v.1));
        let turn = (u.0 * v.1 - u.1 * v.0).atan2(u.0 * v.0 + u.1 * v.1).abs();
        worst = worst.max(turn / (0.5 * (lu + lv)) * b.1);
    }
    worst
}

#[test]
fn close_and_far_points_join_without_a_seam() {
    // The field report: fat and thin points in a row, pulled closer and
    // closer. Whatever the spacing, the outline never turns sharper than a
    // fillet a few times tighter than the tube is thick there (measured: 1
    // to 1.5 on these, under 6 on the random rows; a seam reads 100+).
    let radii = [0.3, 1.6, 0.3, 1.2, 0.3];
    let mut worst = 0.0f64;
    for (name, gap) in [
        ("far", 0.7),
        ("near", 0.35),
        ("touching", 0.18),
        ("stacked", 0.06),
    ] {
        for smooth in [false, true] {
            let join = if smooth { Join::Smooth } else { Join::Even };
            let fx = beads(name, &[gap; 4], &radii, 0.25, join);
            let turn = sharpest_turn(&fx);
            worst = worst.max(turn);
            assert!(
                turn <= 8.0,
                "{name} (smooth = {smooth}): outline turns {turn}"
            );
        }
    }
    // Uneven gaps, wild radii, even and uneven handles.
    let mut rng = Lcg(0x05EA_0005);
    let mut handles = Lcg(0x000B_EAD5);
    for case in 0..16 {
        let n = 3 + (rng.next_f64() * 5.0) as usize;
        let gaps: Vec<f64> = (1..n).map(|_| rng.range(0.05, 0.9)).collect();
        let point_radii: Vec<f64> = (0..n).map(|_| rng.range(0.1, 2.0)).collect();
        for uneven in [false, true] {
            let join = if uneven {
                Join::Uneven(&mut handles)
            } else {
                Join::Even
            };
            let fx = beads("random beads", &gaps, &point_radii, 0.25, join);
            let turn = sharpest_turn(&fx);
            worst = worst.max(turn);
            assert!(
                turn <= 8.0,
                "case {case} (uneven = {uneven}): outline turns {turn} (gaps {gaps:?}, radii {point_radii:?})"
            );
        }
    }
    println!("sharpest outline turn = {worst}");
}

#[test]
fn a_neck_fills_in_as_two_fat_points_close_in() {
    // Two fat points with a thin one halfway. Far apart the thin point keeps
    // its radius; closer, the neck is raised — never past the fat points, at
    // least the bridge between them, and more the closer they are.
    let neck = |gap: f64| -> f64 {
        let fx = beads("neck", &[gap, gap], &[1.6, 0.3, 1.6], 0.25, Join::Even);
        let (pieces, _, _) = decode_rows(&fx.rows());
        pieces
            .iter()
            .find(|pc| (pc.point(0.0)[0] - gap).abs() <= 1e-6)
            .expect("a piece starts at the thin point")
            .radius(0.0)
    };
    assert!((neck(2.0) - 0.3).abs() <= 1e-5, "far apart: {}", neck(2.0));
    let mut last = 0.3;
    for gap in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05] {
        let r = neck(gap);
        // The bridge straight from one fat point to the other, softness 0.5.
        let bridge = ((0.4f64 * 0.4 - 0.5 * gap * gap).max(0.0)).sqrt() / 0.25;
        assert!(r >= bridge - 1e-4 && r <= 1.6 + 1e-5, "gap {gap}: neck {r}");
        assert!(
            r >= last - 1e-5,
            "gap {gap}: neck {r} thinner than at a wider gap ({last})"
        );
        last = r;
    }
    assert!(last > 1.55, "stacked points: neck {last}");
}

#[test]
fn a_two_point_ramp_is_one_straight_cone() {
    let fx = TubeFixture {
        name: "ramp",
        segments: vec![straight([0.0, 0.0, 0.0], [2.0, 0.0, 0.0])],
        seg_radii: vec![[0.5, 1.5]],
        is_cyclic: false,
        radius: 1.0,
    };
    let (pieces, _, _) = decode_rows(&fx.rows());
    for pc in &pieces {
        for i in 0..=8 {
            let t = i as f64 / 8.0;
            let x = pc.point(t)[0];
            assert!((pc.radius(t) - (0.5 + 0.5 * x)).abs() <= 1e-5);
        }
    }
}

#[test]
fn a_poly_edge_runs_at_even_speed() {
    // POLY splines arrive as the degenerate cubic [a, a, b, b].
    let (a, b) = ([0.0, 0.0, 0.0], [3.0, 0.0, 0.0]);
    let fx = TubeFixture {
        name: "poly",
        segments: vec![[a, a, b, b]],
        seg_radii: vec![[1.0, 1.0]],
        is_cyclic: false,
        radius: 0.2,
    };
    let (pieces, _, _) = decode_rows(&fx.rows());
    assert_eq!(pieces.len(), 1);
    assert!((pieces[0].point(0.5)[0] - 1.5).abs() <= 1e-6);
    assert!((piece_length(&pieces[0]) - 3.0).abs() <= 1e-4);
}

#[test]
fn rows_fit_the_budget_and_bounds_hold() {
    for fx in fixtures() {
        let full = fx.rows();
        let (pieces, group_size, n_groups) = decode_rows(&full);
        assert_eq!(
            full.len(),
            1 + curve::TUBE_GROUP_ROWS * n_groups + curve::TUBE_PIECE_ROWS * pieces.len()
        );
        assert_eq!(n_groups, pieces.len().div_ceil(group_size));
        // The capsule and sphere bounds really contain their curve.
        for (i, pc) in pieces.iter().enumerate() {
            let e = [
                pc.c1[0] + pc.c2[0] + pc.c3[0],
                pc.c1[1] + pc.c2[1] + pc.c3[1],
                pc.c1[2] + pc.c2[2] + pc.c3[2],
            ];
            let (lo, hi) = (
                full[1 + 2 * (i / group_size)],
                full[2 + 2 * (i / group_size)],
            );
            let rmin = full[1 + 2 * n_groups + curve::TUBE_PIECE_ROWS * i + 4][3];
            for k in 0..=64 {
                let t = k as f64 / 64.0;
                let x = pc.point(t);
                let q = [x[0] - pc.p0[0], x[1] - pc.p0[1], x[2] - pc.p0[2]];
                let ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                let u = ((q[0] * e[0] + q[1] * e[1] + q[2] * e[2]) / ee).clamp(0.0, 1.0);
                let off = dist(q, [e[0] * u, e[1] * u, e[2] * u]);
                assert!(off <= pc.dev + 1e-6, "{}: capsule bound", fx.name);
                assert!(pc.radius(t) <= pc.rmax + 1e-6, "{}: radius bound", fx.name);
                assert!(pc.radius(t) >= rmin - 1e-6, "{}: radius floor", fx.name);
                assert!(
                    (0..3).all(|a| x[a] >= lo[a] - 1e-6 && x[a] <= hi[a] + 1e-6),
                    "{}: group box",
                    fx.name
                );
            }
        }
        // A tight budget builds fewer rows, never more than asked, and still
        // describes the whole path when it can.
        for budget in [full.len() - 1, full.len() / 2, 40, 12] {
            let small = curve::tube_buffer(
                &fx.segments,
                &fx.seg_radii,
                false,
                [0.0; 3],
                fx.radius,
                budget,
            )
            .map(widen);
            if let Some(rows) = small {
                assert!(
                    rows.len() <= budget,
                    "{}: {} rows > {budget}",
                    fx.name,
                    rows.len()
                );
            }
        }
        assert!(
            curve::tube_buffer(&fx.segments, &fx.seg_radii, false, [0.0; 3], fx.radius, 7)
                .map(widen)
                .is_none()
        );
    }
}

#[test]
fn the_profile_read_back_is_the_radius_the_rows_carry() {
    // `tube_radius_profile` is what the proxy mesh follows: it must be the
    // radius `tube_buffer` packed, at the caller's own parameter.
    let gap = 0.3;
    let fx = beads("neck", &[gap, gap], &[1.6, 0.3, 1.6], 0.25, Join::Even);
    let read = curve::tube_radius_profile(&fx.segments, &fx.seg_radii, false, fx.radius, 4);
    assert_eq!(read.len(), 2);
    let (pieces, _, _) = decode_rows(&fx.rows());
    for (i, row) in read.iter().enumerate() {
        assert_eq!(row.len(), 5);
        for (k, &want) in row.iter().enumerate() {
            let x = gap * (i as f64 + k as f64 / 4.0);
            // The piece over this station (an even-speed line: t is linear).
            let pc = pieces
                .iter()
                .find(|pc| pc.point(0.0)[0] <= x + 1e-9 && x <= pc.point(1.0)[0] + 1e-9)
                .expect("a piece over the station");
            let t = (x - pc.point(0.0)[0]) / (pc.point(1.0)[0] - pc.point(0.0)[0]);
            let got = pc.radius(t.clamp(0.0, 1.0));
            assert!(
                (got - want).abs() <= 0.025 * want,
                "segment {i} step {k}: rows {got} vs read back {want}"
            );
        }
    }
    // The thin point is filled; the fat ones stand.
    assert!(read[1][0] > 1.0 && (read[0][0] - 1.6).abs() <= 1e-9);
    // A POLY edge eases in and out: its own t = 0.25 is 5/32 of the way.
    let (a, b) = ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
    let poly = curve::tube_radius_profile(&[[a, a, b, b]], &[[0.5, 1.5]], false, 0.2, 4);
    assert!((poly[0][1] - (0.5 + 5.0 / 32.0)).abs() <= 1e-9);
    assert!(curve::tube_radius_profile(&[], &[], false, 0.2, 4).is_empty());
}

// --- the self blend ----------------------------------------------------------

fn unit(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-300);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn gradient(f: &dyn Fn([f64; 3]) -> f64, p: [f64; 3], e: f64) -> [f64; 3] {
    let mut g = [0.0; 3];
    for k in 0..3 {
        let (mut a, mut b) = (p, p);
        a[k] += e;
        b[k] -= e;
        g[k] = (f(a) - f(b)) / (2.0 * e);
    }
    g
}

/// `p` moved onto the surface `f = 0` along the gradient, with the unit
/// normal there — read over a stencil `wide` across, as a renderer reads it
/// off a grid, so a step of a few 1e-5 in the field (the walk's own noise
/// where two valleys nearly tie) is not taken for a fold. `None` when `p`
/// does not land.
fn onto_surface(
    f: &dyn Fn([f64; 3]) -> f64,
    mut p: [f64; 3],
    wide: f64,
) -> Option<([f64; 3], [f64; 3])> {
    for _ in 0..8 {
        let g = gradient(f, p, 2e-5);
        let gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        if gg < 1e-12 {
            return None;
        }
        let d = f(p);
        for k in 0..3 {
            p[k] -= d * g[k] / gg;
        }
    }
    (f(p).abs() <= 1e-6).then(|| (p, unit(gradient(f, p, wide))))
}

/// The sharpest INWARD turn of the surface `f = 0` near the points of
/// `seeds`: the angle between the normals at two surface points a short step
/// apart (two steps at right angles from every seed), per unit of that step,
/// times `scale` (the tube's radius) — a size-free curvature. A fillet as
/// round as the tube is thick reads 1 at any step; a crease reads its whole
/// angle over one step, so half the step doubles the reading.
fn sharpest_fold(f: &dyn Fn([f64; 3]) -> f64, seeds: &[[f64; 3]], scale: f64, step: f64) -> f64 {
    let step = step * scale;
    let mut rng = Lcg(0xF01D);
    let mut worst = 0.0f64;
    for &seed in seeds {
        let any = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ];
        let Some((a, na)) = onto_surface(f, seed, 0.5 * step) else {
            continue;
        };
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ]
        };
        let first = unit(cross(na, any));
        for side in [first, cross(na, first)] {
            let moved = [
                a[0] + step * side[0],
                a[1] + step * side[1],
                a[2] + step * side[2],
            ];
            let Some((b, nb)) = onto_surface(f, moved, 0.5 * step) else {
                continue;
            };
            let apart = dist(a, b);
            if apart < 0.25 * step || apart > 4.0 * step {
                continue;
            }
            // Inward: the two normals lean toward each other.
            let lean = (nb[0] - na[0]) * (b[0] - a[0])
                + (nb[1] - na[1]) * (b[1] - a[1])
                + (nb[2] - na[2]) * (b[2] - a[2]);
            if lean >= 0.0 {
                continue;
            }
            let cos = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]).clamp(-1.0, 1.0);
            worst = worst.max(cos.acos() / apart * scale);
        }
    }
    worst
}

#[test]
fn a_tube_that_does_not_meet_itself_carries_no_blend() {
    // The muscle and the wires: no piece is marked, so the kernel never
    // leaves the plain walk and the rows are what they were. (The fixtures'
    // S is tighter than it is thick at both bends, and is marked.)
    for fx in fixtures() {
        if fx.name != "s_curve" {
            assert_eq!(fx.blend(), (0.0, 0), "{}", fx.name);
        }
    }
    // Fat points in a straight row neither bend nor fold back.
    let fx = beads(
        "beads",
        &[0.35; 4],
        &[0.3, 1.6, 0.3, 1.2, 0.3],
        0.25,
        Join::Even,
    );
    assert_eq!(fx.blend(), (0.0, 0));
}

#[test]
fn a_tube_that_overlaps_itself_joins_itself_with_a_fillet() {
    for fx in folded_fixtures() {
        let (strength, nodes) = fx.blend();
        assert!(strength > 0.0 && nodes > 0, "{}: not marked", fx.name);
        let (plain, blended) = (fx.exact_evaluator(), fx.evaluator());
        let scale = fx.radius * fx.max_rel_radius();
        let seeds = band_points(&fx, 16000, 0x5EED);

        // The blend only ever adds to the tube, by at most one reach of
        // the fattest point; far away the field is the plain one less
        // exactly that, so no sample reads more than its distance to the
        // blended surface.
        let cap = strength * scale;
        let mut most = 0.0f64;
        for p in seeds.iter().chain(&bbox_points(&fx, 2000, 0xB0B)) {
            let (a, b) = (plain(*p), blended(*p));
            assert!(
                b <= a + 1e-9,
                "{}: the blend raised the field at {p:?}",
                fx.name
            );
            assert!(
                a - b <= cap * (1.0 + 1e-5),
                "{}: {} lower at {p:?}",
                fx.name,
                a - b
            );
            if a >= 5.0 * cap * (1.0 + 1e-5) {
                assert!(
                    (a - b - cap).abs() <= 1e-5 * cap,
                    "{}: far field at {p:?}",
                    fx.name
                );
            } else if a <= 1.5 * cap {
                most = most.max(a - b);
            }
        }
        assert!(
            most > 0.02 * scale,
            "{}: the blend did nothing ({most})",
            fx.name
        );

        // The crease is gone. The plain union turns through a finite angle
        // across one step somewhere; the blended surface reads a fillet's
        // curvature at either step. (The hairpin's two legs meet nearly head
        // on: a deep, narrow fillet, 30 against the others' 10.)
        let before = sharpest_fold(&plain, &seeds, scale, 4e-3);
        let after = sharpest_fold(&blended, &seeds, scale, 8e-3);
        let after_fine = sharpest_fold(&blended, &seeds, scale, 4e-3);
        println!(
            "{}: sharpest inward turn {before:.1} -> {after:.1} ({after_fine:.1} at half the step), {nodes} nodes",
            fx.name
        );
        assert!(
            before > 60.0,
            "{}: the plain tube has no crease ({before})",
            fx.name
        );
        assert!(
            after.max(after_fine) < 45.0 && after_fine < 0.25 * before,
            "{}: the blended tube still creases ({after}, {after_fine})",
            fx.name
        );
    }
}

#[test]
fn the_blended_field_is_continuous_and_nearly_one_lipschitz() {
    // The blend is a smooth union with a reach that follows the local
    // radius, so its slope may pass 1 by a little where two stretches of
    // different thickness meet; it never jumps.
    let mut worst = 0.0f64;
    for (k, fx) in folded_fixtures().iter().enumerate() {
        let f = fx.evaluator();
        let pts = probe_points(fx, 0xFADE + k as u64);
        let mut rng = Lcg(0xD1CE + k as u64);
        for a in &pts {
            for reach in [1e-4, 0.05, 0.3] {
                let b = [
                    a[0] + rng.range(-reach, reach),
                    a[1] + rng.range(-reach, reach),
                    a[2] + rng.range(-reach, reach),
                ];
                let gap = dist(*a, b);
                let slope = (f(*a) - f(b)).abs() / gap.max(1e-12);
                if gap > 1e-6 {
                    worst = worst.max(slope);
                }
                assert!(
                    (f(*a) - f(b)).abs() <= 1.02 * gap + 4e-6,
                    "{} #{k}: |f(a)-f(b)| = {} over |a-b| = {gap} at {a:?}",
                    fx.name,
                    (f(*a) - f(b)).abs()
                );
            }
        }
    }
    println!("steepest blended slope = {worst}");
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
