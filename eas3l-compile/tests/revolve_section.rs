//! CURVE_REVOLVE of a SECTION — a Lathe that turns a star, a polygon, a
//! rectangle rather than its points (`eas3l_compile::curve::revolve_polygon_buffer`):
//! the faces packer's polygon, the rows a Section's extrusion reads, read by
//! the revolve kernel at (distance from the axis, height). Pinned against an
//! oracle that shares no code with the packer or the kernel — the polygon
//! filleted from its corners' own angles, each arc in chords a twentieth of
//! the bar off it, a point-in-polygon test and polyline distances:
//!
//! * a RING (the polygon off the axis) turns whole: the field is the distance
//!   to its outline at (distance from the axis, height), every corner's arc
//!   the circle it is;
//! * a BALL (the polygon centred on the axis) turns its half at x >= 0: the
//!   surface is that half's exactly, and so is the field wherever the
//!   polygon mirrors itself about the axis; where it does not, the field is
//!   never more than the distance to the surface, and is that distance
//!   wherever the turned half's edges are the nearest;
//! * a Ring holds no stretch of its axis, a Ball does (`revolve_holds_axis`),
//!   so only a Ball's notch is rounded;
//! * heights are centred on the prim's box, the axis stays at 0;
//! * the field is one-Lipschitz.

use eas3l_compile::curve::{revolve_holds_axis, revolve_polygon_buffer};
use eas3l_sdf::primitives::sd_curve_revolve;

type Pt = [f64; 2];

/// The f32 rows' rounding, for profiles a unit across.
const BAR: f64 = 3e-6;

/// A star of `n` points, its tips at `radius` (the first on +x), its valleys
/// at `inner` of it, counter-clockwise.
fn star(n: usize, inner: f64, radius: f64) -> Vec<Pt> {
    (0..2 * n)
        .map(|k| {
            let a = std::f64::consts::PI * k as f64 / n as f64;
            let r = if k % 2 == 0 { radius } else { radius * inner };
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

/// A regular polygon of `n` sides with a flat side facing +x (the Prism's
/// way), its corners at `radius`.
fn polygon(n: usize, radius: f64) -> Vec<Pt> {
    let half = std::f64::consts::PI / n as f64;
    (0..n)
        .map(|k| {
            let a = half + 2.0 * half * k as f64;
            [radius * a.cos(), radius * a.sin()]
        })
        .collect()
}

/// A rectangle `w` wide and `h` high round the origin.
fn rectangle(w: f64, h: f64) -> Vec<Pt> {
    let (a, b) = (0.5 * w, 0.5 * h);
    vec![[a, b], [-a, b], [-a, -b], [a, -b]]
}

fn moved(pts: &[Pt], dx: f64, dz: f64) -> Vec<Pt> {
    pts.iter().map(|p| [p[0] + dx, p[1] + dz]).collect()
}

/// THE ORACLE's outline: `sharp` with every corner filleted by `round` — its
/// setback `round * tan(turn / 2)` held to half of each of its two edges,
/// the centre on the corner's bisector — as a fine polygon.
fn filleted(sharp: &[Pt], round: f64) -> Vec<Pt> {
    let n = sharp.len();
    let mut out = Vec::new();
    for j in 0..n {
        let (before, at, after) = (sharp[(j + n - 1) % n], sharp[j], sharp[(j + 1) % n]);
        let to = |q: Pt| {
            let (x, y) = (q[0] - at[0], q[1] - at[1]);
            let l = x.hypot(y);
            ([x / l, y / l], l)
        };
        let ((db, lb), (da, la)) = (to(before), to(after));
        let alpha = 0.5 * (db[0] * da[0] + db[1] * da[1]).clamp(-1.0, 1.0).acos();
        let turn = std::f64::consts::PI - 2.0 * alpha;
        if round <= 0.0 || turn < 1e-6 {
            out.push(at);
            continue;
        }
        let setback = (round / alpha.tan()).min(0.5 * lb).min(0.5 * la);
        let r = setback * alpha.tan();
        let a = [at[0] + db[0] * setback, at[1] + db[1] * setback];
        let b = [at[0] + da[0] * setback, at[1] + da[1] * setback];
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
        let step = 2.0 * (1.0 - 0.05 * BAR / r.max(BAR)).acos();
        let count = ((sweep.abs() / step).ceil() as usize).clamp(8, 40_000);
        for k in 0..=count {
            let t = a0 + sweep * k as f64 / count as f64;
            out.push([c[0] + r * t.cos(), c[1] + r * t.sin()]);
        }
    }
    out
}

fn segment_distance(q: Pt, a: Pt, b: Pt) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    let t = if l2 > 0.0 {
        (((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (q[0] - a[0] - t * d[0]).hypot(q[1] - a[1] - t * d[1])
}

fn inside(q: Pt, poly: &[Pt]) -> bool {
    let n = poly.len();
    let mut odd = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > q[1]) != (b[1] > q[1])
            && q[0] < a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        {
            odd = !odd;
        }
    }
    odd
}

/// The distance from `q` to the parts of the closed outline `poly` on the
/// side `keep` says of the axis — each edge cut at the axis.
fn side_distance(q: Pt, poly: &[Pt], keep: impl Fn(f64) -> bool) -> f64 {
    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ka, kb) = (keep(a[0]), keep(b[0]));
        if !ka && !kb {
            continue;
        }
        let (mut a, mut b) = (a, b);
        if ka != kb {
            let t = a[0] / (a[0] - b[0]);
            let cut = [0.0, a[1] + (b[1] - a[1]) * t];
            if ka {
                b = cut;
            } else {
                a = cut;
            }
        }
        best = best.min(segment_distance(q, a, b));
    }
    best
}

struct Case {
    name: &'static str,
    /// The polygon in the revolve plane, its heights as the shape has them.
    poly: Vec<Pt>,
    round: f64,
    /// It mirrors itself about the axis.
    mirrored: bool,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for round in [0.0, 0.015, 0.06] {
        out.push(Case {
            name: "star 5 ring",
            poly: moved(&star(5, 0.5, 0.3), 0.7, 0.2),
            round,
            mirrored: false,
        });
        out.push(Case {
            name: "rectangle ring",
            poly: moved(&rectangle(0.4, 0.2), 0.5, -0.1),
            round,
            mirrored: false,
        });
        out.push(Case {
            name: "star 6 ball",
            poly: moved(&star(6, 0.6, 0.4), 0.0, 0.1),
            round,
            mirrored: true,
        });
        out.push(Case {
            name: "hexagon ball",
            poly: moved(&polygon(6, 0.4), 0.0, 0.0),
            round,
            mirrored: true,
        });
        out.push(Case {
            name: "star 5 ball",
            poly: moved(&star(5, 0.5, 0.4), 0.0, -0.05),
            round,
            mirrored: false,
        });
        out.push(Case {
            name: "pentagon ball",
            poly: moved(&polygon(5, 0.4), 0.0, 0.0),
            round,
            mirrored: false,
        });
    }
    out
}

/// The case's rows, its heights centred on `center_y`.
fn rows(case: &Case, center_y: f64) -> Vec<[f64; 4]> {
    let n = case.poly.len();
    revolve_polygon_buffer(&case.poly, &vec![case.round; n], &[], &[], center_y, 16_384)
        .map(widen)
        .expect("polygon rows")
}

fn height_range(poly: &[Pt]) -> (f64, f64) {
    let lo = poly.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let hi = poly.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    (lo, hi)
}

#[test]
fn a_turned_section_reads_as_its_outline() {
    let mut rng = 0x5EC7_10A1_u64;
    let mut next = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let (mut worst_exact, mut worst_over, mut conservative) = (0.0f64, 0.0f64, 0usize);
    let mut worst_under = 0.0f64;
    for case in cases() {
        let (lo, hi) = height_range(&case.poly);
        let centre = 0.5 * (lo + hi);
        let rows = rows(&case, centre);
        let outline = filleted(&case.poly, case.round);
        let reach = case.poly.iter().map(|p| p[0]).fold(0.0, f64::max);
        let ring = case.poly.iter().all(|p| p[0] >= 0.0);
        for _ in 0..2500 {
            // A point of space round the solid, in the prim's frame (heights
            // from the box's middle).
            let (r, z) = (
                (reach + 0.15) * next(),
                lo - 0.15 + (hi - lo + 0.3) * next(),
            );
            let phi = std::f64::consts::TAU * next();
            let p = [r * phi.cos(), r * phi.sin(), z - centre];
            let got = sd_curve_revolve(p, std::f64::consts::TAU, 0.0, 0.0, &rows);
            let q = [r, z];
            let sign = if inside(q, &outline) { -1.0 } else { 1.0 };
            // The surface the solid has: all of a ring's outline; a ball's at
            // x >= 0 only (the axis is no surface).
            let near = side_distance(q, &outline, |x| ring || x >= 0.0);
            let want = sign * near;
            if ring || case.mirrored {
                worst_exact = worst_exact.max((got - want).abs());
                assert!(
                    (got - want).abs() <= BAR,
                    "{} round {}: at (r {r}, z {z}) the field {got}, the outline {want}",
                    case.name,
                    case.round
                );
            } else {
                // Never more than the distance to the surface; that distance
                // where the turned half's edges are the nearest.
                let far_side = side_distance(q, &outline, |x| x < 0.0);
                worst_over = worst_over.max(got.abs() - near);
                assert!(
                    got.abs() <= near + BAR && (got < 0.0) == (want < 0.0) || near <= BAR,
                    "{} round {}: at (r {r}, z {z}) the field {got} past the surface {want}",
                    case.name,
                    case.round
                );
                if near < far_side - BAR {
                    assert!(
                        (got - want).abs() <= BAR,
                        "{} round {}: at (r {r}, z {z}) the field {got}, the half {want}",
                        case.name,
                        case.round
                    );
                } else {
                    conservative += 1;
                    worst_under = worst_under.max(near - got.abs());
                }
            }
        }
    }
    assert!(
        conservative > 0,
        "the asymmetric balls have a near far side somewhere"
    );
    println!(
        "worst |turned section - oracle|: {worst_exact:e}; asymmetric balls: never over by \
         more than {worst_over:e}, {conservative} samples read their far half, at most \
         {worst_under:.4} under the distance there"
    );
}

#[test]
fn only_a_ball_holds_its_axis() {
    for case in cases() {
        let (lo, hi) = height_range(&case.poly);
        let holds = revolve_holds_axis(&rows(&case, 0.5 * (lo + hi)));
        let ring = case.poly.iter().all(|p| p[0] >= 0.0);
        assert_eq!(holds, !ring, "{}", case.name);
    }
}

#[test]
fn heights_are_centred_on_the_box() {
    // The same profile built round two centres: the field moves with it.
    let case = &cases()[0];
    let (a, b) = (rows(case, 0.0), rows(case, 0.3));
    for (ra, rb) in [(0.5, 0.0), (0.8, 0.25), (0.95, -0.1)] {
        let fa = sd_curve_revolve([ra, 0.0, rb], std::f64::consts::TAU, 0.0, 0.0, &a);
        let fb = sd_curve_revolve([ra, 0.0, rb - 0.3], std::f64::consts::TAU, 0.0, 0.0, &b);
        assert!((fa - fb).abs() <= BAR, "{fa} / {fb}");
    }
    // Too few vertices, or more rows than the budget: nothing.
    assert!(
        revolve_polygon_buffer(&[[0.5, 0.0], [0.7, 0.0]], &[0.0; 2], &[], &[], 0.0, 99)
            .map(widen)
            .is_none()
    );
    assert!(
        revolve_polygon_buffer(&case.poly, &vec![0.0; case.poly.len()], &[], &[], 0.0, 9)
            .map(widen)
            .is_none()
    );
}

#[test]
fn a_turned_section_is_one_lipschitz() {
    let mut rng = 0x0E7_11B5_u64;
    let mut next = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for case in cases() {
        let (lo, hi) = height_range(&case.poly);
        let rows = rows(&case, 0.5 * (lo + hi));
        for angle in [std::f64::consts::TAU, 4.0, 2.0] {
            for _ in 0..1500 {
                let a = [1.6 * next() - 0.8, 1.6 * next() - 0.8, 1.2 * next() - 0.6];
                for reach in [1e-4, 0.1] {
                    let b = [
                        a[0] + reach * (2.0 * next() - 1.0),
                        a[1] + reach * (2.0 * next() - 1.0),
                        a[2] + reach * (2.0 * next() - 1.0),
                    ];
                    let gap =
                        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                            .sqrt();
                    let (fa, fb) = (
                        sd_curve_revolve(a, angle, 0.0, 0.0, &rows),
                        sd_curve_revolve(b, angle, 0.0, 0.0, &rows),
                    );
                    assert!(
                        (fa - fb).abs() <= gap * (1.0 + 1e-6) + 4e-6,
                        "{} at angle {angle}: |f(a)-f(b)| = {} over {gap}",
                        case.name,
                        (fa - fb).abs()
                    );
                }
            }
        }
    }
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
