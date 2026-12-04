//! PRISM — the regular polygon's fold takes any number of sides (Chisel 6:
//! ONE Polygon in the Field's Profile list, extruded by the Prism,
//! up to a Section's 64 sides; the panel offered 3 to 8). Pinned against the
//! polygon itself — its corners on the circumradius, a flat side on +X — with
//! a point-in-polygon test and edge distances, none of which share code with
//! the formula (`eas3l_sdf::primitives::sd_bevel_family`, WGSL `sdNgonPrism`'s
//! mirror):
//!
//! * without a Side Rounding the surface is the polygon's prism exactly, at
//!   any count, and the field never reads more than the distance to it;
//! * the field is one-Lipschitz at any count, Side Rounding and Cap
//!   Rounding included (the formula's own corner correction);
//! * with a Side Rounding the corner is the formula's own, not a circle's
//!   arc: it stands inside the arc a Section draws by a share of the
//!   rounding that grows with the count (printed: the Prism's look, as at
//!   5 to 8 sides).

use eas3l_compile::schema::primitives::PRIM_PRISM;
use eas3l_sdf::primitives::sd_bevel_family;

type Pt = [f64; 2];

/// The prism of `n` sides, circumradius `r` and half height `hz`, as the
/// evaluator asks for it.
fn ngon_prism(
    p: [f64; 3],
    n: usize,
    r: f64,
    hz: f64,
    bevel: f64,
    bevel_profile: f64,
    cap: f64,
) -> f64 {
    sd_bevel_family(
        PRIM_PRISM,
        p,
        [r, r, hz],
        n as f64,
        bevel,
        bevel_profile,
        0.0,
        cap,
        0.0,
        0.0,
        0.0,
    )
}

/// The regular `n`-gon of circumradius `r` with a flat side on +X.
fn polygon(n: usize, r: f64) -> Vec<Pt> {
    let half = std::f64::consts::PI / n as f64;
    (0..n)
        .map(|k| {
            let a = half + 2.0 * half * k as f64;
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

fn segment_distance(q: Pt, a: Pt, b: Pt) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    let t = (((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0);
    (q[0] - a[0] - t * d[0]).hypot(q[1] - a[1] - t * d[1])
}

/// The exact signed distance to the closed polygon `poly`.
fn polygon_sdf(q: Pt, poly: &[Pt]) -> f64 {
    let n = poly.len();
    let (mut best, mut odd) = (f64::INFINITY, false);
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        best = best.min(segment_distance(q, a, b));
        if (a[1] > q[1]) != (b[1] > q[1])
            && q[0] < a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        {
            odd = !odd;
        }
    }
    if odd {
        -best
    } else {
        best
    }
}

/// The exact signed distance to the polygon's prism, `hz` the half height.
fn prism_sdf(p: [f64; 3], poly: &[Pt], hz: f64) -> f64 {
    let d2 = polygon_sdf([p[0], p[1]], poly);
    let dz = p[2].abs() - hz;
    d2.max(0.0).hypot(dz.max(0.0)) + d2.max(dz).min(0.0)
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

const COUNTS: [usize; 9] = [4, 5, 6, 8, 9, 12, 24, 40, 64];

#[test]
fn a_sharp_prism_of_any_count_is_its_polygon() {
    let mut rng = Lcg(0x9815_0001);
    for n in COUNTS {
        for (r, hz) in [(1.0, 0.6), (0.05, 0.02)] {
            let poly = polygon(n, r);
            for _ in 0..4000 {
                let p = [
                    (2.6 * rng.next() - 1.3) * r,
                    (2.6 * rng.next() - 1.3) * r,
                    (2.6 * rng.next() - 1.3) * hz,
                ];
                let got = ngon_prism(p, n, r, hz, 0.0, 0.0, 0.0);
                let want = prism_sdf(p, &poly, hz);
                // The same side, and never more than the distance.
                assert!(
                    (got < 0.0) == (want < 0.0) || want.abs() <= 1e-9 * r,
                    "{n} sides r {r}: at {p:?} the field {got}, the prism {want}"
                );
                assert!(
                    got.abs() <= want.abs() + 1e-9 * r,
                    "{n} sides r {r}: {got} past {want}"
                );
            }
            // On the surface: the polygon's corners and its sides' middles,
            // at mid height, read zero.
            for k in 0..n {
                let (a, b) = (poly[k], poly[(k + 1) % n]);
                for q in [a, [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]] {
                    let got = ngon_prism([q[0], q[1], 0.0], n, r, hz, 0.0, 0.0, 0.0);
                    assert!(
                        got.abs() <= 1e-12 * r.max(1.0),
                        "{n} sides r {r}: {got} at {q:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_prism_of_any_count_is_one_lipschitz() {
    let mut rng = Lcg(0x9815_0002);
    for n in COUNTS {
        for (bevel, profile) in [(0.0, 0.0), (0.05, 0.0), (0.2, 0.0), (0.1, 1.0), (0.1, 2.0)] {
            for cap in [0.0, 0.1] {
                for _ in 0..1500 {
                    let a = [
                        2.6 * rng.next() - 1.3,
                        2.6 * rng.next() - 1.3,
                        1.6 * rng.next() - 0.8,
                    ];
                    for reach in [1e-4, 0.2] {
                        let b = [
                            a[0] + reach * (2.0 * rng.next() - 1.0),
                            a[1] + reach * (2.0 * rng.next() - 1.0),
                            a[2] + reach * (2.0 * rng.next() - 1.0),
                        ];
                        let gap =
                            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                                .sqrt();
                        let f = |p| ngon_prism(p, n, 1.0, 0.6, bevel, profile, cap);
                        assert!(
                            (f(a) - f(b)).abs() <= gap * (1.0 + 1e-9) + 1e-12,
                            "{n} sides bevel {bevel} profile {profile} cap {cap}: slope {}",
                            (f(a) - f(b)).abs() / gap
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_rounded_prism_keeps_its_own_corner() {
    // The Side Rounding's corner: where the surface stands along each ray
    // from the axis, against the polygon whose corners are filleted by
    // circles of the rounding (the arc a Section draws). Printed per count:
    // the Prism's look, which 5 to 8 sides already had.
    for n in COUNTS {
        for bevel in [0.05, 0.2] {
            let poly = polygon(n, 1.0);
            let half = std::f64::consts::PI / n as f64;
            let edge_half = half.sin();
            let setback = (bevel * half.tan()).min(edge_half);
            let radius = setback / half.tan();
            let mut worst = 0.0f64;
            for k in 0..720 {
                let a = std::f64::consts::TAU * k as f64 / 720.0;
                let (mut lo, mut hi) = (0.0, 1.2);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    let p = [mid * a.cos(), mid * a.sin(), 0.0];
                    if ngon_prism(p, n, 1.0, 0.6, bevel, 0.0, 0.0) > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let q = [lo * a.cos(), lo * a.sin()];
                // The filleted polygon's distance there: the polygon shrunk by
                // the fillet's radius, grown back by it.
                let inset: Vec<Pt> = poly
                    .iter()
                    .map(|v| {
                        let l = v[0].hypot(v[1]);
                        let k = (half.cos() - radius) / half.cos() * l / l;
                        [v[0] * k, v[1] * k]
                    })
                    .collect();
                let off = polygon_sdf(q, &inset) - radius;
                worst = worst.max(off.abs());
            }
            println!(
                "{n:2} sides, Side Rounding {bevel}: the surface stands up to {worst:.4} (that is \
                 {:.2} of the rounding) off the circle-filleted polygon",
                worst / bevel
            );
            if n == 4 {
                assert!(
                    worst <= 1e-6,
                    "a square's corners are the circle's: {worst}"
                );
            }
        }
    }
}
