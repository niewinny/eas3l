//! The Field's own Taper (Chisel 6): a PRISM's and an extruded outline's
//! cross-section scaled toward the top (`taper_slice`), its distance scaled
//! back and the field corrected by `taper_lipschitz`; an outline's Draft
//! (every wall moved in by tan(angle) per unit of height).

use super::curve_faces_tests::round_box_buf;
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

fn prism(
    p: [f64; 3],
    sides: f64,
    he: [f64; 3],
    bevel: f64,
    bevel_profile: f64,
    cap: f64,
    cap_profile: f64,
    taper: f64,
) -> f64 {
    sd_bevel_family(
        PRIM_PRISM,
        p,
        he,
        sides,
        bevel,
        bevel_profile,
        0.0,
        cap,
        cap_profile,
        0.0,
        taper,
    )
}

#[test]
fn no_taper_is_the_untapered_field_bit_for_bit() {
    let mut rng = Rng(7);
    let faces = round_box_buf(0.8, 0.2);
    for _ in 0..20_000 {
        let p = [
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
        ];
        let he = [
            rng.range(0.2, 1.5),
            rng.range(0.2, 1.5),
            rng.range(0.2, 1.5),
        ];
        for sides in [3.0, 6.0] {
            let a = prism(p, sides, he, 0.1, 0.0, 0.05, 0.0, 0.0);
            let stage = if sides == 3.0 {
                bevel_triangle(p, he, 0.1, 0.0, 0.0, 0.05)
            } else {
                bevel_ngon(p, 6, he[0].min(he[1]), 0.1, 0.0, 0.0, 0.05)
            };
            let b = bevel_stage_2(stage, p[2], he[2], 0.0, 0.0);
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let a = sd_curve_faces_tapered(p, [1.0, 1.0, he[2]], 0.05, 0.0, 0.0, 0.0, &faces);
        let b = sd_curve_faces(p, [1.0, 1.0, he[2]], 0.05, 0.0, 0.0, &faces);
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn a_tapered_hexagon_prism_is_the_scaled_hexagon_at_every_height() {
    // A sharp hexagon (circumradius 1, half-height 1) tapered to half its size
    // at the top: at height z the face centres sit at inradius * s(z).
    let he = [1.0, 1.0, 1.0];
    let in_r = (std::f64::consts::PI / 6.0).cos();
    for k in 0..=10 {
        let z = -0.95 + 1.9 * f64::from(k) / 10.0;
        let s = taper_slice(0.5, z, 1.0);
        let on = prism([in_r * s, 0.0, z], 6.0, he, 0.0, 0.0, 0.0, 0.0, 0.5);
        assert!(on.abs() < 1e-9, "z {z}: {on}");
        assert!(prism([in_r * s - 0.01, 0.0, z], 6.0, he, 0.0, 0.0, 0.0, 0.0, 0.5) < 0.0);
        assert!(prism([in_r * s + 0.01, 0.0, z], 6.0, he, 0.0, 0.0, 0.0, 0.0, 0.5) > 0.0);
    }
}

#[test]
fn a_pointed_top_closes() {
    let he = [1.0, 1.0, 1.0];
    // Just under the apex on the axis: inside; just above: outside.
    assert!(prism([0.0, 0.0, 0.99], 4.0, he, 0.0, 0.0, 0.0, 0.0, 1.0) < 0.0);
    assert!(prism([0.0, 0.0, 1.01], 4.0, he, 0.0, 0.0, 0.0, 0.0, 1.0) > 0.0);
    // Halfway up, a point at the base's half-inradius is on the surface.
    let in_r = (std::f64::consts::PI / 4.0).cos();
    let mid = prism([in_r * 0.5, 0.0, 0.0], 4.0, he, 0.0, 0.0, 0.0, 0.0, 1.0);
    assert!(mid.abs() < 1e-9, "{mid}");
}

/// The largest difference quotient |f(a) - f(b)| / |a - b| over random pairs
/// near the shape (a 1-Lipschitz field never exceeds 1, kinks included).
fn worst_quotient(f: &dyn Fn([f64; 3]) -> f64, rng: &mut Rng, span: f64) -> f64 {
    let mut worst = 0.0_f64;
    for _ in 0..4000 {
        let a = [
            rng.range(-span, span),
            rng.range(-span, span),
            rng.range(-span, span),
        ];
        for h in [1e-4, 1e-2, 0.2] {
            let u = [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ];
            let n = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-9);
            let b = [
                a[0] + h * u[0] / n,
                a[1] + h * u[1] / n,
                a[2] + h * u[2] / n,
            ];
            worst = worst.max((f(a) - f(b)).abs() / h);
        }
    }
    worst
}

#[test]
fn tapered_prisms_are_one_lipschitz() {
    let mut rng = Rng(11);
    for case in 0..60 {
        let sides = [3.0, 4.0, 6.0, 8.0][case % 4];
        let he = [
            rng.range(0.3, 1.2),
            rng.range(0.3, 1.2),
            rng.range(0.15, 1.2),
        ];
        let bevel = [0.0, rng.range(0.0, 0.3)][case % 2];
        let bevel_profile = [0.0, 1.0, 2.0][case % 3];
        let cap = [0.0, rng.range(0.0, 0.2)][(case / 2) % 2];
        let cap_profile = [0.0, 1.0, 2.0][(case / 3) % 3];
        let taper = rng.range(0.05, 1.0);
        let f = |p: [f64; 3]| prism(p, sides, he, bevel, bevel_profile, cap, cap_profile, taper);
        let worst = worst_quotient(&f, &mut rng, 1.6);
        assert!(
            worst <= 1.0 + 1e-6,
            "case {case}: sides {sides} he {he:?} bevel {bevel}/{bevel_profile} cap {cap}/{cap_profile} \
             taper {taper}: worst quotient {worst}"
        );
    }
}

#[test]
fn a_drafted_square_is_inset_by_its_slope_at_every_height() {
    // A square of half-size 0.8 (corners rounded 0.2), 0.6 tall, drafted 20
    // degrees: at height z the wall stands tan(20) (z + hz) in from the
    // bottom's, the middle of each side on the surface.
    let faces = round_box_buf(0.8, 0.2);
    let he = [0.8, 0.8, 0.3];
    let slope = 20f64.to_radians().tan();
    for z in [-0.3, -0.1, 0.0, 0.2, 0.29] {
        let inset = slope * (z + he[2]);
        let side = sd_curve_faces_tapered([0.8 - inset, 0.0, z], he, 0.0, 0.0, 0.0, -slope, &faces);
        assert!(side.abs() < 1e-9, "z {z}: {side}");
        let out = sd_curve_faces_tapered([0.9 - inset, 0.0, z], he, 0.0, 0.0, 0.0, -slope, &faces);
        assert!(out > 0.0, "z {z}: {out}");
    }
    // A Draft of no angle is the straight outline, bit for bit.
    let p = [0.31, -0.62, 0.17];
    assert_eq!(
        sd_curve_faces_tapered(p, he, 0.05, 1.0, 0.0, -0.0, &faces).to_bits(),
        sd_curve_faces(p, he, 0.05, 1.0, 0.0, &faces).to_bits()
    );
}

#[test]
fn a_drafted_outline_is_one_lipschitz() {
    let mut rng = Rng(17);
    for case in 0..30 {
        let s = rng.range(0.4, 1.0);
        let faces = round_box_buf(s, rng.range(0.0, s * 0.8));
        let he = [s, s, rng.range(0.15, 1.2)];
        let rounding = [0.0, rng.range(0.0, 0.15)][case % 2];
        let profile = [0.0, 1.0, 2.0][case % 3];
        let slope = rng.range(1.0, 60.0).to_radians().tan();
        let f = |p: [f64; 3]| sd_curve_faces_tapered(p, he, rounding, profile, 0.0, -slope, &faces);
        let worst = worst_quotient(&f, &mut rng, 1.6);
        assert!(
            worst <= 1.0 + 1e-6,
            "case {case}: he {he:?} rounding {rounding}/{profile} slope {slope}: worst quotient {worst}"
        );
    }
}

#[test]
fn a_tapered_outline_is_one_lipschitz() {
    let mut rng = Rng(13);
    for case in 0..30 {
        let s = rng.range(0.4, 1.0);
        let faces = round_box_buf(s, rng.range(0.0, s * 0.8));
        let he = [s, s, rng.range(0.15, 1.2)];
        let rounding = [0.0, rng.range(0.0, 0.15)][case % 2];
        let profile = [0.0, 1.0, 2.0][case % 3];
        let taper = rng.range(0.05, 1.0);
        let f = |p: [f64; 3]| sd_curve_faces_tapered(p, he, rounding, profile, 0.0, taper, &faces);
        let worst = worst_quotient(&f, &mut rng, 1.6);
        assert!(
            worst <= 1.0 + 1e-6,
            "case {case}: he {he:?} rounding {rounding}/{profile} taper {taper}: worst quotient {worst}"
        );
    }
}
