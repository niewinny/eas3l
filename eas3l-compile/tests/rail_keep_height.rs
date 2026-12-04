//! CURVE_RAIL — a section that KEEPS ITS HEIGHT (`RailSection::keep_height`,
//! a Line's rectangle): a point's scale moves the section's width alone.
//! Pinned here against the plain distance to the narrowed rectangle:
//!
//! * the height of a Line is the same at every scale; its width follows the
//!   scale, narrower and wider;
//! * a rounded corner keeps its radius while the width leaves it whole;
//! * the field stays one-Lipschitz along a Line whose scale changes;
//! * the display rings, the reach and the ends' rounding follow the field;
//! * any section that is not a free outline mirrored in its normal axis
//!   ignores the flag, and a section without it is packed to the bit as
//!   before.

mod rail_fixtures;

use eas3l_compile::curve::{self, RailSection};
use eas3l_sdf::primitives::sd_curve_rail;
use rail_fixtures::{straight, Lcg};

/// The f32 rows' rounding, in the units the tests use.
const BAR: f64 = 2e-6;

/// A Line `2 * half_height` high and `2 * half_width` wide, as the add-on
/// writes it (`Variant::Line`): the rectangle outline of that aspect, at
/// the tube radius that holds it. Its outline's `x` is the height (the
/// frame's normal, up from a level path), `y` the width.
fn line(half_height: f64, half_width: f64) -> (Vec<[f64; 2]>, f64) {
    let a = (half_width / half_height).atan();
    let (x, y) = (a.cos(), a.sin());
    let radius = half_height.hypot(half_width);
    (vec![[x, y], [-x, y], [-x, -y], [x, -y]], radius)
}

fn section(outline: &[[f64; 2]], round: f64, keep: bool) -> RailSection<'_> {
    RailSection {
        keep_height: keep,
        smooth: 0.0,
        line: outline,
        sides: 1,
        inner: 0.0,
        mirror: false,
        round,
        profile: 0,
        joints: &[],
    }
}

/// The rows of a straight Line along x from -2 to 2, its two points'
/// scales `scales`.
fn rows(
    outline: &[[f64; 2]],
    radius: f64,
    round: f64,
    keep: bool,
    scales: [f64; 2],
) -> Vec<[f64; 4]> {
    curve::rail_buffer(
        &[straight([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0])],
        &[scales],
        &[[0.0, 0.0]],
        false,
        [0.0; 3],
        radius,
        &section(outline, curve::rail_section_round(round, radius), keep),
        4096,
    )
    .expect("rows")
    .iter()
    .map(|r| r.map(f64::from))
    .collect()
}

/// Distance to a rectangle `|y| <= w`, `|z| <= h` with corners rounded by
/// `r`, in the plane square to the path.
fn rounded_rect(y: f64, z: f64, w: f64, h: f64, r: f64) -> f64 {
    let (qy, qz) = (y.abs() - (w - r), z.abs() - (h - r));
    qy.max(0.0).hypot(qz.max(0.0)) + qy.max(qz).min(0.0) - r
}

#[test]
fn the_height_stays_and_the_width_follows_the_scale() {
    let (outline, radius) = line(0.5, 0.1);
    for s in [0.1, 0.25, 0.6, 1.0, 1.5, 3.0] {
        let rows = rows(&outline, radius, 0.0, true, [s, s]);
        let w = 0.1 * s;
        let mut rng = Lcg(7);
        for _ in 0..400 {
            let y = (rng.next_f64() - 0.5) * 2.0 * (w + 0.3);
            let z = (rng.next_f64() - 0.5) * 2.0 * 0.9;
            let x = (rng.next_f64() - 0.5) * 2.0;
            let field = sd_curve_rail([x, y, z], radius, 0.0, 0.0, 0.0, &rows);
            let want = rounded_rect(y, z, w, 0.5, 0.0);
            if want >= 0.0 && y.hypot(z) <= radius * s.max(1.0) {
                // Outside: the distance itself.
                assert!(
                    (field - want).abs() < BAR * 10.0,
                    "s {s} at ({x}, {y}, {z}): {field} against {want}"
                );
            } else if want < 0.0 {
                // Inside: the right side, never deeper than the truth.
                assert!(
                    field < 0.0 && field >= want - BAR * 10.0,
                    "s {s} inside at ({x}, {y}, {z}): {field} against {want}"
                );
            }
        }
        // The top of the Line is half its height up at every scale.
        let top = sd_curve_rail([0.0, 0.0, 0.6], radius, 0.0, 0.0, 0.0, &rows);
        assert!((top - 0.1).abs() < BAR * 10.0, "s {s}: top {top}");
    }
}

#[test]
fn a_section_that_scales_whole_is_unchanged() {
    let (outline, radius) = line(0.5, 0.1);
    let s = 0.25;
    let plain = rows(&outline, radius, 0.0, false, [s, s]);
    // The uniform scale takes the height in too: the top is at 0.125.
    let top = sd_curve_rail([0.0, 0.0, 0.14], radius, 0.0, 0.0, 0.0, &plain);
    assert!((top - (0.14 - 0.5 * s)).abs() < BAR * 10.0, "{top}");
    // And its rows carry no width: the piece rows' `+5` slot is 0.
    let kept = rows(&outline, radius, 0.0, true, [s, s]);
    assert_eq!(plain.len(), kept.len());
    let base = kept.len() - curve::RAIL_PIECE_ROWS * plain[0][0] as usize;
    for p in 0..plain[0][0] as usize {
        let b = base + curve::RAIL_PIECE_ROWS * p;
        assert_eq!(plain[b + 5][3], 0.0);
        assert!((kept[b + 5][3] - 0.1 / radius).abs() < 1e-6);
    }
}

#[test]
fn a_rounded_corner_keeps_its_radius_while_the_width_allows() {
    let (outline, radius) = line(0.5, 0.1);
    let r = 0.03;
    for s in [0.4, 0.7, 1.0, 2.0] {
        let rows = rows(&outline, radius, r, true, [s, s]);
        let w = 0.1 * s;
        let mut rng = Lcg(11);
        for _ in 0..400 {
            let y = (rng.next_f64() - 0.5) * 2.0 * (w + 0.2);
            let z = (rng.next_f64() - 0.5) * 2.0 * 0.8;
            let field = sd_curve_rail([0.3, y, z], radius, 0.0, 0.0, 0.0, &rows);
            let want = rounded_rect(y, z, w, 0.5, r);
            if want >= 0.0 && y.hypot(z) <= radius * s.max(1.0) {
                assert!(
                    (field - want).abs() < 2e-4,
                    "s {s} at ({y}, {z}): {field} against {want}"
                );
            } else if want < 0.0 {
                assert!(field < 1e-5 && field >= want - 2e-4, "s {s} inside");
            }
        }
    }
    // Thinner than its corners: a bound, the surface still where the
    // corners' outer parts meet.
    let rows = rows(&outline, radius, r, true, [0.1, 0.1]);
    for (y, z) in [(0.05, 0.0), (0.0, 0.6), (0.2, 0.3)] {
        let field = sd_curve_rail([0.0, y, z], radius, 0.0, 0.0, 0.0, &rows);
        assert!(field > 0.0, "outside reads outside: ({y}, {z}) {field}");
    }
    assert!(sd_curve_rail([0.0, 0.0, 0.0], radius, 0.0, 0.0, 0.0, &rows) < 0.0);
}

#[test]
fn a_line_whose_scale_changes_is_one_lipschitz() {
    let (outline, radius) = line(0.5, 0.1);
    for round in [0.0, 0.03] {
        let rows = rows(&outline, radius, round, true, [1.6, 0.05]);
        let mut rng = Lcg(23);
        for _ in 0..4000 {
            let a = [
                (rng.next_f64() - 0.5) * 5.0,
                (rng.next_f64() - 0.5) * 1.2,
                (rng.next_f64() - 0.5) * 1.6,
            ];
            let step = 0.01;
            let b = [
                a[0] + (rng.next_f64() - 0.5) * step,
                a[1] + (rng.next_f64() - 0.5) * step,
                a[2] + (rng.next_f64() - 0.5) * step,
            ];
            let gap =
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            let fa = sd_curve_rail(a, radius, round, 0.0, 0.0, &rows);
            let fb = sd_curve_rail(b, radius, round, 0.0, 0.0, &rows);
            assert!(
                (fa - fb).abs() <= gap * 1.0001 + BAR,
                "round {round}: |{fa} - {fb}| over {gap} at {a:?}"
            );
        }
    }
}

#[test]
fn the_rings_reach_and_end_rounding_follow_the_field() {
    let (outline, radius) = line(0.5, 0.1);
    let s = 0.3;
    let sec = section(&outline, 0.0, true);
    let (rings, closed) = curve::rail_rings(
        &[straight([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0])],
        &[[s, s]],
        &[[0.0, 0.0]],
        false,
        radius,
        &sec,
        4,
    );
    assert!(!closed && rings.len() >= 2);
    for ring in &rings {
        let rows = rows(&outline, radius, 0.0, true, [s, s]);
        for p in ring {
            assert!((p[1].abs() - 0.1 * s).abs() < 1e-9, "ring width {p:?}");
            assert!((p[2].abs() - 0.5).abs() < 1e-9, "ring height {p:?}");
            let field = sd_curve_rail(*p, radius, 0.0, 0.0, 0.0, &rows);
            assert!(field.abs() < 1e-5, "ring point on the surface: {field}");
        }
    }
    // The box reach holds the height whatever the scale under 1.
    let reach = curve::rail_reach(
        &[straight([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0])],
        &[[s, s]],
        &[[0.0, 0.0]],
        false,
        true,
    );
    assert!(reach * radius >= 0.5f64.hypot(0.1 * s));
    assert!(curve::rail_keep_width(&sec) > 0.0);
    // An end rounds no deeper than half the narrowed width.
    let rows = rows(&outline, radius, 0.0, true, [s, s]);
    let held = curve::rail_end_rounding(1.0, radius, &rows);
    assert!((held - 0.1 * s).abs() < 1e-5, "{held}");
}

#[test]
fn only_a_mirrored_free_outline_keeps_its_height() {
    // A triangle is not mirrored in its normal axis.
    let tri = [[1.0, 0.0], [-0.5, 0.8], [-0.5, -0.3]];
    assert_eq!(curve::rail_keep_width(&section(&tri, 0.0, true)), 0.0);
    // A star is no free outline.
    let star = RailSection {
        keep_height: true,
        ..RailSection::STAR
    };
    assert_eq!(curve::rail_keep_width(&star), 0.0);
    let (outline, _) = line(0.5, 0.1);
    assert_eq!(curve::rail_keep_width(&section(&outline, 0.0, false)), 0.0);
}
