use super::*;

/// Square ring profile: radial 1..2, height -0.5..0.5 (a square-section
/// torus around the Z axis), as the rounded-outline rows of its four sharp
/// corners (header, then per corner: the point twice, the point again with
/// no radius, and a sharp-corner row).
fn ring() -> Vec<[f64; 4]> {
    let mut rows = vec![[4.0, 0.0, 0.0, 0.0]];
    for [x, y] in [[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]] {
        rows.push([x, y, x, y]);
        rows.push([x, y, 0.0, 0.0]);
        rows.push([1.0, 0.0, 1.0, 0.0]);
    }
    rows
}

/// Probe point on the ring's mid-circle (radius 1.5, z=0) at `azimuth`
/// degrees — solidly inside the profile, so the wedge clip alone decides
/// the sign.
fn probe(azimuth_deg: f64) -> [f64; 3] {
    let a = azimuth_deg.to_radians();
    [1.5 * a.cos(), 1.5 * a.sin(), 0.0]
}

/// The kept wedge is the ONE-SIDED sweep [0, angle] starting at the
/// profile half-plane (azimuth 0) and opening toward +Y — for CONVEX
/// (<=180°) and REFLEX (>180°) angles alike.  Negative azimuths are
/// always outside (the old code kept a symmetric ±angle/2 wedge).
/// The reflex case is the regression guard: max() of the two cut
/// half-planes rendered a 270° revolve as a 90° wedge.
#[test]
fn wedge_sign_convex_and_reflex() {
    let v = ring();
    let cases: &[(f64, f64, f64)] = &[
        (90.0, 45.0, 120.0),
        (90.0, 30.0, -30.0), // one-sided: -30° must be OUTSIDE
        (180.0, 160.0, 200.0),
        (270.0, 200.0, 300.0), // reflex: 200° must be INSIDE
        (350.0, 340.0, 355.0),
    ];
    for &(angle_deg, inside, outside) in cases {
        let angle = angle_deg.to_radians();
        let d_in = sd_curve_revolve(probe(inside), angle, 0.0, 0.0, &v);
        let d_out = sd_curve_revolve(probe(outside), angle, 0.0, 0.0, &v);
        assert!(
            d_in < 0.0,
            "angle {angle_deg}°: azimuth {inside}° should be inside, got {d_in}"
        );
        assert!(
            d_out > 0.0,
            "angle {angle_deg}°: azimuth {outside}° should be outside, got {d_out}"
        );
    }
}

/// Dense ground-truth sign sweep: at every (angle, azimuth) pair the
/// probe (solidly inside the profile) is in the solid iff its azimuth
/// (measured CCW from the profile half-plane, wrapped to [0, 360))
/// is < angle.  This is the user-facing "0..360 sweeps from the drawn
/// profile as the slider says" guarantee — the old symmetric max()
/// clip violated it for every angle past 180° (the solid shrank back
/// down).  The magnitudes are conservative bounds (cut planes are
/// infinite), so only the sign is asserted; a 0.5° guard band skips
/// probes sitting numerically ON a cut face.
#[test]
fn wedge_sign_matches_slider_everywhere() {
    let v = ring();
    for ka in 1..=71 {
        let angle_deg = (ka as f64) * 5.0;
        let angle = angle_deg.to_radians();
        let mut az: f64 = 1.25;
        while az < 360.0 {
            // Guard band: distance to either cut face (azimuth 0/360
            // and azimuth angle_deg).
            let to_start = az.min(360.0 - az);
            let to_end = (az - angle_deg).abs();
            if to_start > 0.5 && to_end > 0.5 {
                let d = sd_curve_revolve(probe(az), angle, 0.0, 0.0, &v);
                let inside = az < angle_deg;
                assert!(
                    (d < 0.0) == inside,
                    "angle {angle_deg}° azimuth {az}°: expected inside={inside}, d={d}"
                );
            }
            az += 7.5;
        }
    }
}

/// The convex/reflex branch switch at exactly 180° is continuous
/// (both cut faces coincide there, so max == min), and just under the
/// full-circle early-out the field matches the full revolve everywhere
/// OUTSIDE the solid (interior conservatism aside, no surface pop).
#[test]
fn wedge_branch_continuity() {
    let v = ring();
    for &azimuth in &[10.0, 95.0, 170.0] {
        let p = probe(azimuth);
        let lo = sd_curve_revolve(p, 180.0_f64.to_radians() - 1e-9, 0.0, 0.0, &v);
        let hi = sd_curve_revolve(p, 180.0_f64.to_radians() + 1e-9, 0.0, 0.0, &v);
        assert!(
            (lo - hi).abs() < 1e-6,
            "discontinuity at 180° (azimuth {azimuth}°): {lo} vs {hi}"
        );
        // Outside probe just off the ring's outer surface: the missing
        // ~0.005° sliver just below azimuth 360° is nowhere near it,
        // so the near-full field must match the full-circle field.
        let a = azimuth.to_radians();
        let outside = [2.2 * a.cos(), 2.2 * a.sin(), 0.0];
        // 6.28309 / 6.2832 straddle the deliberate 6.2831 early-out
        // threshold (just-below vs just-above TAU) — magic numbers by
        // design, not ``TAU``; suppress clippy's ``approx_constant``.
        #[allow(clippy::approx_constant)]
        let near_full = sd_curve_revolve(outside, 6.28309, 0.0, 0.0, &v);
        #[allow(clippy::approx_constant)]
        let full = sd_curve_revolve(outside, 6.2832, 0.0, 0.0, &v);
        assert!(
            (near_full - full).abs() < 1e-9,
            "early-out surface pop (azimuth {azimuth}°): {near_full} vs {full}"
        );
        assert!(near_full > 0.0 && full > 0.0);
    }
}

/// Zero (and sub-threshold) sweep is EMPTY everywhere — no degenerate
/// zero-thickness sheet for the marcher to sparkle on — and the first
/// valid angle above the threshold renders a real sliver.
#[test]
fn zero_angle_is_empty() {
    let v = ring();
    for &az in &[0.0, 45.0, 180.0, 315.0] {
        for &angle in &[0.0, 5e-4] {
            let d = sd_curve_revolve(probe(az), angle, 0.0, 0.0, &v);
            assert!(
                d >= 1e9,
                "angle {angle} azimuth {az}°: expected empty, got {d}"
            );
        }
    }
    // Just above the threshold: a point on the start face's +Y side,
    // inside the sliver, must be solid.
    let d = sd_curve_revolve([1.5, 1.5 * 1e-3_f64.sin() * 0.5, 0.0], 2e-3, 0.0, 0.0, &v);
    assert!(d < 0.0, "thin sliver should be solid inside, got {d}");
}

/// Distance accuracy just outside the cut faces.  At 350° the missing
/// slice spans azimuth (350°, 360°): a point at azimuth 355° sits
/// r*sin(5°) from both faces.  At 90°, a point at azimuth -10°
/// (= 350°) sits r*sin(10°) behind the start face.
#[test]
fn cut_face_distance() {
    let v = ring();
    let d = sd_curve_revolve(probe(355.0), 350.0_f64.to_radians(), 0.0, 0.0, &v);
    let expected = 1.5 * 5.0_f64.to_radians().sin();
    assert!(
        (d - expected).abs() < 1e-6,
        "reflex cut-face distance wrong: {d} vs {expected}"
    );
    let d = sd_curve_revolve(probe(-10.0), 90.0_f64.to_radians(), 0.0, 0.0, &v);
    let expected = 1.5 * 10.0_f64.to_radians().sin();
    assert!(
        (d - expected).abs() < 1e-6,
        "start-face distance wrong: {d} vs {expected}"
    );
}

/// The profile's own field at (distance from the axis, height): the centre
/// of the ring's section is 0.5 from every side, all the way round.
#[test]
fn the_profile_is_read_at_radius_and_height() {
    let v = ring();
    for az in [0.0_f64, 37.0, 180.0, 291.0] {
        let d = sd_curve_revolve(probe(az), std::f64::consts::TAU, 0.0, 0.0, &v);
        assert!((d + 0.5).abs() < 1e-9, "azimuth {az}: {d}");
    }
    // Off the outer wall, and above the top.
    let d = sd_curve_revolve([0.0, 2.3, 0.1], std::f64::consts::TAU, 0.0, 0.0, &v);
    assert!((d - 0.3).abs() < 1e-9, "{d}");
    let d = sd_curve_revolve([-1.5, 0.0, 0.9], std::f64::consts::TAU, 0.0, 0.0, &v);
    assert!((d - 0.4).abs() < 1e-9, "{d}");
    // No rows: void, like every curve prim without a buffer.
    assert!(sd_curve_revolve(probe(10.0), std::f64::consts::TAU, 0.0, 0.0, &[]) >= 1e9);
}

/// `round_max` is `max` wherever the two distances differ by the radius or
/// more, and never below it anywhere: rounding only takes away. The most
/// it adds is on the diagonal, 1 - 1/sqrt(2) of the radius.
#[test]
fn round_max_is_max_away_from_the_edge_and_never_below_it() {
    let rho = 0.25;
    for i in -40..=40 {
        for j in -40..=40 {
            let (a, b) = (f64::from(i) * 0.025, f64::from(j) * 0.025);
            let got = round_max(a, b, rho);
            if (a - b).abs() >= rho {
                assert_eq!(got.to_bits(), a.max(b).to_bits(), "({a}, {b})");
            }
            assert!(got >= a.max(b), "({a}, {b}): {got}");
            assert!(
                got - a.max(b) <= (1.0 - std::f64::consts::FRAC_1_SQRT_2) * rho + 1e-15,
                "({a}, {b}): {got}"
            );
        }
    }
    assert_eq!(round_max(0.3, -0.2, 0.0), 0.3);
    assert_eq!(round_max(-0.1, -0.1, 0.0), -0.1);
}

/// Its two partial derivatives are never negative and add up to 1, which is
/// what makes it 1-Lipschitz on any two 1-Lipschitz fields: the gradient is
/// a weighted mean of theirs, whatever the angle between them.
#[test]
fn round_max_partials_are_weights() {
    let (rho, e) = (0.25, 1e-7);
    for i in -30..=30 {
        for j in -30..=30 {
            let (a, b) = (f64::from(i) * 0.02 + 0.003, f64::from(j) * 0.02 - 0.007);
            let da = (round_max(a + e, b, rho) - round_max(a - e, b, rho)) / (2.0 * e);
            let db = (round_max(a, b + e, rho) - round_max(a, b - e, rho)) / (2.0 * e);
            assert!(da >= -1e-6 && db >= -1e-6, "({a}, {b}): {da}, {db}");
            assert!((da + db - 1.0).abs() < 1e-6, "({a}, {b}): {da} + {db}");
        }
    }
}

/// Where the two surfaces meet square its zero set is the quarter circle of
/// the radius, tangent to both.
#[test]
fn round_max_zero_set_is_the_quarter_circle() {
    let rho = 0.25;
    for k in 0..=90 {
        let turn = f64::from(k).to_radians();
        let (a, b) = (rho * (turn.cos() - 1.0), rho * (turn.sin() - 1.0));
        assert!(
            round_max(a, b, rho).abs() < 1e-15,
            "{k} deg: {}",
            round_max(a, b, rho)
        );
    }
    // And past the arc's ends it is the two flat faces.
    assert_eq!(round_max(0.0, -rho - 0.01, rho), 0.0);
    assert_eq!(round_max(-rho - 0.01, 0.0, rho), 0.0);
}

/// The notch rounding is the rounding of ONE edge: the notch two cut faces
/// make past half a turn. With no side rounding it is not read at all, and
/// under half a turn (or at a full one) there is no notch to read it for.
#[test]
fn the_notch_rounding_is_read_only_past_half_a_turn_under_a_side_rounding() {
    let v = ring();
    let points = [
        [0.0, 0.0, 0.0],
        [0.05, -0.03, 0.2],
        probe(10.0),
        probe(200.0),
        [1.02, 0.01, 0.48],
    ];
    for p in points {
        for degrees in [40.0_f64, 90.0, 179.0, 180.0, 200.0, 300.0, 359.0, 360.0] {
            let angle = degrees.to_radians();
            assert_eq!(
                sd_curve_revolve(p, angle, 0.0, 0.4, &v).to_bits(),
                sd_curve_revolve(p, angle, 0.0, 0.0, &v).to_bits(),
                "no side rounding, {degrees} deg at {p:?}"
            );
            if degrees <= 180.0 || degrees >= 360.0 {
                assert_eq!(
                    sd_curve_revolve(p, angle, 0.1, 0.4, &v).to_bits(),
                    sd_curve_revolve(p, angle, 0.1, 0.0, &v).to_bits(),
                    "{degrees} deg at {p:?}"
                );
            }
        }
        // A negative one is none.
        assert_eq!(
            sd_curve_revolve(p, 4.0, 0.1, -0.3, &v).to_bits(),
            sd_curve_revolve(p, 4.0, 0.1, 0.0, &v).to_bits()
        );
    }
    // Past half a turn it moves the wedge's distance behind the notch: on
    // the axis, from the sharp notch's 0 to minus what the fillet fills in.
    let rows = {
        // A solid disc of radius 2: the axis is inside the profile.
        let mut rows = vec![[4.0, 0.0, 0.0, 0.0]];
        for [x, y] in [[-9.0, -0.5], [2.0, -0.5], [2.0, 0.5], [-9.0, 0.5]] {
            rows.push([x, y, x, y]);
            rows.push([x, y, 0.0, 0.0]);
            rows.push([1.0, 0.0, 1.0, 0.0]);
        }
        rows
    };
    let on_axis =
        |angle: f64, notch: f64| sd_curve_revolve([0.0, 0.0, 0.0], angle, 0.1, notch, &rows);
    assert_eq!(on_axis(4.0, 0.0), 0.0);
    // 240 degrees: a slot of 120, the fillet's radius the rounding and its
    // centre radius / sin 60 out.
    let angle = 240.0_f64.to_radians();
    let filled = 0.1 / 60.0_f64.to_radians().sin() - 0.1;
    assert!((on_axis(angle, 0.1) + filled).abs() < 1e-12);
    // 300 degrees: a slot of 60, radius the rounding x tan 30, its centre
    // the rounding / cos 30 out.
    let angle = 300.0_f64.to_radians();
    let half = 30.0_f64.to_radians();
    let filled = 0.1 / half.cos() - 0.1 * half.tan();
    assert!((on_axis(angle, 0.1) + filled).abs() < 1e-12);
}
