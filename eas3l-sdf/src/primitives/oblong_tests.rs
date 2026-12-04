use super::*;

/// An oblong as the evaluator asks for it. `bevel` and `cap_rounding` are the
/// 4-vertical-edge and the top and bottom rounding, each with its profile.
fn sd_oblong(
    p: [f64; 3],
    half_ext: [f64; 3],
    bevel: f64,
    bevel_profile: f64,
    bevel_smooth: f64,
    cap_rounding: f64,
    cap_profile: f64,
    cap_smooth: f64,
) -> f64 {
    sd_bevel_family(
        PRIM_OBLONG,
        p,
        half_ext,
        0.0,
        bevel,
        bevel_profile,
        bevel_smooth,
        cap_rounding,
        cap_profile,
        cap_smooth,
        0.0,
    )
}

/// Deterministic sample grid over `[-2b, 2b]^3` (17 samples per axis).
fn grid(b: f64) -> Vec<[f64; 3]> {
    let n: i32 = 16;
    let mut pts = Vec::with_capacity(((n + 1).pow(3)) as usize);
    for i in 0..=n {
        for j in 0..=n {
            for k in 0..=n {
                let f = |t: i32| -2.0 * b + 4.0 * b * (t as f64 / n as f64);
                pts.push([f(i), f(j), f(k)]);
            }
        }
    }
    pts
}

/// Square-section oblong at max bevel with no cap rounding collapses to a
/// perfect capped cylinder — the user's "set bevel up → perfect cylinder,
/// stop there" requirement. The four corner arcs meet seamlessly.
#[test]
fn max_bevel_no_cap_is_cylinder() {
    let b = 1.0;
    for p in grid(b) {
        let d_ob = sd_oblong(p, [b, b, b], b, 0.0, 0.0, 0.0, 0.0, 0.0);
        let d_cy = sd_cylinder(p, b, b, 0.0, 0.0, 0.0);
        assert!(
            (d_ob - d_cy).abs() < 1e-9,
            "cylinder mismatch at {p:?}: oblong={d_ob}, cylinder={d_cy}"
        );
        if d_cy.abs() > 1e-6 {
            assert_eq!(d_ob.signum(), d_cy.signum(), "sign mismatch at {p:?}");
        }
    }
}

/// Cube oblong at max bevel AND max cap rounding collapses to a perfect
/// sphere — proving the seamless box → cylinder → sphere family.
#[test]
fn max_bevel_max_cap_is_sphere() {
    let b = 1.0;
    for p in grid(b) {
        let d_ob = sd_oblong(p, [b, b, b], b, 0.0, 0.0, b, 0.0, 0.0);
        let d_sp = sd_sphere(p, b);
        assert!(
            (d_ob - d_sp).abs() < 1e-9,
            "sphere mismatch at {p:?}: oblong={d_ob}, sphere={d_sp}"
        );
        if d_sp.abs() > 1e-6 {
            assert_eq!(d_ob.signum(), d_sp.signum(), "sign mismatch at {p:?}");
        }
    }
}

/// Over-driving bevel/cap past the seamless limit is a clamped no-op
/// ("...and stop there"): identical field at the limit and far past it.
#[test]
fn bevel_and_cap_clamp_at_limit() {
    let b = 1.0;
    for p in grid(b) {
        // Bevel clamps to min(bx, by) = b.
        let at = sd_oblong(p, [b, b, b], b, 0.0, 0.0, 0.3, 0.0, 0.0);
        let over = sd_oblong(p, [b, b, b], 10.0 * b, 0.0, 0.0, 0.3, 0.0, 0.0);
        assert_eq!(at, over, "bevel clamp not a no-op at {p:?}");
        // Cap clamps to hz = b.
        let cap_at = sd_oblong(p, [b, b, b], 0.4, 0.0, 0.0, b, 0.0, 0.0);
        let cap_over = sd_oblong(p, [b, b, b], 0.4, 0.0, 0.0, 10.0 * b, 0.0, 0.0);
        assert_eq!(cap_at, cap_over, "cap clamp not a no-op at {p:?}");
    }
}

/// Rectangular section (bx < by) at max bevel = min(bx, by) is a seamless
/// stadium prism: the straight long-axis wall sits exactly at x = bx with no
/// flat face poking past the short-axis rounding.
#[test]
fn rectangular_max_bevel_is_stadium() {
    let (bx, by, bz) = (1.0, 2.0, 1.5);
    for &yy in &[-0.5, 0.0, 0.5] {
        // |yy| < by - bx = 1 → on the straight wall, surface at x = bx.
        let d = sd_oblong([bx, yy, 0.0], [bx, by, bz], bx, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert!(d.abs() < 1e-9, "stadium wall not at x=bx for y={yy}: d={d}");
    }
}

/// Chamfer bevel "faceted but closed": at MAX bevel the 4 chamfer cuts meet
/// and the flat box-faces vanish → a diamond (the |x|+|y|=b edge passes
/// through (0.5,0.5)); a point on the old face now reads outside. At partial
/// bevel it is still an octagon (the box face at x=b stays flat).
#[test]
fn chamfer_max_bevel_is_diamond() {
    let b = [1.0, 1.0, 1.0];
    // profile 1.0 = chamfer, cap = 0 → bare cross-section.
    let d_edge = sd_oblong([0.5, 0.5, 0.0], b, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    assert!(
        d_edge.abs() < 1e-9,
        "diamond edge not at (.5,.5): d={d_edge}"
    );
    let d_face = sd_oblong([1.0, 0.3, 0.0], b, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    assert!(
        d_face > 1e-3,
        "chamfer face did not close at max bevel: d={d_face}"
    );
    let d_partial = sd_oblong([1.0, 0.3, 0.0], b, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0);
    assert!(
        d_partial.abs() < 1e-9,
        "octagon face should stay flat at partial bevel: d={d_partial}"
    );
}

/// `bevel_smooth` rounds the chamfer cap TIP (where the two chamfer planes
/// meet at the symmetry crease) as one curve. At the square's max-bevel
/// diamond vertex (1,0): pure chamfer sits sharp ON the surface; with smooth
/// the tip is rounded (pulled inward → reads outside there).
#[test]
fn chamfer_tip_rounds_with_smooth() {
    let b = [1.0, 1.0, 1.0];
    let tip = [1.0, 0.0, 0.0]; // diamond vertex (square, max bevel)
    let sharp = sd_oblong(tip, b, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0); // smooth = 0
    let smooth = sd_oblong(tip, b, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0); // smooth = 0.2
    assert!(
        sharp.abs() < 1e-9,
        "sharp chamfer tip should sit on the surface: {sharp}"
    );
    assert!(
        smooth > 1e-3,
        "bevel_smooth should round (pull in) the chamfer tip: {smooth}"
    );
}

/// Smooth non-round profiles keep their own PROFILE-BASED cross-section
/// (a superellipse), distinct from round's circle — so a RECTANGLE's fully
/// beveled short end is a profile-shaped cap, NOT round's semicircle.
#[test]
fn smooth_profiles_are_profile_based() {
    // Rectangle, short axis = x (bx = 1, by = 2), beveled to max (= bx = 1).
    let b = [1.0, 2.0, 1.0];
    // A point on round's short-end cap (a semicircle of radius 1 centred at
    // (0, 1)): dist((0.6,1.8),(0,1)) = 1, so round reads ~0 here.
    let pt = [0.6, 1.8, 0.0];
    let d_round = sd_oblong(pt, b, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for prof in [2.0_f64, 3.0, 4.0] {
        let d = sd_oblong(pt, b, 1.0, prof, 0.0, 0.0, 0.0, 0.0);
        assert!(
            (d - d_round).abs() > 1e-3,
            "profile {prof} cap should be profile-based, not round's semicircle: d={d} vs round {d_round}"
        );
    }
}
