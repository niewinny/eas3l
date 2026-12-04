//! End-to-end integration tests for sdf.
//!
//! Every test exercises one public surface without poking at internal state,
//! so refactors that preserve behaviour don't need test updates.  Run with
//! `cargo test -p eas3l-sdf`.

use eas3l_sdf::booleans::{
    apply_boolean_with_profile, op_intersect, op_smooth_union, op_smooth_union_n, op_solidify,
    op_subtract, op_union,
};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
use eas3l_sdf::primitives::{
    eval_primitive, sd_box, sd_capsule, sd_sphere, sd_torus, PRIM_BOX, PRIM_SPHERE,
};

// ---------------------------------------------------------------------------
// Primitive SDF evaluation
// ---------------------------------------------------------------------------

#[test]
fn sphere_sdf_at_surface_is_zero() {
    // Point on unit sphere → distance ≈ 0.
    let d = sd_sphere([1.0, 0.0, 0.0], 1.0);
    assert!(d.abs() < 1e-12, "sphere surface distance = {d}");
}

#[test]
fn sphere_sdf_inside_is_negative() {
    assert!(sd_sphere([0.0, 0.0, 0.0], 1.0) < 0.0);
    assert!(sd_sphere([0.5, 0.0, 0.0], 1.0) < 0.0);
}

#[test]
fn sphere_sdf_outside_is_positive() {
    // At distance 2 from origin, outside unit sphere → d ≈ 1.
    let d = sd_sphere([2.0, 0.0, 0.0], 1.0);
    assert!((d - 1.0).abs() < 1e-12, "expected 1.0, got {d}");
}

#[test]
fn box_sdf_corner_matches_diagonal() {
    // Point at corner of unit half-extent box → d == 0 (on surface).
    let d = sd_box([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0.0, 0.0, 0.0);
    assert!(d.abs() < 1e-12, "box corner distance = {d}");
}

#[test]
fn torus_sdf_outside_major_circle() {
    // Torus with major=2, minor=0.5 → point on the tube surface.
    let d = sd_torus([2.5, 0.0, 0.0], 2.0, 0.5);
    assert!(d.abs() < 1e-12);
}

#[test]
fn capsule_sdf_endpoint_distance() {
    // Capsule radius=0.5, half-height=1.0 along Z.  Point right above the
    // top cap at z = 1.5 should be exactly at surface (d = 0).
    let d = sd_capsule([0.0, 0.0, 1.5], 0.5, 1.0);
    assert!(d.abs() < 1e-12, "capsule endpoint = {d}");
}

#[test]
fn eval_primitive_sphere_dispatch() {
    // eval_primitive with PRIM_SPHERE should match sd_sphere using min(half_ext).
    let d = eval_primitive(
        PRIM_SPHERE,
        [2.0, 0.0, 0.0],
        0.0,
        0.0,
        0.0, // rounding, profile, chamfer_smooth
        0.0, // shape_param
        [1.0, 1.0, 1.0],
        0.0,
        0.0, // cone_n_x, cone_n_y
        0.0,
        0.0,
        0.0, // bevel, bevel_profile, bevel_chamfer_smooth
        0.0, // taper
    );
    assert!((d - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// Boolean operators
// ---------------------------------------------------------------------------

#[test]
fn boolean_union_picks_smaller() {
    // Union = min.
    assert_eq!(op_union(-0.5, 0.3), -0.5);
    assert_eq!(op_union(1.0, -2.0), -2.0);
}

#[test]
fn boolean_subtract_flips_second() {
    // subtract = max(d1, -d2).
    assert_eq!(op_subtract(1.0, 0.5), 1.0);
    assert_eq!(op_subtract(-1.0, -0.5), 0.5);
}

#[test]
fn boolean_intersect_picks_larger() {
    assert_eq!(op_intersect(-0.5, 0.3), 0.3);
    assert_eq!(op_intersect(1.0, -2.0), 1.0);
}

#[test]
fn smooth_union_converges_to_min_at_k_zero() {
    // With k → 0 the smooth union should equal op_union.
    let d = op_smooth_union(-0.5, 0.3, 1e-9);
    assert!((d - (-0.5)).abs() < 1e-6, "smooth union(k=0) drifted: {d}");
}

#[test]
fn smooth_union_is_not_greater_than_min() {
    // Smooth union is smooth-min, so result <= min.
    let k = 0.2;
    let d = op_smooth_union(0.3, 0.4, k);
    assert!(d <= 0.3 + 1e-12, "smooth min should be ≤ min: {d}");
}

#[test]
fn canonical_smooth_union_drop_bounds_cover_evaluator_profiles() {
    use eas3l_schema::booleans::{smooth_union_drop_bound, BOOL_OP_SMOOTH_UNION};

    let blends = [0.0, 0.000_01, 0.01, 0.3, 2.0];
    let profiles = [
        0.0, 0.49, 0.5, 1.5, 1.500_1, 2.5, 2.500_1, 3.5, 3.500_1, 4.0,
    ];
    let smooths = [0.0, 0.001, 0.001_1, 0.2, 0.8];
    for k in blends {
        let span = if k >= 0.0001 { 3.0 * k } else { 1.0 };
        for profile in profiles {
            for smooth_r in smooths {
                let bound = smooth_union_drop_bound(k, profile, smooth_r);
                for ia in -60..=60 {
                    let a = span * f64::from(ia) / 20.0;
                    for ib in -60..=60 {
                        let b = span * f64::from(ib) / 20.0;
                        let got = apply_boolean_with_profile(
                            a,
                            b,
                            BOOL_OP_SMOOTH_UNION,
                            k,
                            profile,
                            smooth_r,
                        );
                        let drop = a.min(b) - got;
                        assert!(
                            drop <= bound + 2e-12,
                            "drop={drop} > bound={bound}: a={a}, b={b}, \
                             k={k}, profile={profile}, smooth={smooth_r}",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn canonical_n_way_drop_bound_covers_symmetric_array_union() {
    use eas3l_schema::booleans::smooth_union_n_drop_bound;

    for n in 1..=7 {
        for k in [0.0_f64, 0.000_01, 0.01, 0.4, 2.0] {
            for seed in 0..128 {
                let mut values = Vec::with_capacity(n);
                for i in 0..n {
                    let mixed = (seed * 37 + i * 17 + i * seed * 3) % 101;
                    values.push((mixed as f64 / 25.0 - 2.0) * k.max(1.0));
                }
                let got = op_smooth_union_n(&values, k);
                let drop = values.iter().copied().fold(f64::INFINITY, f64::min) - got;
                let bound = smooth_union_n_drop_bound(k, n);
                assert!(
                    drop <= bound + 2e-12,
                    "n={n}, k={k}, values={values:?}, drop={drop}, bound={bound}",
                );
            }
        }
    }
}

#[test]
fn projected_weights_and_output_guard_cover_ties_and_active_set_boundaries() {
    use eas3l_schema::booleans::{encoded_union_n_drop_bound, HARD_BLEND_FLOOR};
    use eas3l_sdf::booleans::op_smooth_union_n_encoded_weights;

    // Starting with seven active offsets, each update eliminates exactly
    // one until the two zero offsets remain. Their final threshold is 1/2.
    let values = [0.0, 0.0, 0.500_001, 0.500_01, 0.500_1, 0.501, 0.52];
    let p = op_smooth_union_n_encoded_weights(&values, 1.0);
    assert_eq!(p.active, 2);
    assert_eq!(&p.weights[..7], &[0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(p.value, -0.25);

    for n in [2, 3, 7, 16] {
        for width in [
            HARD_BLEND_FLOOR.next_down(),
            HARD_BLEND_FLOOR,
            HARD_BLEND_FLOOR.next_up(),
            1.0,
        ] {
            let k = f64::from(width);
            let padding = encoded_union_n_drop_bound(width, n);
            let boundary = k / (n - 1) as f64;
            for last in [0.0, boundary.next_down(), boundary, boundary.next_up(), k] {
                let mut values = vec![0.0; n];
                values[n - 1] = last;
                let p = op_smooth_union_n_encoded_weights(&values, width);
                assert!(p.weights[..n].iter().all(|w| *w >= 0.0));
                assert!((p.weights[..n].iter().sum::<f64>() - 1.0).abs() <= 8.0 * f64::EPSILON);
                assert!(
                    p.value >= -padding,
                    "width={width} n={n} last={last} value={}",
                    p.value
                );
                if width < HARD_BLEND_FLOOR {
                    assert_eq!(p.value, 0.0);
                } else if last == 0.0 {
                    let tight = k * (n - 1) as f64 / (2 * n) as f64;
                    assert!((p.value + tight).abs() <= 8.0 * f64::EPSILON * k);
                }
            }
        }
    }
}

#[test]
fn solidify_makes_shell() {
    // Solidify turns a solid into an inward shell: outer surface stays at
    // d=0, inner surface appears at d=-thickness.  Points between them
    // (in the shell) remain negative; points past the inner wall flip
    // back to positive.
    let thickness = 0.1;
    assert!(op_solidify(0.0, thickness).abs() < 1e-12, "outer surface");
    assert!(
        (op_solidify(-thickness, thickness)).abs() < 1e-12,
        "inner surface"
    );
    assert!(op_solidify(-0.05, thickness) < 0.0, "mid-shell negative");
    assert!(
        op_solidify(-0.2, thickness) > 0.0,
        "past inner wall positive"
    );
}

#[test]
fn apply_boolean_union_dispatch() {
    // op=0 (union), zero blend → plain min.
    let d = apply_boolean_with_profile(0.2, -0.5, 0, 0.0, 0.0, 0.0);
    assert!((d - (-0.5)).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// SDFEvaluator end-to-end (legacy recursive mode)
// ---------------------------------------------------------------------------

fn identity_prim(prim_type: u32, half_ext: [f64; 3]) -> Primitive {
    Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: half_ext,
        bbox_min: [-half_ext[0], -half_ext[1], -half_ext[2]],
        bbox_max: half_ext,
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    }
}

/// One primitive's field: the smallest tape.
fn one_prim(prim: Primitive) -> SDFEvaluator {
    SDFEvaluator::new_with_instructions(
        vec![prim],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    )
}

#[test]
fn evaluator_single_sphere_matches_analytic() {
    let evaluator = one_prim(identity_prim(PRIM_SPHERE, [1.0, 1.0, 1.0]));
    let d_surface = evaluator.evaluate_single_exact([1.0, 0.0, 0.0]);
    // Outside the prim's envelope the culled query reads the far sentinel.
    let d_outside = evaluator.evaluate_single_exact([2.0, 0.0, 0.0]);
    let d_inside = evaluator.evaluate_single_exact([0.0, 0.0, 0.0]);

    assert!(d_surface.abs() < 1e-9, "surface: {d_surface}");
    assert!((d_outside - 1.0).abs() < 1e-9, "outside: {d_outside}");
    assert!((d_inside - (-1.0)).abs() < 1e-9, "inside: {d_inside}");
}

#[test]
fn evaluator_batch_matches_single() {
    let evaluator = one_prim(identity_prim(PRIM_BOX, [1.0, 1.0, 1.0]));
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0],
    ];
    let batch = evaluator.evaluate(&points);
    for (i, p) in points.iter().enumerate() {
        let s = evaluator.evaluate_single(*p);
        assert!(
            (s - batch[i]).abs() < 1e-12,
            "batch != single at {i}: {s} vs {batch_i}",
            batch_i = batch[i]
        );
    }
}
