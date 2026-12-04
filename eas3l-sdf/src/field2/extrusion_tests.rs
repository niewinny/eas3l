use super::*;
use std::sync::Arc;

fn circle_program(radius: f64) -> Arc<Program2> {
    Arc::new(
        Program2::new(
            vec![Instruction2 {
                id: "circle".into(),
                source_ids: vec![],
                op: Op2::Circle {
                    center: [0.0; 2],
                    radius,
                },
            }],
            0,
        )
        .unwrap(),
    )
}

#[test]
fn lift_follows_the_whole_annulus_instead_of_each_leaf_solid() {
    let program = Arc::new(
        Program2::new(
            vec![
                Instruction2 {
                    id: "outer".into(),
                    source_ids: vec![],
                    op: Op2::Circle {
                        center: [0.0; 2],
                        radius: 2.0,
                    },
                },
                Instruction2 {
                    id: "hole".into(),
                    source_ids: vec![],
                    op: Op2::Circle {
                        center: [0.0; 2],
                        radius: 1.0,
                    },
                },
                Instruction2 {
                    id: "annulus".into(),
                    source_ids: vec![],
                    op: Op2::Combine {
                        kind: Boolean2::Difference,
                        a: 0,
                        b: 1,
                        width: 0.0,
                    },
                },
            ],
            2,
        )
        .unwrap(),
    );
    let extrusion =
        Extrusion2::new(program, None, RigidPlaneFrame::default(), 2.0, 0.0, 0.0).unwrap();
    let phi = extrusion.program.evaluate([0.0; 2]).unwrap();
    assert_eq!(phi, 1.0);
    let expected = 2.0f64.sqrt();
    assert_eq!(extrusion_distance(phi, 3.0, 2.0, 0.0, 0.0), expected);
    assert_eq!(extrusion.evaluate_local([0.0, 0.0, 3.0]).unwrap(), expected);

    let outer_solid = extrusion_distance(-2.0, 3.0, 2.0, 0.0, 0.0);
    let hole_solid = extrusion_distance(-1.0, 3.0, 2.0, 0.0, 0.0);
    assert_eq!(outer_solid.max(-hole_solid), 1.0);
}

#[test]
fn slab_offset_rounding_and_diagonal_distance_keep_their_meaning() {
    // The slab is [-3, 1], with centre -1. These outside/cap/wall queries
    // have independent product-distance and rounded-corner values.
    assert_eq!(extrusion_distance(-8.0, -1.0, 4.0, -3.0, 0.0), -2.0);
    assert_eq!(extrusion_distance(3.0, 5.0, 4.0, -3.0, 0.0), 5.0);
    assert_eq!(extrusion_distance(3.0, -7.0, 4.0, -3.0, 0.0), 5.0);
    assert_eq!(
        extrusion_distance(0.0, 1.0, 4.0, -3.0, 0.5),
        0.5f64.hypot(0.5) - 0.5
    );
    assert_eq!(extrusion_distance(-8.0, 0.5, 4.0, -3.0, 0.5), -0.5);
}

#[test]
fn extrusion_validation_and_reference_infinite_outputs_are_unchanged() {
    let program = circle_program(2.0);
    for (depth, offset, cap, message) in [
        (f64::NAN, 0.0, 0.0, "depth must be finite"),
        (1.0, f64::INFINITY, 0.0, "offset must be finite"),
        (1.0, 0.0, f64::NAN, "cap_rounding must be finite"),
        (
            0.0,
            0.0,
            0.0,
            "positive depth and cap rounding within half depth required",
        ),
        (
            1.0,
            0.0,
            -0.1,
            "positive depth and cap rounding within half depth required",
        ),
        (
            1.0,
            0.0,
            0.6,
            "positive depth and cap rounding within half depth required",
        ),
    ] {
        let error = Extrusion2::new(
            program.clone(),
            None,
            RigidPlaneFrame::default(),
            depth,
            offset,
            cap,
        )
        .unwrap_err();
        assert_eq!(error.code, "INVALID_GEOMETRY");
        assert_eq!(error.message, message);
    }
    let extrusion =
        Extrusion2::new(program, None, RigidPlaneFrame::default(), 2.0, 0.0, 0.0).unwrap();
    let error = extrusion
        .evaluate_local([0.0, 0.0, f64::INFINITY])
        .unwrap_err();
    assert_eq!(error.code, "INVALID_GEOMETRY");
    assert_eq!(error.message, "solid query must be finite");
    for value in [f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            extrusion_distance(value, f64::MAX, 2.0, -f64::MAX, 0.5).to_bits(),
            value.to_bits()
        );
    }
    // Existing finite queries can overflow the slab arithmetic. This helper
    // preserves that reference contract; checked tape evaluation must refuse
    // a nonfinite result rather than interpreting it as a known-empty shape.
    assert_eq!(
        extrusion_distance(1.0, f64::MAX, 2.0, -f64::MAX, 0.0),
        f64::INFINITY
    );
}
