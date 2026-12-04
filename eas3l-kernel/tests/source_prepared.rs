//! Standalone source metadata and fields use one admitted compiler result.
use eas3l_kernel::model::profile::*;
use eas3l_kernel::modeling::{identity_matrix, sources::*, AnalyticKind};
use std::sync::Arc;

fn circle(empty: bool) -> SourceSpec {
    let mut instructions = vec![ProfileInstruction {
        id: "circle".into(),
        source_ids: vec!["authored".into()],
        op: ProfileOp::Circle {
            center: [1e-10, -0.2],
            radius: 1.0,
        },
    }];
    if empty {
        instructions = vec![ProfileInstruction {
            id: "empty".into(),
            source_ids: vec!["authored".into()],
            op: ProfileOp::Boundary {
                loops: vec![],
                operation_id: "selected-empty".into(),
            },
        }];
    }
    SourceSpec::new(SourceInput::Profile {
        program: ProfileProgramV1::new(
            "mm",
            instructions,
            0,
            if empty { "empty" } else { "circle" },
        ),
        units_to_model: 1.0,
        lift: ProfileLift::Extrusion {
            depth: 2.0,
            offset: 0.0,
            cap_rounding: 0.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    })
}

#[test]
fn admitted_profile_retains_plan_and_f64_inverse_with_real_surface_bounds() {
    let source = resolve_source(&circle(false)).unwrap();
    let mut matrix = identity_matrix();
    matrix[12..15].copy_from_slice(&[1.0000000001, 2.0, 3.0]);
    let source = source.with_matrix(matrix).unwrap();
    let prepared = source.prepare_cpu().unwrap();
    assert!(Arc::ptr_eq(
        &source.checked_profile().unwrap(),
        prepared.checked_profile.as_ref().unwrap()
    ));
    assert!(!prepared.spatial.known_empty);
    assert_eq!(prepared.spatial.primitive_type, 17);
    assert_eq!(
        prepared.spatial.bbox_min,
        prepared.compiled.bounds.map(|bounds| bounds[0])
    );
    assert_eq!(
        prepared.spatial.bbox_max,
        prepared.compiled.bounds.map(|bounds| bounds[1])
    );
    let inverse_x = prepared.spatial.flat_inv_matrix[12];
    assert!((inverse_x + 1.0000000002).abs() < 1e-14);
    assert_ne!(inverse_x, f64::from(inverse_x as f32));
    let values = prepared
        .compiled
        .evaluator
        .try_evaluate_exact(&[[1.0000000002, 1.8, 4.0], [3.0000000002, 1.8, 4.0]])
        .unwrap();
    assert!((values[0] + 1.0).abs() < 1e-12);
    assert!((values[1] - 1.0).abs() < 1e-12);
}

#[test]
fn known_empty_has_no_spatial_box_and_no_fabricated_surface() {
    let source = resolve_source(&circle(true)).unwrap();
    let prepared = source.prepare_cpu().unwrap();
    assert!(Arc::ptr_eq(
        &source.checked_profile().unwrap(),
        prepared.checked_profile.as_ref().unwrap()
    ));
    assert!(prepared.spatial.known_empty);
    assert_eq!(prepared.spatial.bbox_min, None);
    assert_eq!(prepared.spatial.bbox_max, None);
    assert_eq!(prepared.compiled.bounds, None);
    assert_eq!(
        prepared
            .compiled
            .evaluator
            .try_evaluate_exact(&[[0.0; 3], [f64::MAX; 3]])
            .unwrap(),
        vec![f64::INFINITY; 2]
    );
}

#[test]
fn generic_contact_tape_is_not_silently_replaced_by_known_empty() {
    let mut spec = circle(false);
    let SourceInput::Profile { program, .. } = &mut spec.input else {
        unreachable!()
    };
    program.instructions.push(ProfileInstruction {
        id: "contact".into(),
        source_ids: vec!["authored".into()],
        op: ProfileOp::Combine {
            boolean: ProfileBoolean::Difference,
            a: 0,
            b: 0,
            width: 0.0,
        },
    });
    program.output_slot = 1;
    program.output_id = "contact".into();
    let source = resolve_source(&spec).unwrap();
    let prepared = source.prepare_cpu().unwrap();
    assert!(!prepared.spatial.known_empty);
    assert!(prepared.compiled.bounds.is_some());
    let value = prepared
        .compiled
        .evaluator
        .try_evaluate_exact(&[[1.0000000001, -0.2, 1.0]])
        .unwrap()[0];
    assert!(value.abs() < 1e-12);
}

#[test]
fn unbounded_profile_is_a_refusal_and_ordinary_sources_use_the_same_compiler() {
    let unbounded = SourceSpec::new(SourceInput::Profile {
        program: ProfileProgramV1::new(
            "mm",
            vec![ProfileInstruction {
                id: "half".into(),
                source_ids: vec![],
                op: ProfileOp::HalfPlane {
                    origin: [0.0; 2],
                    normal: [1.0, 0.0],
                },
            }],
            0,
            "half",
        ),
        units_to_model: 1.0,
        lift: ProfileLift::Extrusion {
            depth: 2.0,
            offset: 0.0,
            cap_rounding: 0.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    });
    let unbounded = resolve_source(&unbounded).unwrap();
    assert!(unbounded.prepare_cpu().is_err());
    let ordinary = resolve_source(&SourceSpec::new(SourceInput::Analytic {
        primitive_kind: AnalyticKind::Box,
        half_extents: [1.0; 3],
        shape_param: 0.0,
    }))
    .unwrap();
    let prepared = ordinary.prepare_cpu().unwrap();
    assert!(prepared.checked_profile.is_none());
    assert!(!prepared.spatial.known_empty);
    assert_eq!(
        prepared
            .compiled
            .evaluator
            .try_evaluate_exact(&[[0.0; 3], [2.0, 0.0, 0.0]])
            .unwrap(),
        vec![-1.0, 1.0]
    );
}
