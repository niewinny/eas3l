//! Profile source construction and lowering; field emission is qualified separately.
use eas3l_kernel::model::profile::*;
use eas3l_kernel::modeling::{
    identity_matrix,
    sources::{
        resolve_source, GeneratedStorage, SourceBounds, SourceControls, SourceInput, SourceSpec,
    },
    AnalyticKind, BooleanKind, Node, Operation, Shape, ShapeDescription,
};
use std::sync::Arc;

fn source_shape(spec: SourceSpec) -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "source".into(),
        nodes: vec![Node {
            id: "source".into(),
            op: Operation::Source { source: spec },
        }],
    })
    .unwrap()
}

fn program() -> ProfileProgramV1 {
    let mut program = ProfileProgramV1::new(
        "mm",
        vec![ProfileInstruction {
            id: "selected-circle".into(),
            source_ids: vec!["circle".into()],
            op: ProfileOp::Circle {
                center: [5.0, -2.0],
                radius: 3.0,
            },
        }],
        0,
        "selected-circle",
    );
    program.origin = Some(ProfileOrigin {
        document_id: "drawing".into(),
        revision: 17,
        authoring_output_id: "editable-operation".into(),
    });
    program
}

fn profile_spec(program: ProfileProgramV1) -> SourceSpec {
    SourceSpec::new(SourceInput::Profile {
        program,
        units_to_model: 0.001,
        lift: ProfileLift::Extrusion {
            depth: 4.0,
            offset: -1.0,
            cap_rounding: 0.25,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    })
}

#[test]
fn complete_profile_uses_the_new_owner_and_no_generic_curve_or_geometry_controls() {
    let spec = profile_spec(program());
    let source = resolve_source(&spec).unwrap();
    let attachment = source.profile_source().unwrap();
    assert_eq!(attachment.program, program());
    assert_eq!(attachment.prim_index, 0); // intrinsic placeholder, resolved during lowering
    assert_eq!(attachment.units_to_model, 0.001);
    assert_eq!(
        source.primitive.prim_type,
        eas3l_kernel::schema::primitives::PRIM_PROFILE
    );
    assert_eq!(source.primitive.world_matrix, identity_matrix());
    assert_eq!(source.primitive.curve_plane_matrix, None);
    assert_eq!(
        source.primitive.grid,
        eas3l_kernel::model::MeshGridRef::default()
    );
    assert!(!source.primitive.curve_cyclic);
    assert_eq!(
        (
            source.primitive.curve_vert_start,
            source.primitive.curve_vert_count
        ),
        (0, 0)
    );
    assert_eq!(
        [
            source.primitive.rounding,
            source.primitive.profile,
            source.primitive.chamfer_smooth,
            source.primitive.bevel,
            source.primitive.bevel_profile,
            source.primitive.bevel_chamfer_smooth,
            source.primitive.shape_param,
            source.primitive.taper,
            source.primitive.min_scale_unused,
        ],
        [0.0; 9]
    );
    assert!(
        source.spline.is_none()
            && source.path.is_none()
            && source.rows.is_empty()
            && source.cpu_rows.is_none()
    );
    assert!(source.checked_curve().is_none());
    let bounds = source.bounds.unwrap();
    for (actual, expected) in bounds.center.into_iter().zip([0.005, -0.002, 0.001]) {
        assert!((actual - expected).abs() < 2e-18);
    }
    for (actual, expected) in bounds.half_extents.into_iter().zip([0.003, 0.003, 0.002]) {
        assert!((actual - expected).abs() < 2e-18);
    }
    let packet = source.packet();
    assert_eq!(
        packet["profile_source"]["program"]["output_id"],
        "selected-circle"
    );
    assert!(packet["spline"].is_null());
}

#[test]
fn pose_default_controls_and_editor_metadata_share_intrinsic_profile_owners() {
    let source = resolve_source(&profile_spec(program())).unwrap();
    let original = source.profile_source().unwrap();
    let plan = source.checked_profile().unwrap();
    let mut pose = identity_matrix();
    pose[12..15].copy_from_slice(&[3.0, -5.0, 7.0]);
    let moved = source.with_matrix(pose).unwrap();
    let controlled = moved.with_controls(SourceControls::default()).unwrap();
    let hinted = controlled
        .with_authoring_bounds(Some(SourceBounds {
            center: [5.0; 3],
            half_extents: [9.0; 3],
        }))
        .unwrap();
    for derived in [&moved, &controlled, &hinted] {
        assert!(Arc::ptr_eq(&original, &derived.profile_source().unwrap()));
        assert!(Arc::ptr_eq(&plan, &derived.checked_profile().unwrap()));
        assert_eq!(derived.bounds, source.bounds);
        assert_eq!(derived.primitive.world_matrix, pose);
    }
    assert_eq!(source.primitive.world_matrix, identity_matrix());
    let mut broken = pose;
    broken[0] = 0.0;
    assert!(source.with_matrix(broken).is_err());
    assert!(Arc::ptr_eq(&plan, &source.checked_profile().unwrap()));
}

#[test]
fn empty_and_unbounded_sources_never_gain_fallback_boxes_or_editor_geometry() {
    for op in [
        ProfileOp::Boundary {
            operation_id: "empty".into(),
            loops: Vec::new(),
        },
        ProfileOp::HalfPlane {
            origin: [0.0; 2],
            normal: [0.0, 1.0],
        },
    ] {
        let mut spec = profile_spec(ProfileProgramV1::new(
            "mm",
            vec![ProfileInstruction {
                id: "result".into(),
                source_ids: Vec::new(),
                op,
            }],
            0,
            "result",
        ));
        spec.bbox_center = [100.0; 3];
        spec.authoring_bounds = Some(SourceBounds {
            center: [10.0; 3],
            half_extents: [99.0; 3],
        });
        let source = resolve_source(&spec).unwrap();
        assert!(source.bounds.is_none());
        assert_eq!(source.primitive.half_extents, [0.0; 3]);
        assert_eq!(source.legacy_half_extents(), [0.0; 3]);
        assert!(source.packet()["bounds"].is_null());
        assert_eq!(source_shape(spec).lower().unwrap().profile_sources.len(), 1);
        let mut pose = identity_matrix();
        pose[12] = 7.0;
        let moved = source.with_matrix(pose).unwrap();
        assert!(moved.bounds.is_none());
        assert!(Arc::ptr_eq(
            &source.checked_profile().unwrap(),
            &moved.checked_profile().unwrap()
        ));
    }
}

#[test]
fn generated_storage_and_untrusted_bbox_hints_do_not_requantize_the_program() {
    let mut original = program();
    original.instructions[0].op = ProfileOp::Circle {
        center: [1.0000000000000002, -0.0],
        radius: 2.0000000000000004,
    };
    let mut spec = profile_spec(original.clone());
    spec.generated_storage = GeneratedStorage::BlenderF32;
    spec.bbox_center = [1000.0, 2000.0, -3000.0];
    let source = resolve_source(&spec).unwrap();
    assert_eq!(source.profile_source().unwrap().program, original);
    let attachment = source.profile_source().unwrap();
    let ProfileOp::Circle { center, radius } = attachment.program.instructions[0].op else {
        panic!()
    };
    assert_eq!(center[0].to_bits(), 1.0000000000000002_f64.to_bits());
    assert_eq!(center[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(radius.to_bits(), 2.0000000000000004_f64.to_bits());
    assert_ne!(source.primitive.bbox_center, spec.bbox_center);
}

#[test]
fn finite_tiny_extrusion_keeps_f64_support_despite_zero_f32_hints() {
    let mut spec = profile_spec(program());
    let SourceInput::Profile {
        units_to_model,
        lift,
        ..
    } = &mut spec.input
    else {
        unreachable!()
    };
    *units_to_model = 1.0;
    *lift = ProfileLift::Extrusion {
        depth: 1e-300,
        offset: 0.0,
        cap_rounding: 0.0,
        cap_profile: 0,
        cap_smooth: 0.0,
    };
    spec.matrix[12] = 1e-300;
    let source = resolve_source(&spec).unwrap();
    assert_eq!(source.primitive.half_extents[2], 0.0);
    let bounds = source.bounds.unwrap();
    assert!(bounds.center[2] > 0.0 && bounds.half_extents[2] > 0.0);
    assert_eq!(
        source.primitive.bbox_center[2].to_bits(),
        (1e-300_f64 / 2.0).to_bits()
    );
    assert_eq!(
        source.primitive.world_matrix[12].to_bits(),
        1e-300_f64.to_bits()
    );
    let ProfileLift::Extrusion { depth, .. } = source.profile_source().unwrap().lift else {
        panic!("this source is an extrusion");
    };
    assert_eq!(depth.to_bits(), 1e-300_f64.to_bits());
}

#[test]
fn derived_finite_bounds_overflow_refuses_without_losing_the_intrinsic_owner() {
    let mut program = program();
    program.instructions[0].op = ProfileOp::Circle {
        center: [0.0; 2],
        radius: 1e38,
    };
    let mut spec = profile_spec(program);
    let SourceInput::Profile { units_to_model, .. } = &mut spec.input else {
        unreachable!()
    };
    *units_to_model = 1.0;
    let source = resolve_source(&spec).unwrap();
    let plan = source.checked_profile().unwrap();
    let mut pose = identity_matrix();
    pose[0] = 4.0;
    assert_eq!(source.with_matrix(pose).unwrap_err().code, "NUMBER_RANGE");
    assert!(Arc::ptr_eq(&plan, &source.checked_profile().unwrap()));
    assert_eq!(source.primitive.world_matrix, identity_matrix());
}

#[test]
fn all_nondefault_geometry_controls_and_ignored_placement_instructions_refuse() {
    let controls = [
        SourceControls {
            rounding: 0.1,
            ..Default::default()
        },
        SourceControls {
            profile: 1.0,
            ..Default::default()
        },
        SourceControls {
            chamfer_smooth: 0.1,
            ..Default::default()
        },
        SourceControls {
            bevel: 0.1,
            ..Default::default()
        },
        SourceControls {
            bevel_profile: 1.0,
            ..Default::default()
        },
        SourceControls {
            bevel_chamfer_smooth: 0.1,
            ..Default::default()
        },
        SourceControls {
            taper: 0.1,
            ..Default::default()
        },
        SourceControls {
            profile_rounding: 0.1,
            ..Default::default()
        },
        SourceControls {
            draft_angle: Some(0.0),
            ..Default::default()
        },
    ];
    let source = resolve_source(&profile_spec(program())).unwrap();
    for controls in controls {
        let mut spec = profile_spec(program());
        spec.controls = controls.clone();
        assert_eq!(resolve_source(&spec).unwrap_err().code, "PROFILE_CONTROLS");
        assert_eq!(
            source.with_controls(controls).unwrap_err().code,
            "PROFILE_CONTROLS"
        );
    }
    for datum in [false, true] {
        let mut spec = profile_spec(program());
        if datum {
            spec.datum[0] = 1.0;
        } else {
            spec.place[2] = 1.0;
        }
        assert_eq!(resolve_source(&spec).unwrap_err().code, "PROFILE_PLACEMENT");
    }
}

#[test]
fn full_validation_is_not_bypassed_by_an_empty_selected_output() {
    let mut program = ProfileProgramV1::new(
        "mm",
        vec![
            ProfileInstruction {
                id: "unused-invalid".into(),
                source_ids: Vec::new(),
                op: ProfileOp::Circle {
                    center: [0.0; 2],
                    radius: -1.0,
                },
            },
            ProfileInstruction {
                id: "empty".into(),
                source_ids: Vec::new(),
                op: ProfileOp::Boundary {
                    operation_id: "empty".into(),
                    loops: Vec::new(),
                },
            },
        ],
        1,
        "empty",
    );
    assert!(resolve_source(&profile_spec(program.clone())).is_err());
    program.instructions[0].op = ProfileOp::Circle {
        center: [0.0; 2],
        radius: 1.0,
    };
    for units in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut spec = profile_spec(program.clone());
        let SourceInput::Profile { units_to_model, .. } = &mut spec.input else {
            unreachable!()
        };
        *units_to_model = units;
        assert!(resolve_source(&spec).is_err());
    }
    for lift in [
        ProfileLift::Extrusion {
            depth: -1.0,
            offset: 0.0,
            cap_rounding: 0.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
        ProfileLift::Extrusion {
            depth: 2.0,
            offset: 0.0,
            cap_rounding: 2.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
        ProfileLift::Extrusion {
            depth: 2.0,
            offset: f64::INFINITY,
            cap_rounding: 0.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    ] {
        let mut spec = profile_spec(program.clone());
        let SourceInput::Profile { lift: actual, .. } = &mut spec.input else {
            unreachable!()
        };
        *actual = lift;
        assert!(resolve_source(&spec).is_err());
    }
}

fn combined_shape(profile: SourceSpec) -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "combined".into(),
        nodes: vec![
            Node {
                id: "ordinary".into(),
                op: Operation::Source {
                    source: SourceSpec::new(SourceInput::Analytic {
                        primitive_kind: AnalyticKind::Box,
                        half_extents: [2.0; 3],
                        shape_param: 0.0,
                    }),
                },
            },
            Node {
                id: "profile".into(),
                op: Operation::Source { source: profile },
            },
            Node {
                id: "combined".into(),
                op: Operation::Boolean {
                    left: "ordinary".into(),
                    right: "profile".into(),
                    operation: BooleanKind::Difference,
                    blend: 0.0,
                    profile: 0.0,
                    smooth: 0.0,
                },
            },
        ],
    })
    .unwrap()
}

#[test]
fn lowering_assigns_occurrence_indices_and_preserves_order_and_intrinsic_source() {
    let shape = combined_shape(profile_spec(program()));
    let source = shape.resolved_source("profile").unwrap();
    let attachment = source.profile_source().unwrap();
    let lower = shape.lower_with_provenance().unwrap();
    assert_eq!(lower.raw.prims.len(), 2);
    assert_eq!(lower.raw.profile_sources.len(), 1);
    assert_eq!(lower.raw.profile_sources[0].prim_index, 1);
    assert_eq!(lower.raw.profile_sources[0].program, attachment.program);
    assert_eq!(attachment.prim_index, 0);
    assert_eq!(lower.occurrences[1].source_id, "profile");
    assert_eq!(lower.raw.prims[1].obj, lower.occurrences[1].object_id);
    assert_eq!(
        (
            lower.raw.modifiers[0].source_idx,
            lower.raw.modifiers[0].target_idx
        ),
        (0, 1)
    );
    assert!(lower.checked_curves.is_empty() && lower.raw.curve_splines.is_empty());
}

#[test]
fn full_profile_geometry_and_provenance_participate_in_the_fingerprint() {
    let original = program();
    let base = combined_shape(profile_spec(original.clone()))
        .lower()
        .unwrap();
    let mut edited = original.clone();
    edited.origin.as_mut().unwrap().revision += 1;
    assert_ne!(
        base.content_hash,
        combined_shape(profile_spec(edited))
            .lower()
            .unwrap()
            .content_hash
    );
    let mut edited = original;
    let ProfileOp::Circle { center, .. } = &mut edited.instructions[0].op else {
        unreachable!()
    };
    center[0] = f64::from_bits(center[0].to_bits() + 1);
    assert_ne!(
        base.content_hash,
        combined_shape(profile_spec(edited))
            .lower()
            .unwrap()
            .content_hash
    );
}

#[cfg(feature = "esdl")]
#[test]
fn native_lowered_profiles_survive_the_actual_transport_without_curve_fitting() {
    use eas3l_kernel::esdl::{decode_scene_delta, encode_scene_delta};
    let raw = combined_shape(profile_spec(program())).lower().unwrap();
    let delta = eas3l_kernel::model::SceneDelta {
        dirty: vec![raw],
        removed: Vec::new(),
        full_resync: false,
    };
    let bytes = encode_scene_delta(&delta);
    assert_eq!(&bytes[..8], b"ESDL\x15\0\0\0");
    assert_eq!(decode_scene_delta(&bytes).unwrap(), delta);
}

#[test]
fn ordinary_source_fingerprint_is_unchanged() {
    let mut spec = SourceSpec::new(SourceInput::Analytic {
        primitive_kind: AnalyticKind::Box,
        half_extents: [1.0, 2.0, 3.0],
        shape_param: 0.0,
    });
    spec.matrix[12..15].copy_from_slice(&[2.0, 3.0, 4.0]);
    spec.controls.rounding = 0.25;
    spec.controls.profile = 3.0;
    spec.controls.chamfer_smooth = 0.125;
    let raw = source_shape(spec).lower().unwrap();
    assert!(raw.profile_sources.is_empty());
    // Captured from dependency66021d18 before profile source implementation;
    // ordinary authoring must feed exactly the same bytes into its old hasher.
    assert_eq!(raw.content_hash, 0xe6fb_57b3_d6fc_f303);
}
