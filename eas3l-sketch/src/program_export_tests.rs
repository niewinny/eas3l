//! Independent DTO reconstruction: no production import/export helper is reused.
use super::export_program;
use crate::compiler::compile_profile;
use eas3l_model::profile::*;
use eas3l_model::sketch::{Domain, Entity, Model, Operation, OperationKind, Point};
use eas3l_sdf::field2::{
    Arc2, Boolean2, BoundaryLoop, BoundaryRegion, BoundarySpan, Instruction2, Op2, Program2,
    Segment2, Span2,
};
use std::sync::Arc;

fn reconstruct(data: &ProfileProgramV1) -> Program2 {
    let instructions = data
        .instructions
        .iter()
        .map(|instruction| Instruction2 {
            id: instruction.id.clone(),
            source_ids: instruction.source_ids.clone(),
            op: match &instruction.op {
                ProfileOp::Circle { center, radius } => Op2::Circle {
                    center: *center,
                    radius: *radius,
                },
                ProfileOp::Box {
                    center,
                    half_extents,
                } => Op2::Box {
                    center: *center,
                    half_extents: *half_extents,
                },
                ProfileOp::HalfPlane { origin, normal } => Op2::HalfPlane {
                    origin: *origin,
                    normal: *normal,
                },
                ProfileOp::Boundary {
                    loops,
                    operation_id,
                } => Op2::Boundary(Arc::new(
                    BoundaryRegion::new(
                        loops
                            .iter()
                            .map(|loop_| {
                                BoundaryLoop::new(
                                    loop_
                                        .spans
                                        .iter()
                                        .map(|span| {
                                            let geometry = match span.geometry {
                                                ProfileSpanGeometry::Line { start, end } => {
                                                    Span2::Line(Segment2::new(start, end).unwrap())
                                                }
                                                ProfileSpanGeometry::Arc {
                                                    start,
                                                    end,
                                                    center,
                                                    clockwise,
                                                } => Span2::Arc(
                                                    Arc2::new(start, end, center, clockwise)
                                                        .unwrap(),
                                                ),
                                            };
                                            BoundarySpan::new(
                                                span.source_id.clone(),
                                                span.role.clone(),
                                                geometry,
                                                span.parameter_start,
                                                span.parameter_end,
                                            )
                                            .unwrap()
                                        })
                                        .collect(),
                                )
                                .unwrap()
                            })
                            .collect(),
                        operation_id.clone(),
                    )
                    .unwrap(),
                )),
                ProfileOp::Combine {
                    boolean,
                    a,
                    b,
                    width,
                } => Op2::Combine {
                    kind: match boolean {
                        ProfileBoolean::Union => Boolean2::Union,
                        ProfileBoolean::Intersection => Boolean2::Intersection,
                        ProfileBoolean::Difference => Boolean2::Difference,
                        ProfileBoolean::SmoothUnion => Boolean2::SmoothUnion,
                        ProfileBoolean::SmoothIntersection => Boolean2::SmoothIntersection,
                        ProfileBoolean::SmoothDifference => Boolean2::SmoothDifference,
                    },
                    a: *a as usize,
                    b: *b as usize,
                    width: *width,
                },
            },
        })
        .collect();
    Program2::new(instructions, data.output_slot as usize).unwrap()
}

fn numeric_bits(program: &Program2) -> Vec<u64> {
    let mut values = vec![];
    for instruction in program.instructions() {
        match &instruction.op {
            Op2::Circle { center, radius } => values.extend([center[0], center[1], *radius]),
            Op2::Box {
                center,
                half_extents,
            } => values.extend([center[0], center[1], half_extents[0], half_extents[1]]),
            Op2::HalfPlane { origin, normal } => {
                values.extend([origin[0], origin[1], normal[0], normal[1]])
            }
            Op2::Combine { width, .. } => values.push(*width),
            Op2::Boundary(region) => {
                for span in region.boundary() {
                    values.extend([span.parameter_start, span.parameter_end]);
                    match span.geometry {
                        Span2::Line(line) => {
                            values.extend([line.start[0], line.start[1], line.end[0], line.end[1]])
                        }
                        Span2::Arc(arc) => values.extend([
                            arc.start[0],
                            arc.start[1],
                            arc.end[0],
                            arc.end[1],
                            arc.center[0],
                            arc.center[1],
                        ]),
                    }
                }
            }
        }
    }
    values.into_iter().map(f64::to_bits).collect()
}

fn assert_reconstruction(original: &Program2, data: &ProfileProgramV1) {
    let rebuilt = reconstruct(data);
    assert_eq!(rebuilt.instructions(), original.instructions());
    assert_eq!(numeric_bits(&rebuilt), numeric_bits(original));
    assert_eq!(rebuilt.output_slot(), original.output_slot());
    assert_eq!(rebuilt.output_id(), original.output_id());
    for x in [-4.0, -1.0, 0.0, 0.125, 1.0, 3.0] {
        for y in [-2.0, -0.0, 0.125, 0.4, 2.0] {
            assert_eq!(
                rebuilt.evaluate([x, y]).unwrap().to_bits(),
                original.evaluate([x, y]).unwrap().to_bits()
            );
        }
    }
}

fn annotated_boundary() -> Arc<BoundaryRegion> {
    let outer = BoundaryLoop::new(vec![
        BoundarySpan::new(
            Some("rim-source".into()),
            "authored:arc".into(),
            Span2::Arc(Arc2::new([1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], false).unwrap()),
            f64::from_bits(0x3fc3_c0ca_428c_59fb),
            2.345678901234567,
        )
        .unwrap(),
        BoundarySpan::new(
            None,
            "domain:line".into(),
            Span2::Line(Segment2::new([-1.0, 2e-10], [1.0, 0.0]).unwrap()),
            1.0,
            -2.0,
        )
        .unwrap(),
    ])
    .unwrap();
    let hole = BoundaryLoop::new(vec![
        BoundarySpan::new(
            Some("hole-source".into()),
            "trimmed:arc".into(),
            Span2::Arc(Arc2::new([0.125, 0.5], [-0.125, 0.5], [0.0, 0.5], true).unwrap()),
            0.75,
            0.25,
        )
        .unwrap(),
        BoundarySpan::new(
            Some("hole-source".into()),
            "trimmed:arc".into(),
            Span2::Arc(Arc2::new([-0.125, 0.5], [0.125, 0.5], [0.0, 0.5], true).unwrap()),
            0.25,
            -0.25,
        )
        .unwrap(),
    ])
    .unwrap();
    Arc::new(BoundaryRegion::new(vec![outer, hole], "region:own-id".into()).unwrap())
}

fn every_operation() -> Program2 {
    let mut instructions = vec![
        Instruction2 {
            id: "native:circle".into(),
            source_ids: vec!["z-source".into(), "a-source".into()],
            op: Op2::Circle {
                center: [-0.0, f64::from_bits(0x3fd0_0000_0000_0001)],
                radius: f64::from_bits(0x3ff4_0000_0000_0001),
            },
        },
        Instruction2 {
            id: "native:box".into(),
            source_ids: vec!["box-source".into()],
            op: Op2::Box {
                center: [1.25, -0.75],
                half_extents: [f64::from_bits(0x3fec_cccc_cccc_cccd), 1.1],
            },
        },
        Instruction2 {
            id: "native:half-plane".into(),
            source_ids: vec![],
            op: Op2::HalfPlane {
                origin: [-0.0, -1.0],
                normal: [0.0, 1.0],
            },
        },
        Instruction2 {
            id: "native:boundary".into(),
            source_ids: vec!["rim-source".into(), "hole-source".into()],
            op: Op2::Boundary(annotated_boundary()),
        },
    ];
    for (kind, a, b, width) in [
        (Boolean2::Union, 0, 1, 0.0),
        (Boolean2::Intersection, 4, 2, 0.0),
        (Boolean2::Difference, 5, 3, 0.0),
        (Boolean2::SmoothUnion, 6, 0, 2f64.powi(-40)),
        (Boolean2::SmoothIntersection, 7, 1, 0.23456789012345678),
        (Boolean2::SmoothDifference, 8, 2, 0.8765432109876543),
    ] {
        instructions.push(Instruction2 {
            id: format!("combine:{}", instructions.len()),
            source_ids: vec!["z-source".into()],
            op: Op2::Combine { kind, a, b, width },
        });
    }
    Program2::new(instructions, 9).unwrap()
}

fn two_circles() -> Model {
    let mut model = Model::new("document:original");
    model.document.revision = 42;
    model.document.domain = Domain {
        minimum: [-5.0; 2],
        maximum: [5.0; 2],
    };
    for (id, radius) in [("outer", 2.0), ("inner", 1.0)] {
        let center = format!("{id}:center");
        model.document.points.push(Point {
            id: center.clone(),
            position: [0.0; 2],
            role: "authored".into(),
        });
        model.document.entities.push(Entity::Circle {
            id: id.into(),
            center,
            radius,
            construction: false,
        });
        model.operations.push(Operation {
            id: format!("leaf:{id}"),
            kind: OperationKind::Circle,
            inputs: vec![],
            sources: vec![id.into()],
            rings: vec![],
            recipe: None,
            blend_width: 0.0,
        });
    }
    model.operations.push(Operation {
        id: "selected:result".into(),
        kind: OperationKind::Difference,
        inputs: vec!["leaf:outer".into(), "leaf:inner".into()],
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    });
    model.output_id = Some("selected:result".into());
    model
}

#[test]
fn every_leaf_boolean_and_original_f64_value_is_exported() {
    let native = every_operation();
    let data = export_program(&native, "explicit-unit-label", None).unwrap();
    assert_eq!(data.format, PROFILE_PROGRAM_FORMAT);
    assert_eq!(data.version, PROFILE_PROGRAM_VERSION);
    assert_eq!(data.units, "explicit-unit-label");
    assert_eq!(data.origin, None);
    assert_eq!(data.output_slot, 9);
    assert_eq!(data.output_id, "combine:9");
    assert_eq!(data.instructions[0].source_ids, ["z-source", "a-source"]);
    let kinds = data
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            ProfileOp::Combine { boolean, .. } => Some(boolean),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        kinds,
        [
            ProfileBoolean::Union,
            ProfileBoolean::Intersection,
            ProfileBoolean::Difference,
            ProfileBoolean::SmoothUnion,
            ProfileBoolean::SmoothIntersection,
            ProfileBoolean::SmoothDifference
        ]
    );
    assert_reconstruction(&native, &data);
}

#[test]
fn boundary_provenance_clockwise_holes_and_implicit_joins_are_not_rewritten() {
    let native = Program2::new(
        vec![Instruction2 {
            id: "boundary-instruction".into(),
            source_ids: vec!["rim-source".into(), "hole-source".into()],
            op: Op2::Boundary(annotated_boundary()),
        }],
        0,
    )
    .unwrap();
    let data = export_program(&native, "mm", None).unwrap();
    let ProfileOp::Boundary {
        loops,
        operation_id,
    } = &data.instructions[0].op
    else {
        panic!("boundary leaf lost")
    };
    assert_eq!(operation_id, "region:own-id");
    assert_eq!(loops.len(), 2);
    assert_eq!(
        loops[0].spans.len(),
        2,
        "implicit seam must not become an authored span"
    );
    assert_eq!(loops[0].spans[0].source_id.as_deref(), Some("rim-source"));
    assert_eq!(loops[0].spans[0].role, "authored:arc");
    assert_eq!(
        loops[0].spans[0].parameter_start.to_bits(),
        0x3fc3_c0ca_428c_59fb
    );
    assert_eq!(loops[0].spans[1].source_id, None);
    assert_eq!(loops[0].spans[1].parameter_end, -2.0);
    assert!(matches!(
        loops[1].spans[0].geometry,
        ProfileSpanGeometry::Arc {
            clockwise: true,
            ..
        }
    ));
    let rebuilt = reconstruct(&data);
    assert_eq!(
        rebuilt.evaluate([-1.0, 1e-10]).unwrap().to_bits(),
        native.evaluate([-1.0, 1e-10]).unwrap().to_bits()
    );
    assert!(
        rebuilt.evaluate([0.0, 0.5]).unwrap() > 0.0,
        "hole remains void"
    );
    assert_reconstruction(&native, &data);
}

#[test]
fn selected_hard_empty_is_not_the_fast_contact_program() {
    let mut model = two_circles();
    model.operations.truncate(1);
    model.operations.push(Operation {
        id: "empty:selection".into(),
        kind: OperationKind::Difference,
        inputs: vec!["leaf:outer".into(), "leaf:outer".into()],
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    });
    model.output_id = Some("empty:selection".into());
    let profile = compile_profile(&model, None).unwrap();
    assert_eq!(profile.evaluate_fast([2.0, 0.0]).unwrap(), 0.0);
    let data = profile.export_program().unwrap();
    assert_eq!(data.instructions.len(), 1);
    assert!(
        matches!(&data.instructions[0].op, ProfileOp::Boundary { loops, .. } if loops.is_empty())
    );
    assert_eq!(
        reconstruct(&data).evaluate([2.0, 0.0]).unwrap(),
        f64::INFINITY
    );
    assert!(reconstruct(&data).evaluate([f64::NAN, 0.0]).is_err());
    assert_eq!(
        data.origin,
        Some(ProfileOrigin {
            document_id: model.id().into(),
            revision: 42,
            authoring_output_id: "empty:selection".into()
        })
    );
    assert_eq!(data.output_id, "empty:selection");
    assert_reconstruction(&profile.program, &data);
}

#[test]
fn selected_smooth_program_preserves_explicit_clipping_and_origin_identity() {
    let mut model = two_circles();
    model.document.domain = Domain {
        minimum: [-1.5, -1.25],
        maximum: [1.5, 1.25],
    };
    model.operations[2].kind = OperationKind::SmoothDifference;
    model.operations[2].blend_width = 0.23456789012345678;
    let profile = compile_profile(&model, None).unwrap();
    let original = profile.model.clone();
    let data = profile.export_program().unwrap();
    assert_eq!(data.output_id, "selected:result:clipped");
    assert_eq!(
        data.origin.as_ref().unwrap().authoring_output_id,
        "selected:result"
    );
    assert_eq!(
        data.origin.as_ref().unwrap().document_id,
        "document:original"
    );
    assert_eq!(data.units, "mm");
    assert_eq!(data.instructions.len(), 5);
    assert!(
        matches!(&data.instructions[3].op, ProfileOp::Box { center, half_extents }
        if *center == [0.0;2] && *half_extents == [1.5,1.25])
    );
    assert!(matches!(
        &data.instructions[4].op,
        ProfileOp::Combine {
            boolean: ProfileBoolean::Intersection,
            a: 2,
            b: 3,
            width: 0.0
        }
    ));
    assert_eq!(profile.model.as_ref(), original.as_ref());
    assert_reconstruction(&profile.program, &data);
}

#[test]
fn hard_holes_and_explicit_nondefault_authoring_selection_keep_their_ids() {
    let model = two_circles();
    let annulus = compile_profile(&model, None).unwrap();
    let data = annulus.export_program().unwrap();
    assert!(
        matches!(&data.instructions[0].op, ProfileOp::Boundary { loops, .. } if loops.len()==2)
    );
    assert_eq!(data.instructions[0].source_ids, ["outer", "inner"]);
    assert_reconstruction(&annulus.program, &data);
    let selected = compile_profile(&model, Some("leaf:outer")).unwrap();
    let data = selected.export_program().unwrap();
    assert_eq!(model.output_id.as_deref(), Some("selected:result"));
    assert_eq!(data.output_id, "leaf:outer");
    assert_eq!(data.origin.unwrap().authoring_output_id, "leaf:outer");
}

#[test]
fn tiny_positive_smooth_width_keeps_its_actual_numeric_effect() {
    let width = 2f64.powi(-40);
    let program = Program2::new(
        vec![
            Instruction2 {
                id: "a".into(),
                source_ids: vec![],
                op: Op2::Circle {
                    center: [0.0; 2],
                    radius: 2.0,
                },
            },
            Instruction2 {
                id: "b".into(),
                source_ids: vec![],
                op: Op2::Circle {
                    center: [0.0; 2],
                    radius: 2.0,
                },
            },
            Instruction2 {
                id: "smooth".into(),
                source_ids: vec![],
                op: Op2::Combine {
                    kind: Boolean2::SmoothUnion,
                    a: 0,
                    b: 1,
                    width,
                },
            },
        ],
        2,
    )
    .unwrap();
    let data = export_program(&program, "mm", None).unwrap();
    assert_eq!(
        reconstruct(&data).evaluate([2.0, 0.0]).unwrap().to_bits(),
        (-width / 4.0).to_bits()
    );
    assert_reconstruction(&program, &data);
}

#[test]
fn structural_serde_is_strict_without_claiming_semantic_header_validation() {
    let mut data = export_program(&every_operation(), "mm", None).unwrap();
    data.origin = Some(ProfileOrigin {
        document_id: "doc".into(),
        revision: 7,
        authoring_output_id: "selected".into(),
    });
    let value = serde_json::to_value(&data).unwrap();
    assert_eq!(value["instructions"][7]["op"]["kind"], "COMBINE");
    assert_eq!(value["instructions"][7]["op"]["boolean"], "SMOOTH_UNION");
    for pointer in [
        "",
        "/origin",
        "/instructions/0",
        "/instructions/0/op",
        "/instructions/3/op",
        "/instructions/3/op/loops/0",
        "/instructions/3/op/loops/0/spans/0",
        "/instructions/3/op/loops/0/spans/0/geometry",
    ] {
        let mut invalid = value.clone();
        invalid
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("untrusted_extra".into(), true.into());
        assert!(
            serde_json::from_value::<ProfileProgramV1>(invalid).is_err(),
            "unknown field admitted at {pointer}"
        );
    }
    for (pointer, replacement) in [
        ("/output_slot", serde_json::json!(-1)),
        ("/instructions/0/op/radius", serde_json::json!(true)),
        ("/instructions/7/op/a", serde_json::json!(1.5)),
        (
            "/instructions/7/op/boolean",
            serde_json::json!("NOT_A_BOOLEAN"),
        ),
        (
            "/instructions/3/op/loops/0/spans/0/geometry/clockwise",
            serde_json::json!(1),
        ),
    ] {
        let mut invalid = value.clone();
        *invalid.pointer_mut(pointer).unwrap() = replacement;
        assert!(serde_json::from_value::<ProfileProgramV1>(invalid).is_err());
    }
    let mut untrusted = value;
    untrusted["format"] = "foreign.format".into();
    untrusted["version"] = 2.into();
    let plain = serde_json::from_value::<ProfileProgramV1>(untrusted).unwrap();
    assert_eq!(
        plain.version, 2,
        "the common importer owns semantic validation"
    );
    assert!(!serde_json::to_value(data)
        .unwrap()
        .as_object()
        .unwrap()
        .contains_key("bounds"));
}
