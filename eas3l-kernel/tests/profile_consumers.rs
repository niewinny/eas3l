//! Actual selected sketch programs through source lowering, direct CPU, ESDL,
//! Boolean/Array composition and meshers. Run with esdl,meshing,sketch features.
#![cfg(feature = "sketch")]

use eas3l_kernel::{
    compile::cpu::prepare_chain_with_checked_sources,
    field::field2::{Extrusion2, RigidPlaneFrame},
    model::{profile::*, sketch::*},
    modeling::{self, sources::*, *},
    sketch::compiler::{compile_profile, CompiledProfile},
    CpuCompileOptions, CpuInputs,
};
use std::sync::Arc;

fn selected(kind: OperationKind, inner: f64, width: f64, domain: f64) -> CompiledProfile {
    let mut model = Model::new("source-consumer");
    model.document.domain = Domain {
        minimum: [-domain; 2],
        maximum: [domain; 2],
    };
    for (id, radius) in [("outer", 2.0), ("inner", inner)] {
        let center = format!("{id}:center");
        if id == "outer" || inner != 2.0 {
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
        }
        model
            .operations
            .push(eas3l_kernel::model::sketch::Operation {
                id: id.into(),
                kind: OperationKind::Circle,
                inputs: Vec::new(),
                // Alias one authored circle for A-A; coincident distinct authored
                // spans are deliberately unsupported by the existing topology.
                sources: vec![if id == "inner" && inner == 2.0 {
                    "outer"
                } else {
                    id
                }
                .into()],
                rings: Vec::new(),
                recipe: None,
                blend_width: 0.0,
            });
    }
    model
        .operations
        .push(eas3l_kernel::model::sketch::Operation {
            id: "selected".into(),
            kind,
            inputs: vec!["outer".into(), "inner".into()],
            sources: Vec::new(),
            rings: Vec::new(),
            recipe: None,
            blend_width: width,
        });
    model.output_id = Some("selected".into());
    compile_profile(&model, None).unwrap()
}

fn shape(
    program: ProfileProgramV1,
    scale: f64,
    depth: f64,
    offset: f64,
    cap_rounding: f64,
    matrix: Matrix4,
) -> Shape {
    let mut source = SourceSpec::new(SourceInput::Profile {
        program,
        units_to_model: scale,
        lift: ProfileLift::Extrusion {
            depth,
            offset,
            cap_rounding,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    });
    source.matrix = matrix;
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "profile".into(),
        nodes: vec![Node {
            id: "profile".into(),
            op: modeling::Operation::Source { source },
        }],
    })
    .unwrap()
}

fn near(actual: f64, expected: f64) {
    if expected.is_infinite() {
        assert_eq!(actual, expected);
    } else {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{actual:.17e} != {expected:.17e}"
        );
    }
}

#[test]
fn direct_preparation_reuses_the_exact_source_plan_arc() {
    let profile = selected(OperationKind::Difference, 1.0, 0.0, 5.0);
    let source = shape(
        profile.export_program().unwrap(),
        0.001,
        2.0,
        -1.0,
        0.0,
        identity_matrix(),
    );
    let plan = source
        .resolved_source("profile")
        .unwrap()
        .checked_profile()
        .unwrap();
    let lowered = source.lower_with_provenance().unwrap();
    assert_eq!(lowered.checked_profiles.len(), 1);
    assert!(Arc::ptr_eq(
        &plan,
        lowered.checked_profiles[0].as_ref().unwrap()
    ));
    let prepared = prepare_chain_with_checked_sources(
        &lowered.raw,
        CpuCompileOptions::default(),
        &lowered.checked_curves,
        &lowered.checked_profiles,
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        &plan,
        prepared.checked_profiles()[0].as_ref().unwrap()
    ));
    assert!(source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .bounds
        .is_some());
}

#[test]
fn hard_hole_and_smooth_clipped_selected_programs_match_native_extrusion_on_a_plane() {
    let scale = 0.001;
    let frame =
        RigidPlaneFrame::new([750.0, -1250.0, 2500.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).unwrap();
    let matrix = [
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.75, -1.25, 2.5, 1.0,
    ];
    for profile in [
        selected(OperationKind::Difference, 1.0, 0.0, 5.0),
        selected(OperationKind::SmoothUnion, 1.5, 0.375, 1.25),
    ] {
        let data = profile.export_program().unwrap();
        assert_eq!(
            data.origin.as_ref().unwrap().authoring_output_id,
            "selected"
        );
        let source = shape(data, scale, 2.0, -1.0, 0.125, matrix);
        let compiled = source
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        let oracle =
            Extrusion2::new(profile.program.clone(), None, frame, 2.0, -1.0, 0.125).unwrap();
        let mut points = Vec::new();
        let mut expected = Vec::new();
        for x in -6..=6 {
            for y in -5..=5 {
                for z in [-2.0, -1.0, 0.0, 0.75, 1.0, 2.0] {
                    let local = [f64::from(x) * 0.5, f64::from(y) * 0.5, z];
                    points.push(
                        frame
                            .to_world([local[0], local[1]], local[2])
                            .unwrap()
                            .map(|v| v * scale),
                    );
                    expected.push(oracle.evaluate_local(local).unwrap() * scale);
                }
            }
        }
        for (actual, expected) in compiled
            .evaluator
            .try_evaluate_exact(&points)
            .unwrap()
            .into_iter()
            .zip(expected)
        {
            near(actual, expected);
        }
    }
}

#[test]
fn lift_happens_once_after_the_selected_difference() {
    let profile = selected(OperationKind::Difference, 1.0, 0.0, 5.0);
    let compiled = shape(
        profile.export_program().unwrap(),
        1.0,
        2.0,
        -1.0,
        0.0,
        identity_matrix(),
    )
    .compile(CpuCompileOptions::default(), CpuInputs::default())
    .unwrap();
    let value = compiled
        .evaluator
        .try_evaluate_exact(&[[0.0, 0.0, 2.0]])
        .unwrap()[0];
    near(value, 2.0_f64.sqrt());
    assert!(
        value > 1.4,
        "individually extruded operands produce 1 instead"
    );
}

#[test]
fn selected_contact_empty_is_infinity_not_the_fast_contact_field() {
    let profile = selected(OperationKind::Difference, 2.0, 0.0, 5.0);
    assert_eq!(profile.evaluate_fast([2.0, 0.0]).unwrap(), 0.0);
    let source = shape(
        profile.export_program().unwrap(),
        1.0,
        2.0,
        -1.0,
        0.0,
        identity_matrix(),
    );
    let compiled = source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    assert!(compiled.bounds.is_none());
    let values = compiled
        .evaluator
        .try_evaluate_exact(&[[2.0, 0.0, 0.0], [0.0; 3], [20.0; 3]])
        .unwrap();
    assert!(values.iter().all(|&value| value == f64::INFINITY));
}

fn combine(a: &Shape, b: &Shape, kind: BooleanKind, blend: f64) -> Shape {
    let source = |shape: &Shape| {
        let modeling::Operation::Source { source } = &shape.description().nodes[0].op else {
            panic!()
        };
        source.clone()
    };
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "result".into(),
        nodes: vec![
            Node {
                id: "a".into(),
                op: modeling::Operation::Source { source: source(a) },
            },
            Node {
                id: "b".into(),
                op: modeling::Operation::Source { source: source(b) },
            },
            Node {
                id: "result".into(),
                op: modeling::Operation::Boolean {
                    left: "a".into(),
                    right: "b".into(),
                    operation: kind,
                    blend,
                    profile: 0.0,
                    smooth: 0.0,
                },
            },
        ],
    })
    .unwrap()
}

#[test]
fn empty_finite_boolean_identities_keep_certified_support() {
    let finite = shape(
        selected(OperationKind::Difference, 1.0, 0.0, 5.0)
            .export_program()
            .unwrap(),
        1.0,
        2.0,
        -1.0,
        0.0,
        identity_matrix(),
    );
    let empty = shape(
        selected(OperationKind::Difference, 2.0, 0.0, 5.0)
            .export_program()
            .unwrap(),
        1.0,
        2.0,
        -1.0,
        0.0,
        identity_matrix(),
    );
    let points = [[0.0; 3], [1.5, 0.0, 0.0], [3.0, 0.0, 2.0]];
    let reference = finite
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .evaluator
        .try_evaluate_exact(&points)
        .unwrap();
    for (a, b, kind, blend, is_empty) in [
        (&empty, &finite, BooleanKind::Union, 0.0, false),
        (&finite, &empty, BooleanKind::Union, 0.0, false),
        (&finite, &empty, BooleanKind::Difference, 0.0, false),
        (&empty, &finite, BooleanKind::Difference, 0.0, true),
        (&empty, &finite, BooleanKind::Intersection, 0.0, true),
        (&empty, &finite, BooleanKind::SmoothUnion, 0.25, false),
        (&finite, &empty, BooleanKind::SmoothDifference, 0.25, false),
        (&empty, &finite, BooleanKind::SmoothIntersection, 0.25, true),
    ] {
        let compiled = combine(a, b, kind, blend)
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        assert_eq!(compiled.bounds.is_none(), is_empty);
        for (actual, reference) in compiled
            .evaluator
            .try_evaluate_exact(&points)
            .unwrap()
            .into_iter()
            .zip(&reference)
        {
            near(actual, if is_empty { f64::INFINITY } else { *reference });
        }
    }
}

#[test]
fn whole_field_array_shares_one_profile_and_repeats_its_complete_lift() {
    let profile = selected(OperationKind::Difference, 1.0, 0.0, 5.0);
    let child = shape(
        profile.export_program().unwrap(),
        1.0,
        2.0,
        -1.0,
        0.125,
        identity_matrix(),
    );
    let mut description = child.description().clone();
    description.nodes.push(Node {
        id: "array".into(),
        op: modeling::Operation::Modifier {
            child: "profile".into(),
            modifier: ModifierSpec::Array {
                count: 3,
                offset: [4.0, 0.0, 0.0],
                blend: 0.0,
            },
        },
    });
    description.output_id = "array".into();
    let shape = Shape::new(description).unwrap();
    let lower = shape.lower_with_provenance().unwrap();
    assert_eq!(lower.raw.prims.len(), 1);
    assert_eq!(lower.raw.profile_sources.len(), 1);
    assert_eq!(lower.occurrences.len(), 1);
    let compiled = shape
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let oracle = Extrusion2::new(
        profile.program.clone(),
        None,
        RigidPlaneFrame::default(),
        2.0,
        -1.0,
        0.125,
    )
    .unwrap();
    let points = (-4..=22)
        .flat_map(|x| {
            [-1.5, 0.0, 1.5]
                .into_iter()
                .flat_map(move |y| [-1.5, 0.0, 1.5].map(move |z| [f64::from(x) * 0.5, y, z]))
        })
        .collect::<Vec<_>>();
    for (point, actual) in points
        .iter()
        .zip(compiled.evaluator.try_evaluate_exact(&points).unwrap())
    {
        let expected = (0..3)
            .map(|i| {
                oracle
                    .evaluate_local([point[0] - f64::from(i) * 4.0, point[1], point[2]])
                    .unwrap()
            })
            .fold(f64::INFINITY, f64::min);
        near(actual, expected);
    }
}

#[cfg(feature = "esdl")]
#[test]
fn direct_and_esdl_paths_preserve_source_semantics_and_empty_bounds() {
    for profile in [
        selected(OperationKind::Difference, 1.0, 0.0, 5.0),
        selected(OperationKind::SmoothUnion, 2.0, 1e-6, 5.0),
        selected(OperationKind::Difference, 2.0, 0.0, 5.0),
    ] {
        let source = shape(
            profile.export_program().unwrap(),
            0.001,
            2.0,
            -1.0,
            0.0,
            identity_matrix(),
        );
        let direct = source
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        let bytes = eas3l_kernel::esdl::encode_scene_delta(&eas3l_kernel::model::SceneDelta {
            dirty: vec![source.lower().unwrap()],
            removed: vec![],
            full_resync: false,
        });
        let decoded = eas3l_kernel::cpu::compile_esdl(
            &bytes,
            None,
            CpuCompileOptions::default(),
            CpuInputs::default(),
        )
        .unwrap();
        assert_eq!(direct.bounds, decoded.bounds);
        let points = [
            [0.0; 3],
            [0.002, 0.0, 0.0],
            [0.0015, 0.0, 0.0],
            [0.004, 0.0, 0.002],
        ];
        for (a, b) in direct
            .evaluator
            .try_evaluate_exact(&points)
            .unwrap()
            .into_iter()
            .zip(decoded.evaluator.try_evaluate_exact(&points).unwrap())
        {
            near(a, b);
        }
    }
}

#[cfg(feature = "meshing")]
#[test]
fn profile_hole_meshes_and_known_empty_completes_without_a_dummy_box() {
    use eas3l_kernel::meshing::{
        AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, NoProgress,
    };
    for inner in [1.0, 2.0] {
        let profile = selected(OperationKind::Difference, inner, 0.0, 5.0);
        let compiled = shape(
            profile.export_program().unwrap(),
            1.0,
            2.0,
            -1.0,
            0.0,
            identity_matrix(),
        )
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
        let field = compiled.evaluator.core().clone();
        let bounds = compiled
            .bounds
            .unwrap_or([[-2.5, -2.5, -1.5], [2.5, 2.5, 1.5]]);
        let meshes = [
            MarchingCubesMesher::new(field.clone(), 24)
                .try_generate(bounds[0], bounds[1], &NoProgress)
                .unwrap(),
            DualContouringMesher::new(field.clone(), 24)
                .try_generate(bounds[0], bounds[1], &NoProgress)
                .unwrap(),
            AdaptiveDualContouringMesher::new(field, 24, 1, 30.0)
                .try_generate(bounds[0], bounds[1], &NoProgress)
                .unwrap(),
        ];
        let oracle = Extrusion2::new(
            profile.program.clone(),
            None,
            RigidPlaneFrame::default(),
            2.0,
            -1.0,
            0.0,
        )
        .unwrap();
        for mesh in meshes {
            if inner == 2.0 {
                assert!(mesh.vertices.is_empty() && mesh.face_indices.is_empty());
                continue;
            }
            assert!(!mesh.vertices.is_empty() && !mesh.face_indices.is_empty());
            let cell = (bounds[1][0] - bounds[0][0]) / 23.0;
            for point in mesh.vertices.as_chunks::<3>().0 {
                let point = [
                    f64::from(point[0]),
                    f64::from(point[1]),
                    f64::from(point[2]),
                ];
                assert!(oracle.evaluate_local(point).unwrap().abs() <= 1.5 * cell);
            }
        }
    }
}
