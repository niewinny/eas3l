//! A complete turn of a selected planar field, against closed-form solids and the
//! two axis contracts. Nothing here reads the implementation's own lift.
use eas3l_compile::cpu::{compile_chain, CompiledCpuChain, CpuCompileOptions, CpuInputs};
use eas3l_compile::ir::{ChainKind, MeshGridRef, ObjectId, RawChainDelta, RawPrim};
use eas3l_model::profile::{
    ProfileAxisClosure, ProfileBoolean, ProfileBoundaryLoop, ProfileBoundarySpan,
    ProfileInstruction, ProfileLift, ProfileOp, ProfileProgramV1, ProfileSpanGeometry,
    RawProfileSource,
};
use eas3l_schema::primitives::PRIM_PROFILE;

const TOLERANCE: f64 = 1e-9;

fn node(id: &str, op: ProfileOp) -> ProfileInstruction {
    ProfileInstruction {
        id: id.into(),
        source_ids: vec![id.into()],
        op,
    }
}

fn chain(
    instructions: Vec<ProfileInstruction>,
    axis_u: f64,
    closure: ProfileAxisClosure,
    scale: f64,
) -> RawChainDelta {
    let output = instructions.len() - 1;
    let output_id = instructions[output].id.clone();
    RawChainDelta {
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 0,
        prims: vec![RawPrim {
            obj: ObjectId(1),
            world_matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bbox_center: [0.0; 3],
            prim_type: PRIM_PROFILE,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [0.0; 3],
            min_scale_unused: 0.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.8; 3],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }],
        modifiers: vec![],
        modifier_ranges: vec![],
        scopes: vec![],
        curve_splines: vec![],
        profile_sources: vec![RawProfileSource {
            prim_index: 0,
            units_to_model: scale,
            lift: ProfileLift::Revolution { axis_u, closure },
            program: ProfileProgramV1::new("mm", instructions, output as u32, output_id),
        }],
        object_names: vec![ObjectId(1)],
        mix: None,
    }
}

fn compile(raw: &RawChainDelta) -> CompiledCpuChain {
    compile_chain(raw, CpuCompileOptions::default(), CpuInputs::default())
        .unwrap_or_else(|error| panic!("{error}"))
}

fn at(chain: &CompiledCpuChain, point: [f64; 3]) -> f64 {
    chain.evaluator.try_evaluate_exact(&[point]).unwrap()[0]
}

fn line(start: [f64; 2], end: [f64; 2]) -> ProfileBoundarySpan {
    ProfileBoundarySpan {
        source_id: Some(format!("{start:?}")),
        role: "edge".into(),
        geometry: ProfileSpanGeometry::Line { start, end },
        parameter_start: 0.0,
        parameter_end: 1.0,
    }
}

/// A quad given counter-clockwise.
fn polygon(id: &str, corners: &[[f64; 2]]) -> ProfileInstruction {
    node(
        id,
        ProfileOp::Boundary {
            loops: vec![ProfileBoundaryLoop {
                spans: (0..corners.len())
                    .map(|i| line(corners[i], corners[(i + 1) % corners.len()]))
                    .collect(),
            }],
            operation_id: id.into(),
        },
    )
}

/// The closed-form signed distance of a capped cylinder of radius r, y in [a, b].
fn cylinder(point: [f64; 3], radius: f64, a: f64, b: f64) -> f64 {
    let dr = point[0].hypot(point[2]) - radius;
    let dy = (point[1] - (a + b) / 2.0).abs() - (b - a) / 2.0;
    dr.max(0.0).hypot(dy.max(0.0)) + dr.max(dy).min(0.0)
}

#[test]
fn an_offset_circle_is_exactly_a_torus_about_any_axis() {
    for axis_u in [0.0, 2.5, -7.0] {
        let circle = node(
            "circle",
            ProfileOp::Circle {
                center: [axis_u + 3.0, 1.5],
                radius: 1.0,
            },
        );
        let solid = compile(&chain(
            vec![circle],
            axis_u,
            ProfileAxisClosure::Material,
            1.0,
        ));
        for point in [
            [axis_u + 3.0, 1.5, 0.0],
            [axis_u, 1.5, 3.0],
            [axis_u - 3.0, 1.5, 0.0],
            [axis_u, 0.0, 0.0],
            [axis_u + 2.0, 4.0, 2.0],
            [axis_u + 7.0, 1.5, 7.0],
        ] {
            let radial = (point[0] - axis_u).hypot(point[2]);
            let expected = (radial - 3.0).hypot(point[1] - 1.5) - 1.0;
            let got = at(&solid, point);
            assert!(
                (got - expected).abs() < TOLERANCE,
                "axis {axis_u} at {point:?}: {got} vs torus {expected}"
            );
        }
    }
}

#[test]
fn closure_is_the_difference_between_a_zero_on_the_axis_and_interior_material() {
    // [0,2] x [0,3], drawn with its left edge on the axis.
    let rectangle = || {
        vec![polygon(
            "rectangle",
            &[[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]],
        )]
    };
    let field = compile(&chain(rectangle(), 0.0, ProfileAxisClosure::Field, 1.0));
    let material = compile(&chain(rectangle(), 0.0, ProfileAxisClosure::Material, 1.0));
    let axis = [0.0, 1.5, 0.0];
    assert_eq!(
        at(&field, axis).abs(),
        0.0,
        "the field keeps its edge's zero"
    );
    assert_eq!(at(&material, axis), cylinder(axis, 2.0, 0.0, 3.0));
    assert!(at(&material, axis) < -1.0, "the axis is interior");
    for point in [
        [0.1, 1.5, 0.0],
        [1.0, 0.25, 1.0],
        [0.0, 2.9, 0.0],
        [0.0, 5.0, 0.0],
        [0.0, -1.0, 0.0],
        [3.0, 1.5, 0.0],
        [2.5, 4.0, 2.5],
        [0.5, -0.5, 0.0],
    ] {
        let expected = cylinder(point, 2.0, 0.0, 3.0);
        assert!(
            (at(&material, point) - expected).abs() < TOLERANCE,
            "material at {point:?}: {} vs cylinder {expected}",
            at(&material, point)
        );
    }
    // Away from the axis the two contracts are the same function.
    for point in [[2.5, 1.5, 0.0], [1.5, 2.0, 0.5], [1.8, 3.5, 0.2]] {
        assert!((at(&field, point) - at(&material, point)).abs() < TOLERANCE);
    }
}

#[test]
fn a_box_leaf_on_the_axis_closes_the_same_way() {
    let rectangle = || {
        vec![node(
            "box",
            ProfileOp::Box {
                center: [1.0, 1.5],
                half_extents: [1.0, 1.5],
            },
        )]
    };
    let material = compile(&chain(rectangle(), 0.0, ProfileAxisClosure::Material, 1.0));
    let field = compile(&chain(rectangle(), 0.0, ProfileAxisClosure::Field, 1.0));
    for point in [[0.0, 1.5, 0.0], [0.1, 1.0, 0.0], [3.0, 1.5, 0.0]] {
        let expected = cylinder(point, 2.0, 0.0, 3.0);
        assert!((at(&material, point) - expected).abs() < TOLERANCE);
    }
    assert_eq!(at(&field, [0.0, 1.5, 0.0]).abs(), 0.0);
}

#[test]
fn a_booleaned_program_keeps_its_meaning_after_closure() {
    // A cylinder with a coaxial hole bored from its top, drawn half-section.
    let instructions = vec![
        polygon("body", &[[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]]),
        polygon("bore", &[[0.0, 2.0], [1.0, 2.0], [1.0, 4.0], [0.0, 4.0]]),
        node(
            "cut",
            ProfileOp::Combine {
                boolean: ProfileBoolean::Difference,
                a: 0,
                b: 1,
                width: 0.0,
            },
        ),
    ];
    let solid = compile(&chain(instructions, 0.0, ProfileAxisClosure::Material, 1.0));
    assert!(at(&solid, [0.0, 1.0, 0.0]) < -0.5, "solid below the bore");
    assert!(at(&solid, [0.0, 2.5, 0.0]) > 0.25, "open in the bore");
    assert!(at(&solid, [1.5, 2.5, 0.0]) < -0.25, "the wall around it");
    assert!(at(&solid, [0.0, 3.5, 0.0]) > 0.25, "open above");
}

#[test]
fn a_clip_on_the_axis_closes_like_any_other_edge() {
    // A disc across the axis, kept on one side of it by a half-plane.
    let kept = |normal| {
        vec![
            node(
                "disc",
                ProfileOp::Circle {
                    center: [0.0, 0.0],
                    radius: 2.0,
                },
            ),
            node(
                "clip",
                ProfileOp::HalfPlane {
                    origin: [0.0, 0.0],
                    normal,
                },
            ),
            node(
                "kept",
                ProfileOp::Combine {
                    boolean: ProfileBoolean::Intersection,
                    a: 0,
                    b: 1,
                    width: 0.0,
                },
            ),
        ]
    };
    let field = compile(&chain(
        kept([-1.0, 0.0]),
        0.0,
        ProfileAxisClosure::Field,
        1.0,
    ));
    let material = compile(&chain(
        kept([-1.0, 0.0]),
        0.0,
        ProfileAxisClosure::Material,
        1.0,
    ));
    assert_eq!(
        at(&field, [0.0, 0.5, 0.0]).abs(),
        0.0,
        "the clip's own zero"
    );
    for point in [
        [0.0_f64, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [3.0, 0.0, 0.0],
    ] {
        let expected =
            (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt() - 2.0;
        assert!(
            (at(&material, point) - expected).abs() < TOLERANCE,
            "a closed clip leaves the sphere at {point:?}: {}",
            at(&material, point)
        );
    }
    // Keeping the side behind the axis leaves nothing to turn. A half-plane does not
    // shrink the support box, so this is no refusal: the field itself has no inside.
    let behind = compile(&chain(
        kept([1.0, 0.0]),
        0.0,
        ProfileAxisClosure::Material,
        1.0,
    ));
    for point in [
        [0.5, 0.0, 0.0],
        [1.5, 0.5, 0.0],
        [0.0, 1.0, 1.0],
        [3.0, 0.0, 0.0],
    ] {
        assert!(
            at(&behind, point) > 0.0,
            "{point:?}: {}",
            at(&behind, point)
        );
    }
}

#[test]
fn units_convert_coordinates_and_the_axis_exactly_once() {
    let raw = chain(
        vec![node(
            "circle",
            ProfileOp::Circle {
                center: [13.0, 0.0],
                radius: 1.0,
            },
        )],
        10.0,
        ProfileAxisClosure::Field,
        0.001,
    );
    let solid = compile(&raw);
    let expected = (0.003_f64.hypot(0.0)) - 0.001;
    assert!((at(&solid, [0.01, 0.0, 0.0]) - expected).abs() < TOLERANCE);
    assert!(at(&solid, [0.013, 0.0, 0.0]) < 0.0);
    assert!(at(&solid, [0.01, 0.0, 0.003]) < 0.0, "z is a radius too");
}

#[test]
fn nothing_behind_the_axis_is_material_and_a_profile_entirely_behind_refuses() {
    let raw = chain(
        vec![node(
            "circle",
            ProfileOp::Circle {
                center: [-5.0, 0.0],
                radius: 1.0,
            },
        )],
        0.0,
        ProfileAxisClosure::Material,
        1.0,
    );
    let error = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default())
        .err()
        .expect("no material on the positive side");
    assert!(
        error.to_string().contains("PROFILE_REVOLVE_AXIS"),
        "{error}"
    );
    // Across the axis a circle is a sphere: its other half reads as this one.
    let sphere = compile(&chain(
        vec![node(
            "circle",
            ProfileOp::Circle {
                center: [0.0, 0.0],
                radius: 2.0,
            },
        )],
        0.0,
        ProfileAxisClosure::Material,
        1.0,
    ));
    for point in [
        [0.0_f64, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [3.0, 0.0, 0.0],
        [-3.0, 0.0, 0.0],
    ] {
        let expected =
            (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt() - 2.0;
        assert!(
            (at(&sphere, point) - expected).abs() < TOLERANCE,
            "{point:?}"
        );
    }
}

#[test]
fn the_compiled_box_holds_the_whole_turn_and_identity_separates_every_lift() {
    let raw = chain(
        vec![polygon(
            "rectangle",
            &[[1.0, -1.0], [3.0, -1.0], [3.0, 2.0], [1.0, 2.0]],
        )],
        0.0,
        ProfileAxisClosure::Field,
        1.0,
    );
    let built = eas3l_compile::build_chain(&raw);
    let bounds = built.output_bbox();
    for axis in [0, 2] {
        assert!(
            bounds.min[axis] <= -3.0 && bounds.max[axis] >= 3.0,
            "{bounds:?}"
        );
    }
    assert!(bounds.min[1] <= -1.0 && bounds.max[1] >= 2.0, "{bounds:?}");
    let key = |raw: &RawChainDelta| {
        eas3l_compile::build_chain(raw).profile_plans[0]
            .as_ref()
            .unwrap()
            .content_key()
    };
    let mut moved = raw.clone();
    moved.profile_sources[0].lift = ProfileLift::Revolution {
        axis_u: 0.5,
        closure: ProfileAxisClosure::Field,
    };
    let mut closed = raw.clone();
    closed.profile_sources[0].lift = ProfileLift::Revolution {
        axis_u: 0.0,
        closure: ProfileAxisClosure::Material,
    };
    let mut extruded = raw.clone();
    extruded.profile_sources[0].lift = ProfileLift::Extrusion {
        depth: 1.0,
        offset: 0.0,
        cap_rounding: 0.0,
        cap_profile: 0,
        cap_smooth: 0.0,
    };
    let keys = [key(&raw), key(&moved), key(&closed), key(&extruded)];
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            assert_ne!(a.as_bytes(), b.as_bytes());
        }
    }
}

#[test]
fn the_wire_carries_both_closures() {
    use eas3l_esdl::EsdlEncode as _;
    for closure in [ProfileAxisClosure::Field, ProfileAxisClosure::Material] {
        let raw = chain(
            vec![node(
                "circle",
                ProfileOp::Circle {
                    center: [3.0, 0.0],
                    radius: 1.0,
                },
            )],
            0.25,
            closure,
            1.0,
        );
        let delta = eas3l_compile::SceneDelta {
            dirty: vec![raw],
            removed: vec![],
            full_resync: false,
        };
        let decoded = eas3l_esdl::decode_scene_delta(&delta.encode_esdl()).unwrap();
        assert_eq!(decoded, delta);
    }
}
