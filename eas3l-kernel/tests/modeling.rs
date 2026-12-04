use eas3l_kernel::modeling::*;
use eas3l_kernel::{CpuCompileOptions, CpuInputs};

fn primitive(id: &str, spec: PrimitiveSpec) -> Node {
    Node {
        id: id.into(),
        op: Operation::Primitive { primitive: spec },
    }
}
fn boolean(id: &str, left: &str, right: &str, operation: BooleanKind) -> Node {
    Node {
        id: id.into(),
        op: Operation::Boolean {
            left: left.into(),
            right: right.into(),
            operation,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
        },
    }
}
fn modifier(id: &str, child: &str, modifier: ModifierSpec) -> Node {
    Node {
        id: id.into(),
        op: Operation::Modifier {
            child: child.into(),
            modifier,
        },
    }
}
fn transform(id: &str, child: &str, matrix: Matrix4) -> Node {
    Node {
        id: id.into(),
        op: Operation::Transform {
            child: child.into(),
            matrix,
        },
    }
}
fn description(nodes: Vec<Node>, output: &str) -> ShapeDescription {
    ShapeDescription {
        version: 1,
        output_id: output.into(),
        nodes,
    }
}
fn shape(nodes: Vec<Node>, output: &str) -> Shape {
    Shape::new(description(nodes, output)).unwrap()
}
fn values(shape: &Shape, points: &[[f64; 3]]) -> Vec<f64> {
    shape
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .evaluator
        .evaluate_exact(points)
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 3e-6, "{a} != {b}");
}
fn translated(mut p: PrimitiveSpec, x: f64, y: f64, z: f64) -> PrimitiveSpec {
    p.matrix[12] = x;
    p.matrix[13] = y;
    p.matrix[14] = z;
    p
}
fn box_distance(p: [f64; 3], half: [f64; 3]) -> f64 {
    let q = [
        p[0].abs() - half[0],
        p[1].abs() - half[1],
        p[2].abs() - half[2],
    ];
    q[0].max(0.0).hypot(q[1].max(0.0)).hypot(q[2].max(0.0)) + q[0].max(q[1]).max(q[2]).min(0.0)
}

#[test]
fn natural_dimensions_are_native_and_have_independent_analytic_queries() {
    let fixtures = [
        (
            PrimitiveSpec::box_size([4.0, 6.0, 8.0]),
            [2.0, 3.0, 4.0],
            vec![([0.0, 0.0, 0.0], -2.0), ([3.0, 0.0, 0.0], 1.0)],
        ),
        (
            PrimitiveSpec::sphere(2.0),
            [2.0; 3],
            vec![([0.0; 3], -2.0), ([3.0, 0.0, 0.0], 1.0)],
        ),
        (
            PrimitiveSpec::cylinder(2.0, 6.0),
            [2.0, 2.0, 3.0],
            vec![
                ([0.0; 3], -2.0),
                ([3.0, 0.0, 0.0], 1.0),
                ([0.0, 0.0, 4.0], 1.0),
            ],
        ),
    ];
    for (spec, half, cases) in fixtures {
        let shape = shape(vec![primitive("p", spec)], "p");
        assert_eq!(
            shape.lower().unwrap().prims[0].half_extents,
            half.map(|v| v as f32)
        );
        let points = cases.iter().map(|v| v.0).collect::<Vec<_>>();
        for (actual, (_, expected)) in values(&shape, &points).into_iter().zip(cases) {
            near(actual, expected);
        }
    }
}

#[test]
fn nested_booleans_preserve_order_and_shared_sources_are_fresh_occurrences() {
    let a = primitive("a", PrimitiveSpec::sphere(0.6));
    let b = primitive("b", translated(PrimitiveSpec::sphere(0.6), 1.0, 0.0, 0.0));
    let c = primitive("c", translated(PrimitiveSpec::sphere(0.9), 0.5, 0.0, 0.0));
    let nested = shape(
        vec![
            a.clone(),
            b.clone(),
            c,
            boolean("cut", "b", "c", BooleanKind::Difference),
            boolean("root", "a", "cut", BooleanKind::Union),
        ],
        "root",
    );
    let points = [[-0.3, 0.0, 0.0], [1.7, 0.0, 0.0], [0.8, 0.0, 0.0]];
    for (p, actual) in points.into_iter().zip(values(&nested, &points)) {
        let da = p[0].abs() - 0.6;
        let db = (p[0] - 1.0).abs() - 0.6;
        let dc = (p[0] - 0.5).abs() - 0.9;
        near(actual, da.min(db.max(-dc)));
    }
    let shared = shape(
        vec![
            a,
            b,
            boolean("cut", "a", "b", BooleanKind::Difference),
            boolean("root", "cut", "a", BooleanKind::Union),
        ],
        "root",
    );
    let lowered = shared.lower_with_provenance().unwrap();
    assert_eq!(
        lowered
            .occurrences
            .iter()
            .map(|o| o.source_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b", "a"]
    );
    assert_ne!(
        lowered.occurrences[0].object_id,
        lowered.occurrences[2].object_id
    );
    assert_eq!(
        lowered.raw.modifier_ranges[2].1, 0,
        "reuse inherited another occurrence's modifiers"
    );
    for (p, actual) in points.into_iter().zip(values(&shared, &points)) {
        near(actual, p[0].abs() - 0.6);
    }
    assert_eq!(shared.lower().unwrap(), shared.lower().unwrap());
}

#[test]
fn solidify_before_and_after_difference_are_different_fields() {
    let nodes = vec![
        primitive("a", PrimitiveSpec::box_size([4.0; 3])),
        primitive("b", PrimitiveSpec::sphere(1.0)),
        boolean("cut", "a", "b", BooleanKind::Difference),
        modifier(
            "shell_cut",
            "cut",
            ModifierSpec::Solidify { thickness: 0.25 },
        ),
        modifier("shell", "a", ModifierSpec::Solidify { thickness: 0.25 }),
        boolean("cut_shell", "shell", "b", BooleanKind::Difference),
    ];
    near(
        values(&shape(nodes.clone(), "shell_cut"), &[[1.1, 0.0, 0.0]])[0],
        -0.1,
    );
    near(
        values(&shape(nodes, "cut_shell"), &[[1.1, 0.0, 0.0]])[0],
        0.65,
    );
}

#[test]
fn a_scope_wraps_prior_boolean_targets_but_not_later_folds() {
    let nodes = vec![
        primitive(
            "a",
            PrimitiveSpec::from_half_extents(AnalyticKind::Box, [1.5, 0.35, 2.0]),
        ),
        primitive(
            "b",
            translated(
                PrimitiveSpec::from_half_extents(AnalyticKind::Box, [0.4, 0.6, 1.0]),
                2.0,
                0.0,
                0.0,
            ),
        ),
        primitive("c", translated(PrimitiveSpec::sphere(0.5), 2.2, 0.2, 0.8)),
        boolean("union", "a", "b", BooleanKind::Union),
        modifier(
            "twist",
            "union",
            ModifierSpec::Twist {
                strength: 0.7,
                axis: Axis::Z,
                frame: identity_matrix(),
            },
        ),
        boolean("result", "twist", "c", BooleanKind::Difference),
    ];
    let shape = shape(nodes, "result");
    let points = (0..30)
        .map(|i| {
            [
                -1.0 + f64::from(i % 6) * 0.7,
                -0.8 + f64::from(i / 6) * 0.4,
                0.8,
            ]
        })
        .collect::<Vec<_>>();
    for (p, actual) in points.iter().zip(values(&shape, &points)) {
        let (s, c) = (0.7 * p[2]).sin_cos();
        let q = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
        let a = box_distance(q, [1.5, 0.35, 2.0]);
        let b = box_distance([q[0] - 2.0, q[1], q[2]], [0.4, 0.6, 1.0]);
        let cutter = (p[0] - 2.2).hypot(p[1] - 0.2).hypot(p[2] - 0.8) - 0.5;
        near(actual, a.min(b).max(-cutter));
    }
}

#[test]
fn typed_modifiers_move_frames_with_supported_rigid_groups() {
    let identity = identity_matrix();
    let specifications = vec![
        ModifierSpec::Solidify { thickness: 0.2 },
        ModifierSpec::Mirror {
            axes: [true, false, false],
            flipped: [false; 3],
            blend: 0.05,
            frame: identity,
        },
        ModifierSpec::Array {
            count: 3,
            offset: [3.0, 0.0, 0.0],
            blend: 0.0,
        },
        ModifierSpec::Twist {
            strength: 0.3,
            axis: Axis::Z,
            frame: identity,
        },
        ModifierSpec::Bend {
            strength: 0.2,
            axis: Axis::Z,
            limits: Some([-0.8, 0.9]),
            frame: identity,
        },
        ModifierSpec::Taper {
            amount: 0.3,
            axis: Axis::Z,
            frame: identity,
        },
        ModifierSpec::Bisect {
            frame: identity,
            blend: 0.1,
            profile: 0.0,
            smooth: 0.0,
        },
        ModifierSpec::Revolve {
            radius: 0.2,
            axis: Axis::Z,
            frame: identity,
        },
        ModifierSpec::Infill {
            pattern: InfillPattern::Gyroid,
            mode: InfillMode::Sheet,
            cell_size: [0.6, 0.8, 1.0],
            wall: 0.08,
            shell: 0.1,
            offset: 0.02,
            frame: identity,
        },
    ];
    // An eighth-turn around Z followed by translation. This rotates planes,
    // array offsets, pattern covectors and primitive poses, without rescaling.
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let movement = [
        c, c, 0.0, 0.0, -c, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, -2.0, 0.5, 1.0,
    ];
    let points = [
        [-0.6, 0.2, 0.3],
        [0.8, 0.3, 0.5],
        [1.4, -0.4, -0.3],
        [4.0, 0.0, 0.2],
    ];
    for spec in specifications {
        let (movement, moved) = if matches!(spec, ModifierSpec::Taper { .. }) {
            let mut translation = identity_matrix();
            translation[12..15].copy_from_slice(&[5.0, -2.0, 0.5]);
            (
                translation,
                points.map(|[x, y, z]| [5.0 + x, -2.0 + y, 0.5 + z]),
            )
        } else {
            (
                movement,
                points.map(|[x, y, z]| [5.0 + c * x - c * y, -2.0 + c * x + c * y, 0.5 + z]),
            )
        };
        let nodes = vec![
            primitive(
                "a",
                translated(
                    PrimitiveSpec::from_half_extents(AnalyticKind::Box, [1.3, 0.7, 1.0]),
                    0.9,
                    0.0,
                    0.0,
                ),
            ),
            modifier("modified", "a", spec.clone()),
            transform("moved", "modified", movement),
        ];
        let original = values(&shape(nodes.clone(), "modified"), &points);
        let transformed = values(&shape(nodes, "moved"), &moved);
        for (a, b) in original.iter().zip(transformed) {
            assert!((a - b).abs() < 5e-5, "{spec:?}: {a} != {b}");
        }
    }
}

#[test]
fn rotated_taper_groups_refuse_instead_of_changing_auto_bounds() {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    // Rotation around Y changes both the taper's axial interval and radial
    // reach if AUTO_BOUNDS is recomputed from a rotated world AABB.
    let rotation = [
        c, 0.0, -c, 0.0, 0.0, 1.0, 0.0, 0.0, c, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let inverse = [
        c, 0.0, c, 0.0, 0.0, 1.0, 0.0, 0.0, -c, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let nodes = vec![
        primitive("p", PrimitiveSpec::box_size([4.0, 2.0, 2.0])),
        modifier(
            "taper",
            "p",
            ModifierSpec::Taper {
                amount: 0.3,
                axis: Axis::Z,
                frame: identity_matrix(),
            },
        ),
        transform("rotated", "taper", rotation),
        transform("cancelled", "rotated", inverse),
    ];
    let rotated = shape(nodes.clone(), "rotated");
    assert_eq!(rotated.lower().unwrap_err().code, "UNSUPPORTED_TRANSFORM");
    assert_eq!(
        rotated
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .err()
            .unwrap()
            .code,
        "UNSUPPORTED_TRANSFORM"
    );
    let direct = values(&shape(nodes.clone(), "taper"), &[[0.5, 0.0, 0.4]]);
    let cancelled = values(&shape(nodes, "cancelled"), &[[0.5, 0.0, 0.4]]);
    near(direct[0], cancelled[0]);

    // A directly authored rotated taper frame keeps its established native
    // meaning. It is only relocation of an existing tapered group we refuse.
    let direct = shape(
        vec![
            primitive("p", PrimitiveSpec::box_size([4.0, 2.0, 2.0])),
            modifier(
                "taper",
                "p",
                ModifierSpec::Taper {
                    amount: 0.3,
                    axis: Axis::Z,
                    frame: rotation,
                },
            ),
        ],
        "taper",
    );
    assert!(values(&direct, &[[0.5, 0.0, 0.4]])[0].is_finite());
}

#[test]
fn infill_covectors_are_narrowed_only_after_frequency_resolution() {
    let (s, c) = 0.37_f64.sin_cos();
    let frame = [
        c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let cells = [0.23, 0.31, 1.7];
    let shape = shape(
        vec![
            primitive("p", PrimitiveSpec::box_size([2.0; 3])),
            modifier(
                "infill",
                "p",
                ModifierSpec::Infill {
                    pattern: InfillPattern::Gyroid,
                    mode: InfillMode::Sheet,
                    cell_size: cells,
                    wall: 0.08,
                    shell: 0.0,
                    offset: 0.0,
                    frame,
                },
            ),
        ],
        "infill",
    );
    let raw = shape.lower().unwrap();
    let slot = raw.modifiers[0].slot_entry.unwrap();
    for (i, axis) in [slot.axis_x, slot.axis_y, slot.axis_z]
        .into_iter()
        .enumerate()
    {
        let frequency = std::f64::consts::TAU / cells[i];
        for j in 0..3 {
            assert_eq!(
                axis[j].to_bits(),
                ((frame[i * 4 + j] * frequency) as f32).to_bits()
            );
        }
    }
}

#[test]
fn all_fixed_parameter_kinds_compile_without_blender_payloads() {
    for kind in [
        AnalyticKind::Sphere,
        AnalyticKind::Box,
        AnalyticKind::Cylinder,
        AnalyticKind::Cone,
        AnalyticKind::Torus,
        AnalyticKind::Capsule,
        AnalyticKind::Prism,
        AnalyticKind::Trapezoid,
        AnalyticKind::Oblong,
    ] {
        let mut spec = PrimitiveSpec::from_half_extents(kind, [2.0, 1.0, 3.0]);
        spec.shape_param = if kind == AnalyticKind::Prism {
            5.0
        } else {
            0.5
        };
        let shape = shape(vec![primitive("p", spec)], "p");
        assert!(values(&shape, &[[0.0; 3], [4.0, 0.0, 0.0]])
            .iter()
            .all(|v| v.is_finite()));
    }
}

#[test]
fn graphs_validate_disconnected_nodes_and_refuse_unsafe_compositions() {
    let p = primitive("p", PrimitiveSpec::sphere(1.0));
    let missing = description(
        vec![p.clone(), boolean("bad", "p", "absent", BooleanKind::Union)],
        "p",
    );
    assert_eq!(Shape::new(missing).unwrap_err().code, "MISSING_INPUT");
    let cycle = description(
        vec![
            p.clone(),
            transform("x", "y", identity_matrix()),
            transform("y", "x", identity_matrix()),
        ],
        "p",
    );
    assert_eq!(Shape::new(cycle).unwrap_err().code, "CYCLE");
    assert_eq!(
        Shape::new(description(vec![p.clone(), p.clone()], "p"))
            .unwrap_err()
            .code,
        "DUPLICATE_ID"
    );
    let mut hard = boolean("hard", "p", "p", BooleanKind::Union);
    if let Operation::Boolean { blend, .. } = &mut hard.op {
        *blend = 0.2;
    }
    assert_eq!(
        Shape::new(description(vec![p, hard], "hard"))
            .unwrap_err()
            .code,
        "INVALID_PARAMETER"
    );
}

#[test]
fn invalid_dimensions_transforms_and_float_overflow_are_errors() {
    for mut spec in [
        PrimitiveSpec::sphere(-1.0),
        PrimitiveSpec::box_size([0.0, 1.0, 1.0]),
        PrimitiveSpec::sphere(f64::NAN),
        PrimitiveSpec::sphere(1e100),
    ] {
        assert!(Shape::new(description(vec![primitive("p", spec.clone())], "p")).is_err());
        spec.radius = Some(1.0);
        spec.size = Some([2.0; 3]);
        assert_eq!(
            Shape::new(description(vec![primitive("p", spec)], "p"))
                .unwrap_err()
                .code,
            "INVALID_DIMENSIONS"
        );
    }
    let p = primitive("p", PrimitiveSpec::sphere(1.0));
    for (entry, value) in [(0, 2.0), (4, 0.3), (0, -1.0), (12, f64::INFINITY)] {
        let mut m = identity_matrix();
        m[entry] = value;
        assert!(Shape::new(description(vec![p.clone(), transform("t", "p", m)], "t")).is_err());
    }
    let mut huge = PrimitiveSpec::sphere(f64::from(f32::MAX) * 0.2);
    huge.matrix[12] = f64::from(f32::MAX) * 0.9;
    assert!(Shape::new(description(vec![primitive("p", huge)], "p"))
        .unwrap()
        .lower()
        .is_err());
    let mut singular = PrimitiveSpec::sphere(1.0);
    singular.matrix[0] = 0.0;
    assert_eq!(
        Shape::new(description(vec![primitive("p", singular)], "p"))
            .unwrap_err()
            .code,
        "INVALID_TRANSFORM"
    );
}

#[test]
fn expanded_dags_and_real_vm_scope_budgets_never_return_partial_objects() {
    let mut nodes = vec![primitive("p", PrimitiveSpec::sphere(1.0))];
    let mut previous = "p".to_owned();
    for i in 0..9 {
        let id = format!("b{i}");
        nodes.push(boolean(&id, &previous, &previous, BooleanKind::Union));
        previous = id;
    }
    assert_eq!(
        Shape::new(description(nodes, &previous)).unwrap_err().code,
        "CAPACITY"
    );
    let mut nodes = vec![primitive("p", PrimitiveSpec::box_size([2.0; 3]))];
    let mut previous = "p".to_owned();
    for i in 0..17 {
        let id = format!("t{i}");
        nodes.push(modifier(
            &id,
            &previous,
            ModifierSpec::Twist {
                strength: 0.1,
                axis: Axis::Z,
                frame: identity_matrix(),
            },
        ));
        previous = id;
    }
    let source = shape(nodes, &previous);
    assert_eq!(source.lower().unwrap().modifiers.len(), 17);
    assert!(source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .is_err());
}

#[test]
fn serde_contract_is_strict_and_shape_owns_immutable_instructions() {
    let packet = r#"{"version":1,"output_id":"p","nodes":[{"id":"p","op":{"kind":"PRIMITIVE","primitive":{"kind":"CYLINDER","radius":2,"height":6}}}]}"#;
    let description: ShapeDescription = serde_json::from_str(packet).unwrap();
    let shape = Shape::new(description.clone()).unwrap();
    let mut external = description;
    external.output_id = "changed".into();
    assert_eq!(shape.description().output_id, "p");
    assert_eq!(
        shape.lower().unwrap().prims[0].half_extents,
        [2.0, 2.0, 3.0]
    );
    assert!(serde_json::from_str::<ShapeDescription>(
        &packet.replace("\"radius\":2", "\"radius\":true")
    )
    .is_err());
    assert!(serde_json::from_str::<ShapeDescription>(
        &packet.replace("\"radius\":2", "\"radius\":2,\"typo\":1")
    )
    .is_err());
    assert_eq!(
        serde_json::from_str::<ShapeDescription>(
            &serde_json::to_string(shape.description()).unwrap()
        )
        .unwrap(),
        *shape.description()
    );
}

fn hard_array(count: u32, offset: [f64; 3]) -> ModifierSpec {
    ModifierSpec::Array {
        count,
        offset,
        blend: 0.0,
    }
}
fn inside_bounds(compiled: &eas3l_kernel::CompiledCpuChain, p: [f64; 3]) {
    let [minimum, maximum] = compiled.bounds.expect("the fixture has finite support");
    for (axis, coordinate) in p.into_iter().enumerate() {
        assert!(
            coordinate >= minimum[axis] && coordinate <= maximum[axis],
            "inside point {p:?} escaped {:?}..{:?}",
            minimum,
            maximum
        );
    }
}

#[test]
fn capsule_and_cap_ratios_validate_physical_reach_before_lowering() {
    let invalid = PrimitiveSpec::from_half_extents(AnalyticKind::Capsule, [1.0, 1.0, 0.25]);
    assert_eq!(
        Shape::new(description(vec![primitive("p", invalid)], "p"))
            .unwrap_err()
            .code,
        "INVALID_DIMENSIONS"
    );
    for height in [1.0, 2.0] {
        let source = shape(
            vec![primitive(
                "p",
                PrimitiveSpec::from_half_extents(AnalyticKind::Capsule, [1.0, 1.0, height]),
            )],
            "p",
        );
        let compiled = source
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        let inside = [0.0, 0.0, height - 0.25];
        near(compiled.evaluator.evaluate_exact(&[inside])[0], -0.25);
        inside_bounds(&compiled, inside);
        let [minimum, maximum] = compiled.bounds.unwrap();
        assert!(maximum[2] >= height && minimum[2] <= -height);
        assert!(
            compiled
                .evaluator
                .evaluate_exact(&[[0.0, 0.0, height + 0.5]])[0]
                > 0.0
        );
    }
    for kind in [AnalyticKind::Cone, AnalyticKind::Trapezoid] {
        for ratio in [-0.1, 1.0001, 2.0] {
            let mut spec = PrimitiveSpec::from_half_extents(kind, [1.0; 3]);
            spec.shape_param = ratio;
            assert_eq!(
                Shape::new(description(vec![primitive("p", spec)], "p"))
                    .unwrap_err()
                    .code,
                "INVALID_DIMENSIONS"
            );
        }
        for ratio in [0.0, 0.5, 1.0] {
            let mut spec = PrimitiveSpec::from_half_extents(kind, [1.0; 3]);
            spec.shape_param = ratio;
            let compiled = shape(vec![primitive("p", spec)], "p")
                .compile(CpuCompileOptions::default(), CpuInputs::default())
                .unwrap();
            let inside = [0.0, 0.0, -0.5];
            assert!(compiled.evaluator.evaluate_exact(&[inside])[0] < 0.0);
            inside_bounds(&compiled, inside);
            assert!(compiled.evaluator.evaluate_exact(&[[1.5, 0.0, 0.75]])[0] > 0.0);
        }
    }
}

#[test]
fn accepted_fixed_kinds_keep_sampled_material_in_the_published_bounds() {
    let points = (-8..=8)
        .flat_map(|x| {
            (-6..=6).flat_map(move |y| {
                (-10..=10)
                    .map(move |z| [f64::from(x) * 0.5, f64::from(y) * 0.5, f64::from(z) * 0.5])
            })
        })
        .collect::<Vec<_>>();
    for kind in [
        AnalyticKind::Sphere,
        AnalyticKind::Box,
        AnalyticKind::Cylinder,
        AnalyticKind::Cone,
        AnalyticKind::Torus,
        AnalyticKind::Capsule,
        AnalyticKind::Prism,
        AnalyticKind::Trapezoid,
        AnalyticKind::Oblong,
    ] {
        for taper in [0.0, 0.75] {
            let mut spec = PrimitiveSpec::from_half_extents(kind, [2.0, 1.0, 3.0]);
            spec.shape_param = if kind == AnalyticKind::Prism {
                5.0
            } else {
                0.5
            };
            spec.rounding = 0.1;
            spec.bevel = 0.15;
            spec.taper = taper;
            let compiled = shape(vec![primitive("p", spec)], "p")
                .compile(CpuCompileOptions::default(), CpuInputs::default())
                .unwrap();
            let distances = compiled.evaluator.evaluate_exact(&points);
            let mut material = false;
            for (point, distance) in points.iter().zip(distances) {
                assert!(distance.is_finite(), "{kind:?}");
                if distance < 0.0 {
                    inside_bounds(&compiled, *point);
                    material = true;
                }
            }
            assert!(material, "{kind:?} yielded no sampled material");
        }
    }
}

#[test]
fn hard_arrays_include_displaced_originals_and_tiny_spaced_copies() {
    for (radius, center, count, step) in [(0.1, 100.0, 16_u32, 1.0), (1e-5, 0.0, 3_u32, 5e-5)] {
        let source = shape(
            vec![
                primitive(
                    "p",
                    translated(PrimitiveSpec::sphere(radius), center, 0.0, 0.0),
                ),
                modifier("array", "p", hard_array(count, [step, 0.0, 0.0])),
            ],
            "array",
        );
        let lowered = source.lower_with_provenance().unwrap();
        assert_eq!(lowered.raw.prims.len(), 1);
        assert_eq!(lowered.raw.modifiers.len(), 1);
        let array = &lowered.raw.modifiers[0];
        assert_eq!(
            array.modifier_type,
            eas3l_kernel::schema::modifiers::MOD_FIELD_ARRAY as i32
        );
        assert_eq!(array.slot_entry.as_ref().unwrap().flags, count as i32);
        assert_eq!(lowered.occurrences.len(), 1);
        assert_eq!(lowered.occurrences[0].source_id, "p");
        let compiled = source
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        for copy in 0..count {
            let point = [center + f64::from(copy) * step, 0.0, 0.0];
            let distance = compiled.evaluator.evaluate_exact(&[point])[0];
            assert!(
                distance < -0.9 * radius,
                "copy {copy} missing: {point:?} -> {distance}"
            );
            inside_bounds(&compiled, point);
        }
        assert!(
            compiled.evaluator.evaluate_exact(&[[
                center + f64::from(count - 1) * step + 2.0 * radius,
                0.0,
                0.0
            ]])[0]
                > 0.0
        );
    }
}

#[test]
fn hard_arrays_copy_complete_composed_fields_and_their_modifier_frames() {
    let mut nodes = vec![
        primitive("box", PrimitiveSpec::box_size([2.0; 3])),
        primitive("hole", PrimitiveSpec::sphere(0.4)),
        boolean("cut", "box", "hole", BooleanKind::Difference),
        modifier("shell", "cut", ModifierSpec::Solidify { thickness: 0.2 }),
        modifier("array", "shell", hard_array(3, [2.5, 0.0, 0.0])),
    ];
    let source = shape(nodes.clone(), "array");
    let compiled = source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let points = (0..45)
        .map(|i| [-0.8 + f64::from(i) * 0.16, 0.1, 0.2])
        .collect::<Vec<_>>();
    for (point, actual) in points
        .iter()
        .zip(compiled.evaluator.evaluate_exact(&points))
    {
        let expected = (0..3)
            .map(|copy| {
                let p = [point[0] - f64::from(copy) * 2.5, point[1], point[2]];
                let d = box_distance(p, [1.0; 3]).max(-(p[0].hypot(p[1]).hypot(p[2]) - 0.4));
                d.max(-(d + 0.2))
            })
            .fold(f64::INFINITY, f64::min);
        near(actual, expected);
        if actual < 0.0 {
            inside_bounds(&compiled, *point);
        }
    }
    // A periodic child's own pattern frame must move with each complete copy.
    nodes.push(modifier(
        "filled",
        "cut",
        ModifierSpec::Infill {
            pattern: InfillPattern::Gyroid,
            mode: InfillMode::Sheet,
            cell_size: [0.7, 0.9, 0.8],
            wall: 0.15,
            shell: 0.0,
            offset: 0.02,
            frame: identity_matrix(),
        },
    ));
    nodes.push(modifier(
        "filled_array",
        "filled",
        hard_array(3, [2.5, 0.0, 0.0]),
    ));
    let child = shape(nodes.clone(), "filled")
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let repeated = values(&shape(nodes, "filled_array"), &points);
    let mut expected = vec![f64::INFINITY; points.len()];
    for copy in 0..3 {
        let translated = points
            .iter()
            .map(|p| [p[0] - f64::from(copy) * 2.5, p[1], p[2]])
            .collect::<Vec<_>>();
        for (expected, actual) in expected
            .iter_mut()
            .zip(child.evaluator.evaluate_exact(&translated))
        {
            *expected = expected.min(actual);
        }
    }
    for (actual, expected) in repeated.into_iter().zip(expected) {
        near(actual, expected);
    }
}

#[test]
fn nested_arrays_keep_authored_sources_and_defer_tape_capacity_to_compilation() {
    let nodes = vec![
        primitive("p", PrimitiveSpec::sphere(0.1)),
        modifier("inner", "p", hard_array(16, [1.0, 0.0, 0.0])),
        modifier("outer", "inner", hard_array(16, [0.0, 2.0, 0.0])),
    ];
    let lowered = shape(nodes.clone(), "outer")
        .lower_with_provenance()
        .unwrap();
    assert_eq!(lowered.raw.prims.len(), 1);
    assert_eq!(lowered.raw.modifiers.len(), 2);
    assert_eq!(
        lowered
            .occurrences
            .iter()
            .map(|o| o.object_id)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        1
    );
    let mut oversized = nodes.clone();
    oversized[2] = modifier("outer", "inner", hard_array(u32::MAX, [0.0, 2.0, 0.0]));
    assert_eq!(
        Shape::new(description(oversized, "outer"))
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    for (child_depth, unary) in [(40, true), (130, false)] {
        let mut nodes = vec![primitive("p", PrimitiveSpec::sphere(0.1))];
        let mut previous = "p".to_owned();
        for i in 0..child_depth {
            let id = format!("n{i}");
            nodes.push(if unary {
                modifier(&id, &previous, ModifierSpec::Solidify { thickness: 0.01 })
            } else {
                transform(&id, &previous, identity_matrix())
            });
            previous = id;
        }
        nodes.push(modifier(
            "array",
            &previous,
            hard_array(128, [1.0, 0.0, 0.0]),
        ));
        // Array no longer multiplies authoring graph size. Its complete VM
        // expansion is admitted separately, when compilation is requested.
        let source = Shape::new(description(nodes, "array")).unwrap();
        assert_eq!(source.lower().unwrap().prims.len(), 1);
        let compiled = source.compile(CpuCompileOptions::default(), CpuInputs::default());
        if unary {
            assert_eq!(
                compiled
                    .err()
                    .expect("complete expanded tape exceeded instruction capacity")
                    .code,
                "CAPACITY"
            );
        } else {
            // Identity transforms are absorbed into source placement and add
            // no tape operations; their graph depth is still validated.
            for d in compiled
                .unwrap()
                .evaluator
                .try_evaluate_exact(&[[0.0; 3], [127.0, 0.0, 0.0]])
                .unwrap()
            {
                assert!(d < 0.0);
            }
        }
    }
    let nodes = vec![
        primitive("p", PrimitiveSpec::sphere(0.1)),
        modifier(
            "array",
            "p",
            hard_array(2, [f64::from(f32::MAX) * 0.75, 0.0, 0.0]),
        ),
        transform("moved", "array", {
            let mut matrix = identity_matrix();
            matrix[12] = f64::from(f32::MAX) * 0.75;
            matrix
        }),
    ];
    let compiled =
        shape(nodes, "moved").compile(CpuCompileOptions::default(), CpuInputs::default());
    assert!(
        compiled.is_err(),
        "composed array support overflow was accepted: {:?}",
        compiled.as_ref().map(|v| v.bounds)
    );
}

#[test]
fn typed_arrays_reject_negative_blending_and_obsolete_fold_origin() {
    for blend in [-0.1, -f64::MIN_POSITIVE] {
        let nodes = vec![
            primitive("p", PrimitiveSpec::sphere(1.0)),
            modifier(
                "array",
                "p",
                ModifierSpec::Array {
                    count: 2,
                    offset: [1.0, 0.0, 0.0],
                    blend,
                },
            ),
        ];
        assert_eq!(
            Shape::new(description(nodes, "array")).unwrap_err().code,
            "INVALID_PARAMETER"
        );
    }
    let source = shape(
        vec![
            primitive("p", PrimitiveSpec::sphere(1.0)),
            modifier("array", "p", hard_array(2, [1.0, 0.0, 0.0])),
        ],
        "array",
    );
    let mut packet = serde_json::to_value(source.description()).unwrap();
    packet["nodes"][1]["op"]["modifier"]["origin"] = serde_json::json!([0.0, 0.0, 0.0]);
    assert!(serde_json::from_value::<ShapeDescription>(packet).is_err());
}

#[test]
fn affine_leaf_inverse_must_remain_invertible_in_the_field_representation() {
    let mut spec = PrimitiveSpec::sphere(1.0);
    spec.matrix = [
        1.0,
        1.0,
        0.0,
        0.0,
        1.0,
        1.0 + 1e-8,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let error = Shape::new(description(vec![primitive("p", spec)], "p")).unwrap_err();
    assert_eq!(error.code, "INVALID_TRANSFORM");
    assert!(error.message.contains("f32"));
    let mut spec = PrimitiveSpec::sphere(1.0);
    spec.matrix[4] = 0.25;
    let compiled = shape(vec![primitive("p", spec)], "p")
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let inside = [0.45, 0.2, 0.1];
    assert!(compiled.evaluator.evaluate_exact(&[inside])[0] < 0.0);
    inside_bounds(&compiled, inside);
    assert!(compiled.evaluator.evaluate_exact(&[[10.0, 10.0, 0.0]])[0] > 0.0);
}

// Independent active-set minimization of sum(w*d) + k/2*(sum(w*w)-1)
// subject to w>=0 and sum(w)=1. This does not call the VM's simplex helper.
fn symmetric_union(distances: &[f64], width: f64) -> f64 {
    let mut sorted = distances.to_vec();
    sorted.sort_by(f64::total_cmp);
    if width < f64::from(f32::from_bits(0x38d1_b717)) || sorted.len() == 1 {
        return sorted[0];
    }
    let mut sum = 0.0;
    for (i, distance) in sorted.iter().enumerate() {
        sum += distance;
        let active = i + 1;
        let threshold = (sum + width) / active as f64;
        if active == sorted.len() || sorted[active] >= threshold {
            let mut value = -0.5 * width;
            for d in &sorted[..active] {
                let weight = (threshold - d) / width;
                value += weight * d + 0.5 * width * weight * weight;
            }
            return value;
        }
    }
    unreachable!("the full set always has a simplex minimizer")
}

#[test]
fn typed_field_arrays_smooth_complete_values_once_for_two_three_and_sixteen_copies() {
    let width = 0.4;
    let encoded_width = f64::from(width as f32);
    for count in [1, 2, 3, 16] {
        let source = shape(
            vec![
                primitive("p", PrimitiveSpec::box_size([128.0, 2.0, 2.0])),
                modifier(
                    "repeat",
                    "p",
                    ModifierSpec::Array {
                        count,
                        offset: [0.03125, 0.0, 0.0],
                        blend: width,
                    },
                ),
            ],
            "repeat",
        );
        let raw = source.lower().unwrap();
        assert_eq!(raw.prims.len(), 1);
        assert_eq!(raw.modifiers.len(), 1);
        assert_eq!(raw.modifiers[0].blend.to_bits(), (width as f32).to_bits());
        let compiled = source
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        assert!(compiled.evaluator.has_checked_tape_ops());
        let points = [[0.0, 0.0, 1.2], [63.95, 1.2, 1.1], [64.2, 0.5, 0.0]];
        for (p, actual) in points
            .into_iter()
            .zip(compiled.evaluator.try_evaluate_exact(&points).unwrap())
        {
            let d = (0..count)
                .map(|j| {
                    box_distance(
                        [p[0] - f64::from(j) * 0.03125, p[1], p[2]],
                        [64.0, 1.0, 1.0],
                    )
                })
                .collect::<Vec<_>>();
            near(actual, symmetric_union(&d, encoded_width));
        }
        let equal = compiled
            .evaluator
            .try_evaluate_exact(&[[0.0, 0.0, 1.2]])
            .unwrap()[0];
        near(
            equal,
            0.2 - 0.5 * encoded_width * (1.0 - 1.0 / f64::from(count)),
        );
        if count >= 3 {
            // An ordered sequence of pairwise smooth unions is a different
            // operation; equal-valued contributors expose that substitution.
            let mut pairwise = 0.2;
            for _ in 1..count {
                pairwise = symmetric_union(&[pairwise, 0.2], encoded_width);
            }
            assert!((equal - pairwise).abs() > 0.005);
        }
    }
}

#[test]
fn typed_field_array_two_box_difference_preserves_order_before_and_after_replay() {
    let mut nodes = vec![
        primitive("block", PrimitiveSpec::box_size([2.0; 3])),
        primitive(
            "cutter",
            translated(PrimitiveSpec::box_size([0.6, 3.0, 3.0]), 0.7, 0.0, 0.0),
        ),
        boolean("cut", "block", "cutter", BooleanKind::Difference),
        modifier("repeat", "cut", hard_array(3, [3.0, 0.0, 0.0])),
        modifier(
            "after",
            "repeat",
            ModifierSpec::Solidify { thickness: 0.125 },
        ),
    ];
    let repeated = shape(nodes.clone(), "repeat");
    let lowered = repeated.lower_with_provenance().unwrap();
    assert_eq!(lowered.raw.prims.len(), 2);
    assert_eq!(lowered.raw.modifiers.len(), 2);
    assert_eq!(
        lowered
            .occurrences
            .iter()
            .map(|o| o.source_id.as_str())
            .collect::<Vec<_>>(),
        ["block", "cutter"]
    );
    assert_eq!(
        lowered
            .occurrences
            .iter()
            .map(|o| o.object_id.0)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(
        lowered.raw.modifiers[0].modifier_type,
        eas3l_schema::modifiers::MOD_BOOLEAN as i32
    );
    assert_eq!(
        lowered.raw.modifiers[1].modifier_type,
        eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32
    );
    let points = (0..75)
        .map(|i| [-1.5 + f64::from(i) * 0.125, 0.25, 0.0])
        .collect::<Vec<_>>();
    let after = shape(nodes.clone(), "after");
    for ((p, actual), shell) in points
        .iter()
        .zip(values(&repeated, &points))
        .zip(values(&after, &points))
    {
        let expected = (0..3)
            .map(|j| {
                let q = [p[0] - f64::from(j) * 3.0, p[1], p[2]];
                box_distance(q, [1.0; 3])
                    .max(-box_distance([q[0] - 0.7, q[1], q[2]], [0.3, 1.5, 1.5]))
            })
            .fold(f64::INFINITY, f64::min);
        near(actual, expected);
        near(shell, expected.max(-(expected + 0.125)));
    }
    nodes[3] = modifier("repeat", "cut", hard_array(1_000_000, [3.0, 0.0, 0.0]));
    let over_budget = shape(nodes, "repeat");
    let before = over_budget.description().clone();
    assert_eq!(over_budget.lower().unwrap().prims.len(), 2);
    let error = over_budget
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .err()
        .expect("complete tape must refuse");
    assert_eq!(error.code, "CAPACITY");
    assert_eq!(*over_budget.description(), before);
    assert_eq!(repeated.lower().unwrap(), lowered.raw);
}

#[test]
fn typed_field_array_outer_pose_maps_spacing_and_keeps_affine_leaf_frames() {
    let mut leaf = PrimitiveSpec::box_size([1.0, 0.7, 1.3]);
    leaf.matrix = [
        -1.5, 0.0, 0.0, 0.0, 0.25, 0.75, 0.0, 0.0, 0.0, 0.1, 1.25, 0.0, 0.2, -0.3, 0.4, 1.0,
    ];
    let mut context = identity_matrix();
    // Exactly representable proper quarter-turn followed by translation.
    context[0] = 0.0;
    context[1] = 1.0;
    context[4] = -1.0;
    context[5] = 0.0;
    context[12] = 12.0;
    context[13] = -5.0;
    context[14] = 2.0;
    let nodes = vec![
        primitive("p", leaf),
        modifier("repeat", "p", hard_array(3, [2.0, -0.5, 0.25])),
        transform("placed", "repeat", context),
    ];
    let base = shape(nodes.clone(), "p")
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let placed = shape(nodes, "placed");
    let raw = placed.lower().unwrap();
    assert_eq!(raw.prims.len(), 1);
    assert_eq!(
        raw.modifiers[0].slot_entry.as_ref().unwrap().axis_x,
        [0.5, 2.0, 0.25, 0.0]
    );
    let local = [
        [0.3, 0.2, 0.1],
        [1.0, -0.2, 0.4],
        [4.2, -0.3, 0.6],
        [-1.0, 0.4, -0.5],
    ];
    let world = local.map(|p| [12.0 - p[1], -5.0 + p[0], 2.0 + p[2]]);
    let compiled = placed
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    for (p, actual) in local
        .into_iter()
        .zip(compiled.evaluator.try_evaluate_exact(&world).unwrap())
    {
        let copies = (0..3)
            .map(|j| {
                [
                    p[0] - f64::from(j) * 2.0,
                    p[1] + f64::from(j) * 0.5,
                    p[2] - f64::from(j) * 0.25,
                ]
            })
            .collect::<Vec<_>>();
        let expected = base
            .evaluator
            .try_evaluate_exact(&copies)
            .unwrap()
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        near(actual, expected);
    }
    let mut unsupported = identity_matrix();
    unsupported[0] = -2.0;
    assert_eq!(
        Shape::new(description(
            vec![
                primitive("p", PrimitiveSpec::sphere(1.0)),
                transform("bad", "p", unsupported)
            ],
            "bad"
        ))
        .unwrap_err()
        .code,
        "UNSUPPORTED_TRANSFORM"
    );
}

#[test]
fn nested_field_arrays_replay_the_complete_inner_value_and_refuse_register_overflow() {
    let nodes = vec![
        primitive("p", PrimitiveSpec::sphere(0.4)),
        modifier("inner", "p", hard_array(3, [2.0, 0.0, 0.0])),
        modifier("outer", "inner", hard_array(2, [0.0, 3.0, 0.0])),
    ];
    let source = shape(nodes, "outer");
    let compiled = source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let points = [
        [0.0, 0.0, 0.0],
        [2.0, 3.0, 0.0],
        [4.4, 3.0, 0.2],
        [1.0, 1.0, 0.0],
    ];
    for (p, actual) in points
        .into_iter()
        .zip(compiled.evaluator.try_evaluate_exact(&points).unwrap())
    {
        let mut expected = f64::INFINITY;
        for outer in 0..2 {
            for inner in 0..3 {
                expected = expected.min(
                    (p[0] - f64::from(inner) * 2.0)
                        .hypot(p[1] - f64::from(outer) * 3.0)
                        .hypot(p[2])
                        - 0.4,
                );
            }
        }
        near(actual, expected);
    }
    let smoothing = |count| {
        shape(
            vec![
                primitive("p", PrimitiveSpec::sphere(0.4)),
                modifier(
                    "repeat",
                    "p",
                    ModifierSpec::Array {
                        count,
                        offset: [0.1, 0.0, 0.0],
                        blend: 1.0,
                    },
                ),
            ],
            "repeat",
        )
    };
    // The graph stays tiny. Sixteen live N-way values are the actual VM wall,
    // rather than a multiplied source count in description validation.
    let rejected = smoothing(17);
    let before = rejected.lower().unwrap();
    assert_eq!(before.prims.len(), 1);
    assert_eq!(
        rejected
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .err()
            .expect("17-way smooth tape cannot fit")
            .code,
        "CAPACITY"
    );
    assert_eq!(rejected.lower().unwrap(), before);
    assert!(smoothing(16)
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .is_ok());
}

#[test]
fn field_array_reuses_grid_and_checked_screw_sources_without_narrowing_cpu_rows() {
    use sources::*;
    use std::sync::Arc;
    let samples: Arc<[f32]> = vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0].into();
    let grid = Arc::new(
        GridAsset::new(
            42,
            [2; 3],
            [-2.0; 3],
            2.0,
            samples.clone(),
            SourceBounds {
                center: [0.0; 3],
                half_extents: [1.0; 3],
            },
        )
        .unwrap(),
    );
    let assets = SourceAssets::new([("authored-grid".into(), grid.clone())]).unwrap();
    let mesh = SourceSpec::new(SourceInput::Mesh {
        asset_id: "authored-grid".into(),
        scale: [1.0; 3],
        offset: [0.0; 3],
    });
    let mut screw = SourceSpec::new(SourceInput::Screw {
        core_radius: 1.0,
        thread_depth: 0.1,
        pitch: 0.3,
        length: 1.0,
        bevel: 0.05,
        thread_profile: ThreadProfile::Triangle,
        left_handed: false,
        centered: true,
    });
    // Reflected/sheared source placement remains source-owned; the outer
    // Array supplies translations only and cannot alter its checked rows.
    screw.matrix[0] = -1.0;
    screw.matrix[4] = 0.125;
    let mut placement = identity_matrix();
    placement[0] = 0.0;
    placement[1] = 1.0;
    placement[4] = -1.0;
    placement[5] = 0.0;
    placement[12] = 2.0;
    placement[13] = -4.0;
    let nodes = vec![
        Node {
            id: "mesh".into(),
            op: Operation::Source { source: mesh },
        },
        Node {
            id: "thread".into(),
            op: Operation::Source { source: screw },
        },
        boolean("combined", "mesh", "thread", BooleanKind::Union),
        modifier("repeat", "combined", hard_array(3, [3.0, 0.0, 0.0])),
        transform("placed", "repeat", placement),
    ];
    let source = Shape::new_with_assets(description(nodes.clone(), "placed"), &assets).unwrap();
    let intrinsic = source.resolved_source("thread").unwrap();
    let certificate = intrinsic.checked_curve().unwrap();
    let lowered = source.lower_with_provenance().unwrap();
    assert_eq!(lowered.raw.prims.len(), 2);
    assert_eq!(lowered.raw.curve_splines.len(), 1);
    assert_eq!(lowered.required_grids.len(), 1);
    assert!(Arc::ptr_eq(&lowered.required_grids[&42], &samples));
    assert!(Arc::ptr_eq(
        source.source_assets().grid("authored-grid").unwrap(),
        &grid
    ));
    assert!(Arc::ptr_eq(
        lowered.checked_curves[1].as_ref().unwrap(),
        &certificate
    ));
    let exact_cpu_rows = certificate.screw_cpu_rows().unwrap();
    assert!(Arc::ptr_eq(
        intrinsic.cpu_rows.as_ref().unwrap(),
        exact_cpu_rows
    ));
    assert!(exact_cpu_rows
        .iter()
        .zip(certificate.gpu_rows().iter())
        .any(|(cpu, gpu)| cpu
            .iter()
            .zip(gpu)
            .any(|(a, b)| a.to_bits() != f64::from(*b).to_bits())));
    assert_eq!(
        lowered
            .occurrences
            .iter()
            .map(|o| o.source_id.as_str())
            .collect::<Vec<_>>(),
        ["mesh", "thread"]
    );
    let child = Shape::new_with_assets(description(nodes, "combined"), &assets)
        .unwrap()
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let points = [
        [0.5, 0.2, 0.0],
        [3.8, 0.1, 0.2],
        [6.9, 0.1, -0.1],
        [1.5, 1.2, 0.3],
    ];
    let repeated = source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let world_points = points.map(|p| [2.0 - p[1], -4.0 + p[0], p[2]]);
    for (p, actual) in points.into_iter().zip(
        repeated
            .evaluator
            .try_evaluate_exact(&world_points)
            .unwrap(),
    ) {
        let copies = (0..3)
            .map(|j| [p[0] - f64::from(j) * 3.0, p[1], p[2]])
            .collect::<Vec<_>>();
        let expected = child
            .evaluator
            .try_evaluate_exact(&copies)
            .unwrap()
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        near(actual, expected);
    }
}

#[cfg(feature = "esdl")]
#[test]
fn typed_field_array_esdl_keeps_unique_sources_and_the_same_complete_smooth_field() {
    let source = shape(
        vec![
            primitive("block", PrimitiveSpec::box_size([2.0; 3])),
            primitive(
                "cutter",
                translated(PrimitiveSpec::box_size([0.6, 3.0, 3.0]), 0.7, 0.0, 0.0),
            ),
            boolean("cut", "block", "cutter", BooleanKind::Difference),
            modifier(
                "repeat",
                "cut",
                ModifierSpec::Array {
                    count: 3,
                    offset: [1.5, 0.0, 0.0],
                    blend: 0.35,
                },
            ),
        ],
        "repeat",
    );
    let raw = source.lower().unwrap();
    let bytes = eas3l_kernel::esdl::encode_scene_delta(&eas3l_kernel::model::SceneDelta {
        dirty: vec![raw.clone()],
        removed: vec![],
        full_resync: true,
    });
    assert_eq!(&bytes[..4], b"ESDL");
    let decoded = eas3l_kernel::esdl::decode_scene_delta(&bytes).unwrap();
    assert_eq!(decoded.dirty, [raw]);
    assert_eq!(decoded.dirty[0].prims.len(), 2);
    let direct = source
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let transported = eas3l_kernel::compile_esdl(
        &bytes,
        None,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .unwrap();
    let points = (0..45)
        .map(|j| [-1.0 + f64::from(j) * 0.125, 0.2, 0.0])
        .collect::<Vec<_>>();
    let expected = points
        .iter()
        .map(|p| {
            let copies = (0..3)
                .map(|j| {
                    let q = [p[0] - f64::from(j) * 1.5, p[1], p[2]];
                    box_distance(q, [1.0; 3])
                        .max(-box_distance([q[0] - 0.7, q[1], q[2]], [0.3, 1.5, 1.5]))
                })
                .collect::<Vec<_>>();
            symmetric_union(&copies, f64::from(0.35f32))
        })
        .collect::<Vec<_>>();
    let a = direct.evaluator.try_evaluate_exact(&points).unwrap();
    let b = transported.evaluator.try_evaluate_exact(&points).unwrap();
    assert_eq!(a, b);
    for (actual, expected) in a.into_iter().zip(expected) {
        near(actual, expected);
    }
}
