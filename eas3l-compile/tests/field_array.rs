//! Complete-prefix repetition through the public checked CPU compiler.
use eas3l_compile::compile::{compile_instructions, modifier_ranges, RawModifier};
use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, ScopeKind};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_compile::{bounds::BoundQuality, build_chain};
use eas3l_schema::{booleans::*, modifiers::*, opcodes::*, primitives::*};

const IDENTITY: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn primitive(id: u32, kind: u32, center: [f64; 3], half: [f64; 3]) -> RawPrim {
    let mut world_matrix = IDENTITY;
    world_matrix[12..15].copy_from_slice(&center);
    RawPrim {
        obj: ObjectId(id),
        world_matrix,
        bbox_center: [0.0; 3],
        prim_type: kind,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: half.map(|v| v as f32),
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.2, 0.4, 0.8],
        material_blend: 1.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}
fn raw(prims: Vec<RawPrim>, modifiers: Vec<RawModifier>) -> RawChainDelta {
    let object_names = prims.iter().map(|p| p.obj).collect();
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims,
        modifiers,
        modifier_ranges: vec![],
        scopes: vec![],
        curve_splines: vec![],
        object_names,
        mix: None,
    }
}
fn boolean(source: i32, target: i32, operation: u32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN as i32,
        source_idx: source,
        target_idx: target,
        operation: operation as i32,
        material_blend: 1.0,
        ..Default::default()
    }
}
fn line(source: i32, count: i32, offset: [f32; 3], blend: f32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_FIELD_ARRAY as i32,
        source_idx: source,
        target_idx: -1,
        blend,
        slot_entry: Some(PrimMirrorEntry {
            flags: count,
            axis_x: [offset[0], offset[1], offset[2], 0.0],
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn circle(source: i32, count: i32, radius: f32) -> RawModifier {
    let mut m = line(source, count, [0.0; 3], 0.0);
    m.slot_entry = Some(PrimMirrorEntry {
        flags: count,
        flip_flags: 1,
        blend_radius: radius,
        axis_x: [0.0, 0.0, 1.0, 0.0],
        axis_y: [1.0, 0.0, 0.0, 0.0],
        axis_z: [0.0, 1.0, 0.0, 0.0],
        ..Default::default()
    });
    m
}
fn solidify(source: i32, width: f32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_SOLIDIFY as i32,
        source_idx: source,
        blend: width,
        ..Default::default()
    }
}
fn value(source: &RawChainDelta, p: [f64; 3]) -> f64 {
    compile_chain(source, CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .evaluator
        .try_evaluate_single_exact(p)
        .unwrap()
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-10 * (1.0 + expected.abs()),
        "actual={actual:?}, expected={expected:?}"
    );
}
fn sphere(p: [f64; 3], center: [f64; 3], radius: f64) -> f64 {
    (0..3)
        .map(|a| (p[a] - center[a]).powi(2))
        .sum::<f64>()
        .sqrt()
        - radius
}
fn check_complete(source: &RawChainDelta) -> eas3l_compile::ChainIR {
    let ir = build_chain(source);
    assert!(!ir.truncated, "{:?}", ir.bounds.stats);
    assert!(ir.curve_error.is_none());
    assert_eq!(ir.bounds.quality, BoundQuality::ExactRules);
    assert!(!ir.influence_culling_enabled());
    assert!(ir
        .instructions
        .iter()
        .all(|i| ![OP_ARRAY as i32, OP_BOOL_SCOPE as i32].contains(&i.op_type)));
    assert_eq!(ir.prims.len(), source.prims.len());
    ir
}

#[test]
fn difference_prefix_is_repeated_and_later_solidify_runs_once() {
    let prims = vec![
        primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3]),
        primitive(2, PRIM_SPHERE, [0.5, 0.0, 0.0], [0.75; 3]),
    ];
    let source = raw(
        prims,
        vec![
            boolean(0, 1, BOOL_OP_SUBTRACT),
            line(0, 3, [3.0, 0.0, 0.0], 0.0),
            solidify(0, 0.125),
        ],
    );
    let ir = check_complete(&source);
    assert_eq!(ir.bounds.occurrences.len(), 6);
    for occurrence in &ir.bounds.occurrences {
        assert_eq!(occurrence.copy_path.len(), 1);
        assert_eq!(occurrence.copy_path[0].0, 1);
    }
    let compiled = compile_chain(&source, Default::default(), Default::default()).unwrap();
    for x in -8..=32 {
        for y in [-0.75, 0.0, 0.5, 1.25] {
            let p = [f64::from(x) * 0.25, y, 0.125];
            let repeated = (0..3)
                .map(|j| {
                    let q = [p[0] - 3.0 * f64::from(j), p[1], p[2]];
                    sphere(q, [0.0; 3], 1.0).max(-sphere(q, [0.5, 0.0, 0.0], 0.75))
                })
                .fold(f64::INFINITY, f64::min);
            // Existing Solidify is an inward shell, with surfaces at d=0
            // and d=-thickness; it is not a centered absolute-distance shell.
            let expected = repeated.max(-(repeated + 0.125));
            close(
                compiled.evaluator.try_evaluate_single_exact(p).unwrap(),
                expected,
            );
        }
    }
}

#[test]
fn displaced_and_tiny_spacing_copies_use_the_entire_complete_field() {
    for (center, spacing, count, radius) in [(100.0, 3.0f32, 16, 0.25), (0.0, 5e-5f32, 4, 1e-5)] {
        let source = raw(
            vec![primitive(1, PRIM_SPHERE, [center, 0.0, 0.0], [radius; 3])],
            vec![line(0, count, [spacing, 0.0, 0.0], 0.0)],
        );
        let ir = check_complete(&source);
        assert_eq!(ir.bounds.occurrences.len(), count as usize);
        let compiled = compile_chain(&source, Default::default(), Default::default()).unwrap();
        for j in 0..count {
            let p = [center + f64::from(spacing) * f64::from(j), 0.0, 0.0];
            close(
                compiled.evaluator.try_evaluate_single_exact(p).unwrap(),
                -f64::from(radius as f32),
            );
            assert!(f64::from(ir.bbox_min[0]) <= p[0] && f64::from(ir.bbox_max[0]) >= p[0]);
        }
    }
}

#[test]
fn count_one_line_is_identity_circle_one_has_radial_placement_and_zero_radius_rotates() {
    let prims = vec![primitive(1, PRIM_BOX, [2.0, 0.0, 0.0], [0.25, 0.5, 0.75])];
    let ordinary = raw(prims.clone(), vec![]);
    let straight = raw(prims.clone(), vec![line(0, 1, [100.0, -7.0, 2.0], 0.0)]);
    let radial = raw(prims.clone(), vec![circle(0, 1, 3.0)]);
    let rotated = raw(prims, vec![circle(0, 2, 0.0)]);
    check_complete(&straight);
    check_complete(&radial);
    check_complete(&rotated);
    for p in [
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-2.0, 0.0, 0.0],
        [0.5, 2.0, 0.25],
        [5.0, 0.0, 0.0],
    ] {
        close(value(&straight, p), value(&ordinary, p));
        close(
            value(&radial, p),
            value(&ordinary, [p[0] - 3.0, p[1], p[2]]),
        );
        // Half-turn introduces only the encoded sin(pi) representational
        // residue. This expected field independently rotates the query.
        close(
            value(&rotated, p),
            value(&ordinary, p).min(value(&ordinary, [-p[0], -p[1], p[2]])),
        );
    }
}

#[test]
fn symmetric_smoothing_uses_one_n_way_join_and_the_encoded_width_floor() {
    for bits in [0x38d1_b716, 0x38d1_b717, 0x38d1_b718, 0x3f00_0000] {
        let width = f32::from_bits(bits);
        let source = raw(
            vec![primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3])],
            vec![line(0, 4, [0.0; 3], width)],
        );
        let ir = check_complete(&source);
        let smooth = bits >= 0x38d1_b717;
        assert_eq!(
            ir.instructions
                .iter()
                .filter(|i| i.op_type == OP_SMOOTH_UNION_N as i32)
                .count(),
            usize::from(smooth)
        );
        let drop = if smooth {
            f64::from(width) * 0.5 * 0.75
        } else {
            0.0
        };
        close(value(&source, [2.0, 0.0, 0.0]), 1.0 - drop);
        assert!(f64::from(ir.bounds.output.max[0]) >= 1.0 + drop);
        let padding = f64::from(ir.bounds.stats.max_output_deficit);
        if smooth {
            assert!((drop..drop + 0.00002 * f64::from(width)).contains(&padding));
        } else {
            assert_eq!(padding, 0.0);
        }
    }
}

#[test]
fn nested_array_occurrences_have_ordered_paths_and_sibling_bounds_do_not_compound() {
    let source = raw(
        vec![primitive(1, PRIM_SPHERE, [0.0; 3], [0.25; 3])],
        vec![
            line(0, 2, [3.0, 0.0, 0.0], 0.0),
            line(0, 3, [0.0, 4.0, 0.0], 0.0),
        ],
    );
    let ir = check_complete(&source);
    assert_eq!(ir.bounds.occurrences.len(), 6);
    assert_eq!(ir.mirror_slots.len(), 5);
    for o in &ir.bounds.occurrences {
        assert_eq!(o.copy_path.len(), 2);
        assert_eq!(o.copy_path[0].0, 1);
        assert_eq!(o.copy_path[1].0, 0);
    }
    assert!(ir.bbox_max[0] < 3.5 && ir.bbox_max[1] < 8.5 && ir.bbox_max[2] < 0.5);
    let compiled = compile_chain(&source, Default::default(), Default::default()).unwrap();
    for x in 0..2 {
        for y in 0..3 {
            close(
                compiled
                    .evaluator
                    .try_evaluate_single_exact([f64::from(x) * 3.0, f64::from(y) * 4.0, 0.0])
                    .unwrap(),
                -0.25,
            );
        }
    }
}

#[test]
fn invalid_descriptors_and_resource_overflow_refuse_every_emitted_candidate() {
    let check = |mods: Vec<RawModifier>| {
        let (mut mods, ranges) = modifier_ranges(&mods, 1);
        let tape = compile_instructions(1, &mut mods, &ranges);
        assert!(tape.truncated);
        assert!(tape.instructions.is_empty());
        assert!(tape.mirrors.is_empty());
        assert!(tape.scopes.is_empty());
    };
    for count in [0, -1, 1366, i32::MAX] {
        check(vec![line(0, count, [1.0, 0.0, 0.0], 0.0)]);
    }
    check(vec![line(0, 17, [0.0; 3], 0.5)]);
    check(vec![
        line(0, 3, [f32::MAX, 0.0, 0.0], 0.0),
        line(0, 3, [1.0, 0.0, 0.0], 0.0),
    ]);
    let mut malformed = circle(0, 2, 1.0);
    malformed.slot_entry.as_mut().unwrap().axis_y[0] = 2.0;
    check(vec![malformed]);
    check((0..16).map(|_| line(0, 1, [0.0; 3], 0.0)).collect());
    // Holding fifteen earlier smooth copies leaves no scratch for a binary
    // child. The lower-level N<=16 check alone cannot prove this budget.
    let source = raw(
        vec![
            primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3]),
            primitive(2, PRIM_SPHERE, [2.0, 0.0, 0.0], [1.0; 3]),
        ],
        vec![boolean(0, 1, BOOL_OP_UNION), line(0, 16, [0.0; 3], 0.5)],
    );
    let ir = build_chain(&source);
    assert!(ir.truncated);
    assert!(ir.instructions.is_empty());
    assert!(compile_chain(&source, Default::default(), Default::default()).is_err());
}

#[test]
fn exact_instruction_and_point_cap_are_accepted_without_clamping() {
    let mods = vec![line(0, 1024, [1.0, 0.0, 0.0], 0.0), solidify(0, 0.125)];
    let (mut mods, ranges) = modifier_ranges(&mods, 1);
    let tape = compile_instructions(1, &mut mods, &ranges);
    assert!(!tape.truncated);
    assert_eq!(tape.instructions.len(), 4096);
    assert_eq!(tape.mirrors.len(), 1024);
    let (mut mods, ranges) = modifier_ranges(
        &(0..15)
            .map(|_| line(0, 1, [0.0; 3], 0.0))
            .collect::<Vec<_>>(),
        1,
    );
    let tape = compile_instructions(1, &mut mods, &ranges);
    assert!(!tape.truncated);
    assert_eq!(tape.pt_peak, 16);
    assert!(tape
        .scopes
        .iter()
        .all(|s| matches!(s.kind, ScopeKind::FieldFrame { .. })));
}

fn fan_lattice(source: i32) -> RawModifier {
    let mut offsets = Vec::new();
    let mut maximum = 0.0f64;
    for k in 0..5 {
        let theta = std::f64::consts::FRAC_PI_2 * f64::from(k) / 4.0;
        for j in 0..3 {
            for _ in 0..3 {
                let y = -1.0 + f64::from(j);
                let z = 0.5 * f64::from(k);
                let d = [
                    0.0,
                    y * theta.cos() - z * theta.sin() - y,
                    y * theta.sin() + z * theta.cos() - z,
                ];
                maximum = maximum.max(d.iter().map(|v| v * v).sum::<f64>().sqrt());
                offsets.push(d);
            }
        }
    }
    let lane = |p: [f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32, 0.0];
    RawModifier {
        modifier_type: MOD_LATTICE as i32,
        source_idx: source,
        target_idx: -1,
        slot_entry: Some(PrimMirrorEntry {
            axis_x: [0.5, 0.0, 0.0, 0.0],
            axis_y: [0.0, 0.5, 0.0, 0.0],
            axis_z: [0.0, 0.0, 0.5, 0.0],
            flags: 3 | (3 << 8) | (5 << 16),
            blend_radius: (2.0 * maximum) as f32,
            ..Default::default()
        }),
        fence_entries: offsets
            .chunks(4)
            .map(|chunk| {
                let at = |i| lane(chunk.get(i).copied().unwrap_or([0.0; 3]));
                PrimMirrorEntry {
                    origin: at(0),
                    axis_x: at(1),
                    axis_y: at(2),
                    axis_z: at(3),
                    flip_flags: 64,
                    ..Default::default()
                }
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn infill_and_lattice_are_complete_child_operations_with_independent_copy_results() {
    let infill = RawModifier {
        modifier_type: MOD_INFILL as i32,
        source_idx: 0,
        target_idx: -1,
        blend: 0.1,
        slot_entry: Some(PrimMirrorEntry {
            axis_x: [3.0, 0.0, 0.0, 0.0],
            axis_y: [0.0, 5.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 7.0, 0.0],
            ..Default::default()
        }),
        ..Default::default()
    };
    for modifier in [infill, fan_lattice(0)] {
        let child = raw(
            vec![primitive(1, PRIM_SPHERE, [0.0; 3], [0.5; 3])],
            vec![modifier],
        );
        let mut repeated = child.clone();
        repeated.modifiers.push(line(0, 2, [0.0, 0.25, 0.0], 0.0));
        check_complete(&repeated);
        let a = compile_chain(&child, Default::default(), Default::default()).unwrap();
        let b = compile_chain(&repeated, Default::default(), Default::default()).unwrap();
        for y in -7..=7 {
            for z in -7..=7 {
                let p = [0.125, f64::from(y) * 0.2, f64::from(z) * 0.2];
                let expected = a.evaluator.try_evaluate_single_exact(p).unwrap().min(
                    a.evaluator
                        .try_evaluate_single_exact([p[0], p[1] - 0.25, p[2]])
                        .unwrap(),
                );
                close(b.evaluator.try_evaluate_single_exact(p).unwrap(), expected);
            }
        }
    }
}

#[test]
fn unique_curve_rows_and_all_256_raw_sources_survive_occurrence_expansion() {
    let mut curve = raw(vec![primitive(1, PRIM_NGON, [0.0; 3], [1.0; 3])], vec![]);
    curve.curve_splines.push(eas3l_compile::ir::RawCurveSpline {
        kind: eas3l_compile::ir::CurveKind::Ngon,
        is_cyclic: true,
        poly_verts: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        poly_radii: vec![0.0; 4],
        ..Default::default()
    });
    let ordinary = build_chain(&curve);
    curve.modifiers.push(line(0, 16, [3.0, 0.0, 0.0], 0.0));
    let ir = check_complete(&curve);
    assert_eq!(ir.curve_verts, ordinary.curve_verts);
    assert_eq!(ir.prims.len(), 1);
    assert_eq!(
        ir.prims[0].curve_vert_count,
        ordinary.prims[0].curve_vert_count
    );
    assert_eq!(ir.bounds.occurrences.len(), 16);
    eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
    let prims = (0..256)
        .map(|i| primitive(i + 1, PRIM_SPHERE, [f64::from(i), 0.0, 0.0], [0.25; 3]))
        .collect();
    let mut modifiers: Vec<_> = (1..256).map(|i| boolean(0, i, BOOL_OP_UNION)).collect();
    modifiers.push(line(0, 2, [0.0, 2.0, 0.0], 0.0));
    let mut source = raw(prims, modifiers);
    let ir = check_complete(&source);
    assert_eq!(ir.prims.len(), 256);
    assert_eq!(ir.bounds.occurrences.len(), 512);
    assert_eq!(ir.cap_violation(), None);
    eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
    source
        .prims
        .push(primitive(257, PRIM_SPHERE, [0.0; 3], [1.0; 3]));
    let ir = build_chain(&source);
    assert!(ir.truncated);
    assert!(ir.instructions.is_empty());
}

#[test]
fn smooth_child_scratch_and_external_live_values_are_included_in_register_budget() {
    let prims = vec![
        primitive(1, PRIM_SPHERE, [-3.0, 0.0, 0.0], [1.0; 3]),
        primitive(2, PRIM_SPHERE, [0.0; 3], [1.0; 3]),
        primitive(3, PRIM_SPHERE, [0.5, 0.0, 0.0], [0.5; 3]),
    ];
    for count in [14, 15] {
        let source = raw(
            prims.clone(),
            vec![
                boolean(0, 1, BOOL_OP_UNION),
                boolean(1, 2, BOOL_OP_SUBTRACT),
                line(1, count, [0.0; 3], 0.25),
            ],
        );
        let ir = check_complete(&source);
        assert!(ir.reg_peak <= 16);
        eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
    }
    // A pre-existing root accumulator is live while the target's smooth
    // copies run. Even a unary child at N=16 needs register seventeen here.
    let source = raw(
        prims,
        vec![
            boolean(0, 2, BOOL_OP_UNION),
            boolean(0, 1, BOOL_OP_UNION),
            line(1, 16, [0.0; 3], 0.25),
        ],
    );
    let ir = build_chain(&source);
    assert!(ir.truncated);
    assert!(ir.instructions.is_empty());
}

#[test]
fn the_scope_slot_cap_admits_4096_complete_entries_and_refuses_4097_atomically() {
    for planes in [4095, 4096] {
        let fence = RawModifier {
            modifier_type: MOD_BISECT as i32,
            source_idx: 0,
            target_idx: -1,
            fence_entries: vec![
                PrimMirrorEntry {
                    axis_z: [0.0, 0.0, 1.0, 0.0],
                    ..Default::default()
                };
                planes
            ],
            ..Default::default()
        };
        let source = raw(
            vec![primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3])],
            vec![line(0, 1, [0.0; 3], 0.0), fence],
        );
        let ir = build_chain(&source);
        if planes == 4095 {
            assert!(!ir.truncated);
            assert_eq!(ir.mirror_slots.len(), 4096);
            assert_eq!(ir.cap_violation(), None);
            eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
        } else {
            assert!(ir.truncated);
            assert!(ir.instructions.is_empty());
            assert!(ir.mirror_slots.is_empty());
            assert!(ir.scopes.is_empty());
        }
    }
}

#[test]
fn the_complete_source_row_limit_is_not_multiplied_by_copy_count() {
    for vertices in [5461, 5462] {
        let mut source = raw(
            vec![primitive(1, PRIM_NGON, [0.0; 3], [1.0; 3])],
            vec![line(0, 4, [3.0, 0.0, 0.0], 0.0)],
        );
        source
            .curve_splines
            .push(eas3l_compile::ir::RawCurveSpline {
                kind: eas3l_compile::ir::CurveKind::Ngon,
                is_cyclic: true,
                poly_verts: (0..vertices)
                    .map(|i| {
                        let angle = std::f64::consts::TAU * i as f64 / vertices as f64;
                        [angle.cos(), angle.sin()]
                    })
                    .collect(),
                poly_radii: vec![0.0; vertices],
                ..Default::default()
            });
        let ir = build_chain(&source);
        if vertices == 5461 {
            assert_eq!(ir.curve_verts.len(), 16384);
            assert!(!ir.truncated);
            assert!(ir.curve_error.is_none());
            assert_eq!(ir.bounds.occurrences.len(), 4);
            assert_eq!(ir.prims.len(), 1);
            assert_eq!(ir.prims[0].curve_vert_count, 16384);
            eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
        } else {
            assert!(ir.curve_verts.is_empty());
            assert!(ir.curve_error.is_some());
            assert!(compile_chain(&source, Default::default(), Default::default()).is_err());
        }
    }
}

#[test]
fn every_boolean_family_in_a_complete_prefix_keeps_its_child_field() {
    for operation in 0..6 {
        let mut combine = boolean(0, 1, operation);
        combine.blend = 0.25;
        let child = raw(
            vec![
                primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3]),
                primitive(2, PRIM_BOX, [0.5, 0.0, 0.0], [0.75, 0.5, 1.25]),
            ],
            vec![combine],
        );
        let mut repeated = child.clone();
        repeated.modifiers.push(line(0, 3, [2.0, 0.0, 0.0], 0.0));
        let ir = check_complete(&repeated);
        eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
        let a = compile_chain(&child, Default::default(), Default::default()).unwrap();
        let b = compile_chain(&repeated, Default::default(), Default::default()).unwrap();
        for x in -5..=25 {
            for y in [-0.75, 0.0, 0.5] {
                let p = [f64::from(x) * 0.25, y, 0.2];
                let expected = (0..3)
                    .map(|j| {
                        a.evaluator
                            .try_evaluate_single_exact([p[0] - 2.0 * f64::from(j), p[1], p[2]])
                            .unwrap()
                    })
                    .fold(f64::INFINITY, f64::min);
                close(b.evaluator.try_evaluate_single_exact(p).unwrap(), expected);
            }
        }
    }
}

#[test]
fn a_legacy_neighbor_fold_or_cycle_cannot_escape_inside_a_new_frame_tape() {
    let mut legacy = line(0, 2, [1.0, 0.0, 0.0], 0.0);
    legacy.modifier_type = MOD_ARRAY as i32;
    for modifiers in [
        vec![legacy, line(0, 2, [1.0, 0.0, 0.0], 0.0)],
        vec![
            boolean(0, 0, BOOL_OP_UNION),
            line(0, 2, [1.0, 0.0, 0.0], 0.0),
        ],
    ] {
        let source = raw(
            vec![primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3])],
            modifiers,
        );
        let ir = build_chain(&source);
        assert!(ir.truncated);
        assert!(ir.instructions.is_empty());
        assert!(ir.mirror_slots.is_empty());
        assert!(compile_chain(&source, Default::default(), Default::default()).is_err());
    }
}

#[test]
fn unused_raw_array_geometry_is_refused_and_native_preparation_sentinels_remain_valid() {
    let source = |modifier| {
        raw(
            vec![primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3])],
            vec![modifier],
        )
    };
    for target in [-1, 0] {
        for material in [-0.25, 0.0, 1.0, 2.0] {
            let mut m = line(0, 2, [3.0, 0.0, 0.0], 0.0);
            m.target_idx = target;
            m.material_blend = material;
            let ir = check_complete(&source(m));
            eas3l_compile::cpu::validate_compiled_tape(&ir).unwrap();
        }
    }
    let invalid: Vec<Box<dyn Fn(&mut RawModifier)>> = vec![
        Box::new(|m| m.target_idx = 1),
        Box::new(|m| m.target_idx = -2),
        Box::new(|m| m.operation = 1),
        Box::new(|m| m.blend_profile = 1.0),
        Box::new(|m| m.blend_smooth = 0.25),
        Box::new(|m| m.emboss_radius = 0.25),
        Box::new(|m| m.emboss_inner_radius = 0.25),
        Box::new(|m| m.emboss_inner_profile = 1.0),
        Box::new(|m| m.emboss_inner_smooth = 0.25),
        Box::new(|m| m.fence_entries.push(PrimMirrorEntry::default())),
        Box::new(|m| m.material_blend = f32::NAN),
        Box::new(|m| m.blend_smooth = f32::NAN),
        Box::new(|m| m.source_idx = -1),
        Box::new(|m| m.source_idx = 1),
    ];
    for (case, change) in invalid.into_iter().enumerate() {
        let mut m = line(0, 2, [3.0, 0.0, 0.0], 0.0);
        change(&mut m);
        let raw = source(m);
        let ir = build_chain(&raw);
        assert!(ir.truncated, "invalid case {case}");
        assert!(ir.instructions.is_empty());
        assert!(ir.mirror_slots.is_empty());
        assert!(ir.scopes.is_empty());
        assert!(compile_chain(&raw, Default::default(), Default::default()).is_err());
    }
}

#[test]
fn circle_bounds_cover_the_preimage_of_each_actual_quantized_rotation() {
    let mut repetition = circle(0, 3, 2.0);
    repetition.slot_entry.as_mut().unwrap().origin = [0.25, -0.5, 0.0, 0.0];
    let source = raw(
        vec![primitive(1, PRIM_BOX, [1.0, -0.5, 0.25], [0.25, 0.5, 0.75])],
        vec![repetition],
    );
    let ir = check_complete(&source);
    for occurrence in &ir.bounds.occurrences {
        let scope = &ir.scopes[*occurrence.scope_path.last().unwrap()];
        let slot = &ir.mirror_slots[*occurrence.scope_path.last().unwrap()];
        let c = f64::from(slot.axis_x[0]);
        let s = f64::from(slot.axis_x[1]);
        let determinant = c * c + s * s;
        // Closed-form preimage of the encoded planar query, including its
        // non-unit rounded sine/cosine length. Using R directly is too small.
        let bounds = ir.bounds.per_eval_influence[occurrence.instruction_index].unwrap();
        for corner in 0..8 {
            let q = std::array::from_fn::<_, 3, _>(|a| {
                f64::from(if corner & (1 << a) == 0 {
                    ir.prims[0].bbox_min[a]
                } else {
                    ir.prims[0].bbox_max[a]
                })
            });
            let p = [
                (c * q[0] - s * q[1]) / determinant + scope.origin[0],
                (s * q[0] + c * q[1]) / determinant + scope.origin[1],
                q[2] + scope.origin[2],
            ];
            for a in 0..3 {
                assert!(
                    f64::from(bounds.min[a]) <= p[a] && p[a] <= f64::from(bounds.max[a]),
                    "copy {:?}, axis {a}, box {bounds:?}, corner {p:?}",
                    occurrence.copy_path
                );
            }
        }
    }
}

#[test]
fn finite_f64_occurrence_support_cannot_publish_infinite_f32_world_bounds() {
    let large = f32::MAX * 0.75;
    let source = raw(
        vec![primitive(
            1,
            PRIM_SPHERE,
            [f64::from(large), 0.0, 0.0],
            [0.1; 3],
        )],
        vec![line(0, 2, [large, 0.0, 0.0], 0.0)],
    );
    let ir = build_chain(&source);
    assert!(ir.truncated);
    assert_eq!(ir.bounds.quality, BoundQuality::Invalid);
    assert_eq!(
        ir.bounds.stats.invalid_reason,
        Some("field-frame AABB is not representable as finite f32")
    );
    assert!(ir.instructions.is_empty());
    assert!(ir.mirror_slots.is_empty());
    assert!(ir.scopes.is_empty());
    assert!(compile_chain(&source, Default::default(), Default::default()).is_err());
}

#[test]
fn low_level_new_compilation_refuses_missing_overlapping_and_mismatched_source_ranges() {
    let input = vec![line(0, 1, [0.0; 3], 0.0), line(2, 1, [0.0; 3], 0.0)];
    let (canonical, valid) = modifier_ranges(&input, 3);
    assert_eq!(valid, [(0, 1), (1, 0), (1, 1)]);
    let tape = compile_instructions(3, &mut canonical.clone(), &valid);
    assert!(!tape.truncated);
    assert!(!tape.instructions.is_empty());
    for ranges in [
        vec![],
        vec![(0, 0), (0, 0), (0, 0)],
        vec![(0, 1), (0, 0), (1, 1)],
        vec![(1, 0), (1, 0), (1, 1)],
        vec![(0, 1), (1, 1), (2, 0)],
        vec![(0, 1), (1, 0), (1, 0)],
        vec![(0, 1), (1, 0), (1, usize::MAX)],
        vec![(0, 1), (1, 0), (1, 1), (2, 0)],
    ] {
        let tape = compile_instructions(3, &mut canonical.clone(), &ranges);
        assert!(tape.truncated, "range table {ranges:?}");
        assert!(tape.instructions.is_empty());
        assert!(tape.mirrors.is_empty());
        assert!(tape.scopes.is_empty());
    }
    let mut mismatched = canonical.clone();
    mismatched[1].source_idx = 1;
    let tape = compile_instructions(3, &mut mismatched, &valid);
    assert!(tape.truncated);
    assert!(tape.instructions.is_empty());
    // The canonical scene builder deliberately re-derives wire ranges instead
    // of trusting them. That established contract remains intact.
    let mut source = raw(
        vec![
            primitive(1, PRIM_SPHERE, [0.0; 3], [1.0; 3]),
            primitive(2, PRIM_SPHERE, [2.0, 0.0, 0.0], [1.0; 3]),
            primitive(3, PRIM_SPHERE, [4.0, 0.0, 0.0], [1.0; 3]),
        ],
        input,
    );
    source.modifier_ranges = vec![(usize::MAX, usize::MAX)];
    let ir = check_complete(&source);
    assert_eq!(ir.modifier_ranges, valid);
}

#[test]
fn dedicated_loft_source_edges_survive_hard_smooth_and_nested_array_replay() {
    let frame = |z| PrimMirrorEntry {
        origin: [0., 0., z, 0.],
        axis_x: [1., 0., 0., 0.],
        axis_y: [0., 1., 0., 0.],
        axis_z: [0., 0., 1., 0.],
        flags: 2,
        ..Default::default()
    };
    let source = raw(
        vec![
            primitive(1, PRIM_SPHERE, [0.; 3], [0.1; 3]),
            primitive(2, PRIM_SPHERE, [0., 0., -1.], [1.; 3]),
            primitive(3, PRIM_SPHERE, [0., 0., 1.], [0.3; 3]),
        ],
        vec![RawModifier {
            modifier_type: MOD_SWEEP as i32,
            source_idx: 0,
            target_idx: 2,
            operation: 2, // Dedicated source primitive1, not the owner0.
            slot_entry: Some(frame(-1.)),
            fence_entries: vec![frame(1.)],
            ..Default::default()
        }],
    );
    let child = compile_chain(&source, Default::default(), Default::default()).unwrap();
    let mut points = Vec::new();
    for copy in 0..2 {
        for x in [-0.9, -0.6, -0.25, 0., 0.25, 0.6, 0.9] {
            for y in [0., 0.2] {
                for z in [-0.75, 0., 0.75] {
                    points.push([copy as f64 * 3. + x, y, z]);
                }
            }
        }
    }
    assert_eq!(points.len(), 84);
    let sample = |point| child.evaluator.try_evaluate_single_exact(point).unwrap();
    let pair = |a: f64, b: f64, width: f64| {
        if width == 0. {
            return a.min(b);
        }
        let reach = (width - (a - b).abs()).max(0.);
        a.min(b) - reach * reach / (4. * width)
    };
    let evaluate_inner = |point: [f64; 3], width| {
        pair(
            sample(point),
            sample([point[0] - 3., point[1], point[2]]),
            width,
        )
    };

    for (name, inner_width, outer_width) in [
        ("hard", 0., None),
        ("smooth", 0.5, None),
        ("nested", 0., Some(0.25)),
    ] {
        let mut repeated = source.clone();
        repeated
            .modifiers
            .push(line(0, 2, [3., 0., 0.], inner_width));
        if let Some(width) = outer_width {
            repeated.modifiers.push(line(0, 2, [0., 4., 0.], width));
        }
        let ir = check_complete(&repeated);
        let expected_sources = if outer_width.is_some() {
            vec![1, 2, 1, 2, 1, 2, 1, 2]
        } else {
            vec![1, 2, 1, 2]
        };
        assert_eq!(
            ir.instructions
                .iter()
                .filter(|i| i.op_type == OP_EVAL_PRIM as i32)
                .map(|i| i.idx)
                .collect::<Vec<_>>(),
            expected_sources,
            "{name}"
        );
        let compiled = compile_chain(&repeated, Default::default(), Default::default()).unwrap();
        let mut maximum: f64 = 0.;
        for &point in points.iter().chain([[1.5, 0., 0.], [1.5, 0., 0.75]].iter()) {
            let a = evaluate_inner(point, f64::from(inner_width));
            let expected = match outer_width {
                None => a,
                Some(width) => pair(
                    a,
                    evaluate_inner([point[0], point[1] - 4., point[2]], f64::from(width)),
                    f64::from(width),
                ),
            };
            let actual = compiled.evaluator.try_evaluate_single_exact(point).unwrap();
            maximum = maximum.max((actual - expected).abs());
            assert!(
                (actual - expected).abs() <= 1e-12,
                "{name} {point:?}: {actual} vs{expected}"
            );
        }
        eprintln!("dedicated Loft {name}:86 queries, max absolute error{maximum}");
    }
    // Independent axial example from the preserved4bf baseline: end fields
    // -1/-0.3, smoothstep(t) with t=.875, then the z=.75 cap selects-.25.
    let mut repeated = source;
    repeated.modifiers.push(line(0, 2, [3., 0., 0.], 0.));
    let compiled = compile_chain(&repeated, Default::default(), Default::default()).unwrap();
    assert_eq!(
        compiled
            .evaluator
            .try_evaluate_single_exact([3., 0., 0.75])
            .unwrap(),
        -0.25
    );
}
