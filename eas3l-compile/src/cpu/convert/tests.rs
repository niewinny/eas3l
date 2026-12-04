use super::*;
use crate::compile::RawModifier;
use crate::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta, ScopeKind};
use crate::layout::PrimMirrorEntry;
use crate::local::LocalBuildError;

fn source_root() -> [f64; 16] {
    // Translation + rotation with scale, shear and reflection. The
    // canonical query frame takes only the proper-rigid presentation;
    // every non-rigid residual stays in the member SDF matrix.
    [
        0.0, 2.0, 0.0, 0.0, // source X
        -3.0, 0.4, 0.0, 0.0, // source Y
        0.0, 0.0, -1.5, 0.0, // reflected source Z
        10.0, 20.0, 30.0, 1.0,
    ]
}

fn raw_prim() -> RawPrim {
    RawPrim {
        obj: ObjectId(1),
        world_matrix: source_root(),
        bbox_center: [0.2, -0.1, 0.3],
        prim_type: eas3l_schema::primitives::PRIM_BOX,
        rounding: 0.05,
        profile: 1.25,
        chamfer_smooth: 0.02,
        shape_param: 0.25,
        bevel: 0.1,
        bevel_profile: 2.0,
        bevel_chamfer_smooth: 0.01,
        half_extents: [1.0, 0.75, 0.5],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.2, 0.4, 0.8],
        material_blend: 0.75,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn mirror_modifier() -> RawModifier {
    RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_MIRROR as i32,
        source_idx: 0,
        target_idx: -1,
        slot_entry: Some(PrimMirrorEntry {
            origin: [10.0, 20.0, 30.0, 0.0],
            axis_x: [1.0, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            flags: 1,
            flip_flags: 0,
            blend_radius: 0.0,
            _pad5: 0,
        }),
        ..Default::default()
    }
}

fn build_chain(mix: Option<MixField>, with_mirror: bool) -> ChainIR {
    let modifiers = with_mirror.then(mirror_modifier).into_iter().collect();
    crate::build_scene(&SceneDelta {
        dirty: vec![RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(1),
            kind: if with_mirror {
                ChainKind::Chain
            } else {
                ChainKind::Standalone
            },
            content_hash: 1,
            prims: vec![raw_prim()],
            modifiers,
            modifier_ranges: Vec::new(),
            scopes: Vec::new(),
            curve_splines: Vec::new(),
            object_names: vec![ObjectId(1)],
            mix,
        }],
        removed: Vec::new(),
        full_resync: true,
    })
    .chains
    .into_iter()
    .next()
    .map(std::sync::Arc::unwrap_or_clone)
    .expect("one test chain")
}

fn evaluator_from_live(chain: &ChainIR) -> CoreEvaluator {
    CoreEvaluator::new_with_instructions(
        chain.prims.iter().map(prim_ir_to_core).collect(),
        chain.instructions.iter().map(instr_entry_to_core).collect(),
        chain.scopes.iter().map(scope_to_core).collect(),
    )
}

fn evaluator_from_local(chain: &ChainIR) -> CoreEvaluator {
    let selection = select_local_spatial(chain).expect("valid LOCAL selection");
    CoreEvaluator::new_with_instructions(
        chain
            .prims
            .iter()
            .zip(&selection.local.prims)
            .map(|(live, local)| local_prim_ir_to_core(live, local))
            .collect(),
        chain.instructions.iter().map(instr_entry_to_core).collect(),
        selection.local.scopes.iter().map(scope_to_core).collect(),
    )
    .try_with_query_frame(selection.query_frame)
    .expect("validated frame installs")
}

#[test]
fn world_transformed_local_vm_matches_legacy_world_vm_with_a_scope() {
    let chain = build_chain(None, true);
    let legacy = evaluator_from_live(&chain);
    let local = evaluator_from_local(&chain);
    let points = [
        [10.0, 20.0, 30.0],
        [10.4, 20.2, 30.1],
        [8.5, 20.5, 29.5],
        [12.0, 18.0, 31.0],
        [6.0, 25.0, 33.0],
    ];
    for point in points {
        let expected = legacy.evaluate_single_exact(point);
        let actual = local.evaluate_single_exact(point);
        assert!(
            (actual - expected).abs() <= 3.0e-5,
            "point={point:?} local={actual} legacy={expected}",
        );
    }
}

#[test]
fn local_selection_falls_back_atomically_on_any_bad_spatial_lane() {
    let chain = build_chain(None, true);
    let selection = select_local_spatial(&chain).expect("initial local selection");
    let mut changed_live = chain.prims[0].clone();
    changed_live.rounding = 0.375;
    assert_eq!(
        local_prim_ir_to_core(&changed_live, &selection.local.prims[0]).rounding,
        0.375,
        "shape lanes remain sourced from the live primitive",
    );

    let mut misaligned = chain.clone();
    match misaligned.local_shadow.as_mut() {
        Some(LocalShadow::Built(local)) => {
            local.prims.clear();
        }
        _ => panic!("expected built local shadow"),
    }
    assert!(select_local_spatial(&misaligned).is_none());

    let mut invalid_frame = chain.clone();
    match invalid_frame.local_shadow.as_mut() {
        Some(LocalShadow::Built(local)) => {
            local.root.world_matrix[0] = f64::NAN;
        }
        _ => panic!("expected built local shadow"),
    }
    assert!(select_local_spatial(&invalid_frame).is_none());

    let mut unavailable = chain;
    unavailable.local_shadow = Some(LocalShadow::Unavailable(LocalBuildError::F32OutOfRange));
    assert!(select_local_spatial(&unavailable).is_none());
}

#[test]
fn local_mix_consumes_world_points_through_the_same_query_frame() {
    let mix = MixField {
        color: [0.8, 0.2, 0.1],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        min_scale: 1.0,
        shape_param: 0.0,
        half_extents: [1.0; 3],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, // columns
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            -11.0, -19.5, -30.25, 1.0,
        ],
    };
    let chain = build_chain(Some(mix.clone()), false);
    let selection = select_local_spatial(&chain).expect("valid local selection");
    let local_mix = select_mix_evaluation(&chain, Some(&selection)).expect("selected Mix");
    assert_eq!(
        local_mix.world_to_evaluation,
        Some(selection.query_frame.world_to_local),
    );

    let world_points = [
        [11.0, 19.5, 30.25],
        [11.5, 19.5, 30.25],
        [12.5, 19.5, 30.25],
    ];
    let local_points = transform_points(
        &world_points,
        local_mix
            .world_to_evaluation
            .as_ref()
            .expect("local Mix point boundary"),
    );
    for (world, local) in world_points.into_iter().zip(&local_points) {
        let expected = crate::mix::eval_mix_field_distance(&mix, world);
        let actual = crate::mix::eval_mix_field_distance(&local_mix.field, *local);
        assert!(
            (actual - expected).abs() <= 3.0e-5,
            "world={world:?} local={local:?} actual={actual} expected={expected}",
        );
    }

    let mut expected_rgba = [[0.1, 0.4, 0.7, 1.0]; 3];
    let mut actual_rgba = expected_rgba;
    crate::mix::apply_mix_overlay(&mut expected_rgba, &world_points, &mix);
    crate::mix::apply_mix_overlay(&mut actual_rgba, &local_points, &local_mix.field);
    for (actual, expected) in actual_rgba.into_iter().zip(expected_rgba) {
        for channel in 0..4 {
            assert!((actual[channel] - expected[channel]).abs() <= 3.0e-5);
        }
    }
}

/// The CPU VM reads a limited bend off the derived scope exactly as the GPU
/// reads the slot: bit 0 of `flip_flags`, the lower limit through the
/// `array_smooth`/`taper` overload, the upper limit's f32 bits in `pad5`.
#[test]
fn scope_to_core_carries_bend_limits() {
    let scope = ScopeEntry {
        kind: ScopeKind::Bend,
        origin: [0.5, 0.0, -1.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0],
        axis_z: [0.0, 0.0, 1.0],
        flags: 2,
        flip_flags: 1,
        blend_radius: 0.8,
        array_smooth: -0.25,
        pad5: 0.75f32.to_bits() as i32,
    };
    let core = scope_to_core(&scope);
    assert_eq!((core.flags, core.flip_flags), (2, 1));
    assert_eq!(core.taper, -0.25);
    assert_eq!(f32::from_bits(core.pad5), 0.75);
    assert_eq!(core.origin, [0.5, 0.0, -1.0]);
}

#[test]
fn compiled_cpu_path_preserves_local_frames_scopes_and_world_bounds() {
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 1,
        prims: vec![raw_prim()],
        modifiers: vec![mirror_modifier()],
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1)],
        mix: None,
    };
    let chain = crate::build_chain(&raw);
    assert!(select_local_spatial(&chain).is_some());
    let legacy = evaluator_from_live(&chain);
    let compiled = crate::cpu::compile_chain(
        &raw,
        crate::cpu::CpuCompileOptions::default(),
        crate::cpu::CpuInputs::default(),
    )
    .unwrap();
    assert_eq!(compiled.world_scopes, chain.scopes);
    assert_eq!(
        compiled.bounds,
        Some([
            chain.output_bbox().min.map(f64::from),
            chain.output_bbox().max.map(f64::from)
        ])
    );
    for point in [
        [10.0, 20.0, 30.0],
        [10.4, 20.2, 30.1],
        [8.5, 20.5, 29.5],
        [12.0, 18.0, 31.0],
        [6.0, 25.0, 33.0],
    ] {
        let expected = legacy.evaluate_single_exact(point);
        let actual = compiled.evaluator.evaluate_single_exact(point);
        assert!(
            (actual - expected).abs() <= 3.0e-5,
            "{point:?}: {actual} != {expected}"
        );
    }
}

#[test]
fn checked_n_way_conversion_preserves_unsigned_high_selector_bits() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_SMOOTH_UNION_N};
    let mut chain = build_chain(None, false);
    let reference = evaluator_from_live(&chain);
    chain.local_shadow = None;
    chain.instructions = (0..16)
        .map(|dst| InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 0,
            dst,
            ..Default::default()
        })
        .collect();
    chain.instructions.push(InstructionEntry {
        op_type: OP_SMOOTH_UNION_N as i32,
        idx: 16,
        blend: 0.25,
        pad0: 0x7654_3210,
        _pad1: 0xfedc_ba98_u32 as i32,
        dst: 15,
        ..Default::default()
    });
    let decoded = instr_entry_to_core_mode(chain.instructions.last().unwrap(), true);
    assert_eq!(decoded.pad1, 0xfedc_ba98);
    let compiled = compile(&chain, &[], CpuInputs::default(), &[]).unwrap();
    assert!(compiled.evaluator.has_checked_tape_ops());
    for p in [[10.0, 20.0, 30.0], [8.0, 19.0, 28.0], [100.0, 100.0, 100.0]] {
        assert_eq!(
            compiled.evaluator.try_evaluate_single_exact(p).unwrap(),
            reference.evaluate_single_exact(p) - 0.1171875
        );
    }
}

#[test]
fn checked_cpu_conversion_refuses_signed_addresses_instead_of_clamping() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_SMOOTH_UNION_N};
    let mut chain = build_chain(None, false);
    chain.local_shadow = None;
    let valid = vec![
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_SMOOTH_UNION_N as i32,
            idx: 1,
            ..Default::default()
        },
    ];
    for field in 0..4 {
        chain.instructions = valid.clone();
        match field {
            0 => chain.instructions[0].idx = -1,
            1 => chain.instructions[0].dst = 16,
            2 => chain.instructions[1].src_a = -1,
            _ => chain.instructions[1]._pad1 = -1,
        }
        let error = compile(&chain, &[], CpuInputs::default(), &[])
            .err()
            .unwrap();
        assert!(matches!(error, CpuCompileError::InvalidTape(_)));
        assert_eq!(error.kind(), super::super::CpuErrorKind::InvalidInput);
    }
}

#[test]
fn checked_cpu_frame_conversion_reports_malformed_pairs_before_vm_execution() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT};
    let mut chain = build_chain(None, false);
    chain.local_shadow = None;
    chain.scopes = vec![ScopeEntry {
        kind: ScopeKind::Mirror,
        origin: [3.0, -2.0, 1.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0],
        axis_z: [0.0, 0.0, 1.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        array_smooth: 0.0,
        pad5: 0,
    }];
    chain.instructions = vec![
        InstructionEntry {
            op_type: OP_FRAME_ENTER as i32,
            pad0: 2,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_FRAME_EXIT as i32,
            pad0: 2,
            dst: 7,
            ..Default::default()
        },
    ];
    let compiled = compile(&chain, &[], CpuInputs::default(), &[]).unwrap();
    assert!(compiled
        .evaluator
        .try_evaluate_single_exact([3.0, -2.0, 1.0])
        .unwrap()
        .is_finite());
    chain.instructions[2].pad0 = 1;
    assert!(matches!(
        compile(&chain, &[], CpuInputs::default(), &[])
            .err()
            .unwrap(),
        CpuCompileError::InvalidTape(_)
    ));
}

#[test]
fn checked_color_query_refuses_nonfinite_post_walk_mix_output() {
    let mix = MixField {
        color: [f32::NAN, 0.25, 0.5],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        min_scale: 1.0,
        shape_param: 0.0,
        half_extents: [1.0; 3],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };
    let mut chain = build_chain(Some(mix), false);
    chain.local_shadow = None;
    chain.instructions = vec![
        InstructionEntry {
            op_type: eas3l_schema::opcodes::OP_EVAL_PRIM as i32,
            ..Default::default()
        },
        InstructionEntry {
            op_type: eas3l_schema::opcodes::OP_SMOOTH_UNION_N as i32,
            idx: 1,
            ..Default::default()
        },
    ];
    let compiled = compile(&chain, &[], CpuInputs::default(), &[]).unwrap();
    let error = compiled
        .evaluator
        .try_evaluate_colors(&[[0.0; 3]], &[[0.5; 3]], &[0.0])
        .unwrap_err();
    assert_eq!(error.kind, eas3l_sdf::evaluator::TapeErrorKind::Numeric);
}

#[test]
fn shared_structural_admission_validates_actual_slots_without_attaching_sources() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT};
    let mut chain = build_chain(None, false);
    chain.instructions = vec![
        InstructionEntry {
            op_type: OP_FRAME_ENTER as i32,
            pad0: 2,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_FRAME_EXIT as i32,
            pad0: 2,
            ..Default::default()
        },
    ];
    // A valid f64 scope table cannot stand in for a missing GPU slot stream.
    chain.mirror_slots.clear();
    assert!(matches!(
        validate_compiled_tape(&chain),
        Err(CpuCompileError::InvalidTape(_))
    ));
    chain.mirror_slots.push(PrimMirrorEntry {
        origin: [0.0; 4],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 1.0, 0.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        _pad5: 0,
    });
    validate_compiled_tape(&chain).unwrap();
    chain.mirror_slots[0].axis_x[0] = -1.0;
    assert!(matches!(
        validate_compiled_tape(&chain),
        Err(CpuCompileError::InvalidTape(_))
    ));
    chain.mirror_slots[0].axis_x[0] = 1.0;
    chain.instructions[2].pad0 = -1;
    assert!(matches!(
        validate_compiled_tape(&chain),
        Err(CpuCompileError::InvalidTape(_))
    ));
    chain.instructions[2].pad0 = 2;
    chain.truncated = true;
    assert_eq!(
        validate_compiled_tape(&chain),
        Err(CpuCompileError::Truncated(chain.base))
    );
}

/// A plate cut by a hard arrayed cutter, a smooth arrayed cutter and a
/// mirrored cutter. The scene build gives each the per-point skip
/// (`cutter_scope`); the compiled evaluator must return, bit for bit, what
/// the same chain returns with those scopes put back to the point pushes
/// they replaced.
#[test]
fn replicated_cutter_scopes_leave_the_cpu_field_bit_identical() {
    use eas3l_schema::booleans::{BOOL_OP_SMOOTH_SUBTRACT, BOOL_OP_SUBTRACT};
    use eas3l_schema::modifiers::{MOD_ARRAY, MOD_BOOLEAN, MOD_MIRROR};
    use eas3l_schema::opcodes::{OP_ARRAY, OP_BOOL_SCOPE, OP_MIRROR, OP_PUSH_POINT};
    use eas3l_schema::primitives::{PRIM_BOX, PRIM_SPHERE};

    let prim = |obj: u32, kind: u32, half: f32, at: [f64; 3]| RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, at[0], at[1], at[2], 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: kind,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [half; 3],
        ..raw_prim()
    };
    let fold = |kind: u32, source: i32, origin: [f32; 3], step: f32| RawModifier {
        modifier_type: kind as i32,
        source_idx: source,
        target_idx: -1,
        slot_entry: Some(PrimMirrorEntry {
            origin: [origin[0], origin[1], origin[2], 0.0],
            axis_x: [step, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            flags: if kind == MOD_ARRAY { 3 } else { 1 },
            flip_flags: 0,
            blend_radius: 0.0,
            _pad5: 0,
        }),
        ..Default::default()
    };
    let cut = |target: i32, operation: u32, blend: f32| RawModifier {
        modifier_type: MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: target,
        operation: operation as i32,
        blend,
        ..Default::default()
    };
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 1,
        prims: vec![
            prim(1, PRIM_BOX, 2.0, [0.0; 3]),
            prim(2, PRIM_SPHERE, 0.35, [-1.2, -1.0, 1.9]),
            prim(3, PRIM_BOX, 0.25, [-1.2, 1.0, 1.9]),
            prim(4, PRIM_SPHERE, 0.4, [1.1, 0.0, -1.9]),
        ],
        modifiers: vec![
            cut(1, BOOL_OP_SUBTRACT, 0.0),
            cut(2, BOOL_OP_SMOOTH_SUBTRACT, 0.15),
            cut(3, BOOL_OP_SUBTRACT, 0.0),
            fold(MOD_ARRAY, 1, [-1.2, -1.0, 1.9], 1.2),
            fold(MOD_ARRAY, 2, [-1.2, 1.0, 1.9], 1.2),
            fold(MOD_MIRROR, 3, [0.0; 3], 1.0),
        ],
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: (1..=4).map(ObjectId).collect(),
        mix: None,
    };
    let bracketed = crate::build_chain(&raw);
    let mut targets: Vec<_> =
        crate::cutter_scope::replicated_cutter_targets(&bracketed.instructions).collect();
    targets.sort_unstable();
    assert_eq!(targets, [1, 2, 3], "tape: {:?}", bracketed.instructions);

    // The same chain with each of those scopes put back to a plain push.
    let mut plain = bracketed.clone();
    for at in 0..plain.instructions.len() - 1 {
        let next = plain.instructions[at + 1].op_type as u32;
        if plain.instructions[at].op_type == OP_BOOL_SCOPE as i32
            && (next == OP_ARRAY || next == OP_MIRROR)
        {
            plain.instructions[at] = crate::ir::InstructionEntry {
                op_type: OP_PUSH_POINT as i32,
                ..Default::default()
            };
        }
    }
    assert_eq!(
        crate::cutter_scope::replicated_cutter_targets(&plain.instructions).count(),
        0
    );

    let evaluator = |chain: &ChainIR| {
        compile(chain, &[], CpuInputs::default(), &[])
            .expect("the chain compiles for the CPU")
            .evaluator
    };
    let (scoped, unscoped) = (evaluator(&bracketed), evaluator(&plain));
    // A lattice over the plate and well past it: inside and outside every
    // cutter's box, inside the solid and out of it.
    let mut outside = 0;
    for ix in -12..=12 {
        for iy in -8..=8 {
            for iz in -9..=9 {
                let point = [
                    f64::from(ix) * 0.31 + 0.013,
                    f64::from(iy) * 0.37 - 0.021,
                    f64::from(iz) * 0.29 + 0.007,
                ];
                let expected = unscoped.evaluate_single_exact(point);
                let actual = scoped.evaluate_single_exact(point);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "point={point:?} scoped={actual} plain={expected}"
                );
                outside += usize::from(expected > 0.0);
            }
        }
    }
    assert!(outside > 100, "the lattice must leave the solid: {outside}");
}
