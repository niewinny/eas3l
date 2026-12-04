//! TPMS wire/compiler/bounds contracts shared by functions and the modifier.

use eas3l_compile::compile::{compile_instructions, modifier_ranges, RawModifier};
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta, ScopeKind};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_esdl::EsdlEncode;
use eas3l_schema::modifiers::{MOD_BOOLEAN, MOD_INFILL};
use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_INFILL};

fn infill(source: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_INFILL as i32,
        source_idx: source,
        target_idx: -1,
        blend: 0.05,
        blend_profile: 0.04,
        blend_smooth: -0.02,
        slot_entry: Some(PrimMirrorEntry {
            origin: [1.2, -0.7, 0.3, 0.0],
            axis_x: [12.0, 0.6, -0.4, 0.0],
            axis_y: [0.0, 8.0, 0.2, 0.0],
            axis_z: [0.3, 0.0, 15.0, 0.0],
            flags: 1,
            flip_flags: 0,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn prim() -> RawPrim {
    RawPrim {
        obj: ObjectId(1),
        world_matrix: [
            0.0, 1.3, 0.0, 0.0, -0.7, 0.2, 0.0, 0.0, 0.1, 0.0, 1.2, 0.0, 1.2, -0.7, 0.3, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: eas3l_schema::primitives::PRIM_BOX,
        rounding: 0.04,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0; 3],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.7, 0.5, 0.2],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn delta(modifiers: Vec<RawModifier>) -> SceneDelta {
    let count = modifiers.len();
    SceneDelta {
        dirty: vec![RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(1),
            kind: ChainKind::Chain,
            content_hash: 0,
            prims: vec![prim()],
            modifiers,
            modifier_ranges: vec![(0, count)],
            scopes: vec![],
            curve_splines: vec![],
            object_names: vec![ObjectId(1)],
            mix: None,
        }],
        removed: vec![],
        full_resync: true,
    }
}

#[test]
fn compiler_emits_one_unary_op_without_repeating_the_source() {
    let original = infill(0);
    let mut mods = vec![original.clone()];
    let tape = compile_instructions(1, &mut mods, &[(0, 1)]);
    assert!(!tape.truncated);
    assert_eq!(tape.reg_peak, 1);
    assert_eq!(tape.pt_peak, 1);
    assert_eq!(tape.instructions.len(), 2);
    let eval = tape.instructions[0];
    let fill = tape.instructions[1];
    assert_eq!(eval.op_type, OP_EVAL_PRIM as i32);
    assert_eq!(fill.op_type, OP_INFILL as i32);
    assert_eq!((fill.src_a, fill.dst), (eval.dst, eval.dst));
    assert_eq!((fill.blend, fill.profile, fill.smooth), (0.05, 0.04, -0.02));
    assert_eq!(tape.mirrors, vec![original.slot_entry.unwrap()]);
    assert_eq!(tape.scopes[0].kind, ScopeKind::Infill);
    assert_eq!(
        tape.scopes[0].axis_x,
        [12.0, f64::from(0.6_f32), f64::from(-0.4_f32)]
    );

    mods[0].slot_entry = None;
    let empty = compile_instructions(1, &mut mods, &[(0, 1)]);
    assert_eq!(empty.instructions.len(), 1);
    assert!(empty.mirrors.is_empty());
}

#[test]
fn arrays_must_repeat_the_host_before_filling_it() {
    let array = RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_ARRAY as i32,
        source_idx: 0,
        slot_entry: Some(PrimMirrorEntry {
            axis_x: [1.3, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            flags: 2,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut allowed = vec![array.clone(), infill(0)];
    let compiled = compile_instructions(1, &mut allowed, &[(0, 2)]);
    assert_eq!(
        compiled.instructions.last().unwrap().op_type,
        OP_INFILL as i32
    );
    let rejected = std::panic::catch_unwind(|| {
        let mut unsupported = vec![infill(0), array];
        let _ = compile_instructions(1, &mut unsupported, &[(0, 2)]);
    });
    let payload = rejected.expect_err("Array after Infill must fail admission");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap();
    assert!(message.contains("Place Array before Infill"));
}

#[test]
fn carve_uses_the_infill_targets_solid_hull_at_all_offsets() {
    for offset in [-0.12, 0.0, 0.12] {
        let carve = RawModifier {
            modifier_type: MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: 1,
            operation: eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32,
            material_blend: -1.0,
            emboss_radius: offset,
            ..Default::default()
        };
        let (mut mods, ranges) = modifier_ranges(&[carve, infill(1)], 2);
        let hull = compile_instructions(2, &mut mods, &ranges);
        assert!(!hull.truncated);
        assert!(hull
            .instructions
            .iter()
            .all(|ins| ins.op_type != OP_INFILL as i32));
        // The original modifier remains authored; only the carve's target
        // emission suppresses hollowing, as for Solidify and differences.
        assert_eq!(mods[1].modifier_type, MOD_INFILL as i32);
    }
}

#[test]
fn infill_preserves_finite_source_bounds_through_wire_and_local_frames() {
    let plain = eas3l_compile::build_scene(&delta(vec![]));
    let with_infill = delta(vec![infill(0)]);
    let decoded = eas3l_esdl::decode_scene_delta(&with_infill.encode_esdl()).unwrap();
    assert_eq!(decoded, with_infill);
    let scene = eas3l_compile::build_scene(&decoded);
    let chain = &scene.chains[0];
    assert_eq!(
        chain.bounds.quality,
        eas3l_compile::bounds::BoundQuality::ExactRules
    );
    assert_eq!(chain.output_bbox(), plain.chains[0].output_bbox());
    assert_eq!(chain.bounds.core, plain.chains[0].bounds.core);
    let local = chain.local_shadow.as_ref().unwrap().built().unwrap();
    assert_eq!(local.scopes[0].kind, ScopeKind::Infill);
    let world = &chain.mirror_slots[0];
    let localized = &local.mirror_slots[0];
    // Proper-rigid root localization rotates the inverse covectors but must
    // preserve frequency, including their unequal lengths and shear.
    for (a, b) in [world.axis_x, world.axis_y, world.axis_z].iter().zip([
        localized.axis_x,
        localized.axis_y,
        localized.axis_z,
    ]) {
        let len = |v: [f32; 4]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((len(*a) - len(b)).abs() < 2.0e-6);
    }
}

#[test]
fn taper_and_infill_resolve_source_bounds_in_both_orders() {
    use eas3l_schema::opcodes::{OP_POP_POINT, OP_PUSH_POINT, OP_TAPER};

    for amount in [-0.45, 0.6] {
        let taper = RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_TAPER as i32,
            source_idx: 0,
            slot_entry: Some(PrimMirrorEntry {
                origin: [0.5, -0.2, 0.4, 0.0],
                axis_x: [1.0, 0.0, 0.0, 0.0],
                axis_y: [0.0, 1.0, 0.0, 0.0],
                axis_z: [0.0, 0.0, 1.0, 0.0],
                flags: 2,
                flip_flags: 1, // AUTO_BOUNDS, resolved from the actual prefix.
                blend_radius: amount,
                ..Default::default()
            }),
            ..Default::default()
        };
        let reference = eas3l_compile::build_scene(&delta(vec![taper.clone()]));
        let expected = &reference.chains[0];
        assert!(!expected.truncated);

        for infill_first in [false, true] {
            let modifiers = if infill_first {
                vec![infill(0), taper.clone()]
            } else {
                vec![taper.clone(), infill(0)]
            };
            let authored = delta(modifiers);
            let decoded = eas3l_esdl::decode_scene_delta(&authored.encode_esdl()).unwrap();
            assert_eq!(decoded, authored);
            let built = eas3l_compile::build_scene(&decoded);
            let chain = &built.chains[0];
            assert!(
                !chain.truncated,
                "amount={amount} infill_first={infill_first}"
            );
            assert_eq!(
                chain.bounds.quality,
                eas3l_compile::bounds::BoundQuality::ExactRules
            );
            // Infill only clips its host, so its placement cannot enlarge
            // the conservative extent or the prefix window used by Taper.
            assert_eq!(chain.output_bbox(), expected.output_bbox());
            assert_eq!(chain.bounds.core, expected.bounds.core);
            let expected_ops = if infill_first {
                [
                    OP_PUSH_POINT,
                    OP_TAPER,
                    OP_EVAL_PRIM,
                    OP_INFILL,
                    OP_POP_POINT,
                ]
            } else {
                [
                    OP_PUSH_POINT,
                    OP_TAPER,
                    OP_EVAL_PRIM,
                    OP_POP_POINT,
                    OP_INFILL,
                ]
            };
            assert_eq!(
                chain
                    .instructions
                    .iter()
                    .map(|ins| ins.op_type as u32)
                    .collect::<Vec<_>>(),
                expected_ops
            );
            let taper_slot = chain.instructions[1].idx as usize;
            let resolved = chain.mirror_slots[taper_slot];
            assert_eq!(resolved, expected.mirror_slots[0]);
            assert_ne!(resolved.flip_flags, 1);
            assert!(f32::from_bits(resolved._pad5 as u32) > resolved.origin[3]);
            assert!(f32::from_bits(resolved.flip_flags as u32) > 0.0);
            assert_eq!(chain.scopes[taper_slot].kind, ScopeKind::Taper);
            assert!(chain
                .scopes
                .iter()
                .any(|scope| scope.kind == ScopeKind::Infill));
            let local = chain.local_shadow.as_ref().unwrap().built().unwrap();
            assert_eq!(local.mirror_slots[taper_slot].origin[3], resolved.origin[3]);
            assert_eq!(local.mirror_slots[taper_slot]._pad5, resolved._pad5);
            assert_eq!(
                local.mirror_slots[taper_slot].flip_flags,
                resolved.flip_flags
            );
        }
        assert_eq!(taper.slot_entry.as_ref().unwrap().flip_flags, 1);
    }
}
