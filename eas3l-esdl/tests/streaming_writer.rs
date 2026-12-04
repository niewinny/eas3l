//! A host can append cached records through the canonical envelope writer.
use eas3l_esdl::{
    decode_scene_delta, decode_scene_delta_envelope, encode_chain_prefix, encode_mix,
    encode_profile_sources, encode_raw_modifier, encode_raw_prim, encode_scene_delta,
    encode_scene_delta_envelope_with_world_transforms, encode_scope, encode_spline,
    encode_spline_with_section_joints, PrimitivePatchHeader, SceneDeltaWriter, UpsertHeader,
};
use eas3l_model::{
    profile::ProfileOp, ChainKind, CurveKind, MixField, ObjectId, RawChainDelta, RawCurveSpline,
    RawPrimPatch, RawWorldTransformPatch, SceneDelta, PRIM_PATCH_SHAPE, PRIM_PATCH_TRANSFORM,
    WORLD_TRANSFORM_PATCH_RIGID,
};

const SCENE: &[u8] = include_bytes!("../../tests/golden/esdl21/scene_delta_fixture.bin");
const PROFILES: &[u8] = include_bytes!("../../tests/golden/esdl21/profile_scene_fixture.bin");

fn cached_record<T>(data: &mut Vec<u8>, value: &T, encode: fn(&mut Vec<u8>, &T)) {
    let mut cached = Vec::new();
    encode(&mut cached, value);
    data.extend_from_slice(&cached);
}

fn streaming(
    delta: &SceneDelta,
    prim_patches: &[RawPrimPatch],
    world_patches: &[RawWorldTransformPatch],
) -> Vec<u8> {
    let mut writer = SceneDeltaWriter::new();
    for patch in prim_patches {
        cached_record(
            writer.primitive_patch_payload(PrimitivePatchHeader::from(patch)),
            &patch.prim,
            encode_raw_prim,
        );
    }
    for patch in world_patches {
        writer.world_transform_patch(patch);
    }
    for chain in &delta.dirty {
        let data = writer.upsert_payload(UpsertHeader::from(chain));
        encode_chain_prefix(data, &chain.modifier_ranges, &chain.object_names);
        for prim in &chain.prims {
            cached_record(data, prim, encode_raw_prim);
        }
        for modifier in &chain.modifiers {
            cached_record(data, modifier, encode_raw_modifier);
        }
        for scope in &chain.scopes {
            encode_scope(data, scope);
        }
        for spline in &chain.curve_splines {
            cached_record(data, spline, encode_spline);
        }
        encode_mix(data, &chain.mix);
        encode_profile_sources(data, &chain.profile_sources);
    }
    writer.finish(delta.full_resync, &delta.removed)
}

fn world_patch(id: u32) -> RawWorldTransformPatch {
    RawWorldTransformPatch {
        main_id: ObjectId(id),
        flags: WORLD_TRANSFORM_PATCH_RIGID,
        expected_geometry_generation: 0x0123_4567_89ab_cdef,
        main_world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.0, 7.125, -3.5, 1.0,
        ],
    }
}

#[test]
fn cached_records_keep_both_independent_cross_language_goldens() {
    for frozen in [SCENE, PROFILES] {
        let delta = decode_scene_delta(frozen).unwrap();
        assert_eq!(streaming(&delta, &[], &[]), frozen);
        assert_eq!(encode_scene_delta(&delta), frozen);
    }
}

#[test]
fn mixed_patches_and_upserts_are_the_same_atomic_envelope() {
    let mut delta = decode_scene_delta(PROFILES).unwrap();
    delta.removed = vec![ObjectId(9), ObjectId(2), ObjectId(9)];
    delta.full_resync = true;
    delta.dirty[0].mix = Some(MixField {
        color: [0.2, 0.4, 0.6],
        smoothness: 0.75,
        field_type: 2,
        rounding: 0.125,
        min_scale: 1.0,
        shape_param: 4.0,
        half_extents: [1.0, 2.0, 3.0],
        inv_matrix: [0.0; 16],
    });
    let base = delta.dirty[0].base;
    let prim_patches: Vec<_> = delta.dirty[0]
        .prims
        .iter()
        .take(2)
        .enumerate()
        .map(|(index, prim)| RawPrimPatch {
            base,
            prim_index: index as u32,
            expected_obj: prim.obj,
            expected_prim_count: delta.dirty[0].prims.len() as u32,
            flags: PRIM_PATCH_TRANSFORM | PRIM_PATCH_SHAPE,
            expected_geometry_generation: u64::MAX - index as u64,
            prim: prim.clone(),
        })
        .collect();
    assert_eq!(prim_patches.len(), 2);
    let world_patches = vec![world_patch(10), world_patch(20)];
    // An empty upsert still has a prefix and optional-record flags. Place it
    // between populated records to exercise the next payload's alignment.
    delta.dirty.insert(
        1,
        RawChainDelta {
            base: ObjectId(99),
            kind: ChainKind::Standalone,
            content_hash: u64::MAX,
            prims: Vec::new(),
            modifiers: Vec::new(),
            modifier_ranges: Vec::new(),
            scopes: Vec::new(),
            curve_splines: Vec::new(),
            profile_sources: Vec::new(),
            object_names: Vec::new(),
            mix: None,
        },
    );
    let bytes = streaming(&delta, &prim_patches, &world_patches);
    assert_eq!(
        bytes,
        encode_scene_delta_envelope_with_world_transforms(&delta, &prim_patches, &world_patches)
    );
    let decoded = decode_scene_delta_envelope(&bytes).unwrap();
    assert_eq!(decoded.delta, delta);
    assert_eq!(decoded.prim_patches, prim_patches);
    assert_eq!(decoded.world_transform_patches, world_patches);
}

#[test]
fn cached_transport_preserves_nonfinite_signed_zero_and_unadmitted_geometry() {
    let mut delta = decode_scene_delta(PROFILES).unwrap();
    let prim = &mut delta.dirty[0].prims[0];
    prim.world_matrix[0] = f64::from_bits(0x7ff8_1234_5678_9abc);
    prim.bbox_center[1] = f64::NEG_INFINITY;
    prim.rounding = -0.0;
    prim.half_extents[2] = f32::from_bits(0x7fc1_2345);
    delta.dirty[0].scopes[0].origin[0] = -0.0;
    delta.dirty[0].scopes[0].array_smooth = f32::INFINITY;
    let source = &mut delta.dirty[0].profile_sources[0];
    source.units_to_model = f64::NEG_INFINITY;
    source.program.format = "unadmitted profile transport".into();
    source.program.instructions[0].op = ProfileOp::Circle {
        center: [-0.0, f64::from_bits(0x7ff8_8765_4321_abcd)],
        radius: -1.0,
    };
    let patch = RawPrimPatch {
        base: delta.dirty[0].base,
        prim_index: 0,
        expected_obj: delta.dirty[0].prims[0].obj,
        expected_prim_count: 3,
        flags: PRIM_PATCH_SHAPE,
        expected_geometry_generation: u64::MAX,
        prim: delta.dirty[0].prims[0].clone(),
    };
    let mut world = world_patch(10);
    world.main_world_matrix[5] = f64::from_bits(0x7ff8_1111_2222_3333);
    let patches = [patch];
    let worlds = [world];
    let bytes = streaming(&delta, &patches, &worlds);
    assert_eq!(
        bytes,
        encode_scene_delta_envelope_with_world_transforms(&delta, &patches, &worlds)
    );
    let decoded = decode_scene_delta_envelope(&bytes).unwrap();
    assert_eq!(
        decoded.prim_patches[0].prim.world_matrix[0].to_bits(),
        0x7ff8_1234_5678_9abc
    );
    assert_eq!(
        decoded.delta.dirty[0].prims[0].rounding.to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        decoded.delta.dirty[0].prims[0].half_extents[2].to_bits(),
        0x7fc1_2345
    );
    assert_eq!(
        decoded.world_transform_patches[0].main_world_matrix[5].to_bits(),
        0x7ff8_1111_2222_3333
    );
    assert_eq!(
        streaming(
            &decoded.delta,
            &decoded.prim_patches,
            &decoded.world_transform_patches
        ),
        bytes
    );
}

#[test]
fn empty_and_removal_only_writers_keep_header_alignment_and_order() {
    for count in 0..9 {
        for full_resync in [false, true] {
            let removed = (0..count).map(ObjectId).collect::<Vec<_>>();
            let delta = SceneDelta {
                dirty: Vec::new(),
                removed,
                full_resync,
            };
            let bytes = SceneDeltaWriter::default().finish(full_resync, &delta.removed);
            assert_eq!(bytes, encode_scene_delta(&delta));
            assert_eq!(decode_scene_delta(&bytes).unwrap(), delta);
        }
    }
}

#[test]
fn raw_joint_override_matches_every_compact_typed_joint_kind() {
    let spline = RawCurveSpline {
        kind: CurveKind::Rail,
        section_joints: (0..=u8::MAX).collect(),
        section_mirror: true,
        ..Default::default()
    };
    let mut typed = Vec::new();
    encode_spline(&mut typed, &spline);
    let mut raw = Vec::new();
    let joints = spline
        .section_joints
        .iter()
        .map(|&kind| u32::from(kind))
        .collect::<Vec<_>>();
    encode_spline_with_section_joints(&mut raw, &spline, &joints);
    assert_eq!(raw, typed);
}

#[test]
fn raw_joint_override_preserves_the_full_wire_range_after_the_same_prefix() {
    let spline = RawCurveSpline {
        kind: CurveKind::Rail,
        section_mirror: true,
        ..Default::default()
    };
    let mut ordinary = Vec::new();
    encode_spline(&mut ordinary, &spline);
    let mut raw = Vec::new();
    encode_spline_with_section_joints(&mut raw, &spline, &[u32::MAX, 256, 7]);
    // These are the exact raw joint words the Python writer sends for
    // [-1, 256, 2**40 + 7], after applying its documented u32 mask.
    // (Then ESDL21's keep-height flag, 0, after the joints.)
    let tail = [3, u32::MAX, 256, 7, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(&raw[..ordinary.len() - 8], &ordinary[..ordinary.len() - 8]);
    assert_eq!(&raw[ordinary.len() - 8..], tail);
}
