//! The default codec consumes model values without a geometry compiler.

use eas3l_esdl::{
    decode_scene_delta, decode_scene_delta_envelope, encode_scene_delta,
    encode_scene_delta_envelope_with_world_transforms, EsdlEncode, SceneDeltaEnvelope,
};
use eas3l_model::{
    layout::ScopeSlot, ChainKind, ObjectId, RawChainDelta, RawModifier, RawWorldTransformPatch,
    SceneDelta, SceneEdits, WORLD_TRANSFORM_PATCH_RIGID,
};

fn source() -> SceneDelta {
    let slot = ScopeSlot {
        origin: [-0.0, f32::from_bits(0x7fc1_2345), 2.0, 0.375],
        axis_x: [1.0, 0.0, 0.0, -0.25],
        axis_y: [0.0, 1.0, 0.0, 0.5],
        axis_z: [0.0, 0.0, 1.0, -0.0],
        flags: 2,
        flip_flags: 1,
        blend_radius: 0.75,
        _pad5: 1.25f32.to_bits() as i32,
    };
    // A transport record need not be a compilable geometry transaction.
    // The codec preserves overloaded numeric lanes; it does not reinterpret them.
    SceneDelta {
        dirty: vec![RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(3),
            kind: ChainKind::Standalone,
            content_hash: 7,
            prims: Vec::new(),
            modifiers: vec![RawModifier {
                modifier_type: eas3l_model::schema::modifiers::MOD_BEND as i32,
                source_idx: 0,
                target_idx: -1,
                slot_entry: Some(slot),
                fence_entries: vec![slot],
                ..Default::default()
            }],
            modifier_ranges: Vec::new(),
            scopes: Vec::new(),
            curve_splines: Vec::new(),
            object_names: vec![ObjectId(3)],
            mix: None,
        }],
        removed: vec![ObjectId(4)],
        full_resync: false,
    }
}

fn bits(slot: &ScopeSlot) -> Vec<u32> {
    slot.origin
        .into_iter()
        .chain(slot.axis_x)
        .chain(slot.axis_y)
        .chain(slot.axis_z)
        .chain([slot.blend_radius])
        .map(f32::to_bits)
        .chain([slot.flags as u32, slot.flip_flags as u32, slot._pad5 as u32])
        .collect()
}

#[test]
fn free_and_imported_trait_encoding_are_the_same_portable_codec() {
    let delta = source();
    let free = encode_scene_delta(&delta);
    assert_eq!(free, delta.encode_esdl());
    assert_eq!(&free[..4], b"ESDL");
    let decoded = decode_scene_delta(&free).unwrap();
    assert_eq!(decoded.removed, delta.removed);
    assert_eq!(decoded.full_resync, delta.full_resync);
}

#[test]
fn neutral_scope_payloads_preserve_overloaded_w_lanes_and_float_bits() {
    let delta = source();
    let decoded = decode_scene_delta(&encode_scene_delta(&delta)).unwrap();
    let expected = &delta.dirty[0].modifiers[0];
    let actual = &decoded.dirty[0].modifiers[0];
    assert_eq!(
        bits(actual.slot_entry.as_ref().unwrap()),
        bits(expected.slot_entry.as_ref().unwrap())
    );
    assert_eq!(
        bits(&actual.fence_entries[0]),
        bits(&expected.fence_entries[0])
    );
}

#[test]
fn transport_envelope_is_the_same_atomic_model_edit_value() {
    let edits = SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: Vec::new(),
        world_transform_patches: vec![RawWorldTransformPatch {
            main_id: ObjectId(8),
            flags: WORLD_TRANSFORM_PATCH_RIGID,
            expected_geometry_generation: 0x0102_0304_0506_0708,
            main_world_matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.0, 7.125, -3.5, 1.0,
            ],
        }],
    };
    let bytes = encode_scene_delta_envelope_with_world_transforms(
        &edits.delta,
        &edits.prim_patches,
        &edits.world_transform_patches,
    );
    let transport: SceneDeltaEnvelope = decode_scene_delta_envelope(&bytes).unwrap();
    let model: SceneEdits = transport;
    assert_eq!(model, edits);
    assert_eq!(
        model.world_transform_patches[0].main_world_matrix[12].to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn every_truncated_packet_returns_an_error_without_panicking() {
    let bytes = encode_scene_delta(&source());
    for end in 0..bytes.len() {
        let result = std::panic::catch_unwind(|| decode_scene_delta_envelope(&bytes[..end]));
        assert!(result.is_ok(), "decoder panicked at prefix {end}");
        assert!(result.unwrap().is_err(), "decoder accepted prefix {end}");
    }
}
