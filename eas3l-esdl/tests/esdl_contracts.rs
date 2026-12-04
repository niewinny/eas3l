//! ESDL21 is the only accepted identity for full scenes and edit transactions.
use eas3l_esdl::{
    decode_scene_delta, decode_scene_delta_envelope, encode_scene_delta,
    encode_scene_delta_envelope_with_world_transforms, DecodeError, EsdlEncode, ESDL_MAGIC,
};
use eas3l_model::ir::{CurveKind, RawCurveSpline};
use eas3l_model::{
    RawPrimPatch, RawWorldTransformPatch, SceneDelta, PRIM_PATCH_SHAPE, WORLD_TRANSFORM_PATCH_RIGID,
};

const ESDL21: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tests/golden/esdl21/scene_delta_fixture.bin"
));

#[test]
fn authoritative_golden_reencodes_byte_identically() {
    assert_eq!(ESDL_MAGIC, 0x4c44_5345);
    assert_eq!(&ESDL21[..8], b"ESDL\x15\x00\x00\x00");
    let model = decode_scene_delta(ESDL21).unwrap();
    assert_eq!(encode_scene_delta(&model), ESDL21);
}

#[test]
fn canonical_trait_and_free_writer_are_identical() {
    let model = decode_scene_delta(ESDL21).unwrap();
    assert_eq!(model.encode_esdl(), encode_scene_delta(&model));
}

#[test]
fn full_primitive_world_and_mixed_edit_transactions_round_trip() {
    let full = decode_scene_delta(ESDL21).unwrap();
    let source = &full.dirty[0];
    let prim = source.prims[0].clone();
    let primitive = RawPrimPatch {
        base: source.base,
        prim_index: 0,
        expected_obj: prim.obj,
        expected_prim_count: source.prims.len() as u32,
        flags: PRIM_PATCH_SHAPE,
        expected_geometry_generation: 0x0102_0304_0506_0708,
        prim: prim.clone(),
    };
    let world = RawWorldTransformPatch {
        main_id: source.base,
        flags: WORLD_TRANSFORM_PATCH_RIGID,
        expected_geometry_generation: 0x8070_6050_4030_2010,
        main_world_matrix: prim.world_matrix,
    };
    for (delta, primitives, worlds) in [
        (full, Vec::new(), Vec::new()),
        (SceneDelta::default(), vec![primitive.clone()], Vec::new()),
        (SceneDelta::default(), Vec::new(), vec![world.clone()]),
        (SceneDelta::default(), vec![primitive], vec![world]),
    ] {
        let bytes = encode_scene_delta_envelope_with_world_transforms(&delta, &primitives, &worlds);
        assert_eq!(&bytes[..8], b"ESDL\x15\x00\x00\x00");
        let decoded = decode_scene_delta_envelope(&bytes).unwrap();
        assert_eq!(decoded.delta, delta);
        assert_eq!(decoded.prim_patches, primitives);
        assert_eq!(decoded.world_transform_patches, worlds);
        assert_eq!(
            encode_scene_delta_envelope_with_world_transforms(
                &decoded.delta,
                &decoded.prim_patches,
                &decoded.world_transform_patches
            ),
            bytes
        );
    }
}

#[test]
fn old_magic_and_all_other_versions_fail_before_section_reads() {
    let empty = encode_scene_delta(&SceneDelta::default());
    // Literal old identity is a rejection oracle, never an encoder option.
    for magic in [ESDL_MAGIC, 0x4c44_5343, 0xdead_beef] {
        for version in [0u32, 17, 18, 19, 20, 21, u32::MAX] {
            let mut bytes = empty.clone();
            bytes[..4].copy_from_slice(&magic.to_le_bytes());
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            if magic == ESDL_MAGIC && version == 21 {
                assert!(decode_scene_delta(&bytes).is_ok());
                continue;
            }
            bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
            let error = decode_scene_delta_envelope(&bytes).unwrap_err();
            if magic != ESDL_MAGIC {
                assert_eq!(error, DecodeError::BadMagic(magic));
            } else {
                assert_eq!(error, DecodeError::BadVersion(version));
            }
            assert!(decode_scene_delta(&bytes).is_err());
        }
    }
}

/// Tag 7 was the analytic contour kind. No writer ever shipped it, so it went
/// without a format bump: it stays reserved and every reader refuses it.
#[test]
fn the_retired_curve_kind_tag_is_refused() {
    let mut delta = decode_scene_delta(ESDL21).unwrap();
    let first = [1234.5f64, -9876.25];
    delta.dirty[0].curve_splines = vec![RawCurveSpline {
        kind: CurveKind::Screw,
        poly_verts: vec![first; 3],
        ..Default::default()
    }];
    let bytes = encode_scene_delta(&delta);
    assert!(decode_scene_delta(&bytes).is_ok());
    // kind, is_cyclic, the pair count, then the first pair.
    let mut record = Vec::new();
    for word in [6u32, 0, 3] {
        record.extend(word.to_le_bytes());
    }
    for value in first {
        record.extend(value.to_le_bytes());
    }
    let at = bytes
        .windows(record.len())
        .position(|window| window == record)
        .expect("the Screw record");
    let mut retired = bytes;
    retired[at..at + 4].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(decode_scene_delta(&retired), Err(DecodeError::OutOfBounds));
}

#[test]
fn malformed_prefixes_and_counts_are_panic_free() {
    let model = decode_scene_delta(ESDL21).unwrap();
    let source = &model.dirty[0];
    let world = RawWorldTransformPatch {
        main_id: source.base,
        flags: WORLD_TRANSFORM_PATCH_RIGID,
        expected_geometry_generation: 17,
        main_world_matrix: source.prims[0].world_matrix,
    };
    let bytes =
        encode_scene_delta_envelope_with_world_transforms(&SceneDelta::default(), &[], &[world]);
    for end in 0..bytes.len() {
        let result = std::panic::catch_unwind(|| decode_scene_delta_envelope(&bytes[..end]));
        assert!(result.is_ok(), "prefix {end} panicked");
        assert!(result.unwrap().is_err(), "prefix {end} was accepted");
    }
    for offset in [12usize, 16, 24, 28] {
        let mut corrupted = bytes.clone();
        corrupted[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let result = std::panic::catch_unwind(|| decode_scene_delta_envelope(&corrupted));
        assert!(result.is_ok(), "count at {offset} panicked");
        assert!(result.unwrap().is_err(), "count at {offset} was accepted");
    }
}
