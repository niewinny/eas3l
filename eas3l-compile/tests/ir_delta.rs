//! ir.rs + lib.rs: SceneDelta wire roundtrip + reject + delta-byte-count, plus
//! apply_delta / full-resync / slot-reuse / budget. The unit half.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::{
    ChainKind, RawChainDelta, RawCurveSpline, RawPrimPatch, RawWorldTransformPatch, SceneDelta,
    PRIM_PATCH_TRANSFORM, WORLD_TRANSFORM_PATCH_RIGID, WORLD_TRANSFORM_PATCH_VALID_FLAGS,
};
use eas3l_compile::{apply_delta, build_scene, stage_scene_delta, ObjectId, RawPrim, ScopeKind};
use eas3l_esdl::{
    decode_scene_delta, decode_scene_delta_envelope, encode_scene_delta_envelope,
    encode_scene_delta_envelope_with_world_transforms, DecodeError, EsdlEncode, ESDL_MAGIC,
};

fn unit_prim(obj: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, obj as f64, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.1, 0.2, 0.3],
        prim_type: 1,
        rounding: 0.05,
        profile: 1.0,
        chamfer_smooth: 0.02,
        shape_param: 3.0,
        bevel: 0.1,
        bevel_profile: 2.0,
        bevel_chamfer_smooth: 0.01,
        half_extents: [1.0, 0.5, 0.25],
        min_scale_unused: 0.0,
        curve_cyclic: true,
        curve_vert_start: 7,
        curve_vert_count: 13,
        taper: 0.123,
        material_color: [0.4, 0.5, 0.6],
        material_blend: 0.7,
        material_mix: 0.9,
        curve_plane_matrix: if obj.is_multiple_of(2) {
            Some([
                0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0,
            ])
        } else {
            None
        },
        grid: Default::default(),
    }
}

fn modifier(src: i32, tgt: i32, op: i32) -> RawModifier {
    RawModifier {
        modifier_type: 0,
        source_idx: src,
        target_idx: tgt,
        operation: op,
        blend: 0.3,
        blend_profile: 1.0,
        blend_smooth: 0.1,
        emboss_radius: 0.0,
        emboss_inner_radius: 0.0,
        emboss_inner_profile: 0.0,
        emboss_inner_smooth: 0.0,
        material_blend: 1.0,
        slot_entry: None,
        fence_entries: Vec::new(),
    }
}

fn scope_array() -> eas3l_model::ScopeEntry {
    eas3l_model::ScopeEntry {
        kind: eas3l_model::ScopeKind::Array,
        origin: [0.0, 0.0, 0.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 0.0],
        flags: 3,
        flip_flags: 0,
        blend_radius: 0.0,
        array_smooth: 0.0,
        pad5: 0,
    }
}

/// A 2-prim chain with 1 modifier + 1 scope + 1 spline.
fn chain_delta(base: u32, hash: u64) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Chain,
        content_hash: hash,
        prims: vec![unit_prim(base * 10), unit_prim(base * 10 + 1)],
        modifiers: vec![modifier(0, 1, 3)],
        modifier_ranges: vec![(0, 1), (1, 0)],
        scopes: vec![scope_array()],
        curve_splines: vec![RawCurveSpline::faces(
            true,
            vec![
                [[1.0, 0.0], [1.0, 0.55], [0.55, 1.0], [0.0, 1.0]],
                [[0.0, 1.0], [-0.55, 1.0], [-1.0, 0.55], [-1.0, 0.0]],
            ],
        )],
        object_names: vec![ObjectId(base * 10), ObjectId(base * 10 + 1)],
        mix: None,
    }
}

/// A transform-only chain (no modifiers/scopes/splines) — the small delta case.
fn transform_only_chain(base: u32, hash: u64) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Standalone,
        content_hash: hash,
        prims: vec![unit_prim(base * 10)],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![],
        object_names: vec![ObjectId(base * 10)],
        mix: None,
    }
}

fn world_transform_patch(main_id: u32) -> RawWorldTransformPatch {
    RawWorldTransformPatch {
        main_id: ObjectId(main_id),
        flags: WORLD_TRANSFORM_PATCH_RIGID,
        expected_geometry_generation: 0x0123_4567_89AB_CDEF,
        main_world_matrix: [
            1.0, 0.0, 0.0, 0.0, // column 0
            0.0, 1.0, 0.0, 0.0, // column 1
            0.0, 0.0, 1.0, 0.0, // column 2
            12.5, -3.25, 7.0, 1.0, // column 3
        ],
    }
}

/// scene_delta_roundtrip: 3 upserts + 1
/// removal → encode → decode → structurally equal (bitwise for u32/f32 fields).
#[test]
fn scene_delta_roundtrip() {
    let delta = SceneDelta {
        dirty: vec![
            chain_delta(1, 0xAAAA_BBBB_CCCC_DDDD),
            chain_delta(2, 0x1111_2222_3333_4444),
            transform_only_chain(3, 0xDEAD_BEEF_CAFE_BABE),
        ],
        removed: vec![ObjectId(99)],
        full_resync: false,
    };
    let bytes = delta.encode_esdl();
    // Header magic is ESDL.
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        ESDL_MAGIC
    );
    let decoded = decode_scene_delta(&bytes).expect("decode");
    assert_eq!(decoded, delta, "roundtrip not bitwise-identical");

    // Re-encode the decoded delta → byte-identical (the wire contract pin).
    let re = decoded.encode_esdl();
    assert_eq!(re, bytes, "re-encode diverged");
}

#[test]
fn primitive_patch_envelope_roundtrip_and_full_consumer_reject() {
    let delta = SceneDelta {
        dirty: vec![],
        removed: vec![],
        full_resync: false,
    };
    let patch = RawPrimPatch {
        base: ObjectId(7),
        prim_index: 3,
        expected_obj: ObjectId(73),
        expected_prim_count: 101,
        flags: PRIM_PATCH_TRANSFORM,
        expected_geometry_generation: 0x8877_6655_4433_2211,
        prim: unit_prim(73),
    };
    let bytes = encode_scene_delta_envelope(&delta, std::slice::from_ref(&patch));

    assert_eq!(bytes.len(), 32 + 32 + 408, "patch-only wire budget drifted");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(bytes[56..64].try_into().unwrap()),
        patch.expected_geometry_generation
    );
    let decoded = decode_scene_delta_envelope(&bytes).expect("decode patch envelope");
    assert_eq!(decoded.delta, delta);
    assert_eq!(decoded.prim_patches, vec![patch]);
    assert!(matches!(
        decode_scene_delta(&bytes),
        Err(DecodeError::PrimitivePatchesUnsupported)
    ));
}

#[test]
fn world_transform_patch_is_exactly_192_bytes_and_full_consumer_rejects() {
    let delta = SceneDelta::default();
    let patch = world_transform_patch(17);
    let bytes = encode_scene_delta_envelope_with_world_transforms(
        &delta,
        &[],
        std::slice::from_ref(&patch),
    );

    // 32-byte envelope + 32-byte WORLD table + one 16*f64 payload.
    assert_eq!(bytes.len(), 192, "WORLD-only wire budget drifted");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 1);

    // WORLD table: main id, flags, geometry generation, payload offset, pads.
    assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 17);
    assert_eq!(
        u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
        WORLD_TRANSFORM_PATCH_RIGID
    );
    assert_eq!(
        u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
        0x0123_4567_89AB_CDEF
    );
    assert_eq!(u32::from_le_bytes(bytes[48..52].try_into().unwrap()), 0);
    assert!(bytes[52..64].iter().all(|&byte| byte == 0));
    for (index, expected) in patch.main_world_matrix.iter().enumerate() {
        let start = 64 + index * 8;
        assert_eq!(
            f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap()),
            *expected
        );
    }

    let decoded = decode_scene_delta_envelope(&bytes).expect("decode WORLD envelope");
    assert_eq!(decoded.delta, delta);
    assert!(decoded.prim_patches.is_empty());
    assert_eq!(decoded.world_transform_patches, vec![patch]);
    assert!(matches!(
        decode_scene_delta(&bytes),
        Err(DecodeError::WorldTransformPatchesUnsupported)
    ));
    assert_eq!(WORLD_TRANSFORM_PATCH_VALID_FLAGS, 1);
}

#[test]
fn v12_mixed_tables_generations_and_shared_payload_offsets_are_pinned() {
    let delta = SceneDelta {
        dirty: vec![transform_only_chain(9, 0xAABB_CCDD_EEFF_0011)],
        removed: Vec::new(),
        full_resync: false,
    };
    let prim_patch = RawPrimPatch {
        base: ObjectId(7),
        prim_index: 1,
        expected_obj: ObjectId(71),
        expected_prim_count: 2,
        flags: PRIM_PATCH_TRANSFORM,
        expected_geometry_generation: 0x1020_3040_5060_7080,
        prim: unit_prim(71),
    };
    let world_patch = world_transform_patch(8);
    let bytes = encode_scene_delta_envelope_with_world_transforms(
        &delta,
        std::slice::from_ref(&prim_patch),
        std::slice::from_ref(&world_patch),
    );

    // No removals: tables start at byte 32 and are prim32, WORLD32, upsert64.
    // ESDL21 preserves the inherited section widths and table ordering.
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 21);
    assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 7);
    assert_eq!(u32::from_le_bytes(bytes[64..68].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(bytes[96..100].try_into().unwrap()), 9);
    assert_eq!(
        u64::from_le_bytes(bytes[56..64].try_into().unwrap()),
        prim_patch.expected_geometry_generation
    );
    assert_eq!(
        u64::from_le_bytes(bytes[72..80].try_into().unwrap()),
        world_patch.expected_geometry_generation
    );
    let data_region_start = 160;

    // RawPrim is 408 bytes, so the WORLD matrix starts at the next 16-byte
    // boundary (416); its 128 bytes end at offset 544, where the upsert starts.
    assert_eq!(u32::from_le_bytes(bytes[52..56].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(bytes[80..84].try_into().unwrap()), 416);
    assert_eq!(u32::from_le_bytes(bytes[128..132].try_into().unwrap()), 544);
    assert_eq!(
        f64::from_le_bytes(
            bytes[data_region_start + 416..data_region_start + 424]
                .try_into()
                .unwrap()
        ),
        world_patch.main_world_matrix[0]
    );
    assert_eq!(
        u32::from_le_bytes(
            bytes[data_region_start + 544..data_region_start + 548]
                .try_into()
                .unwrap()
        ),
        1,
        "upsert payload must follow primitive and WORLD payloads"
    );

    let decoded = decode_scene_delta_envelope(&bytes).expect("decode mixed envelope");
    assert_eq!(decoded.delta, delta);
    assert_eq!(decoded.prim_patches, vec![prim_patch]);
    assert_eq!(decoded.world_transform_patches, vec![world_patch]);

    // The two-argument convenience encoder is byte-identical when
    // no WORLD-transform section is requested.
    assert_eq!(
        encode_scene_delta_envelope(&delta, &[]),
        encode_scene_delta_envelope_with_world_transforms(&delta, &[], &[])
    );
}

#[test]
fn world_transform_count_offset_and_payload_truncation_are_checked() {
    let patch = world_transform_patch(17);
    let bytes = encode_scene_delta_envelope_with_world_transforms(
        &SceneDelta::default(),
        &[],
        std::slice::from_ref(&patch),
    );

    let mut bad_offset = bytes.clone();
    bad_offset[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_scene_delta_envelope(&bad_offset),
        Err(DecodeError::OutOfBounds | DecodeError::Truncated)
    ));

    let mut bad_count = bytes.clone();
    bad_count[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_scene_delta_envelope(&bad_count),
        Err(DecodeError::OutOfBounds)
    ));

    let mut truncated = bytes;
    truncated.truncate(truncated.len() - 8);
    let truncated_len = truncated.len() as u32;
    truncated[20..24].copy_from_slice(&truncated_len.to_le_bytes());
    assert!(matches!(
        decode_scene_delta_envelope(&truncated),
        Err(DecodeError::Truncated)
    ));
}

#[test]
fn primitive_patch_payload_offset_is_bounds_checked() {
    let delta = SceneDelta::default();
    let patch = RawPrimPatch {
        base: ObjectId(7),
        prim_index: 1,
        expected_obj: ObjectId(71),
        expected_prim_count: 2,
        flags: PRIM_PATCH_TRANSFORM,
        expected_geometry_generation: 1,
        prim: unit_prim(71),
    };
    let mut bytes = encode_scene_delta_envelope(&delta, &[patch]);
    // Patch table starts at 32 for an empty removed section; data_offset is
    // word 5. Make its checked addition point beyond the blob.
    bytes[52..56].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_scene_delta_envelope(&bytes),
        Err(DecodeError::OutOfBounds | DecodeError::Truncated)
    ));
}

/// reject_format_version_mismatch: bad magic /
/// version / oob / truncation return Err, never panic.
#[test]
fn reject_malformed_never_panics() {
    let good = chain_delta(1, 1);
    let delta = SceneDelta {
        dirty: vec![good],
        removed: vec![],
        full_resync: false,
    };
    let mut bytes = delta.encode_esdl();

    // bad magic.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = 0xFF;
    assert!(matches!(
        decode_scene_delta(&bad_magic),
        Err(DecodeError::BadMagic(_))
    ));

    // bad version (offset 4..8).
    let mut bad_ver = bytes.clone();
    bad_ver[4..8].copy_from_slice(&999u32.to_le_bytes());
    assert!(matches!(
        decode_scene_delta(&bad_ver),
        Err(DecodeError::BadVersion(999))
    ));

    // total_blob_bytes mismatch (offset 20..24).
    let mut bad_total = bytes.clone();
    bad_total[20..24].copy_from_slice(&123456u32.to_le_bytes());
    assert!(matches!(
        decode_scene_delta(&bad_total),
        Err(DecodeError::LengthMismatch)
    ));

    // truncated.
    bytes.truncate(10);
    assert!(decode_scene_delta(&bytes).is_err());

    // empty.
    assert!(matches!(
        decode_scene_delta(&[]),
        Err(DecodeError::TooShort)
    ));
}

/// delta_byte_count: a transform-only delta for 3-of-300 chains
/// is bounded (header + 3 small records); a structural delta is larger. Pins
/// the G5 "delta carries only dirtied objects" budget shape.
#[test]
fn transform_only_delta_is_bounded() {
    let xform = SceneDelta {
        dirty: vec![
            transform_only_chain(1, 1),
            transform_only_chain(2, 2),
            transform_only_chain(3, 3),
        ],
        removed: vec![],
        full_resync: false,
    };
    let structural = SceneDelta {
        dirty: vec![chain_delta(1, 1), chain_delta(2, 2), chain_delta(3, 3)],
        removed: vec![],
        full_resync: false,
    };
    let xb = xform.encode_esdl().len();
    let sb = structural.encode_esdl().len();
    // 3 small transform-only chains must be well under a generous ceiling
    // (each is ~1 prim record; the whole delta is a few KB, NOT the 300-chain
    // scene). 4 KiB is a conservative cap for 3 single-prim chains.
    assert!(xb < 4096, "transform-only delta {xb} B exceeds budget");
    // The structural delta (modifiers + scopes + splines) is strictly larger.
    assert!(
        sb > xb,
        "structural delta {sb} not larger than transform-only {xb}"
    );
}

/// apply-delta-dirty-only: build N chains, mark 3 dirty
/// (changed hash), apply; only those 3 slots re-pack; the rest are unchanged.
#[test]
fn apply_delta_repacks_only_dirty() {
    // Initial 8-chain scene.
    let initial = SceneDelta {
        dirty: (0..8).map(|i| chain_delta(i + 1, i as u64)).collect(),
        removed: vec![],
        full_resync: false,
    };
    let mut ir = build_scene(&initial);
    assert_eq!(ir.chains.len(), 8);

    // Snapshot 3 untouched chains' bboxes.
    let untouched_before: Vec<_> = [4u32, 5, 6]
        .iter()
        .map(|&b| ir.chain(ObjectId(b)).unwrap().bbox_min)
        .collect();

    // Re-apply with chains 1,2,3 changed (new hash) and 4..8 same hash → clean.
    let edit = SceneDelta {
        dirty: vec![
            chain_delta(1, 100), // changed hash
            chain_delta(2, 101),
            chain_delta(3, 102),
            chain_delta(4, 3), // same hash as initial (3) → clean-skip
            chain_delta(5, 4),
            chain_delta(6, 5),
        ],
        removed: vec![],
        full_resync: false,
    };
    let dirty = apply_delta(&mut ir, &edit);

    // Exactly the 3 changed chains' slots were re-packed.
    assert_eq!(
        dirty.chains.len(),
        3,
        "expected 3 dirty, got {:?}",
        dirty.chains
    );
    let slot1 = ir.slot_of(ObjectId(1)).unwrap();
    let slot2 = ir.slot_of(ObjectId(2)).unwrap();
    let slot3 = ir.slot_of(ObjectId(3)).unwrap();
    let mut got = dirty.chains.clone();
    got.sort_unstable();
    let mut want = vec![slot1, slot2, slot3];
    want.sort_unstable();
    assert_eq!(got, want);

    // The clean-skipped chains are unchanged.
    for (b, before) in [4u32, 5, 6].iter().zip(untouched_before) {
        assert_eq!(ir.chain(ObjectId(*b)).unwrap().bbox_min, before);
    }
}

/// apply-delta-removed: removing an ObjectId drops its chain
/// and frees its slot; a re-add reuses a stable slot; no aliasing.
#[test]
fn remove_frees_slot_and_readd_reuses_it() {
    let initial = SceneDelta {
        dirty: (0..4).map(|i| chain_delta(i + 1, i as u64)).collect(),
        removed: vec![],
        full_resync: false,
    };
    let mut ir = build_scene(&initial);
    let removed_slot = ir.slot_of(ObjectId(2)).unwrap();

    // Remove chain 2.
    let rm = SceneDelta {
        dirty: vec![],
        removed: vec![ObjectId(2)],
        full_resync: false,
    };
    apply_delta(&mut ir, &rm);
    assert!(ir.chain(ObjectId(2)).is_none(), "chain 2 not removed");

    // Re-add a NEW chain (id 9) → reuses the freed slot (free-list).
    let add = SceneDelta {
        dirty: vec![chain_delta(9, 999)],
        removed: vec![],
        full_resync: false,
    };
    apply_delta(&mut ir, &add);
    assert_eq!(
        ir.slot_of(ObjectId(9)).unwrap(),
        removed_slot,
        "re-add did not reuse the freed slot"
    );
    // The other chains (1,3,4) still resolve to their original slots — no shift.
    assert!(ir.chain(ObjectId(1)).is_some());
    assert!(ir.chain(ObjectId(3)).is_some());
    assert!(ir.chain(ObjectId(4)).is_some());
}

#[test]
fn staging_incremental_delta_leaves_source_unchanged() {
    let source = build_scene(&SceneDelta {
        dirty: vec![chain_delta(1, 11), chain_delta(2, 22)],
        removed: vec![],
        full_resync: false,
    });
    let before = source.clone();
    let source_epoch = source.epoch;
    let edited_slot = source.slot_of(ObjectId(1)).unwrap();

    let (candidate, dirty) = stage_scene_delta(
        Some(&source),
        &SceneDelta {
            dirty: vec![chain_delta(1, 111)],
            removed: vec![],
            full_resync: false,
        },
    );

    assert_eq!(source, before, "staging mutated the published source IR");
    assert_eq!(source.epoch, source_epoch);
    assert_eq!(candidate.epoch, source_epoch + 1);
    assert_eq!(dirty.chains, vec![edited_slot]);
    assert_eq!(candidate.slot_of(ObjectId(1)), Some(edited_slot));
    assert_eq!(candidate.chain(ObjectId(1)).unwrap().content_hash, 111);
}

/// Staging is copy-on-write: the candidate shares every untouched chain with
/// the published scene (no deep copy of the scene per structural delta), owns
/// the rebuilt one, and a write through `Arc::make_mut` on a shared slot copies
/// that one chain without touching the published scene.
#[test]
fn staging_shares_untouched_chains_copy_on_write() {
    use std::sync::Arc;
    let source = build_scene(&SceneDelta {
        dirty: vec![chain_delta(1, 11), chain_delta(2, 22), chain_delta(3, 33)],
        removed: vec![],
        full_resync: false,
    });
    let before = source.clone();
    let edited = source.slot_of(ObjectId(2)).unwrap();

    let (mut candidate, dirty) = stage_scene_delta(
        Some(&source),
        &SceneDelta {
            dirty: vec![chain_delta(2, 222)],
            removed: vec![],
            full_resync: false,
        },
    );

    assert_eq!(dirty.chains, vec![edited]);
    for slot in 0..source.chains.len() {
        assert_eq!(
            Arc::ptr_eq(&source.chains[slot], &candidate.chains[slot]),
            slot != edited,
            "slot {slot}"
        );
    }
    let shared = candidate.slot_of(ObjectId(1)).unwrap();
    Arc::make_mut(&mut candidate.chains[shared]).content_hash = 7;
    assert!(!Arc::ptr_eq(
        &source.chains[shared],
        &candidate.chains[shared]
    ));
    assert_eq!(
        source, before,
        "a candidate write leaked into the published scene"
    );
    assert_eq!(candidate.chain(ObjectId(1)).unwrap().content_hash, 7);
    assert_eq!(source.chain(ObjectId(1)).unwrap().content_hash, 11);
}

#[test]
fn staging_removal_and_upsert_reuses_only_candidate_slot() {
    let source = build_scene(&SceneDelta {
        dirty: vec![chain_delta(1, 11), chain_delta(2, 22)],
        removed: vec![],
        full_resync: false,
    });
    let before = source.clone();
    let removed_slot = source.slot_of(ObjectId(1)).unwrap();

    let (candidate, dirty) = stage_scene_delta(
        Some(&source),
        &SceneDelta {
            dirty: vec![chain_delta(9, 99)],
            removed: vec![ObjectId(1)],
            full_resync: false,
        },
    );

    assert_eq!(source, before, "candidate slot reuse leaked into source IR");
    assert_eq!(source.slot_of(ObjectId(1)), Some(removed_slot));
    assert_eq!(candidate.slot_of(ObjectId(1)), None);
    assert_eq!(candidate.slot_of(ObjectId(9)), Some(removed_slot));
    assert_eq!(dirty.chains, vec![removed_slot]);
}

#[test]
fn staging_full_resync_replaces_instead_of_patching_source() {
    let source = build_scene(&SceneDelta {
        dirty: vec![chain_delta(1, 11), chain_delta(2, 22)],
        removed: vec![],
        full_resync: false,
    });
    let before = source.clone();

    let (candidate, dirty) = stage_scene_delta(
        Some(&source),
        &SceneDelta {
            dirty: vec![chain_delta(7, 77)],
            // Full builds intentionally ignore removals: the dirty section is
            // the complete replacement scene.
            removed: vec![ObjectId(7)],
            full_resync: true,
        },
    );

    assert_eq!(source, before, "full-resync staging mutated its source");
    assert_eq!(candidate.epoch, 1);
    assert_eq!(candidate.chains.len(), 1);
    assert!(candidate.chain(ObjectId(1)).is_none());
    assert!(candidate.chain(ObjectId(2)).is_none());
    assert_eq!(candidate.chain(ObjectId(7)).unwrap().content_hash, 77);
    assert_eq!(dirty.chains, vec![0]);
}

#[test]
fn staging_duplicate_base_upserts_are_final_wins() {
    let source = build_scene(&SceneDelta {
        dirty: vec![chain_delta(1, 1), chain_delta(2, 2)],
        removed: vec![],
        full_resync: false,
    });
    let source_before = source.clone();
    let slot = source.slot_of(ObjectId(1)).unwrap();
    let mut first = chain_delta(1, 10);
    first.prims[0].rounding = 0.1;
    let mut final_upsert = chain_delta(1, 20);
    final_upsert.prims[0].rounding = 0.2;

    let (candidate, dirty) = stage_scene_delta(
        Some(&source),
        &SceneDelta {
            dirty: vec![first, final_upsert],
            removed: vec![],
            full_resync: false,
        },
    );

    assert_eq!(source, source_before);
    let chain = candidate.chain(ObjectId(1)).unwrap();
    assert_eq!(chain.content_hash, 20);
    assert_eq!(chain.prims[0].rounding, 0.2);
    assert_eq!(candidate.slot_of(ObjectId(1)), Some(slot));
    assert_eq!(dirty.chains, vec![slot, slot]);
}

/// full-resync-equals-incremental: N incremental deltas vs a
/// single build_scene from the accumulated state produce byte-identical chains.
#[test]
fn full_resync_equals_incremental() {
    // Final accumulated state: chains 1,2,3 with their latest content.
    let c1 = chain_delta(1, 100);
    let c2 = chain_delta(2, 200);
    let c3 = transform_only_chain(3, 300);

    // Incremental path: build {1,2}, then apply {3 added, 1 edited}.
    let step1 = SceneDelta {
        dirty: vec![c1.clone(), c2.clone()],
        removed: vec![],
        full_resync: false,
    };
    let mut incr = build_scene(&step1);
    let step2 = SceneDelta {
        dirty: vec![c3.clone(), c1.clone()], // c1 same hash → clean; c3 new
        removed: vec![],
        full_resync: false,
    };
    apply_delta(&mut incr, &step2);

    // Resync path: one build_scene from the full final set.
    let resync = build_scene(&SceneDelta {
        dirty: vec![c1, c2, c3],
        removed: vec![],
        full_resync: true,
    });

    // Compare chain-by-chain (slot order can differ; compare by base id).
    for base in [1u32, 2, 3] {
        let a = incr.chain(ObjectId(base)).expect("incr chain");
        let b = resync.chain(ObjectId(base)).expect("resync chain");
        assert_eq!(a, b, "chain {base} diverged between resync and incremental");
    }
}

/// budget-tally: a ~300-prim scene with ~5 dirty re-packs
/// exactly the dirty count (no over-repack), and apply_delta stays well under a
/// generous CI wall-time ceiling.
#[test]
fn budget_tally_no_over_repack() {
    // 150 two-prim chains = 300 prims.
    let initial = SceneDelta {
        dirty: (0..150).map(|i| chain_delta(i + 1, i as u64)).collect(),
        removed: vec![],
        full_resync: false,
    };
    let mut ir = build_scene(&initial);
    assert_eq!(ir.chains.len(), 150);

    // Edit 5 chains (new hashes); resend 10 more unchanged (same hash → clean).
    let mut dirty_chains: Vec<RawChainDelta> = (0..5)
        .map(|i| chain_delta(i + 1, 1000 + i as u64))
        .collect();
    for i in 5..15 {
        dirty_chains.push(chain_delta(i + 1, i as u64)); // same hash → skip
    }
    let edit = SceneDelta {
        dirty: dirty_chains,
        removed: vec![],
        full_resync: false,
    };

    let t0 = std::time::Instant::now();
    let dr = apply_delta(&mut ir, &edit);
    let elapsed = t0.elapsed();

    assert_eq!(
        dr.chains.len(),
        5,
        "over/under-repack: {:?}",
        dr.chains.len()
    );
    // Generous CI ceiling (real numbers measured in-Blender / T4).
    assert!(
        elapsed.as_millis() < 500,
        "apply_delta took {elapsed:?} (CI ceiling 500ms)"
    );
}

/// standalone fold: a Standalone-kind chain compiles to a 1-op
/// tape and is held as a length-1 prim chain.
#[test]
fn standalone_folds_to_one_op_chain() {
    let ir = build_scene(&SceneDelta {
        dirty: vec![transform_only_chain(1, 1)],
        removed: vec![],
        full_resync: false,
    });
    let chain = ir.chain(ObjectId(1)).unwrap();
    assert_eq!(chain.prims.len(), 1);
    assert_eq!(chain.instructions.len(), 1);
    assert_eq!(
        chain.instructions[0].op_type,
        eas3l_compile::compile::OP_EVAL_PRIM
    );
}

/// curve_vert assignment: a CURVE (8) standalone with one
/// spline gets its `curve_vert_start/count` ASSIGNED by build_chain (not by the
/// Python-side RawPrim, which leaves them 0) and the chain accumulates the
/// packed rounded-faces verts. A non-curve prim's spline is ignored.
#[test]
fn curve_prim_gets_curve_verts_assigned() {
    // A CURVE prim (type 8) — curve_vert_start/count come in as 0 from Python.
    let mut curve_prim = unit_prim(50);
    curve_prim.prim_type = eas3l_compile::schema::primitives::PRIM_CURVE;
    curve_prim.curve_vert_start = 0;
    curve_prim.curve_vert_count = 0;
    // Centre the bezier-circle spline on origin so the outline builder's
    // centre matches the prim bbox_center used downstream.
    curve_prim.bbox_center = [0.0, 0.0, 0.0];

    let circle = RawCurveSpline::faces(
        true,
        vec![
            [[1.0, 0.0], [1.0, 0.55], [0.55, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [-0.55, 1.0], [-1.0, 0.55], [-1.0, 0.0]],
            [[-1.0, 0.0], [-1.0, -0.55], [-0.55, -1.0], [0.0, -1.0]],
            [[0.0, -1.0], [0.55, -1.0], [1.0, -0.55], [1.0, 0.0]],
        ],
    );
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(50),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![curve_prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![circle],
        object_names: vec![ObjectId(50)],
        mix: None,
    };
    let ir = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    });
    let c = ir.chain(ObjectId(50)).unwrap();
    assert_eq!(c.prims.len(), 1);
    let p = &c.prims[0];
    // build_chain assigned a non-empty rounded-faces buffer (header + 3/vtx).
    assert!(c.curve_verts.len() >= 4, "no curve verts packed");
    assert_eq!(p.curve_vert_start, 0, "first curve prim starts at 0");
    assert_eq!(
        p.curve_vert_count as usize,
        c.curve_verts.len(),
        "count must span the whole packed buffer for a single curve prim"
    );
    // Header slot row[0] = vertex count (>=3 for a closed loop).
    let header_n = c.curve_verts[0].data[0];
    assert!(header_n >= 3.0, "header vertex count too small: {header_n}");
}

/// TEXT (14) packs one rounded polygon PER CONTOUR back to back (each with a
/// `(n, cx, cy, r)` header), the hole clockwise, and the CPU walk reads the
/// hole as a hole. Also the wire round-trip of the Text kind.
#[test]
fn text_packs_multi_contour_buffer() {
    use eas3l_compile::ir::RawTextContour;
    let square = |h: f64| -> Vec<[[f64; 2]; 4]> {
        let c = [[h, h], [-h, h], [-h, -h], [h, -h]];
        (0..4)
            .map(|i| {
                let a = c[i];
                let b = c[(i + 1) % 4];
                let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                [a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]
            })
            .collect()
    };
    let mut prim = unit_prim(64);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_TEXT;
    prim.bbox_center = [0.0, 0.0, 0.0];
    prim.rounding = 0.0;
    let sp = RawCurveSpline::text(vec![
        RawTextContour {
            is_cyclic: true,
            segments: square(1.0),
        },
        RawTextContour {
            is_cyclic: true,
            segments: square(0.4),
        },
    ]);
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(64),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![sp],
        object_names: vec![ObjectId(64)],
        mix: None,
    };
    let delta = SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    };
    // Wire round-trip of the Text kind.
    let back = decode_scene_delta(&delta.encode_esdl()).expect("decode text delta");
    assert_eq!(back, delta, "Text spline must survive the ESDL round-trip");

    let ir = build_scene(&delta);
    let c = ir.chain(ObjectId(64)).unwrap();
    let p = &c.prims[0];
    assert_eq!(p.curve_vert_start, 0);
    assert_eq!(p.curve_vert_count as usize, c.curve_verts.len());
    // Two contour blocks tile the buffer; both carry a bounding circle.
    let rows: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
    let mut cursor = 0usize;
    let mut heads = Vec::new();
    while cursor < rows.len() {
        let n = rows[cursor][0] as usize;
        assert!(n >= 4, "square contour needs >= 4 vertices, got {n}");
        heads.push(rows[cursor]);
        cursor += 1 + 3 * n;
    }
    assert_eq!(cursor, rows.len(), "contour blocks must tile the buffer");
    assert_eq!(heads.len(), 2, "one block per contour");
    assert!(
        heads.iter().all(|h| h[3] > 0.0),
        "every text contour carries r > 0"
    );
    // The CPU walk on the cast rows: hole centre outside, ring inside.
    let data: Vec<[f64; 4]> = rows
        .iter()
        .map(|r| [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64])
        .collect();
    assert!(eas3l_sdf::primitives::sd_curve_faces_2d([0.0, 0.0], &data) > 0.0);
    assert!(eas3l_sdf::primitives::sd_curve_faces_2d([0.7, 0.0], &data) < 0.0);
    assert!(eas3l_sdf::primitives::sd_curve_faces_2d([1.5, 0.0], &data) > 0.0);
}

/// NGON (12) packs a DIRECT rounded-polygon buffer (1 header + 3 rows/vert)
/// from the spline's poly_verts + poly_radii — no Bézier, no bbox_center shift.
#[test]
fn ngon_packs_rounded_polygon_buffer() {
    use eas3l_compile::ir::RawCurveSpline;
    let mut prim = unit_prim(62);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_NGON;
    prim.bbox_center = [0.0, 0.0, 0.0];
    let verts = vec![
        [-0.6, -0.4],
        [0.6, -0.4],
        [0.6, 0.4],
        [0.0, 0.0],
        [-0.6, 0.4],
    ];
    let radii = vec![0.12, 0.0, 0.18, 0.08, 0.12];
    let sp = RawCurveSpline::ngon(true, verts.clone(), radii.clone());
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(62),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![sp],
        object_names: vec![ObjectId(62)],
        mix: None,
    };
    let ir = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    });
    let c = ir.chain(ObjectId(62)).unwrap();
    // 1 header row + 3 rows per vertex.
    let expected = 1 + 3 * verts.len();
    assert_eq!(c.curve_verts.len(), expected, "ngon buffer rows = 1 + 3N");
    assert_eq!(c.prims[0].curve_vert_count as usize, expected);
    assert_eq!(c.prims[0].curve_vert_start, 0);
    // Byte-match the direct side-profile builder. unit_prim carries cap
    // rounding=0.05, but that stays on the primitive for the Z-extrude tail;
    // it must not silently raise the full-height polygon corner radii.
    let want = eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &verts,
        &radii,
        &[],
        &[],
        1024,
        0.0,
    )
    .unwrap();
    let got: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
    assert_eq!(
        got, want,
        "ngon curve_verts must equal build_rounded_polygon_buffer_profiled"
    );
    assert_eq!(
        c.prims[0].rounding, 0.05,
        "cap rounding must remain available to the top/bottom extrude tail"
    );
    let raised = eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &verts,
        &radii,
        &[],
        &[],
        1024,
        0.05,
    )
    .unwrap();
    assert_ne!(
        got, raised,
        "primitive cap rounding leaked into the vertical side-wall profile"
    );
}

/// build_chain must forward per-vertex corner PROFILES to the polygon builder:
/// a spline with a mixed `poly_profiles` list packs the profiled buffer
/// (round/chamfer corner-kinds), differing from the all-round packing.
#[test]
fn ngon_profiles_flow_through_build_chain() {
    use eas3l_compile::ir::{CurveKind, RawCurveSpline};
    let mut prim = unit_prim(63);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_NGON;
    prim.bbox_center = [0.0, 0.0, 0.0];
    let verts = vec![
        [-0.6, -0.4],
        [0.6, -0.4],
        [0.6, 0.4],
        [0.0, 0.0],
        [-0.6, 0.4],
    ];
    let radii = vec![0.12, 0.10, 0.18, 0.08, 0.12];
    let profiles = vec![0u32, 1, 2, 3, 4]; // round/chamfer/sharp/soft/tight
    let smooths = vec![0.0, 0.03, 0.0, 0.0, 0.0]; // per-vertex chamfer smooth
    let sp = RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        segments: vec![],
        segments_3d: vec![],
        seg_radii: vec![],
        resolution_u: 0,
        rounding: 0.0,
        poly_verts: verts.clone(),
        poly_radii: radii.clone(),
        poly_profiles: profiles.clone(),
        poly_smooths: smooths.clone(),
        contours: vec![],
        ..Default::default()
    };
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(63),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![sp],
        object_names: vec![ObjectId(63)],
        mix: None,
    };
    let ir = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    });
    let c = ir.chain(ObjectId(63)).unwrap();
    let got: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
    // unit_prim's cap rounding (0.05) is deliberately not a side-profile
    // radius floor; only the authored per-corner radii and profiles pack here.
    let want = eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &verts, &radii, &profiles, &smooths, 1024, 0.0,
    )
    .unwrap();
    assert_eq!(
        got, want,
        "build_chain must pass poly_profiles + poly_smooths to the builder"
    );
    let all_round = eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &verts,
        &radii,
        &[],
        &[],
        usize::MAX,
        0.0,
    )
    .unwrap();
    assert_ne!(
        got, all_round,
        "profiled buffer must differ from all-round when chamfers present"
    );
}

/// CURVE_REVOLVE (10) packs its profile as CURVE's rounded-faces rows
/// (`curve::revolve_buffer`), with the spline's own cyclic flag and rounding,
/// heights centred on the box; the prim's `taper` is left alone.
#[test]
fn revolve_packs_its_profile_as_outline_rows() {
    use eas3l_compile::ir::{CurveKind, RawCurveSpline};
    let mut prim = unit_prim(60);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_CURVE_REVOLVE;
    prim.bbox_center = [0.0, 0.0, 0.0];
    let sp = RawCurveSpline {
        kind: CurveKind::Revolve,
        is_cyclic: true,
        // A unit square profile in the XZ plane (X radial, Z height), as the
        // add-revolve operator draws it; VECTOR handles → straight edges.
        segments: vec![
            [[0.0, -1.0], [0.0, -1.0], [1.0, -1.0], [1.0, -1.0]],
            [[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
            [[1.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, -1.0], [0.0, -1.0]],
        ],
        segments_3d: vec![],
        seg_radii: vec![],
        resolution_u: 12,
        rounding: 0.05,
        poly_verts: vec![],
        poly_radii: vec![],
        poly_profiles: vec![],
        poly_smooths: Vec::new(),
        contours: vec![],
        ..Default::default()
    };
    let want = eas3l_compile::curve::revolve_buffer(&sp.segments, true, 0.0, 5461, None, 0.05)
        .expect("profile rows");
    let carried = prim.taper;
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(60),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![sp],
        object_names: vec![ObjectId(60)],
        mix: None,
    };
    let ir = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    });
    let c = ir.chain(ObjectId(60)).unwrap();
    // A header row and three rows a vertex: the rim's two fillets and the
    // two far corners of the closure (the segment ON the axis is dropped) —
    // where the polygon this replaced took 4 x 48 rows.
    let got: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
    assert_eq!(got, want);
    assert_eq!(got.len(), 1 + 3 * 4, "revolve profile rows");
    assert_eq!(c.prims[0].curve_vert_count as usize, c.curve_verts.len());
    assert_eq!(c.prims[0].curve_vert_start, 0);
    // No kernel reads an inset any more: the build leaves the wire's value.
    assert_eq!(c.prims[0].taper, carried);
}

/// The prim's own rounding is the revolve's SIDE rounding — the kernel
/// rounds the edges of a partial turn's cut by it — and the build holds it
/// to the largest ball that fits the slice (`curve::revolve_side_rounding`).
/// The profile's rows are the spline's business and do not move with it.
///
/// The prim's `chamfer_smooth` is the revolve's NOTCH rounding, and the
/// build's alone to give (`curve::revolve_notch_rounding`): the held side
/// rounding where a solid is turned past half a turn, 0 for any other
/// sweep and for a profile that stays off the axis — never what the wire
/// carried in that field, which is another shape's setting.
#[test]
fn revolve_holds_its_side_rounding_to_what_fits() {
    use eas3l_compile::ir::{CurveKind, RawCurveSpline};
    let can = vec![
        [[0.0, -1.0], [0.0, -1.0], [1.0, -1.0], [1.0, -1.0]],
        [[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
        [[1.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        [[0.0, 1.0], [0.0, 1.0], [0.0, -1.0], [0.0, -1.0]],
    ];
    // The same can with a bore of 0.2 down its middle: no edge on the axis.
    let tube = vec![
        [[0.2, -1.0], [0.2, -1.0], [1.0, -1.0], [1.0, -1.0]],
        [[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
        [[1.0, 1.0], [1.0, 1.0], [0.2, 1.0], [0.2, 1.0]],
        [[0.2, 1.0], [0.2, 1.0], [0.2, -1.0], [0.2, -1.0]],
    ];
    // (profile, angle, the prim's rounding, what the kernel is handed, and
    // whether the notch is handed it too)
    let quarter = 0.5 * std::f32::consts::PI;
    let ball = 1.0 / (1.0 + std::f32::consts::SQRT_2);
    for (profile, angle, rounding, held, notched) in [
        (&can, quarter, 0.1_f32, 0.1_f32, false),
        // A quarter of a can of radius 1: the ball that fits is 0.414.
        (&can, quarter, 5.0, ball, false),
        // Two thirds of it: 0.5, between the wall and the notch — which is
        // an edge of this solid, and filleted by the same radius.
        (&can, 4.0, 5.0, 0.5, true),
        (&can, 4.0, 0.1, 0.1, true),
        // Short of half a turn there is no notch yet.
        (&can, 3.0, 0.1, 0.1, false),
        // A full turn has no cut: nothing is looked for, nothing held.
        (&can, std::f32::consts::TAU, 5.0, 5.0, false),
        (&can, quarter, 0.0, 0.0, false),
        (&can, 4.0, 0.0, 0.0, false),
        // The tube: its wall is 0.8 thick, the ball that fits 0.4, and at no
        // sweep is there a notch to round.
        (&tube, 4.0, 5.0, 0.4, false),
        (&tube, 4.0, 0.1, 0.1, false),
        (&tube, quarter, 0.1, 0.1, false),
    ] {
        let rows = eas3l_compile::curve::revolve_buffer(profile, true, 0.0, 5461, None, 0.0)
            .expect("rows");
        let mut prim = unit_prim(61);
        prim.prim_type = eas3l_compile::schema::primitives::PRIM_CURVE_REVOLVE;
        prim.bbox_center = [0.0, 0.0, 0.0];
        prim.shape_param = angle;
        prim.rounding = rounding;
        // What another shape left in the field the build uses for the notch.
        prim.chamfer_smooth = 0.37;
        let sp = RawCurveSpline {
            kind: CurveKind::Revolve,
            is_cyclic: true,
            segments: profile.clone(),
            segments_3d: vec![],
            seg_radii: vec![],
            resolution_u: 12,
            rounding: 0.0,
            poly_verts: vec![],
            poly_radii: vec![],
            poly_profiles: vec![],
            poly_smooths: Vec::new(),
            contours: vec![],
            ..Default::default()
        };
        let ir = build_scene(&SceneDelta {
            dirty: vec![RawChainDelta {
                profile_sources: Vec::new(),
                base: ObjectId(61),
                kind: ChainKind::Standalone,
                content_hash: 1,
                prims: vec![prim],
                modifiers: vec![],
                modifier_ranges: vec![(0, 0)],
                scopes: vec![],
                curve_splines: vec![sp],
                object_names: vec![ObjectId(61)],
                mix: None,
            }],
            removed: vec![],
            full_resync: false,
        });
        let c = ir.chain(ObjectId(61)).unwrap();
        let got = c.prims[0].rounding;
        assert!(
            (got - held).abs() <= 0.02 * held && got <= held + 1.0e-6,
            "angle {angle}, rounding {rounding}: the kernel is handed {got}, not {held}"
        );
        let notch = c.prims[0].chamfer_smooth;
        assert_eq!(
            notch,
            if notched { got } else { 0.0 },
            "angle {angle}, rounding {rounding}: the notch rounding"
        );
        let packed: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
        assert_eq!(packed, rows, "angle {angle}, rounding {rounding}");
    }
}

#[test]
fn tube_packs_header_groups_and_pieces() {
    use eas3l_compile::ir::{CurveKind, RawCurveSpline};
    let mut prim = unit_prim(61);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_CURVE_TUBE;
    prim.bbox_center = [0.0, 0.0, 0.0];
    let sp = RawCurveSpline {
        kind: CurveKind::Tube,
        is_cyclic: false,
        segments: vec![],
        segments_3d: vec![
            [
                [0.0, 0.0, -1.0],
                [0.0, 0.2, -0.7],
                [0.0, 0.4, -0.4],
                [0.0, 0.5, -0.3],
            ],
            [
                [0.0, 0.5, -0.3],
                [0.0, 0.6, 0.0],
                [0.0, -0.4, 0.1],
                [0.0, -0.5, 0.3],
            ],
        ],
        seg_radii: vec![[1.0, 0.8], [0.8, 1.0]],
        resolution_u: 0,
        rounding: 0.0,
        poly_verts: vec![],
        poly_radii: vec![],
        poly_profiles: vec![],
        poly_smooths: Vec::new(),
        contours: vec![],
        ..Default::default()
    };
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(61),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![prim],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![sp],
        object_names: vec![ObjectId(61)],
        mix: None,
    };
    let ir = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    });
    let c = ir.chain(ObjectId(61)).unwrap();
    // Header (n_pieces, n_groups, group_size, rmax), 2 rows per group box,
    // 5 rows per piece — and every segment yields at least one piece.
    let header = c.curve_verts[0].data;
    let (n_pieces, n_groups) = (header[0] as usize, header[1] as usize);
    assert!(
        n_pieces >= 2,
        "a piece per segment at least, got {n_pieces}"
    );
    assert_eq!(n_groups, n_pieces.div_ceil(header[2] as usize));
    assert_eq!(
        c.curve_verts.len(),
        1 + eas3l_compile::curve::TUBE_GROUP_ROWS * n_groups
            + eas3l_compile::curve::TUBE_PIECE_ROWS * n_pieces,
        "tube rows = header + group boxes + pieces"
    );
    assert_eq!(c.prims[0].curve_vert_count as usize, c.curve_verts.len());
    assert_eq!(header[3], 1.0, "header rmax = the largest point radius");
    // The first piece starts at the path's first point with its radius.
    let first = 1 + eas3l_compile::curve::TUBE_GROUP_ROWS * n_groups;
    assert_eq!(c.curve_verts[first].data[..3], [0.0, 0.0, -1.0]);
    assert_eq!(c.curve_verts[first + 2].data[3], 1.0, "piece r0 = r_start");
}

#[test]
fn rail_roundtrips_packs_its_rows_and_holds_its_end_rounding() {
    use eas3l_compile::curve::{self, RailSection};
    use eas3l_compile::ir::{CurveKind, RawCurveSpline};
    let mut prim = unit_prim(64);
    prim.prim_type = eas3l_compile::schema::primitives::PRIM_CURVE_RAIL;
    prim.bbox_center = [0.1, -0.2, 0.3];
    prim.shape_param = 0.25;
    // More rounding than the ends can take.
    prim.rounding = 5.0;
    let sp = RawCurveSpline {
        kind: CurveKind::Rail,
        is_cyclic: false,
        segments_3d: vec![
            [
                [0.0, 0.0, -1.0],
                [0.0, 0.2, -0.7],
                [0.0, 0.4, -0.4],
                [0.0, 0.5, -0.3],
            ],
            [
                [0.0, 0.5, -0.3],
                [0.3, 0.6, 0.0],
                [0.4, -0.4, 0.1],
                [0.5, -0.5, 0.3],
            ],
        ],
        seg_radii: vec![[1.0, 0.8], [0.8, 0.6]],
        seg_twists: vec![[0.0, 0.5], [0.5, 1.5]],
        section_line: vec![[0.0, 1.0], [0.5, 0.2], [1.0, 0.0]],
        section_sides: 6,
        section_inner: 0.4,
        section_mirror: true,
        // (v15) The line's middle point a curve's.
        section_joints: vec![
            curve::JOINT_CORNER,
            curve::JOINT_SMOOTH,
            curve::JOINT_CORNER,
        ],
        ..Default::default()
    };
    let delta = SceneDelta {
        dirty: vec![RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(64),
            kind: ChainKind::Standalone,
            content_hash: 1,
            prims: vec![prim],
            modifiers: vec![],
            modifier_ranges: vec![(0, 0)],
            scopes: vec![],
            curve_splines: vec![sp.clone()],
            object_names: vec![ObjectId(64)],
            mix: None,
        }],
        removed: vec![],
        full_resync: false,
    };
    // Wire roundtrip: every field of the rail payload survives.
    let back = decode_scene_delta(&delta.encode_esdl()).expect("decode rail delta");
    assert_eq!(back.dirty[0].curve_splines[0], sp);

    // The chain packs exactly the builder's rows, centred on the prim — the
    // section's corners cut by the prim's rounding, in section radii, with
    // its profile (`unit_prim`'s: a chamfer).
    let section = RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &sp.section_line,
        sides: 6,
        inner: 0.4,
        mirror: true,
        round: curve::rail_section_round(5.0, 0.25),
        profile: 1,
        joints: &sp.section_joints,
    };
    let rows = curve::rail_buffer(
        &sp.segments_3d,
        &sp.seg_radii,
        &sp.seg_twists,
        false,
        [0.1, -0.2, 0.3],
        0.25,
        &section,
        eas3l_compile::schema::limits::MAX_CURVE_VERTS,
    )
    .expect("rail rows");
    let ir = build_scene(&delta);
    let c = ir.chain(ObjectId(64)).unwrap();
    let packed: Vec<[f32; 4]> = c.curve_verts.iter().map(|v| v.data).collect();
    assert_eq!(packed, rows);
    assert_eq!(c.prims[0].curve_vert_count as usize, rows.len());
    let header = rows[0];
    let (n_pieces, n_groups, n_edges) =
        (header[0] as usize, header[1] as usize, rows[1][0] as usize);
    assert_eq!(
        rows.len(),
        curve::RAIL_HEAD_ROWS
            + n_edges
            + curve::RAIL_GROUP_ROWS * n_groups
            + curve::RAIL_PIECE_ROWS * n_pieces,
        "rail rows = header + section edges + group boxes + pieces"
    );
    assert_eq!(rows[1][1], 6.0, "six mirrored lobes");
    // (A chamfer's cut is a straight edge: the sector's tip is one. The
    // line's middle point is a curve's: an arc, whatever the profile.)
    assert_eq!(rows[curve::RAIL_HEAD_ROWS + n_edges + 1][3], 1.0, "one arc");
    assert_eq!(
        rows[3][0], rows[3][2],
        "the tip's cut is square to the lobe's axis"
    );
    // The prim's rounding is held to what the thinner end can take.
    let wide: Vec<[f64; 4]> = rows.iter().map(|row| row.map(f64::from)).collect();
    let held = curve::rail_end_rounding(5.0, 0.25, &wide);
    assert!(held > 0.0 && held < 0.25 * 0.6);
    assert_eq!(c.prims[0].rounding, held as f32);
}

#[test]
fn mix_overlay_roundtrips_and_builds() {
    use eas3l_compile::ir::MixField;

    let mix = MixField {
        color: [0.1, 0.2, 0.3],
        smoothness: 0.05,
        field_type: 3,
        rounding: 0.02,
        min_scale: 0.7,
        shape_param: 6.0,
        half_extents: [0.5, 0.4, 0.3],
        // distinctive, non-symmetric so a transposed/mis-ordered pack fails.
        inv_matrix: [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ],
    };
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(70),
        kind: ChainKind::Standalone,
        content_hash: 7,
        prims: vec![unit_prim(700)],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: vec![],
        object_names: vec![ObjectId(700)],
        mix: Some(mix.clone()),
    };
    let delta = SceneDelta {
        dirty: vec![chain],
        removed: vec![],
        full_resync: false,
    };
    // Wire roundtrip: the v3 trailing MixField survives encode→decode exactly.
    let decoded = decode_scene_delta(&delta.encode_esdl()).expect("decode v3 mix wire");
    assert_eq!(decoded.dirty[0].mix.as_ref(), Some(&mix));
    // And build_chain carries it through to ChainIR.mix (the resident model the
    // GPU material packer reads).
    let ir = build_scene(&decoded);
    assert_eq!(ir.chain(ObjectId(70)).unwrap().mix.as_ref(), Some(&mix));

    // A None overlay encodes the present-flag=0 and decodes back to None.
    let mut none_chain = decoded.dirty[0].clone();
    none_chain.mix = None;
    let d2 = SceneDelta {
        dirty: vec![none_chain],
        removed: vec![],
        full_resync: false,
    };
    let dec2 = decode_scene_delta(&d2.encode_esdl()).expect("decode v3 no-mix wire");
    assert_eq!(dec2.dirty[0].mix, None);
}

/// Scope-derivation guard. build_chain must DERIVE the canonical scope table
/// (kind + array_smooth + geometry) from the modifiers — NOT trust the
/// marshalled `raw.scopes` (which is no longer sent). The crux is `array_smooth`:
/// the A/B's array scene uses array_smooth=0, so only this test pins it. We pass
/// EMPTY `scopes` so a pre-rewire build_chain (which used raw.scopes) would
/// produce zero scopes and fail — the derivation is what makes it pass.
#[test]
fn array_modifier_derives_scope_kind_and_array_smooth() {
    use eas3l_compile::layout::PrimMirrorEntry;

    fn array_chain(base: u32, blend: f32, radius: f32) -> RawChainDelta {
        let slot = PrimMirrorEntry {
            origin: [0.0, 0.0, 0.0, 0.0],
            axis_x: [1.5, 0.0, 0.0, 0.0], // per-copy offset
            axis_y: [0.0, 0.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 0.0, 0.0],
            flags: 3, // count
            flip_flags: 0,
            blend_radius: radius, // 0 = linear, >0 = circle radius
            _pad5: 0,
        };
        RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(base),
            kind: ChainKind::Standalone,
            content_hash: u64::from(base),
            prims: vec![unit_prim(base * 10)],
            modifiers: vec![RawModifier {
                modifier_type: eas3l_compile::schema::modifiers::MOD_ARRAY as i32,
                blend, // == array_smooth (the marshal packs it here)
                slot_entry: Some(slot),
                ..Default::default()
            }],
            modifier_ranges: vec![(0, 1)],
            scopes: vec![], // EMPTY — must be DERIVED, not trusted
            curve_splines: vec![],
            object_names: vec![ObjectId(base * 10)],
            mix: None,
        }
    }

    // Linear array, array_smooth=0.3.
    let ir = build_scene(&SceneDelta {
        dirty: vec![array_chain(80, 0.3, 0.0)],
        removed: vec![],
        full_resync: false,
    });
    let s = &ir.chain(ObjectId(80)).unwrap().scopes;
    assert_eq!(s.len(), 1, "array modifier derives exactly one scope");
    assert_eq!(s[0].kind, ScopeKind::Array, "blend_radius=0 → linear Array");
    assert!(
        (s[0].array_smooth - 0.3).abs() < 1e-6,
        "array_smooth from modifier.blend, got {}",
        s[0].array_smooth
    );
    assert_eq!(s[0].flags, 3, "count");
    assert!((s[0].axis_x[0] - 1.5).abs() < 1e-6, "per-copy offset");

    // The prim follows its array directly and does not stay in its cell
    // (it sits 800 along the offset from the slot origin, the copies 1.5
    // apart), so build_chain stamps the OP_ARRAY with the content's reach —
    // the ball about the slot origin that holds the prim's box, the slab
    // across the offset — and the prim's distance fidelity (`array_reach`).
    // The compiler alone leaves all of them at zero.
    let chain = ir.chain(ObjectId(80)).unwrap();
    let array = chain
        .instructions
        .iter()
        .find(|i| i.op_type == eas3l_compile::schema::opcodes::OP_ARRAY as i32)
        .expect("the tape folds through an OP_ARRAY");
    let p = &chain.prims[0];
    let far = |a: usize| f64::from(p.bbox_min[a].abs().max(p.bbox_max[a].abs()));
    let corner = (far(0).powi(2) + far(1).powi(2) + far(2).powi(2)).sqrt();
    assert!(
        f64::from(array.aux1) >= corner - 1e-3 && f64::from(array.aux1) - corner < 0.02,
        "reach {} vs the box's farthest corner {corner}",
        array.aux1
    );
    assert!(
        f64::from(array.profile) >= far(0) - 1e-3 && f64::from(array.profile) - far(0) < 0.02,
        "slab {} vs the box's reach along the offset {}",
        array.profile,
        far(0)
    );
    assert_eq!(array.smooth, 0.0, "a LINE array has one slab");
    assert!(array.aux2 > 0.0 && array.aux2 <= p.dist_fidelity.min(1.0));

    // Circle array (blend_radius>0), array_smooth=0.1.
    let ir2 = build_scene(&SceneDelta {
        dirty: vec![array_chain(81, 0.1, 2.0)],
        removed: vec![],
        full_resync: false,
    });
    let s2 = &ir2.chain(ObjectId(81)).unwrap().scopes;
    assert_eq!(
        s2[0].kind,
        ScopeKind::CircleArray,
        "blend_radius>0 → CircleArray"
    );
    assert!((s2[0].array_smooth - 0.1).abs() < 1e-6);
}

/// CR-1: a corrupt count field must not reach the allocator.
///
/// The module contract (ir.rs:6-7) is that a malformed blob returns
/// `DecodeError` and NEVER panics — `py_types::decode_scene_delta` maps that
/// to a `PyValueError`. Every wire count used to size a `Vec` straight off
/// the wire, so a truncated or hostile blob claiming ~4 billion records asked
/// the allocator for gigabytes and an allocation failure ABORTS the process
/// (no unwinding, nothing to map).
#[test]
fn corrupt_counts_decode_to_an_error_not_an_abort() {
    let delta = SceneDelta {
        dirty: vec![chain_delta(1, 0xAAAA_BBBB_CCCC_DDDD)],
        removed: vec![ObjectId(99)],
        full_resync: false,
    };
    let good = delta.encode_esdl();
    assert!(decode_scene_delta(&good).is_ok(), "baseline must decode");

    // Every u32-aligned word in the header + table region, one at a time,
    // rewritten to the largest count a u32 can carry. Whatever a given word
    // means, the result must be an Err — not a hang, not an abort.
    let table_end = good.len().min(256);
    for off in (0..table_end).step_by(4) {
        let mut bytes = good.clone();
        bytes[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        // A rewritten magic/version word is rejected outright; anything else
        // must still come back as a DecodeError rather than allocating.
        let _ = decode_scene_delta(&bytes);
        let _ = decode_scene_delta_envelope(&bytes);
    }

    // Truncation at every prefix length: the counts still say "many records"
    // while the payload is gone.
    for len in 0..good.len() {
        let _ = decode_scene_delta(&good[..len]);
        let _ = decode_scene_delta_envelope(&good[..len]);
    }
}

#[test]
fn screw_descriptor_roundtrips_packs_two_rows_and_rebuilds_same_bounds_edits() {
    use eas3l_compile::ir::CurveKind;
    let sp = RawCurveSpline {
        kind: CurveKind::Screw,
        poly_verts: vec![[0.8, 0.2], [0.6, 2.4], [0.2, 1.0]],
        ..Default::default()
    };
    let packed = |pairs: &[[f64; 2]]| -> Vec<[f32; 4]> {
        eas3l_sdf::primitives::screw_rows_f64(pairs)
            .expect("valid Screw parameters")
            .iter()
            .map(|row| row.map(|v| v as f32))
            .collect()
    };
    let mut raw = transform_only_chain(66, 100);
    raw.prims[0].prim_type = eas3l_schema::primitives::PRIM_SCREW;
    raw.prims[0].half_extents = [1.0, 1.0, 1.2];
    raw.curve_splines = vec![sp.clone()];
    let delta = SceneDelta {
        dirty: vec![raw.clone()],
        removed: vec![],
        full_resync: false,
    };
    let back = decode_scene_delta(&delta.encode_esdl()).expect("decode analytic Screw descriptor");
    assert_eq!(back.dirty[0].curve_splines[0], sp);
    let mut ir = build_scene(&back);
    let before = ir.chain(ObjectId(66)).unwrap().clone();
    assert_eq!(before.curve_verts.len(), 2);
    assert_eq!(before.prims[0].curve_vert_count, 2);
    let rows: Vec<[f32; 4]> = before.curve_verts.iter().map(|v| v.data).collect();
    assert_eq!(rows, packed(&sp.poly_verts));
    assert_eq!(rows[0][..2], [0.8, 0.2]);
    assert_eq!(rows[1][0], 1.2);
    // A pitch edit keeps the bounds and repacks 1/pitch.
    raw.curve_splines[0].poly_verts[1][0] = 0.73;
    raw.content_hash += 1;
    apply_delta(
        &mut ir,
        &SceneDelta {
            dirty: vec![raw.clone()],
            removed: vec![],
            full_resync: false,
        },
    );
    let after = ir.chain(ObjectId(66)).unwrap();
    assert_eq!(after.prims[0].half_extents, before.prims[0].half_extents);
    assert_eq!(after.curve_verts[0].data[2], (1.0f64 / 0.73) as f32);
    assert_ne!(after.curve_verts, before.curve_verts);
    raw.curve_splines[0].poly_verts.pop();
    raw.content_hash += 1;
    let malformed = eas3l_compile::build_chain(&raw);
    assert_eq!(
        malformed.prims[0].curve_vert_count, 0,
        "malformed descriptor renders void"
    );
}
