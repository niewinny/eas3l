//! Complete ESDL21 profile transport, independently of geometry admission.
use eas3l_esdl::{decode_scene_delta, encode_scene_delta, DecodeError};
use eas3l_model::{profile::*, ChainKind, ObjectId, RawChainDelta, SceneDelta};

fn sources() -> Vec<RawProfileSource> {
    serde_json::from_str(include_str!(
        "../../tests/golden/esdl21/profile_source_fixture_input.json"
    ))
    .unwrap()
}

fn chain(id: u32, profile_sources: Vec<RawProfileSource>) -> RawChainDelta {
    // The codec carries untrusted records; it must not run a geometry compiler.
    RawChainDelta {
        base: ObjectId(id),
        kind: ChainKind::Standalone,
        content_hash: u64::MAX,
        prims: Vec::new(),
        modifiers: Vec::new(),
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        profile_sources,
        object_names: Vec::new(),
        mix: None,
    }
}

fn scene() -> SceneDelta {
    SceneDelta {
        dirty: vec![chain(9, vec![sources().remove(0)])],
        removed: Vec::new(),
        full_resync: false,
    }
}

fn word(bytes: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize
}

fn find(bytes: &[u8], text: &str) -> usize {
    bytes
        .windows(text.len())
        .position(|part| part == text.as_bytes())
        .unwrap()
}

fn replace_word(bytes: &[u8], offset: usize, value: u32) -> Vec<u8> {
    let mut changed = bytes.to_vec();
    changed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    changed
}

#[test]
fn full_program_preserves_all_kinds_order_selected_identity_and_provenance() {
    let expected = scene();
    let bytes = encode_scene_delta(&expected);
    assert_eq!(&bytes[..8], b"ESDL\x15\0\0\0");
    let decoded = decode_scene_delta(&bytes).unwrap();
    assert_eq!(decoded, expected);
    assert_eq!(encode_scene_delta(&decoded), bytes);
    let program = &decoded.dirty[0].profile_sources[0].program;
    assert_eq!(program.output_slot, 9);
    assert_eq!(program.output_id, "final:clipped");
    let origin = program.origin.as_ref().unwrap();
    assert_eq!(origin.revision, u64::MAX);
    assert_eq!(origin.document_id, "drawing/日本語");
    assert_ne!(origin.authoring_output_id, program.output_id);
    let ProfileOp::Circle { center, .. } = program.instructions[0].op else {
        panic!()
    };
    assert_eq!(center[0].to_bits(), 1.0000000000000002_f64.to_bits());
    assert_eq!(center[1].to_bits(), (-0.0_f64).to_bits());
    for (instruction, boolean, wire) in [
        (4, ProfileBoolean::Union, 0_u32),
        (5, ProfileBoolean::Difference, 1),
        (6, ProfileBoolean::Intersection, 2),
        (7, ProfileBoolean::SmoothUnion, 3),
        (8, ProfileBoolean::SmoothDifference, 4),
        (9, ProfileBoolean::SmoothIntersection, 5),
    ] {
        let ProfileOp::Combine {
            boolean: actual, ..
        } = program.instructions[instruction].op
        else {
            panic!()
        };
        assert_eq!(actual, boolean);
        // Find the stable instruction ID, then its two explicit source IDs.
        let id = &program.instructions[instruction].id;
        let start = find(&bytes, id) + id.len();
        let mut offset = start + 4;
        for _ in 0..2 {
            offset += 4 + word(&bytes, offset);
        }
        assert_eq!(word(&bytes, offset), 4);
        assert_eq!(word(&bytes, offset + 4), wire as usize);
    }
}

#[test]
fn transport_does_not_canonicalize_nan_signed_zero_or_validate_geometry() {
    let mut expected = scene();
    let source = &mut expected.dirty[0].profile_sources[0];
    source.units_to_model = f64::NEG_INFINITY;
    source.program.format = "untrusted header".into();
    source.program.version = 99;
    source.program.instructions[0].op = ProfileOp::Circle {
        center: [-0.0, f64::from_bits(0x7ff8_1234_5678_9abc)],
        radius: -1.0,
    };
    // Duplicate owners are a compiler error, not a transport schema error.
    let duplicate = source.clone();
    expected.dirty[0].profile_sources.push(duplicate);
    let bytes = encode_scene_delta(&expected);
    let decoded = decode_scene_delta(&bytes).unwrap();
    assert_eq!(encode_scene_delta(&decoded), bytes);
    let source = &decoded.dirty[0].profile_sources[0];
    assert_eq!(source.units_to_model, f64::NEG_INFINITY);
    let ProfileOp::Circle { center, .. } = source.program.instructions[0].op else {
        panic!()
    };
    assert_eq!(center[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(center[1].to_bits(), 0x7ff8_1234_5678_9abc);
}

#[test]
fn every_profile_prefix_is_truncated_even_with_an_accurate_outer_length() {
    let bytes = encode_scene_delta(&scene());
    for end in 32..bytes.len() {
        let mut prefix = bytes[..end].to_vec();
        prefix[20..24].copy_from_slice(&(end as u32).to_le_bytes());
        let result = std::panic::catch_unwind(|| decode_scene_delta(&prefix));
        assert!(result.is_ok(), "prefix {end} panicked");
        assert!(result.unwrap().is_err(), "prefix {end} was accepted");
    }
}

#[test]
fn counts_and_string_lengths_are_backed_before_allocation() {
    let bytes = encode_scene_delta(&scene());
    let table = 32 + 64 + 12; // empty ranges, names and Mix flag precede profiles
    let format = find(&bytes, "easel.profile_program");
    let units = format + "easel.profile_program".len() + 4;
    let instruction_count = units + 4 + word(&bytes, units);
    let id = find(&bytes, "circle:α");
    let operation_id = find(&bytes, "region:editable");
    let loop_count = operation_id + "region:editable".len();
    for offset in [
        table,
        format - 4,
        instruction_count,
        id - 4,
        id + "circle:α".len(),
        loop_count,
        loop_count + 4,
    ] {
        let changed = replace_word(&bytes, offset, u32::MAX);
        let result = std::panic::catch_unwind(|| decode_scene_delta(&changed));
        assert!(result.is_ok(), "word {offset} panicked");
        assert!(result.unwrap().is_err(), "word {offset} was accepted");
    }
}

#[test]
fn invalid_enum_presence_boolean_and_utf8_are_recoverable() {
    let bytes = encode_scene_delta(&scene());
    let table = 32 + 64 + 12;
    let op = find(&bytes, "共用点") + "共用点".len();
    let boundary = find(&bytes, "region:editable") - 8;
    let span_geometry = find(&bytes, "original/edge") + "original/edge".len();
    let arc_geometry = find(&bytes, "hole/arc") + "hole/arc".len();
    let boolean = find(&bytes, "ordered:a") + "ordered:a".len() + 4;
    let output = bytes
        .windows("final:clipped".len())
        .rposition(|part| part == b"final:clipped")
        .unwrap();
    for offset in [
        table + 4 + 4 + 8,
        op,
        boundary,
        span_geometry,
        arc_geometry + 4 + 48,
        boolean,
        output + "final:clipped".len(),
    ] {
        let changed = replace_word(&bytes, offset, u32::MAX);
        assert!(
            matches!(
                decode_scene_delta(&changed),
                Err(DecodeError::InvalidProfileTag(_, _))
            ),
            "tag {offset}"
        );
    }
    let mut invalid = bytes.clone();
    invalid[find(&bytes, "easel.profile_program")] = 0xff;
    assert_eq!(decode_scene_delta(&invalid), Err(DecodeError::InvalidUtf8));
}

#[test]
fn profile_reader_cannot_consume_a_following_upsert() {
    let mut source = scene();
    source.dirty.push(chain(10, vec![sources().remove(1)]));
    let bytes = encode_scene_delta(&source);
    assert_eq!(decode_scene_delta(&bytes).unwrap(), source);
    let data = 32 + 2 * 64;
    let next = data + word(&bytes, 32 + 64 + 32);
    let format = find(&bytes, "easel.profile_program");
    let changed = replace_word(&bytes, format - 4, (next - format + 1) as u32);
    assert_eq!(decode_scene_delta(&changed), Err(DecodeError::Truncated));
    let changed = replace_word(&bytes, data + 12, 2);
    assert!(decode_scene_delta(&changed).is_err());
}

#[test]
fn finite_and_known_empty_payloads_mix_without_special_wire_flags() {
    let mut source = scene();
    source
        .dirty
        .extend([chain(10, Vec::new()), chain(11, vec![sources().remove(1)])]);
    let bytes = encode_scene_delta(&source);
    let decoded = decode_scene_delta(&bytes).unwrap();
    assert_eq!(decoded, source);
    assert!(decoded.dirty[1].profile_sources.is_empty());
    let ProfileOp::Boundary { loops, .. } =
        &decoded.dirty[2].profile_sources[0].program.instructions[0].op
    else {
        panic!()
    };
    assert!(loops.is_empty());
}

#[test]
fn mixed_value_patch_and_profile_upsert_envelopes_keep_fixed_record_strides() {
    use eas3l_esdl::{
        decode_scene_delta_envelope, encode_scene_delta_envelope_with_world_transforms,
    };
    use eas3l_model::{
        RawPrimPatch, RawWorldTransformPatch, PRIM_PATCH_SHAPE, WORLD_TRANSFORM_PATCH_RIGID,
    };
    let ordinary = decode_scene_delta(include_bytes!(
        "../../tests/golden/esdl21/scene_delta_fixture.bin"
    ))
    .unwrap();
    let prim = ordinary.dirty[0].prims[0].clone();
    let patch = RawPrimPatch {
        base: ObjectId(1000),
        prim_index: 0,
        expected_obj: prim.obj,
        expected_prim_count: 1,
        flags: PRIM_PATCH_SHAPE,
        expected_geometry_generation: 0x0123_4567_89ab_cdef,
        prim,
    };
    let world = RawWorldTransformPatch {
        main_id: ObjectId(1001),
        flags: WORLD_TRANSFORM_PATCH_RIGID,
        expected_geometry_generation: u64::MAX,
        main_world_matrix: ordinary.dirty[0].prims[0].world_matrix,
    };
    let source = scene();
    let bytes = encode_scene_delta_envelope_with_world_transforms(
        &source,
        std::slice::from_ref(&patch),
        std::slice::from_ref(&world),
    );
    assert_eq!(word(&bytes, 24), 1);
    assert_eq!(word(&bytes, 28), 1);
    // 32-byte patch records followed by the unchanged 64-byte upsert record.
    assert_eq!(word(&bytes, 32), 1000);
    assert_eq!(word(&bytes, 64), 1001);
    assert_eq!(word(&bytes, 96), 9);
    let decoded = decode_scene_delta_envelope(&bytes).unwrap();
    assert_eq!(decoded.delta, source);
    assert_eq!(decoded.prim_patches, vec![patch]);
    assert_eq!(decoded.world_transform_patches, vec![world]);
}

#[test]
fn payload_bounds_follow_physical_offsets_not_upsert_header_order() {
    let mut source = scene();
    source.dirty.push(chain(10, vec![sources().remove(1)]));
    let mut bytes = encode_scene_delta(&source);
    let first = bytes[32..96].to_vec();
    let second = bytes[96..160].to_vec();
    bytes[32..96].copy_from_slice(&second);
    bytes[96..160].copy_from_slice(&first);
    source.dirty.swap(0, 1);
    assert_eq!(decode_scene_delta(&bytes).unwrap(), source);
}
