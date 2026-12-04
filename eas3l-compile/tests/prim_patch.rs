//! Phase 3a resident primitive-value patch contract. These tests exercise the
//! public scene API rather than renderer plumbing so atomicity, lane flags,
//! topology proof, and full-build parity stay pinned at the owning layer.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::MixField;
use eas3l_compile::local::{activate_local_geometry, LocalShadow};
use eas3l_compile::{
    build_scene, commit_prepared_prim_patches, flat_difference_leaf_chain, flat_union_leaf_chain,
    prepare_prim_patches, strict_hard_difference_leaf_chain, AppliedPrimPatch, ChainIR, ChainKind,
    ObjectId, PrimPatchError, RawChainDelta, RawPrim, RawPrimPatch, RawWorldTransformPatch,
    SceneDelta, SceneIR, PRIM_PATCH_SHAPE, PRIM_PATCH_TRANSFORM, WORLD_TRANSFORM_PATCH_RIGID,
};
use eas3l_model::SceneEdits;

/// Validate and atomically apply the primitive section of a patch transaction.
fn apply_prim_patches(
    ir: &mut SceneIR,
    envelope: &SceneEdits,
) -> Result<Vec<AppliedPrimPatch>, PrimPatchError> {
    let prepared = prepare_prim_patches(ir, envelope)?;
    Ok(commit_prepared_prim_patches(ir, prepared))
}

fn analytic_prim(obj: u32, prim_type: u32, tx: f64) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, // column 0
            0.0, 1.0, 0.0, 0.0, // column 1
            0.0, 0.0, 1.0, 0.0, // column 2
            tx, 0.0, 0.0, 1.0, // translation column
        ],
        bbox_center: [0.0; 3],
        prim_type,
        rounding: 0.05,
        profile: 1.0,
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
        material_mix: 0.25,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn difference_chain(base: u32, cutter_count: usize) -> RawChainDelta {
    let mut prims = Vec::with_capacity(cutter_count + 1);
    prims.push(analytic_prim(base, eas3l_schema::primitives::PRIM_BOX, 0.0));
    for i in 1..=cutter_count {
        prims.push(analytic_prim(
            base + i as u32,
            eas3l_schema::primitives::PRIM_SPHERE,
            i as f64 * 0.5,
        ));
    }
    let modifiers = (1..=cutter_count)
        .map(|target| RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: target as i32,
            operation: eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32,
            blend: 0.0,
            material_blend: 1.0,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let object_names = prims.iter().map(|p| p.obj).collect();
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Chain,
        content_hash: 0xA5A5_1234,
        prims,
        modifiers,
        // Deliberately untrusted; build_scene re-derives the canonical ranges.
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names,
        mix: None,
    }
}

/// `base ∪ leaf_1 ∪ … ∪ leaf_n`: hard unions, or smooth unions with a real
/// blend radius, profile and smoothness (the join immediates a patch never
/// touches) and a material blend on every join.
fn union_chain(base: u32, leaf_count: usize, smooth: bool) -> RawChainDelta {
    let mut prims = Vec::with_capacity(leaf_count + 1);
    prims.push(analytic_prim(base, eas3l_schema::primitives::PRIM_BOX, 0.0));
    for i in 1..=leaf_count {
        prims.push(analytic_prim(
            base + i as u32,
            eas3l_schema::primitives::PRIM_SPHERE,
            i as f64 * 0.5,
        ));
    }
    let modifiers = (1..=leaf_count)
        .map(|target| RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: target as i32,
            operation: if smooth {
                eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32
            } else {
                eas3l_schema::booleans::BOOL_OP_UNION as i32
            },
            blend: if smooth { 0.3 } else { 0.0 },
            blend_profile: if smooth { 1.0 } else { 0.0 },
            blend_smooth: if smooth { 0.2 } else { 0.0 },
            material_blend: 0.35,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let object_names = prims.iter().map(|p| p.obj).collect();
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Chain,
        content_hash: 0xB6B6_2345,
        prims,
        modifiers,
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names,
        mix: None,
    }
}

/// `difference_chain` with cutter `smooth_index` turned into a SMOOTH
/// subtract with a real blend radius — the reference 121-primitive scene's
/// shape (119 hard cutters and one smooth one).
fn difference_chain_with_smooth_cutter(
    base: u32,
    cutter_count: usize,
    smooth_index: usize,
) -> RawChainDelta {
    let mut raw = difference_chain(base, cutter_count);
    let m = &mut raw.modifiers[smooth_index - 1];
    m.operation = eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT as i32;
    m.blend = 0.3045;
    m.blend_profile = 1.0;
    m.blend_smooth = 0.1;
    raw.content_hash = 0xD1F5_0001;
    raw
}

fn standalone_chain(base: u32) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Standalone,
        content_hash: 0x5151_0101,
        prims: vec![analytic_prim(base, eas3l_schema::primitives::PRIM_BOX, 0.0)],
        modifiers: Vec::new(),
        modifier_ranges: vec![(0, 0)],
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(base)],
        mix: None,
    }
}

fn external_mix() -> MixField {
    MixField {
        color: [0.8, 0.2, 0.1],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.03,
        min_scale: 0.75,
        shape_param: 0.4,
        half_extents: [1.0, 2.0, 3.0],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, // columns
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            -3.0, 2.0, -1.0, 1.0,
        ],
    }
}

fn scene_with(raw: &RawChainDelta) -> SceneIR {
    build_scene(&SceneDelta {
        dirty: vec![raw.clone()],
        removed: Vec::new(),
        full_resync: true,
    })
}

fn patch(raw: RawPrim, base: u32, index: u32, count: u32, flags: u32) -> RawPrimPatch {
    RawPrimPatch {
        base: ObjectId(base),
        prim_index: index,
        expected_obj: raw.obj,
        expected_prim_count: count,
        flags,
        expected_geometry_generation: 0,
        prim: raw,
    }
}

fn envelope(patches: Vec<RawPrimPatch>) -> SceneEdits {
    SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: patches,
        world_transform_patches: Vec::new(),
    }
}

fn assert_resident_unchanged(ir: &SceneIR, base: u32, epoch: u64, before: &ChainIR) {
    assert_eq!(ir.epoch, epoch, "rejected patch changed the scene epoch");
    assert_eq!(
        ir.chain(ObjectId(base)).expect("resident chain"),
        before,
        "rejected patch partially mutated the resident chain"
    );
}

fn assert_spatial_parity(actual: &ChainIR, expected: &ChainIR) {
    assert_eq!(actual.prims, expected.prims);
    assert_eq!(actual.instructions, expected.instructions);
    assert_eq!(actual.modifiers, expected.modifiers);
    assert_eq!(actual.modifier_ranges, expected.modifier_ranges);
    assert_eq!(actual.scopes, expected.scopes);
    assert_eq!(actual.bounds, expected.bounds);
    assert_eq!(actual.bbox_min, expected.bbox_min);
    assert_eq!(actual.bbox_max, expected.bbox_max);
}

#[test]
fn strict_recognizer_accepts_real_compiler_output_and_fails_closed() {
    let raw = difference_chain(10, 4);
    let ir = scene_with(&raw);
    let chain = ir.chain(ObjectId(10)).unwrap();
    assert_eq!(strict_hard_difference_leaf_chain(chain), Some(0));

    let mut malformed = chain.clone();
    malformed.instructions[4].idx = eas3l_schema::booleans::BOOL_OP_UNION as i32;
    assert_eq!(strict_hard_difference_leaf_chain(&malformed), None);

    let mut hidden_modifier = chain.clone();
    hidden_modifier.modifiers.push(RawModifier::default());
    assert_eq!(strict_hard_difference_leaf_chain(&hidden_modifier), None);

    let mut disconnected = chain.clone();
    disconnected.instructions[1].src_a = 7;
    disconnected.instructions[4].src_a = 7;
    disconnected.instructions[4].dst = 7;
    assert_eq!(strict_hard_difference_leaf_chain(&disconnected), None);
}

/// A zero-offset carve marker (Material Blend < 0, no offset) on a leaf
/// subtract compiles to the strict tape — a leaf's solid hull is the leaf, and
/// only the join's material lane differs — so the strict certificate (and the
/// sparse patch lane) holds. A nonzero offset compiles to OP_CARVE and does
/// not. Python's recognizer admits exactly this case (test_frame_drift_native).
#[test]
fn zero_offset_carve_marker_keeps_the_strict_certificate() {
    let plain = scene_with(&difference_chain(10, 4));
    let plain = plain.chain(ObjectId(10)).unwrap();
    let mut raw = difference_chain(10, 4);
    raw.modifiers[1].material_blend = -1.0;
    let carved = scene_with(&raw);
    let carved = carved.chain(ObjectId(10)).unwrap();
    assert_eq!(strict_hard_difference_leaf_chain(carved), Some(0));
    assert_eq!(
        eas3l_compile::primitive_patch_topology_kind(carved),
        Some("strict_hard_difference")
    );
    assert_eq!(plain.instructions.len(), carved.instructions.len());
    let differing: Vec<usize> = plain
        .instructions
        .iter()
        .zip(&carved.instructions)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(differing.len(), 1, "only the marked join may differ");
    let (a, b) = (
        plain.instructions[differing[0]],
        carved.instructions[differing[0]],
    );
    assert_eq!(b.aux1, -1.0);
    assert_eq!(
        eas3l_schema::InstructionEntry { aux1: a.aux1, ..b },
        a,
        "the marked join differs only in its material lane"
    );

    raw.modifiers[1].emboss_radius = 0.1;
    let offset = scene_with(&raw);
    assert_eq!(
        eas3l_compile::primitive_patch_topology_kind(offset.chain(ObjectId(10)).unwrap()),
        None
    );
}

#[test]
fn authoritative_upserts_rebuild_the_patch_topology_certificate() {
    let raw = difference_chain(50, 2);
    let mut ir = scene_with(&raw);
    let leaf_patch = patch(raw.prims[1].clone(), 50, 1, 3, PRIM_PATCH_TRANSFORM);
    apply_prim_patches(&mut ir, &envelope(vec![leaf_patch.clone()]))
        .expect("strict resident certificate");

    let mut mixed = raw.clone();
    mixed.content_hash += 1;
    mixed.mix = Some(external_mix());
    eas3l_compile::apply_delta(
        &mut ir,
        &SceneDelta {
            dirty: vec![mixed],
            removed: Vec::new(),
            full_resync: false,
        },
    );
    assert!(matches!(
        apply_prim_patches(&mut ir, &envelope(vec![leaf_patch.clone()])),
        Err(PrimPatchError::UnsupportedTopology { base: ObjectId(50) })
    ));

    let mut restored = raw.clone();
    restored.content_hash += 2;
    eas3l_compile::apply_delta(
        &mut ir,
        &SceneDelta {
            dirty: vec![restored],
            removed: Vec::new(),
            full_resync: false,
        },
    );
    apply_prim_patches(&mut ir, &envelope(vec![leaf_patch]))
        .expect("strict certificate rebuilt after authoritative replacement");
}

#[test]
fn transform_patch_matches_a_fresh_full_build() {
    let raw = difference_chain(100, 2);
    let mut ir = scene_with(&raw);
    let epoch = ir.epoch;
    let slot = ir.slot_of(ObjectId(100)).unwrap();
    let untouched_base = ir.chain(ObjectId(100)).unwrap().prims[0].clone();
    let old_material = ir.chain(ObjectId(100)).unwrap().prims[1].material_color;

    let mut moved = raw.prims[1].clone();
    moved.world_matrix[12] = 9.25;
    let got = apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(moved.clone(), 100, 1, 3, PRIM_PATCH_TRANSFORM)]),
    )
    .expect("transform patch");
    assert_eq!(
        got,
        vec![AppliedPrimPatch {
            base: ObjectId(100),
            chain_slot: slot,
            prim_index: 1,
        }]
    );
    assert_eq!(ir.epoch, epoch + 1);
    assert_eq!(ir.chain(ObjectId(100)).unwrap().prims[0], untouched_base);
    assert_eq!(
        ir.chain(ObjectId(100)).unwrap().prims[1].material_color,
        old_material
    );
    assert_eq!(ir.chain(ObjectId(100)).unwrap().content_hash, 0);

    let mut expected_raw = raw;
    expected_raw.prims[1] = moved;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(100)).unwrap(),
        expected.chain(ObjectId(100)).unwrap(),
    );
}

#[test]
fn multiple_transform_and_shape_patches_recompute_each_chain_once_with_full_parity() {
    let raw = difference_chain(200, 3);
    let mut ir = scene_with(&raw);
    let mut moved = raw.prims[1].clone();
    moved.world_matrix[13] = -3.5;
    let mut reshaped = raw.prims[3].clone();
    reshaped.half_extents = [2.0, 0.3, 1.25];
    reshaped.rounding = 0.2;

    let got = apply_prim_patches(
        &mut ir,
        &envelope(vec![
            patch(moved.clone(), 200, 1, 4, PRIM_PATCH_TRANSFORM),
            patch(reshaped.clone(), 200, 3, 4, PRIM_PATCH_SHAPE),
        ]),
    )
    .expect("two patches in one chain");
    assert_eq!(got.len(), 2);

    let mut expected_raw = raw;
    expected_raw.prims[1] = moved;
    expected_raw.prims[3] = reshaped;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(200)).unwrap(),
        expected.chain(ObjectId(200)).unwrap(),
    );
}

#[test]
fn root_and_leaf_shape_batch_matches_a_fresh_full_build() {
    let raw = difference_chain(250, 2);
    let mut ir = scene_with(&raw);
    let mut root = raw.prims[0].clone();
    root.half_extents = [2.5, 1.25, 0.75];
    root.rounding = 0.18;
    let mut leaf = raw.prims[2].clone();
    leaf.half_extents = [0.2, 1.7, 0.4];

    apply_prim_patches(
        &mut ir,
        &envelope(vec![
            patch(root.clone(), 250, 0, 3, PRIM_PATCH_SHAPE),
            patch(leaf.clone(), 250, 2, 3, PRIM_PATCH_SHAPE),
        ]),
    )
    .expect("coalesced root + leaf SHAPE batch");

    let mut expected_raw = raw;
    expected_raw.prims[0] = root;
    expected_raw.prims[2] = leaf;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(250)).unwrap(),
        expected.chain(ObjectId(250)).unwrap(),
    );
}

#[test]
fn standalone_root_shape_patch_matches_a_fresh_full_build() {
    let raw = standalone_chain(275);
    let mut ir = scene_with(&raw);
    let mut shaped = raw.prims[0].clone();
    shaped.half_extents = [3.0, 0.4, 1.2];
    shaped.bevel = 0.3;

    let got = apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(shaped.clone(), 275, 0, 1, PRIM_PATCH_SHAPE)]),
    )
    .expect("standalone root SHAPE patch");
    assert_eq!(got[0].prim_index, 0);

    let mut expected_raw = raw;
    expected_raw.prims[0] = shaped;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(275)).unwrap(),
        expected.chain(ObjectId(275)).unwrap(),
    );
}

#[test]
fn flags_cannot_smuggle_shape_or_transform_changes() {
    let raw = difference_chain(300, 2);
    let mut ir = scene_with(&raw);
    let before = ir.chain(ObjectId(300)).unwrap().clone();
    let epoch = ir.epoch;

    let mut changed_shape = raw.prims[1].clone();
    changed_shape.half_extents[0] = 7.0;
    let err = apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(changed_shape, 300, 1, 3, PRIM_PATCH_TRANSFORM)]),
    )
    .unwrap_err();
    assert!(matches!(err, PrimPatchError::ShapeFlagMissing { .. }));
    assert_resident_unchanged(&ir, 300, epoch, &before);

    let mut changed_transform = raw.prims[1].clone();
    changed_transform.world_matrix[12] += 4.0;
    let err = apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(changed_transform, 300, 1, 3, PRIM_PATCH_SHAPE)]),
    )
    .unwrap_err();
    assert!(matches!(err, PrimPatchError::TransformFlagMissing { .. }));
    assert_resident_unchanged(&ir, 300, epoch, &before);
}

#[test]
fn identity_type_material_curve_and_grid_lanes_are_immutable() {
    let raw = difference_chain(400, 2);
    let cases: Vec<(RawPrimPatch, fn(&PrimPatchError) -> bool)> = {
        let mut material = raw.prims[1].clone();
        material.material_color[0] = 0.9;
        let mut prim_type = raw.prims[1].clone();
        prim_type.prim_type = eas3l_schema::primitives::PRIM_BOX;
        let mut curve = raw.prims[1].clone();
        curve.curve_cyclic = true;
        let mut grid = raw.prims[1].clone();
        grid.grid.hash = 99;
        vec![
            (patch(material, 400, 1, 3, PRIM_PATCH_TRANSFORM), |e| {
                matches!(e, PrimPatchError::MaterialChanged { .. })
            }),
            (patch(prim_type, 400, 1, 3, PRIM_PATCH_SHAPE), |e| {
                matches!(e, PrimPatchError::PrimitiveTypeChanged { .. })
            }),
            (patch(curve, 400, 1, 3, PRIM_PATCH_SHAPE), |e| {
                matches!(e, PrimPatchError::CurvePayloadChanged { .. })
            }),
            (patch(grid, 400, 1, 3, PRIM_PATCH_SHAPE), |e| {
                matches!(e, PrimPatchError::MeshGridChanged { .. })
            }),
        ]
    };

    for (invalid_patch, is_expected) in cases {
        let mut ir = scene_with(&raw);
        let before = ir.chain(ObjectId(400)).unwrap().clone();
        let epoch = ir.epoch;
        let err = apply_prim_patches(&mut ir, &envelope(vec![invalid_patch])).unwrap_err();
        assert!(is_expected(&err), "unexpected rejection: {err:?}");
        assert_resident_unchanged(&ir, 400, epoch, &before);
    }

    let mut ir = scene_with(&raw);
    let before = ir.chain(ObjectId(400)).unwrap().clone();
    let epoch = ir.epoch;
    let mut stale = patch(raw.prims[1].clone(), 400, 1, 3, PRIM_PATCH_TRANSFORM);
    stale.expected_obj = ObjectId(999);
    stale.prim.obj = ObjectId(999);
    assert!(matches!(
        apply_prim_patches(&mut ir, &envelope(vec![stale])),
        Err(PrimPatchError::StaleObject { .. })
    ));
    assert_resident_unchanged(&ir, 400, epoch, &before);

    let mut payload_mismatch = patch(raw.prims[1].clone(), 400, 1, 3, PRIM_PATCH_TRANSFORM);
    payload_mismatch.prim.obj = ObjectId(998);
    assert!(matches!(
        apply_prim_patches(&mut ir, &envelope(vec![payload_mismatch])),
        Err(PrimPatchError::PayloadObjectMismatch { .. })
    ));
    assert_resident_unchanged(&ir, 400, epoch, &before);
}

#[test]
fn every_patch_is_prevalidated_before_any_chain_mutates() {
    let raw_a = difference_chain(500, 2);
    let raw_b = difference_chain(600, 2);
    let mut ir = build_scene(&SceneDelta {
        dirty: vec![raw_a.clone(), raw_b.clone()],
        removed: Vec::new(),
        full_resync: true,
    });
    let before_a = ir.chain(ObjectId(500)).unwrap().clone();
    let before_b = ir.chain(ObjectId(600)).unwrap().clone();
    let epoch = ir.epoch;

    let mut valid_first = raw_a.prims[1].clone();
    valid_first.world_matrix[12] = 17.0;
    let mut invalid_second = raw_b.prims[1].clone();
    invalid_second.material_mix = 0.9;
    let err = apply_prim_patches(
        &mut ir,
        &envelope(vec![
            patch(valid_first, 500, 1, 3, PRIM_PATCH_TRANSFORM),
            patch(invalid_second, 600, 1, 3, PRIM_PATCH_TRANSFORM),
        ]),
    )
    .unwrap_err();
    assert!(matches!(err, PrimPatchError::MaterialChanged { .. }));
    assert_resident_unchanged(&ir, 500, epoch, &before_a);
    assert_eq!(ir.chain(ObjectId(600)).unwrap(), &before_b);
}

#[test]
fn stale_duplicate_base_and_nonanalytic_patches_fail_closed() {
    let raw = difference_chain(700, 2);

    let invalid_cases = vec![
        (
            patch(raw.prims[1].clone(), 700, 1, 99, PRIM_PATCH_TRANSFORM),
            "count",
        ),
        (
            patch(raw.prims[1].clone(), 700, 99, 3, PRIM_PATCH_TRANSFORM),
            "index",
        ),
        (
            patch(raw.prims[0].clone(), 700, 0, 3, PRIM_PATCH_TRANSFORM),
            "base",
        ),
        (patch(raw.prims[1].clone(), 700, 1, 3, 0x8000_0000), "flags"),
    ];
    for (invalid, label) in invalid_cases {
        let mut ir = scene_with(&raw);
        let before = ir.chain(ObjectId(700)).unwrap().clone();
        let epoch = ir.epoch;
        assert!(
            apply_prim_patches(&mut ir, &envelope(vec![invalid])).is_err(),
            "{label} patch unexpectedly passed"
        );
        assert_resident_unchanged(&ir, 700, epoch, &before);
    }

    let mut ir = scene_with(&raw);
    let before = ir.chain(ObjectId(700)).unwrap().clone();
    let epoch = ir.epoch;
    let duplicate = patch(raw.prims[1].clone(), 700, 1, 3, PRIM_PATCH_TRANSFORM);
    assert!(matches!(
        apply_prim_patches(&mut ir, &envelope(vec![duplicate.clone(), duplicate])),
        Err(PrimPatchError::DuplicatePatch { .. })
    ));
    assert_resident_unchanged(&ir, 700, epoch, &before);

    let mut curve_raw = raw.clone();
    curve_raw.prims[1].prim_type = eas3l_schema::primitives::PRIM_CURVE;
    let mut curve_ir = scene_with(&curve_raw);
    let curve_before = curve_ir.chain(ObjectId(700)).unwrap().clone();
    let curve_epoch = curve_ir.epoch;
    assert!(matches!(
        apply_prim_patches(
            &mut curve_ir,
            &envelope(vec![patch(
                curve_raw.prims[1].clone(),
                700,
                1,
                3,
                PRIM_PATCH_TRANSFORM,
            )])
        ),
        Err(PrimPatchError::UnsupportedPrimitiveType { .. })
    ));
    assert_resident_unchanged(&curve_ir, 700, curve_epoch, &curve_before);
}

#[test]
fn full_sections_are_rejected_and_empty_patch_is_side_effect_free() {
    let raw = difference_chain(800, 2);
    let mut ir = scene_with(&raw);
    let before = ir.chain(ObjectId(800)).unwrap().clone();
    let epoch = ir.epoch;
    let mixed = SceneEdits {
        delta: SceneDelta {
            dirty: vec![raw.clone()],
            removed: Vec::new(),
            full_resync: false,
        },
        prim_patches: vec![patch(raw.prims[1].clone(), 800, 1, 3, PRIM_PATCH_TRANSFORM)],
        world_transform_patches: Vec::new(),
    };
    assert_eq!(
        apply_prim_patches(&mut ir, &mixed),
        Err(PrimPatchError::EnvelopeNotPatchOnly)
    );
    assert_resident_unchanged(&ir, 800, epoch, &before);

    assert_eq!(
        apply_prim_patches(&mut ir, &SceneEdits::default()),
        Ok(Vec::new())
    );
    assert_resident_unchanged(&ir, 800, epoch, &before);
}

#[test]
fn mixed_world_and_primitive_sections_stage_before_infallible_commit() {
    let raw = difference_chain(810, 2);
    let mut ir = scene_with(&raw);
    let before = ir.chain(ObjectId(810)).unwrap().clone();
    let epoch = ir.epoch;
    let mut moved = raw.prims[1].clone();
    moved.world_matrix[12] += 2.0;
    let mixed_world = SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: vec![patch(moved, 810, 1, 3, PRIM_PATCH_TRANSFORM)],
        world_transform_patches: vec![RawWorldTransformPatch {
            main_id: ObjectId(810),
            flags: WORLD_TRANSFORM_PATCH_RIGID,
            expected_geometry_generation: 17,
            main_world_matrix: eas3l_compile::instance::IDENTITY_MATRIX_F64,
        }],
    };

    let prepared = prepare_prim_patches(&ir, &mixed_world).expect("mixed v12 preparation");
    assert_eq!(prepared.applied().len(), 1);
    assert!(!prepared.is_empty());
    assert_resident_unchanged(&ir, 810, epoch, &before);

    let applied = commit_prepared_prim_patches(&mut ir, prepared);
    assert_eq!(
        applied,
        vec![AppliedPrimPatch {
            base: ObjectId(810),
            chain_slot: ir.slot_of(ObjectId(810)).unwrap(),
            prim_index: 1,
        }]
    );
    assert_eq!(ir.epoch, epoch + 1);
    assert_ne!(ir.chain(ObjectId(810)).unwrap().prims[1], before.prims[1]);
}

#[test]
fn local_stage_refreshes_shadow_and_candidate_view() {
    let mut raw = difference_chain(820, 2);
    for prim in &mut raw.prims {
        prim.world_matrix[12] += 100.0;
    }
    let mut ir = scene_with(&raw);
    let slot = ir.slot_of(ObjectId(820)).unwrap();
    let root = activate_local_geometry(std::sync::Arc::make_mut(&mut ir.chains[slot]))
        .expect("activate local geometry");
    let before = ir.chains[slot].clone();
    let epoch = ir.epoch;

    // The renderer localizes the overloaded RawPrim matrix before asking
    // scene to stage a v12 primitive patch.
    let mut local_patch = raw.prims[1].clone();
    local_patch.world_matrix = root
        .derive_local_matrix(&local_patch.world_matrix)
        .expect("member local matrix");
    local_patch.world_matrix[12] += 1.25;
    let envelope = SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: vec![patch(local_patch, 820, 1, 3, PRIM_PATCH_TRANSFORM)],
        world_transform_patches: vec![RawWorldTransformPatch {
            main_id: ObjectId(820),
            flags: WORLD_TRANSFORM_PATCH_RIGID,
            expected_geometry_generation: 91,
            main_world_matrix: root.world_matrix,
        }],
    };

    let prepared = prepare_prim_patches(&ir, &envelope).expect("stage LOCAL patch");
    let candidate_bounds = prepared
        .candidate_local_presentation_bounds(&ir, slot)
        .expect("staged LOCAL candidate bounds");
    assert!(candidate_bounds.is_valid());
    assert_resident_unchanged(&ir, 820, epoch, &before);

    commit_prepared_prim_patches(&mut ir, prepared);
    let committed = &ir.chains[slot];
    let LocalShadow::Built(local) = committed.local_shadow.as_ref().expect("retained shadow")
    else {
        panic!("committed LOCAL shadow became unavailable");
    };
    assert_eq!(
        committed.prims[1].inv_matrix,
        local.prims[1].local_to_member
    );
    assert_eq!(committed.bounds, local.bounds);
    assert_eq!(committed.bbox_min, local.bbox_min);
    assert_eq!(committed.bbox_max, local.bbox_max);
    assert_eq!(candidate_bounds, local.presentation_bounds);

    let mut expected_raw = raw;
    expected_raw.prims[1].world_matrix[12] += 1.25;
    expected_raw.content_hash = 0;
    let mut expected = scene_with(&expected_raw);
    let expected_slot = expected.slot_of(ObjectId(820)).unwrap();
    activate_local_geometry(std::sync::Arc::make_mut(
        &mut expected.chains[expected_slot],
    ))
    .expect("activate freshly rebuilt LOCAL geometry");
    assert_spatial_parity(&ir.chains[slot], &expected.chains[expected_slot]);
    assert_eq!(
        ir.chains[slot].local_shadow, expected.chains[expected_slot].local_shadow,
        "sparse shadow/cache commit must equal a fresh exact LOCAL rebuild"
    );
}

#[test]
fn invalid_recomputed_bounds_reject_without_mutation() {
    let raw = difference_chain(900, 2);
    let mut ir = scene_with(&raw);
    // Simulate a corrupted/legacy resident spatial lane on the other cutter.
    // The topology proof still passes, but the required whole-chain bounds
    // re-analysis must fail before the valid patch below commits.
    let slot = ir.slot_of(ObjectId(900)).unwrap();
    std::sync::Arc::make_mut(&mut ir.chains[slot]).prims[2].bbox_min[0] = f32::INFINITY;
    let before = ir.chain(ObjectId(900)).unwrap().clone();
    let epoch = ir.epoch;
    let mut moved = raw.prims[1].clone();
    moved.world_matrix[12] += 1.0;
    let result = apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(moved, 900, 1, 3, PRIM_PATCH_TRANSFORM)]),
    );
    assert!(
        matches!(result, Err(PrimPatchError::BoundsNotExact { .. })),
        "unexpected singular-transform result: {result:?}"
    );
    assert_resident_unchanged(&ir, 900, epoch, &before);
}

// ---- flat UNION / SMOOTH_UNION chains ------------------------------------

#[test]
fn flat_union_recognizer_accepts_real_compiler_output_and_fails_closed() {
    for smooth in [false, true] {
        let raw = union_chain(1100, 4, smooth);
        let ir = scene_with(&raw);
        let chain = ir.chain(ObjectId(1100)).unwrap();
        assert_eq!(flat_union_leaf_chain(chain), Some(0), "smooth={smooth}");
        // The two recognizers are disjoint.
        assert_eq!(strict_hard_difference_leaf_chain(chain), None);
        assert_eq!(chain.instructions.len(), 1 + 4 * 2, "two ops per leaf");

        let mut intersect = chain.clone();
        intersect.instructions[2].idx = eas3l_schema::booleans::BOOL_OP_INTERSECT as i32;
        assert_eq!(flat_union_leaf_chain(&intersect), None);

        let mut hidden_modifier = chain.clone();
        hidden_modifier.modifiers.push(RawModifier::default());
        assert_eq!(flat_union_leaf_chain(&hidden_modifier), None);

        let mut disconnected = chain.clone();
        disconnected.instructions[2].src_a = 7;
        disconnected.instructions[2].dst = 7;
        assert_eq!(flat_union_leaf_chain(&disconnected), None);

        let mut carve = chain.clone();
        carve.modifiers[1].material_blend = -1.0;
        assert_eq!(flat_union_leaf_chain(&carve), None);
    }
    // A Difference chain is not a union chain, and a chain mixing the two
    // joins satisfies neither recognizer.
    let difference = scene_with(&difference_chain(1110, 3));
    assert_eq!(
        flat_union_leaf_chain(difference.chain(ObjectId(1110)).unwrap()),
        None
    );
    let mut mixed = union_chain(1120, 3, false);
    mixed.modifiers[1].operation = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
    let mixed_ir = scene_with(&mixed);
    let mixed_chain = mixed_ir.chain(ObjectId(1120)).unwrap();
    assert_eq!(flat_union_leaf_chain(mixed_chain), None);
    assert_eq!(strict_hard_difference_leaf_chain(mixed_chain), None);
    let mut mixed_ir = mixed_ir;
    let moved = mixed.prims[2].clone();
    assert!(matches!(
        apply_prim_patches(
            &mut mixed_ir,
            &envelope(vec![patch(moved, 1120, 2, 4, PRIM_PATCH_TRANSFORM)])
        ),
        Err(PrimPatchError::UnsupportedTopology {
            base: ObjectId(1120)
        })
    ));
}

#[test]
fn union_leaf_transform_patch_that_grows_the_box_matches_a_fresh_full_build() {
    for smooth in [false, true] {
        let raw = union_chain(1200, 3, smooth);
        let mut ir = scene_with(&raw);
        let epoch = ir.epoch;
        let slot = ir.slot_of(ObjectId(1200)).unwrap();
        let before_bbox_max = ir.chain(ObjectId(1200)).unwrap().bbox_max;
        let mut moved = raw.prims[2].clone();
        moved.world_matrix[12] = 9.25; // far outside the resident output box
        let got = apply_prim_patches(
            &mut ir,
            &envelope(vec![patch(moved.clone(), 1200, 2, 4, PRIM_PATCH_TRANSFORM)]),
        )
        .expect("union leaf transform patch");
        assert_eq!(
            got,
            vec![AppliedPrimPatch {
                base: ObjectId(1200),
                chain_slot: slot,
                prim_index: 2,
            }]
        );
        assert_eq!(ir.epoch, epoch + 1);
        let chain = ir.chain(ObjectId(1200)).unwrap();
        assert!(
            chain.bbox_max[0] > before_bbox_max[0],
            "a union leaf moved outward must enlarge the chain box (smooth={smooth})"
        );
        assert_eq!(chain.content_hash, 0);
        let mut expected_raw = raw;
        expected_raw.prims[2] = moved;
        expected_raw.content_hash = 0;
        let expected = scene_with(&expected_raw);
        assert_spatial_parity(chain, expected.chain(ObjectId(1200)).unwrap());
    }
}

#[test]
fn smooth_union_shrink_and_shape_batch_matches_a_fresh_full_build() {
    let raw = union_chain(1300, 3, true);
    let mut ir = scene_with(&raw);
    // One leaf pulled into the base (the box shrinks), another reshaped.
    let mut pulled = raw.prims[3].clone();
    pulled.world_matrix[12] = 0.1;
    let mut reshaped = raw.prims[1].clone();
    reshaped.half_extents = [0.2, 1.7, 0.4];
    reshaped.rounding = 0.2;
    let got = apply_prim_patches(
        &mut ir,
        &envelope(vec![
            patch(pulled.clone(), 1300, 3, 4, PRIM_PATCH_TRANSFORM),
            patch(reshaped.clone(), 1300, 1, 4, PRIM_PATCH_SHAPE),
        ]),
    )
    .expect("two union patches in one chain");
    assert_eq!(got.len(), 2);
    let mut expected_raw = raw;
    expected_raw.prims[3] = pulled;
    expected_raw.prims[1] = reshaped;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(1300)).unwrap(),
        expected.chain(ObjectId(1300)).unwrap(),
    );
}

#[test]
fn union_base_transform_is_refused_and_base_shape_matches_a_fresh_full_build() {
    let raw = union_chain(1400, 2, true);
    let mut ir = scene_with(&raw);
    let epoch = ir.epoch;
    let before = ir.chain(ObjectId(1400)).unwrap().clone();
    let mut moved_base = raw.prims[0].clone();
    moved_base.world_matrix[12] = 2.0;
    assert!(matches!(
        apply_prim_patches(
            &mut ir,
            &envelope(vec![patch(moved_base, 1400, 0, 3, PRIM_PATCH_TRANSFORM)])
        ),
        Err(PrimPatchError::BasePrimitive {
            base: ObjectId(1400),
            prim_index: 0
        })
    ));
    assert_resident_unchanged(&ir, 1400, epoch, &before);
    let mut reshaped_base = raw.prims[0].clone();
    reshaped_base.half_extents = [2.5, 1.25, 0.75];
    apply_prim_patches(
        &mut ir,
        &envelope(vec![patch(
            reshaped_base.clone(),
            1400,
            0,
            3,
            PRIM_PATCH_SHAPE,
        )]),
    )
    .expect("union base SHAPE patch");
    let mut expected_raw = raw;
    expected_raw.prims[0] = reshaped_base;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(1400)).unwrap(),
        expected.chain(ObjectId(1400)).unwrap(),
    );
}

#[test]
fn union_local_stage_refreshes_shadow_and_matches_a_fresh_local_rebuild() {
    let mut raw = union_chain(1500, 2, true);
    for prim in &mut raw.prims {
        prim.world_matrix[12] += 100.0;
    }
    let mut ir = scene_with(&raw);
    let slot = ir.slot_of(ObjectId(1500)).unwrap();
    let root = activate_local_geometry(std::sync::Arc::make_mut(&mut ir.chains[slot]))
        .expect("activate local geometry");
    let before = ir.chains[slot].clone();
    let epoch = ir.epoch;
    let mut local_patch = raw.prims[1].clone();
    local_patch.world_matrix = root
        .derive_local_matrix(&local_patch.world_matrix)
        .expect("member local matrix");
    local_patch.world_matrix[12] += 1.25;
    let envelope = SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: vec![patch(local_patch, 1500, 1, 3, PRIM_PATCH_TRANSFORM)],
        world_transform_patches: vec![RawWorldTransformPatch {
            main_id: ObjectId(1500),
            flags: WORLD_TRANSFORM_PATCH_RIGID,
            expected_geometry_generation: 91,
            main_world_matrix: root.world_matrix,
        }],
    };
    let prepared = prepare_prim_patches(&ir, &envelope).expect("stage LOCAL union patch");
    let candidate_bounds = prepared
        .candidate_local_presentation_bounds(&ir, slot)
        .expect("staged LOCAL candidate bounds");
    assert!(candidate_bounds.is_valid());
    assert_resident_unchanged(&ir, 1500, epoch, &before);
    commit_prepared_prim_patches(&mut ir, prepared);
    let committed = &ir.chains[slot];
    let LocalShadow::Built(local) = committed.local_shadow.as_ref().expect("retained shadow")
    else {
        panic!("committed LOCAL shadow became unavailable");
    };
    assert_eq!(committed.bounds, local.bounds);
    assert_eq!(candidate_bounds, local.presentation_bounds);
    let mut expected_raw = raw;
    expected_raw.prims[1].world_matrix[12] += 1.25;
    expected_raw.content_hash = 0;
    let mut expected = scene_with(&expected_raw);
    let expected_slot = expected.slot_of(ObjectId(1500)).unwrap();
    activate_local_geometry(std::sync::Arc::make_mut(
        &mut expected.chains[expected_slot],
    ))
    .expect("activate freshly rebuilt LOCAL geometry");
    assert_spatial_parity(&ir.chains[slot], &expected.chains[expected_slot]);
    assert_eq!(
        ir.chains[slot].local_shadow, expected.chains[expected_slot].local_shadow,
        "union full-arm commit must equal a fresh exact LOCAL rebuild"
    );
}

// ---- flat DIFFERENCE chains with smooth cutters ---------------------------

#[test]
fn flat_difference_recognizer_admits_a_smooth_cutter_the_strict_one_refuses() {
    let raw = difference_chain_with_smooth_cutter(1600, 4, 2);
    let ir = scene_with(&raw);
    let chain = ir.chain(ObjectId(1600)).unwrap();
    assert_eq!(strict_hard_difference_leaf_chain(chain), None);
    assert_eq!(flat_difference_leaf_chain(chain), Some(0));
    assert_eq!(flat_union_leaf_chain(chain), None);
    // The strictly hard chain satisfies both Difference recognizers.
    let hard = scene_with(&difference_chain(1610, 4));
    assert_eq!(
        flat_difference_leaf_chain(hard.chain(ObjectId(1610)).unwrap()),
        Some(0)
    );

    let mut carve = raw.clone();
    carve.modifiers[0].material_blend = -1.0;
    let carve_ir = scene_with(&carve);
    assert_eq!(
        flat_difference_leaf_chain(carve_ir.chain(ObjectId(1600)).unwrap()),
        None
    );
    let mut mixed = raw.clone();
    mixed.modifiers[2].operation = eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32;
    mixed.modifiers[2].blend = 0.2;
    let mixed_ir = scene_with(&mixed);
    assert_eq!(
        flat_difference_leaf_chain(mixed_ir.chain(ObjectId(1600)).unwrap()),
        None
    );
    assert_eq!(
        flat_union_leaf_chain(mixed_ir.chain(ObjectId(1600)).unwrap()),
        None
    );
}

#[test]
fn smooth_cutter_and_hard_cutter_patches_match_a_fresh_full_build() {
    let raw = difference_chain_with_smooth_cutter(1700, 4, 2);
    let mut ir = scene_with(&raw);
    let slot = ir.slot_of(ObjectId(1700)).unwrap();
    // Move the smooth cutter and reshape a hard one in one batch: both go
    // through the full arm, so the smooth cutter's padded influence and the
    // chain box come out exactly as a fresh build derives them.
    let mut moved = raw.prims[2].clone();
    moved.world_matrix[12] = 1.75;
    let mut reshaped = raw.prims[4].clone();
    reshaped.half_extents = [0.4, 0.9, 0.6];
    let got = apply_prim_patches(
        &mut ir,
        &envelope(vec![
            patch(moved.clone(), 1700, 2, 5, PRIM_PATCH_TRANSFORM),
            patch(reshaped.clone(), 1700, 4, 5, PRIM_PATCH_SHAPE),
        ]),
    )
    .expect("flat difference patches");
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].chain_slot, slot);
    let mut expected_raw = raw;
    expected_raw.prims[2] = moved;
    expected_raw.prims[4] = reshaped;
    expected_raw.content_hash = 0;
    let expected = scene_with(&expected_raw);
    assert_spatial_parity(
        ir.chain(ObjectId(1700)).unwrap(),
        expected.chain(ObjectId(1700)).unwrap(),
    );
}

#[test]
fn smooth_cutter_base_transform_is_refused() {
    let raw = difference_chain_with_smooth_cutter(1800, 3, 1);
    let mut ir = scene_with(&raw);
    let epoch = ir.epoch;
    let before = ir.chain(ObjectId(1800)).unwrap().clone();
    let mut moved_base = raw.prims[0].clone();
    moved_base.world_matrix[12] = 2.0;
    assert!(matches!(
        apply_prim_patches(
            &mut ir,
            &envelope(vec![patch(moved_base, 1800, 0, 4, PRIM_PATCH_TRANSFORM)])
        ),
        Err(PrimPatchError::BasePrimitive {
            base: ObjectId(1800),
            prim_index: 0
        })
    ));
    assert_resident_unchanged(&ir, 1800, epoch, &before);
}

#[test]
fn analytic_screw_resource_rejects_fixed_record_value_patches() {
    let mut raw = difference_chain(3600, 1);
    raw.prims[1].prim_type = eas3l_schema::primitives::PRIM_SCREW;
    let mut ir = scene_with(&raw);
    let epoch = ir.epoch;
    let before = ir.chain(ObjectId(3600)).unwrap().clone();
    for flags in [PRIM_PATCH_SHAPE, PRIM_PATCH_TRANSFORM] {
        let mut changed = raw.prims[1].clone();
        changed.half_extents[0] += 0.1;
        assert!(matches!(
            apply_prim_patches(&mut ir, &envelope(vec![patch(changed, 3600, 1, 2, flags)])),
            Err(PrimPatchError::UnsupportedPrimitiveType { .. })
        ));
        assert_resident_unchanged(&ir, 3600, epoch, &before);
    }
}
