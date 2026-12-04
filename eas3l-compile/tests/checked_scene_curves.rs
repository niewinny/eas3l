//! Checked source staging preserves the ordinary scene transaction contract.

use std::sync::Arc;

use eas3l_compile::curve::{check_curve, CheckedCurveTable, CurveCheckError};
use eas3l_compile::{
    build_scene, stage_scene_delta, stage_scene_delta_with_checked_curves, ChainKind, CurveKind,
    ObjectId, RawChainDelta, RawCurveSpline, RawPrim, SceneDelta,
};
use eas3l_schema::primitives::PRIM_NGON;

fn primitive(id: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(id),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: PRIM_NGON,
        rounding: 0.0,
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
        material_color: [0.8; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn polygon(count: usize) -> RawCurveSpline {
    RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        poly_verts: (0..count)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / count as f64;
                [angle.cos(), angle.sin()]
            })
            .collect(),
        poly_radii: vec![0.0; count],
        ..Default::default()
    }
}

fn chain(base: u32, count: usize) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![primitive(base)],
        curve_splines: vec![polygon(count)],
        modifiers: vec![],
        modifier_ranges: vec![],
        scopes: vec![],
        object_names: vec![ObjectId(base)],
        mix: None,
    }
}

fn delta(chains: Vec<RawChainDelta>, full_resync: bool) -> SceneDelta {
    SceneDelta {
        dirty: chains,
        removed: vec![],
        full_resync,
    }
}

fn checked(raw: &RawChainDelta) -> CheckedCurveTable {
    vec![Some(
        check_curve(&raw.prims[0], &raw.curve_splines[0]).unwrap(),
    )]
}

#[test]
fn full_and_incremental_staging_match_raw_slots_ranges_and_rows() {
    let initial = delta(vec![chain(10, 4), chain(20, 5)], true);
    let tables = initial.dirty.iter().map(checked).collect::<Vec<_>>();
    let (actual, dirty) = stage_scene_delta_with_checked_curves(None, &initial, &tables).unwrap();
    let (expected, raw_dirty) = stage_scene_delta(None, &initial);
    assert_eq!(actual.chains, expected.chains);
    assert_eq!(dirty.chains, raw_dirty.chains);
    let mut changed = chain(10, 6);
    changed.content_hash = 2;
    let update = delta(vec![changed.clone()], false);
    let (actual_next, dirty) =
        stage_scene_delta_with_checked_curves(Some(&actual), &update, &[checked(&changed)])
            .unwrap();
    let (expected_next, raw_dirty) = stage_scene_delta(Some(&expected), &update);
    assert_eq!(actual_next.chains, expected_next.chains);
    assert_eq!(dirty.chains, raw_dirty.chains);
    assert_eq!(actual_next.epoch, expected_next.epoch);
    let slot = actual.slot_of(ObjectId(20)).unwrap();
    assert!(Arc::ptr_eq(&actual.chains[slot], &actual_next.chains[slot]));
}

#[test]
fn supplied_contexts_are_checked_even_when_content_hash_skips_the_chain() {
    let raw = chain(10, 4);
    let initial = build_scene(&delta(vec![raw.clone()], true));
    let tables = checked(&raw);
    let mut other = raw.clone();
    other.curve_splines[0].poly_verts[0][0] += 0.125;
    let error = stage_scene_delta_with_checked_curves(
        Some(&initial),
        &delta(vec![other], false),
        std::slice::from_ref(&tables),
    )
    .unwrap_err();
    assert!(matches!(error, CurveCheckError::CacheMismatch(_)));
    let (same, dirty) =
        stage_scene_delta_with_checked_curves(Some(&initial), &delta(vec![raw], false), &[tables])
            .unwrap();
    assert!(dirty.chains.is_empty());
    assert!(Arc::ptr_eq(&initial.chains[0], &same.chains[0]));
    assert_eq!(initial.epoch, 1);
    assert_eq!(same.epoch, 2);
}

#[test]
fn refusal_preserves_source_epoch_membership_and_untouched_arc_owners() {
    let initial = build_scene(&delta(vec![chain(10, 4)], true));
    let epoch = initial.epoch;
    let owner = initial.chains[0].clone();
    let mut large = chain(20, 3000);
    large.kind = ChainKind::Chain;
    large.prims.push(primitive(21));
    large.curve_splines.push(polygon(3000));
    let first = check_curve(&large.prims[0], &large.curve_splines[0]).unwrap();
    let update = SceneDelta {
        dirty: vec![large],
        removed: vec![ObjectId(10)],
        full_resync: false,
    };
    assert!(matches!(
        stage_scene_delta_with_checked_curves(Some(&initial), &update, &[vec![Some(first), None]]),
        Err(CurveCheckError::Capacity(_))
    ));
    assert_eq!(initial.epoch, epoch);
    assert_eq!(initial.slot_of(ObjectId(10)), Some(0));
    assert!(initial.slot_of(ObjectId(20)).is_none());
    assert!(Arc::ptr_eq(&initial.chains[0], &owner));
}

#[test]
fn removals_reuse_candidate_slots_without_touching_published_state() {
    let initial = build_scene(&delta(vec![chain(10, 4), chain(20, 5)], true));
    let added = chain(30, 6);
    let update = SceneDelta {
        dirty: vec![added.clone()],
        removed: vec![ObjectId(10)],
        full_resync: false,
    };
    let (candidate, _) =
        stage_scene_delta_with_checked_curves(Some(&initial), &update, &[checked(&added)]).unwrap();
    assert_eq!(
        candidate.slot_of(ObjectId(30)),
        initial.slot_of(ObjectId(10))
    );
    assert!(candidate.slot_of(ObjectId(10)).is_none());
    assert_eq!(initial.slot_of(ObjectId(10)), Some(0));
    assert!(initial.slot_of(ObjectId(30)).is_none());
}

#[test]
fn dirty_table_cardinality_and_skipped_payload_positions_are_strict() {
    let raw = chain(10, 4);
    let initial = build_scene(&delta(vec![raw.clone()], true));
    let update = delta(vec![raw.clone()], false);
    assert!(matches!(
        stage_scene_delta_with_checked_curves(Some(&initial), &update, &[]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
    let mut table = checked(&raw);
    table.push(None);
    assert!(matches!(
        stage_scene_delta_with_checked_curves(Some(&initial), &update, &[table]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
}

#[test]
fn full_duplicate_base_upserts_remain_last_wins_with_one_final_dirty_slot() {
    let first = chain(10, 4);
    let mut last = chain(10, 5);
    last.content_hash = 2;
    let update = delta(vec![first.clone(), last.clone()], true);
    let (candidate, dirty) =
        stage_scene_delta_with_checked_curves(None, &update, &[checked(&first), checked(&last)])
            .unwrap();
    assert_eq!(dirty.chains, vec![0]);
    assert_eq!(candidate.chain(ObjectId(10)).unwrap().curve_verts.len(), 16);
    assert_eq!(candidate.chain(ObjectId(10)).unwrap().content_hash, 2);
}
