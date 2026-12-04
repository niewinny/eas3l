//! Which Arrays take the fold, and that those draw the surface of every copy.
use super::*;
use crate::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
use crate::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim};
use crate::layout::PrimMirrorEntry;
use crate::scene_build::{build_chain, build_chain_for_render};
use crate::transform::resolve_prim;
use eas3l_schema::booleans::BOOL_OP_SUBTRACT;
use eas3l_schema::modifiers::{MOD_ARRAY, MOD_BOOLEAN, MOD_FIELD_ARRAY, MOD_INFILL};
use eas3l_schema::opcodes::{OP_ARRAY, OP_FRAME_ENTER};
use eas3l_schema::primitives::{PRIM_BOX, PRIM_SPHERE};

const IDENTITY: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn shape(id: u32, kind: u32, center: [f64; 3], half: [f64; 3]) -> RawPrim {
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

fn cube(id: u32, center: [f64; 3], half: f64) -> RawPrim {
    shape(id, PRIM_BOX, center, [half; 3])
}

fn ball(id: u32, center: [f64; 3], radius: f64) -> RawPrim {
    shape(id, PRIM_SPHERE, center, [radius; 3])
}

fn cut(source: i32, target: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN as i32,
        source_idx: source,
        target_idx: target,
        operation: BOOL_OP_SUBTRACT as i32,
        material_blend: 1.0,
        ..Default::default()
    }
}

fn line(source: i32, count: i32, offset: [f32; 3], blend: f32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_FIELD_ARRAY as i32,
        source_idx: source,
        target_idx: 0,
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
    let mut array = line(source, count, [0.0; 3], 0.0);
    array.slot_entry = Some(PrimMirrorEntry {
        flags: count,
        flip_flags: 1,
        blend_radius: radius,
        axis_x: [0.0, 0.0, 1.0, 0.0],
        axis_y: [1.0, 0.0, 0.0, 0.0],
        axis_z: [0.0, 1.0, 0.0, 0.0],
        ..Default::default()
    });
    array
}

fn taken(prims: &[RawPrim], modifiers: &[RawModifier]) -> Option<FoldRoute> {
    let resolved: Vec<PrimIR> = prims.iter().map(resolve_prim).collect();
    route(&resolved, modifiers)
}

fn folds(prims: &[RawPrim], modifiers: &[RawModifier]) -> bool {
    taken(prims, modifiers).is_some()
}

fn delta(prims: Vec<RawPrim>, modifiers: Vec<RawModifier>) -> RawChainDelta {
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

fn count_op(instructions: &[InstructionEntry], op: u32) -> usize {
    instructions
        .iter()
        .filter(|ins| ins.op_type == op as i32)
        .count()
}

#[test]
fn copies_in_their_cells_take_the_fold_with_their_cuts_inside_it() {
    let prims = [cube(1, [0.0; 3], 0.4), ball(2, [0.4, 0.0, 0.0], 0.2)];
    let modifiers = [cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.0)];
    let route = taken(&prims, &modifiers).expect("in-cell copies fold");
    assert_eq!(count_op(&route.tape.instructions, OP_ARRAY), 1);
    assert_eq!(count_op(&route.tape.instructions, OP_FRAME_ENTER), 0);
    assert!(route
        .modifiers
        .iter()
        .all(|m| m.modifier_type != MOD_FIELD_ARRAY as i32));
}

#[test]
fn copies_set_exactly_side_by_side_stay_in_their_cells() {
    // A relative offset of one is the common Array. The prim box's ray-box padding
    // must not read as leaving the cell.
    let prims = [cube(1, [0.0; 3], 0.5), ball(2, [0.5, 0.0, 0.0], 0.1)];
    assert!(folds(
        &prims,
        &[cut(0, 1), line(0, 3, [1.0, 0.0, 0.0], 0.0)]
    ));
}

#[test]
fn a_cutter_reaching_past_the_cell_removes_material_and_does_not_count() {
    let prims = [
        cube(1, [0.0; 3], 0.4),
        shape(2, PRIM_BOX, [0.0; 3], [5.0, 0.1, 0.1]),
    ];
    assert!(folds(
        &prims,
        &[cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.0)]
    ));
}

#[test]
fn overlapping_copies_of_a_cut_shape_keep_every_copy() {
    let prims = [cube(1, [0.0; 3], 0.8), ball(2, [0.8, 0.0, 0.0], 0.2)];
    assert!(!folds(
        &prims,
        &[cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.0)]
    ));
}

#[test]
fn a_lone_shape_leaving_its_cell_folds_while_the_list_can_hold_what_it_reaches() {
    let wide = [ball(1, [0.0; 3], 0.8)];
    assert!(
        folds(&wide, &[line(0, 4, [1.0, 0.0, 0.0], 0.0)]),
        "every copy listed"
    );
    let long = [ball(1, [0.0; 3], 2.0)];
    assert!(
        folds(&long, &[line(0, 12, [1.0, 0.0, 0.0], 0.0)]),
        "within three cells"
    );
    let longer = [ball(1, [0.0; 3], 5.0)];
    assert!(
        !folds(&longer, &[line(0, 12, [1.0, 0.0, 0.0], 0.0)]),
        "past the list"
    );
}

#[test]
fn a_blend_folds_only_over_one_shape_within_its_window() {
    let one = [ball(1, [0.0; 3], 0.2)];
    assert!(folds(&one, &[line(0, 4, [1.0, 0.0, 0.0], 0.3)]));
    assert!(
        !folds(&one, &[line(0, 4, [1.0, 0.0, 0.0], 3.0)]),
        "past the window"
    );
    let two = [cube(1, [0.0; 3], 0.2), ball(2, [0.2, 0.0, 0.0], 0.05)];
    assert!(
        folds(&two, &[cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.3)]),
        "copies 0.6 apart: the blend cannot reach"
    );
    assert!(
        !folds(&two, &[cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.8)]),
        "copies 0.6 apart: the blend reaches across"
    );
}

#[test]
fn a_circle_folds_inside_its_wedge_and_only_in_the_form_the_fold_can_draw() {
    let small = [ball(1, [0.0; 3], 0.1)];
    assert!(folds(&small, &[circle(0, 8, 1.0)]));
    assert!(
        !folds(&small, &[circle(0, 8, 0.0)]),
        "a zero radius reads as a line"
    );
    assert!(
        !folds(&small, &[circle(0, 1, 1.0)]),
        "one copy keeps its radial place"
    );
    let two = [cube(1, [0.0; 3], 0.1), ball(2, [0.1, 0.0, 0.0], 0.03)];
    assert!(folds(&two, &[cut(0, 1), circle(0, 8, 1.0)]));
    let big = [cube(1, [0.0; 3], 0.9), ball(2, [0.9, 0.0, 0.0], 0.1)];
    assert!(
        !folds(&big, &[cut(0, 1), circle(0, 8, 1.0)]),
        "out of its wedge"
    );
}

#[test]
fn a_lone_line_copy_is_identity_and_has_no_instruction() {
    let route = taken(
        &[ball(1, [0.0; 3], 0.2)],
        &[line(0, 1, [1.0, 0.0, 0.0], 0.0)],
    )
    .unwrap();
    assert_eq!(count_op(&route.tape.instructions, OP_ARRAY), 0);
    assert_eq!(count_op(&route.tape.instructions, OP_FRAME_ENTER), 0);
}

#[test]
fn nothing_routes_without_a_complete_field_array_or_past_what_the_fold_can_express() {
    let one = [ball(1, [0.0; 3], 0.2)];
    assert!(!folds(&one, &[]));
    let infill = RawModifier {
        modifier_type: MOD_INFILL as i32,
        source_idx: 0,
        ..Default::default()
    };
    assert!(!folds(&one, &[infill, line(0, 4, [1.0, 0.0, 0.0], 0.0)]));
    let legacy = RawModifier {
        modifier_type: MOD_ARRAY as i32,
        ..line(0, 4, [1.0, 0.0, 0.0], 0.0)
    };
    assert!(!folds(&one, &[legacy, line(0, 4, [1.0, 0.0, 0.0], 0.0)]));
    assert!(
        !folds(&one, &[line(3, 4, [1.0, 0.0, 0.0], 0.0)]),
        "source out of range"
    );
}

#[test]
fn only_the_render_build_takes_the_fold_and_it_keeps_the_fast_paths() {
    let source = delta(
        vec![cube(1, [0.0; 3], 0.4), ball(2, [0.4, 0.0, 0.0], 0.2)],
        vec![cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.0)],
    );
    let exact = build_chain(&source);
    assert!(
        count_op(&exact.instructions, OP_FRAME_ENTER) > 0,
        "CPU clients get every copy"
    );
    assert!(!exact.influence_culling_enabled());
    let rendered = build_chain_for_render(&source);
    assert!(!rendered.truncated);
    assert_eq!(count_op(&rendered.instructions, OP_FRAME_ENTER), 0);
    assert_eq!(count_op(&rendered.instructions, OP_ARRAY), 1);
    assert!(rendered.influence_culling_enabled());
    assert_eq!(rendered.bounds.quality, BoundQuality::ExactRules);
    // Both boxes hold the same four copies: x from -0.4 to 3.4, y and z 0.4 either
    // side. Each may pad them differently.
    for (lows, highs) in [
        (&rendered.bbox_min, &rendered.bbox_max),
        (&exact.bbox_min, &exact.bbox_max),
    ] {
        for (axis, (low, high)) in [(-0.4, 3.4), (-0.4, 0.4), (-0.4, 0.4)].iter().enumerate() {
            assert!(lows[axis] <= *low, "{lows:?} does not hold {low} on {axis}");
            assert!(
                highs[axis] >= *high,
                "{highs:?} does not hold {high} on {axis}"
            );
            assert!(
                lows[axis] >= *low - 0.1,
                "{lows:?} is far past {low} on {axis}"
            );
            assert!(
                highs[axis] <= *high + 0.1,
                "{highs:?} is far past {high} on {axis}"
            );
        }
    }
}

/// The surface oracle: at every sample the fold's field has the sign of the field
/// of every copy. Values close to the surface are skipped by a margin well under
/// any feature here.
fn assert_same_surface(prims: Vec<RawPrim>, modifiers: Vec<RawModifier>, extent: [f64; 3]) {
    assert!(folds(&prims, &modifiers), "fixture must take the fold");
    let complete = delta(prims.clone(), modifiers.clone());
    let folded = delta(
        prims,
        modifiers
            .into_iter()
            .map(|mut m| {
                if m.modifier_type == MOD_FIELD_ARRAY as i32 {
                    m.modifier_type = MOD_ARRAY as i32;
                }
                m
            })
            .collect(),
    );
    let complete = compile_chain(
        &complete,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .unwrap()
    .evaluator;
    let folded = compile_chain(&folded, CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .evaluator;
    let steps = 41;
    let at = |axis: usize, i: usize| {
        -extent[axis] + 2.0 * extent[axis] * (i as f64 + 0.37) / (steps as f64)
    };
    let (mut inside, mut outside) = (0, 0);
    for x in 0..steps {
        for y in 0..steps {
            for z in 0..steps {
                let p = [at(0, x), at(1, y), at(2, z)];
                let every = complete.try_evaluate_single_exact(p).unwrap();
                let fold = folded.try_evaluate_single_exact(p).unwrap();
                if every.abs() < 1e-5 || fold.abs() < 1e-5 {
                    continue;
                }
                assert_eq!(
                    every < 0.0,
                    fold < 0.0,
                    "sign differs at {p:?}: every copy {every}, fold {fold}"
                );
                if every < 0.0 {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
    }
    assert!(
        inside > 100 && outside > 100,
        "vacuous: {inside} in, {outside} out"
    );
}

#[test]
fn a_fold_has_the_surface_of_every_copy_through_its_cuts() {
    assert_same_surface(
        vec![cube(1, [0.0; 3], 0.4), ball(2, [0.4, 0.0, 0.0], 0.25)],
        vec![cut(0, 1), line(0, 5, [1.0, 0.0, 0.0], 0.0)],
        [5.0, 1.0, 1.0],
    );
}

#[test]
fn a_fold_has_the_surface_of_every_copy_with_a_long_cutter() {
    assert_same_surface(
        vec![
            cube(1, [0.0; 3], 0.4),
            shape(2, PRIM_BOX, [1.0, 0.0, 0.0], [4.0, 0.1, 0.1]),
        ],
        vec![cut(0, 1), line(0, 5, [1.0, 0.0, 0.0], 0.0)],
        [5.0, 1.0, 1.0],
    );
}

#[test]
fn a_fold_has_the_surface_of_every_copy_set_side_by_side() {
    assert_same_surface(
        vec![cube(1, [0.0; 3], 0.5), ball(2, [0.5, 0.0, 0.0], 0.2)],
        vec![cut(0, 1), line(0, 4, [1.0, 0.0, 0.0], 0.0)],
        [4.5, 1.0, 1.0],
    );
}

#[test]
fn a_fold_has_the_surface_of_every_copy_round_a_circle() {
    assert_same_surface(
        vec![cube(1, [0.0; 3], 0.15), ball(2, [0.15, 0.0, 0.0], 0.08)],
        vec![cut(0, 1), circle(0, 7, 1.0)],
        [1.5, 1.5, 0.5],
    );
}

#[test]
fn a_fold_has_the_surface_of_every_copy_of_a_lone_shape_leaving_its_cell() {
    assert_same_surface(
        vec![ball(1, [0.0; 3], 0.8)],
        vec![line(0, 5, [1.0, 0.0, 0.0], 0.0)],
        [6.0, 1.2, 1.2],
    );
}

fn mirror_x() -> RawModifier {
    RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_MIRROR as i32,
        source_idx: 0,
        target_idx: 0,
        slot_entry: Some(PrimMirrorEntry {
            flags: 1,
            axis_x: [1.0, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A box mirrored about x in a row along y from the box's own centre.
fn mirrored_row(half_y: f64, spacing: f32, blend: f32) -> (Vec<RawPrim>, Vec<RawModifier>) {
    let boss = shape(1, PRIM_BOX, [1.0, 0.0, 0.0], [0.2, half_y, 0.1]);
    let mut array = line(0, 8, [0.0, spacing, 0.0], blend);
    array.slot_entry.as_mut().unwrap().origin = [1.0, 0.0, 0.0, 0.0];
    (vec![boss], vec![mirror_x(), array])
}

#[test]
fn the_same_surface_oracle_compares_two_different_tapes() {
    let (prims, modifiers) = mirrored_row(0.36, 0.7, 0.0);
    let exact = build_chain(&delta(prims.clone(), modifiers.clone()));
    let rendered = build_chain_for_render(&delta(prims, modifiers));
    assert!(count_op(&exact.instructions, OP_FRAME_ENTER) == 8);
    assert_eq!(count_op(&rendered.instructions, OP_FRAME_ENTER), 0);
    assert_eq!(count_op(&rendered.instructions, OP_ARRAY), 1);
    assert!(rendered.instructions.len() < exact.instructions.len());
}

#[test]
fn mirrored_copies_overlapping_by_a_hair_have_the_surface_of_every_copy() {
    // The three_blocks engine bosses at ten times the size: 0.36 either side of each
    // copy against 0.697 apart.
    let (prims, modifiers) = mirrored_row(0.36, 0.697, 0.0);
    assert_same_surface(prims, modifiers, [1.5, 6.0, 0.3]);
    let (prims, modifiers) = mirrored_row(0.36, 0.697, 0.04);
    assert_same_surface(prims, modifiers, [1.5, 6.0, 0.3]);
}

#[test]
fn mirrored_copies_overlapping_within_one_spacing_have_the_surface_of_every_copy() {
    for half_y in [0.45, 0.6, 0.68] {
        let (prims, modifiers) = mirrored_row(half_y, 0.7, 0.0);
        assert_same_surface(prims, modifiers, [1.5, 6.5, 0.3]);
    }
}

#[test]
fn mirrored_copies_reaching_past_their_neighbour_keep_every_copy() {
    let (prims, modifiers) = mirrored_row(0.8, 0.7, 0.0);
    assert!(!folds(&prims, &modifiers));
}

#[test]
fn stacked_arrays_each_judge_their_own_cell() {
    let prims = [cube(1, [0.0; 3], 0.2), ball(2, [0.2, 0.0, 0.0], 0.05)];
    let modifiers = [
        cut(0, 1),
        line(0, 2, [0.5, 0.0, 0.0], 0.0),
        line(0, 3, [0.0, 1.0, 0.0], 0.0),
    ];
    let route = taken(&prims, &modifiers).expect("both stay in their cells");
    assert_eq!(count_op(&route.tape.instructions, OP_ARRAY), 2);
    // The outer array along X would hold the inner pair: its content is 0.7 wide
    // against a 0.5 spacing, so it keeps every copy.
    let crossing = [
        cut(0, 1),
        line(0, 2, [0.0, 1.0, 0.0], 0.0),
        line(0, 3, [0.0, 0.5, 0.0], 0.0),
    ];
    assert!(!folds(&prims, &crossing));
}

/// The build a mesh of the picture compiles (`CpuCompileOptions::match_render`).
fn build_matching_render(raw: &RawChainDelta) -> crate::ir::ChainIR {
    crate::scene_build::build_chain_and_checked_sources_lowered(raw, &[], &[], true)
        .unwrap()
        .0
}

fn matching_render() -> CpuCompileOptions {
    CpuCompileOptions {
        match_render: true,
        ..Default::default()
    }
}

/// A ring of small balls blended into each other, as a cutter's scallops are.
fn blended_ring(count: i32, ball_radius: f64, ring_radius: f32, blend: f32) -> RawChainDelta {
    let mut ring = circle(0, count, ring_radius);
    ring.blend = blend;
    delta(vec![ball(1, [0.0; 3], ball_radius)], vec![ring])
}

/// The ball and the blend of a ring of `count` on radius 0.8 whose balls stay in
/// their wedges and blend into their neighbours. Seventeen is the reference
/// scallop ring (balls 0.1, blend 0.2, about 0.29 apart); more copies get
/// smaller balls and blends in the same proportion to the gap between them.
fn ring_sizes(count: i32) -> (f64, f32) {
    if count == 17 {
        return (0.1, 0.2);
    }
    let chord = 2.0 * 0.8 * (std::f64::consts::PI / f64::from(count)).sin();
    (0.34 * chord, (0.68 * chord) as f32)
}

#[test]
fn a_blended_array_of_more_copies_than_one_join_reads_folds_for_the_picture_and_its_mesh() {
    for count in [17, 24, 50] {
        let (ball_radius, blend) = ring_sizes(count);
        let source = blended_ring(count, ball_radius, 0.8, blend);
        assert!(
            folds(&source.prims, &source.modifiers),
            "{count} copies in their wedges"
        );
        let rendered = build_chain_for_render(&source);
        let meshed = build_matching_render(&source);
        assert!(!rendered.truncated, "{count}: {:?}", rendered.bounds.stats);
        assert!(!meshed.truncated, "{count}: {:?}", meshed.bounds.stats);
        assert_eq!(count_op(&meshed.instructions, OP_FRAME_ENTER), 0);
        assert_eq!(count_op(&meshed.instructions, OP_ARRAY), 1);
        assert_eq!(
            meshed.instructions, rendered.instructions,
            "{count}: the mesh and the picture read one tape"
        );
        // A client of the exact field gets it or a refusal, never the fold.
        assert!(build_chain(&source).truncated, "{count}");
    }
    // Sixteen still fit one join, so a mesh keeps every copy.
    let meshed = build_matching_render(&blended_ring(16, 0.1, 0.8, 0.2));
    assert!(!meshed.truncated);
    assert_eq!(count_op(&meshed.instructions, OP_FRAME_ENTER), 16);
}

#[test]
fn a_cutters_blended_ring_the_complete_field_cannot_hold_is_meshed_from_the_picture_tape() {
    // The user's part: a body joined to another shape, and a cutter with a ring
    // of scallops blended round it. The body's value stays live while the
    // cutter's copies are joined, so even sixteen copies overflow the registers
    // of the complete field. Every client then reads the tape the renderer draws.
    let join = RawModifier {
        operation: eas3l_schema::booleans::BOOL_OP_UNION as i32,
        ..cut(0, 2)
    };
    for count in [16, 17, 24] {
        let (ball_radius, blend) = ring_sizes(count.max(17));
        let mut ring = circle(1, count, 0.8);
        ring.blend = blend;
        let modifiers = vec![join.clone(), cut(0, 1), ring];
        let prims = vec![
            cube(1, [0.0; 3], 0.75),
            ball(2, [0.0; 3], ball_radius),
            ball(3, [0.0, 0.0, 2.0], 0.3),
        ];
        let (mut ordered, ranges) = compile::modifier_ranges(&modifiers, prims.len());
        assert!(
            compile::compile_instructions(prims.len() as i32, &mut ordered, &ranges).truncated,
            "{count}: the complete field refuses these copies"
        );
        let source = delta(prims, modifiers);
        let meshed = build_matching_render(&source);
        let rendered = build_chain_for_render(&source);
        assert!(!meshed.truncated, "{count}: {:?}", meshed.bounds.stats);
        assert!(!rendered.truncated, "{count}");
        assert_eq!(meshed.instructions, rendered.instructions, "{count}");
        assert_eq!(count_op(&meshed.instructions, OP_ARRAY), 1, "{count}");
        assert!(
            build_chain(&source).truncated,
            "{count}: the exact field refuses"
        );
    }
}

#[test]
fn a_blended_array_past_one_join_that_the_fold_cannot_draw_is_refused_everywhere() {
    // Balls wider than their wedges, over the ring's own centre: no fold, and
    // no join holds seventeen copies. Neither client draws a different shape.
    let source = blended_ring(17, 0.5, 0.8, 0.2);
    assert!(!folds(&source.prims, &source.modifiers));
    assert!(build_chain(&source).truncated);
    assert!(build_matching_render(&source).truncated);
    assert!(build_chain_for_render(&source).truncated);
}

#[test]
fn a_fold_past_one_join_has_the_surface_of_every_copy_blended_together() {
    // No complete tape holds these copies, so the reference is the N-way join
    // itself over each ball's exact distance.
    let ring_radius = 0.8f32;
    for count in [17, 24, 50] {
        let (ball_radius, blend) = ring_sizes(count);
        let source = blended_ring(count, ball_radius, ring_radius, blend);
        let folded = compile_chain(&source, matching_render(), CpuInputs::default())
            .unwrap_or_else(|error| panic!("{count}: {error:?}"))
            .evaluator;
        assert!(
            compile_chain(&source, CpuCompileOptions::default(), CpuInputs::default()).is_err(),
            "{count}: without match_render the exact field is refused"
        );
        let centres: Vec<[f64; 3]> = (0..count)
            .map(|k| {
                let angle = std::f64::consts::TAU * f64::from(k) / f64::from(count);
                let r = f64::from(ring_radius);
                [r * angle.cos(), r * angle.sin(), 0.0]
            })
            .collect();
        let balls = |p: [f64; 3]| -> Vec<f64> {
            centres
                .iter()
                .map(|c| {
                    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - ball_radius
                })
                .collect()
        };
        let every = |p: [f64; 3]| eas3l_sdf::booleans::op_smooth_union_n_encoded(&balls(p), blend);
        let unblended = |p: [f64; 3]| balls(p).into_iter().fold(f64::INFINITY, f64::min);
        let mut bridged = 0;
        let first = folded.try_evaluate_single_exact(centres[0]).unwrap();
        assert!(
            (first - every(centres[0])).abs() < 1e-4,
            "{count}: copies stand where the reference puts them ({first})"
        );
        let steps = 61;
        let extent = [1.1, 1.1, 0.3];
        let at = |axis: usize, i: usize| {
            -extent[axis] + 2.0 * extent[axis] * (i as f64 + 0.37) / (steps as f64)
        };
        let (mut inside, mut outside) = (0, 0);
        for x in 0..steps {
            for y in 0..steps {
                for z in 0..steps {
                    let p = [at(0, x), at(1, y), at(2, z)];
                    let reference = every(p);
                    let fold = folded.try_evaluate_single_exact(p).unwrap();
                    if reference.abs() < 1e-4 || fold.abs() < 1e-4 {
                        continue;
                    }
                    assert_eq!(
                        reference < 0.0,
                        fold < 0.0,
                        "{count}: sign differs at {p:?}: every copy {reference}, fold {fold}"
                    );
                    if reference < 0.0 {
                        inside += 1;
                        bridged += usize::from(unblended(p) > 0.0);
                    } else {
                        outside += 1;
                    }
                }
            }
        }
        assert!(
            inside > 100 && outside > 100,
            "{count} vacuous: {inside} in, {outside} out"
        );
        // The grid must sample where the blend changes the surface, or a fold
        // that dropped it would pass.
        assert!(bridged > 20, "{count}: only {bridged} samples in the blend");
    }
}
