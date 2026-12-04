//! Regression: a chain THROUGH an intermediate prim (A boolean B, B boolean C —
//! so B→C carries source_idx=1) must compile to the NESTED tape
//! `A_op(d_A, B_op(d_B, d_C))`, NOT leak C onto A.
//!
//! The original bug (fixed in lib.rs::build_chain): build_chain re-ran the
//! (since-deleted) `topo_sort_modifiers` on the modifier array but reused
//! Python's `modifier_ranges` (computed for the PRE-sort order), desyncing
//! ranges↔modifiers for a chain through an intermediate: prim A's range then
//! pointed at B's modifier, so C subtracted straight off A and **B dropped out
//! of the tape entirely** (EVAL order [0,2] instead of [0,1,2]). build_chain
//! now recomputes the ranges (group-by-source, preserving within-prim stack
//! order) with NO topo sort — the recursive `emit_object` resolves cross-prim
//! deps itself, and the sort's only observable effect after regrouping was
//! corrupting within-prim order (see nested_chain_oracle.rs).
//!
//! Drives the REAL `build_scene` entry point so it covers `build_chain`'s
//! regroup→compile sequence AND the ranges stored into `ChainIR`
//! (resident_delta reads them per prim).

use eas3l_compile::build_scene;
use eas3l_compile::compile::{RawModifier, OP_EVAL_PRIM, OP_HARD_BOOLEAN};
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const BOOL_OP_UNION: i32 = eas3l_schema::booleans::BOOL_OP_UNION as i32;
const BOOL_OP_SUBTRACT: i32 = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
const PRIM_SPHERE: u32 = eas3l_schema::primitives::PRIM_SPHERE;

/// Column-major translate matrix.
fn translate(tx: f64, ty: f64, tz: f64) -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        tx, ty, tz, 1.0,
    ]
}

fn sphere(obj: u32, center: [f64; 3], r: f32) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: translate(center[0], center[1], center[2]),
        bbox_center: [0.0, 0.0, 0.0],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [r, r, r],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8, 0.1, 0.1],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn boolean(source_idx: i32, target_idx: i32, operation: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN,
        source_idx,
        target_idx,
        operation,
        blend: 0.0,
        material_blend: 1.0,
        ..Default::default()
    }
}

/// Build the A→B→C scene through the production entry point and return the
/// single chain's tape EVAL-prim order + the outermost op.
fn nested_scene(a_op: i32, b_op: i32) -> (Vec<i32>, (i32, i32), Vec<(usize, usize)>, usize) {
    // A(0) a_op B(1); B(1) b_op C(2). Geometry: A at origin, B overlaps A, C
    // overlaps B (and partly A) — the layout that discriminates nested from
    // flat, though here we assert on the TAPE which is layout-independent.
    let prims = vec![
        sphere(1, [0.0, 0.0, 0.0], 0.6),
        sphere(2, [1.0, 0.0, 0.0], 0.6),
        sphere(3, [0.5, 0.0, 0.0], 0.9),
    ];
    // Python marshals modifiers grouped-by-source with consistent ranges:
    //   modifiers = [A->B (slot0), B->C (slot1)], ranges = [(0,1),(1,1),(2,0)]
    let modifiers = vec![boolean(0, 1, a_op), boolean(1, 2, b_op)];
    let modifier_ranges = vec![(0usize, 1usize), (1, 1), (2, 0)];

    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims,
        modifiers,
        modifier_ranges,
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1), ObjectId(2), ObjectId(3)],
        mix: None,
    };
    let delta = SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    };
    let scene = build_scene(&delta);
    assert_eq!(scene.chains.len(), 1, "exactly one chain expected");
    let c = &scene.chains[0];

    let evals: Vec<i32> = c
        .instructions
        .iter()
        .filter(|i| i.op_type == OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();
    let last = c.instructions.last().expect("non-empty tape");
    (
        evals,
        (last.op_type, last.idx),
        c.modifier_ranges.clone(),
        c.modifiers.len(),
    )
}

#[test]
fn nested_union_subtract_evaluates_all_three_prims() {
    // A UNION B, B SUBTRACT C — the reported case.
    let (evals, (last_op, last_idx), ranges, n_mods) =
        nested_scene(BOOL_OP_UNION, BOOL_OP_SUBTRACT);

    // PRE-FIX this was [0, 2] — B (prim 1) was dropped and C subtracted off A.
    assert!(
        evals.contains(&0) && evals.contains(&1) && evals.contains(&2),
        "all three prims must be evaluated; got EVAL order {evals:?} \
         (B missing => the desync bug)"
    );
    // NOTE: the EVAL *order* is no longer "base first". The
    // Sethi-Ullman scheduler evaluates the heavier TARGET subtree (B − C) before
    // the lighter source A, so the order is [1, 2, 0] — the register operand
    // slots (src_a = source, src_b = target) preserve the semantics regardless.
    // The structural invariant is the OUTERMOST op = A's UNION (the root combine
    // is the LAST instruction), with the SUBTRACT (C) strictly nested inside.
    assert!(
        last_op == OP_HARD_BOOLEAN && last_idx == BOOL_OP_UNION,
        "outermost op must be A's UNION (A unions the B-subtree), got op={last_op} idx={last_idx}"
    );

    // ranges↔modifiers must be self-consistent in the stored ChainIR.
    let total: usize = ranges.iter().map(|&(_, c)| c).sum();
    assert_eq!(
        total, n_mods,
        "modifier_ranges counts must cover every modifier"
    );
}

#[test]
fn nested_all_subtract_keeps_nesting() {
    // A SUBTRACT B, B SUBTRACT C  ==>  A − (B − C). All three prims present.
    let (evals, _, ranges, n_mods) = nested_scene(BOOL_OP_SUBTRACT, BOOL_OP_SUBTRACT);
    assert!(
        evals.contains(&0) && evals.contains(&1) && evals.contains(&2),
        "all three prims must evaluate; got {evals:?}"
    );
    let total: usize = ranges.iter().map(|&(_, c)| c).sum();
    assert_eq!(total, n_mods);
}
