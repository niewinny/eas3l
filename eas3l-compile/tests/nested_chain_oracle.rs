//! NUMERIC oracle for the nested-boolean fix (build_chain ranges<->modifiers
//! desync). The sibling `nested_chain.rs` asserts on the compiled TAPE STRUCTURE
//! (EVAL order, outermost op); this test EVALUATES the compiled chain with the
//! CPU SDF VM (`sdf`), proving the nested composition `A U (B - C)`
//! numerically -- BOTH distance and color -- at a discriminator point where the
//! buggy flat fold disagrees with the correct nested fold.
//!
//! Scene (all HARD booleans, blend 0):
//!   A (prim 0, obj 1): center (0,0,0) r=0.6, color RED   [0.8,0.1,0.1]
//!   B (prim 1, obj 2): center (1,0,0) r=0.6, color GREEN [0.1,0.8,0.1]
//!   C (prim 2, obj 3): center (0.5,0,0) r=0.9, color BLUE[0.1,0.1,0.8]
//!   modifiers = [A->B UNION (src0,tgt1), B->C SUBTRACT (src1,tgt2)]
//!
//! Discriminator P = (-0.3, 0, 0): inside A, outside B, inside C.
//!   CORRECT nested A U (B - C): (B-C) is empty at P (P not in B) -> reduces to
//!     A. A present -> SDF(P) < 0, owner = A -> color ~ RED.
//!   BUGGY flat (A-C)/(AUB)-C: C carves A at P -> SDF(P) > 0 and/or owner = C.

use eas3l_compile::build_scene;
use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::PrimIR;
use eas3l_compile::ir::{ChainIR, ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};
use eas3l_compile::layout::{InstructionEntry, PrimMirrorEntry};
use eas3l_sdf::evaluator::{Instruction, Primitive, PrimitiveMirror, SDFEvaluator};

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const BOOL_OP_UNION: i32 = eas3l_schema::booleans::BOOL_OP_UNION as i32;
const BOOL_OP_SUBTRACT: i32 = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
const PRIM_SPHERE: u32 = eas3l_schema::primitives::PRIM_SPHERE;

const RED: [f32; 3] = [0.8, 0.1, 0.1]; // A
const GREEN: [f32; 3] = [0.1, 0.8, 0.1]; // B
const BLUE: [f32; 3] = [0.1, 0.1, 0.8]; // C

fn translate(tx: f64, ty: f64, tz: f64) -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, tz, 1.0,
    ]
}

fn sphere(obj: u32, center: [f64; 3], r: f32, color: [f32; 3]) -> RawPrim {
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
        material_color: color,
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

/// A CARVE fold on the wire: a difference boolean carrying the
/// signed offset on the spare `emboss_radius` float AND the negative
/// `material_blend` marker the native preparation stamps on EVERY carve, at any
/// offset including 0.
fn carve(source_idx: i32, target_idx: i32, operation: i32, offset: f32) -> RawModifier {
    RawModifier {
        emboss_radius: offset,
        material_blend: -1.0,
        ..boolean(source_idx, target_idx, operation)
    }
}

fn build_chain(
    prims: Vec<RawPrim>,
    modifiers: Vec<RawModifier>,
    ranges: Vec<(usize, usize)>,
) -> ChainIR {
    let names: Vec<ObjectId> = prims.iter().map(|p| p.obj).collect();
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: names[0],
        kind: ChainKind::Chain,
        content_hash: 0,
        prims,
        modifiers,
        modifier_ranges: ranges,
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: names,
        mix: None,
    };
    let scene = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    });
    assert_eq!(scene.chains.len(), 1, "exactly one chain expected");
    scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .unwrap()
}

fn build_nested_chain() -> ChainIR {
    let prims = vec![
        sphere(1, [0.0, 0.0, 0.0], 0.6, RED),
        sphere(2, [1.0, 0.0, 0.0], 0.6, GREEN),
        sphere(3, [0.5, 0.0, 0.0], 0.9, BLUE),
    ];
    let modifiers = vec![
        boolean(0, 1, BOOL_OP_UNION),
        boolean(1, 2, BOOL_OP_SUBTRACT),
    ];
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
    scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .unwrap()
}

fn flat_col_major_to_core(flat: &[f32; 16]) -> [[f64; 4]; 4] {
    let mut m = [[0.0f64; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            m[row][col] = flat[col * 4 + row] as f64;
        }
    }
    m
}

fn core_primitive(p: &PrimIR) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: flat_col_major_to_core(&p.inv_matrix),
        prim_type: p.prim_type,
        rounding: p.rounding as f64,
        profile: p.profile as f64,
        chamfer_smooth: p.chamfer_smooth as f64,
        shape_param: p.shape_param as f64,
        half_extents: [
            p.half_extents[0] as f64,
            p.half_extents[1] as f64,
            p.half_extents[2] as f64,
        ],
        bbox_min: [
            p.bbox_min[0] as f64,
            p.bbox_min[1] as f64,
            p.bbox_min[2] as f64,
        ],
        bbox_max: [
            p.bbox_max[0] as f64,
            p.bbox_max[1] as f64,
            p.bbox_max[2] as f64,
        ],
        min_scale: p.min_scale as f64,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: p.curve_cyclic,
        bevel: p.bevel as f64,
        bevel_profile: p.bevel_profile as f64,
        bevel_chamfer_smooth: p.bevel_chamfer_smooth as f64,
        taper: p.taper as f64,
        grid: None,
    }
}

fn core_instruction(ins: &InstructionEntry) -> Instruction {
    Instruction {
        op: ins.op_type as u32,
        idx: ins.idx as usize,
        blend: ins.blend as f64,
        profile: ins.profile as f64,
        smooth: ins.smooth as f64,
        pad0: ins.pad0 as usize,
        aux1: ins.aux1 as f64,
        aux2: ins.aux2 as f64,
        // Carry the SSA register slots from the compiled (Sethi-Ullman) tape so
        // the CPU register VM reads byte-identical operands.
        dst: ins.dst as usize,
        src_a: ins.src_a as usize,
        src_b: ins.src_b as usize,
        pad1: ins._pad1.max(0) as usize,
    }
}

fn core_mirror(slot: &PrimMirrorEntry) -> PrimitiveMirror {
    PrimitiveMirror {
        origin: [
            slot.origin[0] as f64,
            slot.origin[1] as f64,
            slot.origin[2] as f64,
        ],
        axes: [
            [
                slot.axis_x[0] as f64,
                slot.axis_x[1] as f64,
                slot.axis_x[2] as f64,
            ],
            [
                slot.axis_y[0] as f64,
                slot.axis_y[1] as f64,
                slot.axis_y[2] as f64,
            ],
            [
                slot.axis_z[0] as f64,
                slot.axis_z[1] as f64,
                slot.axis_z[2] as f64,
            ],
        ],
        flags: slot.flags as u32,
        flip_flags: slot.flip_flags as u32,
        blend_radius: slot.blend_radius as f64,
        taper: 0.0,
        pad5: 0,
    }
}

fn oracle(c: &ChainIR) -> SDFEvaluator {
    let prims: Vec<Primitive> = c.prims.iter().map(core_primitive).collect();
    let instrs: Vec<Instruction> = c.instructions.iter().map(core_instruction).collect();
    let mirrors: Vec<PrimitiveMirror> = c.mirror_slots.iter().map(core_mirror).collect();
    SDFEvaluator::new_with_instructions(prims, instrs, mirrors)
}

#[test]
fn nested_union_subtract_numeric_oracle() {
    let chain = build_nested_chain();
    let eval = oracle(&chain);

    let p = [-0.3f64, 0.0, 0.0];

    let dist = eval.evaluate(&[p])[0];

    let prim_colors = [RED, GREEN, BLUE];
    let prim_blends = [0.0f32, 0.0, 0.0];
    let rgba = eval.evaluate_colors(&[p], &prim_colors, &prim_blends)[0];
    let rgb = [rgba[0], rgba[1], rgba[2]];

    let evals: Vec<i32> = chain
        .instructions
        .iter()
        .filter(|i| i.op_type == eas3l_compile::compile::OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();
    eprintln!("EVAL order = {evals:?}");
    eprintln!("SDF(P)     = {dist:.6}   (CORRECT nested => < 0)");
    eprintln!("color(P)   = [{:.3}, {:.3}, {:.3}]", rgb[0], rgb[1], rgb[2]);

    assert!(
        dist < 0.0,
        "SDF(P) must be < 0 (P inside A in nested fold); got {dist:.6}"
    );

    let close = |a: [f32; 3], b: [f32; 3]| {
        (a[0] - b[0]).abs() < 0.15 && (a[1] - b[1]).abs() < 0.15 && (a[2] - b[2]).abs() < 0.15
    };
    assert!(
        close(rgb, RED),
        "color at P must match A (RED {RED:?}); got {rgb:?}"
    );
    assert!(
        !close(rgb, BLUE),
        "color at P must NOT be C BLUE {BLUE:?}; got {rgb:?}"
    );
    assert!(
        !close(rgb, GREEN),
        "color at P must NOT be B GREEN {GREEN:?}; got {rgb:?}"
    );
}

/// Regression: a host modifier BELOW a boolean whose target chain has its own
/// booleans must fold onto the COMBINED result, in the user's stack order.
///
/// Scene (the "4 cubes" report, as spheres; all HARD booleans):
///   A (prim 0): center (0,0,0)   r=0.6  — chain root
///   B (prim 1): center (1,0,0)   r=0.6  — union target, has its own subtract
///   C (prim 2): center (1.5,0,0) r=0.4  — B's cutter
///   D (prim 3): center (0.9,0,0) r=0.3  — A's cutter, BELOW the union
///   A's stack: [UNION -> B, SUBTRACT -> D];  B's stack: [SUBTRACT -> C]
///   Correct field: ((A U (B - C)) - D).
///
/// Marshalled exactly as Python sends it: modifiers grouped contiguous-by-source
/// (host's stack first), ranges to match. The old `topo_sort_modifiers` re-sort
/// in build_chain hoisted SUBTRACT->D above UNION->B inside prim 0's range
/// (Kahn pops all in-degree-0 booleans before the union that depends on B's
/// subtract), compiling ((A - D) U (B - C)) — D's cut re-filled by the B part.
///
/// Discriminator P = (0.9,0,0): inside B, inside D, outside A, outside C.
///   CORRECT: (B-C) covers P, union covers P, D carves it  => SDF(P) > 0.
///   BUGGY:   D carves only A (already outside), union re-adds => SDF(P) < 0.
#[test]
fn sibling_subtract_below_nested_union_carves_the_union() {
    let prims = vec![
        sphere(1, [0.0, 0.0, 0.0], 0.6, RED),
        sphere(2, [1.0, 0.0, 0.0], 0.6, GREEN),
        sphere(3, [1.5, 0.0, 0.0], 0.4, BLUE),
        sphere(4, [0.9, 0.0, 0.0], 0.3, [0.8, 0.8, 0.1]),
    ];
    // Grouped-by-source marshal order: prim0's stack, then prim1's.
    let modifiers = vec![
        boolean(0, 1, BOOL_OP_UNION),    // A U (B-subtree)
        boolean(0, 3, BOOL_OP_SUBTRACT), // then - D (below the union)
        boolean(1, 2, BOOL_OP_SUBTRACT), // B - C
    ];
    let modifier_ranges = vec![(0usize, 2usize), (2, 1), (3, 0), (3, 0)];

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
        object_names: vec![ObjectId(1), ObjectId(2), ObjectId(3), ObjectId(4)],
        mix: None,
    };
    let delta = SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    };
    let scene = build_scene(&delta);
    assert_eq!(scene.chains.len(), 1, "exactly one chain expected");
    let chain = scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .unwrap();
    let eval = oracle(&chain);

    let p = [0.9f64, 0.0, 0.0];
    let dist = eval.evaluate(&[p])[0];

    let evals: Vec<i32> = chain
        .instructions
        .iter()
        .filter(|i| i.op_type == eas3l_compile::compile::OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();
    eprintln!("EVAL order = {evals:?}");
    eprintln!("SDF(P)     = {dist:.6}   (CORRECT ((A U (B-C)) - D) => > 0)");

    assert!(
        dist > 0.0,
        "P is inside D, so the subtract BELOW the union must carve it out of \
         the combined result; got SDF(P) = {dist:.6} (< 0 means the tape \
         compiled ((A - D) U (B - C)) — the subtract was hoisted above the union)"
    );
}

/// Discrimination proof for the sibling-order oracle above: compile the SAME
/// scene with prim 0's stack manually swapped to [SUBTRACT->D, UNION->B] (the
/// exact within-prim order the old topo re-sort produced) and show the SAME
/// discriminator P flips to inside. Proves the oracle is a genuine
/// discriminator, not a tautology.
#[test]
fn swapped_sibling_order_flips_the_discriminator() {
    use eas3l_compile::compile::compile_instructions;

    let raw_prims = [
        sphere(1, [0.0, 0.0, 0.0], 0.6, RED),
        sphere(2, [1.0, 0.0, 0.0], 0.6, GREEN),
        sphere(3, [1.5, 0.0, 0.0], 0.4, BLUE),
        sphere(4, [0.9, 0.0, 0.0], 0.3, [0.8, 0.8, 0.1]),
    ];
    // The hoisted order the old topo sort produced inside prim 0's range.
    let mut modifiers = vec![
        boolean(0, 3, BOOL_OP_SUBTRACT), // - D first (WRONG: user put it below)
        boolean(0, 1, BOOL_OP_UNION),    // then U (B-subtree)
        boolean(1, 2, BOOL_OP_SUBTRACT),
    ];
    let ranges = vec![(0usize, 2usize), (2, 1), (3, 0), (3, 0)];
    let t = compile_instructions(raw_prims.len() as i32, &mut modifiers, &ranges);

    // Resolve prim transforms via transform.rs (same as build_scene does).
    let prims: Vec<Primitive> = raw_prims
        .iter()
        .map(|rp| core_primitive(&eas3l_compile::transform::resolve_prim(rp)))
        .collect();
    let instrs: Vec<Instruction> = t.instructions.iter().map(core_instruction).collect();
    let mirrors: Vec<PrimitiveMirror> = t.mirrors.iter().map(core_mirror).collect();
    let eval = SDFEvaluator::new_with_instructions(prims, instrs, mirrors);

    let p = [0.9f64, 0.0, 0.0];
    let dist = eval.evaluate(&[p])[0];
    eprintln!("[SWAPPED] SDF(P) = {dist:.6}   (hoisted order => < 0)");
    assert!(
        dist < 0.0,
        "the hoisted order ((A - D) U (B - C)) must leave P inside; got {dist:.6}"
    );
}

/// Carve (solid hull): a carve cuts the mesh
/// but its TARGET is treated as an object for other cutters. The target's own
/// HOLLOWING folds must not shape the pocket, or the base keeps an enclosed
/// PEG of its own material floating inside the cut.
///
/// Scene (all hard booleans, blend 0):
///   S1 (prim 0, obj 1): sphere r = 2.00 @ (0, 0, 0)   — the carved base
///   S2 (prim 1, obj 2): sphere r = 0.50 @ (1.2, 0, 0) — the carve target
///   S3 (prim 2, obj 3): sphere r = 0.25 @ (1.2, 0, 0) — S2's own cutter,
///                                                       concentric, so S2
///                                                       renders as a shell
///   S1's stack: [CARVE -> S2 (offset)];  S2's stack: [SUBTRACT -> S3]
///
/// P_peg = (1.2, 0, 0) is the peg's dead centre. MEASURED on the pre-fix
/// binary: -0.150000 at offset 0.1 and -0.250000 at offset 0 (inside the base
/// = the peg). Under the hull the pocket swallows it: +0.60 / +0.50. Every
/// control is byte-stable across the change.
#[test]
fn carve_target_compiles_as_its_solid_hull() {
    for (offset, want_peg, want_wall) in [(0.1f32, 0.60f64, 0.20f64), (0.0, 0.50, 0.10)] {
        let chain = build_chain(
            vec![
                sphere(1, [0.0, 0.0, 0.0], 2.0, RED),
                sphere(2, [1.2, 0.0, 0.0], 0.5, GREEN),
                sphere(3, [1.2, 0.0, 0.0], 0.25, BLUE),
            ],
            vec![
                carve(0, 1, BOOL_OP_SUBTRACT, offset),
                boolean(1, 2, BOOL_OP_SUBTRACT),
            ],
            vec![(0, 1), (1, 1), (2, 0)],
        );
        let eval = oracle(&chain);
        let d = |p: [f64; 3]| eval.evaluate(&[p])[0];

        // THE discriminator: the peg's centre must be OUTSIDE the base.
        let peg = d([1.2, 0.0, 0.0]);
        assert!(
            (peg - want_peg).abs() < 1e-6,
            "offset {offset}: peg centre must read {want_peg} \
             (pre-fix: -0.15 at 0.1, -0.25 at 0); got {peg:.6}"
        );
        // Controls: the pocket WALL and the untouched base must not move.
        assert!(
            (d([1.6, 0.0, 0.0]) - want_wall).abs() < 1e-6,
            "offset {offset}: pocket wall moved"
        );
        assert!(
            (d([0.0, 0.0, 0.0]) + 2.0).abs() < 1e-6,
            "offset {offset}: base centre moved"
        );
        assert!(
            (d([-1.0, 0.0, 0.0]) + 1.0).abs() < 1e-6,
            "offset {offset}: far side moved"
        );

        // Structural non-vacuity: the hull is what produced the numbers.
        let ins = &chain.instructions;
        let c = |op: i32| ins.iter().filter(|i| i.op_type == op).count();
        let evals: std::collections::HashSet<i32> = ins
            .iter()
            .filter(|i| i.op_type == eas3l_compile::compile::OP_EVAL_PRIM)
            .map(|i| i.idx)
            .collect();
        assert_eq!(
            evals,
            std::collections::HashSet::from([0, 1]),
            "offset {offset}: prim 2 must never be evaluated"
        );
        assert_eq!(
            c(eas3l_compile::compile::OP_BOOL_SCOPE),
            0,
            "offset {offset}"
        );
        // Offset alone still picks the opcode: nonzero -> OP_CARVE,
        // 0 -> the classic hard difference.
        assert_eq!(
            (
                c(eas3l_compile::compile::OP_CARVE),
                c(eas3l_compile::compile::OP_HARD_BOOLEAN)
            ),
            if offset == 0.0 { (0, 1) } else { (1, 0) },
            "offset {offset}: opcode choice stays offset-keyed"
        );
    }

    // The OTHER half of the rule: S2's OWN chain is untouched — it still
    // renders as S2 - S3, so its centre stays hollow (+0.25).
    let standalone = build_chain(
        vec![
            sphere(2, [1.2, 0.0, 0.0], 0.5, GREEN),
            sphere(3, [1.2, 0.0, 0.0], 0.25, BLUE),
        ],
        vec![boolean(0, 1, BOOL_OP_SUBTRACT)],
        vec![(0, 1), (1, 0)],
    );
    let d = oracle(&standalone).evaluate(&[[1.2, 0.0, 0.0]])[0];
    assert!(
        (d - 0.25).abs() < 1e-6,
        "the carve target must still render with its own cutter applied; got {d:.6}"
    );
}
