//! Structural audit of the chain tape compiler across the modifier-interaction
//! space, plus a VM register-peak simulation. Targets the "skipped difference
//! booleans / mirrors in chains" symptom WITHOUT a geometric oracle:
//!   * count(OP_BOOLEAN + OP_HARD_BOOLEAN) == count(MOD_BOOLEAN)
//!   * count(OP_MIRROR)==MOD_MIRROR, OP_ARRAY==MOD_ARRAY, OP_TWIST/BEND likewise
//!   * every prim 0..n appears in >=1 OP_EVAL_PRIM (nothing dropped)
//!   * #PUSH_POINT(+BOOL_SCOPE) == #POP_POINT (balanced point stack)
//!
//! The register-peak sim PROVES the GPU overflow the register-tape refactor
//! eliminated: the boolean tree is Sethi-Ullman scheduled so the
//! live-register peak is the Strahler number — a LINEAR nested chain of ANY
//! depth peaks at 2 registers (it used to overflow the old 8-slot GPU stack at
//! nesting depth 9), and even a balanced 256-leaf tree stays at ~9 ≪ the
//! 16-register file. Overflow is now impossible for a legal chain.

use eas3l_compile::build_scene;
use eas3l_compile::compile::{
    RawModifier, OP_ARRAY, OP_BEND, OP_BOOLEAN, OP_BOOL_SCOPE, OP_CARVE, OP_CURVE_SWEEP,
    OP_ELONGATE, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_LATTICE, OP_LOFT, OP_LOFT_COLLAPSE, OP_MIRROR,
    OP_POP_POINT, OP_PUSH_POINT, OP_REVOLVE, OP_SOLIDIFY, OP_SWEEP_CAP, OP_TWIST,
};
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta, ScopeKind};
use eas3l_compile::layout::PrimMirrorEntry;

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const MOD_MIRROR: i32 = eas3l_schema::modifiers::MOD_MIRROR as i32;
const MOD_SOLIDIFY: i32 = eas3l_schema::modifiers::MOD_SOLIDIFY as i32;
const MOD_ARRAY: i32 = eas3l_schema::modifiers::MOD_ARRAY as i32;
const MOD_TWIST: i32 = eas3l_schema::modifiers::MOD_TWIST as i32;
const MOD_BEND: i32 = eas3l_schema::modifiers::MOD_BEND as i32;
const MOD_REVOLVE: i32 = eas3l_schema::modifiers::MOD_REVOLVE as i32;
const MOD_EXTRUDE: i32 = eas3l_schema::modifiers::MOD_EXTRUDE as i32;
const MOD_SWEEP: i32 = eas3l_schema::modifiers::MOD_SWEEP as i32;
const MOD_LATTICE: i32 = eas3l_schema::modifiers::MOD_LATTICE as i32;
const PRIM_SPHERE: u32 = eas3l_schema::primitives::PRIM_SPHERE;
const U: i32 = eas3l_schema::booleans::BOOL_OP_UNION as i32;
const S: i32 = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
const I: i32 = eas3l_schema::booleans::BOOL_OP_INTERSECT as i32;
const SU: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32;
const SS: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT as i32;

fn translate(t: f64) -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, t, 0.0, 0.0, 1.0,
    ]
}

fn sphere(obj: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: translate(f64::from(obj) * 0.5),
        bbox_center: [0.0, 0.0, 0.0],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [0.6, 0.6, 0.6],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8, 0.8, 0.8],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn scope_entry() -> PrimMirrorEntry {
    PrimMirrorEntry {
        origin: [0.0, 0.0, 0.0, 0.0],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 1.0, 0.0],
        flags: 1,
        flip_flags: 0,
        blend_radius: 0.0,
        _pad5: 0,
    }
}

fn boolean(src: i32, tgt: i32, op: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN,
        source_idx: src,
        target_idx: tgt,
        operation: op,
        blend: 0.0,
        material_blend: 1.0,
        ..Default::default()
    }
}

/// Carve: a BOOLEAN fold with a carve offset riding the spare
/// `emboss_radius` float (the OP_CARVE `aux2` on the wire); the resolved
/// BooleanOp code rides `operation` as usual. `material_blend` is NEGATIVE
/// because the native preparation stamps it on EVERY carve at EVERY offset
/// (`eas3l_kernel::modeling::preparation`) — it is the compiler's only carve signal once
/// the offset is 0 (`eas3l_compile::compile::is_carve`), so the fixture has to carry
/// it or it misrepresents the wire.
fn carve(src: i32, tgt: i32, op: i32, offset: f32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN,
        source_idx: src,
        target_idx: tgt,
        operation: op,
        blend: 0.25,
        emboss_radius: offset,
        material_blend: -1.0,
        ..Default::default()
    }
}

fn solidify(src: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_SOLIDIFY,
        source_idx: src,
        target_idx: 0,
        blend: 0.15,
        ..Default::default()
    }
}

fn scope(src: i32, mtype: i32) -> RawModifier {
    RawModifier {
        modifier_type: mtype,
        source_idx: src,
        target_idx: 0,
        operation: 0,
        slot_entry: Some(scope_entry()),
        ..Default::default()
    }
}

/// A chain-target SWEEP (surface-to-surface loft): A-side slot + the
/// target-side elongate riding fence_entries[0] + a real target prim.
fn loft_sweep(src: i32, tgt: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_SWEEP,
        source_idx: src,
        target_idx: tgt,
        operation: 0,
        slot_entry: Some(scope_entry()),
        fence_entries: vec![scope_entry()],
        ..Default::default()
    }
}

/// A CAD path sweep: home slot + `n` polyline node slots (flip_flags
/// bit 2 marks the path form on every slot), no prim target.
fn path_sweep_rounded(src: i32, n: usize, end_round: f32) -> RawModifier {
    let mut e = scope_entry();
    e.flip_flags = 4;
    let mut node = scope_entry();
    node.flip_flags = 4;
    RawModifier {
        modifier_type: MOD_SWEEP,
        source_idx: src,
        target_idx: -1,
        operation: 0,
        slot_entry: Some(e),
        fence_entries: (0..n)
            .map(|i| {
                let mut ne = node;
                ne.origin[0] = i as f32;
                if i == n - 1 {
                    ne.origin[3] = end_round;
                }
                ne
            })
            .collect(),
        ..Default::default()
    }
}

fn path_sweep(src: i32, n: usize) -> RawModifier {
    path_sweep_rounded(src, n, 0.0)
}

/// A LATTICE cage: head slot with packed resolution `nu x nv x nw`
/// (interp codes 0, band 0.2, max-displacement 0.1 riding origin.w) +
/// the matching payload run (4 points per entry, flip_flags bit 6).
fn lattice(src: i32, nu: usize, nv: usize, nw: usize) -> RawModifier {
    let mut head = scope_entry();
    head.flags = (nu | (nv << 8) | (nw << 16)) as i32;
    head.flip_flags = 0;
    head.blend_radius = 0.2;
    head.origin[3] = 0.1;
    let n_entries = (nu * nv * nw).div_ceil(4);
    let mut payload = scope_entry();
    payload.flip_flags = 64;
    RawModifier {
        modifier_type: MOD_LATTICE,
        source_idx: src,
        target_idx: -1,
        operation: 0,
        slot_entry: Some(head),
        fence_entries: vec![payload; n_entries],
        ..Default::default()
    }
}

/// Group modifiers contiguous-by-source (the wire format Python marshals) and
/// run the production build_scene -> build_chain. Returns the compiled chain.
fn compile_chain(n_prims: u32, mods: &[RawModifier]) -> eas3l_compile::ir::ChainIR {
    let prims: Vec<RawPrim> = (1..=n_prims).map(sphere).collect();
    let mut grouped: Vec<RawModifier> = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for p in 0..n_prims as i32 {
        let start = grouped.len();
        for m in mods.iter().filter(|m| m.source_idx == p) {
            grouped.push(m.clone());
        }
        ranges.push((start, grouped.len() - start));
    }
    let chain = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims,
        modifiers: grouped,
        modifier_ranges: ranges,
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: (1..=n_prims).map(ObjectId).collect(),
        mix: None,
    };
    let scene = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    });
    assert_eq!(scene.chains.len(), 1, "exactly one chain");
    scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .unwrap()
}

fn audit(name: &str, n_prims: u32, mods: Vec<RawModifier>) {
    // Classic booleans (offset 0) emit OP_BOOLEAN/OP_HARD_BOOLEAN; a
    // nonzero carve offset routes the SAME modifier kind to OP_CARVE.
    let want_bool = mods
        .iter()
        .filter(|m| m.modifier_type == MOD_BOOLEAN && m.emboss_radius == 0.0)
        .count();
    let want_mirror = mods
        .iter()
        .filter(|m| m.modifier_type == MOD_MIRROR)
        .count();
    let want_array = mods.iter().filter(|m| m.modifier_type == MOD_ARRAY).count();
    let want_twist = mods.iter().filter(|m| m.modifier_type == MOD_TWIST).count();
    let want_bend = mods.iter().filter(|m| m.modifier_type == MOD_BEND).count();
    let want_revolve = mods
        .iter()
        .filter(|m| m.modifier_type == MOD_REVOLVE)
        .count();
    // EXTRUDE and legacy SWEEP compile to one OP_ELONGATE each; a
    // chain-target (loft) SWEEP emits TWO (both bracket warps) plus one
    // OP_LOFT.
    let want_loft = mods
        .iter()
        .filter(|m| {
            m.modifier_type == MOD_SWEEP
                && m.target_idx >= 0
                && m.slot_entry.is_some()
                && m.fence_entries.len() == 1
        })
        .count();
    // A CAD path sweep (home slot + >= 2 node slots) compiles to one
    // OP_CURVE_SWEEP scope.
    let want_path = mods
        .iter()
        .filter(|m| {
            m.modifier_type == MOD_SWEEP && m.slot_entry.is_some() && m.fence_entries.len() >= 2
        })
        .count();
    // A rounded END on a path sweep appends one OP_SWEEP_CAP after the pop.
    let want_cap = mods
        .iter()
        .filter(|m| {
            m.modifier_type == MOD_SWEEP
                && m.slot_entry.is_some()
                && m.fence_entries.len() >= 2
                && (m.fence_entries.first().is_some_and(|e| e.origin[3] > 1e-9)
                    || m.fence_entries.last().is_some_and(|e| e.origin[3] > 1e-9))
        })
        .count();
    // A valid LATTICE (head resolution matching its 4-per-entry payload)
    // compiles to one OP_LATTICE scope; anything else emits nothing.
    let want_lattice = mods
        .iter()
        .filter(|m| {
            m.modifier_type == MOD_LATTICE
                && m.slot_entry.is_some_and(|e| {
                    let f = e.flags as u32;
                    let n = ((f & 0xff) * ((f >> 8) & 0xff) * ((f >> 16) & 0xff)) as usize;
                    n > 0 && m.fence_entries.len() == n.div_ceil(4)
                })
        })
        .count();
    // Every NON-NOOP carving boolean (nonzero offset, target in range)
    // emits exactly one OP_CARVE; a degenerate target emits nothing.
    let want_carve = mods
        .iter()
        .filter(|m| {
            m.modifier_type == MOD_BOOLEAN
                && m.emboss_radius != 0.0
                && m.target_idx >= 0
                && m.target_idx < n_prims as i32
        })
        .count();
    // Loft sweeps emit ZERO elongates now — their brackets are the two
    // OP_LOFT_COLLAPSE point ops. Path sweeps emit OP_CURVE_SWEEP.
    let want_elongate = mods
        .iter()
        .filter(|m| m.modifier_type == MOD_EXTRUDE || m.modifier_type == MOD_SWEEP)
        .count()
        - want_loft
        - want_path;

    let chain = compile_chain(n_prims, &mods);
    let ins = &chain.instructions;
    let c = |op: i32| ins.iter().filter(|i| i.op_type == op).count();

    let got_bool = c(OP_BOOLEAN) + c(OP_HARD_BOOLEAN);
    let pushes = c(OP_PUSH_POINT) + c(OP_BOOL_SCOPE);
    let pops = c(OP_POP_POINT);
    let evals: std::collections::HashSet<i32> = ins
        .iter()
        .filter(|i| i.op_type == OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();

    let mut errs: Vec<String> = Vec::new();
    // Each loft MAY add one hard-union onto the accumulator (it does
    // whenever the prim's value already materialised — scope boundaries
    // force materialisation, so this depends on emission structure, not
    // just stack order). Bound instead of predicting: dropped booleans
    // still fail the lower bound.
    if got_bool < want_bool || got_bool > want_bool + want_loft {
        errs.push(format!(
            "BOOLEANS want {want_bool}..={} got {got_bool}",
            want_bool + want_loft
        ));
    }
    if c(OP_MIRROR) != want_mirror {
        errs.push(format!("MIRRORS want {want_mirror} got {}", c(OP_MIRROR)));
    }
    if c(OP_ARRAY) != want_array {
        errs.push(format!("ARRAYS want {want_array} got {}", c(OP_ARRAY)));
    }
    if c(OP_TWIST) != want_twist {
        errs.push(format!("TWIST want {want_twist} got {}", c(OP_TWIST)));
    }
    if c(OP_BEND) != want_bend {
        errs.push(format!("BEND want {want_bend} got {}", c(OP_BEND)));
    }
    if c(OP_REVOLVE) != want_revolve {
        errs.push(format!("REVOLVE want {want_revolve} got {}", c(OP_REVOLVE)));
    }
    if c(OP_ELONGATE) != want_elongate {
        errs.push(format!(
            "ELONGATE (extrude+sweep) want {want_elongate} got {}",
            c(OP_ELONGATE)
        ));
    }
    if c(OP_LOFT) != want_loft {
        errs.push(format!("LOFT want {want_loft} got {}", c(OP_LOFT)));
    }
    if c(OP_LOFT_COLLAPSE) != 2 * want_loft {
        errs.push(format!(
            "LOFT_COLLAPSE want {} got {}",
            2 * want_loft,
            c(OP_LOFT_COLLAPSE)
        ));
    }
    if c(OP_CURVE_SWEEP) != want_path {
        errs.push(format!(
            "CURVE_SWEEP want {want_path} got {}",
            c(OP_CURVE_SWEEP)
        ));
    }
    if c(OP_SWEEP_CAP) != want_cap {
        errs.push(format!("SWEEP_CAP want {want_cap} got {}", c(OP_SWEEP_CAP)));
    }
    if c(OP_CARVE) != want_carve {
        errs.push(format!("CARVE want {want_carve} got {}", c(OP_CARVE)));
    }
    if c(OP_LATTICE) != want_lattice {
        errs.push(format!("LATTICE want {want_lattice} got {}", c(OP_LATTICE)));
    }
    for p in 0..n_prims as i32 {
        if !evals.contains(&p) {
            errs.push(format!("PRIM {p} never evaluated (dropped)"));
        }
    }
    if pushes != pops {
        errs.push(format!(
            "UNBALANCED points: {pushes} push(+scope) vs {pops} pop"
        ));
    }
    let tape: Vec<(i32, i32)> = ins.iter().map(|i| (i.op_type, i.idx)).collect();
    assert!(
        errs.is_empty(),
        "CHAIN AUDIT FAIL [{name}] (n_prims={n_prims}): {} — tape (op, idx): {tape:?}",
        errs.join("; ")
    );
    eprintln!(
        "[audit] {name}: OK bool={got_bool} mirror={} array={} evals={}",
        c(OP_MIRROR),
        c(OP_ARRAY),
        evals.len()
    );
}

#[test]
fn audit_boolean_combinations() {
    audit("flat_union", 2, vec![boolean(0, 1, U)]);
    audit("flat_subtract", 2, vec![boolean(0, 1, S)]);
    audit("flat_intersect", 2, vec![boolean(0, 1, I)]);
    audit(
        "union_then_subtract",
        3,
        vec![boolean(0, 1, U), boolean(0, 2, S)],
    );
    audit("two_subtracts", 3, vec![boolean(0, 1, S), boolean(0, 2, S)]);
    audit(
        "three_children",
        4,
        vec![boolean(0, 1, U), boolean(0, 2, S), boolean(0, 3, U)],
    );
    audit(
        "nested_union_subtract",
        3,
        vec![boolean(0, 1, U), boolean(1, 2, S)],
    );
    audit(
        "nested_subtract_subtract",
        3,
        vec![boolean(0, 1, S), boolean(1, 2, S)],
    );
    audit(
        "nested_subtract_union",
        3,
        vec![boolean(0, 1, S), boolean(1, 2, U)],
    );
    audit(
        "nested_union_union",
        3,
        vec![boolean(0, 1, U), boolean(1, 2, U)],
    );
    audit(
        "deep_4",
        4,
        vec![boolean(0, 1, U), boolean(1, 2, U), boolean(2, 3, S)],
    );
    audit(
        "deep_mixed",
        4,
        vec![boolean(0, 1, S), boolean(1, 2, U), boolean(2, 3, S)],
    );
    audit(
        "root_child_plus_nested",
        4,
        vec![boolean(0, 1, U), boolean(0, 2, S), boolean(1, 3, S)],
    );
}

#[test]
fn audit_mirror_combinations() {
    audit("mirror_root_only", 1, vec![scope(0, MOD_MIRROR)]);
    audit(
        "mirror_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_MIRROR)],
    );
    audit(
        "subtract_mirrored_cutter",
        2,
        vec![boolean(0, 1, S), scope(1, MOD_MIRROR)],
    );
    audit(
        "mirror_root_then_subtract",
        2,
        vec![scope(0, MOD_MIRROR), boolean(0, 1, S)],
    );
    audit(
        "subtract_then_mirror_root",
        2,
        vec![boolean(0, 1, S), scope(0, MOD_MIRROR)],
    );
    audit(
        "mirror_root_two_bools",
        3,
        vec![scope(0, MOD_MIRROR), boolean(0, 1, U), boolean(0, 2, S)],
    );
    audit(
        "nested_subtract_mirrored_leaf",
        3,
        vec![boolean(0, 1, U), boolean(1, 2, S), scope(2, MOD_MIRROR)],
    );
    audit(
        "mirror_on_intermediate",
        3,
        vec![boolean(0, 1, S), scope(1, MOD_MIRROR), boolean(1, 2, S)],
    );
    audit(
        "both_root_and_member_mirror",
        2,
        vec![scope(0, MOD_MIRROR), boolean(0, 1, U), scope(1, MOD_MIRROR)],
    );
}

#[test]
fn audit_array_and_deform_combinations() {
    audit("array_root", 1, vec![scope(0, MOD_ARRAY)]);
    audit(
        "array_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY)],
    );
    audit(
        "subtract_arrayed_cutter",
        2,
        vec![boolean(0, 1, S), scope(1, MOD_ARRAY)],
    );
    audit(
        "twist_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_TWIST)],
    );
    audit("revolve_root", 1, vec![scope(0, MOD_REVOLVE)]);
    audit(
        "revolve_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_REVOLVE)],
    );
    audit(
        "revolve_under_array",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), scope(1, MOD_REVOLVE)],
    );
    audit("extrude_root", 1, vec![scope(0, MOD_EXTRUDE)]);
    audit(
        "extrude_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_EXTRUDE)],
    );
    audit(
        "extrude_under_array",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), scope(1, MOD_EXTRUDE)],
    );
    audit(
        "extrude_on_revolved_member",
        2,
        vec![
            boolean(0, 1, U),
            scope(1, MOD_REVOLVE),
            scope(1, MOD_EXTRUDE),
        ],
    );
    audit("sweep_root", 1, vec![scope(0, MOD_SWEEP)]);
    audit(
        "sweep_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_SWEEP)],
    );
    audit(
        "sweep_under_array",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), scope(1, MOD_SWEEP)],
    );
    audit(
        "sweep_plus_extrude_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_EXTRUDE), scope(1, MOD_SWEEP)],
    );
    audit("path_sweep_root", 1, vec![path_sweep(0, 3)]);
    audit(
        "path_sweep_rounded_end",
        1,
        vec![path_sweep_rounded(0, 3, 0.4)],
    );
    audit(
        "path_sweep_rounded_member",
        2,
        vec![boolean(0, 1, U), path_sweep_rounded(1, 4, 0.3)],
    );
    audit(
        "path_sweep_member",
        2,
        vec![boolean(0, 1, U), path_sweep(1, 4)],
    );
    audit(
        "path_sweep_under_array",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), path_sweep(1, 3)],
    );
    audit(
        "path_sweep_plus_extrude",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_EXTRUDE), path_sweep(1, 2)],
    );
    audit("lattice_root", 1, vec![lattice(0, 3, 3, 3)]);
    audit(
        "lattice_member",
        2,
        vec![boolean(0, 1, U), lattice(1, 2, 2, 2)],
    );
    audit(
        "lattice_under_array",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), lattice(1, 3, 3, 3)],
    );
    audit(
        "lattice_on_path_sweep",
        1,
        vec![path_sweep(0, 3), lattice(0, 2, 2, 2)],
    );
    audit("lattice_degenerate_axis", 1, vec![lattice(0, 1, 3, 3)]);
    // A mismatched payload (one entry short) must be fully inert:
    // zero OP_LATTICE, zero push/pop skew.
    let mut broken = lattice(0, 3, 3, 3);
    broken.fence_entries.pop();
    audit("lattice_invalid_inert", 1, vec![broken]);
    audit("loft_pair", 2, vec![loft_sweep(0, 1)]);
    audit(
        "loft_after_union",
        2,
        vec![boolean(0, 1, U), loft_sweep(0, 1)],
    );
    audit(
        "loft_under_twist",
        2,
        vec![scope(0, MOD_TWIST), loft_sweep(0, 1)],
    );
    audit(
        "array_plus_mirror_member",
        2,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), scope(1, MOD_MIRROR)],
    );
    audit(
        "nested_with_array_and_subtract",
        3,
        vec![boolean(0, 1, U), scope(1, MOD_ARRAY), boolean(1, 2, S)],
    );
}

/// Carve: (a) `count(OP_CARVE) == count(nonzero-offset booleans)`
/// on chains mixing carves with classic booleans and scopes; the shared
/// `audit` also pins prim coverage, the classic-boolean count (carves must
/// NOT double-count there) and push/pop balance for every combination.
#[test]
fn audit_carve_combinations() {
    audit("carve_pair", 2, vec![carve(0, 1, SS, 0.15)]);
    audit("carve_union_pair", 2, vec![carve(0, 1, SU, 0.15)]);
    audit(
        "carve_between_booleans",
        4,
        vec![boolean(0, 1, U), carve(0, 2, SS, 0.2), boolean(0, 3, S)],
    );
    audit(
        "carve_on_nested_cutter",
        3,
        vec![boolean(0, 1, S), carve(1, 2, SS, 0.1)],
    );
    audit(
        "carve_mirrored_target",
        2,
        vec![carve(0, 1, SS, 0.2), scope(1, MOD_MIRROR)],
    );
    audit(
        "carve_under_array",
        2,
        vec![carve(0, 1, SS, 0.2), scope(0, MOD_ARRAY)],
    );
}

/// Carve: (b) a carve with `target_idx = -1` is a noop for BOTH the
/// label pass and the emit pass: the tape is byte-shaped exactly like the
/// same chain without the modifier (one bare OP_EVAL_PRIM), and no
/// OP_CARVE is emitted.
#[test]
fn carve_without_target_emits_nothing() {
    let with = compile_chain(1, &[carve(0, -1, SS, 0.3)]);
    let without = compile_chain(1, &[]);
    let shape = |c: &eas3l_compile::ir::ChainIR| -> Vec<(i32, i32)> {
        c.instructions.iter().map(|i| (i.op_type, i.idx)).collect()
    };
    assert_eq!(
        shape(&with),
        shape(&without),
        "a target_idx = -1 carve must compile as if absent"
    );
    assert_eq!(
        with.instructions
            .iter()
            .filter(|i| i.op_type == OP_CARVE)
            .count(),
        0,
        "no OP_CARVE may be emitted for an out-of-range target"
    );
}

/// Carve (solid hull): a carve's TARGET compiles with its HOLLOWING
/// folds dropped, so the base keeps no peg of its own material inside the
/// pocket. Pinned at BOTH offsets: the hull is not offset-gated, but the
/// OPCODE choice still is. Push/pop balance and the fold reservation survive.
#[test]
fn carve_nested_target_keeps_balance_and_reservation() {
    for (label, offset, want_carve, want_bool) in [
        ("offset 0.2", 0.2f32, 1usize, 0usize),
        ("offset 0", 0.0, 0, 1),
    ] {
        let chain = compile_chain(3, &[carve(0, 1, SS, offset), boolean(1, 2, S)]);
        let ins = &chain.instructions;
        let c = |op: i32| ins.iter().filter(|i| i.op_type == op).count();
        assert!(
            !chain.truncated,
            "{label}: reservation keeps the tape complete"
        );
        assert_eq!(c(OP_CARVE), want_carve, "{label}: OP_CARVE");
        assert_eq!(
            c(OP_BOOLEAN) + c(OP_HARD_BOOLEAN),
            want_bool,
            "{label}: only the carve's own combine, never the target's subtract"
        );
        assert_eq!(c(OP_EVAL_PRIM), 2, "{label}: prim 2 is hulled away");
        assert_eq!(c(OP_BOOL_SCOPE), 0, "{label}: no bracket survives the hull");
        let evals: std::collections::HashSet<i32> = ins
            .iter()
            .filter(|i| i.op_type == OP_EVAL_PRIM)
            .map(|i| i.idx)
            .collect();
        assert_eq!(
            evals,
            std::collections::HashSet::from([0, 1]),
            "{label}: exactly prims 0 and 1"
        );
        assert_eq!(
            c(OP_PUSH_POINT) + c(OP_BOOL_SCOPE),
            c(OP_POP_POINT),
            "{label}: point stack balanced"
        );
    }
}

/// Carve (solid hull): the hull drops ONLY the hollowing folds. An
/// ADDITIVE fold on the same target survives; a SOLIDIFY does not. Without
/// this case an implementation that skips the target's whole modifier RANGE
/// passes every other carve gate.
#[test]
fn carve_hull_keeps_additive_folds_and_drops_only_the_hollowing_ones() {
    let chain = compile_chain(
        4,
        &[
            carve(0, 1, SS, 0.2),
            boolean(1, 3, U),
            boolean(1, 2, S),
            solidify(1),
        ],
    );
    let ins = &chain.instructions;
    let c = |op: i32| ins.iter().filter(|i| i.op_type == op).count();
    let evals: std::collections::HashSet<i32> = ins
        .iter()
        .filter(|i| i.op_type == OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();
    assert!(evals.contains(&3), "the target's UNION operand survives");
    assert!(
        !evals.contains(&2),
        "the target's SUBTRACT operand is hulled away"
    );
    assert_eq!(c(OP_HARD_BOOLEAN), 1, "exactly the surviving union");
    assert_eq!(c(OP_SOLIDIFY), 0, "the target's solidify is hulled away");
    assert_eq!(c(OP_CARVE), 1);
    assert_eq!(c(OP_PUSH_POINT) + c(OP_BOOL_SCOPE), c(OP_POP_POINT));
}

/// Carve (solid hull): the rule PROPAGATES: a cut two levels below the
/// carve is hulled away too. Moving a subtract from the target onto one of the
/// target's union operands does not change the target's rendered shape, so it
/// must not change the pocket either.
#[test]
fn carve_hull_propagates_through_the_targets_union_operands() {
    let chain = compile_chain(
        4,
        &[carve(0, 1, SS, 0.2), boolean(1, 2, U), boolean(2, 3, S)],
    );
    let evals: std::collections::HashSet<i32> = chain
        .instructions
        .iter()
        .filter(|i| i.op_type == OP_EVAL_PRIM)
        .map(|i| i.idx)
        .collect();
    assert_eq!(
        evals,
        std::collections::HashSet::from([0, 1, 2]),
        "prim 3 cuts TWO levels below the carve and must still be hulled away"
    );
}

/// Carve: (d) the subtract-leaf OP_BOOL_SCOPE bracket is for
/// OFFSET-FREE booleans only (its cull test is offset-blind): a subtract
/// carve on a LEAF target emits its one OP_CARVE with NO scope bracket
/// (hard and smooth subtract codes both), while the SAME boolean with
/// offset 0 keeps the classic bracket.
#[test]
fn carve_subtract_leaf_takes_no_bool_scope_bracket() {
    for op in [S, SS] {
        let chain = compile_chain(2, &[carve(0, 1, op, 0.25)]);
        let ins = &chain.instructions;
        let c = |o: i32| ins.iter().filter(|i| i.op_type == o).count();
        assert_eq!(
            c(OP_BOOL_SCOPE),
            0,
            "subtract carve (op {op}) must not take the OP_BOOL_SCOPE bracket"
        );
        assert_eq!(c(OP_CARVE), 1, "op {op}: one OP_CARVE");
        assert_eq!(
            c(OP_PUSH_POINT),
            c(OP_POP_POINT),
            "op {op}: balanced points"
        );
    }
    // A plain subtract (no carve marker) keeps the classic subtract-leaf
    // bracket. A CARVE at offset 0 is NOT this tape any more: since the
    // solid-hull rule `is_carve` keys on the material marker and hulls the
    // target (see `carve_hull_*` above), so only the marker-free boolean is
    // byte-identical to pre-carve output.
    let classic = compile_chain(2, &[boolean(0, 1, S)]);
    let c = |o: i32| {
        classic
            .instructions
            .iter()
            .filter(|i| i.op_type == o)
            .count()
    };
    assert_eq!(
        c(OP_BOOL_SCOPE),
        1,
        "offset-free subtract keeps the bracket"
    );
    assert_eq!(c(OP_CARVE), 0, "offset-free subtract never emits OP_CARVE");
}

#[test]
fn dedicated_loft_uses_referenced_profiles_not_its_host_primitive() {
    // Prim 0 is the dedicated output/host, prim 1 is Profile B, and prim 2 is
    // Profile A. `operation = A + 1` is the compatibility-safe wire encoding
    // for an explicit source profile.
    let mut loft = loft_sweep(0, 1);
    loft.operation = 3;
    loft.slot_entry.as_mut().unwrap().origin = [1.0, 2.0, 3.0, 0.0];
    loft.fence_entries[0].origin = [7.0, 8.0, 9.0, 0.0];

    let source_solidify = RawModifier {
        modifier_type: MOD_SOLIDIFY,
        source_idx: 2,
        blend: 0.125,
        ..Default::default()
    };
    let chain = compile_chain(3, &[loft, source_solidify]);
    let evals: std::collections::HashSet<i32> = chain
        .instructions
        .iter()
        .filter(|ins| ins.op_type == OP_EVAL_PRIM)
        .map(|ins| ins.idx)
        .collect();
    assert_eq!(
        evals,
        std::collections::HashSet::from([1, 2]),
        "the loft must evaluate Profile A and Profile B, never its copied host fallback",
    );
    assert_eq!(
        chain
            .instructions
            .iter()
            .filter(|ins| ins.op_type == OP_SOLIDIFY)
            .count(),
        1,
        "the explicit Profile A reference must evaluate its complete modifier subtree",
    );

    let loft_ins = chain
        .instructions
        .iter()
        .find(|ins| ins.op_type == OP_LOFT)
        .expect("dedicated loft instruction");
    assert_ne!(
        loft_ins.idx, loft_ins.pad0,
        "A and B retain independent local-axis slots",
    );
    assert_eq!(
        chain.mirror_slots[loft_ins.idx as usize].origin,
        [1.0, 2.0, 3.0, 0.0],
    );
    assert_eq!(
        chain.mirror_slots[loft_ins.pad0 as usize].origin,
        [7.0, 8.0, 9.0, 0.0],
    );
}

#[test]
fn path_sweep_scope_table_marks_one_home_before_its_nodes() {
    // Bounds reverse-walk this exact grouping: buffer the node run, then use
    // the distinct HOME entry to snapshot/reset the child radius. A home and
    // ordinary node 2 may have identical overloaded flags, so the compiler's
    // explicit kind marker is the only sound delimiter.
    let chain = compile_chain(1, &[path_sweep(0, 3)]);
    let kinds: Vec<ScopeKind> = chain.scopes.iter().map(|s| s.kind).collect();
    assert_eq!(
        kinds,
        vec![
            ScopeKind::PathSweepHome,
            ScopeKind::PathSweep,
            ScopeKind::PathSweep,
            ScopeKind::PathSweep,
        ]
    );
}

// --- VM register-peak + point-stack simulation ---
//
// The tape is a REGISTER machine now: each value-producing op writes `dst`, and
// a register is "live" from the instruction that writes it until the LAST
// instruction that reads it as `src_a`/`src_b`. The peak count of simultaneously
// live registers is what the VM register file must hold — the Strahler number of
// the boolean tree, which the Sethi-Ullman compiler bounds. The old "stack
// depth == boolean nesting" coupling (and its GPU overflow at depth 9) is gone:
// a linear chain of ANY depth peaks at 2 registers.
fn peak_register_and_point(chain: &eas3l_compile::ir::ChainIR) -> (i32, i32) {
    let ins = &chain.instructions;
    let is_value = |op: i32| op == OP_EVAL_PRIM || op == OP_BOOLEAN || op == OP_HARD_BOOLEAN;

    // Last-read index per register: a register is freed after the last op that
    // reads it (as src_a/src_b). EVAL_PRIM has no src reads; combines read both.
    let mut last_read: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
    for (i, op) in ins.iter().enumerate() {
        if op.op_type == OP_BOOLEAN || op.op_type == OP_HARD_BOOLEAN {
            last_read.insert(op.src_a, i);
            last_read.insert(op.src_b, i);
        }
    }

    // Sweep: a register goes live at its writing dst, dies after its last read
    // (or at its own write if never read — the chain root). Track the live set.
    let mut live: std::collections::HashSet<i32> = std::collections::HashSet::new();
    let mut reg_peak = 0i32;
    let (mut pt, mut pt_peak) = (1i32, 1i32);
    for (i, op) in ins.iter().enumerate() {
        match op.op_type {
            x if is_value(x) => {
                live.insert(op.dst);
                reg_peak = reg_peak.max(live.len() as i32);
                // Free any register whose last read is THIS instruction and that
                // is not the just-written dst (a fold reads its operands then
                // writes — operand b dies, dst stays live).
                let dying: Vec<i32> = live
                    .iter()
                    .copied()
                    .filter(|r| *r != op.dst && last_read.get(r) == Some(&i))
                    .collect();
                for r in dying {
                    live.remove(&r);
                }
            }
            x if x == OP_PUSH_POINT || x == OP_BOOL_SCOPE => {
                pt += 1;
                pt_peak = pt_peak.max(pt);
            }
            x if x == OP_POP_POINT => pt -= 1,
            _ => {}
        }
    }
    (reg_peak, pt_peak)
}

fn linear_nested(depth: u32, op: i32) -> (u32, Vec<RawModifier>) {
    let mods = (0..depth - 1)
        .map(|i| boolean(i as i32, (i + 1) as i32, op))
        .collect();
    (depth, mods)
}

/// Proposal E regression: the register-VM file size bounds. A LINEAR nested
/// chain — however deep — peaks at 2 live registers (the Sethi-Ullman target-
/// first schedule), and NOTHING reaches the 16-register file size. This is the
/// repurposed `report_gpu_stack_overflow_threshold`: it used to pin the GPU
/// stack OVERFLOW at nesting depth 9; now it pins the absence of overflow.
#[test]
fn report_register_peak_stays_within_file() {
    const REGS: i32 = eas3l_schema::limits::MAX_EVAL_REGISTERS as i32; // 16
    const POINTS: i32 = eas3l_schema::limits::MAX_POINT_STACK as i32; // 16
    for depth in 2..=14u32 {
        let (n, mods) = linear_nested(depth, U);
        let (reg_peak, pt_peak) = peak_register_and_point(&compile_chain(n, &mods));
        eprintln!("[reg] linear nested depth={depth}: regs={reg_peak} pt={pt_peak}");
        assert!(
            reg_peak <= REGS && pt_peak <= POINTS,
            "depth {depth}: regs {reg_peak} / pt {pt_peak} exceed the VM file ({REGS}/{POINTS})",
        );
        // The headline guarantee: a linear chain is nesting-independent at 2.
        assert_eq!(
            reg_peak, 2,
            "linear nested depth {depth} must peak at 2 registers"
        );
    }

    // A 12-deep linear chain — the case the old stack VM overflowed (>8) — now
    // peaks at 2. The flat 14-prim root-fold also stays tiny.
    let flat: Vec<RawModifier> = (1..14i32).map(|t| boolean(0, t, U)).collect();
    let (fr, fp) = peak_register_and_point(&compile_chain(14, &flat));
    eprintln!("[reg] FLAT 14 prims: regs={fr} pt={fp}");
    assert!(
        fr <= REGS && fp <= POINTS,
        "flat fold must fit the register file"
    );

    // A deep BALANCED tree approaches the Strahler bound ⌈log2 N⌉+1 but stays
    // well under the 16-register file — overflow is impossible for a legal chain.
    let (n, mods) = balanced_tree(8); // 2^8 = 256 leaves → Strahler 9
    let (br, bp) = peak_register_and_point(&compile_chain(n, &mods));
    eprintln!("[reg] BALANCED 2^8 leaves: regs={br} pt={bp}");
    assert!(
        br <= REGS,
        "balanced 256-leaf tree regs {br} must fit the {REGS}-register file"
    );
    assert!(
        br >= 8,
        "a balanced 256-leaf tree should approach the Strahler bound (got {br})"
    );
}

/// Build a perfectly BALANCED boolean tree of `2^levels` leaf prims as a chain
/// of unions through intermediates: prim 0 is the root; each internal node `i`
/// unions its two children. Encoded so `compile_chain`'s source-grouping
/// produces the balanced shape (each node sources exactly one union to its right
/// child, and the left child is reached transitively). The peak register count
/// of the compiled tape is the tree's Strahler number.
fn balanced_tree(levels: u32) -> (u32, Vec<RawModifier>) {
    // Nodes 0..(2^(levels+1)-1) in a complete binary heap layout: node i has
    // children 2i+1 and 2i+2. Each non-leaf node unions BOTH children onto
    // itself (two booleans sourced at i, targeting its children).
    let total = (1u32 << (levels + 1)) - 1;
    let mut mods = Vec::new();
    for i in 0..total {
        let l = 2 * i + 1;
        let r = 2 * i + 2;
        if l < total {
            mods.push(boolean(i as i32, l as i32, U));
        }
        if r < total {
            mods.push(boolean(i as i32, r as i32, U));
        }
    }
    (total, mods)
}

/// A limited BEND's spare lanes survive the whole build: the GPU slot keeps
/// them verbatim, and the derived scope carries the lower limit
/// (`array_smooth`) and the upper limit's bits (`pad5`) for the CPU VM —
/// LOCAL shadow included. The bend still rotates about its frame origin, so
/// the chain box is the unlimited bend's; an unlimited bend's scope keeps
/// both lanes zero, as before limits existed.
#[test]
fn bend_limits_reach_the_scope_table() {
    let bend = |limits: Option<(f32, f32)>| {
        let mut m = scope(0, MOD_BEND);
        let e = m.slot_entry.as_mut().unwrap();
        e.origin = [0.3, -0.2, 0.1, 0.0];
        e.flags = 2;
        e.blend_radius = 0.8;
        if let Some((lo, hi)) = limits {
            e.flip_flags = 1;
            e.origin[3] = lo;
            e._pad5 = hi.to_bits() as i32;
        }
        m
    };
    let limited = compile_chain(1, &[bend(Some((-0.25, 0.75)))]);
    let slot = &limited.mirror_slots[0];
    assert_eq!((slot.flip_flags, slot.origin[3]), (1, -0.25));
    assert_eq!(slot._pad5, 0.75f32.to_bits() as i32);
    let s = &limited.scopes[0];
    assert_eq!(s.kind, ScopeKind::Bend);
    assert_eq!((s.flip_flags, s.array_smooth), (1, -0.25));
    assert_eq!(f32::from_bits(s.pad5 as u32), 0.75);
    let local = limited
        .local_shadow
        .as_ref()
        .and_then(|shadow| shadow.built())
        .expect("a one-sphere chain builds its LOCAL shadow");
    assert_eq!(local.mirror_slots[0]._pad5, slot._pad5);
    assert_eq!(local.mirror_slots[0].origin[3], -0.25);
    assert_eq!(local.scopes[0].pad5, s.pad5);
    assert_eq!(local.scopes[0].array_smooth, -0.25);

    let plain = compile_chain(1, &[bend(None)]);
    let s = &plain.scopes[0];
    assert_eq!((s.flip_flags, s.array_smooth, s.pad5), (0, 0.0, 0));
    assert_eq!(plain.mirror_slots[0]._pad5, 0);
    assert_eq!(
        (plain.bbox_min, plain.bbox_max),
        (limited.bbox_min, limited.bbox_max)
    );
}

fn taper_modifier(amount: f32, axis: i32) -> RawModifier {
    let mut m = scope(0, eas3l_schema::modifiers::MOD_TAPER as i32);
    let entry = m.slot_entry.as_mut().unwrap();
    entry.flags = axis;
    entry.flip_flags = 1; // AUTO_BOUNDS
    entry.blend_radius = amount;
    m
}

#[test]
fn taper_window_resolves_actual_source_prefix_and_nested_scopes() {
    let warp = |kind| {
        let mut modifier = scope(0, kind);
        let entry = modifier.slot_entry.as_mut().unwrap();
        entry.flags = 2;
        entry.blend_radius = 0.7;
        modifier
    };
    let mut array = scope(0, MOD_ARRAY);
    let entry = array.slot_entry.as_mut().unwrap();
    entry.flags = 4;
    entry.axis_x = [0.0, 0.0, 2.0, 0.0];
    let prefixes = [
        vec![],
        vec![array],
        vec![boolean(0, 1, U)],
        vec![warp(MOD_TWIST)],
        vec![warp(MOD_BEND)],
        vec![taper_modifier(-0.5, 0)],
    ];
    for prefix in prefixes {
        let source = compile_chain(2, &prefix);
        for amount in [-1.0, 0.0, 0.5, 0.99] {
            let mut mods = prefix.clone();
            mods.push(taper_modifier(amount, 2));
            let chain = compile_chain(2, &mods);
            assert!(!chain.truncated, "prefix={prefix:?} amount={amount}");
            assert_eq!(
                chain.bounds.quality,
                eas3l_compile::bounds::BoundQuality::ExactRules
            );
            let slot = &chain.mirror_slots[0]; // outermost taper
            assert_eq!(chain.scopes[0].kind, ScopeKind::Taper);
            assert!(slot.origin[3] <= source.bbox_min[2]);
            assert!(f32::from_bits(slot._pad5 as u32) >= source.bbox_max[2]);
            assert!(f32::from_bits(slot.flip_flags as u32) >= 0.6);
            assert_ne!(slot.flip_flags, 1);
            assert!(chain
                .scopes
                .iter()
                .filter(|s| s.kind == ScopeKind::Taper)
                .all(|s| s.flip_flags != 1));
            let local = chain.local_shadow.as_ref().and_then(|s| s.built()).unwrap();
            assert_eq!(local.mirror_slots[0].origin[3], slot.origin[3]);
            assert_eq!(local.mirror_slots[0]._pad5, slot._pad5);
            assert_eq!(local.mirror_slots[0].flip_flags, slot.flip_flags);
        }
    }
}

#[test]
fn taper_occurrences_do_not_share_a_window_across_solid_hull_contexts() {
    let mut taper = taper_modifier(0.5, 2);
    taper.source_idx = 1;
    let chain = compile_chain(
        2,
        &[boolean(0, 1, U), carve(0, 1, S, 0.15), solidify(1), taper],
    );
    assert!(!chain.truncated);
    let slots: Vec<_> = chain
        .instructions
        .iter()
        .filter(|ins| ins.op_type == eas3l_schema::opcodes::OP_TAPER as i32)
        .map(|ins| ins.idx)
        .collect();
    assert_eq!(slots.len(), 2);
    assert_ne!(slots[0], slots[1]);
    for slot in slots {
        assert_ne!(chain.mirror_slots[slot as usize].flip_flags, 1);
    }
}

#[test]
fn taper_bounds_enclose_rotated_reflected_nonuniform_source_in_offset_frame() {
    let (sy, cy) = 0.51f64.sin_cos();
    let (sz, cz) = 0.37f64.sin_cos();
    let basis = [
        [cz * cy, sz * cy, -sy],
        [-sz, cz, 0.0],
        [cz * sy, sz * sy, cy],
    ];
    let mut prim = sphere(1);
    prim.prim_type = eas3l_schema::primitives::PRIM_BOX;
    prim.half_extents = [0.4, 0.8, 1.2];
    let scales = [2.0, 0.5, -1.3];
    for a in 0..3 {
        for k in 0..3 {
            prim.world_matrix[a * 4 + k] = basis[a][k] * scales[a];
        }
    }
    prim.world_matrix[12..15].copy_from_slice(&[0.7, -0.3, 0.2]);
    let (sn, cs) = 1.1f32.sin_cos();
    for axis in 0..3 {
        for amount in [-1.0, 0.0, 0.5, 0.99] {
            let mut modifier = taper_modifier(amount, axis);
            let e = modifier.slot_entry.as_mut().unwrap();
            e.origin = [-0.4, 0.2, -0.1, 0.0];
            e.axis_x = [cs, sn, 0.0, 0.0];
            e.axis_y = [-sn, cs, 0.0, 0.0];
            let raw = RawChainDelta {
                profile_sources: Vec::new(),
                base: ObjectId(1),
                kind: ChainKind::Chain,
                content_hash: 0,
                prims: vec![prim.clone()],
                modifiers: vec![modifier],
                modifier_ranges: vec![(0, 1)],
                scopes: vec![],
                curve_splines: vec![],
                object_names: vec![ObjectId(1)],
                mix: None,
            };
            let chain = eas3l_compile::build_chain(&raw);
            assert!(!chain.truncated);
            let e = chain.mirror_slots[0];
            let axes = [e.axis_x, e.axis_y, e.axis_z];
            let lower = f64::from(e.origin[3]);
            let upper = f64::from(f32::from_bits(e._pad5 as u32));
            for x in 0..7 {
                for y in 0..7 {
                    for z in 0..7 {
                        let indices = [x, y, z];
                        let local: [f64; 3] = std::array::from_fn(|a| {
                            (indices[a] as f64 / 3.0 - 1.0) * f64::from(prim.half_extents[a])
                        });
                        let p: [f64; 3] = std::array::from_fn(|k| {
                            prim.world_matrix[12 + k]
                                + (0..3)
                                    .map(|a| local[a] * prim.world_matrix[a * 4 + k])
                                    .sum::<f64>()
                        });
                        let q: [f64; 3] = std::array::from_fn(|a| {
                            (0..3)
                                .map(|k| (p[k] - f64::from(e.origin[k])) * f64::from(axes[a][k]))
                                .sum()
                        });
                        let t = ((q[axis as usize] - lower) / (upper - lower)).clamp(0.0, 1.0);
                        let scale = 1.0 - f64::from(amount) * t;
                        let out: [f64; 3] = std::array::from_fn(|k| {
                            f64::from(e.origin[k])
                                + (0..3)
                                    .map(|a| {
                                        q[a] * f64::from(axes[a][k])
                                            * if a == axis as usize { 1.0 } else { scale }
                                    })
                                    .sum::<f64>()
                        });
                        for k in 0..3 {
                            assert!(
                                out[k] >= f64::from(chain.bbox_min[k]) - 2e-6
                                    && out[k] <= f64::from(chain.bbox_max[k]) + 2e-6,
                                "axis={axis} amount={amount} point={out:?} bbox={:?}..{:?}",
                                chain.bbox_min,
                                chain.bbox_max
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn taper_auto_bounds_rejects_a_nonorthogonal_manual_frame() {
    let mut taper = taper_modifier(0.5, 2);
    taper.slot_entry.as_mut().unwrap().axis_y = [0.6, 0.8, 0.0, 0.0];
    assert!(compile_chain(1, &[taper]).truncated);
}
