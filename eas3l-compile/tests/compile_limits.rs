//! Fail-loud limit behaviour of the tape compiler:
//! the BOOL_SCOPE backpatch crash at the MAX_INSTRUCTIONS cap (A1),
//! loud truncation via the `truncated` flag (A2), the well-formed truncated
//! prefix — atomic fold emission so a capped tape ends on a completed combine,
//! never a bare cutter EVAL_PRIM as the result register (A3), and the
//! compile-time point-stack depth guard that makes the silent CPU/GPU
//! divergence at scope depth > MAX_POINT_STACK unreachable (A4).

use eas3l_compile::build_scene;
use eas3l_compile::compile::{
    compile_instructions, RawModifier, MAX_INSTRUCTIONS, OP_BOOLEAN, OP_EVAL_PRIM, OP_HARD_BOOLEAN,
    OP_POP_POINT,
};
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};
use eas3l_compile::layout::{InstructionEntry, PrimMirrorEntry};

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const MOD_SOLIDIFY: i32 = eas3l_schema::modifiers::MOD_SOLIDIFY as i32;
const MOD_MIRROR: i32 = eas3l_schema::modifiers::MOD_MIRROR as i32;
const PRIM_SPHERE: u32 = eas3l_schema::primitives::PRIM_SPHERE;
const U: i32 = eas3l_schema::booleans::BOOL_OP_UNION as i32;
const S: i32 = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
const OP_BOOL_SCOPE: i32 = eas3l_schema::opcodes::OP_BOOL_SCOPE as i32;
const OP_PUSH_POINT: i32 = eas3l_schema::opcodes::OP_PUSH_POINT as i32;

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

fn solidify(src: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_SOLIDIFY,
        source_idx: src,
        blend: 0.1,
        ..Default::default()
    }
}

fn mirror(src: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_MIRROR,
        source_idx: src,
        slot_entry: Some(PrimMirrorEntry {
            origin: [0.0, 0.0, 0.0, 0.0],
            axis_x: [1.0, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            flags: 1,
            flip_flags: 0,
            blend_radius: 0.0,
            _pad5: 0,
        }),
        ..Default::default()
    }
}

/// Group modifiers contiguous-by-source (the wire format Python marshals).
fn group(n_prims: i32, mods: &[RawModifier]) -> (Vec<RawModifier>, Vec<(usize, usize)>) {
    let mut grouped: Vec<RawModifier> = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for p in 0..n_prims {
        let start = grouped.len();
        for m in mods.iter().filter(|m| m.source_idx == p) {
            grouped.push(m.clone());
        }
        ranges.push((start, grouped.len() - start));
    }
    (grouped, ranges)
}

fn compile(n_prims: i32, mods: &[RawModifier]) -> (Vec<InstructionEntry>, bool) {
    let (mut grouped, ranges) = group(n_prims, mods);
    let t = compile_instructions(n_prims, &mut grouped, &ranges);
    (t.instructions, t.truncated)
}

/// Shared structural asserts for a tape truncated at the cap: it must be a
/// WELL-FORMED prefix — within the cap, ending on a value-producing combine
/// (the VM's `resultReg` reads the last value op's `dst`), with balanced
/// point pushes/pops in the emitted region.
fn assert_well_formed_truncated_prefix(ins: &[InstructionEntry]) {
    assert!(ins.len() <= MAX_INSTRUCTIONS, "tape exceeds the cap");
    let last = ins.last().expect("truncated tape must not be empty");
    assert!(
        last.op_type == OP_BOOLEAN || last.op_type == OP_HARD_BOOLEAN,
        "a truncated tape must end on a completed combine, got op_type {} \
         (a bare cutter EVAL_PRIM root renders a spatially inconsistent field)",
        last.op_type,
    );
    // The combine's dst is the result register both VM epilogues read; the
    // root fold accumulates in the source register, so dst == src_a.
    assert_eq!(
        last.dst, last.src_a,
        "root combine must accumulate in place"
    );
    let pushes = ins
        .iter()
        .filter(|i| i.op_type == OP_PUSH_POINT || i.op_type == OP_BOOL_SCOPE)
        .count();
    let pops = ins.iter().filter(|i| i.op_type == OP_POP_POINT).count();
    assert_eq!(
        pushes, pops,
        "truncated prefix must balance its point stack"
    );
}

// ---------------------------------------------------------------------------
// A1 — the BOOL_SCOPE backpatch crash. Pre-fix, this exact shape panicked at
// compile.rs:508 in release ("index out of bounds: the len is 512 but the
// index is 512"; debug builds hit the same line as a subtract-with-overflow):
// the tape fills to exactly MAX_INSTRUCTIONS at the moment a subtract-leaf
// fold opens its OP_BOOL_SCOPE bracket, so `pos == instructions.len()` and
// the unguarded `instructions[pos]` backpatch indexed one past the end.
// ---------------------------------------------------------------------------

/// Flat-union count that lands a `[k solidifies] + [FLAT_UNIONS unions]`
/// prefix exactly at the cap-aligned slot the A1/exact-fill scenes need:
/// after the prim eval (1) + 1-or-4 solidifies + `2 × FLAT_UNIONS` union
/// slots, the tape sits within a bracket's width of `MAX_INSTRUCTIONS`.
/// Cap-relative on purpose (the original literals were derived for the old
/// 512 cap: 253 unions) — the scenes track the const, not a literal.
/// (`MAX_INSTRUCTIONS` is even, so `(cap - 6) / 2` is exact.)
const FLAT_UNIONS: i32 = ((MAX_INSTRUCTIONS - 6) / 2) as i32;

/// A scene aligned so a nested leaf-subtract's `EVAL_PRIM` lands the tape at
/// exactly MAX_INSTRUCTIONS before its scope bracket: prim 0 carries 4
/// solidifies (tape len 5 after the prim eval) + FLAT_UNIONS flat unions
/// (2 slots each → len MAX_INSTRUCTIONS - 1), then a union to a prim whose
/// own modifier is a subtract of a leaf — pre-fix that recursion emitted the
/// target's `EVAL_PRIM` at slot MAX_INSTRUCTIONS - 1 (len → MAX_INSTRUCTIONS)
/// and entered the scope emission with `pos == MAX_INSTRUCTIONS`. (The prim
/// count exceeds MAX_PRIMITIVES at the 4096 cap — fine for this PURE compiler
/// unit test; the marshal-level prim cap is enforced loudly at the
/// boundaries, see `over_max_primitives_chain_reports_cap_violation`.)
fn backpatch_panic_scene() -> (i32, Vec<RawModifier>) {
    let mut mods: Vec<RawModifier> = Vec::new();
    for _ in 0..4 {
        mods.push(solidify(0));
    }
    for t in 1..=FLAT_UNIONS {
        mods.push(boolean(0, t, U));
    }
    let nested = FLAT_UNIONS + 1;
    let leaf = FLAT_UNIONS + 2;
    mods.push(boolean(0, nested, U));
    mods.push(boolean(nested, leaf, S));
    (FLAT_UNIONS + 3, mods)
}

#[test]
fn bool_scope_backpatch_at_cap_compiles_cleanly() {
    let (n, mods) = backpatch_panic_scene();
    // Pre-fix: panic. Post-fix: a clean compile that reports truncation and
    // leaves a well-formed prefix.
    let (ins, truncated) = compile(n, &mods);
    assert!(truncated, "an over-cap scene must report truncation");
    assert_well_formed_truncated_prefix(&ins);
}

// ---------------------------------------------------------------------------
// A2 — loud truncation. An over-cap scene must surface `truncated == true`
// from `compile_instructions` AND carry it onto `ChainIR.truncated` through
// `build_scene` (the flag the PyO3 boundary raises `ArmesherError` from),
// instead of silently rendering the truncated field.
// ---------------------------------------------------------------------------

fn sphere(obj: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            f64::from(obj) * 0.5,
            0.0,
            0.0,
            1.0,
        ],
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

/// Flat over-cap fold: prim 0 with `MAX_INSTRUCTIONS / 2` leaf subtracts.
/// Each subtract emits a 4-slot BOOL_SCOPE bracket (scope + eval + pop +
/// combine), so the full tape would need `1 + 2 × MAX_INSTRUCTIONS` slots —
/// always ~2× over the cap, whatever the cap is.
fn over_cap_scene() -> (i32, Vec<RawModifier>) {
    let n_subtracts = (MAX_INSTRUCTIONS / 2) as i32;
    (
        n_subtracts + 1,
        (1..=n_subtracts).map(|t| boolean(0, t, S)).collect(),
    )
}

#[test]
fn over_cap_scene_reports_truncated() {
    let (n, mods) = over_cap_scene();
    let (_ins, truncated) = compile(n, &mods);
    assert!(truncated, "an over-cap scene must report truncation");

    // An in-limit scene must NOT.
    let (ins, truncated) = compile(3, &[boolean(0, 1, U), boolean(0, 2, S)]);
    assert!(!truncated, "an in-limit scene must not report truncation");
    assert!(!ins.is_empty());
}

#[test]
fn over_cap_chain_carries_truncated_through_build_scene() {
    let (n, mods) = over_cap_scene();
    let prims: Vec<RawPrim> = (1..=n as u32).map(sphere).collect();
    let (grouped, ranges) = group(n, &mods);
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
        object_names: (1..=n as u32).map(ObjectId).collect(),
        mix: None,
    };
    let scene = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    });
    let chain = scene.chains.first().expect("one chain");
    assert!(
        chain.truncated,
        "ChainIR must carry the truncation flag for the boundary check"
    );
}

// ---------------------------------------------------------------------------
// A3 — well-formed prefix. Fold emission is atomic at the cap: the compiler
// reserves a fold's worst-case slot count before emitting it, so the capped
// tape ends on a completed combine whose dst is the result register — never
// a half-emitted bracket or a bare cutter EVAL_PRIM (the pre-fix reproduced
// failure: resultReg pointed at cutter prim 128's EVAL_PRIM, a spatially
// inconsistent field).
// ---------------------------------------------------------------------------

#[test]
fn truncated_tape_ends_on_a_completed_combine() {
    let (n, mods) = over_cap_scene();
    let (ins, truncated) = compile(n, &mods);
    assert!(truncated);
    assert_well_formed_truncated_prefix(&ins);

    // Every emitted BOOL_SCOPE bracket must be complete: its skip offset
    // lands on its own combine (`scope + skip` = the combine slot; the VM
    // resumes one past it), inside the tape — no bracket may dangle past the
    // truncated end.
    for (i, e) in ins.iter().enumerate() {
        if e.op_type == OP_BOOL_SCOPE {
            let combine = i + e.idx as usize;
            assert!(
                combine < ins.len(),
                "BOOL_SCOPE at {i} skips past the truncated end"
            );
            assert_eq!(ins[combine].op_type, OP_HARD_BOOLEAN);
        }
    }
    // The prefix is the longest whole number of 4-slot folds after the root
    // eval (1 + 127×4 = 509 at the old 512 cap; 1 + 1023×4 = 4093 at 4096).
    assert_eq!(ins.len(), 1 + ((MAX_INSTRUCTIONS - 1) / 4) * 4);
    assert_eq!(ins[0].op_type, OP_EVAL_PRIM);
}

/// Legal-scene boundary: the A3 reservation must be EXACT at the cap — a
/// scene whose emission fills all MAX_INSTRUCTIONS slots THROUGH a closing
/// bracket is legal and must compile un-truncated (pixel-identity: the
/// fail-loud refactor may not refuse any previously-renderable scene), while
/// one fold more must refuse BEFORE the bracket opens.
#[test]
fn legal_scene_exact_filling_the_cap_through_a_bracket_is_not_refused() {
    // 1 eval + 1 solidify + FLAT_UNIONS flat unions (2 slots each) =
    // MAX_INSTRUCTIONS - 4, then the leaf subtract's 4-slot bracket lands the
    // closing combine at slot MAX_INSTRUCTIONS - 1 — exactly MAX_INSTRUCTIONS
    // used, zero to spare.
    let mut mods: Vec<RawModifier> = vec![solidify(0)];
    for t in 1..=FLAT_UNIONS {
        mods.push(boolean(0, t, U));
    }
    mods.push(boolean(0, FLAT_UNIONS + 1, S));
    let (ins, truncated) = compile(FLAT_UNIONS + 2, &mods);
    assert!(!truncated, "an exact-fill legal scene must not be refused");
    assert_eq!(ins.len(), MAX_INSTRUCTIONS);
    assert_eq!(ins[MAX_INSTRUCTIONS - 4].op_type, OP_BOOL_SCOPE);
    assert_eq!(
        ins[MAX_INSTRUCTIONS - 4].idx,
        3,
        "skip must land on the bracket's combine"
    );
    assert_eq!(ins[MAX_INSTRUCTIONS - 1].op_type, OP_HARD_BOOLEAN);

    // One more union (MAX_INSTRUCTIONS - 2 slots before the bracket) leaves
    // only 2 free — the 4-slot bracket is refused atomically, ending on the
    // completed union.
    let mut mods: Vec<RawModifier> = vec![solidify(0)];
    for t in 1..=FLAT_UNIONS + 1 {
        mods.push(boolean(0, t, U));
    }
    mods.push(boolean(0, FLAT_UNIONS + 2, S));
    let (ins, truncated) = compile(FLAT_UNIONS + 3, &mods);
    assert!(truncated);
    assert_eq!(ins.len(), MAX_INSTRUCTIONS - 2);
    assert_well_formed_truncated_prefix(&ins);
    assert!(
        ins.iter().all(|i| i.op_type != OP_BOOL_SCOPE),
        "the refused bracket must not open"
    );
}

// ---------------------------------------------------------------------------
// A4 — the point-stack depth guard. Scope nesting deeper than MAX_POINT_STACK
// used to compile fine and silently DIVERGE the VMs at runtime (CPU saturates
// the push to a no-op, GPU clobbers its top slot). The compiler now tracks
// the depth its pushes will reach and panics AT COMPILE TIME, same loud
// doctrine as the register-file overflow assert.
// ---------------------------------------------------------------------------

#[test]
fn scope_nesting_at_the_point_stack_cap_compiles() {
    // 15 mirror scopes on one prim push to depth 16 == MAX_POINT_STACK: the
    // deepest legal nest. Must compile cleanly.
    let mods: Vec<RawModifier> = (0..15).map(|_| mirror(0)).collect();
    let (ins, truncated) = compile(1, &mods);
    assert!(!truncated);
    // 15 × (PUSH + MIRROR) + EVAL + 15 × POP.
    assert_eq!(ins.len(), 15 * 2 + 1 + 15);
}

#[test]
#[should_panic(expected = "point-stack overflow")]
fn scope_nesting_past_the_point_stack_cap_panics_at_compile() {
    // The 16th nested scope would push to depth 17 > MAX_POINT_STACK — the
    // depth where the CPU and GPU VMs silently diverge. Must refuse loudly.
    let mods: Vec<RawModifier> = (0..16).map(|_| mirror(0)).collect();
    let _ = compile(1, &mods);
}

// ---------------------------------------------------------------------------
// Cap economics — a reported scene shape: ~140 duplicated
// objects all subtract-booleaned into ONE base object. Each leaf subtract is a
// 4-slot BOOL_SCOPE bracket, so the tape needs 1 + 140×4 = 561 slots — which
// overflowed the old 512 cap and raised the fail-loud truncation error for a
// perfectly LEGAL scene. With MAX_INSTRUCTIONS = 4096 (next power of two above
// the worst-case legal bound, see limits.rs) this compiles with >3.5 kslots of
// headroom.
// ---------------------------------------------------------------------------

#[test]
fn owner_scene_140_subtracts_into_one_base_compiles_untruncated() {
    let n_cutters = 140;
    let mods: Vec<RawModifier> = (1..=n_cutters).map(|t| boolean(0, t, S)).collect();
    let (ins, truncated) = compile(n_cutters + 1, &mods);
    assert!(
        !truncated,
        "the owner's 140-cutter chain must compile inside MAX_INSTRUCTIONS ({MAX_INSTRUCTIONS})"
    );
    assert_eq!(ins.len(), 1 + (n_cutters as usize) * 4);
    assert!(
        ins.len() <= MAX_INSTRUCTIONS / 4,
        "the owner scene shape should sit WELL under the cap, not at its edge"
    );
}

// ---------------------------------------------------------------------------
// Per-chain cap fail-loud (the same doctrine as tape truncation): a chain
// whose element counts exceed MAX_PRIMITIVES / MAX_MODIFIERS / MAX_MIRRORS
// must surface a loud violation through `ChainIR::cap_violation` — the hook
// the PyO3 boundaries raise `ArmesherError` from — never a silent slice (the
// dense prim_meta SSBO stride is MAX_PRIMITIVES × 48 B per chain slot, so an
// over-cap chain would silently clamp its prim metadata otherwise).
// ---------------------------------------------------------------------------

fn build_one_chain(n: i32, mods: Vec<RawModifier>) -> eas3l_compile::ChainIR {
    let prims: Vec<RawPrim> = (1..=n as u32).map(sphere).collect();
    let (grouped, ranges) = group(n, &mods);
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
        object_names: (1..=n as u32).map(ObjectId).collect(),
        mix: None,
    };
    let scene = build_scene(&SceneDelta {
        dirty: vec![chain],
        removed: Vec::new(),
        full_resync: true,
    });
    scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .expect("one chain")
}

#[test]
fn over_max_primitives_chain_reports_cap_violation() {
    use eas3l_schema::limits::MAX_PRIMITIVES;
    // MAX_PRIMITIVES + 44 prims unioned into one base: the tape fits easily
    // (1 + 2×(n-1) slots ≪ MAX_INSTRUCTIONS) so this is NOT a truncation —
    // it must trip the prim cap specifically.
    let n = (MAX_PRIMITIVES + 44) as i32;
    let mods: Vec<RawModifier> = (1..n).map(|t| boolean(0, t, U)).collect();
    let chain = build_one_chain(n, mods);
    assert!(!chain.truncated, "tape fits — must not be a truncation");
    let msg = chain
        .cap_violation()
        .expect("an over-MAX_PRIMITIVES chain must report a cap violation");
    assert!(msg.contains("MAX_PRIMITIVES"), "must name the cap: {msg}");
    assert!(
        msg.contains("base object id 1"),
        "must name the base: {msg}"
    );

    // An in-limit chain reports nothing.
    let chain = build_one_chain(3, vec![boolean(0, 1, U), boolean(0, 2, S)]);
    assert_eq!(chain.cap_violation(), None);
}

#[test]
fn over_max_modifiers_chain_reports_cap_violation() {
    use eas3l_schema::limits::MAX_MODIFIERS;
    // 2 prims, MAX_MODIFIERS + 1 booleans all targeting the same leaf cutter
    // (constructible in the UI — a single object's modifier stack is
    // unbounded, every modifier picking the same target object). Cap-relative
    // at ANY value: with MAX_MODIFIERS == MAX_INSTRUCTIONS the tape also
    // truncates (each leaf fold costs ≥2 slots), but `cap_violation` checks
    // the raw modifier COUNT independently of the truncation flag, so the
    // violation must still name MAX_MODIFIERS. Emission stops at the fold
    // reservation, so the over-cap compile stays fast.
    let n_mods = MAX_MODIFIERS + 1;
    let mods: Vec<RawModifier> = (0..n_mods).map(|_| boolean(0, 1, U)).collect();
    let chain = build_one_chain(2, mods);
    let msg = chain
        .cap_violation()
        .expect("an over-MAX_MODIFIERS chain must report a cap violation");
    assert!(msg.contains("MAX_MODIFIERS"), "must name the cap: {msg}");
}

// ---------------------------------------------------------------------------
// SR-4 — register exhaustion is a TRUNCATION, not a panic.
//
// `RegFile::alloc` asserted that a chain can never need more than
// MAX_EVAL_REGISTERS live registers, on the strength of the Sethi-Ullman
// bound. That bound does not hold: the reordering is applied only to the FIRST
// fold of each object (`acc == None` in `emit_fold`), and every later fold
// calls `emit_combine`, which emits the target subtree while the accumulator
// stays live. A heavy target in a non-first boolean therefore costs one live
// register per nesting level rather than the Strahler number, and a legal
// chain reaches sixteen levels without difficulty.
//
// The assert was a hard panic that crossed the FFI as a pyo3 PanicException.
// Register exhaustion means what `truncated` already means — the emitted tape
// computes a different field than the scene describes — so it routes there and
// the caller fails loud in the ordinary way.
// ---------------------------------------------------------------------------

/// Object 0 folds a leaf FIRST (so the Sethi-Ullman reorder is spent), then a
/// second boolean whose target is a `depth`-deep chain of booleans. Each level
/// of that chain is emitted with the outer accumulator still live.
fn deep_non_first_target(depth: i32) -> (i32, Vec<RawModifier>) {
    // Every level needs TWO modifiers, not one. A single-boolean object hits
    // the `acc == None` arm, where a heavy target takes the Sethi-Ullman
    // TARGET-FIRST path and costs nothing extra — that reordering is exactly
    // what keeps the peak at the Strahler number. The pile-up needs a SECOND
    // fold: a cheap leaf first (so the reorder is spent and the accumulator is
    // live), then a heavy target through `emit_combine`.
    //
    // Level k owns prim 2k and folds prim 2k+1 (its leaf) then prim 2k+2 (the
    // next level).
    let n_prims = 2 * depth + 2;
    let mut mods = Vec::new();
    for k in 0..depth {
        let obj = 2 * k;
        mods.push(boolean(obj, obj + 1, U)); // cheap leaf — acc becomes live
        mods.push(boolean(obj, obj + 2, U)); // heavy target — emit_combine
    }
    (n_prims, mods)
}

/// The growth law, measured: one extra live register per nesting level.
///
/// This is the whole of SR-4 in one assertion. If Sethi-Ullman bounded the
/// peak at the Strahler number — which the assert that used to live in
/// `RegFile::alloc` claimed — this would be flat.
#[test]
fn each_nesting_level_costs_one_more_live_register() {
    let mut seen = Vec::new();
    for depth in [1, 2, 4, 8, 12] {
        let (n_prims, mods) = deep_non_first_target(depth);
        let (mut grouped, ranges) = group(n_prims, &mods);
        let tape = compile_instructions(n_prims, &mut grouped, &ranges);
        assert!(!tape.truncated, "depth {depth} should still fit");
        seen.push((depth, tape.reg_peak));
    }
    for (depth, peak) in &seen {
        assert_eq!(
            *peak,
            (*depth as u32) + 1,
            "register peak did not track nesting depth: {seen:?}"
        );
    }
}

#[test]
fn a_deep_non_first_boolean_target_truncates_instead_of_panicking() {
    // reg_peak is depth+1, so 20 levels needs 21 of the 16 available.
    // That is ~42 primitives — a legal chain, and not an exotic one.
    let (n_prims, mods) = deep_non_first_target(20);
    let (ins, truncated) = compile(n_prims, &mods);

    assert!(
        truncated,
        "a chain that outruns the register file must report truncation so the \
         caller can fail loud — it used to panic through the FFI instead"
    );
    // It must truncate on REGISTERS, not on the instruction cap — otherwise
    // this case would pass for the wrong reason and prove nothing about SR-4.
    // Measured: this fixture emits ~46 instructions before it runs out of
    // registers, against a 512 cap.
    assert!(
        ins.len() < MAX_INSTRUCTIONS,
        "this fixture hit the {MAX_INSTRUCTIONS}-instruction cap ({} emitted), \
         so the truncation says nothing about the register file",
        ins.len()
    );
    // Whatever came out must still be inside both VMs' register files: nothing
    // renders a truncated tape, but nothing may read out of bounds either.
    for i in &ins {
        for slot in [i.dst, i.src_a, i.src_b] {
            assert!(
                slot < eas3l_compile::compile::MAX_EVAL_REGISTERS as i32,
                "a truncated tape addresses register {slot}, past the \
                 {}-slot file",
                eas3l_compile::compile::MAX_EVAL_REGISTERS
            );
        }
    }
}

#[test]
fn a_shallow_chain_of_the_same_shape_still_compiles_clean() {
    // The guard must not fire on ordinary work: same construction, a depth no
    // real chain would blink at.
    let (n_prims, mods) = deep_non_first_target(4);
    let (ins, truncated) = compile(n_prims, &mods);
    assert!(
        !truncated,
        "a four-deep nested target needs 5 registers and must compile"
    );
    assert!(!ins.is_empty());
}

#[test]
fn the_register_peak_is_reported_for_a_clean_compile() {
    // `reg_peak` sizes the C3 register ladder; a chain that fits must still
    // report an honest demand rather than the clamped ceiling.
    let (n_prims, mods) = deep_non_first_target(4);
    let (mut grouped, ranges) = group(n_prims, &mods);
    let tape = compile_instructions(n_prims, &mut grouped, &ranges);
    assert!(!tape.truncated);
    assert!(
        tape.reg_peak >= 1
            && (tape.reg_peak as usize) <= eas3l_compile::compile::MAX_EVAL_REGISTERS,
        "reg_peak {} is outside the register file",
        tape.reg_peak
    );
}

// Exact-fill regression: the compiler loop guard used to bypass a fold's
// reservation when the previous fold filled the tape exactly, losing the next
// live fold without setting `truncated`. Every scene below stays inside the
// public primitive/modifier/mirror caps.
fn repeated_mirrored_target(refs: usize) -> Vec<RawModifier> {
    let mut mods: Vec<_> = (0..refs).map(|_| boolean(0, 1, U)).collect();
    mods.push(mirror(1));
    mods
}

#[test]
fn caps_legal_repeated_target_reports_exact_fill_truncation() {
    // Two actual primitives: 1 + 819*5 fills 4096 slots exactly; a
    // further live fold must fail loud even before its reservation runs.
    let refs = (MAX_INSTRUCTIONS - 1) / 5;
    assert_eq!(1 + refs * 5, MAX_INSTRUCTIONS);
    let mods = repeated_mirrored_target(refs + 1);
    assert!(mods.len() < eas3l_schema::limits::MAX_MODIFIERS);
    let c = build_one_chain(2, mods);
    assert_eq!(c.cap_violation(), None);
    assert_eq!(c.instructions.len(), MAX_INSTRUCTIONS);
    assert!(
        c.truncated,
        "an omitted live fold must fail at the boundary"
    );
    assert_well_formed_truncated_prefix(&c.instructions);
}

#[test]
fn complete_exact_fill_and_trailing_noops_keep_the_same_tape() {
    let refs = (MAX_INSTRUCTIONS - 1) / 5;
    let complete = repeated_mirrored_target(refs);
    let (expected, truncated) = compile(2, &complete);
    assert_eq!(expected.len(), MAX_INSTRUCTIONS);
    assert!(!truncated);
    for tails in [1, 3] {
        let mut mods = complete.clone();
        mods.extend((0..tails).map(|_| boolean(0, -1, U)));
        let (actual, truncated) = compile(2, &mods);
        assert!(!truncated, "trailing no-ops need no instructions");
        assert_eq!(actual, expected);
        // The no-op must not conceal actual required work after it either.
        mods.push(boolean(0, 1, U));
        let (actual, truncated) = compile(2, &mods);
        assert!(truncated);
        assert_eq!(actual, expected);
    }
}

#[test]
fn exact_fill_scope_closure_and_later_segment_work_are_not_omitted() {
    let refs = (MAX_INSTRUCTIONS - 4) / 2;
    let mut before_pop: Vec<_> = (0..refs).map(|_| boolean(0, 1, U)).collect();
    before_pop.push(mirror(0));
    let (expected, truncated) = compile(2, &before_pop);
    assert_eq!(expected.len(), MAX_INSTRUCTIONS);
    assert!(!truncated, "final POP_POINT may exactly fill the tape");
    assert_eq!(expected.last().unwrap().op_type, OP_POP_POINT);
    // One extra solidify consumes the slot needed to close the root scope.
    before_pop.insert(0, solidify(0));
    let (actual, truncated) = compile(2, &before_pop);
    assert_eq!(actual.len(), MAX_INSTRUCTIONS);
    assert!(truncated, "an omitted required scope pop must fail loud");

    let mut after_pop = vec![mirror(0)];
    after_pop.extend((0..refs).map(|_| boolean(0, 1, U)));
    let (expected, truncated) = compile(2, &after_pop);
    assert_eq!(expected.len(), MAX_INSTRUCTIONS);
    assert!(!truncated);
    after_pop.push(boolean(0, -1, U));
    let (actual, truncated) = compile(2, &after_pop);
    assert!(!truncated);
    assert_eq!(actual, expected);
    after_pop.push(boolean(0, 1, U));
    let (actual, truncated) = compile(2, &after_pop);
    assert!(
        truncated,
        "later segment work must not disappear at exact fill"
    );
    assert_eq!(actual, expected);
}

#[test]
fn complete_exact_fill_carve_keeps_hull_elided_folds_and_noops_out_of_tape() {
    // Three source solidifies + base eval + the target's bare eval +
    // 818 mirrored-target unions + CARVE = 4096. A carve emits its
    // target's solid hull, so trailing SOLIDIFY / Difference are elided.
    let refs = (MAX_INSTRUCTIONS - 6) / 5;
    let mut carve = boolean(0, 1, U);
    carve.material_blend = -1.0;
    let mut mods: Vec<_> = (0..3).map(|_| solidify(0)).collect();
    mods.push(carve);
    mods.extend((0..refs).map(|_| boolean(1, 2, U)));
    mods.push(mirror(2));
    let (expected, truncated) = compile(3, &mods);
    assert!(!truncated);
    assert_eq!(expected.len(), MAX_INSTRUCTIONS);
    mods.extend([solidify(1), boolean(1, 2, S), boolean(1, -1, U)]);
    let (actual, truncated) = compile(3, &mods);
    assert!(
        !truncated,
        "hull-elided folds and no-ops must not consume slots"
    );
    assert_eq!(actual, expected);
}

// Connected-expression capacity research. These diagnostics exercise the real
// compiler above today's public cap without changing that cap or any runtime
// layout. Run with `--nocapture` to collect machine-readable CAPACITY rows.
// They deliberately do not assert that a larger compiled tape is GPU-ready.
mod expression_capacity {
    use super::*;
    use eas3l_compile::compile::CompiledTape;
    use eas3l_schema::limits::{MAX_EVAL_REGISTERS, MAX_POINT_STACK, MAX_PRIMITIVES};
    use serde_json::json;

    fn tape(n: i32, mods: &[RawModifier]) -> CompiledTape {
        let (mut mods, ranges) = eas3l_compile::compile::modifier_ranges(mods, n as usize);
        compile_instructions(n, &mut mods, &ranges)
    }

    fn report_tape(kind: &str, n: i32, mods: &[RawModifier], t: &CompiledTape) {
        // The CPU-only compiler accepts research counts; public admission is
        // checked separately below. Truncated output must still address only
        // valid scratch slots, and complete output must reach every leaf.
        for ins in &t.instructions {
            for reg in [ins.dst, ins.src_a, ins.src_b] {
                assert!(reg < MAX_EVAL_REGISTERS as i32);
            }
            if ins.op_type == OP_EVAL_PRIM {
                assert!((0..n).contains(&ins.idx));
            }
        }
        assert!(t.instructions.len() <= MAX_INSTRUCTIONS);
        assert!(t.pt_peak as usize <= MAX_POINT_STACK);
        if !t.truncated {
            let mut reached = vec![false; n as usize];
            for ins in &t.instructions {
                if ins.op_type == OP_EVAL_PRIM {
                    reached[ins.idx as usize] = true;
                }
            }
            assert!(reached.into_iter().all(|v| v));
        }
        println!(
            "CAPACITY {}",
            json!({"kind": kind, "primitives": n, "modifiers": mods.len(),
                "instructions": t.instructions.len(), "mirror_slots": t.mirrors.len(),
                "register_peak": t.reg_peak, "point_peak": t.pt_peak,
                "truncated": t.truncated, "public_primitive_cap": MAX_PRIMITIVES,
                "gpu_validated": false})
        );
    }

    #[test]
    fn flat_union_and_subtract_256_512_1024_preserve_every_leaf() {
        for n in [256, 512, 1024] {
            for (kind, op, slots) in [("flat_union", U, 2), ("flat_subtract", S, 4)] {
                let mods: Vec<_> = (1..n).map(|i| boolean(0, i, op)).collect();
                let t = tape(n, &mods);
                assert!(!t.truncated, "{kind} {n}");
                assert_eq!(t.instructions.len(), 1 + slots * (n as usize - 1));
                assert_eq!(t.reg_peak, 2);
                assert_eq!(t.pt_peak, if op == S { 2 } else { 1 });
                report_tape(kind, n, &mods, &t);
            }
        }
    }

    #[test]
    fn nested_and_balanced_research_counts_have_bounded_vm_scratch() {
        // Make the research harness's CPU stack explicit. This proves VM
        // scratch bounds, NOT that 1024 recursive nodes fit every Blender /
        // rayon caller's native stack. That is a separate rollout gate.
        std::thread::Builder::new()
            .name("capacity-research-32mib-stack".into())
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                for n in [256, 512, 1024] {
                    let mods: Vec<_> = (0..n - 1).map(|i| boolean(i, i + 1, U)).collect();
                    let t = tape(n, &mods);
                    assert!(!t.truncated);
                    assert_eq!(t.instructions.len(), 2 * n as usize - 1);
                    assert_eq!((t.reg_peak, t.pt_peak), (2, 1));
                    report_tape("linear_nested_union_32mib_cpu_stack", n, &mods, &t);
                }
                // A complete binary heap has 2^k-1 actual primitive nodes,
                // including internal nodes, rather than 2^k leaf primitives.
                for levels in [8, 9, 10] {
                    let n = (1 << levels) - 1;
                    let mut mods = Vec::new();
                    for i in 0..n {
                        for child in [2 * i + 1, 2 * i + 2] {
                            if child < n {
                                mods.push(boolean(i, child, U));
                            }
                        }
                    }
                    let t = tape(n, &mods);
                    assert!(!t.truncated);
                    assert_eq!(t.instructions.len(), 2 * n as usize - 1);
                    assert_eq!(t.reg_peak, levels);
                    assert_eq!(t.pt_peak, 1);
                    report_tape("balanced_union_actual_nodes", n, &mods, &t);
                }
            })
            .expect("start explicit-stack compiler audit")
            .join()
            .expect("compiler audit must not panic");
    }

    #[test]
    fn mirrors_make_1024_members_hit_the_unchanged_tape_wall() {
        for n in [256, 512, 1024] {
            let mut mods: Vec<_> = (1..n).map(|i| boolean(0, i, U)).collect();
            // Each leaf target carries one actual mirror scope. Independent
            // leaf scopes do not add to each other's point-stack depth.
            mods.extend((1..n).map(mirror));
            let t = tape(n, &mods);
            assert_eq!(t.truncated, n == 1024);
            assert_eq!(t.pt_peak, 2);
            if !t.truncated {
                assert_eq!(t.instructions.len(), 1 + 5 * (n as usize - 1));
                assert_eq!(t.mirrors.len(), n as usize - 1);
            }
            report_tape("flat_union_mirrored_targets", n, &mods, &t);
        }
    }

    #[test]
    fn register_and_point_limits_are_independent_of_primitive_admission() {
        for depth in [15, 16] {
            let (allocated_n, mods) = deep_non_first_target(depth);
            // The legacy helper reserves one unused trailing primitive.
            // Omit it here so the reachability assertion remains meaningful.
            let n = allocated_n - 1;
            let t = tape(n, &mods);
            assert!(n < MAX_PRIMITIVES as i32);
            assert_eq!(t.truncated, depth == 16);
            assert_eq!(t.reg_peak, MAX_EVAL_REGISTERS as u32);
            assert!(t.instructions.len() < MAX_INSTRUCTIONS);
            report_tape("non_first_target_nesting", n, &mods, &t);
        }
        let mods: Vec<_> = (1..MAX_POINT_STACK).map(|_| mirror(0)).collect();
        let t = tape(1, &mods);
        assert!(!t.truncated);
        assert_eq!(t.pt_peak as usize, MAX_POINT_STACK);
        report_tape("deepest_mirror_nest", 1, &mods, &t);
        let too_deep: Vec<_> = (0..MAX_POINT_STACK).map(|_| mirror(0)).collect();
        assert!(std::panic::catch_unwind(|| tape(1, &too_deep)).is_err());
    }

    #[test]
    fn lattice_payload_slots_have_an_independent_scene_admission_bound() {
        // A real maximum-resolution 8x8x8 cage uses one head plus 128
        // four-point payload slots. Scope slots are no longer generally
        // bounded by modifier COUNT: 32 such cages need 4128 slots.
        for n in [31, 32] {
            let mut mods: Vec<_> = (1..n).map(|i| boolean(0, i, U)).collect();
            for src in 0..n {
                let mut head = mirror(src).slot_entry.unwrap();
                head.flags = 8 | (8 << 8) | (8 << 16);
                head.blend_radius = 0.1;
                mods.push(RawModifier {
                    modifier_type: eas3l_schema::modifiers::MOD_LATTICE as i32,
                    source_idx: src,
                    target_idx: -1,
                    slot_entry: Some(head),
                    fence_entries: vec![PrimMirrorEntry::default(); 128],
                    ..Default::default()
                });
            }
            let c = build_one_chain(n, mods);
            assert!(!c.truncated);
            assert!(c.prims.len() < MAX_PRIMITIVES);
            assert!(c.modifiers.len() < eas3l_schema::limits::MAX_MODIFIERS);
            assert_eq!(c.mirror_slots.len(), n as usize * 129);
            if n == 31 {
                assert_eq!(c.cap_violation(), None);
            } else {
                assert!(c.cap_violation().unwrap().contains("MAX_MIRRORS"));
            }
            println!(
                "CAPACITY {}",
                json!({"kind": "lattice_payload_admission",
                "primitives": n, "modifiers": c.modifiers.len(),
                "mirror_slots": c.mirror_slots.len(), "instructions": c.instructions.len(),
                "register_peak": c.reg_peak, "point_peak": c.pt_peak,
                "truncated": c.truncated, "cap_violation": c.cap_violation(),
                "gpu_validated": false})
            );
        }
    }

    fn raw_chain(base: u32, n: i32) -> RawChainDelta {
        let mods: Vec<_> = (1..n).map(|i| boolean(0, i, U)).collect();
        let (modifiers, modifier_ranges) = group(n, &mods);
        let prims: Vec<_> = (0..n as u32)
            .map(|i| {
                let mut p = sphere(base + i);
                // Distinct actual material values must survive past primitive
                // 255 in IR; silently sharing/clamping rows is not a rollout.
                p.material_color = [i as f32 / n as f32, 0.25, 0.75];
                p
            })
            .collect();
        RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(base),
            kind: ChainKind::Chain,
            content_hash: 0,
            object_names: prims.iter().map(|p| p.obj).collect(),
            prims,
            modifiers,
            modifier_ranges,
            scopes: Vec::new(),
            curve_splines: Vec::new(),
            mix: None,
        }
    }

    #[test]
    fn many_short_chains_and_one_large_chain_have_different_admission() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let short = pool.install(|| {
            build_scene(&SceneDelta {
                dirty: (0..256).map(|i| raw_chain(1 + 4 * i, 4)).collect(),
                removed: Vec::new(),
                full_resync: true,
            })
        });
        assert_eq!(short.chains.len(), 256);
        assert_eq!(
            short.chains.iter().map(|c| c.prims.len()).sum::<usize>(),
            1024
        );
        assert!(short
            .chains
            .iter()
            .all(|c| !c.truncated && c.cap_violation().is_none()));
        for n in [256, 257, 512, 1024] {
            let raw = raw_chain(1, n);
            let c = eas3l_compile::build_chain(&raw);
            assert!(!c.truncated);
            assert_eq!(c.prims.len(), n as usize);
            assert_eq!(c.cap_violation().is_some(), n > MAX_PRIMITIVES as i32);
            for (actual, source) in c.prims.iter().zip(&raw.prims) {
                assert_eq!(actual.material_color, source.material_color);
            }
            println!(
                "CAPACITY {}",
                json!({"kind": "public_chain_admission",
                "primitives": n, "truncated": c.truncated,
                "cap_violation": c.cap_violation(), "gpu_validated": false})
            );
        }
        println!(
            "CAPACITY {}",
            json!({"kind": "many_short_chains",
            "chains": 256, "primitives": 1024, "per_chain_admission": true,
            "gpu_validated": false})
        );
    }

    // Test-only range prototype for the proposed flattened metadata/material/
    // refinement tables. This is executable design evidence, not a new native
    // API. All arithmetic precedes mutation; one invalid range rejects the
    // whole candidate before any CPU/GPU publication.
    fn checked_bytes(
        start: u64,
        count: u64,
        stride: u64,
        binding_bytes: u64,
    ) -> Option<std::ops::Range<u64>> {
        let end = start.checked_add(count)?;
        if end > u64::from(u32::MAX) || stride == 0 {
            return None;
        }
        let bytes = start.checked_mul(stride)?..end.checked_mul(stride)?;
        (bytes.end <= binding_bytes).then_some(bytes)
    }

    #[test]
    fn proposed_ranges_refuse_overflow_and_neighbor_reads_before_publication() {
        for stride in [
            16,
            32,
            std::mem::size_of::<eas3l_wgsl::abi::PrimMetaEntry>() as u64,
        ] {
            let mut cursor = 0;
            let mut previous_end = 0;
            for count in [0, 1, 4, 256, 512, 1024, 0, 3] {
                let r = checked_bytes(cursor, count, stride, 128 * 1024 * 1024).unwrap();
                assert_eq!(r.start, previous_end);
                assert_eq!(r.end - r.start, count * stride);
                // Every member resolves into its OWN half-open range, and
                // count resolves exactly to the next range's first byte.
                for member in 0..count {
                    assert!(r.contains(&((cursor + member) * stride)));
                }
                assert!(!r.contains(&((cursor + count) * stride)));
                cursor += count;
                previous_end = r.end;
            }
            assert_eq!(
                checked_bytes(10, 2, stride, 12 * stride),
                Some(10 * stride..12 * stride)
            );
            assert_eq!(checked_bytes(10, 3, stride, 12 * stride), None);
            assert_eq!(checked_bytes(u64::MAX, 1, stride, u64::MAX), None);
            assert_eq!(
                checked_bytes(u64::from(u32::MAX), 1, stride, u64::MAX),
                None
            );
            assert_eq!(
                checked_bytes(0, u64::from(u32::MAX), u64::MAX, u64::MAX),
                None
            );
        }
        assert_eq!(checked_bytes(0, 0, 0, 0), None);
    }

    #[test]
    fn capacity_layout_and_growth_economics_are_explicit() {
        let max_chains = eas3l_schema::limits::MAX_CHAINS as u64;
        let meta_stride = std::mem::size_of::<eas3l_wgsl::abi::PrimMetaEntry>() as u64;
        for (cap, expected_mib) in [(256, 97.25), (512, 193.25), (1024, 385.25)] {
            // Production formulas: march_nav.rs (192 B draw + metadata),
            // uniforms.rs (16 B colour rows + 128 B mix), and brick_volume/
            // layout.rs (32 B refinement regions). These are cap-priced upper
            // budgets; actual buffers grow with slot high-water marks.
            let meta = max_chains * cap * meta_stride;
            let materials = max_chains * (cap * 16 + 128);
            let regions = max_chains * cap * 32;
            let draw = max_chains * 192;
            let total = meta + materials + regions + draw;
            assert_eq!(total as f64 / 1_048_576.0, expected_mib);
            println!(
                "CAPACITY {}",
                json!({"kind": "hypothetical_fixed_stride_budget",
                "primitive_cap": cap, "chain_slots": max_chains,
                "metadata_bytes": meta, "material_bytes": materials,
                "refinement_region_bytes": regions, "draw_bytes": draw,
                "total_bytes": total, "mib": expected_mib,
                "production_cap_changed": false})
            );
        }
        // MAX_TOTAL_PRIMS is an upfront allocation, NOT a hard scene cap.
        // Current ensure_flat_capacity grows to pow2(4 * required). At 100k
        // primitives that becomes 524288 entries in EACH 64 B prim buffer.
        let initial = eas3l_schema::limits::MAX_TOTAL_PRIMS as u64;
        let required: u64 = 100_000;
        let grown = required
            .checked_mul(4)
            .unwrap()
            .checked_next_power_of_two()
            .unwrap();
        assert!(required > initial);
        assert_eq!(grown, 524_288);
        println!(
            "CAPACITY {}",
            json!({"kind": "scene_wide_growth_projection",
            "required_primitives": required, "initial_primitive_capacity": initial,
            "projected_grown_capacity": grown, "primitive_pair_bytes": grown * 128,
            "100k_chain_count_at_256_max": required.div_ceil(MAX_PRIMITIVES as u64),
            "gpu_validated": false})
        );
    }
}

/// The blend split (`eas3l_schema::booleans::HARD_BLEND_SPLIT`): the compiler
/// compares the f32 blend, so f32(0.0001) is a SMOOTH join with that `k`,
/// while the f64 CPU evaluator ops call it hard (eas3l-sdf's
/// `the_blend_split_value_is_hard_in_the_cpu_evaluator`). Kept as is; this
/// pins the compiler's side, and the next f32 down compiles hard.
#[test]
fn the_blend_split_value_compiles_smooth() {
    use eas3l_schema::booleans::{BOOL_OP_SMOOTH_UNION, HARD_BLEND_SPLIT};
    let mut join = boolean(0, 1, BOOL_OP_SMOOTH_UNION as i32);
    join.blend = HARD_BLEND_SPLIT;
    let (ins, _) = compile(2, std::slice::from_ref(&join));
    assert!(
        ins.iter().any(|i| i.op_type == OP_BOOLEAN),
        "the split blend is smooth"
    );
    assert!(!ins.iter().any(|i| i.op_type == OP_HARD_BOOLEAN));
    join.blend = f32::from_bits(HARD_BLEND_SPLIT.to_bits() - 1);
    let (ins, _) = compile(2, std::slice::from_ref(&join));
    assert!(
        ins.iter().any(|i| i.op_type == OP_HARD_BOOLEAN),
        "below it is hard"
    );
    assert!(!ins.iter().any(|i| i.op_type == OP_BOOLEAN));
}
