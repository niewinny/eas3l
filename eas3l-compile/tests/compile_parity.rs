//! compile.rs SEMANTIC parity.
//!
//! Originally this pinned the compiled tape BYTE-for-byte against the v3 Python
//! `compile_instructions` golden. The tape is now a register machine:
//! the per-boolean PUSH_POINT/POP_POINT are gone
//! AND the boolean tree is Sethi-Ullman scheduled (the heavier target subtree
//! emits before its source), so the byte-golden is obsolete. The coverage is
//! NOT dropped — it is upgraded to a SEMANTIC gate: for every fixture case we
//!   1. run the production compiler (range-group → compile) to get
//!      the register tape,
//!   2. evaluate that tape with the CPU register VM (`sdf`), and
//!   3. compare the SDF, at a grid of sample points, against an INDEPENDENT
//!      RECURSIVE reference that walks the modifier tree directly (a different
//!      code path — no tape, no register file — so agreement proves the
//!      compiled tape computes the right field, not a coincidence of two copies
//!      of the same walker).
//!
//! The structural `expected_mirror_count` check is kept as-is.

use eas3l_compile::compile::{self, RawModifier};
use eas3l_compile::layout::InstructionEntry;
use eas3l_sdf::booleans::{apply_boolean_with_profile, op_emboss, op_solidify};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator};
use eas3l_sdf::primitives::PRIM_SPHERE;
use serde::Deserialize;

const FIX: &str = include_str!("fixtures/compile.json");

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const MOD_SOLIDIFY: i32 = eas3l_schema::modifiers::MOD_SOLIDIFY as i32;
const MOD_EMBOSS: i32 = eas3l_schema::modifiers::MOD_EMBOSS as i32;

#[derive(Deserialize, Clone)]
struct ModJ {
    modifier_type: i32,
    source_idx: i32,
    target_idx: i32,
    operation: i32,
    blend: f32,
    blend_profile: f32,
    blend_smooth: f32,
    emboss_radius: f32,
    emboss_inner_radius: f32,
    emboss_inner_profile: f32,
    emboss_inner_smooth: f32,
    material_blend: f32,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    num_prims: i32,
    modifiers: Vec<ModJ>,
    expected_mirror_count: usize,
}

#[derive(Deserialize)]
struct Doc {
    cases: Vec<Case>,
}

fn modifier(m: &ModJ) -> RawModifier {
    RawModifier {
        modifier_type: m.modifier_type,
        source_idx: m.source_idx,
        target_idx: m.target_idx,
        operation: m.operation,
        blend: m.blend,
        blend_profile: m.blend_profile,
        blend_smooth: m.blend_smooth,
        emboss_radius: m.emboss_radius,
        emboss_inner_radius: m.emboss_inner_radius,
        emboss_inner_profile: m.emboss_inner_profile,
        emboss_inner_smooth: m.emboss_inner_smooth,
        material_blend: m.material_blend,
        slot_entry: None,
        fence_entries: Vec::new(),
    }
}

/// Run the full build pipeline: range-group → compile (mirrors build_chain).
fn compile_case(c: &Case) -> (Vec<InstructionEntry>, usize) {
    let mods: Vec<RawModifier> = c.modifiers.iter().map(modifier).collect();
    let (mut reordered, ranges) = compile::modifier_ranges(&mods, c.num_prims as usize);
    let t = compile::compile_instructions(c.num_prims, &mut reordered, &ranges);
    assert!(!t.truncated, "fixture case must compile without truncation");
    (t.instructions, t.mirrors.len())
}

// ---------------------------------------------------------------------------
// Independent geometry + recursive reference evaluator.
// ---------------------------------------------------------------------------

/// A unit sphere translated to `center` — the synthesized geometry for prim `i`.
/// Spread the prims out so the boolean tree actually does something at the
/// sample grid (overlapping near the origin, distinct elsewhere).
fn sphere(center: [f64; 3]) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: [
            [1.0, 0.0, 0.0, -center[0]],
            [0.0, 1.0, 0.0, -center[1]],
            [0.0, 0.0, 1.0, -center[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [0.8, 0.8, 0.8],
        bbox_min: [center[0] - 0.8, center[1] - 0.8, center[2] - 0.8],
        bbox_max: [center[0] + 0.8, center[1] + 0.8, center[2] + 0.8],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
    }
}

fn prim_center(i: usize) -> [f64; 3] {
    // Deterministic spread, overlapping enough that booleans matter.
    let f = i as f64;
    [0.4 * f, 0.25 * (f % 3.0), 0.15 * (f % 2.0)]
}

/// Independent recursive evaluation of the modifier tree at `p`. NOT the tape VM
/// — walks the prim's modifier list in source order, folding boolean targets
/// (recursively), solidify, and emboss with the SAME low-level op functions the
/// VM uses, so it isolates the COMPILER (schedule + register addressing),
/// not the boolean math. Mirrors the compiler's degenerate-target skip.
fn ref_eval(obj: usize, prims: &[Primitive], mods: &[ModJ], num_prims: usize, depth: u32) -> f64 {
    if depth > 64 {
        return 1.0e10;
    }
    let mut acc = base_sdf(obj, prims);
    // Modifiers sourced at `obj`, in declaration order (the chain semantics).
    for m in mods.iter().filter(|m| m.source_idx as usize == obj) {
        match m.modifier_type {
            x if x == MOD_BOOLEAN => {
                let t = m.target_idx;
                if t < 0 || t as usize >= num_prims {
                    continue;
                }
                let b = ref_eval(t as usize, prims, mods, num_prims, depth + 1);
                acc = apply_boolean_with_profile(
                    acc,
                    b,
                    m.operation as u32,
                    m.blend as f64,
                    m.blend_profile as f64,
                    m.blend_smooth as f64,
                );
            }
            x if x == MOD_SOLIDIFY => {
                acc = op_solidify(acc, m.blend as f64);
            }
            x if x == MOD_EMBOSS => {
                let t = m.target_idx;
                if t < 0 || t as usize >= num_prims {
                    continue;
                }
                let b = ref_eval(t as usize, prims, mods, num_prims, depth + 1);
                acc = op_emboss(
                    acc,
                    b,
                    m.blend as f64,
                    m.emboss_radius as f64,
                    m.blend_profile as u32,
                    m.blend_smooth as f64,
                    m.emboss_inner_radius as f64,
                    m.emboss_inner_profile as u32,
                    m.emboss_inner_smooth as f64,
                );
            }
            _ => {}
        }
    }
    acc
}

// The sample point is threaded to the recursion via a thread-local so the tree
// walk needn't pass it through every frame.
thread_local! {
    static SAMPLE_PT: std::cell::Cell<[f64; 3]> = const { std::cell::Cell::new([0.0; 3]) };
}
fn base_sdf(obj: usize, _prims: &[Primitive]) -> f64 {
    // Independent analytic sphere SDF (|p − center| − r) — NOT the VM's
    // `eval_primitive`, so the reference shares no code with the tape walker.
    let p = SAMPLE_PT.with(|c| c.get());
    let c = prim_center(obj);
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 0.8
}

/// Build the CPU register-VM oracle from the compiled tape + synthesized prims
/// (`Primitive` derives `Clone`, so the slice is cloned into the evaluator).
fn vm_eval(instructions: &[InstructionEntry], prims: &[Primitive]) -> SDFEvaluator {
    let instrs: Vec<Instruction> = instructions
        .iter()
        .map(|ins| Instruction {
            op: ins.op_type as u32,
            idx: ins.idx as usize,
            blend: ins.blend as f64,
            profile: ins.profile as f64,
            smooth: ins.smooth as f64,
            pad0: ins.pad0 as usize,
            aux1: ins.aux1 as f64,
            aux2: ins.aux2 as f64,
            dst: ins.dst as usize,
            src_a: ins.src_a as usize,
            src_b: ins.src_b as usize,
            pad1: ins._pad1.max(0) as usize,
        })
        .collect();
    SDFEvaluator::new_with_instructions(prims.to_vec(), instrs, Vec::new())
}

#[test]
fn compile_matches_v3_tape_semantically() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    for c in &doc.cases {
        let (instructions, n_mirror) = compile_case(c);
        assert_eq!(
            n_mirror, c.expected_mirror_count,
            "{}: mirror count",
            c.name
        );

        let np = c.num_prims as usize;
        let prims: Vec<Primitive> = (0..np).map(|i| sphere(prim_center(i))).collect();
        let vm = vm_eval(&instructions, &prims);

        // Grid of sample points spanning the prim cluster.
        let mut worst = 0.0f64;
        let mut worst_at = [0.0f64; 3];
        let n = 5;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let t = |k: i32| -1.5 + 3.0 * (k as f64) / ((n - 1) as f64);
                    let p = [t(ix), t(iy), t(iz)];
                    SAMPLE_PT.with(|cc| cc.set(p));
                    let want = ref_eval(0, &prims, &c.modifiers, np, 0);
                    let got = vm.evaluate_single_exact(p);
                    let diff = (want - got).abs();
                    if diff > worst {
                        worst = diff;
                        worst_at = p;
                    }
                }
            }
        }
        assert!(
            worst < 1e-9,
            "{}: compiled register tape diverged from the recursive reference by {worst:e} \
             at {worst_at:?} — the compiler (Sethi-Ullman schedule / register \
             addressing) changed the computed field",
            c.name
        );
    }
}

/// Standalone object (1 prim, 0 mods) compiles to a single OP_EVAL_PRIM(idx=0).
#[test]
fn standalone_is_one_op() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let c = doc
        .cases
        .iter()
        .find(|c| c.name == "standalone_1op")
        .unwrap();
    let (rows, _) = compile_case(c);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].op_type, compile::OP_EVAL_PRIM);
    assert_eq!(rows[0].idx, 0);
    assert_eq!(rows[0].dst, 0, "standalone prim writes register 0");
}

/// The regroup + compile pipeline is deterministic; two
/// compiles of the diamond case produce identical tapes (op_type/idx/registers).
#[test]
fn compile_is_stable_and_deterministic() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let c = doc.cases.iter().find(|c| c.name == "diamond_topo").unwrap();
    let (a, _) = compile_case(c);
    let (b, _) = compile_case(c);
    let key = |t: &[InstructionEntry]| -> Vec<(i32, i32, i32, i32, i32)> {
        t.iter()
            .map(|i| (i.op_type, i.idx, i.dst, i.src_a, i.src_b))
            .collect()
    };
    assert_eq!(
        key(&a),
        key(&b),
        "two compiles of the diamond case diverged"
    );
}
