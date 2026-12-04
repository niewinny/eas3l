//! Byte-identity gate for `AdaptiveDualContouringMesher`.
//!
//! Phase 1 of the adaptive mesher builds a DENSE lattice whose size rounds
//! up to a power of two (`base_depth = ceil(log2(res))`), so its storage is
//! a step function in the caller's resolution. Reworking that storage —
//! e.g. moving base corners out of the `FxHashMap` into a flat array — must
//! not move a single vertex or index.
//!
//! These hashes are the oracle for that: they are NOT frozen goldens tied to
//! an environment, they are recorded from this crate's own output and are
//! only allowed to change when the mesh is deliberately changed. Run with
//! `cargo test -p eas3l-sdf --test adaptive_dc_parity`.
//!
//! Cases deliberately straddle the power-of-two rounding (20 -> 32,
//! 33 -> 64) and run with `adaptive_depth` both 0 and 2, because refinement
//! is what introduces corner keys that are not base-aligned — and negative
//! keys, which any key->index mapping has to reject rather than wrap.
//!
//! The single-primitive cases run the legacy recursive evaluator. The
//! boolean cases below run the production register-VM tape (difference,
//! smooth union, a mixed chain) — sharp creases and carved pockets are what
//! drive refinement, balancing and the lazy LOD-boundary vertices in phase 5,
//! and the shipped default (res 128, 129³ base lattice) is pinned directly.

use std::sync::Arc;

use eas3l_meshing::adaptive::AdaptiveDualContouringMesher;
use eas3l_meshing::mesher::{MeshOutput, NoProgress};
use eas3l_sdf::evaluator::{
    Instruction, Primitive, SDFEvaluator, OP_BOOLEAN, OP_EVAL_PRIM, OP_HARD_BOOLEAN,
};
use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE, PRIM_TORUS};

fn identity_prim(prim_type: u32, half_ext: [f64; 3]) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: half_ext,
        bbox_min: [-half_ext[0], -half_ext[1], -half_ext[2]],
        bbox_max: half_ext,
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

/// `identity_prim` moved to `center` (translation-only inverse matrix).
fn placed_prim(prim_type: u32, center: [f64; 3], half_ext: [f64; 3]) -> Primitive {
    let mut p = identity_prim(prim_type, half_ext);
    for a in 0..3 {
        p.inv_matrix[a][3] = -center[a];
        p.bbox_min[a] = center[a] - half_ext[a];
        p.bbox_max[a] = center[a] + half_ext[a];
    }
    p
}

fn ins(op: u32, idx: usize, blend: f64) -> Instruction {
    Instruction {
        op,
        idx,
        blend,
        ..Default::default()
    }
}

// Boolean op codes carried in `Instruction.idx`.
const UNION: usize = 0;
const SUBTRACT: usize = 1;
const SMOOTH_UNION: usize = 3;

/// Stack-order tape: `prims[0]`, then each later prim combined in by `ops`.
fn tape_eval(prims: Vec<Primitive>, ops: &[(u32, usize, f64)]) -> Arc<SDFEvaluator> {
    assert_eq!(ops.len() + 1, prims.len());
    let mut instrs = vec![ins(OP_EVAL_PRIM, 0, 0.0)];
    for (k, &(op, code, blend)) in ops.iter().enumerate() {
        instrs.push(ins(OP_EVAL_PRIM, k + 1, 0.0));
        instrs.push(ins(op, code, blend));
    }
    Arc::new(SDFEvaluator::new_with_instructions(
        prims,
        instrs,
        Vec::new(),
    ))
}

/// A block with three pockets carved out and a square through-hole.
fn difference() -> Arc<SDFEvaluator> {
    tape_eval(
        vec![
            placed_prim(PRIM_BOX, [0.0, 0.0, 0.0], [0.9, 0.6, 0.7]),
            placed_prim(PRIM_SPHERE, [0.6, 0.3, 0.2], [0.5, 0.5, 0.5]),
            placed_prim(PRIM_SPHERE, [-0.5, -0.2, 0.5], [0.35, 0.35, 0.35]),
            placed_prim(PRIM_BOX, [0.05, 0.0, -0.1], [0.2, 0.8, 0.15]),
        ],
        &[
            (OP_HARD_BOOLEAN, SUBTRACT, 0.0),
            (OP_HARD_BOOLEAN, SUBTRACT, 0.0),
            (OP_HARD_BOOLEAN, SUBTRACT, 0.0),
        ],
    )
}

/// Two smooth-unioned lobes with a box bitten out of the saddle.
fn blend() -> Arc<SDFEvaluator> {
    tape_eval(
        vec![
            placed_prim(PRIM_SPHERE, [-0.45, 0.0, 0.05], [0.6, 0.6, 0.6]),
            placed_prim(PRIM_SPHERE, [0.5, 0.1, -0.05], [0.5, 0.5, 0.5]),
            placed_prim(PRIM_BOX, [0.0, 0.45, 0.3], [0.25, 0.3, 0.35]),
        ],
        &[
            (OP_BOOLEAN, SMOOTH_UNION, 0.25),
            (OP_HARD_BOOLEAN, SUBTRACT, 0.0),
        ],
    )
}

/// Twelve spheres and boxes from a fixed LCG, joined by union, smooth union
/// and subtract in rotation — disconnected pieces, thin walls, small holes.
fn chain() -> Arc<SDFEvaluator> {
    let mut state = 0x5eed_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut prims = Vec::new();
    let mut ops = Vec::new();
    for k in 0..12 {
        let c = [next() * 1.8 - 0.9, next() * 1.8 - 0.9, next() * 1.8 - 0.9];
        prims.push(if k % 2 == 0 {
            let r = 0.2 + next() * 0.25;
            placed_prim(PRIM_SPHERE, c, [r, r, r])
        } else {
            let h = [
                0.12 + next() * 0.25,
                0.12 + next() * 0.25,
                0.12 + next() * 0.25,
            ];
            placed_prim(PRIM_BOX, c, h)
        });
        if k > 0 {
            ops.push(match k % 3 {
                1 => (OP_HARD_BOOLEAN, UNION, 0.0),
                2 => (OP_BOOLEAN, SMOOTH_UNION, 0.1),
                _ => (OP_HARD_BOOLEAN, SUBTRACT, 0.0),
            });
        }
    }
    tape_eval(prims, &ops)
}

/// Small spheres centred (with a little jitter) on base-lattice vertices of
/// the run at `res`/`depth` over `run`'s [-1.4, 1.4]³ box, every `stride`
/// base cells, radius `r_cells` base cells (or `2 · r_cells` cells one level
/// down). A sphere just bigger than half a cell around a lattice vertex makes
/// 8 surface cells ringed by ~24 near-surface blank cells, so refinement's
/// 2A pass hits its `max_blank = 2 × surface` cap and the DEPTH-FIRST order
/// of the candidate scan decides which blank cells get subdivided. With
/// `r_cells` 0.7 the cap bites at the base depth; with 0.45 one level below
/// it (verified by instrumenting the mesher when these were recorded).
fn vertex_dots(res: usize, depth: usize, stride: usize, r_cells: f64) -> Arc<SDFEvaluator> {
    let base_depth = (res as f64).log2().ceil() as usize;
    let n = 1i64 << (base_depth + depth);
    let domain = 2.8 * n as f64 / (n - 2) as f64;
    let origin = -0.5 * domain;
    let cells = 1usize << base_depth;
    let cell = domain / cells as f64;
    let r = r_cells * cell;
    let at: Vec<usize> = (2..=cells - 2).step_by(stride).collect();
    let mut prims = Vec::new();
    for &a in &at {
        for &b in &at {
            for &c in &at {
                let jitter = 0.01 * cell * ((a * 7 + b * 3 + c) % 5) as f64;
                let centre = [
                    origin + a as f64 * cell + jitter,
                    origin + b as f64 * cell - jitter,
                    origin + c as f64 * cell + 0.5 * jitter,
                ];
                prims.push(placed_prim(PRIM_SPHERE, centre, [r, r, r]));
            }
        }
    }
    let ops = vec![(OP_HARD_BOOLEAN, UNION, 0.0); prims.len() - 1];
    tape_eval(prims, &ops)
}

/// `vertex_dots`' cap scene with tiny spheres HIDDEN at the centres of the
/// blank cells ringing each dot — 16 per dot, `level` 0 for base cells
/// around a 0.7-cell dot, 1 for the half-size cells around a 0.45-cell dot.
/// No corner of their own level sees them, but the centre of a cell is a
/// corner of its children, so a hidden sphere appears in the mesh exactly
/// when refinement's 2A pass subdivides its cell — which, once `max_blank`
/// bites, depends on the ORDER the blank candidates are scanned in. (Sorting
/// the candidates lexicographically instead of depth-first changes all of
/// these hashes; the plain dot scenes above do not notice.)
fn hidden_dots(res: usize, depth: usize, level: i32) -> Arc<SDFEvaluator> {
    let base_depth = (res as f64).log2().ceil() as usize;
    let n = 1i64 << (base_depth + depth);
    let domain = 2.8 * n as f64 / (n - 2) as f64;
    let origin = -0.5 * domain;
    let cells = 1usize << base_depth;
    let cell = domain / cells as f64;
    let (r, sub) = if level == 0 {
        (0.7 * cell, cell)
    } else {
        (0.45 * cell, 0.5 * cell)
    };
    let mut prims = Vec::new();
    for a in (2..=cells - 2).step_by(4) {
        for b in (2..=cells - 2).step_by(4) {
            let v = [
                origin + a as f64 * cell,
                origin + b as f64 * cell,
                origin + (cells / 2) as f64 * cell,
            ];
            prims.push(placed_prim(PRIM_SPHERE, v, [r, r, r]));
            for (dx, dy) in [
                (1.5, -0.5),
                (1.5, 0.5),
                (-1.5, -0.5),
                (-1.5, 0.5),
                (-0.5, 1.5),
                (0.5, 1.5),
                (-0.5, -1.5),
                (0.5, -1.5),
            ] {
                for dz in [-0.5, 0.5] {
                    let h = 0.3 * sub;
                    let c = [v[0] + dx * sub, v[1] + dy * sub, v[2] + dz * sub];
                    prims.push(placed_prim(PRIM_SPHERE, c, [h, h, h]));
                }
            }
        }
    }
    let ops = vec![(OP_HARD_BOOLEAN, UNION, 0.0); prims.len() - 1];
    tape_eval(prims, &ops)
}

/// FNV-1a over every vertex bit pattern and every index the mesher emits.
fn mesh_fingerprint(out: &MeshOutput) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    eat(&(out.vertices.len() as u64).to_le_bytes());
    for v in &out.vertices {
        eat(&v.to_bits().to_le_bytes());
    }
    eat(&(out.face_indices.len() as u64).to_le_bytes());
    for i in &out.face_indices {
        eat(&(*i as u64).to_le_bytes());
    }
    eat(&(out.face_sizes.len() as u64).to_le_bytes());
    for n in &out.face_sizes {
        eat(&(*n as u64).to_le_bytes());
    }
    for s in &out.loop_starts {
        eat(&(*s as u64).to_le_bytes());
    }
    h
}

fn sphere() -> Arc<SDFEvaluator> {
    tape_eval(vec![identity_prim(PRIM_SPHERE, [1.0, 1.0, 1.0])], &[])
}

fn boxy() -> Arc<SDFEvaluator> {
    tape_eval(vec![identity_prim(PRIM_BOX, [0.8, 0.5, 0.6])], &[])
}

fn torus() -> Arc<SDFEvaluator> {
    let mut p = identity_prim(PRIM_TORUS, [1.0, 1.0, 0.35]);
    p.shape_param = 0.35;
    tape_eval(vec![p], &[])
}

fn run(eval: Arc<SDFEvaluator>, res: usize, depth: usize) -> MeshOutput {
    let mesher = AdaptiveDualContouringMesher::new(eval, res, depth, 30.0);
    mesher.generate([-1.4, -1.4, -1.4], [1.4, 1.4, 1.4], &NoProgress)
}

// Recorded from this crate's own output. A change here means the emitted
// mesh moved — that is a behaviour change, never an incidental one.
const CASES: &[(&str, usize, usize, u64)] = &[
    ("sphere", 8, 0, 0x3c63_9b97_9e0a_9df8),
    ("sphere", 16, 0, 0xa7a9_03fb_cd31_8699),
    ("sphere", 20, 0, 0x40da_2e73_8a36_fb4c),
    ("sphere", 20, 2, 0xf383_8f42_8f17_a707),
    ("sphere", 33, 0, 0xa864_34dd_725a_7c9f),
    ("sphere", 33, 2, 0x208c_6136_31f6_4b18),
    ("sphere", 64, 0, 0xa864_34dd_725a_7c9f),
    ("box", 20, 2, 0x0a17_3671_3171_76f2),
    ("box", 33, 0, 0x426a_f0a4_edb3_897f),
    ("torus", 20, 2, 0xe5db_334c_5edf_1a18),
    ("torus", 33, 2, 0x4421_bed8_2849_549c),
];

fn eval_for(name: &str) -> Arc<SDFEvaluator> {
    match name {
        "sphere" => sphere(),
        "box" => boxy(),
        "torus" => torus(),
        "difference" => difference(),
        "blend" => blend(),
        "chain" => chain(),
        "dots-base-cap" => vertex_dots(16, 2, 4, 0.7),
        "dots-fine-cap" => vertex_dots(16, 2, 4, 0.45),
        "dots-base-cap-32" => vertex_dots(32, 1, 5, 0.7),
        "hidden-dots" => hidden_dots(16, 2, 0),
        "hidden-dots-fine" => hidden_dots(16, 2, 1),
        other => panic!("unknown evaluator {other}"),
    }
}

#[test]
fn adaptive_dc_output_is_byte_stable() {
    let mut mismatches = Vec::new();
    for (name, res, depth, expected) in CASES {
        let out = run(eval_for(name), *res, *depth);
        assert!(
            !out.vertices.is_empty(),
            "{name} res={res} depth={depth} produced no vertices — the case is vacuous"
        );
        let got = mesh_fingerprint(&out);
        if got != *expected {
            mismatches.push(format!(
                "    (\"{name}\", {res}, {depth}, 0x{got:016x}),   // was 0x{expected:016x}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "adaptive DC output moved:\n{}",
        mismatches.join("\n")
    );
}

// Production-tape scenes, recorded the same way. Depth 1-2 is where
// refinement, 2:1 balancing and phase 5's lazy vertices for coarse cells at
// LOD boundaries all fire.
const BOOLEAN_CASES: &[(&str, usize, usize, u64)] = &[
    ("difference", 33, 2, 0xc8e0_e1b2_be31_a646),
    ("blend", 48, 2, 0x8105_bd29_d0eb_3c40),
    ("chain", 64, 1, 0xaa6d_9a1d_b787_2cd4),
];

// The shipped default resolution (128 → a 129³ base lattice), split from
// the cases above so the two halves run in parallel under the test harness.
const DEFAULT_RES_CASES: &[(&str, usize, usize, u64)] = &[
    ("difference", 128, 0, 0xdbc8_6664_4370_1b48),
    ("blend", 128, 0, 0x058d_03bc_6843_2ab5),
    ("chain", 128, 0, 0xe561_b727_63f3_7bf7),
    ("sphere", 128, 0, 0x7593_d0c1_75fd_959f),
];

fn assert_cases_stable(cases: &[(&str, usize, usize, u64)]) {
    let mut mismatches = Vec::new();
    for (name, res, depth, expected) in cases {
        let out = run(eval_for(name), *res, *depth);
        assert!(
            !out.vertices.is_empty(),
            "{name} res={res} depth={depth} produced no vertices — the case is vacuous"
        );
        let got = mesh_fingerprint(&out);
        if got != *expected {
            mismatches.push(format!(
                "    (\"{name}\", {res}, {depth}, 0x{got:016x}),   // was 0x{expected:016x}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "adaptive DC output moved:
{}",
        mismatches.join(
            "
"
        )
    );
}

#[test]
fn adaptive_dc_boolean_output_is_byte_stable() {
    assert_cases_stable(BOOLEAN_CASES);
}

#[test]
fn adaptive_dc_default_resolution_is_byte_stable() {
    assert_cases_stable(DEFAULT_RES_CASES);
}

// Refinement's blank-cell cap and 2:1 balancing doing real work: every case
// below hits `max_blank` (at the base depth, or one level down for
// dots-fine-cap) and the depth-2 ones also need balancing passes. The res
// passed to `run` must match the one `vertex_dots` was laid out for.
const REFINE_BALANCE_CASES: &[(&str, usize, usize, u64)] = &[
    ("dots-base-cap", 16, 2, 0xf5cf_91a0_5523_a4d4),
    ("dots-fine-cap", 16, 2, 0x550e_bae8_4cb7_2495),
    ("dots-base-cap-32", 32, 1, 0x0038_a8b5_5f79_fa97),
    ("hidden-dots", 16, 2, 0xd8d3_1b67_6c69_e1e4),
    ("hidden-dots-fine", 16, 2, 0x5cb0_8401_5e89_2335),
];

#[test]
fn adaptive_dc_refine_cap_and_balance_are_byte_stable() {
    assert_cases_stable(REFINE_BALANCE_CASES);
}

#[test]
fn power_of_two_rounding_is_visible_in_the_output() {
    // 33 rounds the base lattice up to 64, so it must NOT equal res=64's
    // mesh only by accident — and 17..32 all collapse onto the same
    // lattice as 32. This pins the rounding behaviour itself, so a rework
    // that silently changed `base_depth` would be caught even if every
    // recorded hash were re-baked.
    let a = mesh_fingerprint(&run(sphere(), 20, 0));
    let b = mesh_fingerprint(&run(sphere(), 32, 0));
    assert_eq!(a, b, "res 20 and 32 must share the 32³ base lattice");

    let c = mesh_fingerprint(&run(sphere(), 33, 0));
    let d = mesh_fingerprint(&run(sphere(), 64, 0));
    assert_eq!(c, d, "res 33 and 64 must share the 64³ base lattice");
    assert_ne!(a, c, "the 32 and 64 lattices must not agree");
}

/// Opt-in measurement, not a gate: `cargo test -p eas3l-sdf --test
/// adaptive_dc_parity --release -- --ignored --nocapture`.
///
/// Prints wall time and peak RSS at the shipped default resolution and one
/// step past the power-of-two boundary — the two numbers that motivated the
/// dense base lattice. Thresholds are deliberately absent: this is evidence
/// for a human, and hardware-specific.
#[test]
#[ignore]
fn measure_base_lattice_cost() {
    fn peak_rss_kb() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1).map(|v| v.to_string()))
            })
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    }

    for res in [64usize, 128, 129] {
        let t0 = std::time::Instant::now();
        let out = run(sphere(), res, 0);
        let dt = t0.elapsed();
        println!(
            "res {res:4}  lattice {n}³  {ms:8.1} ms  peak RSS {rss} MB  verts {v}",
            n = (1usize << (res as f64).log2().ceil() as usize) + 1,
            ms = dt.as_secs_f64() * 1e3,
            rss = peak_rss_kb() / 1024,
            v = out.vertices.len() / 3,
        );
    }
}

#[test]
fn degenerate_bbox_still_returns_empty() {
    let mesher = AdaptiveDualContouringMesher::new(sphere(), 16, 2, 30.0);
    let out = mesher.generate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], &NoProgress);
    assert!(out.vertices.is_empty());
    assert!(out.face_indices.is_empty());
}
