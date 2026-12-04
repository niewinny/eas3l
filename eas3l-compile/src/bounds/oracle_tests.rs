//! `analyze_bounds` against the verbatim pre-index analyzer
//! (`reference::analyze_bounds_reference`): every float of the resulting
//! [`ChainBounds`] must match BIT FOR BIT (`to_bits`, so `-0.0`/`0.0` and NaN
//! payload differences count), plus the quality and the invalid reason.
//!
//! Three tape families: the compile fixtures, compiler-built chains from
//! seeded random modifier stacks (nested targets, scopes, emboss, carve,
//! loft, lattice, sweep), and seeded random RAW tapes that no compiler would
//! emit (registers read twice / never written / written elsewhere,
//! out-of-range operands, unknown opcodes, NaN immediates, zero fidelity) —
//! the register-move rule must be exact on those too.

use super::reference::analyze_bounds_reference;
use super::*;
use crate::compile::{self, RawModifier};
use crate::ir::{MeshGridRef, ObjectId};
use crate::layout::PrimMirrorEntry;
use eas3l_schema::opcodes::*;
use serde::Deserialize;

/// SplitMix64: deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

fn aabb_bits(out: &mut Vec<u64>, aabb: &Aabb32) {
    out.extend(
        aabb.min
            .iter()
            .chain(&aabb.max)
            .map(|v| u64::from(v.to_bits())),
    );
}

/// Every float of `bounds` as raw bits, with structure markers between lists.
fn bits(bounds: &ChainBounds) -> Vec<u64> {
    let mut out = Vec::new();
    aabb_bits(&mut out, &bounds.core);
    aabb_bits(&mut out, &bounds.output);
    aabb_bits(&mut out, &bounds.fallback_output);
    for list in [&bounds.per_prim_influence, &bounds.per_eval_influence] {
        out.push(list.len() as u64);
        for entry in list {
            match entry {
                None => out.push(u64::MAX),
                Some(aabb) => {
                    out.push(0);
                    aabb_bits(&mut out, aabb);
                }
            }
        }
    }
    out.push(match bounds.quality {
        BoundQuality::Uninitialized => 0,
        BoundQuality::ExactRules => 1,
        BoundQuality::Invalid => 2,
    });
    let stats = &bounds.stats;
    out.extend(
        [
            stats.min_fidelity,
            stats.max_output_deficit,
            stats.max_influence_deficit,
        ]
        .map(|v| u64::from(v.to_bits())),
    );
    out.push(u64::from(stats.output_terms));
    out.push(u64::from(stats.influence_terms));
    out
}

/// Run both analyzers; both must panic or both must agree bit for bit.
/// Returns the quality so callers can check the families stay mixed.
fn assert_identical(
    prims: &[PrimIR],
    instructions: &[InstructionEntry],
    scopes: &[ScopeEntry],
    context: &str,
) -> Option<BoundQuality> {
    let new = std::panic::catch_unwind(|| analyze_bounds(prims, instructions, scopes));
    let old = std::panic::catch_unwind(|| analyze_bounds_reference(prims, instructions, scopes));
    match (new, old) {
        (Ok(new), Ok(old)) => {
            assert_eq!(
                new.stats.invalid_reason, old.stats.invalid_reason,
                "{context}: invalid reason"
            );
            assert!(
                bits(&new) == bits(&old),
                "{context}: bounds differ\n new: {new:?}\n old: {old:?}"
            );
            Some(new.quality)
        }
        (Err(_), Err(_)) => None,
        (new, old) => panic!(
            "{context}: one analyzer panicked (new ok: {}, old ok: {})",
            new.is_ok(),
            old.is_ok()
        ),
    }
}

fn prim(min: [f32; 3], max: [f32; 3], fidelity: f32) -> PrimIR {
    PrimIR {
        obj: ObjectId(0),
        inv_matrix: [0.0; 16],
        prim_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0; 3],
        bbox_min: min,
        bbox_max: max,
        min_scale: 1.0,
        dist_fidelity: fidelity,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [1.0; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: MeshGridRef::default(),
    }
}

/// Mostly well-formed primitives; `odd_percent` of them carry a fidelity a
/// positive deficit cannot divide by (zero / NaN), or an inverted box.
fn random_prims(rng: &mut Rng, count: usize, odd_percent: u64) -> Vec<PrimIR> {
    (0..count)
        .map(|_| {
            let center = [
                rng.range(-20.0, 20.0),
                rng.range(-20.0, 20.0),
                rng.range(-20.0, 20.0),
            ];
            let half = [
                rng.range(0.01, 3.0),
                rng.range(0.01, 3.0),
                rng.range(0.01, 3.0),
            ];
            let mut min = [0.0f32; 3];
            let mut max = [0.0f32; 3];
            for a in 0..3 {
                min[a] = (center[a] - half[a]) as f32;
                max[a] = (center[a] + half[a]) as f32;
            }
            let mut fidelity = rng.pick(&[1.0, 1.0, 0.5, 0.125, 0.7, 0.333]);
            if rng.chance(odd_percent) {
                match rng.below(3) {
                    0 => fidelity = 0.0,
                    1 => fidelity = f32::NAN,
                    _ => std::mem::swap(&mut min, &mut max),
                }
            }
            prim(min, max, fidelity)
        })
        .collect()
}

fn axis_frame(rng: &mut Rng) -> [[f64; 3]; 3] {
    if rng.chance(50) {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        let (s, c) = rng.range(0.0, std::f64::consts::TAU).sin_cos();
        let scale = rng.pick(&[1.0, 2.0, 0.5]);
        [
            [c * scale, s * scale, 0.0],
            [-s * scale, c * scale, 0.0],
            [0.0, 0.0, scale],
        ]
    }
}

fn random_scope(rng: &mut Rng) -> ScopeEntry {
    let kind = rng.pick(&[
        ScopeKind::Mirror,
        ScopeKind::Array,
        ScopeKind::Array,
        ScopeKind::CircleArray,
        ScopeKind::Twist,
        ScopeKind::Bend,
        ScopeKind::Bisect,
        ScopeKind::Revolve,
        ScopeKind::Elongate,
        ScopeKind::PathSweep,
        ScopeKind::PathSweepHome,
        ScopeKind::Lattice,
    ]);
    let [axis_x, axis_y, axis_z] = axis_frame(rng);
    let mut flip_flags = rng.pick(&[0, 1, 2, 4]);
    let mut flags = rng.below(5) as i32;
    if kind == ScopeKind::Lattice {
        if rng.chance(60) {
            flip_flags = 64;
        } else {
            flags = 2 | (2 << 8) | (2 << 16);
        }
    }
    ScopeEntry {
        kind,
        origin: [
            rng.range(-5.0, 5.0),
            rng.range(-5.0, 5.0),
            rng.range(-5.0, 5.0),
        ],
        axis_x,
        axis_y,
        axis_z,
        flags,
        flip_flags,
        blend_radius: rng.pick(&[0.0, 0.25, 1.0]),
        array_smooth: rng.pick(&[0.0, 0.0, 0.2, 0.5]),
        pad5: 0,
    }
}

fn immediate(rng: &mut Rng, nan_percent: u64) -> f32 {
    if rng.chance(nan_percent) {
        return rng.pick(&[f32::NAN, f32::INFINITY, -0.0]);
    }
    rng.pick(&[0.0, 0.0, 0.05, 0.25, 0.5, 1.0, 1.5, -0.3])
}

fn register(rng: &mut Rng, wild: bool) -> i32 {
    if wild && rng.chance(2) {
        return rng.pick(&[-1, eas3l_schema::limits::MAX_EVAL_REGISTERS as i32, 99]);
    }
    rng.below(4) as i32
}

/// A raw tape no compiler emits. `wild` admits malformed operands (negative
/// or out-of-range registers/slots, unknown opcodes and boolean codes).
fn random_raw_tape(
    rng: &mut Rng,
    len: usize,
    prim_count: usize,
    scope_count: usize,
    wild: bool,
) -> Vec<InstructionEntry> {
    let mut tape = Vec::with_capacity(len);
    for _ in 0..len {
        let roll = rng.below(100);
        let op = match roll {
            0..=27 => OP_EVAL_PRIM,
            28..=39 => OP_BOOLEAN,
            40..=47 => OP_HARD_BOOLEAN,
            48..=51 => OP_CARVE,
            52..=55 => OP_EMBOSS,
            56..=58 => OP_LOFT,
            59..=63 => rng.pick(&[OP_SOLIDIFY, OP_BISECT, OP_POLYLINE_BISECT, OP_SWEEP_CAP]),
            64..=71 => rng.pick(&[OP_PUSH_POINT, OP_BOOL_SCOPE]),
            72..=79 => OP_POP_POINT,
            80..=91 => rng.pick(&[
                OP_MIRROR,
                OP_ARRAY,
                OP_TWIST,
                OP_BEND,
                OP_REVOLVE,
                OP_ELONGATE,
            ]),
            92..=94 => OP_LATTICE,
            95..=96 => OP_LOFT_COLLAPSE,
            97..=98 => OP_CURVE_SWEEP,
            _ if wild => 250,
            _ => OP_EVAL_PRIM,
        };
        let dst = register(rng, wild);
        let src_a = if rng.chance(75) {
            dst
        } else {
            register(rng, wild)
        };
        let src_b = register(rng, wild);
        let idx = if op == OP_EVAL_PRIM {
            if wild && rng.chance(2) {
                prim_count as i32
            } else {
                rng.below(prim_count) as i32
            }
        } else if [OP_BOOLEAN, OP_HARD_BOOLEAN, OP_CARVE].contains(&op) {
            if wild && rng.chance(2) {
                9
            } else {
                rng.below(6) as i32
            }
        } else if op == OP_EMBOSS {
            rng.pick(&[0, 1, 2])
        } else if wild && rng.chance(3) {
            scope_count as i32 + 1
        } else {
            rng.below(scope_count.max(1)) as i32
        };
        let pad0 = if wild && rng.chance(5) {
            -1
        } else {
            rng.below(scope_count.max(1)) as i32
        };
        tape.push(InstructionEntry {
            op_type: op as i32,
            idx,
            blend: immediate(rng, if wild { 3 } else { 0 }),
            profile: immediate(rng, 0),
            smooth: immediate(rng, 0),
            pad0,
            aux1: rng.pick(&[0.0, 1.0, 2.0, 3.0, 5.0]),
            aux2: immediate(rng, if wild { 3 } else { 0 }),
            dst,
            src_a,
            src_b,
            ..Default::default()
        });
    }
    tape
}

#[test]
fn random_raw_tapes_match_the_reference() {
    let mut rng = Rng(0x5EED_0001);
    let mut exact = 0;
    let mut invalid = 0;
    for case in 0..1500 {
        let wild = case % 3 == 0;
        let prim_count = 1 + rng.below(12);
        let scopes: Vec<ScopeEntry> = (0..rng.below(7)).map(|_| random_scope(&mut rng)).collect();
        let prims = random_prims(&mut rng, prim_count, if wild { 8 } else { 0 });
        let len = 1 + rng.below(60);
        let tape = random_raw_tape(&mut rng, len, prim_count, scopes.len(), wild);
        match assert_identical(&prims, &tape, &scopes, &format!("raw case {case}")) {
            Some(BoundQuality::ExactRules) => exact += 1,
            Some(_) => invalid += 1,
            None => {}
        }
    }
    // The family must exercise both the materialized and the refused paths.
    assert!(exact > 300, "only {exact} ExactRules raw tapes");
    assert!(invalid > 100, "only {invalid} Invalid raw tapes");
}

/// Long folds where one register keeps accumulating: the shape the move
/// optimization targets, including terms merged twice through a register
/// that is read again after a combine wrote elsewhere.
#[test]
fn long_register_reuse_folds_match_the_reference() {
    let mut rng = Rng(0x5EED_0002);
    for case in 0..40 {
        let prim_count = 20 + rng.below(60);
        let prims = random_prims(&mut rng, prim_count, 0);
        let scopes: Vec<ScopeEntry> = (0..4).map(|_| random_scope(&mut rng)).collect();
        let mut tape = vec![InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 0,
            dst: 0,
            ..Default::default()
        }];
        for leaf in 1..prim_count {
            let op = rng.pick(&[
                BooleanOp::Union,
                BooleanOp::SmoothUnion,
                BooleanOp::Subtract,
                BooleanOp::SmoothSubtract,
                BooleanOp::SmoothIntersect,
            ]);
            if rng.chance(20) {
                tape.push(InstructionEntry {
                    op_type: OP_PUSH_POINT as i32,
                    ..Default::default()
                });
                tape.push(InstructionEntry {
                    op_type: OP_ARRAY as i32,
                    idx: rng.below(scopes.len()) as i32,
                    ..Default::default()
                });
            }
            tape.push(InstructionEntry {
                op_type: OP_EVAL_PRIM as i32,
                idx: rng.below(prim_count.min(leaf + 3)) as i32,
                dst: 1,
                ..Default::default()
            });
            // Occasionally fold into a third register, then back: the left
            // operand must be cloned (dst != src_a) and later re-read.
            let dst = if rng.chance(10) { 2 } else { 0 };
            tape.push(InstructionEntry {
                op_type: OP_BOOLEAN as i32,
                idx: op as i32,
                blend: rng.pick(&[0.0, 0.1, 0.5]),
                dst,
                src_a: 0,
                src_b: if rng.chance(5) { 0 } else { 1 },
                ..Default::default()
            });
            if dst == 2 {
                tape.push(InstructionEntry {
                    op_type: OP_HARD_BOOLEAN as i32,
                    idx: BooleanOp::Union as i32,
                    dst: 0,
                    src_a: 0,
                    src_b: 2,
                    ..Default::default()
                });
            }
            if tape
                .iter()
                .filter(|i| i.op_type == OP_PUSH_POINT as i32)
                .count()
                > tape
                    .iter()
                    .filter(|i| i.op_type == OP_POP_POINT as i32)
                    .count()
                && rng.chance(50)
            {
                tape.push(InstructionEntry {
                    op_type: OP_POP_POINT as i32,
                    ..Default::default()
                });
            }
        }
        assert_identical(&prims, &tape, &scopes, &format!("fold case {case}"));
    }
}

fn smooth_union_left_fold(count: usize) -> Vec<InstructionEntry> {
    let mut tape = vec![InstructionEntry {
        op_type: OP_EVAL_PRIM as i32,
        idx: 0,
        dst: 0,
        ..Default::default()
    }];
    for leaf in 1..count {
        tape.push(InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: leaf as i32,
            dst: 1,
            ..Default::default()
        });
        tape.push(InstructionEntry {
            op_type: OP_BOOLEAN as i32,
            idx: BooleanOp::SmoothUnion as i32,
            blend: 0.3,
            dst: 0,
            src_a: 0,
            src_b: 1,
            ..Default::default()
        });
    }
    tape
}

#[test]
fn large_smooth_union_folds_match_the_reference() {
    let mut rng = Rng(0x5EED_0003);
    for count in [1, 2, 3, 17, 121, 200] {
        let prims = random_prims(&mut rng, count, 0);
        let tape = smooth_union_left_fold(count);
        assert_eq!(
            assert_identical(&prims, &tape, &[], &format!("left fold {count}")),
            Some(BoundQuality::ExactRules)
        );
    }
}

fn scope_slot(rng: &mut Rng) -> PrimMirrorEntry {
    PrimMirrorEntry {
        origin: [
            rng.range(-2.0, 2.0) as f32,
            rng.range(-2.0, 2.0) as f32,
            0.0,
            0.0,
        ],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 1.0, 0.0],
        flags: 1 + rng.below(3) as i32,
        flip_flags: 0,
        blend_radius: rng.pick(&[0.0, 0.5]),
        _pad5: 0,
    }
}

/// A seeded random modifier stack the real compiler turns into a tape.
fn random_modifiers(rng: &mut Rng, prim_count: usize) -> Vec<RawModifier> {
    use eas3l_schema::modifiers::*;
    let mut mods = Vec::new();
    let mut scoped = 0;
    for _ in 0..rng.below(prim_count * 2 + 2) {
        let source = rng.below(prim_count) as i32;
        // Targets later in the prim order keep most stacks acyclic; a few
        // point anywhere (shared targets evaluate twice; cycles fall back to
        // a bare eval in the compiler).
        let target = if rng.chance(85) && (source as usize) + 1 < prim_count {
            (source as usize + 1 + rng.below(prim_count - source as usize - 1)) as i32
        } else {
            rng.below(prim_count) as i32
        };
        let roll = rng.below(100);
        let m = match roll {
            0..=54 => RawModifier {
                modifier_type: MOD_BOOLEAN as i32,
                source_idx: source,
                target_idx: target,
                operation: rng.below(6) as i32,
                blend: rng.pick(&[0.0, 0.2, 0.6]),
                blend_profile: rng.pick(&[0.0, 1.0, 2.0]),
                blend_smooth: rng.pick(&[0.0, 0.1]),
                material_blend: 1.0,
                ..Default::default()
            },
            55..=62 => RawModifier {
                // Carve: the negative material_blend marker + an offset.
                modifier_type: MOD_BOOLEAN as i32,
                source_idx: source,
                target_idx: target,
                operation: rng.pick(&[1, 4]),
                blend: rng.pick(&[0.0, 0.25]),
                emboss_radius: rng.pick(&[0.0, 0.3, -0.2]),
                material_blend: -1.0,
                ..Default::default()
            },
            63..=69 => RawModifier {
                modifier_type: MOD_EMBOSS as i32,
                source_idx: source,
                target_idx: target,
                blend: rng.pick(&[0.1, -0.1, 0.0]),
                blend_profile: 0.0,
                emboss_radius: rng.pick(&[0.0, 0.2]),
                emboss_inner_radius: rng.pick(&[0.0, 0.1]),
                material_blend: 1.0,
                ..Default::default()
            },
            70..=74 => RawModifier {
                modifier_type: MOD_SOLIDIFY as i32,
                source_idx: source,
                blend: 0.1,
                ..Default::default()
            },
            75..=79 => RawModifier {
                modifier_type: MOD_BISECT as i32,
                source_idx: source,
                target_idx: -1,
                slot_entry: Some(scope_slot(rng)),
                ..Default::default()
            },
            _ if scoped >= 3 => continue,
            80..=89 => {
                scoped += 1;
                let modifier_type = rng.pick(&[
                    MOD_MIRROR,
                    MOD_ARRAY,
                    MOD_ARRAY,
                    MOD_TWIST,
                    MOD_BEND,
                    MOD_REVOLVE,
                    MOD_EXTRUDE,
                ]);
                RawModifier {
                    modifier_type: modifier_type as i32,
                    source_idx: source,
                    target_idx: 0,
                    // Arrays carry their smooth blend here.
                    blend: rng.pick(&[0.0, 0.3]),
                    slot_entry: Some(scope_slot(rng)),
                    ..Default::default()
                }
            }
            90..=94 => {
                scoped += 1;
                // Loft (target sweep) or CAD path sweep.
                let mut node = scope_slot(rng);
                node.flip_flags = 4;
                if rng.chance(50) {
                    RawModifier {
                        modifier_type: MOD_SWEEP as i32,
                        source_idx: source,
                        target_idx: target,
                        slot_entry: Some(scope_slot(rng)),
                        fence_entries: vec![scope_slot(rng)],
                        ..Default::default()
                    }
                } else {
                    let mut home = scope_slot(rng);
                    home.flip_flags = 4;
                    RawModifier {
                        modifier_type: MOD_SWEEP as i32,
                        source_idx: source,
                        target_idx: -1,
                        slot_entry: Some(home),
                        fence_entries: vec![node; 1 + rng.below(3)],
                        ..Default::default()
                    }
                }
            }
            _ => {
                scoped += 1;
                let (nu, nv, nw) = (2usize, 2usize, 2usize);
                let mut head = scope_slot(rng);
                head.flags = (nu | (nv << 8) | (nw << 16)) as i32;
                head.flip_flags = 0;
                head.blend_radius = 0.2;
                head.origin[3] = 0.1;
                let mut payload = scope_slot(rng);
                payload.flip_flags = 64;
                RawModifier {
                    modifier_type: MOD_LATTICE as i32,
                    source_idx: source,
                    target_idx: -1,
                    slot_entry: Some(head),
                    fence_entries: vec![payload; (nu * nv * nw).div_ceil(4)],
                    ..Default::default()
                }
            }
        };
        mods.push(m);
    }
    mods
}

fn compiled(
    prim_count: usize,
    modifiers: &[RawModifier],
) -> Option<(Vec<InstructionEntry>, Vec<ScopeEntry>)> {
    let (mut modifiers, ranges) = compile::modifier_ranges(modifiers, prim_count);
    // The compiler refuses (panics on) point stacks deeper than both VMs';
    // such stacks are not chains, so skip them.
    let tape = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile::compile_instructions(prim_count as i32, &mut modifiers, &ranges)
    }))
    .ok()?;
    Some((tape.instructions, tape.scopes))
}

#[test]
fn compiled_random_chains_match_the_reference() {
    let mut rng = Rng(0x5EED_0004);
    let mut compiled_cases = 0;
    let mut scoped_cases = 0;
    for case in 0..400 {
        let prim_count = 1 + rng.below(24);
        let modifiers = random_modifiers(&mut rng, prim_count);
        let Some((tape, scopes)) = compiled(prim_count, &modifiers) else {
            continue;
        };
        compiled_cases += 1;
        if !scopes.is_empty() {
            scoped_cases += 1;
        }
        let prims = random_prims(&mut rng, prim_count, 2);
        assert_identical(&prims, &tape, &scopes, &format!("compiled case {case}"));
    }
    assert!(
        compiled_cases > 300,
        "only {compiled_cases} stacks compiled"
    );
    assert!(scoped_cases > 100, "only {scoped_cases} scoped stacks");
}

#[derive(Deserialize)]
struct FixtureModifier {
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
struct FixtureCase {
    name: String,
    num_prims: usize,
    modifiers: Vec<FixtureModifier>,
}

#[derive(Deserialize)]
struct FixtureDoc {
    cases: Vec<FixtureCase>,
}

#[test]
fn compile_fixture_tapes_match_the_reference() {
    let doc: FixtureDoc =
        serde_json::from_str(include_str!("../../tests/fixtures/compile.json")).unwrap();
    let mut rng = Rng(0x5EED_0005);
    for case in &doc.cases {
        let modifiers: Vec<RawModifier> = case
            .modifiers
            .iter()
            .map(|m| RawModifier {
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
            })
            .collect();
        let (tape, scopes) = compiled(case.num_prims, &modifiers).expect("fixture compiles");
        for round in 0..8 {
            let prims = random_prims(&mut rng, case.num_prims, 0);
            assert_eq!(
                assert_identical(&prims, &tape, &scopes, &format!("{} #{round}", case.name)),
                Some(BoundQuality::ExactRules),
                "{}",
                case.name
            );
        }
    }
}

/// Wall time of both analyzers on the reference scene's shape (a 121-leaf
/// smooth-union left fold) and a 256-leaf one. Informational, noisy:
/// `cargo test -p eas3l-compile --release --lib bounds::oracle_tests::timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing printout, not a gate"]
fn timing() {
    let mut rng = Rng(0x5EED_0006);
    for count in [121usize, 256] {
        let prims = random_prims(&mut rng, count, 0);
        let tape = smooth_union_left_fold(count);
        let reps = 200;
        let mut best = [f64::INFINITY; 2];
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(analyze_bounds(&prims, &tape, &[]));
            }
            best[0] = best[0].min(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(analyze_bounds_reference(&prims, &tape, &[]));
            }
            best[1] = best[1].min(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        }
        println!(
            "smooth-union left fold N={count}: analyze_bounds {:.4} ms, reference {:.4} ms (best of 5 x {reps})",
            best[0], best[1]
        );
    }
}
