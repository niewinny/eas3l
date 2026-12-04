//! The analyzer as it stood before the term lists carried an identity index
//! (main @ da641877), kept VERBATIM as the oracle for `oracle_tests`: every
//! `Boolean`/`Emboss`/`Loft` cloned both operands' term lists and merged them
//! with a linear search per term (~N³/6 comparisons for a left fold of N
//! leaves). Preserve that independent list algorithm. New native leaf spatial
//! contracts are reproduced below without calling production materializers.

use eas3l_schema::booleans::{
    encoded_union_n_drop_bound, smooth_boolean_influence_bound, smooth_union_drop_bound, BooleanOp,
    HARD_BLEND_FLOOR,
};
use eas3l_schema::opcodes::Opcode;

use super::{add_deficit, Aabb32, Aabb64, BoundQuality, ChainBounds, EvaluationOccurrence, Term};
use crate::bbox::expand_box_for_scope_path;
use crate::ir::{PrimIR, ScopeEntry, ScopeKind};
use crate::layout::InstructionEntry;

fn expand_box_for_scopes(
    lo: [f64; 3],
    hi: [f64; 3],
    path: &[ScopeEntry],
    smooth: bool,
) -> ([f64; 3], [f64; 3]) {
    let (lo, hi, _) = expand_box_for_scope_path(lo, hi, path.iter(), smooth);
    (lo, hi)
}

#[derive(Clone, Debug, Default)]
struct ValueBound {
    core: Vec<Term>,
    output: Vec<Term>,
    influence: Vec<Term>,
}

impl ValueBound {
    fn leaf(
        prim_idx: usize,
        eval_instr: usize,
        scope_path: Vec<usize>,
        scopes: &[ScopeEntry],
    ) -> Self {
        let mut output_deficit = 0.0;
        let mut influence_deficit = 0.0;
        for &slot in &scope_path {
            let Some(scope) = scopes.get(slot) else {
                continue;
            };
            if matches!(scope.kind, ScopeKind::Array | ScopeKind::CircleArray)
                && scope.array_smooth > 0.0
            {
                let candidates = (scope.flags.max(1) as usize).min(7);
                // Both folded VMs use a strict gate before calling the projection.
                if scope.array_smooth > HARD_BLEND_FLOOR {
                    output_deficit += encoded_union_n_drop_bound(scope.array_smooth, candidates);
                }
                // The runtime neighbor search uses a field-space blend window.
                // 2*k preserves the historical conservative scope reach while
                // the output term uses the tighter N-way displacement proof.
                influence_deficit += 2.0 * f64::from(scope.array_smooth);
            }
        }
        let base = Term {
            prim_idx,
            eval_instr,
            scope_path,
            deficit: 0.0,
        };
        let mut output = base.clone();
        output.deficit = output_deficit;
        let mut influence = base.clone();
        influence.deficit = influence_deficit;
        Self {
            core: vec![base],
            output: vec![output],
            influence: vec![influence],
        }
    }
}

fn merge_terms(mut terms: Vec<Term>) -> Vec<Term> {
    let mut out: Vec<Term> = Vec::with_capacity(terms.len());
    for term in terms.drain(..) {
        if let Some(existing) = out.iter_mut().find(|e| {
            e.prim_idx == term.prim_idx
                && e.eval_instr == term.eval_instr
                && e.scope_path == term.scope_path
        }) {
            existing.deficit = existing.deficit.max(term.deficit);
        } else {
            out.push(term);
        }
    }
    out
}

fn union_terms(mut a: Vec<Term>, b: Vec<Term>, deficit: f64) -> Vec<Term> {
    a.extend(b);
    add_deficit(&mut a, deficit);
    merge_terms(a)
}

fn combine_boolean(
    a: &ValueBound,
    b: &ValueBound,
    op: BooleanOp,
    ins: &InstructionEntry,
) -> ValueBound {
    let hard = op.to_hard();
    let core = if hard == BooleanOp::Union {
        union_terms(a.core.clone(), b.core.clone(), 0.0)
    } else {
        // max(a, +/-b) >= a: Difference and Intersection cannot create output
        // outside the left operand's support.
        a.core.clone()
    };

    let drop = if op == BooleanOp::SmoothUnion {
        smooth_union_drop_bound(
            f64::from(ins.blend),
            f64::from(ins.profile),
            f64::from(ins.smooth),
        )
    } else {
        0.0
    };
    let output = if hard == BooleanOp::Union {
        union_terms(a.output.clone(), b.output.clone(), drop)
    } else {
        a.output.clone()
    };

    // Both operands remain evaluation dependencies even when only the left
    // operand bounds output support (cutter/intersection surfaces can affect
    // the field inside the left domain).
    let influence_reach = match op {
        BooleanOp::SmoothUnion | BooleanOp::SmoothSubtract | BooleanOp::SmoothIntersect => {
            smooth_boolean_influence_bound(f64::from(ins.blend), f64::from(ins.smooth))
        }
        _ => 0.0,
    };
    let influence = union_terms(a.influence.clone(), b.influence.clone(), influence_reach);
    ValueBound {
        core,
        output,
        influence,
    }
}

fn combine_emboss(a: &ValueBound, b: &ValueBound, ins: &InstructionEntry) -> ValueBound {
    let strength = f64::from(ins.blend);
    let mut output = a.output.clone();
    if strength > 0.0 {
        // shape = smooth_intersect(base-strength, target) >= base-strength;
        // the outer smooth union can lower by at most its profile drop.
        let outer_drop = smooth_union_drop_bound(
            f64::from(ins.profile),
            f64::from(ins.idx),
            f64::from(ins.smooth),
        );
        add_deficit(&mut output, strength + outer_drop);
    }

    let outer = smooth_boolean_influence_bound(f64::from(ins.profile), f64::from(ins.smooth));
    let inner = smooth_boolean_influence_bound(f64::from(ins.aux1), f64::from(ins.aux2));
    let influence = union_terms(
        a.influence.clone(),
        b.influence.clone(),
        strength.abs() + outer + inner,
    );
    ValueBound {
        core: a.core.clone(),
        output,
        influence,
    }
}

fn materialize_term(
    term: &Term,
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Aabb64, &'static str> {
    let p = prims
        .get(term.prim_idx)
        .ok_or("term primitive index out of range")?;
    let mut aabb = Aabb64::from_prim(p);
    if term.deficit > 0.0 {
        let fidelity = f64::from(p.dist_fidelity);
        if !fidelity.is_finite() || fidelity <= 0.0 {
            return Err("positive field deficit with zero/invalid distance fidelity");
        }
        let pad = term.deficit / fidelity;
        if let Some(bound) = materialize_constructed_box(term, p, pad, scopes, instructions)? {
            return Ok(bound);
        }
        aabb.inflate(pad);
    }
    let mut path = Vec::with_capacity(term.scope_path.len());
    for &slot in &term.scope_path {
        path.push(
            scopes
                .get(slot)
                .ok_or("scope slot index out of range")?
                .clone(),
        );
    }
    let (min, max) = expand_box_for_scopes(aabb.min, aabb.max, &path, false);
    Ok(Aabb64 { min, max })
}

/// Independent cloned-path implementation of the post-construction inflation
/// rule; the optimized analyzer walks its borrowed path in place instead.
fn materialize_constructed_box(
    term: &Term,
    prim: &PrimIR,
    pad: f64,
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Option<Aabb64>, &'static str> {
    let instruction = instructions
        .get(term.eval_instr)
        .ok_or("term eval instruction index out of range")?;
    if prim.prim_type != eas3l_schema::primitives::PRIM_BOX || !(1..=3).contains(&instruction.pad0)
    {
        return Ok(None);
    }
    let gain = f64::from(instruction.aux2);
    if !gain.is_finite() || gain < 1.0 {
        return Err("constructed Box has invalid sublevel gain");
    }
    let inner = term
        .scope_path
        .last()
        .and_then(|&slot| scopes.get(slot))
        .ok_or("constructed Box is missing its Taper scope")?;
    if inner.kind != ScopeKind::Taper {
        return Err("constructed Box innermost scope is not Taper");
    }
    let mut path: Vec<_> = term
        .scope_path
        .iter()
        .map(|&slot| {
            scopes
                .get(slot)
                .cloned()
                .ok_or("scope slot index out of range")
        })
        .collect::<Result<_, _>>()?;
    let inner = path.pop().unwrap();
    let aabb = Aabb64::from_prim(prim);
    let (min, max) = expand_box_for_scopes(aabb.min, aabb.max, &[inner], false);
    let mut constructed = Aabb64 { min, max };
    constructed.inflate(pad * gain);
    let (min, max) = expand_box_for_scopes(constructed.min, constructed.max, &path, false);
    Ok(Some(Aabb64 { min, max }))
}

fn materialize_term_with_world_pad(
    term: &Term,
    world_pad: f64,
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Aabb64, &'static str> {
    let p = prims
        .get(term.prim_idx)
        .ok_or("fallback primitive index out of range")?;
    let mut aabb = Aabb64::from_prim(p);
    if world_pad > 0.0 {
        if let Some(bound) = materialize_constructed_box(term, p, world_pad, scopes, instructions)?
        {
            return Ok(bound);
        }
    }
    aabb.inflate(world_pad);
    let mut path = Vec::with_capacity(term.scope_path.len());
    for &slot in &term.scope_path {
        path.push(
            scopes
                .get(slot)
                .ok_or("fallback scope slot index out of range")?
                .clone(),
        );
    }
    let (min, max) = expand_box_for_scopes(aabb.min, aabb.max, &path, false);
    Ok(Aabb64 { min, max })
}

fn materialize_terms(
    terms: &[Term],
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Aabb32, &'static str> {
    let mut iter = terms.iter();
    let first = iter.next().ok_or("expression produced no support terms")?;
    let mut out = materialize_term(first, prims, scopes, instructions)?;
    for term in iter {
        out.union(materialize_term(term, prims, scopes, instructions)?);
    }
    out.to_f32()
        .ok_or("materialized AABB is non-finite/invalid")
}

fn materialize_safe_fallback(
    all_leaves: &[Term],
    max_output_deficit: f64,
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Aabb32, &'static str> {
    let mut iter = all_leaves.iter();
    let first = iter.next().ok_or("fallback has no leaf occurrences")?;
    let min_fidelity = all_leaves
        .iter()
        .filter_map(|term| prims.get(term.prim_idx))
        .map(|p| f64::from(p.dist_fidelity))
        .fold(f64::INFINITY, f64::min);
    let world_pad = if max_output_deficit <= 0.0 {
        0.0
    } else if min_fidelity.is_finite() && min_fidelity > 0.0 {
        max_output_deficit / min_fidelity
    } else {
        return Err("fallback has positive deficit with zero/invalid minimum fidelity");
    };

    let mut out = materialize_term_with_world_pad(first, world_pad, prims, scopes, instructions)?;
    for term in iter {
        out.union(materialize_term_with_world_pad(
            term,
            world_pad,
            prims,
            scopes,
            instructions,
        )?);
    }
    out.to_f32()
        .ok_or("materialized fallback AABB is non-finite/invalid")
}

fn assign_influence(
    terms: &[Term],
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
    per_prim: &mut [Option<Aabb32>],
    per_eval: &mut [Option<Aabb32>],
) -> Result<(), &'static str> {
    for term in terms {
        let aabb = materialize_term(term, prims, scopes, instructions)?
            .to_f32()
            .ok_or("materialized influence AABB is non-finite/invalid")?;
        let pp = per_prim
            .get_mut(term.prim_idx)
            .ok_or("influence primitive index out of range")?;
        *pp = Some(pp.map_or(aabb, |old| old.union(aabb)));
        let pe = per_eval
            .get_mut(term.eval_instr)
            .ok_or("influence instruction index out of range")?;
        *pe = Some(pe.map_or(aabb, |old| old.union(aabb)));
    }
    Ok(())
}

/// The pre-index analyzer, verbatim: the oracle `analyze_bounds` must match bit for bit.
#[must_use]
pub(super) fn analyze_bounds_reference(
    prims: &[PrimIR],
    instructions: &[InstructionEntry],
    scopes: &[ScopeEntry],
) -> ChainBounds {
    let mut result = ChainBounds {
        per_prim_influence: vec![None; prims.len()],
        per_eval_influence: vec![None; instructions.len()],
        ..Default::default()
    };
    result.stats.min_fidelity = prims
        .iter()
        .map(|p| p.dist_fidelity)
        .fold(f32::INFINITY, f32::min);

    if prims.is_empty() || instructions.is_empty() {
        result.quality = BoundQuality::Invalid;
        result.stats.invalid_reason = Some("empty primitive/tape input");
        return result;
    }

    let mut regs = vec![ValueBound::default(); eas3l_schema::limits::MAX_EVAL_REGISTERS];
    let mut active_scopes: Vec<usize> = Vec::new();
    let mut point_frames: Vec<(usize, Option<(usize, i32)>)> = Vec::new();
    let mut has_field_frames = false;
    let mut sublevel_rounding = 1.0;
    let mut result_reg: Option<usize> = None;
    let mut invalid: Option<&'static str> = None;
    let mut all_leaves: Vec<Term> = Vec::new();

    for (instr_idx, ins) in instructions.iter().enumerate() {
        let Ok(opcode) = Opcode::try_from(ins.op_type as u32) else {
            invalid = Some("unknown opcode");
            break;
        };
        match opcode {
            Opcode::ProfileLeaf | Opcode::ProfileCombine => {}
            Opcode::PushPoint | Opcode::BoolScope => {
                point_frames.push((active_scopes.len(), None));
            }
            Opcode::PopPoint => {
                let Some((depth, None)) = point_frames.pop() else {
                    invalid = Some("point-stack underflow");
                    break;
                };
                active_scopes.truncate(depth);
            }
            Opcode::Mirror
            | Opcode::Array
            | Opcode::Twist
            | Opcode::Taper
            | Opcode::Bend
            | Opcode::Revolve
            | Opcode::Elongate => {
                if ins.idx < 0 || ins.idx as usize >= scopes.len() {
                    invalid = Some("scope slot out of range");
                    break;
                }
                let scope = &scopes[ins.idx as usize];
                if opcode == Opcode::Array
                    && scope.flags > 1
                    && scope.array_smooth > HARD_BLEND_FLOOR
                {
                    sublevel_rounding *= super::N_WAY_SUBLEVEL_ROUNDING;
                }
                active_scopes.push(ins.idx as usize);
            }
            // Lattice pushes its HEAD slot AND the payload run (the control
            // displacement vectors, bit-6 entries): the box realizer uses
            // them to inflate each term by the displacement of the controls
            // whose basis support actually reaches it — with the head alone
            // it falls back to the flat global bound and every operand's
            // influence swells to the whole cage reach (the refinement
            // explosion / pool-wall class on stretched cages). Head first,
            // payload after, matching the tape's scope-list order the
            // realizer's reversed walk expects.
            Opcode::Lattice => {
                if ins.idx < 0 || ins.idx as usize >= scopes.len() {
                    invalid = Some("scope slot out of range");
                    break;
                }
                active_scopes.push(ins.idx as usize);
                let entries = (ins.aux1.max(0.0) as usize).div_ceil(4);
                let start = ins.pad0;
                if start >= 0 {
                    for k in 0..entries {
                        let s = start as usize + k;
                        if s < scopes.len() {
                            active_scopes.push(s);
                        }
                    }
                }
            }
            Opcode::LoftCollapse => {
                // The collapse reads BOTH loft slots; push both elongate
                // scope entries so the bracketed leaf's influence covers
                // the full swept span (a conservative superset — PopPoint
                // truncates back to the bracket's frame depth).
                if ins.idx < 0 || ins.idx as usize >= scopes.len() {
                    invalid = Some("scope slot out of range");
                    break;
                }
                active_scopes.push(ins.idx as usize);
                let b = ins.pad0;
                if b >= 0 && (b as usize) < scopes.len() {
                    active_scopes.push(b as usize);
                }
            }
            Opcode::CurveSweep => {
                // The path sweep reads the home slot AND the whole node
                // fence run; push every node's scope entry so the swept
                // leaf's influence covers the full path (each node entry
                // expands the box by a cube around its position).
                if ins.idx < 0 || ins.idx as usize >= scopes.len() {
                    invalid = Some("scope slot out of range");
                    break;
                }
                active_scopes.push(ins.idx as usize);
                let count = ins.aux1.max(0.0) as usize;
                let start = ins.pad0;
                if start >= 0 {
                    for k in 0..count {
                        let s = start as usize + k;
                        if s < scopes.len() {
                            active_scopes.push(s);
                        }
                    }
                }
            }
            Opcode::EvalPrim | Opcode::ProfileLift => {
                has_field_frames |= opcode == Opcode::ProfileLift;
                let (Ok(dst), Ok(prim_idx)) = (usize::try_from(ins.dst), usize::try_from(ins.idx))
                else {
                    invalid = Some("negative eval register/primitive");
                    break;
                };
                if dst >= regs.len() || prim_idx >= prims.len() {
                    invalid = Some("eval register/primitive out of range");
                    break;
                }
                regs[dst] = ValueBound::leaf(prim_idx, instr_idx, active_scopes.clone(), scopes);
                all_leaves.extend(regs[dst].core.iter().cloned());
                result_reg = Some(dst);
            }
            Opcode::HardBoolean | Opcode::Boolean => {
                let (Ok(dst), Ok(src_a), Ok(src_b)) = (
                    usize::try_from(ins.dst),
                    usize::try_from(ins.src_a),
                    usize::try_from(ins.src_b),
                ) else {
                    invalid = Some("negative boolean register");
                    break;
                };
                if dst >= regs.len() || src_a >= regs.len() || src_b >= regs.len() {
                    invalid = Some("boolean register out of range");
                    break;
                }
                let Ok(boolean) = BooleanOp::try_from(ins.idx as u32) else {
                    invalid = Some("unknown boolean operation");
                    break;
                };
                regs[dst] = combine_boolean(&regs[src_a], &regs[src_b], boolean, ins);
                result_reg = Some(dst);
            }
            Opcode::Loft => {
                // Loft's zero-set stays inside the UNION of its two
                // (elongate-bracket-expanded) operand supports: where both
                // fields are positive, so is any convex mix. Combine like a
                // hard union.
                let (Ok(dst), Ok(src_a), Ok(src_b)) = (
                    usize::try_from(ins.dst),
                    usize::try_from(ins.src_a),
                    usize::try_from(ins.src_b),
                ) else {
                    invalid = Some("negative loft register");
                    break;
                };
                if dst >= regs.len() || src_a >= regs.len() || src_b >= regs.len() {
                    invalid = Some("loft register out of range");
                    break;
                }
                regs[dst] = combine_boolean(&regs[src_a], &regs[src_b], BooleanOp::Union, ins);
                result_reg = Some(dst);
            }
            Opcode::Emboss => {
                let (Ok(dst), Ok(src_a), Ok(src_b)) = (
                    usize::try_from(ins.dst),
                    usize::try_from(ins.src_a),
                    usize::try_from(ins.src_b),
                ) else {
                    invalid = Some("negative emboss register");
                    break;
                };
                if dst >= regs.len() || src_a >= regs.len() || src_b >= regs.len() {
                    invalid = Some("emboss register out of range");
                    break;
                }
                regs[dst] = combine_emboss(&regs[src_a], &regs[src_b], ins);
                result_reg = Some(dst);
            }
            Opcode::Carve => {
                let (Ok(dst), Ok(src_a), Ok(src_b)) = (
                    usize::try_from(ins.dst),
                    usize::try_from(ins.src_a),
                    usize::try_from(ins.src_b),
                ) else {
                    invalid = Some("negative carve register");
                    break;
                };
                if dst >= regs.len() || src_a >= regs.len() || src_b >= regs.len() {
                    invalid = Some("carve register out of range");
                    break;
                }
                let Ok(boolean) = BooleanOp::try_from(ins.idx as u32) else {
                    invalid = Some("unknown carve operation");
                    break;
                };
                // The b operand is the target field shifted by the constant
                // offset: `{b - off <= c} = {b <= c + off}`, so a POSITIVE
                // offset inflates every term list by exactly `off`; a
                // negative offset shrinks the sublevel, leaving the
                // unshifted terms a valid superset.
                let mut b = regs[src_b].clone();
                let off = f64::from(ins.aux2).max(0.0);
                add_deficit(&mut b.core, off);
                add_deficit(&mut b.output, off);
                add_deficit(&mut b.influence, off);
                regs[dst] = combine_boolean(&regs[src_a], &b, boolean, ins);
                result_reg = Some(dst);
            }
            // SweepCap only removes material — the operand's bound stays
            // a valid superset.
            Opcode::Solidify
            | Opcode::Bisect
            | Opcode::PolylineBisect
            | Opcode::SweepCap
            | Opcode::Infill => {
                let (Ok(dst), Ok(src_a)) = (usize::try_from(ins.dst), usize::try_from(ins.src_a))
                else {
                    invalid = Some("negative unary register");
                    break;
                };
                if dst >= regs.len() || src_a >= regs.len() {
                    invalid = Some("unary register out of range");
                    break;
                }
                regs[dst] = regs[src_a].clone();
                result_reg = Some(dst);
            }
            Opcode::FrameEnter => {
                if ins.idx < 0
                    || !scopes
                        .get(ins.idx as usize)
                        .is_some_and(|s| matches!(s.kind, ScopeKind::FieldFrame { .. }))
                {
                    invalid = Some("field frame slot out of range or wrong kind");
                    break;
                }
                has_field_frames = true;
                point_frames.push((active_scopes.len(), Some((instr_idx, ins.idx))));
                active_scopes.push(ins.idx as usize);
            }
            Opcode::FrameExit => {
                let Some((depth, Some((enter, slot)))) = point_frames.pop() else {
                    invalid = Some("field frame crosses point scope");
                    break;
                };
                if slot != ins.idx
                    || ins.pad0 <= 0
                    || instr_idx - enter != ins.pad0 as usize
                    || instructions[enter].pad0 != ins.pad0
                {
                    invalid = Some("field frame pair mismatch");
                    break;
                }
                let (Ok(dst), Ok(src)) = (usize::try_from(ins.dst), usize::try_from(ins.src_a))
                else {
                    invalid = Some("negative frame result register");
                    break;
                };
                if dst >= regs.len() || src >= regs.len() {
                    invalid = Some("frame result register out of range");
                    break;
                }
                regs[dst] = regs[src].clone();
                result_reg = Some(dst);
                active_scopes.truncate(depth);
            }
            Opcode::SmoothUnionN => {
                let Ok(dst) = usize::try_from(ins.dst) else {
                    invalid = Some("negative N-way destination");
                    break;
                };
                if dst >= regs.len()
                    || !(1..=16).contains(&ins.idx)
                    || !ins.blend.is_finite()
                    || ins.blend < 0.0
                {
                    invalid = Some("invalid N-way payload");
                    break;
                }
                let count = ins.idx as usize;
                let words = [ins.pad0 as u32, ins._pad1 as u32];
                let mut joined = ValueBound::default();
                for i in 0..16 {
                    let src = ((words[i / 8] >> (4 * (i % 8))) & 15) as usize;
                    if i >= count {
                        if src != 0 {
                            invalid = Some("nonzero unused N-way selector");
                        }
                        continue;
                    }
                    let value = &regs[src];
                    if value.core.is_empty() {
                        invalid = Some("undefined N-way source");
                        break;
                    }
                    joined.core = union_terms(joined.core, value.core.clone(), 0.0);
                    joined.output = union_terms(joined.output, value.output.clone(), 0.0);
                    joined.influence = union_terms(joined.influence, value.influence.clone(), 0.0);
                }
                if invalid.is_some() {
                    break;
                }
                if count > 1 && ins.blend >= HARD_BLEND_FLOOR {
                    let width = f64::from(ins.blend);
                    add_deficit(
                        &mut joined.output,
                        encoded_union_n_drop_bound(ins.blend, count),
                    );
                    sublevel_rounding *= super::N_WAY_SUBLEVEL_ROUNDING;
                    add_deficit(&mut joined.influence, 2.0 * width);
                }
                regs[dst] = joined;
                result_reg = Some(dst);
            }
        }
    }

    if has_field_frames && !point_frames.is_empty() {
        invalid = Some("unclosed point/frame scope");
    }
    if has_field_frames {
        result.occurrences = all_leaves
            .iter()
            .map(|term| EvaluationOccurrence {
                primitive_index: term.prim_idx,
                instruction_index: term.eval_instr,
                scope_path: term.scope_path.clone(),
                copy_path: term
                    .scope_path
                    .iter()
                    .filter_map(|&slot| match scopes[slot].kind {
                        ScopeKind::FieldFrame {
                            modifier_index,
                            copy_index,
                        } => Some((modifier_index, copy_index)),
                        _ => None,
                    })
                    .collect(),
            })
            .collect();
    }
    let Some(root_reg) = result_reg else {
        invalid = invalid.or(Some("tape produced no value"));
        result.quality = BoundQuality::Invalid;
        result.stats.invalid_reason = invalid;
        return result;
    };
    let root = &mut regs[root_reg];
    if sublevel_rounding > 1.0 {
        for term in &mut root.output {
            term.deficit *= sublevel_rounding;
        }
    }
    result.stats.max_output_deficit = root
        .output
        .iter()
        .map(|t| super::ceil_to_f32(t.deficit))
        .fold(0.0, f32::max);
    result.stats.max_influence_deficit = root
        .influence
        .iter()
        .map(|t| t.deficit as f32)
        .fold(0.0, f32::max);
    result.stats.output_terms = root.output.len() as u32;
    result.stats.influence_terms = root.influence.len() as u32;

    if let Some(reason) = invalid {
        result.quality = BoundQuality::Invalid;
        result.stats.invalid_reason = Some(reason);
        return result;
    }

    let computed = (|| -> Result<(), &'static str> {
        result.core = materialize_terms(&root.core, prims, scopes, instructions)?;
        result.output = materialize_terms(&root.output, prims, scopes, instructions)?;
        // Independent loose fallback: union every actual eval occurrence
        // after its captured scope path, using one worst-case root deficit and
        // one worst-case distance fidelity. If that deliberately coarse form
        // cannot be finite (for example, an irrelevant singular cutter), the
        // proven exact-rule output is itself the safe fallback.
        result.fallback_output = materialize_safe_fallback(
            &all_leaves,
            f64::from(result.stats.max_output_deficit),
            prims,
            scopes,
            instructions,
        )
        .unwrap_or(result.output);
        assign_influence(
            &root.influence,
            prims,
            scopes,
            instructions,
            &mut result.per_prim_influence,
            &mut result.per_eval_influence,
        )?;
        // A prim the TAPE never evaluates has NO influence — it is absent from
        // the field, not merely unproven. Say so with a degenerate (point) box
        // instead of leaving `None`: every consumer reads `None` as
        // "unproven", and the gates are ALL-or-nothing
        // (`ir.rs::influence_culling_enabled`, `py_evaluator.rs`'s
        // local-spatial arm), so ONE unreferenced prim turns per-prim influence
        // culling off for the WHOLE chain and hands every prim the full output
        // box. The SOLID-HULL rule is what makes tape-dead prims ORDINARY on
        // a healthy chain: a carve onto a hollowed target drops the hollowing
        // folds, so the cutter prims those folds reference are never evaluated
        // (`compile.rs::emit_object_solid_hull`) — without this the feature
        // would silently pay a chain-wide culling regression on its own
        // scenes. (A TRUNCATED tape leaves dead prims too — every prim below
        // the refused fold, `compile.rs::emit_fold` — and this pass runs
        // before that flag is raised, but such a chain is refused at the
        // PyO3/renderer boundary rather than rendered.)
        // Anchoring the point at `output.min` keeps it inside the chain box, so
        // any union with it changes nothing.
        let anchor = result.output.min;
        let evaluated: Vec<bool> = {
            let mut seen = vec![false; prims.len()];
            for ins in instructions {
                if matches!(ins.op_type, op if op == Opcode::EvalPrim as i32 || op == Opcode::ProfileLift as i32)
                {
                    if let Some(slot) = usize::try_from(ins.idx).ok().and_then(|i| seen.get_mut(i))
                    {
                        *slot = true;
                    }
                }
            }
            seen
        };
        for (slot, live) in result.per_prim_influence.iter_mut().zip(&evaluated) {
            if slot.is_none() && !*live {
                *slot = Some(Aabb32 {
                    min: anchor,
                    max: anchor,
                });
            }
        }
        if has_field_frames
            && (![result.core, result.output, result.fallback_output]
                .iter()
                .all(|b| b.is_valid())
                || result
                    .per_prim_influence
                    .iter()
                    .chain(&result.per_eval_influence)
                    .flatten()
                    .any(|b| !b.is_valid()))
        {
            return Err("field-frame AABB is not representable as finite f32");
        }
        Ok(())
    })();
    match computed {
        Ok(()) => result.quality = BoundQuality::ExactRules,
        Err(reason) => {
            result.quality = BoundQuality::Invalid;
            result.stats.invalid_reason = Some(reason);
        }
    }
    result
}
