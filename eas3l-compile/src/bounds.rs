//! Expression-aware derived bounds for one compiled SDF chain.
//!
//! The canonical register tape is abstract-interpreted after compilation. Each
//! value carries leaf support terms whose field-space deficits accumulate
//! along the real dependency path. Materialization divides a term's deficit by
//! that primitive's distance fidelity, inflates its world AABB, then maps the
//! sublevel through the exact point-scope path captured at `OP_EVAL_PRIM`.
//! A Box constructed by its initial Taper inflates after that construction,
//! using its occurrence's native sublevel gain, before mapping outer scopes.
//!
//! This deliberately separates:
//! - `core`: hard-CSG authored extent (stable across blend drags),
//! - `output`: a superset of every point where the final field is <= 0,
//! - per-eval/per-prim `influence`: where eager primitive evaluation may affect
//!   the final field near its output.

use eas3l_schema::booleans::{
    encoded_union_n_drop_bound, smooth_boolean_influence_bound, smooth_union_drop_bound, BooleanOp,
    HARD_BLEND_FLOOR,
};
use eas3l_schema::opcodes::Opcode;

use crate::bbox::expand_box_for_scope_path;
use crate::ir::{PrimIR, ScopeEntry, ScopeKind};
use crate::layout::InstructionEntry;
use crate::rounding::{ceil_to_f32, floor_to_f32};

pub use eas3l_model::bounds::{
    Aabb32, BoundQuality, BoundStats, ChainBounds, EvaluationOccurrence,
};

// For a rounded N-way result at a positive sublevel d, the exact last sum
// can be up to one f32 ULP above d. Grow the total nonnegative deficit by
// this relative guard once per smooth N-way stage in the tape, an upper
// bound on the number on any path. The centered-width guard covers tiny
// results at zero. This also covers an N-way followed by a much wider blend.
const N_WAY_SUBLEVEL_ROUNDING: f64 = 1.0 + 2.0 * f32::EPSILON as f64;

#[derive(Clone, Debug, PartialEq)]
struct Term {
    prim_idx: usize,
    eval_instr: usize,
    /// Scope-table slots in canonical active order (outermost first).
    scope_path: Vec<usize>,
    /// Field-space amount by which this leaf's sublevel may be pulled outward.
    deficit: f64,
}

/// One value's support terms, at most one per leaf identity.
///
/// Every term is minted by exactly one `OP_EVAL_PRIM` — with that
/// instruction's primitive and captured scope path — and no transfer rule
/// rewrites those fields afterwards, so `eval_instr` alone carries the full
/// `(prim_idx, eval_instr, scope_path)` identity a union deduplicates on.
#[derive(Clone, Debug, Default)]
struct TermList {
    terms: Vec<Term>,
    /// `(eval_instr, position in terms)` sorted by `eval_instr`. Built by the
    /// first union INTO this list and kept in step with every push after it;
    /// a list that is only ever a union's right operand never builds one.
    index: Option<Vec<(usize, usize)>>,
}

impl TermList {
    fn leaf(term: Term) -> Self {
        Self {
            terms: vec![term],
            index: None,
        }
    }

    fn add_deficit(&mut self, amount: f64) {
        add_deficit(&mut self.terms, amount);
    }

    /// `self ∪ other`, every term pulled outward by `deficit`, in place.
    ///
    /// The result is what concatenating `other` after `self`, adding
    /// `deficit` to every term and keeping each identity's FIRST occurrence
    /// with the larger of its deficits produces: `self` keeps its order and
    /// positions, `other`'s new identities append in their own order, and a
    /// shared identity takes `max(self + deficit, other + deficit)` — the same
    /// two additions and the same `f64::max` in the same operand order. The
    /// index makes that a lookup per `other` term instead of a scan of the
    /// whole accumulated list per term.
    fn union_with(&mut self, other: &[Term], deficit: f64) {
        add_deficit(&mut self.terms, deficit);
        let terms = &mut self.terms;
        let index = self.index.get_or_insert_with(|| {
            let mut index: Vec<(usize, usize)> = terms
                .iter()
                .enumerate()
                .map(|(pos, term)| (term.eval_instr, pos))
                .collect();
            index.sort_unstable();
            index
        });
        for term in other {
            let mut pulled = term.deficit;
            if deficit > 0.0 {
                pulled += deficit;
            }
            match index.binary_search_by_key(&term.eval_instr, |&(eval_instr, _)| eval_instr) {
                Ok(slot) => {
                    let existing = &mut terms[index[slot].1];
                    debug_assert!(
                        existing.prim_idx == term.prim_idx
                            && existing.scope_path == term.scope_path,
                        "one eval instruction minted two leaf identities"
                    );
                    existing.deficit = existing.deficit.max(pulled);
                }
                Err(slot) => {
                    index.insert(slot, (term.eval_instr, terms.len()));
                    terms.push(Term {
                        deficit: pulled,
                        ..term.clone()
                    });
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ValueBound {
    core: TermList,
    output: TermList,
    influence: TermList,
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
            core: TermList::leaf(base),
            output: TermList::leaf(output),
            influence: TermList::leaf(influence),
        }
    }

    fn add_deficit(&mut self, amount: f64) {
        self.core.add_deficit(amount);
        self.output.add_deficit(amount);
        self.influence.add_deficit(amount);
    }
}

fn add_deficit(terms: &mut [Term], amount: f64) {
    if amount > 0.0 {
        for term in terms {
            term.deficit += amount;
        }
    }
}

/// The left operand a combining op folds into: MOVED out of its register
/// when the op writes the result back over it (the compiler always emits
/// `dst == src_a`), cloned when that register must keep its value — the op
/// writes elsewhere, or the right operand reads the same register.
fn take_left(regs: &mut [ValueBound], dst: usize, src_a: usize, src_b: usize) -> ValueBound {
    if dst == src_a && src_a != src_b {
        std::mem::take(&mut regs[src_a])
    } else {
        regs[src_a].clone()
    }
}

fn combine_boolean(
    a: ValueBound,
    b: &ValueBound,
    op: BooleanOp,
    ins: &InstructionEntry,
) -> ValueBound {
    let ValueBound {
        mut core,
        mut output,
        mut influence,
    } = a;
    let hard = op.to_hard();
    // max(a, +/-b) >= a: Difference and Intersection cannot create output
    // outside the left operand's support, so they keep the left core as is.
    if hard == BooleanOp::Union {
        core.union_with(&b.core.terms, 0.0);
    }

    let drop = if op == BooleanOp::SmoothUnion {
        smooth_union_drop_bound(
            f64::from(ins.blend),
            f64::from(ins.profile),
            f64::from(ins.smooth),
        )
    } else {
        0.0
    };
    if hard == BooleanOp::Union {
        output.union_with(&b.output.terms, drop);
    }

    // Both operands remain evaluation dependencies even when only the left
    // operand bounds output support (cutter/intersection surfaces can affect
    // the field inside the left domain).
    let influence_reach = match op {
        BooleanOp::SmoothUnion | BooleanOp::SmoothSubtract | BooleanOp::SmoothIntersect => {
            smooth_boolean_influence_bound(f64::from(ins.blend), f64::from(ins.smooth))
        }
        _ => 0.0,
    };
    influence.union_with(&b.influence.terms, influence_reach);
    ValueBound {
        core,
        output,
        influence,
    }
}

fn combine_emboss(a: ValueBound, b: &ValueBound, ins: &InstructionEntry) -> ValueBound {
    let ValueBound {
        core,
        mut output,
        mut influence,
    } = a;
    let strength = f64::from(ins.blend);
    if strength > 0.0 {
        // shape = smooth_intersect(base-strength, target) >= base-strength;
        // the outer smooth union can lower by at most its profile drop.
        let outer_drop = smooth_union_drop_bound(
            f64::from(ins.profile),
            f64::from(ins.idx),
            f64::from(ins.smooth),
        );
        output.add_deficit(strength + outer_drop);
    }

    let outer = smooth_boolean_influence_bound(f64::from(ins.profile), f64::from(ins.smooth));
    let inner = smooth_boolean_influence_bound(f64::from(ins.aux1), f64::from(ins.aux2));
    influence.union_with(&b.influence.terms, strength.abs() + outer + inner);
    ValueBound {
        core,
        output,
        influence,
    }
}

#[derive(Copy, Clone, Debug)]
struct Aabb64 {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb64 {
    fn from_prim(p: &PrimIR) -> Self {
        Self {
            min: p.bbox_min.map(f64::from),
            max: p.bbox_max.map(f64::from),
        }
    }

    fn inflate(&mut self, pad: f64) {
        for a in 0..3 {
            self.min[a] -= pad;
            self.max[a] += pad;
        }
    }

    fn union(&mut self, other: Self) {
        for a in 0..3 {
            self.min[a] = self.min[a].min(other.min[a]);
            self.max[a] = self.max[a].max(other.max[a]);
        }
    }

    fn to_f32(self) -> Option<Aabb32> {
        if !(0..3).all(|a| {
            self.min[a].is_finite() && self.max[a].is_finite() && self.min[a] <= self.max[a]
        }) {
            return None;
        }
        Some(Aabb32 {
            min: [
                floor_to_f32(self.min[0]),
                floor_to_f32(self.min[1]),
                floor_to_f32(self.min[2]),
            ],
            max: [
                ceil_to_f32(self.max[0]),
                ceil_to_f32(self.max[1]),
                ceil_to_f32(self.max[2]),
            ],
        })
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
        if let Some(gain) = constructed_box_sublevel_gain(term, p, scopes, instructions)? {
            let (inner, outer) = term.scope_path.split_last().unwrap();
            aabb = expand_through_path(aabb, std::slice::from_ref(inner), scopes)
                .ok_or("scope slot index out of range")?;
            aabb.inflate(pad * gain);
            return expand_through_path(aabb, outer, scopes).ok_or("scope slot index out of range");
        }
        aabb.inflate(pad);
    }
    expand_through_path(aabb, &term.scope_path, scopes).ok_or("scope slot index out of range")
}

/// The first Box taper constructs unit-normal walls before rounding instead
/// of warping an already-rounded field. Its positive sublevels therefore
/// grow AFTER that retained innermost scope. The descriptor belongs to the
/// eval occurrence; the shared primitive's distance lanes stay unchanged.
fn constructed_box_sublevel_gain(
    term: &Term,
    prim: &PrimIR,
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> Result<Option<f64>, &'static str> {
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
    Ok(Some(gain))
}

/// Map a leaf box through its captured scope path, walking the slots in place
/// in the scope table. `None` when a slot is outside the table.
fn expand_through_path(
    aabb: Aabb64,
    scope_path: &[usize],
    scopes: &[ScopeEntry],
) -> Option<Aabb64> {
    if scope_path.iter().any(|&slot| slot >= scopes.len()) {
        return None;
    }
    let path = scope_path.iter().map(|&slot| &scopes[slot]);
    let (min, max, _) = expand_box_for_scope_path(aabb.min, aabb.max, path, false);
    Some(Aabb64 { min, max })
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
        if let Some(gain) = constructed_box_sublevel_gain(term, p, scopes, instructions)? {
            let (inner, outer) = term.scope_path.split_last().unwrap();
            aabb = expand_through_path(aabb, std::slice::from_ref(inner), scopes)
                .ok_or("fallback scope slot index out of range")?;
            aabb.inflate(world_pad * gain);
            return expand_through_path(aabb, outer, scopes)
                .ok_or("fallback scope slot index out of range");
        }
    }
    aabb.inflate(world_pad);
    expand_through_path(aabb, &term.scope_path, scopes)
        .ok_or("fallback scope slot index out of range")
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

/// Derive expression-aware bounds from the canonical compiled tape.
#[must_use]
pub fn analyze_bounds(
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
            // The complete Phi is a single source occurrence at its lift.
            // Internal scalar registers have no independent spatial owners.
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
                    sublevel_rounding *= N_WAY_SUBLEVEL_ROUNDING;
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
                all_leaves.extend(regs[dst].core.terms.iter().cloned());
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
                let a = take_left(&mut regs, dst, src_a, src_b);
                regs[dst] = combine_boolean(a, &regs[src_b], boolean, ins);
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
                let a = take_left(&mut regs, dst, src_a, src_b);
                regs[dst] = combine_boolean(a, &regs[src_b], BooleanOp::Union, ins);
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
                let a = take_left(&mut regs, dst, src_a, src_b);
                regs[dst] = combine_emboss(a, &regs[src_b], ins);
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
                b.add_deficit(f64::from(ins.aux2).max(0.0));
                // `b` is already its own copy, so the left operand may move
                // even when both operands read one register.
                let a = if dst == src_a {
                    std::mem::take(&mut regs[src_a])
                } else {
                    regs[src_a].clone()
                };
                regs[dst] = combine_boolean(a, &b, boolean, ins);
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
                if dst != src_a {
                    regs[dst] = regs[src_a].clone();
                }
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
                if dst != src {
                    regs[dst] = regs[src].clone();
                }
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
                    if value.core.terms.is_empty() {
                        invalid = Some("undefined N-way source");
                        break;
                    }
                    joined.core.union_with(&value.core.terms, 0.0);
                    joined.output.union_with(&value.output.terms, 0.0);
                    joined.influence.union_with(&value.influence.terms, 0.0);
                }
                if invalid.is_some() {
                    break;
                }
                if count > 1 && ins.blend >= HARD_BLEND_FLOOR {
                    let width = f64::from(ins.blend);
                    joined
                        .output
                        .add_deficit(encoded_union_n_drop_bound(ins.blend, count));
                    sublevel_rounding *= N_WAY_SUBLEVEL_ROUNDING;
                    joined.influence.add_deficit(2.0 * width);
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
        for term in &mut root.output.terms {
            term.deficit *= sublevel_rounding;
        }
    }
    result.stats.max_output_deficit = root
        .output
        .terms
        .iter()
        .map(|t| ceil_to_f32(t.deficit))
        .fold(0.0, f32::max);
    result.stats.max_influence_deficit = root
        .influence
        .terms
        .iter()
        .map(|t| t.deficit as f32)
        .fold(0.0, f32::max);
    result.stats.output_terms = root.output.terms.len() as u32;
    result.stats.influence_terms = root.influence.terms.len() as u32;

    if let Some(reason) = invalid {
        result.quality = BoundQuality::Invalid;
        result.stats.invalid_reason = Some(reason);
        return result;
    }

    let computed = (|| -> Result<(), &'static str> {
        result.core = materialize_terms(&root.core.terms, prims, scopes, instructions)?;
        result.output = materialize_terms(&root.output.terms, prims, scopes, instructions)?;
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
            &root.influence.terms,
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
        // A finite f64 construction can overflow during directed f32
        // narrowing. New copy tapes must certify the actual published boxes,
        // including every occurrence and the diagnostic fallback, before a
        // LOCAL representation can hide the world overflow.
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

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MeshGridRef, ObjectId};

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

    fn eval(prim: i32, dst: i32) -> InstructionEntry {
        InstructionEntry {
            op_type: eas3l_schema::opcodes::OP_EVAL_PRIM as i32,
            idx: prim,
            dst,
            ..Default::default()
        }
    }

    fn boolean(op: BooleanOp, a: i32, b: i32, blend: f32) -> InstructionEntry {
        InstructionEntry {
            op_type: if blend > 0.0 {
                eas3l_schema::opcodes::OP_BOOLEAN as i32
            } else {
                eas3l_schema::opcodes::OP_HARD_BOOLEAN as i32
            },
            idx: op as i32,
            blend,
            profile: 0.0,
            dst: a,
            src_a: a,
            src_b: b,
            ..Default::default()
        }
    }

    fn emit_balanced_smooth_union(
        tape: &mut Vec<InstructionEntry>,
        first_prim: i32,
        count: i32,
        dst: i32,
    ) {
        if count == 1 {
            tape.push(eval(first_prim, dst));
            return;
        }
        let left_count = count / 2;
        emit_balanced_smooth_union(tape, first_prim, left_count, dst);
        emit_balanced_smooth_union(tape, first_prim + left_count, count - left_count, dst + 1);
        tape.push(boolean(BooleanOp::SmoothUnion, dst, dst + 1, 1.0));
    }

    #[test]
    fn anisotropic_smooth_union_converts_field_drop_to_world_pad() {
        let p = prim([-8.01, -1.01, -1.01], [8.01, 1.01, 1.01], 0.125);
        let tape = vec![
            eval(0, 0),
            eval(1, 1),
            boolean(BooleanOp::SmoothUnion, 0, 1, 1.0),
        ];
        let got = analyze_bounds(&[p.clone(), p], &tape, &[]);
        assert_eq!(got.quality, BoundQuality::ExactRules);
        // L2 drop k/4 divided by fidelity 1/8 => 2 world units.
        assert!(got.output.max[0] >= 10.01, "{:?}", got.output);
        assert!(got.output.min[0] <= -10.01, "{:?}", got.output);
    }

    #[test]
    fn nested_smooth_union_accumulates_per_path() {
        let ps = vec![
            prim([-1.01; 3], [1.01; 3], 1.0),
            prim([-1.01; 3], [1.01; 3], 1.0),
            prim([-1.01; 3], [1.01; 3], 1.0),
            prim([-1.01; 3], [1.01; 3], 1.0),
        ];
        let tape = vec![
            eval(0, 0),
            eval(1, 1),
            boolean(BooleanOp::SmoothUnion, 0, 1, 1.0),
            eval(2, 1),
            eval(3, 2),
            boolean(BooleanOp::SmoothUnion, 1, 2, 1.0),
            boolean(BooleanOp::SmoothUnion, 0, 1, 1.0),
        ];
        let got = analyze_bounds(&ps, &tape, &[]);
        // Two balanced L2 levels => 2*(k/4) = 0.5.
        assert!(got.output.max[0] >= 1.51, "{:?}", got.output);
        assert_eq!(got.stats.max_output_deficit, 0.5);
    }

    #[test]
    fn balanced_32_way_smooth_union_accumulates_all_five_levels() {
        let ps = vec![prim([-1.01; 3], [1.01; 3], 1.0); 32];
        let mut tape = Vec::new();
        emit_balanced_smooth_union(&mut tape, 0, 32, 0);

        let got = analyze_bounds(&ps, &tape, &[]);

        assert_eq!(got.quality, BoundQuality::ExactRules);
        // Five balanced L2 levels, each lowering equal inputs by k/4.
        assert_eq!(got.stats.max_output_deficit, 1.25);
        assert!(got.output.max[0] >= 2.26, "{:?}", got.output);
        assert!(got.output.min[0] <= -2.26, "{:?}", got.output);
        assert_eq!(got.stats.output_terms, 32);
    }

    #[test]
    fn array_scope_materializes_after_field_deficit_inflation() {
        let mut array = ScopeEntry {
            kind: ScopeKind::Array,
            origin: [0.0; 3],
            axis_x: [2.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0],
            axis_z: [0.0, 0.0, 1.0],
            flags: 3,
            flip_flags: 0,
            blend_radius: 0.0,
            array_smooth: 0.4,
            pad5: 0,
        };
        let tape = vec![
            InstructionEntry {
                op_type: eas3l_schema::opcodes::OP_PUSH_POINT as i32,
                ..Default::default()
            },
            InstructionEntry {
                op_type: eas3l_schema::opcodes::OP_ARRAY as i32,
                idx: 0,
                ..Default::default()
            },
            eval(0, 0),
            InstructionEntry {
                op_type: eas3l_schema::opcodes::OP_POP_POINT as i32,
                ..Default::default()
            },
        ];

        let got = analyze_bounds(
            &[prim([-1.01; 3], [1.01; 3], 1.0)],
            &tape,
            std::slice::from_ref(&array),
        );
        assert_eq!(got.quality, BoundQuality::ExactRules);
        // Three equal candidates lower by k/3 before the translation.
        // The array mapping adds its own geometric guard of 0.01.
        let drop = f64::from(array.array_smooth) / 3.0;
        assert!((drop..drop + 0.00001).contains(&f64::from(got.stats.max_output_deficit)));
        assert!((5.02 + drop..5.021 + drop).contains(&f64::from(got.output.max[0])));
        assert!((-1.021 - drop..=-1.02 - drop).contains(&f64::from(got.output.min[0])));
        assert_eq!(got.stats.max_influence_deficit, 2.0 * array.array_smooth);

        // The folded Array only calls its projection above the encoded floor.
        // Complete-field N-way tapes use the inclusive test in field_array.rs.
        for width in [
            HARD_BLEND_FLOOR.next_down(),
            HARD_BLEND_FLOOR,
            HARD_BLEND_FLOOR.next_up(),
        ] {
            let boundary = ScopeEntry {
                array_smooth: width,
                ..array.clone()
            };
            let bounds = analyze_bounds(&[prim([-1.0; 3], [1.0; 3], 1.0)], &tape, &[boundary]);
            assert_eq!(
                bounds.stats.max_output_deficit > 0.0,
                width > HARD_BLEND_FLOOR
            );
        }

        // The tape's active scope path, not every slot in the table, is the
        // authority. An unused far-away slot must not move this leaf.
        array.axis_x = [1000.0, 0.0, 0.0];
        let got_with_unused_slot = analyze_bounds(
            &[prim([-1.01; 3], [1.01; 3], 1.0)],
            &tape,
            &[
                ScopeEntry {
                    axis_x: [2.0, 0.0, 0.0],
                    ..array.clone()
                },
                array,
            ],
        );
        assert_eq!(got.output, got_with_unused_slot.output);
    }

    #[test]
    fn n_way_rounding_at_a_large_parent_sublevel_survives_world_translation() {
        // The input lies on the parent's zero surface after rounding the
        // complete N-way field. Its 0.5 drop exceeds the exact-real 3/7.
        let input = 4_194_305.0_f32;
        let parent_level = input - 3.0 / 7.0;
        assert_eq!(input - parent_level, 0.5);
        let tape = [
            eval(0, 0),
            InstructionEntry {
                op_type: Opcode::SmoothUnionN as i32,
                idx: 7,
                blend: 1.0,
                ..Default::default() // all seven selectors refer to register zero
            },
            boolean(BooleanOp::SmoothUnion, 0, 0, 4.0 * parent_level),
        ];
        // Move the child's face to -parent_level so outward rounding at the
        // world-space face alone cannot hide the missing field-space ULP.
        let p = prim([-parent_level - 2.0; 3], [-parent_level; 3], 1.0);
        let got = analyze_bounds(&[p], &tape, &[]);
        assert_eq!(got.quality, BoundQuality::ExactRules);
        assert!(got.output.max[0] >= 0.5, "{:?}", got.output);
        assert!(
            got.fallback_output.max[0] >= 0.5,
            "{:?}",
            got.fallback_output
        );
    }

    #[test]
    fn difference_output_ignores_far_cutter_but_influence_keeps_it() {
        let ps = vec![
            prim([-1.01; 3], [1.01; 3], 1.0),
            prim([99.0, -1.0, -1.0], [101.0, 1.0, 1.0], 1.0),
        ];
        let tape = vec![
            eval(0, 0),
            eval(1, 1),
            boolean(BooleanOp::Subtract, 0, 1, 0.0),
        ];
        let got = analyze_bounds(&ps, &tape, &[]);
        assert_eq!(
            got.output,
            Aabb32 {
                min: [-1.01; 3],
                max: [1.01; 3]
            }
        );
        assert!(got.per_prim_influence[1].unwrap().min[0] >= 99.0);
    }

    fn constructed_taper_scope(amount: f32, ox: f64) -> ScopeEntry {
        ScopeEntry {
            kind: ScopeKind::Taper,
            origin: [ox, 0.0, 0.0],
            axis_x: [1.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0],
            axis_z: [0.0, 0.0, 1.0],
            flags: 2,
            flip_flags: 4.0_f32.to_bits() as i32,
            blend_radius: amount,
            array_smooth: -1.0,
            pad5: 1.0_f32.to_bits() as i32,
        }
    }

    fn constructed_box() -> PrimIR {
        let mut p = prim([-1.0; 3], [1.0; 3], 1.0);
        p.prim_type = eas3l_schema::primitives::PRIM_BOX;
        p.rounding = 0.14;
        p
    }

    fn constructed_eval(dst: i32, gain: f32) -> InstructionEntry {
        InstructionEntry {
            pad0: 3,
            blend: 0.6,
            profile: -0.4,
            aux2: gain,
            ..eval(0, dst)
        }
    }

    fn contains(aabb: Aabb32, p: [f64; 3]) -> bool {
        (0..3).all(|a| p[a] >= f64::from(aabb.min[a]) && p[a] <= f64::from(aabb.max[a]))
    }

    #[test]
    fn constructed_box_deficits_follow_the_occurrence_and_native_cap_field() {
        let mut p = constructed_box();
        p.profile = 1.0;
        let slope = 0.4_f64;
        let length = (1.0 + slope * slope).sqrt();
        let gamma = (1.0 + 2.0 * slope / length).sqrt();
        let clamp_bound = (1.0 + 2.0 * (length + slope).powi(2)).sqrt();
        let gain = ceil_to_f32(gamma * clamp_bound);
        let mut tape = vec![
            InstructionEntry {
                op_type: Opcode::PushPoint as i32,
                ..Default::default()
            },
            InstructionEntry {
                op_type: Opcode::Taper as i32,
                aux1: 1.0,
                ..Default::default()
            },
            constructed_eval(0, gain),
            InstructionEntry {
                op_type: Opcode::PopPoint as i32,
                ..Default::default()
            },
            eval(0, 1), // The SAME primitive occurs once without construction.
            boolean(BooleanOp::SmoothUnion, 0, 1, 0.4),
        ];
        let scopes = [constructed_taper_scope(0.8, 0.0)];
        let got = analyze_bounds(std::slice::from_ref(&p), &tape, &scopes);
        assert_eq!(got.quality, BoundQuality::ExactRules);
        let point = [0.0, 0.0, 1.11];
        let constructed = eas3l_sdf::primitives::sd_tapered_box(
            point,
            [1.0; 3],
            0.14,
            1.0,
            0.0,
            2,
            [0.6, -0.4, 0.0, 0.0],
        );
        let ordinary = eas3l_sdf::primitives::sd_box(point, [1.0; 3], 0.14, 1.0, 0.0);
        let field = eas3l_sdf::booleans::apply_boolean_with_profile(
            constructed,
            ordinary,
            eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION,
            0.4,
            0.0,
            0.0,
        );
        assert!(field < 0.0, "regression point must be solid: {field}");
        assert!(contains(got.output, point));
        assert!(contains(got.fallback_output, point));
        assert!(contains(got.per_eval_influence[2].unwrap(), point));
        assert!(
            got.per_eval_influence[2].unwrap().max[2] > got.per_eval_influence[4].unwrap().max[2]
        );
        assert_eq!(
            got,
            super::reference::analyze_bounds_reference(std::slice::from_ref(&p), &tape, &scopes)
        );
        // The pre-construction spatial rule clips this actual solid point.
        tape[2].pad0 = 0;
        let old = analyze_bounds(&[p], &tape, &scopes);
        assert!(!contains(old.output, point));
    }

    #[test]
    fn constructed_round_world_pad_follows_taper_before_an_outer_array() {
        let p = constructed_box();
        let array = ScopeEntry {
            kind: ScopeKind::Array,
            axis_x: [2.0, 0.0, 0.0],
            flags: 2,
            ..constructed_taper_scope(0.0, 0.0)
        };
        let scopes = [array, constructed_taper_scope(0.8, 3.0)];
        let term = Term {
            prim_idx: 0,
            eval_instr: 0,
            scope_path: vec![0, 1],
            deficit: 0.3,
        };
        let mut instruction = constructed_eval(0, 1.0);
        instruction.smooth = 3.0;
        let instructions = [instruction];
        let got =
            materialize_term(&term, std::slice::from_ref(&p), &scopes, &instructions).unwrap();
        let fallback = materialize_term_with_world_pad(
            &term,
            0.3,
            std::slice::from_ref(&p),
            &scopes,
            &instructions,
        )
        .unwrap();
        assert_eq!(got.to_f32(), fallback.to_f32());
        let point = [4.72, 0.0, 0.93]; // second array copy of a native sublevel point
        let distance = eas3l_sdf::primitives::sd_tapered_box(
            [point[0] - 2.0, point[1], point[2]],
            [1.0; 3],
            0.14,
            0.0,
            0.0,
            2,
            [0.6, -0.4, 3.0, 0.0],
        );
        assert!(
            distance > 0.0 && distance < 0.3,
            "native sublevel point: {distance}"
        );
        assert!(contains(got.to_f32().unwrap(), point));
        instruction.pad0 = 0;
        let old = materialize_term(&term, &[p], &scopes, &[instruction])
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(
            !contains(old, point),
            "old pre-taper padding unexpectedly covers witness"
        );
    }

    #[test]
    fn constructed_pointed_box_padding_avoids_inverse_warp_explosion() {
        let p = constructed_box();
        let term = Term {
            prim_idx: 0,
            eval_instr: 0,
            scope_path: vec![0],
            deficit: 0.3,
        };
        let scopes = [constructed_taper_scope(0.99, 0.0)];
        let instructions = [constructed_eval(0, 1.0)];
        let got = materialize_term(&term, &[p], &scopes, &instructions)
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(got.min.into_iter().all(|v| v >= -1.4));
        assert!(got.max.into_iter().all(|v| v <= 1.4));
    }

    #[test]
    fn constructed_box_positive_deficits_require_valid_gain_and_scope() {
        let p = constructed_box();
        let term = Term {
            prim_idx: 0,
            eval_instr: 0,
            scope_path: vec![0],
            deficit: 0.3,
        };
        let scopes = [constructed_taper_scope(0.8, 0.0)];
        for gain in [0.0, 0.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                materialize_term(
                    &term,
                    std::slice::from_ref(&p),
                    &scopes,
                    &[constructed_eval(0, gain)]
                )
                .err(),
                Some("constructed Box has invalid sublevel gain")
            );
        }
        let term = Term {
            scope_path: vec![],
            ..term
        };
        assert_eq!(
            materialize_term(&term, &[p], &scopes, &[constructed_eval(0, 1.0)]).err(),
            Some("constructed Box is missing its Taper scope")
        );
    }
}
