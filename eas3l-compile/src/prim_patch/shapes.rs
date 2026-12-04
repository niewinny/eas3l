//! The three chain shapes a primitive patch can keep topology on: the strict
//! hard-difference leaf, the flat difference and the flat union.

use crate::ir::{ChainIR, ChainKind};

/// Prove the exact compiled/dataflow shape
/// `base - leaf_1 - leaf_2 - ... - leaf_n` and return the minuend primitive
/// index. Both the tape and the canonical modifier ranges are checked, so an
/// inert/hidden structural modifier cannot accidentally qualify through a
/// coincidentally similar tape.
#[must_use]
pub fn strict_hard_difference_leaf_chain(chain: &ChainIR) -> Option<usize> {
    use eas3l_schema::opcodes::{OP_BOOL_SCOPE, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_POP_POINT};

    let prim_count = chain.prims.len();
    if chain.kind != ChainKind::Chain
        || prim_count < 2
        || chain.truncated
        || !chain.scopes.is_empty()
        || !chain.mirror_slots.is_empty()
        || chain.instructions.len() != 1 + (prim_count - 1) * 4
        || chain.modifiers.len() != prim_count - 1
        || chain.modifier_ranges.len() != prim_count
    {
        return None;
    }

    let first = chain.instructions[0];
    if first.op_type != OP_EVAL_PRIM as i32
        || first.idx < 0
        || first.idx as usize >= prim_count
        || first.dst < 0
        || first.dst as usize >= eas3l_schema::limits::MAX_EVAL_REGISTERS
    {
        return None;
    }
    let base_idx = first.idx as usize;
    let accumulator = first.dst;

    // Canonical modifier grouping must contain exactly the base's N-1 direct
    // leaf subtracts and no modifier range on any cutter.
    let mut range_cursor = 0usize;
    let mut modifier_cutters = vec![false; prim_count];
    for (source_idx, &(start, count)) in chain.modifier_ranges.iter().enumerate() {
        if start != range_cursor || start.checked_add(count)? > chain.modifiers.len() {
            return None;
        }
        if source_idx == base_idx {
            if count != prim_count - 1 {
                return None;
            }
        } else if count != 0 {
            return None;
        }
        for m in &chain.modifiers[start..start + count] {
            let effective_hard_subtract = match m.operation as u32 {
                eas3l_schema::booleans::BOOL_OP_SUBTRACT => true,
                eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT => {
                    m.blend < eas3l_schema::booleans::HARD_BLEND_FLOOR
                }
                _ => false,
            };
            let modifier_floats_finite = [
                m.blend,
                m.blend_profile,
                m.blend_smooth,
                m.emboss_radius,
                m.emboss_inner_radius,
                m.emboss_inner_profile,
                m.emboss_inner_smooth,
                m.material_blend,
            ]
            .iter()
            .all(|v| v.is_finite());
            if m.modifier_type != eas3l_schema::modifiers::MOD_BOOLEAN as i32
                || m.source_idx != base_idx as i32
                || m.target_idx < 0
                || m.target_idx as usize >= prim_count
                || m.target_idx as usize == base_idx
                || !effective_hard_subtract
                || m.emboss_radius != 0.0
                || m.slot_entry.is_some()
                || !m.fence_entries.is_empty()
                || !modifier_floats_finite
            {
                return None;
            }
            let target = m.target_idx as usize;
            if std::mem::replace(&mut modifier_cutters[target], true) {
                return None;
            }
        }
        range_cursor += count;
    }
    if range_cursor != chain.modifiers.len()
        || modifier_cutters
            .iter()
            .enumerate()
            .any(|(i, &is_cutter)| (i != base_idx) != is_cutter)
    {
        return None;
    }

    let mut tape_cutters = vec![false; prim_count];
    for chunk in chain.instructions[1..].as_chunks::<4>().0 {
        let scope = chunk[0];
        let eval = chunk[1];
        let pop = chunk[2];
        let join = chunk[3];
        let cutter_idx = eval.idx;
        let exact_leaf_subtract = scope.op_type == OP_BOOL_SCOPE as i32
            && scope.idx == 3
            && scope.blend == 0.0
            && scope.profile == 1.0
            && scope.smooth.is_finite()
            && eval.op_type == OP_EVAL_PRIM as i32
            && cutter_idx >= 0
            && (cutter_idx as usize) < prim_count
            && scope.pad0 == cutter_idx
            && scope.src_a == accumulator
            && eval.dst >= 0
            && (eval.dst as usize) < eas3l_schema::limits::MAX_EVAL_REGISTERS
            && eval.dst != accumulator
            && pop.op_type == OP_POP_POINT as i32
            && join.op_type == OP_HARD_BOOLEAN as i32
            && join.idx == eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32
            && join.src_a == accumulator
            && join.src_b == eval.dst
            && join.dst == accumulator;
        if !exact_leaf_subtract {
            return None;
        }
        let cutter_idx = cutter_idx as usize;
        if cutter_idx == base_idx || std::mem::replace(&mut tape_cutters[cutter_idx], true) {
            return None;
        }
    }
    if tape_cutters != modifier_cutters {
        return None;
    }

    Some(base_idx)
}

/// Prove the exact compiled/dataflow shape `base − leaf_1 − … − leaf_n`
/// where every leaf is a hard OR a smooth subtract — the same four-op
/// bracket per leaf as [`strict_hard_difference_leaf_chain`] (scope, eval,
/// pop, join), with a smooth leaf carrying its blend on the scope and an
/// `OP_BOOLEAN{SMOOTH_SUBTRACT}` join — and return the minuend index. A
/// strictly hard chain also satisfies this; callers try the strict
/// recognizer first because only it may prepare sparsely.
#[must_use]
pub fn flat_difference_leaf_chain(chain: &ChainIR) -> Option<usize> {
    use eas3l_schema::opcodes::{
        OP_BOOLEAN, OP_BOOL_SCOPE, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_POP_POINT,
    };

    let prim_count = chain.prims.len();
    if chain.kind != ChainKind::Chain
        || prim_count < 2
        || chain.truncated
        || chain.mix.is_some()
        || !chain.scopes.is_empty()
        || !chain.mirror_slots.is_empty()
        || chain.instructions.len() != 1 + (prim_count - 1) * 4
        || chain.modifiers.len() != prim_count - 1
        || chain.modifier_ranges.len() != prim_count
    {
        return None;
    }

    let first = chain.instructions[0];
    if first.op_type != OP_EVAL_PRIM as i32
        || first.idx < 0
        || first.idx as usize >= prim_count
        || first.dst < 0
        || first.dst as usize >= eas3l_schema::limits::MAX_EVAL_REGISTERS
    {
        return None;
    }
    let base_idx = first.idx as usize;
    let accumulator = first.dst;

    let mut range_cursor = 0usize;
    let mut modifier_cutters = vec![false; prim_count];
    for (source_idx, &(start, count)) in chain.modifier_ranges.iter().enumerate() {
        if start != range_cursor || start.checked_add(count)? > chain.modifiers.len() {
            return None;
        }
        if source_idx == base_idx {
            if count != prim_count - 1 {
                return None;
            }
        } else if count != 0 {
            return None;
        }
        for m in &chain.modifiers[start..start + count] {
            let subtract_join = matches!(
                m.operation as u32,
                eas3l_schema::booleans::BOOL_OP_SUBTRACT
                    | eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT
            );
            let modifier_floats_finite = [
                m.blend,
                m.blend_profile,
                m.blend_smooth,
                m.emboss_radius,
                m.emboss_inner_radius,
                m.emboss_inner_profile,
                m.emboss_inner_smooth,
                m.material_blend,
            ]
            .iter()
            .all(|v| v.is_finite());
            if m.modifier_type != eas3l_schema::modifiers::MOD_BOOLEAN as i32
                || m.source_idx != base_idx as i32
                || m.target_idx < 0
                || m.target_idx as usize >= prim_count
                || m.target_idx as usize == base_idx
                || !subtract_join
                || m.emboss_radius != 0.0
                // The carve marker compiles the target as a solid hull on
                // another opcode.
                || m.material_blend < 0.0
                || m.slot_entry.is_some()
                || !m.fence_entries.is_empty()
                || !modifier_floats_finite
            {
                return None;
            }
            let target = m.target_idx as usize;
            if std::mem::replace(&mut modifier_cutters[target], true) {
                return None;
            }
        }
        range_cursor += count;
    }
    if range_cursor != chain.modifiers.len()
        || modifier_cutters
            .iter()
            .enumerate()
            .any(|(i, &is_cutter)| (i != base_idx) != is_cutter)
    {
        return None;
    }

    let mut tape_cutters = vec![false; prim_count];
    for chunk in chain.instructions[1..].as_chunks::<4>().0 {
        let scope = chunk[0];
        let eval = chunk[1];
        let pop = chunk[2];
        let join = chunk[3];
        let cutter_idx = eval.idx;
        let bracketed_leaf = scope.op_type == OP_BOOL_SCOPE as i32
            && scope.idx == 3
            && scope.blend.is_finite()
            && scope.blend >= 0.0
            && scope.profile == 1.0
            && scope.smooth.is_finite()
            && eval.op_type == OP_EVAL_PRIM as i32
            && cutter_idx >= 0
            && (cutter_idx as usize) < prim_count
            && scope.pad0 == cutter_idx
            && scope.src_a == accumulator
            && eval.dst >= 0
            && (eval.dst as usize) < eas3l_schema::limits::MAX_EVAL_REGISTERS
            && eval.dst != accumulator
            && pop.op_type == OP_POP_POINT as i32
            && join.src_a == accumulator
            && join.src_b == eval.dst
            && join.dst == accumulator;
        let hard_join = join.op_type == OP_HARD_BOOLEAN as i32
            && join.idx == eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32
            && scope.blend == 0.0;
        let smooth_join = join.op_type == OP_BOOLEAN as i32
            && join.idx == eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT as i32
            && join.blend.is_finite()
            && join.blend > 0.0
            && join.blend == scope.blend
            && join.profile.is_finite()
            && join.smooth.is_finite();
        if !(bracketed_leaf && (hard_join || smooth_join)) {
            return None;
        }
        let cutter_idx = cutter_idx as usize;
        if cutter_idx == base_idx || std::mem::replace(&mut tape_cutters[cutter_idx], true) {
            return None;
        }
    }
    if tape_cutters != modifier_cutters {
        return None;
    }

    Some(base_idx)
}

/// Prove the exact compiled/dataflow shape `base ∪ leaf_1 ∪ … ∪ leaf_n` —
/// every join a hard or smooth UNION of the accumulator with one bare leaf
/// eval — and return the base primitive index. Like
/// [`strict_hard_difference_leaf_chain`] both the tape and the canonical
/// modifier ranges are checked. The two recognizers are disjoint: a chain
/// mixing subtract and union joins satisfies neither.
///
/// Blend, profile and smoothness are free: they live in the join
/// instruction's immediates, which a primitive value patch never touches.
/// A `SMOOTH_UNION` modifier under the hard threshold compiles to the hard
/// join and is accepted through that arm.
#[must_use]
pub fn flat_union_leaf_chain(chain: &ChainIR) -> Option<usize> {
    use eas3l_schema::opcodes::{OP_BOOLEAN, OP_EVAL_PRIM, OP_HARD_BOOLEAN};

    let prim_count = chain.prims.len();
    if chain.kind != ChainKind::Chain
        || prim_count < 2
        || chain.truncated
        || chain.mix.is_some()
        || !chain.scopes.is_empty()
        || !chain.mirror_slots.is_empty()
        || chain.instructions.len() != 1 + (prim_count - 1) * 2
        || chain.modifiers.len() != prim_count - 1
        || chain.modifier_ranges.len() != prim_count
    {
        return None;
    }

    let first = chain.instructions[0];
    if first.op_type != OP_EVAL_PRIM as i32
        || first.idx < 0
        || first.idx as usize >= prim_count
        || first.dst < 0
        || first.dst as usize >= eas3l_schema::limits::MAX_EVAL_REGISTERS
    {
        return None;
    }
    let base_idx = first.idx as usize;
    let accumulator = first.dst;

    let mut range_cursor = 0usize;
    let mut modifier_leaves = vec![false; prim_count];
    for (source_idx, &(start, count)) in chain.modifier_ranges.iter().enumerate() {
        if start != range_cursor || start.checked_add(count)? > chain.modifiers.len() {
            return None;
        }
        if source_idx == base_idx {
            if count != prim_count - 1 {
                return None;
            }
        } else if count != 0 {
            return None;
        }
        for m in &chain.modifiers[start..start + count] {
            let union_join = matches!(
                m.operation as u32,
                eas3l_schema::booleans::BOOL_OP_UNION
                    | eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION
            );
            let modifier_floats_finite = [
                m.blend,
                m.blend_profile,
                m.blend_smooth,
                m.emboss_radius,
                m.emboss_inner_radius,
                m.emboss_inner_profile,
                m.emboss_inner_smooth,
                m.material_blend,
            ]
            .iter()
            .all(|v| v.is_finite());
            if m.modifier_type != eas3l_schema::modifiers::MOD_BOOLEAN as i32
                || m.source_idx != base_idx as i32
                || m.target_idx < 0
                || m.target_idx as usize >= prim_count
                || m.target_idx as usize == base_idx
                || !union_join
                || m.emboss_radius != 0.0
                // A Material Blend below zero is the carve marker: its target
                // compiles as a solid hull on another opcode.
                || m.material_blend < 0.0
                || m.slot_entry.is_some()
                || !m.fence_entries.is_empty()
                || !modifier_floats_finite
            {
                return None;
            }
            let target = m.target_idx as usize;
            if std::mem::replace(&mut modifier_leaves[target], true) {
                return None;
            }
        }
        range_cursor += count;
    }
    if range_cursor != chain.modifiers.len()
        || modifier_leaves
            .iter()
            .enumerate()
            .any(|(i, &is_leaf)| (i != base_idx) != is_leaf)
    {
        return None;
    }

    let mut tape_leaves = vec![false; prim_count];
    for chunk in chain.instructions[1..].as_chunks::<2>().0 {
        let eval = chunk[0];
        let join = chunk[1];
        let leaf_idx = eval.idx;
        let bare_leaf_eval = eval.op_type == OP_EVAL_PRIM as i32
            && leaf_idx >= 0
            && (leaf_idx as usize) < prim_count
            && eval.dst >= 0
            && (eval.dst as usize) < eas3l_schema::limits::MAX_EVAL_REGISTERS
            && eval.dst != accumulator;
        let hard_union = join.op_type == OP_HARD_BOOLEAN as i32
            && join.idx == eas3l_schema::booleans::BOOL_OP_UNION as i32;
        let smooth_union = join.op_type == OP_BOOLEAN as i32
            && join.idx == eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32
            && join.blend.is_finite()
            && join.blend > 0.0
            && join.profile.is_finite()
            && join.smooth.is_finite();
        let exact_leaf_union = bare_leaf_eval
            && (hard_union || smooth_union)
            && join.src_a == accumulator
            && join.src_b == eval.dst
            && join.dst == accumulator;
        if !exact_leaf_union {
            return None;
        }
        let leaf_idx = leaf_idx as usize;
        if leaf_idx == base_idx || std::mem::replace(&mut tape_leaves[leaf_idx], true) {
            return None;
        }
    }
    if tape_leaves != modifier_leaves {
        return None;
    }

    Some(base_idx)
}
