//! The per-point skip for cutters that carry an Array or a Mirror.
//!
//! The compiler brackets a subtract whose target has no modifier of its own
//! with `OP_BOOL_SCOPE` (`compile/prefix.rs::start_binary`): a walk whose
//! point lies outside the target's box sits the bracket out. A target with
//! scopes of its own opens with an ordinary point push instead, so every walk
//! evaluates it wherever the binner's tile mask keeps it: all the copies of
//! every arrayed cutter of an engine block, at every step that walks the tape.
//!
//! [`bracket_replicated_cutters`] gives those targets the same skip without
//! adding an instruction. The target's leading `OP_PUSH_POINT` becomes the
//! `OP_BOOL_SCOPE`, which both VMs run as that push when they do not skip:
//!
//! ```text
//! PUSH  ARRAY EVAL(t) POP JOIN(subtract)      compiled
//! SCOPE ARRAY EVAL(t) POP JOIN(subtract)      bracketed: idx = 4, pad0 = t
//! ```
//!
//! The skip tests the point the scope receives against primitive `t`'s box.
//! That is sound only where the box is the proven influence of every copy
//! (`ChainBounds::per_prim_influence`, "over all of its tape occurrences"):
//! outside it a masked `t` leaves the field bit for bit as it was, the
//! contract the binner's tile masks already rest on. A legacy box holds one
//! copy. So the pass runs only from the scene build, on a chain whose bounds
//! prove every primitive's influence, and [`replicated_cutter_targets`] lets a
//! consumer that falls back to legacy boxes keep those targets from skipping.
//!
//! Tape length, registers and point-stack depth do not change, so nothing
//! keyed on them moves (the brick gate, the tape cap, the register rung).
//! Only tapes that hold an `OP_ARRAY` are touched: the bake's centre-walk
//! proof and the primitive-patch shapes read mirror-only and scope-free
//! chains by their exact grammar, and already refuse a chain with an Array.

use eas3l_schema::booleans::{BOOL_OP_SMOOTH_SUBTRACT, BOOL_OP_SUBTRACT};
use eas3l_schema::opcodes::{
    OP_ARRAY, OP_BOOLEAN, OP_BOOL_SCOPE, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_MIRROR, OP_POP_POINT,
    OP_PUSH_POINT,
};
use eas3l_schema::tape::InstructionEntry;

/// `CHISEL_ARRAY_CUTTER_SCOPE=0` keeps the compiled tape (the A/B arm and the
/// kill switch). Only the exact value `0` counts. A fresh read on every call;
/// the scene build reads it once per chain.
#[must_use]
pub fn array_cutter_scope_allowed() -> bool {
    std::env::var_os("CHISEL_ARRAY_CUTTER_SCOPE").is_none_or(|v| v != std::ffi::OsStr::new("0"))
}

fn is(ins: &InstructionEntry, op: u32) -> bool {
    ins.op_type == op as i32
}

/// A point push exactly as the compiler emits it: nothing rides on it.
fn plain_push(ins: &InstructionEntry) -> bool {
    *ins == InstructionEntry {
        op_type: OP_PUSH_POINT as i32,
        ..Default::default()
    }
}

/// The replicated target that ends just before the join at `join_at`:
/// `(PUSH (MIRROR | ARRAY)){n} EVAL POP{n}` with `n >= 1`, and nothing else.
/// Returns where it starts and its one primitive evaluation.
fn replicated_target(
    tape: &[InstructionEntry],
    join_at: usize,
    prim_count: usize,
) -> Option<(usize, InstructionEntry)> {
    let pops = tape[..join_at]
        .iter()
        .rev()
        .take_while(|ins| is(ins, OP_POP_POINT))
        .count();
    let len = pops.checked_mul(3)?.checked_add(1)?;
    if pops == 0 || len > join_at {
        return None;
    }
    let start = join_at - len;
    let (scopes, rest) = tape[start..join_at].split_at(pops * 2);
    let scoped = scopes
        .as_chunks::<2>()
        .0
        .iter()
        .all(|[push, fold]| plain_push(push) && (is(fold, OP_MIRROR) || is(fold, OP_ARRAY)));
    let eval = rest[0];
    let evaluates = is(&eval, OP_EVAL_PRIM)
        && usize::try_from(eval.idx).is_ok_and(|prim| prim < prim_count)
        && eval.dst >= 0;
    (scoped && evaluates).then_some((start, eval))
}

/// Turn the leading point push of every replicated subtract target into the
/// `OP_BOOL_SCOPE` that lets a walk outside the target's box sit the whole
/// bracket out. Returns how many targets were bracketed.
///
/// A target qualifies when
/// - the tape folds an Array somewhere (see the module note),
/// - it is `(PUSH (MIRROR | ARRAY)){n} EVAL POP{n}` right before its join,
/// - the join is a hard or smooth subtract of that evaluation from an
///   accumulator it also writes, so the accumulator was complete before the
///   target began (a target-first join evaluates its source after),
/// - no Array's neighbour list is pending at the push: the first Array after
///   it then never defers to its primitive, whatever precedes it
///   (`domain_ops/array.rs::stacks_here` looks at the op before an Array only
///   while a list is pending).
///
/// The caller owns the proof that every primitive's box is its influence.
pub fn bracket_replicated_cutters(tape: &mut [InstructionEntry], prim_count: usize) -> usize {
    if !tape.iter().any(|ins| is(ins, OP_ARRAY)) {
        return 0;
    }
    // Whether an Array's neighbour list may be pending when each op runs.
    let mut pending = Vec::with_capacity(tape.len());
    let mut listed = false;
    for ins in tape.iter() {
        pending.push(listed);
        if is(ins, OP_ARRAY) {
            listed = true;
        } else if is(ins, OP_EVAL_PRIM) {
            listed = false;
        }
    }
    let mut bracketed = 0;
    for join_at in 1..tape.len() {
        let join = tape[join_at];
        let hard = is(&join, OP_HARD_BOOLEAN) && join.idx == BOOL_OP_SUBTRACT as i32;
        let smooth = is(&join, OP_BOOLEAN) && join.idx == BOOL_OP_SMOOTH_SUBTRACT as i32;
        if !(hard || smooth) {
            continue;
        }
        let Some((start, eval)) = replicated_target(tape, join_at, prim_count) else {
            continue;
        };
        if pending[start]
            || join.src_b != eval.dst
            || join.src_a == eval.dst
            || join.dst != join.src_a
            || join.src_a < 0
        {
            continue;
        }
        tape[start] = InstructionEntry {
            op_type: OP_BOOL_SCOPE as i32,
            // Everything after the scope up to and including the join.
            idx: (join_at - start) as i32,
            blend: if smooth { join.blend } else { 0.0 },
            // The subtract flag of the compiler's own bracket.
            profile: 1.0,
            smooth: if smooth { join.smooth } else { 0.0 },
            pad0: eval.idx,
            src_a: join.src_a,
            ..Default::default()
        };
        bracketed += 1;
    }
    bracketed
}

/// The primitives whose cutter bracket covers their own Array or Mirror
/// folds: an `OP_BOOL_SCOPE` followed by a fold instead of its target's
/// evaluation. Their skip needs a box that holds every copy.
pub fn replicated_cutter_targets(tape: &[InstructionEntry]) -> impl Iterator<Item = usize> + '_ {
    tape.windows(2).filter_map(|pair| {
        (is(&pair[0], OP_BOOL_SCOPE) && (is(&pair[1], OP_MIRROR) || is(&pair[1], OP_ARRAY)))
            .then(|| usize::try_from(pair[0].pad0).ok())
            .flatten()
    })
}

#[cfg(test)]
#[path = "cutter_scope_tests.rs"]
mod tests;
