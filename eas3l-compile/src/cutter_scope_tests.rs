use super::*;
use eas3l_schema::booleans::{BOOL_OP_INTERSECT, BOOL_OP_SMOOTH_UNION, BOOL_OP_UNION};
use eas3l_schema::opcodes::OP_TWIST;

fn op(op: u32) -> InstructionEntry {
    InstructionEntry {
        op_type: op as i32,
        ..Default::default()
    }
}

fn push() -> InstructionEntry {
    op(OP_PUSH_POINT)
}

fn pop() -> InstructionEntry {
    op(OP_POP_POINT)
}

fn fold(kind: u32, slot: i32) -> InstructionEntry {
    InstructionEntry {
        idx: slot,
        ..op(kind)
    }
}

fn eval(prim: i32, dst: i32) -> InstructionEntry {
    InstructionEntry {
        idx: prim,
        dst,
        ..op(OP_EVAL_PRIM)
    }
}

fn hard(operation: u32, acc: i32, operand: i32) -> InstructionEntry {
    InstructionEntry {
        idx: operation as i32,
        aux1: 1.0,
        dst: acc,
        src_a: acc,
        src_b: operand,
        ..op(OP_HARD_BOOLEAN)
    }
}

fn smooth(operation: u32, acc: i32, operand: i32) -> InstructionEntry {
    InstructionEntry {
        idx: operation as i32,
        blend: 0.25,
        profile: 2.0,
        smooth: 0.125,
        aux1: 1.0,
        dst: acc,
        src_a: acc,
        src_b: operand,
        ..op(OP_BOOLEAN)
    }
}

/// `host - arrayed cutter`, the form an engine block's bolt holes take.
fn arrayed_cutter(join: InstructionEntry) -> Vec<InstructionEntry> {
    vec![
        eval(0, 0),
        push(),
        fold(OP_ARRAY, 0),
        eval(1, 1),
        pop(),
        join,
    ]
}

fn refused(mut tape: Vec<InstructionEntry>, prims: usize) {
    let before = tape.clone();
    assert_eq!(bracket_replicated_cutters(&mut tape, prims), 0);
    assert_eq!(tape, before);
    assert_eq!(replicated_cutter_targets(&tape).count(), 0);
}

#[test]
fn an_arrayed_hard_cutter_takes_the_scope_in_place_of_its_push() {
    let mut tape = arrayed_cutter(hard(BOOL_OP_SUBTRACT, 0, 1));
    let before = tape.clone();
    assert_eq!(bracket_replicated_cutters(&mut tape, 2), 1);
    assert_eq!(
        tape[1],
        InstructionEntry {
            op_type: OP_BOOL_SCOPE as i32,
            idx: 4,
            blend: 0.0,
            profile: 1.0,
            smooth: 0.0,
            pad0: 1,
            src_a: 0,
            ..Default::default()
        }
    );
    // Same length, and every other instruction as compiled.
    assert_eq!(tape.len(), before.len());
    assert_eq!(tape[0], before[0]);
    assert_eq!(tape[2..], before[2..]);
    assert_eq!(replicated_cutter_targets(&tape).collect::<Vec<_>>(), [1]);
    // A second pass finds nothing left to bracket.
    let once = tape.clone();
    assert_eq!(bracket_replicated_cutters(&mut tape, 2), 0);
    assert_eq!(tape, once);
}

#[test]
fn a_smooth_cutter_carries_its_blend_window_on_the_scope() {
    let mut tape = arrayed_cutter(smooth(BOOL_OP_SMOOTH_SUBTRACT, 0, 1));
    assert_eq!(bracket_replicated_cutters(&mut tape, 2), 1);
    let scope = tape[1];
    assert_eq!(scope.op_type, OP_BOOL_SCOPE as i32);
    assert_eq!(
        (scope.blend, scope.smooth, scope.profile),
        (0.25, 0.125, 1.0)
    );
    assert_eq!((scope.idx, scope.pad0, scope.src_a), (4, 1, 0));
}

#[test]
fn stacked_arrays_and_mirrors_are_bracketed_from_their_outermost_push() {
    let mut tape = vec![
        eval(0, 0),
        // Two arrays stacked on cutter 1.
        push(),
        fold(OP_ARRAY, 0),
        push(),
        fold(OP_ARRAY, 1),
        eval(1, 1),
        pop(),
        pop(),
        hard(BOOL_OP_SUBTRACT, 0, 1),
        // A mirrored cutter in the same chain.
        push(),
        fold(OP_MIRROR, 2),
        eval(2, 1),
        pop(),
        smooth(BOOL_OP_SMOOTH_SUBTRACT, 0, 1),
    ];
    assert_eq!(bracket_replicated_cutters(&mut tape, 3), 2);
    assert_eq!(
        (tape[1].op_type, tape[1].idx, tape[1].pad0),
        (OP_BOOL_SCOPE as i32, 7, 1)
    );
    // The inner push stays a push: the stacked array still finds it there.
    assert_eq!(tape[3], push());
    assert_eq!(
        (tape[9].op_type, tape[9].idx, tape[9].pad0),
        (OP_BOOL_SCOPE as i32, 4, 2)
    );
    assert_eq!(replicated_cutter_targets(&tape).collect::<Vec<_>>(), [1, 2]);
}

#[test]
fn a_chain_without_an_array_keeps_its_tape() {
    // Mirror-only chains keep the grammar the bake's centre-walk proof reads.
    refused(
        vec![
            eval(0, 0),
            push(),
            fold(OP_MIRROR, 0),
            eval(1, 1),
            pop(),
            hard(BOOL_OP_SUBTRACT, 0, 1),
        ],
        2,
    );
}

#[test]
fn only_a_subtract_is_bracketed() {
    // A masked union operand would let a step pass it; an intersect never
    // absorbs the identity.
    refused(arrayed_cutter(hard(BOOL_OP_UNION, 0, 1)), 2);
    refused(arrayed_cutter(hard(BOOL_OP_INTERSECT, 0, 1)), 2);
    refused(arrayed_cutter(smooth(BOOL_OP_SMOOTH_UNION, 0, 1)), 2);
}

#[test]
fn a_target_evaluated_before_its_source_is_left_alone() {
    // Target-first order: the accumulator is not complete at the push.
    refused(
        vec![
            push(),
            fold(OP_ARRAY, 0),
            eval(1, 0),
            pop(),
            eval(0, 1),
            hard(BOOL_OP_SUBTRACT, 1, 0),
        ],
        2,
    );
}

#[test]
fn anything_but_folds_around_one_evaluation_is_left_alone() {
    let join = hard(BOOL_OP_SUBTRACT, 0, 1);
    // A deform in the target.
    refused(
        vec![
            eval(0, 0),
            push(),
            fold(OP_ARRAY, 0),
            push(),
            fold(OP_TWIST, 1),
            eval(1, 1),
            pop(),
            pop(),
            join,
        ],
        2,
    );
    // A push that carries a payload.
    let mut loaded = arrayed_cutter(join);
    loaded[1].aux1 = 1.0;
    refused(loaded, 2);
    // The join reads another register than the target's.
    refused(arrayed_cutter(hard(BOOL_OP_SUBTRACT, 0, 2)), 2);
    // The join does not write its accumulator back.
    let mut elsewhere = arrayed_cutter(join);
    elsewhere[5].dst = 2;
    refused(elsewhere, 2);
    // The evaluation names no primitive of the chain.
    refused(arrayed_cutter(join), 1);
    // More pops than the target opened.
    refused(
        vec![
            push(),
            fold(OP_ARRAY, 1),
            eval(0, 0),
            push(),
            fold(OP_ARRAY, 0),
            eval(1, 1),
            pop(),
            pop(),
            join,
        ],
        2,
    );
}

#[test]
fn a_pending_neighbour_list_keeps_the_push() {
    // The outer array's copies are listed and nothing consumed them yet: the
    // inner array defers to its primitive because a push precedes it.
    refused(
        vec![
            eval(0, 0),
            push(),
            fold(OP_ARRAY, 0),
            push(),
            fold(OP_ARRAY, 1),
            eval(1, 1),
            pop(),
            hard(BOOL_OP_SUBTRACT, 0, 1),
            pop(),
        ],
        2,
    );
}

#[test]
fn the_compilers_own_leaf_bracket_is_not_a_replicated_target() {
    let leaf = InstructionEntry {
        idx: 3,
        profile: 1.0,
        pad0: 2,
        src_a: 0,
        ..op(OP_BOOL_SCOPE)
    };
    let mut tape = arrayed_cutter(hard(BOOL_OP_SUBTRACT, 0, 1));
    tape.extend([leaf, eval(2, 1), pop(), hard(BOOL_OP_SUBTRACT, 0, 1)]);
    assert_eq!(bracket_replicated_cutters(&mut tape, 3), 1);
    assert_eq!(tape[6], leaf);
    assert_eq!(replicated_cutter_targets(&tape).collect::<Vec<_>>(), [1]);
}
