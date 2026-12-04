//! Byte-exact compatibility and independent scheduling/capacity regressions.
mod compile_prefix_cases;
use compile_prefix_cases::*;
use eas3l_compile::compile::{compile_instructions, modifier_ranges, MAX_INSTRUCTIONS};
use eas3l_compile::layout::InstructionEntry;
use eas3l_schema::{booleans::*, opcodes::*};

#[test]
fn complete_tapes_slots_scope_words_and_writebacks_match_original_compiler() {
    let frozen: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/prefix-b01a8e8e.json")).unwrap();
    assert_eq!(
        frozen["base_commit"],
        "b01a8e8e9a27e5f887fdcaf9e15c7ac9511dce3b"
    );
    assert_eq!(
        frozen["compiler_sha256"],
        "d8804de4a528f76fa4c1bb77234ca58bce4e58af36e24521fe06bf976a3b39b5"
    );
    let cases = cases();
    assert_eq!(frozen["cases"].as_object().unwrap().len(), cases.len());
    for case in cases {
        let (mut modifiers, ranges) = modifier_ranges(&case.modifiers, case.primitives as usize);
        let tape = compile_instructions(case.primitives, &mut modifiers, &ranges);
        assert_eq!(
            snapshot(
                &tape.instructions,
                &tape.mirrors,
                &tape.scopes,
                &modifiers,
                (tape.has_taper, tape.truncated, tape.reg_peak, tape.pt_peak)
            ),
            frozen["cases"][&case.name],
            "{}",
            case.name
        );
    }
}

#[test]
fn independent_leaf_subtract_bracket_preserves_every_instruction_lane() {
    let (mut modifiers, ranges) = modifier_ranges(&[boolean(0, 1, BOOL_OP_SUBTRACT)], 2);
    let tape = compile_instructions(2, &mut modifiers, &ranges);
    let expected = vec![
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 0,
            dst: 0,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_BOOL_SCOPE as i32,
            idx: 3,
            profile: 1.0,
            pad0: 1,
            src_a: 0,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 1,
            dst: 1,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_POP_POINT as i32,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_HARD_BOOLEAN as i32,
            idx: BOOL_OP_SUBTRACT as i32,
            aux1: 0.375,
            dst: 0,
            src_a: 0,
            src_b: 1,
            ..Default::default()
        },
    ];
    assert_eq!(tape.instructions, expected);
    assert!(!tape.truncated);
    assert_eq!((tape.reg_peak, tape.pt_peak), (2, 2));
}

#[test]
fn heavier_first_target_and_later_live_accumulator_keep_the_original_schedule() {
    let input = [
        boolean(0, 1, BOOL_OP_UNION),
        boolean(0, 2, BOOL_OP_UNION),
        boolean(1, 3, BOOL_OP_UNION),
        boolean(2, 4, BOOL_OP_UNION),
    ];
    let (mut modifiers, ranges) = modifier_ranges(&input, 5);
    let tape = compile_instructions(5, &mut modifiers, &ranges);
    let evaluated: Vec<_> = tape
        .instructions
        .iter()
        .filter(|i| i.op_type == OP_EVAL_PRIM as i32)
        .map(|i| i.idx)
        .collect();
    assert_eq!(evaluated, [1, 3, 0, 2, 4]);
    assert_eq!(tape.instructions.len(), 9);
    assert_eq!((tape.reg_peak, tape.pt_peak), (3, 1));
    assert!(!tape.truncated);
}

#[test]
fn deep_target_chain_uses_heap_work_instead_of_native_stack_recursion() {
    std::thread::Builder::new()
        .stack_size(96 * 1024)
        .spawn(|| {
            let depth = 512;
            let input: Vec<_> = (0..depth)
                .map(|i| boolean(i, i + 1, BOOL_OP_UNION))
                .collect();
            let (mut modifiers, ranges) = modifier_ranges(&input, depth as usize + 1);
            let tape = compile_instructions(depth + 1, &mut modifiers, &ranges);
            assert_eq!(tape.instructions.len(), 2 * depth as usize + 1);
            assert_eq!(tape.instructions[0].idx, depth - 1);
            assert!(!tape.truncated);
            assert_eq!((tape.reg_peak, tape.pt_peak), (2, 1));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn an_exponentially_expanded_over_cap_target_refuses_before_emitting_a_cutter() {
    let depth = 32;
    let mut input = vec![];
    for i in 0..depth {
        input.extend([
            boolean(i, i + 1, BOOL_OP_UNION),
            boolean(i, i + 1, BOOL_OP_UNION),
        ]);
    }
    let (mut modifiers, ranges) = modifier_ranges(&input, depth as usize + 1);
    let tape = compile_instructions(depth + 1, &mut modifiers, &ranges);
    assert!(tape.truncated);
    assert_eq!(
        tape.instructions,
        [InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 0,
            ..Default::default()
        }]
    );
    assert_eq!((tape.reg_peak, tape.pt_peak), (1, 1));
}

#[test]
fn exact_fill_is_legal_and_a_live_tail_has_the_existing_truncation_outcome() {
    let mut input = vec![solidify(0); MAX_INSTRUCTIONS - 1];
    let (mut modifiers, ranges) = modifier_ranges(&input, 1);
    let exact = compile_instructions(1, &mut modifiers, &ranges);
    assert_eq!(exact.instructions.len(), MAX_INSTRUCTIONS);
    assert!(!exact.truncated);
    input.push(boolean(0, 0, BOOL_OP_SUBTRACT));
    let (mut modifiers, ranges) = modifier_ranges(&input, 1);
    let refused = compile_instructions(1, &mut modifiers, &ranges);
    assert!(refused.truncated);
    assert_eq!(refused.instructions, exact.instructions);
}
