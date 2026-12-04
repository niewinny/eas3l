//! Source integrity of complete contiguous Phi blocks. Hardware registers hold
//! transient values; their current plan-value identity must match every read.
use std::collections::BTreeSet;

use eas3l_schema::{limits::MAX_EVAL_REGISTERS, opcodes::*};
use eas3l_sdf::evaluator::Instruction;

use super::CpuCompileError;
use crate::{ir::ChainIR, profile::ProfileStepOp};

fn invalid(at: usize, message: &str) -> CpuCompileError {
    CpuCompileError::InvalidTape(format!("instruction {at}: {message}"))
}

fn register(value: i32, at: usize) -> Result<usize, CpuCompileError> {
    usize::try_from(value)
        .ok()
        .filter(|&r| r < MAX_EVAL_REGISTERS)
        .ok_or_else(|| invalid(at, "profile register is out of range"))
}

/// Verify authoritative owner/step associations and restore exact CPU widths.
/// Ordinary tapes retain no profile-validation allocation or sidecar.
pub(super) fn restore_widths(
    chain: &ChainIR,
    tape: &mut [Instruction],
) -> Result<BTreeSet<usize>, CpuCompileError> {
    if chain.profile_plans.is_empty() && chain.profile_combine_bindings.is_empty() {
        return Ok(BTreeSet::new());
    }
    if tape.len() != chain.instructions.len() {
        return Err(invalid(0, "profile tape length changed during conversion"));
    }
    // Preserve order independence of the sparse association table while
    // refusing duplicates and entries pointing outside an actual combine.
    let mut bindings = vec![None; tape.len()];
    for binding in &chain.profile_combine_bindings {
        let at = binding.instruction_index;
        let entry = chain
            .instructions
            .get(at)
            .ok_or_else(|| invalid(at, "profile binding index is out of range"))?;
        if entry.op_type != OP_PROFILE_COMBINE as i32 || bindings[at].is_some() {
            return Err(invalid(
                at,
                "profile combine binding is duplicated or misplaced",
            ));
        }
        bindings[at] = Some(binding);
    }
    let mut owners = BTreeSet::new();
    let mut active: Option<(usize, usize)> = None;
    let mut values: [Option<usize>; MAX_EVAL_REGISTERS] = [None; MAX_EVAL_REGISTERS];
    for (at, entry) in chain.instructions.iter().enumerate() {
        match entry.op_type as u32 {
            OP_PROFILE_LEAF | OP_PROFILE_COMBINE => {
                let owner = usize::try_from(if entry.op_type as u32 == OP_PROFILE_LEAF {
                    entry.idx
                } else {
                    entry.pad0
                })
                .map_err(|_| invalid(at, "negative profile owner"))?;
                let plan = chain
                    .profile_plans
                    .get(owner)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| invalid(at, "active profile owner has no plan"))?;
                let (block_owner, cursor) = match active {
                    Some(state) => state,
                    None => {
                        values.fill(None);
                        (owner, 0)
                    }
                };
                if block_owner != owner {
                    return Err(invalid(at, "profile owner blocks are interleaved"));
                }
                let step = plan
                    .steps()
                    .get(cursor)
                    .ok_or_else(|| invalid(at, "extra instruction in profile block"))?;
                match step.op {
                    ProfileStepOp::Leaf { leaf_index } => {
                        if entry.op_type as u32 != OP_PROFILE_LEAF
                            || entry.pad0 != leaf_index as i32
                        {
                            return Err(invalid(
                                at,
                                "profile leaf does not match its chronological plan step",
                            ));
                        }
                    }
                    ProfileStepOp::Combine {
                        boolean,
                        a,
                        b,
                        width,
                    } => {
                        let binding = bindings[at].ok_or_else(|| {
                            invalid(at, "profile combine has no semantic width association")
                        })?;
                        if entry.op_type as u32 != OP_PROFILE_COMBINE
                            || entry.idx != crate::profile::encoded_boolean(boolean) as i32
                            || entry.blend.to_bits() != (width as f32).to_bits()
                            || binding.primitive_index != owner
                            || binding.plan_step != cursor
                        {
                            return Err(invalid(at, "profile combine association does not match its exact owner and plan step"));
                        }
                        if values[register(entry.src_a, at)?] != Some(a)
                            || values[register(entry.src_b, at)?] != Some(b)
                        {
                            return Err(invalid(
                                at,
                                "profile combine reads an overwritten or different plan value",
                            ));
                        }
                        tape[at].blend = width;
                    }
                }
                values[register(entry.dst, at)?] = Some(cursor);
                active = Some((owner, cursor + 1));
                owners.insert(owner);
            }
            OP_PROFILE_LIFT => {
                let (owner, cursor) = active
                    .take()
                    .ok_or_else(|| invalid(at, "profile lift has no complete Phi block"))?;
                let plan = chain.profile_plans[owner].as_ref().unwrap();
                if entry.idx != owner as i32
                    || cursor != plan.steps().len()
                    || values[register(entry.src_a, at)?] != plan.output_value()
                {
                    return Err(invalid(
                        at,
                        "profile lift does not consume its final live plan value",
                    ));
                }
            }
            _ if active.is_some() => {
                return Err(invalid(at, "profile Phi block is not contiguous"))
            }
            _ => {}
        }
    }
    if active.is_some() {
        return Err(invalid(tape.len(), "unfinished profile Phi block"));
    }
    Ok(owners)
}
