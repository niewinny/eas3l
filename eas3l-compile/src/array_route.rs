//! Draw a complete-field Array through the point fold wherever that is the same
//! surface.
//!
//! A complete-field Array replays its whole prefix once per copy. That is the
//! right answer for content that crosses into its neighbours' cells, but it costs
//! one evaluation of the content per copy on every query, and a tape with frames
//! gives up primitive patches, volume culling and hierarchy pruning. The fold
//! evaluates the copy in the point's cell at about the cost of one copy.
//!
//! While a copy's whole content stays inside its own cell, the two have one
//! surface. A point in cell `k` can only be inside copy `k`, so the sign of the
//! union of all copies there is the sign of copy `k` alone, and that holds through
//! every internal cut, because a cutter only removes material. Cutters do not count
//! towards the content for that reason: the bounds walker follows the registers and
//! measures only what can be material.
//!
//! One shape may leave its cell. The fold always evaluates the copy in the point's
//! cell and the neighbour the point leans to, which covers any reach under one
//! spacing, and the reach path (`array_reach`) lists further copies for a shape it
//! can measure. Anything else keeps the complete-field tape.
//!
//! The choice is per chain, because the VM cannot mix the fold's pending neighbours
//! with frames, and it is made on every build from the actual geometry. Prim patches
//! refuse any chain with scopes, so a build always sees the current shapes.

use eas3l_schema::opcodes::Opcode;
use nalgebra::Vector3;

use crate::bounds::{self, BoundQuality};
use crate::compile::{self, CompiledTape};
use crate::ir::{PrimIR, ScopeEntry, ScopeKind};
use crate::layout::InstructionEntry;
use crate::transform::BBOX_PADDING;
use eas3l_model::{ModifierRange, RawModifier};

/// Every other copy the fold can list, plus the copy in the point's cell.
const LISTED_COPIES: i32 = 7;
/// How many spacings the listed neighbours reach to either side.
const LISTED_REACH_CELLS: f64 = 3.0;
/// A line's blend window is `ceil(blend / spacing + 0.5)` cells, at most three.
const WINDOW_BLEND_CELLS: f64 = 2.5;

/// The fold lowering of a chain, ready to use instead of compiling its frames.
pub(crate) struct FoldRoute {
    pub modifiers: Vec<RawModifier>,
    pub ranges: Vec<ModifierRange>,
    pub tape: CompiledTape,
}

/// The fold lowering of this chain's complete-field Arrays, when every one of them
/// draws the same surface through it. `None` keeps the complete-field tape.
pub(crate) fn route(prims: &[PrimIR], raw: &[RawModifier]) -> Option<FoldRoute> {
    let field_array = eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32;
    if prims.is_empty() || !raw.iter().any(|m| m.modifier_type == field_array) {
        return None;
    }
    let (modifiers, ranges, tape) = compile::compile_fold_candidate(prims.len() as i32, raw)?;
    let mut stamped = tape.instructions.clone();
    crate::array_reach::stamp_array_reach(prims, &tape.scopes, &mut stamped);
    let exact = if tape.has_taper {
        // Taper keeps its bounds in its slots, resolved only once the prims are
        // known. The content's bounds read them, so judge on a resolved copy.
        let mut mirrors = tape.mirrors.clone();
        let mut scopes = tape.scopes.clone();
        crate::taper::resolve_taper_bounds(prims, &stamped, &mut mirrors, &mut scopes)
            && every_array_is_exact(prims, &stamped, &scopes)
    } else {
        every_array_is_exact(prims, &stamped, &tape.scopes)
    };
    exact.then_some(FoldRoute {
        modifiers,
        ranges,
        tape,
    })
}

fn every_array_is_exact(
    prims: &[PrimIR],
    instructions: &[InstructionEntry],
    scopes: &[ScopeEntry],
) -> bool {
    instructions.iter().enumerate().all(|(at, ins)| {
        ins.op_type != Opcode::Array as i32 || array_is_exact(prims, instructions, scopes, at)
    })
}

/// The `PopPoint` that closes the frame an `OP_ARRAY` at `at` opened.
fn frame_end(instructions: &[InstructionEntry], at: usize) -> Option<usize> {
    let mut depth = 1usize;
    for (offset, ins) in instructions[at + 1..].iter().enumerate() {
        match Opcode::try_from(ins.op_type as u32).ok()? {
            Opcode::PushPoint | Opcode::BoolScope => depth += 1,
            Opcode::PopPoint => {
                depth -= 1;
                if depth == 0 {
                    return Some(at + 1 + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn array_is_exact(
    prims: &[PrimIR],
    instructions: &[InstructionEntry],
    scopes: &[ScopeEntry],
    at: usize,
) -> bool {
    let ins = &instructions[at];
    let Some(scope) = usize::try_from(ins.idx).ok().and_then(|s| scopes.get(s)) else {
        return false;
    };
    let Some(end) = frame_end(instructions, at) else {
        return false;
    };
    let content = &instructions[at + 1..end];
    let lone = crate::array_reach::lone_prim(content);
    let smooth = ins.blend >= compile::ENCODED_SMOOTH_FLOOR;
    // The neighbour merge covers the first shape after the fold, and cutters run
    // in the nearest cell, so the fold cannot blend several shapes across cells. It
    // has no need to where the copies stand further apart than the blend reaches:
    // no copy's surface is then within a blend of another's.
    let separated = smooth && lone.is_none();
    let measured = bounds::analyze_bounds(prims, content, scopes);
    if measured.quality != BoundQuality::ExactRules || !measured.output.is_valid() {
        return false;
    }
    let fidelity = lone
        .and_then(|(prim, _)| prims.get(prim))
        .map_or(1.0, |prim| f64::from(prim.dist_fidelity));
    // Every prim's world box carries BBOX_PADDING per face, which is ray-box slack
    // and not material. Without this, copies set exactly side by side would leave
    // their cells.
    let reach_pad = if separated {
        0.5 * f64::from(ins.blend)
    } else {
        0.0
    };
    let unpadded = std::array::from_fn::<(f64, f64), 3, _>(|axis| {
        let (lo, hi) = (
            f64::from(measured.output.min[axis]),
            f64::from(measured.output.max[axis]),
        );
        let middle = 0.5 * (lo + hi);
        (
            (lo + BBOX_PADDING).min(middle) - reach_pad,
            (hi - BBOX_PADDING).max(middle) + reach_pad,
        )
    });
    let Some((reach, box_in_cell)) = crate::array_reach::aabb_cell_fit(
        unpadded.map(|axis| axis.0),
        unpadded.map(|axis| axis.1),
        scope,
        fidelity,
    ) else {
        return false;
    };
    // A lone shape is measured on its own box, as its reach stamp is: the world box
    // of a turned shape can read as leaving a cell it stays inside.
    let in_cell = lone
        .filter(|&(_, mirrored)| !mirrored)
        .and_then(|_| crate::array_reach::consumer_stays_in_cell(prims, scopes, instructions, at))
        .unwrap_or(box_in_cell);
    if separated {
        return in_cell;
    }
    let spacing = Vector3::from(scope.axis_x).norm();
    let line = scope.kind == ScopeKind::Array;
    let window_holds = !smooth || !line || f64::from(ins.blend) <= WINDOW_BLEND_CELLS * spacing;
    if in_cell {
        return window_holds;
    }
    match lone {
        // Past a mirror no reach can be stamped, but the window still holds the
        // copy in the point's cell and the neighbour it leans to, which is every
        // copy that can reach the point while the shape reaches under a spacing.
        Some((_, true)) => line && window_holds && reach < spacing,
        // The reach path lists the copies that can matter. That is every copy while
        // the list holds them all, or while the shape stays within the cells a list
        // can reach. `aux1` is zero when no reach could be proven.
        Some((_, false)) => {
            ins.aux1 > 0.0
                && (scope.flags <= LISTED_COPIES
                    || (line && f64::from(ins.profile) <= LISTED_REACH_CELLS * spacing))
        }
        None => false,
    }
}

#[cfg(test)]
#[path = "array_route_tests.rs"]
mod tests;
