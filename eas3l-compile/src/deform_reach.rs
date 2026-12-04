//! Tell each Twist and Bend how far its content reaches from its axis.
//!
//! A twist turns the cross-section by `k` radians per unit along its axis; a
//! bend turns its bend plane by `k` radians per unit along the bent axis. Read
//! through either, a field can change faster than distance, by a ratio that
//! grows with `|k|` times the distance from the deform axis. The step factor
//! the VMs apply (`deformW`) therefore needs that distance. Both maps keep a
//! point's distance from the axis, so what the content reaches before the
//! modifier is what it reaches after it: the largest distance of the
//! bracketed source's bounds from the axis, stamped here on the op's `aux1`.
//!
//! Zero means unknown (bounds that are not exact, or a frame that is not
//! orthonormal): the VMs then keep the factor they used before reach existed.
//!
//! The factors are proven in `proofs/ChiselProofs/StepFactors.lean`
//! (`twist_content_radius_step`, `bend_content_radius_step`). Nothing is
//! analyzed or allocated on chains that carry neither op.

use crate::bounds::{analyze_bounds, BoundQuality};
use crate::ir::{PrimIR, ScopeEntry};
use crate::layout::{InstructionEntry, PrimMirrorEntry};
use crate::rounding::ceil_to_f32;
use eas3l_schema::opcodes::{OP_BEND, OP_BOOL_SCOPE, OP_POP_POINT, OP_PUSH_POINT, OP_TWIST};

/// Stamp every `OP_TWIST` and `OP_BEND` of a compiled tape with its content's
/// reach: zero where it cannot be bounded.
pub fn stamp_deform_reach(
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    slots: &[PrimMirrorEntry],
    instructions: &mut [InstructionEntry],
) {
    for at in 0..instructions.len() {
        let op = instructions[at].op_type as u32;
        if op != OP_TWIST && op != OP_BEND {
            continue;
        }
        instructions[at].aux1 =
            content_reach(prims, scopes, slots, instructions, at).unwrap_or(0.0);
    }
}

/// The largest distance of the deform's bracketed source from its axis, rounded
/// up. A twist about axis `a` turns the other two coordinates; a bend along
/// `a` turns `a` and the next coordinate (`opTwist` / `opBend`).
fn content_reach(
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    slots: &[PrimMirrorEntry],
    tape: &[InstructionEntry],
    at: usize,
) -> Option<f32> {
    let entry = slots.get(usize::try_from(tape[at].idx).ok()?)?;
    let mut depth = 0usize;
    let end = tape.iter().enumerate().skip(at + 1).find_map(|(i, next)| {
        match next.op_type as u32 {
            OP_PUSH_POINT | OP_BOOL_SCOPE => depth += 1,
            OP_POP_POINT if depth == 0 => return Some(i),
            OP_POP_POINT => depth -= 1,
            _ => {}
        }
        None
    })?;
    let source = analyze_bounds(prims, &tape[at + 1..end], scopes);
    if source.quality != BoundQuality::ExactRules || !source.output.is_valid() {
        return None;
    }
    let axes = [entry.axis_x, entry.axis_y, entry.axis_z];
    let orthonormal = (0..3).all(|a| {
        (0..3).all(|b| {
            let dot: f64 = (0..3)
                .map(|k| f64::from(axes[a][k]) * f64::from(axes[b][k]))
                .sum();
            dot.is_finite() && (dot - if a == b { 1.0 } else { 0.0 }).abs() <= 1e-4
        })
    });
    if !orthonormal {
        return None;
    }
    let axis = usize::try_from(entry.flags).ok().filter(|a| *a <= 2)?;
    let (first, second) = if tape[at].op_type as u32 == OP_TWIST {
        ((axis + 1) % 3, (axis + 2) % 3)
    } else {
        (axis, (axis + 1) % 3)
    };
    let mut radius = 0.0f64;
    for corner in 0..8 {
        let rel: [f64; 3] = std::array::from_fn(|a| {
            f64::from(if corner & (1 << a) == 0 {
                source.output.min[a]
            } else {
                source.output.max[a]
            }) - f64::from(entry.origin[a])
        });
        let local: [f64; 3] =
            std::array::from_fn(|a| (0..3).map(|k| rel[k] * f64::from(axes[a][k])).sum());
        radius = radius.max(local[first].hypot(local[second]));
    }
    let reach = ceil_to_f32(radius.max(1e-6));
    reach.is_finite().then_some(reach)
}
