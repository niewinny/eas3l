//! Spatial culling for the SDF evaluator.
//!
//! **Per-instruction envelopes** — for each `OP_EVAL_PRIM` in the instruction
//! tape, the LOCAL AABB outside which the primitive's contribution to the final
//! SDF is provably negligible. Used to short-circuit the expensive analytical
//! primitive eval when the query point is far away. Computed once at
//! scene-commit time.
//!
//! ## Why this is correct
//!
//! When the query point `P` lies outside primitive `i`'s envelope, the true
//! SDF value at `P` from that primitive is a positive number at least equal
//! to `dist_to_envelope(P)`. Substituting `+1e10` (a large positive
//! constant) inside any subsequent boolean is **conservatively correct for
//! mesh extraction**:
//!
//! - `min(a, large) = a` — union/smooth-union ignore the culled primitive.
//! - `max(a, -large) = a` — subtract ignores it (true value would also have
//!   been ignored, since the primitive is far away).
//! - `max(a, large) = large` — intersect collapses; but if the primitive is
//!   intersected with something far away, the intersection result is
//!   "outside the surface" either way, and the sign matches.
//!
//! In all three cases, sign-change locations (where the mesher extracts
//! surfaces) are unchanged. Numerical SDF values far from the surface may
//! differ, but those samples don't contribute to mesh output.
//!
//! ## Limitations
//!
//! A primitive whose tape position lies inside a deformation scope (mirror,
//! array, twist, bend) gets `envelope = None` — we can't safely cull it
//! without computing the swept envelope of the deformation, which is
//! complex and lower-value. Static (no-deform) primitives get the win.

use crate::evaluator::{Instruction, Primitive};
use eas3l_schema::booleans::BooleanOp;
use eas3l_schema::opcodes::Opcode;

/// Axis-aligned bounding box in the evaluator's coordinate space, f64 to
/// match evaluator precision. A framed evaluator stores these in canonical
/// local coordinates and poses only its public boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb {
    #[inline]
    pub fn new(min: [f64; 3], max: [f64; 3]) -> Self {
        Self { min, max }
    }

    /// Build an AABB from a primitive's stored LOCAL bbox.
    #[inline]
    pub fn from_primitive(p: &Primitive) -> Self {
        Self {
            min: p.bbox_min,
            max: p.bbox_max,
        }
    }

    /// Distance from a point to this AABB. Returns 0 if `p` is inside.
    #[inline]
    pub fn dist_to_point(&self, p: [f64; 3]) -> f64 {
        let dx = (self.min[0] - p[0]).max(0.0).max(p[0] - self.max[0]);
        let dy = (self.min[1] - p[1]).max(0.0).max(p[1] - self.max[1]);
        let dz = (self.min[2] - p[2]).max(0.0).max(p[2] - self.max[2]);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// True if `p` is inside (or on the boundary of) this AABB.
    #[inline]
    pub fn contains_point(&self, p: [f64; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }

    /// Return a copy inflated by `r` on every axis.
    #[inline]
    pub fn inflate(self, r: f64) -> Self {
        let r = r.max(0.0);
        Self {
            min: [self.min[0] - r, self.min[1] - r, self.min[2] - r],
            max: [self.max[0] + r, self.max[1] + r, self.max[2] + r],
        }
    }
}

/// Conservative global influence radius across the whole tape — the max
/// extent by which any downstream op (smooth boolean, emboss, solidify,
/// bisect) can inflate a primitive's reach. Computed once at construction.
///
/// This is over-approximated on purpose: tighter per-prim consumer analysis
/// is a possible follow-up. For now this applies to every prim's bbox.
///
/// FAIL-LOUD (fail-quiet `_ => {}` until 2026-07-10): the matches are
/// exhaustive over [`Opcode`] / [`BooleanOp`] — adding a variant without
/// deciding its envelope pad is a COMPILE error here, and a wire value
/// outside the enums (tape corruption) panics instead of silently culling
/// the new op's influence zone (which clips the surface). Every zero-pad
/// arm states why zero is sound.
fn global_influence_radius(instructions: &[Instruction]) -> f64 {
    let mut pad = 0.0_f64;
    for ins in instructions {
        let op = Opcode::try_from(ins.op).unwrap_or_else(|_| {
            panic!(
                "global_influence_radius: unknown opcode {} — tape corruption or an \
                 Opcode variant missing from TryFrom; decide its envelope pad explicitly",
                ins.op
            )
        });
        let r = match op {
            Opcode::Boolean => match BooleanOp::try_from(ins.idx as u32) {
                Ok(
                    BooleanOp::SmoothUnion | BooleanOp::SmoothSubtract | BooleanOp::SmoothIntersect,
                ) => ins.blend.abs() + 2.0 * ins.smooth.abs(),
                // Hard min/max is exact — no influence beyond the operands.
                Ok(BooleanOp::Union | BooleanOp::Subtract | BooleanOp::Intersect) => 0.0,
                Err(_) => panic!(
                    "global_influence_radius: OP_BOOLEAN carries unknown boolean op {}",
                    ins.idx
                ),
            },
            Opcode::Emboss => {
                let outer = ins.profile.abs() + 2.0 * ins.smooth.abs();
                let inner = ins.aux1.abs() + 2.0 * ins.aux2.abs();
                ins.blend.abs() + outer.max(inner)
            }
            // Carve: a boolean whose b-operand is shifted by the
            // constant offset (aux2) — a positive offset widens the
            // target's sublevel by exactly that much, so it pads on top
            // of the smooth-code reach (hard codes: offset pad only).
            Opcode::Carve => {
                let smooth = match BooleanOp::try_from(ins.idx as u32) {
                    Ok(
                        BooleanOp::SmoothUnion
                        | BooleanOp::SmoothSubtract
                        | BooleanOp::SmoothIntersect,
                    ) => ins.blend.abs() + 2.0 * ins.smooth.abs(),
                    Ok(BooleanOp::Union | BooleanOp::Subtract | BooleanOp::Intersect) => 0.0,
                    Err(_) => panic!(
                        "global_influence_radius: OP_CARVE carries unknown boolean op {}",
                        ins.idx
                    ),
                };
                smooth + ins.aux2.max(0.0)
            }
            Opcode::Solidify => ins.blend.abs(),
            // Planar cut: the smooth cut edge bends the field within the
            // same blend + 2·smooth reach as a smooth boolean. The polyline
            // fence is a hard min/max fold of planes (no reach of its own) —
            // only its cut-edge blend bends the field, same pad.
            Opcode::Bisect | Opcode::PolylineBisect => ins.blend.abs() + 2.0 * ins.smooth.abs(),
            // Exact min/max at blend≈0 — no reach by construction.
            Opcode::HardBoolean | Opcode::Infill => 0.0,
            // Leaf / register-routing ops: produce or route values without
            // bending the field beyond their operands' own reach.
            Opcode::EvalPrim | Opcode::PushPoint | Opcode::PopPoint | Opcode::BoolScope => 0.0,
            // Point-deforming scopes: every EVAL_PRIM under one gets
            // envelope = None in `EvalEnvelopes::build` (never culled), so
            // the deformed prims need no pad — and these ops don't bend the
            // field OUTSIDE their scope. If arrays ever grow cullable
            // (swept) envelopes, `array_smooth` must contribute here.
            Opcode::Mirror
            | Opcode::Array
            | Opcode::Twist
            | Opcode::Taper
            | Opcode::Bend
            | Opcode::Revolve
            | Opcode::Elongate
            | Opcode::Lattice => 0.0,
            // Loft mixes its (bracket-deformed, therefore never-culled)
            // operands; it bends nothing OUTSIDE their envelopes. The
            // collapse is the bracketing point op itself, and the path
            // sweep is likewise a point op whose prims are never culled.
            // The sweep cap only REMOVES material (fillet intersect).
            Opcode::Loft | Opcode::LoftCollapse | Opcode::CurveSweep | Opcode::SweepCap => 0.0,
            Opcode::FrameEnter | Opcode::FrameExit => 0.0,
            Opcode::SmoothUnionN => ins.blend.max(0.0),
            // A profile's support already holds its Phi smoothing, and these
            // chains take no spatial culling; the width only ever widens a pad.
            Opcode::ProfileCombine => ins.blend.max(0.0),
            Opcode::ProfileLeaf | Opcode::ProfileLift => 0.0,
        };
        if r > pad {
            pad = r;
        }
    }
    pad
}

/// Result of static analysis over the instruction tape: for each
/// instruction position, either `Some(aabb)` (the LOCAL envelope
/// outside which we can safely skip the primitive eval), or `None` (the
/// primitive lives inside a deformation scope or another condition that
/// makes spatial culling unsafe).
///
/// Indexed by instruction position, NOT by primitive index.
pub struct EvalEnvelopes {
    /// One entry per instruction in the tape. Non-EVAL_PRIM positions are
    /// always `None`.
    pub per_instr: Vec<Option<Aabb>>,
}

impl EvalEnvelopes {
    /// Build the envelope set from a fully-precomputed primitive list and
    /// the canonical instruction tape.
    pub fn build(primitives: &[Primitive], instructions: &[Instruction]) -> Self {
        let n_instr = instructions.len();
        if n_instr == 0
            || primitives.is_empty()
            || instructions.iter().any(|i| {
                matches!(
                    i.op,
                    eas3l_schema::opcodes::OP_FRAME_ENTER
                        | eas3l_schema::opcodes::OP_FRAME_EXIT
                        | eas3l_schema::opcodes::OP_SMOOTH_UNION_N
                        | eas3l_schema::opcodes::OP_PROFILE_LEAF
                        | eas3l_schema::opcodes::OP_PROFILE_COMBINE
                        | eas3l_schema::opcodes::OP_PROFILE_LIFT
                )
            })
        {
            return Self {
                per_instr: vec![None; n_instr],
            };
        }

        let global_padding = global_influence_radius(instructions);

        // Track whether the current scope (between OP_PUSH_POINT and the
        // matching OP_POP_POINT) contains any point-deforming op. An
        // EVAL_PRIM inside such a scope gets envelope = None.
        //
        // The stack mirrors the VM's pt_stack: parent scope's deform state
        // is inherited by children.
        let mut deform_stack: Vec<bool> = vec![false];
        let mut per_instr: Vec<Option<Aabb>> = vec![None; n_instr];

        for (i, ins) in instructions.iter().enumerate() {
            // Exhaustive over Opcode (fail-quiet `_ => {}` until 2026-07-10):
            // a NEW deforming op missed here would leave its prims cullable
            // when they must not be — silent clipping. A new variant now
            // fails compilation until its scope effect is decided.
            let op = Opcode::try_from(ins.op).unwrap_or_else(|_| {
                panic!(
                    "EvalEnvelopes::build: unknown opcode {} — tape corruption or an \
                     Opcode variant missing from TryFrom; decide its scope effect explicitly",
                    ins.op
                )
            });
            match op {
                Opcode::PushPoint | Opcode::BoolScope => {
                    let parent = *deform_stack.last().unwrap_or(&false);
                    deform_stack.push(parent);
                }
                Opcode::PopPoint => {
                    deform_stack.pop();
                    if deform_stack.is_empty() {
                        deform_stack.push(false);
                    }
                }
                Opcode::Mirror
                | Opcode::Array
                | Opcode::Twist
                | Opcode::Taper
                | Opcode::Bend
                | Opcode::Revolve
                | Opcode::Elongate
                | Opcode::Lattice => {
                    if let Some(top) = deform_stack.last_mut() {
                        *top = true;
                    }
                }
                // Value-combining: both loft operands sit inside collapse
                // brackets (deform-marked below) — no extra scope effect.
                Opcode::Loft => {}
                // The collapse and the path sweep are point-deforming ops:
                // every EVAL under them must keep envelope = None.
                Opcode::LoftCollapse | Opcode::CurveSweep => {
                    if let Some(top) = deform_stack.last_mut() {
                        *top = true;
                    }
                }
                // Value-combining cut of the (never-culled) swept operand.
                Opcode::SweepCap => {}
                Opcode::EvalPrim => {
                    let deformed = *deform_stack.last().unwrap_or(&false);
                    if !deformed && ins.idx < primitives.len() {
                        let prim = &primitives[ins.idx];
                        let extra = prim.rounding.abs().max(prim.bevel.abs());
                        let env = Aabb::from_primitive(prim).inflate(global_padding + extra);
                        per_instr[i] = Some(env);
                    }
                }
                // Value-combining ops: no scope effect, no envelope of their
                // own (their operands' envelopes already carry the pad —
                // carve's offset pad rides `global_influence_radius`).
                Opcode::Boolean
                | Opcode::HardBoolean
                | Opcode::Solidify
                | Opcode::Infill
                | Opcode::Emboss
                | Opcode::Bisect
                | Opcode::PolylineBisect
                | Opcode::Carve
                | Opcode::SmoothUnionN => {}
                Opcode::FrameEnter
                | Opcode::FrameExit
                | Opcode::ProfileLeaf
                | Opcode::ProfileCombine
                | Opcode::ProfileLift => {
                    unreachable!("new tape envelopes are disabled")
                }
            }
        }

        Self { per_instr }
    }

    /// Install envelopes derived by the scene expression analyzer.
    #[must_use]
    pub fn from_precomputed(per_instr: Vec<Option<Aabb>>) -> Self {
        Self { per_instr }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_basics() {
        let a = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        assert!(a.contains_point([0.0, 0.0, 0.0]));
        assert!(a.contains_point([1.0, 1.0, 1.0]));
        assert!(!a.contains_point([1.5, 0.0, 0.0]));
        assert_eq!(a.dist_to_point([0.0, 0.0, 0.0]), 0.0);
        assert!((a.dist_to_point([2.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        let big = a.inflate(0.5);
        assert!(big.contains_point([1.4, 0.0, 0.0]));
    }

    #[test]
    fn influence_radius_handles_every_opcode() {
        // Exhaustiveness lock for the WIRE path: every schema opcode must
        // pass the envelope-pad analysis without panicking. (A new Opcode
        // variant already fails the match at compile time; this pins the
        // TryFrom decode side.) OP_BOOLEAN needs a valid boolean op in idx.
        for op in Opcode::ALL {
            let ins = Instruction {
                op: op as u32,
                idx: eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as usize,
                ..Default::default()
            };
            let _ = global_influence_radius(&[ins]);
        }
    }

    #[test]
    #[should_panic(expected = "unknown opcode")]
    fn influence_radius_unknown_opcode_is_fail_loud() {
        let ins = Instruction {
            op: 0xDEAD_BEEF,
            ..Default::default()
        };
        let _ = global_influence_radius(&[ins]);
    }

    #[test]
    fn influence_radius_pad_math_unchanged() {
        // Pin the pre-rewrite numbers: smooth union blend 0.2 + smooth 0.05
        // → 0.3; a hard boolean's blend must contribute NOTHING.
        let smooth = Instruction {
            op: Opcode::Boolean as u32,
            idx: eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as usize,
            blend: 0.2,
            smooth: 0.05,
            ..Default::default()
        };
        let hard = Instruction {
            op: Opcode::HardBoolean as u32,
            blend: 99.0,
            ..Default::default()
        };
        let pad = global_influence_radius(&[smooth, hard]);
        assert!((pad - 0.30).abs() < 1e-12, "pad = {pad}");
    }
}
