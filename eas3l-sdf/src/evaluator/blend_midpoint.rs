//! Authoring-only query for the middle of one compiled binary join.
//!
//! Operand reads reuse the checked distance VM on a private tape. Nothing is
//! added to ordinary distance, material, or renderer evaluation.

use super::*;
use eas3l_schema::booleans::{
    BOOL_OP_SMOOTH_INTERSECT, BOOL_OP_SMOOTH_SUBTRACT, BOOL_OP_SUBTRACT, BOOL_OP_UNION,
};

impl SDFEvaluator {
    /// Return `[joined_distance, operand_balance]` at each world-space point.
    /// Both entries vanish at the middle of the root join's surface blend.
    /// Compile exactly through the desired Boolean, Carve, or Emboss entry;
    /// a later unary modifier or multiway merge is not a binary root.
    ///
    /// The query preserves rigid query/child frames and disables both leaf
    /// envelope culls and legacy BoolScope skips. Legacy Array neighbor state
    /// is not checked-admissible. Lattice tapes are rejected because their
    /// Newton residual correction depends on which operand is returned.
    pub fn try_evaluate_blend_midpoint(
        &self,
        points: &[[f64; 3]],
    ) -> Result<Vec<[f64; 2]>, TapeError> {
        let mut tape = self.instructions.clone();
        for (at, ins) in tape.iter_mut().enumerate() {
            if ins.op == OP_LATTICE {
                return Err(TapeError::unsupported(
                    at,
                    "blend midpoint queries do not support Lattice residuals",
                ));
            }
            if ins.op == OP_BOOL_SCOPE {
                // A skipped subtract target has no operand value to read.
                // Keep its point-stack bracket but always evaluate its field.
                *ins = Instruction {
                    op: OP_PUSH_POINT,
                    ..Default::default()
                };
            }
        }
        let root_at = tape
            .iter()
            .rposition(|ins| ins.op != OP_POP_POINT)
            .ok_or_else(|| TapeError::unsupported(0, "blend midpoint needs a binary root join"))?;
        let root = tape[root_at].clone();
        if !matches!(root.op, OP_BOOLEAN | OP_HARD_BOOLEAN | OP_CARVE | OP_EMBOSS) {
            return Err(TapeError::unsupported(
                root_at,
                "blend midpoint needs a final Boolean, Carve, or Emboss join",
            ));
        }
        if root.op == OP_EMBOSS && root.blend == 0.0 {
            return Err(TapeError::unsupported(
                root_at,
                "zero-strength Emboss has no blend connection",
            ));
        }
        let owners = checked::profile_owners(&self.primitives);
        checked::validate_with_profiles(&tape, &self.instruction_mirrors, &owners)?;
        let sample = |tape: &[Instruction], point: [f64; 3]| {
            self.run_vm_checked::<false>(tape, self.world_point_to_local(point), &[], &[])
                .map(|value| value.0)
        };
        let mut result = points
            .par_iter()
            .map(|point| sample(&tape, *point).map(|value| [value, 0.0]))
            .collect::<Result<Vec<_>, _>>()?;
        // One private tape and one output allocation for all three passes.
        // A hard union of an operand with itself copies its exact raw value.
        tape[root_at] = Instruction {
            op: OP_HARD_BOOLEAN,
            idx: BOOL_OP_UNION as usize,
            dst: root.dst,
            src_a: root.src_a,
            src_b: root.src_a,
            ..Default::default()
        };
        result
            .par_iter_mut()
            .zip(points.par_iter())
            .try_for_each(|(row, point)| {
                row[1] = sample(&tape, *point)?;
                Ok::<_, TapeError>(())
            })?;
        tape[root_at].src_a = root.src_b;
        tape[root_at].src_b = root.src_b;
        result
            .par_iter_mut()
            .zip(points.par_iter())
            .try_for_each(|(row, point)| {
                let a = row[1];
                let mut b = sample(&tape, *point)?;
                row[1] = if root.op == OP_EMBOSS {
                    if root.blend > 0.0 {
                        let shape = apply_boolean_with_profile(
                            a - root.blend,
                            b,
                            BOOL_OP_SMOOTH_INTERSECT,
                            root.aux1,
                            root.pad0 as f64,
                            root.aux2,
                        );
                        a - shape
                    } else {
                        let tool = apply_boolean_with_profile(
                            b,
                            -(a + root.blend.abs()),
                            BOOL_OP_SMOOTH_INTERSECT,
                            root.aux1,
                            root.pad0 as f64,
                            root.aux2,
                        );
                        a + tool
                    }
                } else {
                    if root.op == OP_CARVE {
                        b -= root.aux2;
                    }
                    if matches!(root.idx as u32, BOOL_OP_SUBTRACT | BOOL_OP_SMOOTH_SUBTRACT) {
                        a + b
                    } else {
                        a - b
                    }
                };
                if !row[1].is_finite() {
                    return Err(TapeError::numeric(
                        root_at,
                        "blend balance is not representable",
                    ));
                }
                Ok(())
            })?;
        Ok(result)
    }
}

#[cfg(test)]
mod midpoint_tests;
