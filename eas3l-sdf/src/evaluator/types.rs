//! Tape data types + register-slot allocation. The flat-tape IR the CPU VM and
//! the mesher operate on: `Instruction` (SSA register op), `Primitive`,
//! `PrimitiveMirror`, and `assign_register_slots` (the Sethi-Ullman slot pass). The
//! pure data half of the evaluator, separated from the VM that interprets it.

use std::error::Error;
use std::fmt;

use super::MAX_EVAL_REGISTERS;
use eas3l_schema::opcodes::{
    OP_BOOLEAN, OP_BOOL_SCOPE, OP_CARVE, OP_EMBOSS, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_INFILL,
    OP_SOLIDIFY,
};

/// Column-major 4x4 identity used by [`RigidQueryFrame`].
pub const IDENTITY_QUERY_MATRIX_F64: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, // column 0
    0.0, 1.0, 0.0, 0.0, // column 1
    0.0, 0.0, 1.0, 0.0, // column 2
    0.0, 0.0, 0.0, 1.0, // column 3
];

/// Matrix role attached to a [`RigidQueryFrameError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidQueryMatrix {
    LocalToWorld,
    WorldToLocal,
}

/// Why a query frame cannot safely present a LOCAL evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidQueryFrameError {
    NonFiniteMatrix(RigidQueryMatrix),
    NonAffineMatrix(RigidQueryMatrix),
    NotProperRigid(RigidQueryMatrix),
    InverseMismatch,
}

impl fmt::Display for RigidQueryFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteMatrix(matrix) => write!(f, "{matrix:?} query matrix is not finite"),
            Self::NonAffineMatrix(matrix) => write!(f, "{matrix:?} query matrix is not affine"),
            Self::NotProperRigid(matrix) => write!(
                f,
                "{matrix:?} query matrix contains scale, shear, or reflection"
            ),
            Self::InverseMismatch => {
                f.write_str("local-to-world and world-to-local query matrices are not inverses")
            }
        }
    }
}

impl Error for RigidQueryFrameError {}

/// Proper-rigid presentation frame for a LOCAL evaluator.
///
/// Both matrices are f64, column-major affine transforms. Geometry, primitive
/// inverses, scope data, bboxes, and evaluation envelopes remain in canonical
/// local coordinates; public evaluator queries arrive in world coordinates and
/// cross this frame exactly once. Authored scale, shear, and reflection belong
/// in primitive residual transforms, never in this frame.
///
/// The fields are public so scene/binding adapters can copy their canonical
/// frame without a matrix-format conversion. [`Self::try_new`] accepts the
/// authoritative forward matrix and derives `world_to_local`; evaluator
/// installation re-derives it as well, so the inverse is never independent
/// authored state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidQueryFrame {
    pub local_to_world: [f64; 16],
    pub world_to_local: [f64; 16],
}

impl RigidQueryFrame {
    pub const IDENTITY: Self = Self {
        local_to_world: IDENTITY_QUERY_MATRIX_F64,
        world_to_local: IDENTITY_QUERY_MATRIX_F64,
    };

    /// Validate a proper-rigid local-to-world matrix and derive its inverse.
    pub fn try_new(local_to_world: [f64; 16]) -> Result<Self, RigidQueryFrameError> {
        validate_query_matrix(&local_to_world, RigidQueryMatrix::LocalToWorld)?;
        let world_to_local = rigid_inverse(&local_to_world);
        let frame = Self {
            local_to_world,
            world_to_local,
        };
        frame.validate()?;
        Ok(frame)
    }

    pub(crate) fn validate(self) -> Result<(), RigidQueryFrameError> {
        validate_query_matrix(&self.local_to_world, RigidQueryMatrix::LocalToWorld)?;
        validate_query_matrix(&self.world_to_local, RigidQueryMatrix::WorldToLocal)?;
        if !inverse_pair_within(
            &self.local_to_world,
            &self.world_to_local,
            64.0 * f64::EPSILON,
        ) {
            return Err(RigidQueryFrameError::InverseMismatch);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn world_point_to_local(self, point: [f64; 3]) -> [f64; 3] {
        transform_point(&self.world_to_local, point)
    }
}

impl Default for RigidQueryFrame {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Shared with `eas3l_compile::frame` / `eas3l_compile::instance` (see the doc on the schema
/// constant). 1e-9 here refused the very matrices those two were widened to
/// accept in a9d99f47, leaving the fix half-applied.
const AFFINE_TOLERANCE: f64 = eas3l_schema::limits::AFFINE_BOTTOM_ROW_TOLERANCE;
const RIGID_TOLERANCE: f64 = 2.0e-10;

fn validate_query_matrix(
    matrix: &[f64; 16],
    role: RigidQueryMatrix,
) -> Result<(), RigidQueryFrameError> {
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(RigidQueryFrameError::NonFiniteMatrix(role));
    }
    if matrix[3].abs() > AFFINE_TOLERANCE
        || matrix[7].abs() > AFFINE_TOLERANCE
        || matrix[11].abs() > AFFINE_TOLERANCE
        || (matrix[15] - 1.0).abs() > AFFINE_TOLERANCE
    {
        return Err(RigidQueryFrameError::NonAffineMatrix(role));
    }

    // The three column vectors must form an orthonormal, right-handed basis.
    for column_a in 0..3 {
        for column_b in 0..3 {
            let dot = (0..3)
                .map(|row| matrix[column_a * 4 + row] * matrix[column_b * 4 + row])
                .sum::<f64>();
            let expected = if column_a == column_b { 1.0 } else { 0.0 };
            if (dot - expected).abs() > RIGID_TOLERANCE {
                return Err(RigidQueryFrameError::NotProperRigid(role));
            }
        }
    }
    let determinant = matrix[0] * (matrix[5] * matrix[10] - matrix[9] * matrix[6])
        - matrix[4] * (matrix[1] * matrix[10] - matrix[9] * matrix[2])
        + matrix[8] * (matrix[1] * matrix[6] - matrix[5] * matrix[2]);
    if determinant <= 0.0 || (determinant - 1.0).abs() > 2.0 * RIGID_TOLERANCE {
        return Err(RigidQueryFrameError::NotProperRigid(role));
    }
    Ok(())
}

fn rigid_inverse(matrix: &[f64; 16]) -> [f64; 16] {
    let translation = [matrix[12], matrix[13], matrix[14]];
    [
        matrix[0],
        matrix[4],
        matrix[8],
        0.0,
        matrix[1],
        matrix[5],
        matrix[9],
        0.0,
        matrix[2],
        matrix[6],
        matrix[10],
        0.0,
        -(matrix[0] * translation[0] + matrix[1] * translation[1] + matrix[2] * translation[2]),
        -(matrix[4] * translation[0] + matrix[5] * translation[1] + matrix[6] * translation[2]),
        -(matrix[8] * translation[0] + matrix[9] * translation[1] + matrix[10] * translation[2]),
        1.0,
    ]
}

fn inverse_pair_within(a: &[f64; 16], b: &[f64; 16], epsilon: f64) -> bool {
    inverse_product_within(a, b, epsilon) && inverse_product_within(b, a, epsilon)
}

fn inverse_product_within(a: &[f64; 16], b: &[f64; 16], epsilon: f64) -> bool {
    for row in 0..4 {
        for column in 0..4 {
            let mut value = 0.0;
            let mut absolute_sum = 0.0;
            for inner in 0..4 {
                let term = a[inner * 4 + row] * b[column * 4 + inner];
                value += term;
                absolute_sum += term.abs();
            }
            let expected = if row == column { 1.0 } else { 0.0 };
            if !value.is_finite() || (value - expected).abs() > epsilon * absolute_sum.max(1.0) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn transform_point(matrix: &[f64; 16], point: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    ]
}

/// Mirror data (bisect mode with smooth blend).
/// Used both as per-primitive mirror and as instruction mirror slot.
#[derive(Clone, Debug)]
pub struct PrimitiveMirror {
    /// Mirror origin in evaluator coordinates (LOCAL when framed).
    pub origin: [f64; 3],
    /// 3 column vectors `[axis_x, axis_y, axis_z]` defining the mirror-local
    /// coordinate frame.  Stored as `axes[col][row]` so that dotting a
    /// evaluator-space vector with column `j` gives the local `j`-th component.
    pub axes: [[f64; 3]; 3],
    /// Bitmask: 1 = X, 2 = Y, 4 = Z.
    pub flags: u32,
    /// Flip flags — same bitmask layout as `flags`.
    pub flip_flags: u32,
    /// Blend radius for the smooth-abs fold.
    pub blend_radius: f64,
    /// Elongate cross-section taper (`<= 0` means 1 = untapered); rides
    /// the slot's spare `origin.w` on the GPU side. A limited BEND
    /// (`flip_flags` bit 0) reads its LOWER limit here. Ignored by every
    /// other deform.
    pub taper: f64,
    /// The slot's spare `_pad5` lane, verbatim (a bit pattern). A limited
    /// BEND keeps its UPPER limit's f32 bits here (the WGSL reads
    /// `bitcast<f32>(_pad5)`); zero for every other kind.
    pub pad5: u32,
}

/// A single instruction for the register VM evaluator — the f64 host mirror of
/// the wire `eas3l_schema::tape::InstructionEntry`.
///
/// The VM is a REGISTER machine: a value-producing op (`OP_EVAL_PRIM`,
/// `OP_BOOLEAN`, `OP_HARD_BOOLEAN`, `OP_SOLIDIFY`, `OP_EMBOSS`, `OP_CARVE`)
/// writes register [`Self::dst`]; a combining op reads
/// [`Self::src_a`] (operand `a` = source/accumulator) + [`Self::src_b`]
/// (operand `b` = target). The compiler's Sethi-Ullman schedule keeps the live
/// register peak at the boolean tree's Strahler number — replacing the old
/// stack discipline (depth == nesting) that overflowed the GPU's 8-slot stack.
#[derive(Clone, Debug, Default)]
pub struct Instruction {
    /// Opcode: OP_EVAL_PRIM, OP_MIRROR, OP_BOOLEAN, OP_SOLIDIFY,
    /// OP_PUSH_POINT, OP_POP_POINT, OP_ARRAY.
    pub op: u32,
    /// Meaning depends on opcode:
    /// - EVAL_PRIM: primitive index
    /// - MIRROR: mirror slot index into `instruction_mirrors`
    /// - BOOLEAN: boolean operation code (0–5)
    /// - BOOL_SCOPE: skip offset (instructions to jump on short-circuit)
    /// - EMBOSS: outer profile class (0–4)
    /// - CARVE: boolean operation code (0–5)
    /// - SOLIDIFY/PUSH/POP: unused (0)
    pub idx: usize,
    /// Blend radius (BOOLEAN), thickness (SOLIDIFY), or strength (EMBOSS).
    pub blend: f64,
    /// Blend profile for BOOLEAN; outer rounding radius for EMBOSS.
    pub profile: f64,
    /// Blend smooth for BOOLEAN; outer chamfer smooth for EMBOSS.
    pub smooth: f64,
    /// Aux int payload.
    /// - BOOL_SCOPE: target primitive index for the bbox short-circuit check.
    /// - EMBOSS: inner edge profile class (0–4).
    /// - LOFT: target-side elongate slot index (Profile B frame).
    pub pad0: usize,
    /// Aux float payload 1. EMBOSS: inner edge rounding radius.
    pub aux1: f64,
    /// Aux float payload 2. EMBOSS: inner edge chamfer smooth.
    /// CARVE: the signed target offset (b' = b - aux2).
    pub aux2: f64,
    /// SSA output register (value-producing ops). Mirrors `InstructionEntry.dst`.
    pub dst: usize,
    /// SSA input register A — operand `a` (source/accumulator) for combines /
    /// the cull-read source for BOOL_SCOPE. Mirrors `InstructionEntry.src_a`.
    pub src_a: usize,
    /// SSA input register B — operand `b` (target) for binary combines.
    /// Mirrors `InstructionEntry.src_b`.
    pub src_b: usize,
    /// Aux int payload 2. Mirrors `InstructionEntry._pad1`.
    /// - EMBOSS: colour flags (`eas3l_schema::tape::EMBOSS_EDGE_TOOL_COLOUR`) —
    ///   SHADE only, no distance arm reads it.
    pub pad1: usize,
}

/// Back-fill SSA register slots on a STACK-ORDER tape that lacks them.
/// Assigns `slot == stack position` — the byte-mirror
/// analogue of `eas3l_compile::compile`'s old stack-order assignment — so a
/// hand-built test tape (built in plain postfix stack order with the register
/// fields defaulted to 0) runs identically on the register VM.
///
/// This is a **no-op when the tape is already register-assigned**: production
/// tapes come Sethi-Ullman scheduled out of `compile.rs` and MUST NOT be
/// overwritten (their reorder makes stack-position assignment wrong). The
/// "unassigned" heuristic: a tape with ≥1 value-producing op where EVERY such
/// op has `dst == 0` (the `Default`). A real compiled tape with ≥2 prims always
/// has a non-zero `dst` somewhere, so it is left untouched; a 1-op standalone
/// tape (`EVAL_PRIM` → dst 0) is identical under both schemes anyway.
pub(crate) fn assign_register_slots(instructions: &mut [Instruction]) {
    let is_value_op = |op: u32| {
        op == OP_EVAL_PRIM
            || op == OP_BOOLEAN
            || op == OP_HARD_BOOLEAN
            || op == OP_SOLIDIFY
            || op == OP_INFILL
            || op == OP_EMBOSS
            || op == OP_CARVE
    };
    let mut saw_value = false;
    let mut any_nonzero_dst = false;
    for ins in instructions.iter() {
        if is_value_op(ins.op) {
            saw_value = true;
            if ins.dst != 0 {
                any_nonzero_dst = true;
                break;
            }
        }
    }
    if !saw_value || any_nonzero_dst {
        return; // empty, or already register-assigned — leave as-is.
    }

    // Stack-position assignment (clamped to the register file). EVAL_PRIM
    // pushes; BOOLEAN / HARD_BOOLEAN / EMBOSS / CARVE pop b(top) +
    // combine into a(below); SOLIDIFY is in-place; BOOL_SCOPE reads the top
    // (source); point/scope ops don't touch the SDF file.
    let max_slot: isize = MAX_EVAL_REGISTERS as isize - 1;
    let mut sp: isize = -1;
    for ins in instructions.iter_mut() {
        match ins.op {
            x if x == OP_EVAL_PRIM => {
                if sp < max_slot {
                    sp += 1;
                }
                ins.dst = sp.max(0) as usize;
            }
            x if x == OP_BOOLEAN || x == OP_HARD_BOOLEAN || x == OP_EMBOSS || x == OP_CARVE => {
                ins.src_b = sp.max(0) as usize; // b = old top
                let a = (sp - 1).max(0);
                ins.src_a = a as usize; // a = operand below b
                ins.dst = a as usize; // result lands in a's slot
                sp -= 1;
            }
            x if x == OP_SOLIDIFY || x == OP_INFILL => {
                let a = sp.max(0) as usize;
                ins.src_a = a;
                ins.dst = a;
            }
            x if x == OP_BOOL_SCOPE => {
                ins.src_a = sp.max(0) as usize; // source distance read for cull
            }
            _ => {} // point/scope ops leave the SDF register file untouched
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{assign_register_slots, Instruction};
    use eas3l_schema::opcodes::{OP_CARVE, OP_EVAL_PRIM};

    #[test]
    fn stack_order_carve_gets_binary_register_slots() {
        let mut tape = vec![
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 0,
                ..Default::default()
            },
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 1,
                ..Default::default()
            },
            Instruction {
                op: OP_CARVE,
                ..Default::default()
            },
        ];

        assign_register_slots(&mut tape);

        assert_eq!(tape[0].dst, 0);
        assert_eq!(tape[1].dst, 1);
        assert_eq!((tape[2].src_a, tape[2].src_b, tape[2].dst), (0, 1, 0));
    }
}

/// A single SDF primitive.
#[derive(Clone, Debug)]
pub struct Primitive {
    /// 4×4 inverse transform matrix (row-major).
    pub inv_matrix: [[f64; 4]; 4],
    /// Primitive type constant (see `primitives.rs`).
    pub prim_type: u32,
    pub rounding: f64,
    /// Rounding profile: 0 = round, 1 = chamfer, 2 = sharp.
    pub profile: f64,
    pub chamfer_smooth: f64,
    /// Cone cap ratio (only relevant for cone / trapezoid).
    pub shape_param: f64,
    pub half_extents: [f64; 3],
    /// Evaluator-space axis-aligned bounding box. This is world space for an
    /// identity/legacy evaluator and LOCAL for a framed evaluator.
    /// Used by `OP_BOOL_SCOPE` to safely short-circuit
    /// subtract evaluations when the query point is outside the target's
    /// padded bbox. Scene-built evaluators replace this with an already-padded
    /// expression influence bbox — the evaluator-level marker prevents a
    /// second local expansion, matching WGSL's `PrimBBox.preinflated`.
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    /// Minimum axis scale extracted from `matrix_world`.
    pub min_scale: f64,
    /// Packed curve rows. CURVE / NGON / TEXT: the rounded-polygon buffer
    /// (header + 3 vec4 per vertex — see `sd_curve_faces_2d`), extruded by
    /// `sd_curve_faces`. CURVE_REVOLVE: the same rows for its profile, read
    /// at (distance from the axis, height) by `sd_curve_revolve`. CURVE_TUBE:
    /// the swept-sphere tube buffer `sd_curve_tube` walks. CURVE_RAIL: the
    /// rail buffer `sd_curve_rail` walks. SCREW: two constant analytic
    /// parameter rows (no curve walk or mesh grid). `None` renders void.
    pub curve_faces: Option<Vec<[f64; 4]>>,
    /// Pre-computed: radius for sphere/cylinder/cone (min of half_ext x,y).
    pub precomp_r: f64,
    /// Pre-computed cone geometry (only valid for PRIM_CONE).
    pub cone_n_x: f64,
    pub cone_n_y: f64,
    /// Whether the curve is cyclic (closed loop) — for CURVE_TUBE.
    pub is_cyclic: bool,
    /// Bevel radius for prism polygon edges.
    pub bevel: f64,
    /// Bevel rounding profile (0=round, 1=chamfer, 2=sharp, 3=cubic, 4=circular).
    pub bevel_profile: f64,
    /// Bevel chamfer smooth radius.
    pub bevel_chamfer_smooth: f64,
    /// The Field's own Taper (0 straight, 1 pointed) of a PRISM, NGON,
    /// CURVE (an Outline) or TEXT; 0 on every other prim.
    pub taper: f64,
    /// Baked signed-distance grid for PRIM_MESH — the prim's whole SDF,
    /// sampled trilinearly in the prim-local (bbox-centered) frame
    /// (`MeshSdfGrid::sample`). `None` on every other prim type; a MESH prim
    /// without its grid renders void (1e10), same contract as a CURVE with
    /// no buffer. Arc: the same grid is shared across evaluator rebuilds
    /// without copying the multi-MB payload.
    pub grid: Option<std::sync::Arc<crate::mesh_sdf::MeshSdfGrid>>,
    /// Immutable numeric leaves and final lift for PRIM_PROFILE. The shared
    /// register tape evaluates this table; it is not a nested interpreter.
    pub profile_payload: Option<std::sync::Arc<crate::field2::ProfilePayload>>,
}

// ---------------------------------------------------------------------------
// Domain deformation helpers
// ---------------------------------------------------------------------------
