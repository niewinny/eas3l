//! SDF Evaluator — evaluates signed-distance fields for collections of
//! primitives with boolean operations, mirroring, and solidify modifiers.
//!
//! The instruction VM walks a flat register tape — explicit `dst`/`src_a`/`src_b`
//! SSA slots — the f64 byte-mirror of the GPU's
//! `texture_helpers/vm.wgsl::vmWalk`.

mod domain_ops;

/// Canonical Bend point mapping, shared by field evaluation and authoring
/// queries. Axis 0 is X, 1 is Y and 2 is Z; callers validate finite inputs and
/// sorted optional limits before using this low-level operation.
pub fn bend_warp_point(
    p: [f64; 3],
    strength: f64,
    axis: usize,
    limits: Option<[f64; 2]>,
) -> [f64; 3] {
    domain_ops::op_bend(p, strength, axis, limits)
}
mod blend_midpoint;
mod infill;
mod vm;
use crate::booleans::{apply_boolean_with_profile, op_emboss, op_smooth_union_n, op_solidify};
use crate::bvh::EvalEnvelopes;
use crate::math_helpers::smooth_abs;
use crate::primitives::{
    eval_primitive, sd_curve_faces_tapered, sd_curve_rail, sd_curve_revolve, sd_curve_tube,
    sd_screw, sd_tapered_box, PRIM_BOX, PRIM_CONE, PRIM_CURVE, PRIM_CURVE_RAIL, PRIM_CURVE_REVOLVE,
    PRIM_CURVE_TUBE, PRIM_MESH, PRIM_NGON, PRIM_SCREW, PRIM_TEXT,
};
use domain_ops::*;

/// Cage injectivity, for callers outside the evaluator: the authoring side
/// needs it to keep a drag out of the fold regime, and the bake side needs it
/// to know whether an inverse-based strategy is even applicable.
pub use domain_ops::{
    ffd_cage_fold_margin, ffd_cage_injectivity, ffd_drag_clamp_t, FfdInjectivity,
    FFD_FOLD_MARGIN_LIMIT,
};
use rayon::prelude::*;

// Capacity + opcode + modifier-type constants — single source of truth in `schema`.
pub use eas3l_schema::opcodes::{
    OP_ARRAY, OP_BEND, OP_BISECT, OP_BOOLEAN, OP_BOOL_SCOPE, OP_CARVE, OP_CURVE_SWEEP, OP_ELONGATE,
    OP_EMBOSS, OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT, OP_HARD_BOOLEAN, OP_INFILL, OP_LATTICE,
    OP_LOFT, OP_LOFT_COLLAPSE, OP_MIRROR, OP_POLYLINE_BISECT, OP_POP_POINT, OP_PUSH_POINT,
    OP_REVOLVE, OP_SMOOTH_UNION_N, OP_SOLIDIFY, OP_SWEEP_CAP, OP_TAPER, OP_TWIST,
};
pub use eas3l_schema::opcodes::{OP_PROFILE_COMBINE, OP_PROFILE_LEAF, OP_PROFILE_LIFT};
use eas3l_schema::primitives::PRIM_PROFILE;

mod checked;
mod checked_vm;
pub use checked::{
    validate as validate_instruction_tape,
    validate_with_profiles as validate_instruction_tape_with_profiles, ProfileOwnerRef, TapeError,
    TapeErrorKind,
};
mod types;
pub(crate) use types::assign_register_slots;
pub use types::{
    Instruction, Primitive, PrimitiveMirror, RigidQueryFrame, RigidQueryFrameError,
    RigidQueryMatrix, IDENTITY_QUERY_MATRIX_F64,
};

// Register-file size for the CPU instruction VM.
// The tape is a register machine now (each value-producing op writes an
// explicit `dst`, each combine reads `src_a`/`src_b`); the Sethi-Ullman
// compiler keeps the live peak ≤ the boolean tree's Strahler number (≤9 for
// 256 prims). The CPU and GPU files are the SAME size (no asymmetry — the old
// GPU-8 stack is what silently corrupted deep renders). See
// eas3l_schema::limits::MAX_EVAL_REGISTERS for the rationale.
const MAX_EVAL_REGISTERS: usize = eas3l_schema::limits::MAX_EVAL_REGISTERS;
// Point-stack depth — folded by scopes only (mirror/array/twist/bend +
// BOOL_SCOPE bracket), so it tracks scope nesting, not boolean nesting.
const MAX_POINT_STACK: usize = eas3l_schema::limits::MAX_POINT_STACK;

// Maximum array copies an OP_ARRAY fold lists beside the nearest one (the
// six nearest others, ±3 cells in the middle of a line). It caps both the
// eval cost and the VM state footprint. Mirrored by the WGSL VM — keep in
// sync with `mirror.wgsl::applyArrayFold` / `texture_helpers/vm.wgsl`.
const MAX_ARRAY_NEIGHBORS: usize = 6;

/// Per-op colour interpolant matched to the SDF blend factor — the f64
/// byte-mirror of `texture_helpers/accessors.wgsl::blendH`. Convention: `h = 0` ⇒ A
/// wins (mix toward `cA`), `h = 1` ⇒ B wins. Every boolean — union, subtract,
/// intersect, hard or smooth — uses the SAME `h` its smin/smax produced, so
/// the colour seam always lands exactly on the geometric seam (the lockstep
/// the GPU SHADE walk uses, replacing the old decoupled per-prim softmin).
#[inline]
fn blend_h(a: f64, b: f64, k: f64, op: u32) -> f64 {
    use eas3l_schema::booleans::{
        BOOL_OP_SMOOTH_SUBTRACT, BOOL_OP_SMOOTH_UNION, BOOL_OP_SUBTRACT, BOOL_OP_UNION,
    };
    let is_union = op == BOOL_OP_UNION || op == BOOL_OP_SMOOTH_UNION;
    let is_subtract = op == BOOL_OP_SUBTRACT || op == BOOL_OP_SMOOTH_SUBTRACT;
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        if is_union {
            return if a < b { 0.0 } else { 1.0 };
        }
        if is_subtract {
            return if -b > a { 1.0 } else { 0.0 };
        }
        return if b > a { 1.0 } else { 0.0 };
    }
    if is_union {
        return (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
    }
    if is_subtract {
        return (0.5 - 0.5 * (a + b) / k).clamp(0.0, 1.0);
    }
    (0.5 - 0.5 * (a - b) / k).clamp(0.0, 1.0)
}

/// Linear RGB interpolation `a + (b - a) * h` (mirror of WGSL `mix(cA, cB, h)`).
#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], h: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * h,
        a[1] + (b[1] - a[1]) * h,
        a[2] + (b[2] - a[2]) * h,
    ]
}

/// SDF value written to an OP_EVAL_PRIM's `dst` register when the eval is
/// short-circuited by the spatial cull (the query point lies outside the
/// primitive's envelope). Chosen large enough that it dominates any
/// subsequent `min` in a union/smooth-union, while staying well below
/// `f64::INFINITY` so arithmetic stays well-behaved.
pub const SDF_CULL_VALUE: f64 = 1.0e10;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// SDFEvaluator
// ---------------------------------------------------------------------------

/// Main SDF evaluator — holds the scene description and provides evaluation
/// methods that mirror the GPU shader logic.
pub struct SDFEvaluator {
    pub primitives: Vec<Primitive>,
    /// `primitives.len()` when the tape was admitted: the table is public, and a
    /// tape checked against one table must not run on another.
    admitted_primitives: usize,
    /// Flat instruction list the register VM walks.
    instructions: Vec<Instruction>,
    /// Mirror entries referenced by OP_MIRROR instructions (by slot index).
    instruction_mirrors: Vec<PrimitiveMirror>,
    /// Immutable canonical tape capability; never inferred per query.
    new_ops: bool,
    /// Explicit mathematical empty set, distinct from legacy missing inputs.
    known_empty: bool,
    /// Per-instruction LOCAL envelopes used to short-circuit
    /// `OP_EVAL_PRIM` when the query point can't influence the result.
    /// Indexed by instruction position; `None` entries are non-EVAL_PRIM
    /// instructions or prims inside a deformation scope.
    envelopes: EvalEnvelopes,
    /// `Primitive.bbox_*` already stores expression-derived influence rather
    /// than a tight primitive box. `OP_BOOL_SCOPE` must then consume it
    /// directly instead of adding its local threshold again.
    prim_bboxes_preinflated: bool,
    /// Proper-rigid presentation of the evaluator's LOCAL field.
    /// Public APIs consume world coordinates; VM, primitives, scopes and
    /// envelopes consume LOCAL coordinates.
    query_frame: RigidQueryFrame,
    /// Fast path preserving the pre-frame cost and exact arithmetic of every
    /// legacy/identity evaluator.
    query_frame_is_identity: bool,
}

impl SDFEvaluator {
    /// Pre-compute geometry constants for all primitives (shared by both constructors).
    fn precompute_primitives(primitives: &mut [Primitive]) {
        for (i, prim) in primitives.iter_mut().enumerate() {
            let he = prim.half_extents;
            prim.precomp_r = he[0].min(he[1]);

            // Cone geometry: normal direction for the slant face
            if prim.prim_type == PRIM_CONE {
                let r = prim.precomp_r;
                let top_radius = r * prim.shape_param;
                let h = he[2];
                let k2x = top_radius - r;
                let k2y = 2.0 * h;
                let l = (k2x * k2x + k2y * k2y).sqrt();
                if l > 1e-20 {
                    let cone_dir_x = k2x / l;
                    let cone_dir_y = k2y / l;
                    prim.cone_n_x = cone_dir_y;
                    prim.cone_n_y = -cone_dir_x;
                }
            }

            // Warn when curve primitives are missing required vertex data
            match prim.prim_type {
                PRIM_CURVE => {
                    if prim.curve_faces.is_none() {
                        eprintln!(
                            "[eas3l_native] WARNING: Primitive {} (CURVE) has no curve_faces — \
                             will return 1e10 (check the curve object exists)",
                            i
                        );
                    }
                }
                PRIM_NGON => {
                    if prim.curve_faces.is_none() {
                        eprintln!(
                            "[eas3l_native] WARNING: Primitive {} (NGON) has no curve_faces - \
                             will return 1e10 (check the ngon has >= 3 vertices)",
                            i
                        );
                    }
                }
                PRIM_TEXT => {
                    if prim.curve_faces.is_none() {
                        eprintln!(
                            "[eas3l_native] WARNING: Primitive {} (TEXT) has no curve_faces - \
                             will return 1e10 (check the text has glyph outlines)",
                            i
                        );
                    }
                }
                PRIM_CURVE_REVOLVE if prim.curve_faces.is_none() => {
                    eprintln!(
                        "[eas3l_native] WARNING: Primitive {} (CURVE_REVOLVE) has no profile rows — \
                         will return 1e10 (check that the curve object exists)",
                        i
                    );
                }
                PRIM_CURVE_TUBE if prim.curve_faces.is_none() => {
                    eprintln!(
                        "[eas3l_native] WARNING: Primitive {} (CURVE_TUBE) has no tube rows — \
                         will return 1e10 (check that the curve object exists)",
                        i
                    );
                }
                PRIM_CURVE_RAIL if prim.curve_faces.is_none() => {
                    eprintln!(
                        "[eas3l_native] WARNING: Primitive {} (CURVE_RAIL) has no rail rows —                          will return 1e10 (check that the shape has a path)",
                        i
                    );
                }
                PRIM_MESH if prim.grid.is_none() => {
                    eprintln!(
                        "[eas3l_native] WARNING: Primitive {} (MESH) has no baked grid — \
                         will return 1e10 (pass mesh_grids to from_esdl / re-bake the mesh)",
                        i
                    );
                }
                _ => {}
            }
        }
    }

    /// The mathematical empty field. Finite checked distance queries return
    /// +infinity; material and derivative queries report NO_SURFACE. This is
    /// never inferred from numeric overflow or an absent legacy source.
    pub fn new_known_empty() -> Self {
        let mut evaluator =
            Self::from_admitted_instructions(Vec::new(), Vec::new(), Vec::new(), true);
        evaluator.known_empty = true;
        evaluator
    }

    pub fn is_known_empty(&self) -> bool {
        self.known_empty
    }

    /// Create a new evaluator with instruction VM mode.
    ///
    /// When instructions are provided, evaluation uses the flat register VM
    /// (matching the GPU shader's `evalInstructions()` / `vmWalk`). Mirrors are
    /// referenced by slot index into `instruction_mirrors`.
    ///
    /// ## Register-slot back-fill
    ///
    /// Production tapes come from `eas3l_compile::compile` already carrying
    /// SSA register slots (`dst`/`src_a`/`src_b`), Sethi-Ullman scheduled. But
    /// a handful of hand-built test tapes (and any legacy caller) build
    /// `Instruction`s in plain STACK ORDER with the register fields left at
    /// their `Default` (all 0). For legacy opcodes, [`assign_register_slots`] detects that case
    /// (every value-producing op has `dst == 0`) and assigns stack-position
    /// slots so those tapes still run on the register VM — WITHOUT touching a
    /// real compiled (reordered) tape, whose slots must be preserved. New-op
    /// tapes instead require explicit registers and checked admission.
    pub fn new_with_instructions(
        primitives: Vec<Primitive>,
        mut instructions: Vec<Instruction>,
        instruction_mirrors: Vec<PrimitiveMirror>,
    ) -> Self {
        if checked::has_new_ops(&instructions)
            || checked::has_profile_eval(&instructions, &primitives)
        {
            return Self::try_new_with_instructions(primitives, instructions, instruction_mirrors)
                .expect("new-op tape must pass checked construction");
        }
        assign_register_slots(&mut instructions);
        Self::from_admitted_instructions(primitives, instructions, instruction_mirrors, false)
    }

    /// Validate new opcodes without the legacy register-backfill heuristic.
    /// Ordinary tapes retain the original compatibility constructor behavior.
    pub fn try_new_with_instructions(
        primitives: Vec<Primitive>,
        mut instructions: Vec<Instruction>,
        instruction_mirrors: Vec<PrimitiveMirror>,
    ) -> Result<Self, TapeError> {
        if checked::has_profile_eval(&instructions, &primitives) {
            return Err(TapeError::invalid(
                0,
                "profile primitives require a flat profile program",
            ));
        }
        if !checked::has_new_ops(&instructions) {
            return Ok(Self::new_with_instructions(
                primitives,
                instructions,
                instruction_mirrors,
            ));
        }
        for instruction in &mut instructions {
            if instruction.op == OP_SMOOTH_UNION_N {
                if !instruction.blend.is_finite()
                    || instruction.blend < 0.0
                    || !(instruction.blend as f32).is_finite()
                {
                    return Err(TapeError::invalid(
                        0,
                        "N-way width cannot be encoded as finite nonnegative f32",
                    ));
                }
                instruction.blend = f64::from(instruction.blend as f32);
            }
        }
        if checked::has_profile_ops(&instructions) {
            let owners = checked::profile_owners(&primitives);
            checked::validate_with_profiles(&instructions, &instruction_mirrors, &owners)?;
        } else {
            checked::validate(&instructions, &instruction_mirrors, primitives.len())?;
        }
        Ok(Self::from_admitted_instructions(
            primitives,
            instructions,
            instruction_mirrors,
            true,
        ))
    }

    fn from_admitted_instructions(
        mut primitives: Vec<Primitive>,
        instructions: Vec<Instruction>,
        instruction_mirrors: Vec<PrimitiveMirror>,
        new_ops: bool,
    ) -> Self {
        Self::precompute_primitives(&mut primitives);

        let envelopes = if new_ops {
            EvalEnvelopes::from_precomputed(vec![None; instructions.len()])
        } else {
            EvalEnvelopes::build(&primitives, &instructions)
        };
        Self {
            admitted_primitives: primitives.len(),
            primitives,
            instructions,
            instruction_mirrors,
            new_ops,
            known_empty: false,
            envelopes,
            prim_bboxes_preinflated: false,
            query_frame: RigidQueryFrame::IDENTITY,
            query_frame_is_identity: true,
        }
    }

    /// Present this evaluator's LOCAL field through a proper-rigid
    /// local-to-world frame.
    ///
    /// The frame's inverse is re-derived from its authoritative forward
    /// matrix before installation. This keeps `world_to_local` derived even
    /// when a caller assembled the public data struct directly.
    pub fn try_with_query_frame(
        mut self,
        frame: RigidQueryFrame,
    ) -> Result<Self, RigidQueryFrameError> {
        let frame = RigidQueryFrame::try_new(frame.local_to_world)?;
        self.query_frame_is_identity = frame == RigidQueryFrame::IDENTITY;
        self.query_frame = frame;
        Ok(self)
    }

    /// Replace the legacy tape-wide scalar envelopes with expression-derived
    /// per-instruction regions. The vector is indexed by canonical tape slot;
    /// `None` keeps that evaluation all-active.
    #[must_use]
    pub fn with_precomputed_envelopes(mut self, per_instr: Vec<Option<crate::bvh::Aabb>>) -> Self {
        assert!(
            !self.new_ops || per_instr.iter().all(Option::is_none),
            "new-op tape envelopes require occurrence-aware qualification"
        );
        assert_eq!(
            per_instr.len(),
            self.instructions.len(),
            "precomputed envelope count must match the canonical tape",
        );
        self.envelopes = EvalEnvelopes::from_precomputed(per_instr);
        self.prim_bboxes_preinflated = true;
        self
    }

    // -- internal helpers ---------------------------------------------------

    /// Cross the public world -> LOCAL query boundary.
    #[inline]
    fn world_point_to_local(&self, point: [f64; 3]) -> [f64; 3] {
        if self.query_frame_is_identity {
            point
        } else {
            self.query_frame.world_point_to_local(point)
        }
    }

    /// Transform an evaluator LOCAL point to member SDF coordinates using the
    /// member's inverse matrix.
    ///
    /// Blender's Python Matrix API is row-major: `Matrix[row][col]`.
    /// PyO3 extracts it as `Vec<Vec<f64>>` with `m[row][col]` layout.
    /// Standard matrix-vector multiply: `local[i] = sum_j m[i][j] * v[j]`.
    #[inline]
    fn transform_to_local(&self, point: [f64; 3], prim_idx: usize) -> [f64; 3] {
        let m = &self.primitives[prim_idx].inv_matrix;
        let px = point[0];
        let py = point[1];
        let pz = point[2];
        [
            px * m[0][0] + py * m[0][1] + pz * m[0][2] + m[0][3],
            px * m[1][0] + py * m[1][1] + pz * m[1][2] + m[1][3],
            px * m[2][0] + py * m[2][1] + pz * m[2][2] + m[2][3],
        ]
    }

    /// Evaluate a compiled leaf, including a Box constructed before rounding.
    #[inline]
    fn eval_instruction_primitive(&self, ins: &Instruction, point: [f64; 3]) -> f64 {
        let prim = &self.primitives[ins.idx];
        if prim.prim_type == PRIM_BOX && (1..=3).contains(&ins.pad0) {
            let local = self.transform_to_local(point, ins.idx);
            return sd_tapered_box(
                local,
                prim.half_extents,
                prim.rounding,
                prim.profile,
                prim.chamfer_smooth,
                ins.pad0 - 1,
                [ins.blend, ins.profile, ins.smooth, ins.aux1],
            ) * prim.min_scale;
        }
        self.eval_primitive_at_point(ins.idx, point)
    }

    /// Evaluate a single primitive SDF at a point (no mirror).
    #[inline]
    fn eval_primitive_at_point(&self, prim_idx: usize, point: [f64; 3]) -> f64 {
        let local = self.transform_to_local(point, prim_idx);
        let prim = &self.primitives[prim_idx];

        let d = if prim.prim_type == PRIM_SCREW {
            prim.curve_faces
                .as_deref()
                .map_or(1e10, |rows| sd_screw(local, prim.half_extents, rows))
        } else if prim.prim_type == PRIM_CURVE_TUBE {
            // Tube: the swept-sphere field over the packed tube rows.
            if let Some(ref rows) = prim.curve_faces {
                sd_curve_tube(local, prim.shape_param, rows)
            } else {
                1e10
            }
        } else if prim.prim_type == PRIM_CURVE_RAIL {
            // Rail: the section swept along the packed rail rows.
            if let Some(ref rows) = prim.curve_faces {
                sd_curve_rail(
                    local,
                    prim.shape_param,
                    prim.rounding,
                    prim.profile,
                    prim.chamfer_smooth,
                    rows,
                )
            } else {
                1e10
            }
        } else if prim.prim_type == PRIM_CURVE_REVOLVE {
            // Revolve: fold 3D→2D via (length(xy), z), read the profile's rows
            if let Some(ref rows) = prim.curve_faces {
                // (`chamfer_smooth` is a revolve's notch rounding, the
                // builder's: `eas3l_compile::curve::revolve_notch_rounding`.)
                sd_curve_revolve(
                    local,
                    prim.shape_param,
                    prim.rounding,
                    prim.chamfer_smooth,
                    rows,
                )
            } else {
                1e10
            }
        } else if prim.prim_type == PRIM_MESH {
            // Mesh prim: the baked grid IS the SDF. `sample` handles the
            // trilinear interior and the conservative far field; a missing
            // grid renders void, matching the curve-buffer contract (and
            // the GPU, which has no fallback either).
            if let Some(ref grid) = prim.grid {
                grid.sample(local)
            } else {
                1e10
            }
        } else if prim.prim_type == PRIM_CURVE
            || prim.prim_type == PRIM_NGON
            || prim.prim_type == PRIM_TEXT
        {
            // v3 depth profile: a circumscribing rounded polygon (point-to-point
            // tangent faces joined by curvature-sized corner arcs). The GPU has
            // no CURVE fallback, so neither does the mesher — an empty/missing
            // buffer renders void (1e10), keeping mesher and viewport in lockstep.
            // NGON shares this exact path: its buffer is a DIRECT rounded polygon
            // (user points + per-vertex radii) rather than Bezier-derived, but it
            // is the same (1+3N)x4 layout sd_curve_faces reads. TEXT packs MANY
            // such polygons back to back (one per glyph contour); the walk loops
            // over them with one shared parity, so holes render as holes.
            if let Some(ref faces) = prim.curve_faces {
                sd_curve_faces_tapered(
                    local,
                    prim.half_extents,
                    prim.rounding,
                    prim.profile,
                    prim.chamfer_smooth,
                    prim.taper,
                    faces,
                )
            } else {
                1e10
            }
        } else {
            eval_primitive(
                prim.prim_type,
                local,
                prim.rounding,
                prim.profile,
                prim.chamfer_smooth,
                prim.shape_param,
                prim.half_extents,
                prim.cone_n_x,
                prim.cone_n_y,
                prim.bevel,
                prim.bevel_profile,
                prim.bevel_chamfer_smooth,
                prim.taper,
            )
        };

        d * prim.min_scale
    }

    /// Apply an instruction mirror (by slot index) to a point.
    #[inline]
    fn apply_instruction_mirror(&self, slot: usize, point: [f64; 3]) -> [f64; 3] {
        let mirror = match self.instruction_mirrors.get(slot) {
            Some(m) => m,
            None => return point,
        };

        let flags = mirror.flags;
        let flip_flags = mirror.flip_flags;
        let k = mirror.blend_radius;
        let origin = &mirror.origin;
        let axes = &mirror.axes;

        let rel = [
            point[0] - origin[0],
            point[1] - origin[1],
            point[2] - origin[2],
        ];

        let mut local = [
            rel[0] * axes[0][0] + rel[1] * axes[0][1] + rel[2] * axes[0][2],
            rel[0] * axes[1][0] + rel[1] * axes[1][1] + rel[2] * axes[1][2],
            rel[0] * axes[2][0] + rel[1] * axes[2][1] + rel[2] * axes[2][2],
        ];

        if flags & 1 != 0 {
            local[0] = smooth_abs(local[0], k);
            if flip_flags & 1 != 0 {
                local[0] = -local[0];
            }
        }
        if flags & 2 != 0 {
            local[1] = smooth_abs(local[1], k);
            if flip_flags & 2 != 0 {
                local[1] = -local[1];
            }
        }
        if flags & 4 != 0 {
            local[2] = smooth_abs(local[2], k);
            if flip_flags & 4 != 0 {
                local[2] = -local[2];
            }
        }

        [
            origin[0] + local[0] * axes[0][0] + local[1] * axes[1][0] + local[2] * axes[2][0],
            origin[1] + local[0] * axes[0][1] + local[1] * axes[1][1] + local[2] * axes[2][1],
            origin[2] + local[0] * axes[0][2] + local[1] * axes[1][2] + local[2] * axes[2][2],
        ]
    }

    /// Evaluate a LOCAL point using the flat instruction VM (matches
    /// WGSL evalInstructions in texture_helpers/).
    #[inline]
    fn eval_instructions(&self, point: [f64; 3]) -> f64 {
        self.run_vm::<false>(&self.instructions, true, point, &[], &[])
            .0
    }

    /// Evaluate SDF without envelope culling.
    ///
    /// `eval_instructions` substitutes `SDF_CULL_VALUE = 1e10` for any
    /// `OP_EVAL_PRIM` whose static envelope doesn't contain the query
    /// point. That's fine for mesh extraction (the inflated value is
    /// discarded by the subsequent `min` in any union/smooth-union),
    /// but it makes the returned distance unreliable for consumers
    /// that need a tight estimate of distance-to-nearest-surface —
    /// the CPU mesher's gradient evaluation being the primary consumer
    /// (envelope-cull discontinuities in central-difference normals corrupt QEF results).
    ///
    /// This variant runs the canonical tape with `use_envelope_cull =
    /// false` so primitives evaluate analytically everywhere. Slower
    /// per sample by exactly the amount the cull was saving — only use
    /// when the caller specifically needs the exact value.
    #[inline]
    pub fn evaluate_single_exact(&self, point: [f64; 3]) -> f64 {
        if self.new_ops {
            return self
                .try_evaluate_single_exact(point)
                .expect("new-op query failed; use try_evaluate_single_exact");
        }

        let local_point = self.world_point_to_local(point);
        self.run_vm::<false>(&self.instructions, false, local_point, &[], &[])
            .0
    }

    /// Cull-free batch eval — same semantics as `evaluate_single_exact`,
    /// parallel via rayon over chunks of `points`.
    pub fn evaluate_exact(&self, points: &[[f64; 3]]) -> Vec<f64> {
        if self.new_ops {
            return self
                .try_evaluate_exact(points)
                .expect("new-op query failed; use try_evaluate_exact");
        }

        let mut results = vec![0.0f64; points.len()];
        results
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * 1024;
                for (i, val) in chunk.iter_mut().enumerate() {
                    let local_point = self.world_point_to_local(points[base + i]);
                    *val = self
                        .run_vm::<false>(&self.instructions, false, local_point, &[], &[])
                        .0;
                }
            });
        results
    }

    // -- public API ---------------------------------------------------------

    /// Evaluate the SDF at a single world-space point.
    pub fn evaluate_single(&self, point: [f64; 3]) -> f64 {
        if self.new_ops {
            return self
                .try_evaluate_single_exact(point)
                .expect("new-op query failed; use try_evaluate_single_exact");
        }

        if self.primitives.is_empty() {
            return 1e10;
        }
        self.eval_instructions(self.world_point_to_local(point))
    }

    /// Evaluate the SDF at multiple world-space points using rayon parallelism.
    /// Per-point material colour via the lockstep colour VM — the f64
    /// byte-mirror of the GPU `vmWalk(VM_SHADE)`. `prim_colors[i]` /
    /// `prim_blends[i]` are the per-prim RGB + colour-blend reach (the GPU's
    /// `vmColorTable` / `vmBlendTable`, sourced from each prim's
    /// `material_color` / `material_blend`). Returns flat RGBA (A = 1) so the
    /// convert path can bake a colour attribute that MATCHES the viewport
    /// (replacing the old decoupled-softmin approximation). An empty tape yields
    /// the first colour, or the neutral fallback.
    ///
    /// `use_envelope_cull = false`: the GPU SHADE walk evaluates every prim at
    /// the hit point (no per-tile prune), so we do too — colour accuracy over
    /// the march-time cull.
    pub fn evaluate_colors(
        &self,
        points: &[[f64; 3]],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> Vec<[f32; 4]> {
        if self.new_ops {
            return self
                .try_evaluate_colors(points, prim_colors, prim_blends)
                .expect("new-op query failed; use try_evaluate_colors");
        }

        points
            .par_iter()
            .map(|&p| {
                let local_point = self.world_point_to_local(p);
                let (_d, c) = self.run_vm::<true>(
                    &self.instructions,
                    false,
                    local_point,
                    prim_colors,
                    prim_blends,
                );
                [c[0], c[1], c[2], 1.0]
            })
            .collect()
    }

    pub fn evaluate(&self, points: &[[f64; 3]]) -> Vec<f64> {
        if self.new_ops {
            return self
                .try_evaluate_exact(points)
                .expect("new-op query failed; use try_evaluate_exact");
        }

        let mut results = vec![0.0f64; points.len()];
        results
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * 1024;
                for (i, val) in chunk.iter_mut().enumerate() {
                    let local_point = self.world_point_to_local(points[base + i]);
                    *val = self.eval_instructions(local_point);
                }
            });
        results
    }

    /// Compute the gradient at a single point via central differences.
    ///
    /// Uses the **cull-free** tape (`evaluate_single_exact`, i.e.
    /// `use_envelope_cull = false`). The envelope cull substitutes
    /// `SDF_CULL_VALUE = 1e10` for primitives whose static envelope doesn't
    /// contain the tap point; for a subtract (`max(a, -b, …)`) that snaps the
    /// result to the minuend `a` whenever a central-difference tap straddles
    /// the subtrahend's envelope boundary, so the difference quotient either
    /// flips/zeroes the normal or blows up to `±SDF_CULL_VALUE/(2 eps)`. The
    /// QEF consumes these gradients as surface normals, so culling here
    /// mispositions verts and produces flat cuts at blend intersections. This
    /// mirrors the corner-value sampling, which already runs cull-free via
    /// `evaluate_exact` (see the `dual_contouring.rs` comment, ~L222).
    pub fn gradient_single(&self, point: [f64; 3], eps: f64) -> [f64; 3] {
        if self.known_empty {
            return self
                .try_gradient(&[point], eps)
                .expect("known-empty derivative has no surface; use try_gradient")[0];
        }
        if self.primitives.is_empty() {
            return [0.0; 3];
        }
        let eps = eps.max(1e-20);
        let inv_2eps = 1.0 / (2.0 * eps);
        let xp = self.evaluate_single_exact([point[0] + eps, point[1], point[2]]);
        let xn = self.evaluate_single_exact([point[0] - eps, point[1], point[2]]);
        let yp = self.evaluate_single_exact([point[0], point[1] + eps, point[2]]);
        let yn = self.evaluate_single_exact([point[0], point[1] - eps, point[2]]);
        let zp = self.evaluate_single_exact([point[0], point[1], point[2] + eps]);
        let zn = self.evaluate_single_exact([point[0], point[1], point[2] - eps]);
        [
            (xp - xn) * inv_2eps,
            (yp - yn) * inv_2eps,
            (zp - zn) * inv_2eps,
        ]
    }

    /// Compute gradients at multiple world-space points by central
    /// differences, rayon-parallel over the OUTPUT.
    ///
    /// Each point's six taps (`±eps` per axis) are evaluated in place inside
    /// its output chunk, so the only allocation is the result (24 B/point).
    /// The original formulation materialised all 6N tap points as one batch
    /// for a single `evaluate_exact` call (144 B/point of points + 48 B/point
    /// of values on top of the result); the taps, the per-point VM call
    /// (`world_point_to_local` + `run_vm::<false>`) and `(+ − −) · (0.5 / eps)`
    /// are unchanged, so every component is
    /// bit-identical (`gradient_is_bit_identical_to_the_6n_batch_oracle`).
    ///
    /// The taps run through the **cull-free** path (`use_envelope_cull =
    /// false`, as `evaluate_exact`). See `gradient_single` for why the
    /// envelope cull corrupts central-difference normals near a subtract
    /// target's envelope boundary.
    pub fn gradient(&self, points: &[[f64; 3]], eps: f64) -> Vec<[f64; 3]> {
        if self.new_ops {
            let eps = eps.max(1e-20);
            return points
                .par_iter()
                .map(|p| {
                    self.try_gradient(&[*p], eps)
                        .expect("new-op query failed; use try_gradient")[0]
                })
                .collect();
        }

        /// Points per rayon task (6 taps each — about the 1024-tap chunks
        /// `evaluate_exact` hands out).
        const CHUNK: usize = 256;
        let n = points.len();
        if n == 0 {
            return Vec::new();
        }
        let eps = eps.max(1e-20);
        let inv_2eps = 0.5 / eps;

        let mut out = vec![[0.0f64; 3]; n];
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * CHUNK;
                let tap = |p: [f64; 3]| -> f64 {
                    let local_point = self.world_point_to_local(p);
                    self.run_vm::<false>(&self.instructions, false, local_point, &[], &[])
                        .0
                };
                for (i, g) in chunk.iter_mut().enumerate() {
                    let p = points[base + i];
                    let xp = tap([p[0] + eps, p[1], p[2]]);
                    let xn = tap([p[0] - eps, p[1], p[2]]);
                    let yp = tap([p[0], p[1] + eps, p[2]]);
                    let yn = tap([p[0], p[1] - eps, p[2]]);
                    let zp = tap([p[0], p[1], p[2] + eps]);
                    let zn = tap([p[0], p[1], p[2] - eps]);
                    *g = [
                        (xp - xn) * inv_2eps,
                        (yp - yn) * inv_2eps,
                        (zp - zn) * inv_2eps,
                    ];
                }
            });
        out
    }
}

#[cfg(test)]
mod field_frame_tests;
#[cfg(test)]
mod profile_vm_tests;
#[cfg(test)]
mod tests;
