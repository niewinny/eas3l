//! SDF instruction-VM opcodes.
//!
//! Same opcode stream is consumed by:
//! * the Rust CPU register VM (`eas3l_sdf::evaluator::run_vm`)
//! * the fused WGSL VM (`shaders/wgsl/texture_helpers/vm.wgsl::vmWalk`), whose
//!   three channels (VM_DISTANCE / VM_SHADE / VM_OWNER) naga const-folds from
//!   the one walker body
//!
//! Values are stable wire format. NEVER renumber; only append.

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Opcode {
    EvalPrim = 0,
    Mirror = 1,
    Boolean = 2,
    Solidify = 3,
    PushPoint = 4,
    PopPoint = 5,
    Array = 6,
    Emboss = 7,
    HardBoolean = 8,
    BoolScope = 9,
    Twist = 10,
    Bend = 11,
    Bisect = 12,
    /// Fence bisect: intersect the field with a fold of connected plane
    /// half-spaces (`idx` = first mirror slot, `pad0` = plane count;
    /// each slot's `flags` bit 0 picks the fold with the previous
    /// planes — 0 = union/max of the cut side, 1 = intersect/min).
    /// Per-corner rounding rides the slot's spare fields (chosen because
    /// they survive the PrimMirrorEntry → ScopeEntry → PrimitiveMirror
    /// hops unchanged): `blend_radius` = corner blend radius (0 = hard
    /// fold), `flip_flags` bits 0-7 = profile class (0=round 1=chamfer
    /// 2=sharp 3=soft 4=tight), bits 8+ = chamfer smooth as unsigned
    /// fixed-point ×4096. The kept-side flip is baked upstream, so
    /// `flip_flags` never carries a flip for fences.
    PolylineBisect = 13,
    /// Revolve (lathe) domain deform: keep the axis coordinate, replace
    /// the perpendicular pair with (radial distance − offset, 0). The
    /// child field is only ever sampled on its profile half-plane, so
    /// the zero-set slice sweeps 360° around the axis. Params ride the
    /// mirror slot like TWIST/BEND: `flags` = axis (0/1/2),
    /// `blend_radius` = radial offset. 1-Lipschitz (fold + slice), so
    /// the marcher's deformW correction is identity for this op.
    Revolve = 14,
    /// Elongate domain deform: clamp one member coordinate to a
    /// window and subtract the clamp — the shape is cut at the anchor
    /// plane and a straight section is inserted along the axis (the
    /// RETIRED Extrude modifier and legacy target-driven Sweep; kept
    /// compilable for wire stability, nothing emits it from Python).
    /// Params ride the mirror slot like TWIST/BEND/REVOLVE: `flags` =
    /// axis (0/1/2), `blend_radius` = length, `flip_flags` = mode
    /// (0 = one-sided `[0, len]`, 1 = symmetric `[-len, len]`,
    /// 2 = one-sided negative `[-len, 0]` — the loft's target-side
    /// window). The map is non-expansive per-axis, so the field stays
    /// 1-Lipschitz and the marcher's deformW correction is identity.
    Elongate = 15,
    /// Surface-to-surface loft (the chain-target SWEEP): a BINARY
    /// register op mixing two elongate-bracketed operand fields by the
    /// smoothstepped segment parameter read from the slot frame
    /// (`idx` = the A-side elongate slot: origin, axis-z, length).
    /// At t=0 the result IS the source field, at t=1 the target field —
    /// the connector morphs one surface into the other. The mix is not
    /// 1-Lipschitz; the marcher's wReg takes a fixed 0.7 shrink
    /// (curve-estimator precedent).
    Loft = 16,
    /// Loft section collapse: the point op bracketing each loft operand.
    /// Reads BOTH loft slots (`idx` = the A-side slot, `pad0` = the
    /// B-side; `aux1` selects the end: 0 = A, 1 = B), computes the chord
    /// parameter between the slot origins, a Hermite centerline whose end
    /// tangents are the slot z-axes (pre-flipped downstream at extraction)
    /// scaled by the curvature scalar riding both slots' `origin.w`, and a
    /// transport frame (z = the curve tangent, x = the interpolated
    /// profile X) — then maps the sample's section coordinates onto the
    /// selected profile's own plane and frame. This is what makes the
    /// loft a SECTION-CORRESPONDING connector: offset, tilted and rotated
    /// profiles all read their fields at the same section coordinate.
    LoftCollapse = 17,
    /// CAD path sweep: a point op that carries the owner shape along the
    /// SWEEP modifier's sampled path polyline (gizmo-edited points with
    /// per-corner fillet arcs, baked at extraction). `idx` = the HOME slot (the
    /// profile's own world frame; `flip_flags` bit 0 = cyclic path),
    /// `pad0` = the first of `aux1` contiguous fence slots, each one
    /// path node (origin = position, axes = the rotation-minimizing
    /// frame with z = tangent, `blend_radius` = the bbox seg pad). The
    /// kernel projects the sample onto the closest polyline segment,
    /// reads its section coordinates in the interpolated node frame,
    /// and re-applies them in the home frame — so every cross-section
    /// of the swept solid is the profile's own local-XY slice, and the
    /// regions beyond an open path's ends map onto the profile's own
    /// halves (natural caps: a sphere sweeps as a round-capped tube).
    /// Each node also carries a section SCALE (`flags` bits 16-30,
    /// ×1024, 0 = 1.0) and a TWIST (spare `axis_x.w`, raw unwrapped
    /// radians, 0 = none), each blended C1 along the winning entity by
    /// an in-kernel monotone Hermite: the section coordinates roll by
    /// −θ and divide by the scale.
    /// The legacy scalar factor is 0.7. Nearby path passes can switch
    /// section discontinuously. The camera marcher separately limits steps
    /// for an eligible terminal Box on an open, straight-edged path.
    CurveSweep = 18,
    /// Sweep end-cap edge BEVEL (RETIRED from Python like Loft 16/17 —
    /// kept compilable for wire stability; nothing packs the trigger any
    /// more, the swept ends cap with the profile's own shape instead): a
    /// UNARY register op emitted right after a path sweep's scope pops
    /// when either end node carries a bevel radius (spare `origin.w`).
    /// The rounded end's side wall is left EXTENDED by the sweep kernel;
    /// this op cuts it at the end plane through the PROFILED
    /// smooth-intersect family (class in the end node's `flags` bits
    /// 0-7, chamfer smooth x4096 in bits 8+). `idx` = fence run start,
    /// `pad0` = node count; reads the two end nodes at the CURRENT
    /// (outer) point. 1-Lipschitz in both operands — no deformW change.
    SweepCap = 19,
    /// Carve: a boolean whose b-operand is the target chain's SOLID-HULL
    /// field OFFSET by a constant — `d = profiled_boolean(a, hull_b - aux2,
    /// idx)`. The HULL is the target emitted with its HOLLOWING folds dropped
    /// (difference / smooth-difference booleans, a nested carve, and solidify
    /// — `eas3l_compile::compile::fold_hollows`), at EVERY depth of the target's
    /// subtree, so the pocket follows the target's solid shape instead of
    /// keeping a peg of the base's own material wherever the target was
    /// hollowed out. The target's STANDALONE chain is
    /// untouched — it still renders as itself, cutters and all. Intersect,
    /// bisect and engrave are NOT dropped: they trim the target without
    /// enclosing a void, so they still shape the pocket.
    ///
    /// The hull applies at EVERY offset, 0 included — the field has to stay
    /// continuous through an offset drag, and the leftover peg is LARGEST at
    /// offset 0. Which OPCODE is emitted is still keyed on the offset alone:
    /// nonzero -> OP_CARVE, zero -> the classic OP_BOOLEAN / OP_HARD_BOOLEAN
    /// pair. So a 0-offset carve's combine instruction keeps the classic
    /// OPCODE, the same subtract-leaf bracket and the same
    /// blend/profile/smooth fields; it differs from a plain difference's
    /// only in `aux1`, which carries the negative carve marker described
    /// below. Its TARGET SUBTREE differs too — unless the target's subtree
    /// carries no hollowing fold at any depth, in which case the hull is the
    /// identity and that subtree is emitted exactly as it was before this
    /// rule.
    ///
    /// `idx` carries the resolved BooleanOp code (hard AND smooth: the profile
    /// dispatcher early-returns on the hard trio), `blend`/`profile`/`smooth`
    /// the blend controls, `aux1` the material-blend colour scale — NEGATIVE
    /// is the carve MARKER (a Boolean's Material Blend is RNA-clamped >= 0)
    /// and it is what tells the compiler a 0-offset
    /// boolean is a carve at all — and `aux2` THE OFFSET (signed; > 0
    /// expands the target's sublevel — carving with a grown copy). A
    /// constant shift preserves 1-Lipschitz, so `w = min(wA, wB)` — no
    /// deformW change. OWNER bails (emboss precedent): FD normals take
    /// over. Never takes the subtract-leaf OP_BOOL_SCOPE bracket (the
    /// cull test is offset-blind).
    Carve = 20,
    /// Lattice (FFD cage) domain deform driven by a Blender Lattice
    /// object: a point op that inverse-maps the sample through the cage's
    /// forward free-form deformation (fixed-iteration Newton on the
    /// tensor-product basis over the deformed control points, blended to
    /// identity over a falloff band outside the cage — influence is
    /// deliberately CONFINED, unlike Blender's mesh lattice). `idx` = the
    /// head slot (cage frame; `flags` = packed resolution u|v<<8|w<<16,
    /// `flip_flags` = packed per-axis interpolation types, `blend_radius`
    /// = falloff band width), `pad0` = the first of the contiguous
    /// payload slots holding the deformed control points (4 cage-local
    /// points per entry in the vec4 xyz lanes), `aux1` = point count.
    /// The map is not an isometry: the kernel returns its exact
    /// per-sample factor (reciprocal Frobenius bound on the inverse
    /// Jacobian, exactly 1 outside cage+band) which multiplies the
    /// point's accumulated Lipschitz w — never a chain-global shrink.
    Lattice = 21,
    /// Unary TPMS infill, clipped to source. `idx` is the inverse pattern
    /// frame: origin + three world-to-phase covectors (radians), flags
    /// 0=Gyroid/1=Diamond/2=Schwarz P, flip_flags 0=sheet/1=positive/2=negative.
    /// `blend` is approximate wall thickness, `profile` an inward shell
    /// thickness (zero explicitly disables shell), `smooth` approximate
    /// midsurface offset. Global gradient normalization bounds marching;
    /// nominal-gradient normalization defines the approximate wall controls.
    Infill = 22,
    /// Linear radial taper over the resolved source-axis interval.
    Taper = 23,
    /// Push a proper-rigid child frame. idx is its forward R,t slot; pad0
    /// is the positive instruction distance to its paired FrameExit.
    FrameEnter = 24,
    /// One symmetric L2 merge of 1..16 explicit registers. idx is count,
    /// blend is an encoded-f32 width; pad0/_pad1 hold four-bit selectors.
    SmoothUnionN = 25,
    /// Finalize a child result and restore its parent frame/correction.
    /// idx matches Enter, pad0 points back; src_a is child and dst output.
    FrameExit = 26,
    /// Evaluate one planar leaf at the current point in its owner's frame.
    /// idx is the Profile primitive, pad0 its leaf ordinal, dst a shared Phi
    /// register. Other payload/register lanes are zero.
    ProfileLeaf = 27,
    /// Combine same-owner Phi registers without applying 3D metadata or warp
    /// correction. idx is BooleanOp, pad0 the owner, blend the actual width;
    /// src_a/src_b/dst use the common scalar register file. Other lanes zero.
    ProfileCombine = 28,
    /// Lift the final Phi once. idx is its owner, src_a the final same-owner
    /// Phi, dst the resulting 3D field. Applies owner scale/material once and
    /// preserves the current point correction for its normal finalization.
    /// Other payload/register lanes are zero.
    ProfileLift = 29,
}

impl Opcode {
    pub const COUNT: usize = 30;

    pub const ALL: [Opcode; Self::COUNT] = [
        Self::EvalPrim,
        Self::Mirror,
        Self::Boolean,
        Self::Solidify,
        Self::PushPoint,
        Self::PopPoint,
        Self::Array,
        Self::Emboss,
        Self::HardBoolean,
        Self::BoolScope,
        Self::Twist,
        Self::Bend,
        Self::Bisect,
        Self::PolylineBisect,
        Self::Revolve,
        Self::Elongate,
        Self::Loft,
        Self::LoftCollapse,
        Self::CurveSweep,
        Self::SweepCap,
        Self::Carve,
        Self::Lattice,
        Self::Infill,
        Self::Taper,
        Self::FrameEnter,
        Self::SmoothUnionN,
        Self::FrameExit,
        Self::ProfileLeaf,
        Self::ProfileCombine,
        Self::ProfileLift,
    ];

    /// Shared shader-side identifier (e.g. `OP_EVAL_PRIM`). The Python
    /// enum keys use the exact same `OP_*` tokens — both come from the
    /// same wire-format identifier convention.
    #[must_use]
    fn shader_name(self) -> &'static str {
        match self {
            Self::EvalPrim => "OP_EVAL_PRIM",
            Self::Mirror => "OP_MIRROR",
            Self::Boolean => "OP_BOOLEAN",
            Self::Solidify => "OP_SOLIDIFY",
            Self::PushPoint => "OP_PUSH_POINT",
            Self::PopPoint => "OP_POP_POINT",
            Self::Array => "OP_ARRAY",
            Self::Emboss => "OP_EMBOSS",
            Self::HardBoolean => "OP_HARD_BOOLEAN",
            Self::BoolScope => "OP_BOOL_SCOPE",
            Self::Twist => "OP_TWIST",
            Self::Bend => "OP_BEND",
            Self::Bisect => "OP_BISECT",
            Self::PolylineBisect => "OP_POLYLINE_BISECT",
            Self::Revolve => "OP_REVOLVE",
            Self::Elongate => "OP_ELONGATE",
            Self::Loft => "OP_LOFT",
            Self::LoftCollapse => "OP_LOFT_COLLAPSE",
            Self::CurveSweep => "OP_CURVE_SWEEP",
            Self::SweepCap => "OP_SWEEP_CAP",
            Self::Carve => "OP_CARVE",
            Self::Lattice => "OP_LATTICE",
            Self::Infill => "OP_INFILL",
            Self::Taper => "OP_TAPER",
            Self::FrameEnter => "OP_FRAME_ENTER",
            Self::SmoothUnionN => "OP_SMOOTH_UNION_N",
            Self::FrameExit => "OP_FRAME_EXIT",
            Self::ProfileLeaf => "OP_PROFILE_LEAF",
            Self::ProfileCombine => "OP_PROFILE_COMBINE",
            Self::ProfileLift => "OP_PROFILE_LIFT",
        }
    }

    /// WGSL form: `const OP_EVAL_PRIM: u32 = 0u;`.
    #[must_use]
    pub fn wgsl_define(self) -> String {
        format!("const {}: u32 = {}u;", self.shader_name(), self as u32)
    }

    /// Stable Python-side enum key. Matches the keys of `eas3l_native.SCHEMA["OPCODES"]`
    /// (the Python side reads these from the wheel; there is no literal fallback).
    #[must_use]
    pub fn py_name(self) -> &'static str {
        self.shader_name()
    }
}

impl TryFrom<u32> for Opcode {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            v if v == Self::EvalPrim as u32 => Ok(Self::EvalPrim),
            v if v == Self::Mirror as u32 => Ok(Self::Mirror),
            v if v == Self::Boolean as u32 => Ok(Self::Boolean),
            v if v == Self::Solidify as u32 => Ok(Self::Solidify),
            v if v == Self::PushPoint as u32 => Ok(Self::PushPoint),
            v if v == Self::PopPoint as u32 => Ok(Self::PopPoint),
            v if v == Self::Array as u32 => Ok(Self::Array),
            v if v == Self::Emboss as u32 => Ok(Self::Emboss),
            v if v == Self::HardBoolean as u32 => Ok(Self::HardBoolean),
            v if v == Self::BoolScope as u32 => Ok(Self::BoolScope),
            v if v == Self::Twist as u32 => Ok(Self::Twist),
            v if v == Self::Bend as u32 => Ok(Self::Bend),
            v if v == Self::Bisect as u32 => Ok(Self::Bisect),
            v if v == Self::PolylineBisect as u32 => Ok(Self::PolylineBisect),
            v if v == Self::Revolve as u32 => Ok(Self::Revolve),
            v if v == Self::Elongate as u32 => Ok(Self::Elongate),
            v if v == Self::Loft as u32 => Ok(Self::Loft),
            v if v == Self::LoftCollapse as u32 => Ok(Self::LoftCollapse),
            v if v == Self::CurveSweep as u32 => Ok(Self::CurveSweep),
            v if v == Self::SweepCap as u32 => Ok(Self::SweepCap),
            v if v == Self::Carve as u32 => Ok(Self::Carve),
            v if v == Self::Lattice as u32 => Ok(Self::Lattice),
            v if v == Self::Infill as u32 => Ok(Self::Infill),
            v if v == Self::Taper as u32 => Ok(Self::Taper),
            v if v == Self::FrameEnter as u32 => Ok(Self::FrameEnter),
            v if v == Self::SmoothUnionN as u32 => Ok(Self::SmoothUnionN),
            v if v == Self::FrameExit as u32 => Ok(Self::FrameExit),
            v if v == Self::ProfileLeaf as u32 => Ok(Self::ProfileLeaf),
            v if v == Self::ProfileCombine as u32 => Ok(Self::ProfileCombine),
            v if v == Self::ProfileLift as u32 => Ok(Self::ProfileLift),
            _ => Err(()),
        }
    }
}

pub const OP_EVAL_PRIM: u32 = Opcode::EvalPrim as u32;
pub const OP_MIRROR: u32 = Opcode::Mirror as u32;
pub const OP_BOOLEAN: u32 = Opcode::Boolean as u32;
pub const OP_SOLIDIFY: u32 = Opcode::Solidify as u32;
pub const OP_PUSH_POINT: u32 = Opcode::PushPoint as u32;
pub const OP_POP_POINT: u32 = Opcode::PopPoint as u32;
pub const OP_ARRAY: u32 = Opcode::Array as u32;
pub const OP_EMBOSS: u32 = Opcode::Emboss as u32;
pub const OP_HARD_BOOLEAN: u32 = Opcode::HardBoolean as u32;
pub const OP_BOOL_SCOPE: u32 = Opcode::BoolScope as u32;
pub const OP_TWIST: u32 = Opcode::Twist as u32;
pub const OP_BEND: u32 = Opcode::Bend as u32;
pub const OP_BISECT: u32 = Opcode::Bisect as u32;
pub const OP_POLYLINE_BISECT: u32 = Opcode::PolylineBisect as u32;
pub const OP_REVOLVE: u32 = Opcode::Revolve as u32;
pub const OP_ELONGATE: u32 = Opcode::Elongate as u32;
pub const OP_LOFT: u32 = Opcode::Loft as u32;
pub const OP_LOFT_COLLAPSE: u32 = Opcode::LoftCollapse as u32;
pub const OP_CURVE_SWEEP: u32 = Opcode::CurveSweep as u32;
pub const OP_SWEEP_CAP: u32 = Opcode::SweepCap as u32;
pub const OP_CARVE: u32 = Opcode::Carve as u32;
pub const OP_LATTICE: u32 = Opcode::Lattice as u32;
pub const OP_INFILL: u32 = Opcode::Infill as u32;
pub const OP_TAPER: u32 = Opcode::Taper as u32;
pub const OP_FRAME_ENTER: u32 = Opcode::FrameEnter as u32;
pub const OP_SMOOTH_UNION_N: u32 = Opcode::SmoothUnionN as u32;
pub const OP_FRAME_EXIT: u32 = Opcode::FrameExit as u32;
pub const OP_PROFILE_LEAF: u32 = Opcode::ProfileLeaf as u32;
pub const OP_PROFILE_COMBINE: u32 = Opcode::ProfileCombine as u32;
pub const OP_PROFILE_LIFT: u32 = Opcode::ProfileLift as u32;
