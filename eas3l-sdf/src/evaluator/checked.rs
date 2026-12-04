//! Checked admission for explicit register tapes.
use super::*;
use eas3l_schema::opcodes::Opcode;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TapeErrorKind {
    InvalidTape,
    UnsupportedTape,
    Numeric,
    NoSurface,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TapeError {
    pub kind: TapeErrorKind,
    pub instruction: Option<usize>,
    pub message: String,
}

impl TapeError {
    pub(super) fn invalid(at: usize, message: impl Into<String>) -> Self {
        Self {
            kind: TapeErrorKind::InvalidTape,
            instruction: Some(at),
            message: message.into(),
        }
    }
    pub(super) fn unsupported(at: usize, message: impl Into<String>) -> Self {
        Self {
            kind: TapeErrorKind::UnsupportedTape,
            instruction: Some(at),
            message: message.into(),
        }
    }
    pub(super) fn numeric(at: usize, message: impl Into<String>) -> Self {
        Self {
            kind: TapeErrorKind::Numeric,
            instruction: Some(at),
            message: message.into(),
        }
    }
    fn no_surface() -> Self {
        Self {
            kind: TapeErrorKind::NoSurface,
            instruction: None,
            message: "known-empty field has no surface".into(),
        }
    }
    pub fn code(&self) -> &'static str {
        match self.kind {
            TapeErrorKind::InvalidTape => "INVALID_TAPE",
            TapeErrorKind::UnsupportedTape => "UNSUPPORTED_TAPE",
            TapeErrorKind::Numeric => "UNREPRESENTABLE_TAPE_QUERY",
            TapeErrorKind::NoSurface => "NO_SURFACE",
        }
    }
}
impl fmt::Display for TapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(at) = self.instruction {
            write!(f, "instruction {at}: ")?;
        }
        write!(f, "{}", self.message)
    }
}
impl std::error::Error for TapeError {}

pub(super) fn has_new_ops(tape: &[Instruction]) -> bool {
    tape.iter().any(|i| {
        matches!(
            i.op,
            OP_FRAME_ENTER
                | OP_SMOOTH_UNION_N
                | OP_FRAME_EXIT
                | OP_PROFILE_LEAF
                | OP_PROFILE_COMBINE
                | OP_PROFILE_LIFT
        )
    })
}

pub(super) fn has_profile_ops(tape: &[Instruction]) -> bool {
    tape.iter()
        .any(|i| matches!(i.op, OP_PROFILE_LEAF | OP_PROFILE_COMBINE | OP_PROFILE_LIFT))
}

pub(super) fn has_profile_eval(tape: &[Instruction], primitives: &[Primitive]) -> bool {
    tape.iter().any(|i| {
        i.op == OP_EVAL_PRIM
            && primitives
                .get(i.idx)
                .is_some_and(|p| p.prim_type == PRIM_PROFILE)
    })
}

/// Aligned read-only owner metadata for structural admission. The caller owns
/// the numeric table; validation does not retain these borrowed references.
#[derive(Clone, Copy, Debug)]
pub struct ProfileOwnerRef<'a> {
    pub prim_type: u32,
    pub payload: Option<&'a crate::field2::ProfilePayload>,
}

pub(super) fn profile_owners(primitives: &[Primitive]) -> Vec<ProfileOwnerRef<'_>> {
    primitives
        .iter()
        .map(|p| ProfileOwnerRef {
            prim_type: p.prim_type,
            payload: p.profile_payload.as_deref(),
        })
        .collect()
}

fn finite_query(point: [f64; 3]) -> Result<(), TapeError> {
    if point.iter().any(|v| !v.is_finite()) {
        return Err(TapeError::numeric(0, "query point is not finite"));
    }
    Ok(())
}

fn finite_queries(points: &[[f64; 3]]) -> Result<(), TapeError> {
    points.iter().try_for_each(|p| finite_query(*p))
}

#[inline]
pub(super) fn selector(ins: &Instruction, at: usize) -> usize {
    let word = if at < 8 { ins.pad0 } else { ins.pad1 } as u32;
    ((word >> (4 * (at % 8))) & 15) as usize
}

impl SDFEvaluator {
    /// New VM state is fixed at construction because the tape/slots are private.
    pub fn has_checked_tape_ops(&self) -> bool {
        self.new_ops
    }

    /// Result-based queries are the production boundary for new tapes. Ordinary
    /// mode delegates unchanged; no tape scan or frame-state initialization.
    pub fn try_evaluate_single(&self, point: [f64; 3]) -> Result<f64, TapeError> {
        if !self.new_ops {
            return Ok(self.evaluate_single(point));
        }
        self.try_evaluate_single_exact(point)
    }

    pub fn try_evaluate(&self, points: &[[f64; 3]]) -> Result<Vec<f64>, TapeError> {
        if !self.new_ops {
            return Ok(self.evaluate(points));
        }
        self.try_evaluate_exact(points)
    }

    pub fn try_evaluate_single_exact(&self, point: [f64; 3]) -> Result<f64, TapeError> {
        if !self.new_ops {
            return Ok(self.evaluate_single_exact(point));
        }
        if self.known_empty {
            finite_query(point)?;
            return Ok(f64::INFINITY);
        }
        let point = self.world_point_to_local(point);
        self.run_vm_checked::<false>(&self.instructions, point, &[], &[])
            .map(|v| v.0)
    }

    pub fn try_evaluate_exact(&self, points: &[[f64; 3]]) -> Result<Vec<f64>, TapeError> {
        if !self.new_ops {
            return Ok(self.evaluate_exact(points));
        }
        if self.known_empty {
            finite_queries(points)?;
            return Ok(vec![f64::INFINITY; points.len()]);
        }
        points
            .par_iter()
            .map(|p| {
                self.run_vm_checked::<false>(
                    &self.instructions,
                    self.world_point_to_local(*p),
                    &[],
                    &[],
                )
                .map(|v| v.0)
            })
            .collect()
    }

    pub fn try_evaluate_colors(
        &self,
        points: &[[f64; 3]],
        colors: &[[f32; 3]],
        blends: &[f32],
    ) -> Result<Vec<[f32; 4]>, TapeError> {
        if !self.new_ops {
            return Ok(self.evaluate_colors(points, colors, blends));
        }
        if self.known_empty {
            finite_queries(points)?;
            return if points.is_empty() {
                Ok(Vec::new())
            } else {
                Err(TapeError::no_surface())
            };
        }
        points
            .par_iter()
            .map(|p| {
                self.run_vm_checked::<true>(
                    &self.instructions,
                    self.world_point_to_local(*p),
                    colors,
                    blends,
                )
                .map(|(_, c)| [c[0], c[1], c[2], 1.0])
            })
            .collect()
    }

    pub fn try_gradient(
        &self,
        points: &[[f64; 3]],
        epsilon: f64,
    ) -> Result<Vec<[f64; 3]>, TapeError> {
        if !self.new_ops {
            return Ok(self.gradient(points, epsilon));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(TapeError::numeric(
                0,
                "gradient epsilon must be finite and positive",
            ));
        }
        if self.known_empty {
            finite_queries(points)?;
            return if points.is_empty() {
                Ok(Vec::new())
            } else {
                Err(TapeError::no_surface())
            };
        }
        points
            .par_iter()
            .map(|point| {
                let mut gradient = [0.0; 3];
                for axis in 0..3 {
                    let mut a = *point;
                    let mut b = *point;
                    a[axis] += epsilon;
                    b[axis] -= epsilon;
                    let a = self
                        .run_vm_checked::<false>(
                            &self.instructions,
                            self.world_point_to_local(a),
                            &[],
                            &[],
                        )?
                        .0;
                    let b = self
                        .run_vm_checked::<false>(
                            &self.instructions,
                            self.world_point_to_local(b),
                            &[],
                            &[],
                        )?
                        .0;
                    gradient[axis] = (a - b) / (2.0 * epsilon);
                }
                if gradient.iter().any(|v| !v.is_finite()) {
                    return Err(TapeError::numeric(0, "gradient is not representable"));
                }
                Ok(gradient)
            })
            .collect()
    }
}

fn value_operands(ins: &Instruction, at: usize) -> Result<(Option<usize>, Vec<usize>), TapeError> {
    let (dst, inputs) = match ins.op {
        OP_EVAL_PRIM | OP_PROFILE_LEAF => (Some(ins.dst), vec![]),
        OP_BOOLEAN | OP_HARD_BOOLEAN | OP_EMBOSS | OP_CARVE | OP_LOFT | OP_PROFILE_COMBINE => {
            (Some(ins.dst), vec![ins.src_a, ins.src_b])
        }
        OP_SOLIDIFY | OP_INFILL | OP_BISECT | OP_POLYLINE_BISECT | OP_SWEEP_CAP | OP_FRAME_EXIT
        | OP_PROFILE_LIFT => (Some(ins.dst), vec![ins.src_a]),
        OP_SMOOTH_UNION_N => {
            if !(1..=MAX_EVAL_REGISTERS).contains(&ins.idx) {
                return Err(TapeError::invalid(at, "N-way count must be in 1..16"));
            }
            if ins.pad0 > u32::MAX as usize || ins.pad1 > u32::MAX as usize {
                return Err(TapeError::invalid(
                    at,
                    "N-way selector words must be u32 bit patterns",
                ));
            }
            for i in ins.idx..16 {
                if selector(ins, i) != 0 {
                    return Err(TapeError::invalid(
                        at,
                        "unused N-way selectors must be zero",
                    ));
                }
            }
            (
                Some(ins.dst),
                (0..ins.idx).map(|i| selector(ins, i)).collect(),
            )
        }
        _ => (None, vec![]),
    };
    if dst.is_some_and(|r| r >= MAX_EVAL_REGISTERS)
        || inputs.iter().any(|r| *r >= MAX_EVAL_REGISTERS)
    {
        return Err(TapeError::invalid(
            at,
            "register address exceeds the sixteen-slot file",
        ));
    }
    Ok((dst, inputs))
}

fn frame_slot(slot: &PrimitiveMirror, at: usize) -> Result<(), TapeError> {
    if slot.origin.iter().any(|v| !(*v as f32).is_finite()) {
        return Err(TapeError::invalid(
            at,
            "frame translation cannot be encoded as finite f32",
        ));
    }
    // The slot is a compiled f32 frame. Its rounded direction columns must
    // remain proper and orthonormal to the error of those stored numbers.
    let axes = slot.axes.map(|v| v.map(|x| f64::from(x as f32)));
    if slot.flags != 0
        || slot.flip_flags != 0
        || slot.blend_radius != 0.0
        || slot.taper != 0.0
        || slot.pad5 != 0
    {
        return Err(TapeError::invalid(
            at,
            "frame slot has nonzero reserved payload",
        ));
    }
    for a in 0..3 {
        for b in 0..3 {
            let dot: f64 = (0..3).map(|i| axes[a][i] * axes[b][i]).sum();
            let expected = if a == b { 1.0 } else { 0.0 };
            if !dot.is_finite() || (dot - expected).abs() > 16.0 * f64::from(f32::EPSILON) {
                return Err(TapeError::invalid(
                    at,
                    "frame contains scale, shear or a singular axis",
                ));
            }
        }
    }
    let [x, y, z] = axes;
    let determinant = x[0] * (y[1] * z[2] - y[2] * z[1]) - y[0] * (x[1] * z[2] - x[2] * z[1])
        + z[0] * (x[1] * y[2] - x[2] * y[1]);
    if determinant <= 0.0 || (determinant - 1.0).abs() > 32.0 * f64::from(f32::EPSILON) {
        return Err(TapeError::invalid(at, "frame is not a proper rotation"));
    }
    Ok(())
}

fn slots(ins: &Instruction, mirrors: &[PrimitiveMirror], at: usize) -> Result<(), TapeError> {
    let one = |index: usize| {
        mirrors
            .get(index)
            .ok_or_else(|| TapeError::invalid(at, "missing scope slot"))
    };
    match ins.op {
        OP_FRAME_ENTER | OP_FRAME_EXIT => frame_slot(one(ins.idx)?, at)?,
        OP_MIRROR | OP_TWIST | OP_TAPER | OP_BEND | OP_REVOLVE | OP_ELONGATE | OP_BISECT
        | OP_INFILL => {
            let slot = one(ins.idx)?;
            if ins.op == OP_TAPER && slot.flip_flags == 1 {
                return Err(TapeError::invalid(
                    at,
                    "unresolved Taper AUTO_BOUNDS payload",
                ));
            }
        }
        OP_LOFT | OP_LOFT_COLLAPSE => {
            one(ins.idx)?;
            one(ins.pad0)?;
        }
        OP_POLYLINE_BISECT | OP_SWEEP_CAP => {
            if ins.pad0 == 0
                || mirrors
                    .get(ins.idx..ins.idx.saturating_add(ins.pad0))
                    .is_none()
            {
                return Err(TapeError::invalid(at, "incomplete plane/node slot run"));
            }
        }
        OP_CURVE_SWEEP | OP_LATTICE => {
            one(ins.idx)?;
            if ins.aux1 < 1.0 || ins.aux1.fract() != 0.0 || ins.aux1 > 65536.0 {
                return Err(TapeError::invalid(
                    at,
                    "scope payload count must be a bounded positive integer",
                ));
            }
            let count = ins.aux1 as usize;
            if ins.op == OP_CURVE_SWEEP && count < 2 {
                return Err(TapeError::invalid(
                    at,
                    "curve sweep requires at least two nodes",
                ));
            }
            let entries = if ins.op == OP_LATTICE {
                count.div_ceil(4)
            } else {
                count
            };
            if mirrors
                .get(ins.pad0..ins.pad0.saturating_add(entries))
                .is_none()
            {
                return Err(TapeError::invalid(at, "incomplete scope payload"));
            }
            if ins.op == OP_LATTICE {
                let head = one(ins.idx)?;
                let flags = head.flags;
                let dimensions = (flags & 255) * ((flags >> 8) & 255) * ((flags >> 16) & 255);
                if dimensions as usize != count {
                    return Err(TapeError::invalid(
                        at,
                        "lattice dimensions disagree with payload",
                    ));
                }
                for axis in head.axes {
                    let norm2 = axis.into_iter().map(|v| v * v).sum::<f64>();
                    if !norm2.is_finite() || norm2 < 1e-24 {
                        return Err(TapeError::invalid(at, "lattice has an invalid cage axis"));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum PointLevel {
    Root,
    Legacy,
    Frame {
        enter: usize,
        slot: usize,
        protected: u16,
    },
}

/// Strict SSA/dataflow validation. Legacy constructors opt into this only when
/// a new opcode is present; the old stack-order compatibility path is intact.
/// This borrowed structural boundary does not build sources, attach assets or
/// restrict the numerical query domain. Callers supply explicit register tapes.
pub fn validate(
    tape: &[Instruction],
    mirrors: &[PrimitiveMirror],
    primitives: usize,
) -> Result<(), TapeError> {
    if has_profile_ops(tape) {
        return Err(TapeError::invalid(
            0,
            "profile instructions require an aligned owner table",
        ));
    }
    validate_impl(tape, mirrors, primitives, None)
}

/// Strict admission with the actual profile owners and immutable numeric
/// payloads. Phi owner and point-epoch tags exist only during this check, not
/// in the runtime register file.
pub fn validate_with_profiles(
    tape: &[Instruction],
    mirrors: &[PrimitiveMirror],
    owners: &[ProfileOwnerRef<'_>],
) -> Result<(), TapeError> {
    validate_impl(tape, mirrors, owners.len(), Some(owners))
}

fn checked_profile_owner<'a>(
    owners: Option<&[ProfileOwnerRef<'a>]>,
    index: usize,
    at: usize,
) -> Result<&'a crate::field2::ProfilePayload, TapeError> {
    let owner = owners
        .and_then(|owners| owners.get(index))
        .ok_or_else(|| TapeError::invalid(at, "profile owner is out of range"))?;
    if owner.prim_type != PRIM_PROFILE {
        return Err(TapeError::invalid(
            at,
            "profile instruction owner is not PRIM_PROFILE",
        ));
    }
    owner
        .payload
        .ok_or_else(|| TapeError::invalid(at, "profile owner has no numeric payload"))
}

#[derive(Clone, Copy, PartialEq)]
enum ValueKind {
    Solid,
    Phi { owner: usize, query_epoch: usize },
}

fn validate_impl(
    tape: &[Instruction],
    mirrors: &[PrimitiveMirror],
    primitives: usize,
    profile_owners: Option<&[ProfileOwnerRef<'_>]>,
) -> Result<(), TapeError> {
    if tape.len() > eas3l_schema::limits::MAX_INSTRUCTIONS
        || mirrors.len() > eas3l_schema::limits::MAX_MIRRORS
        || primitives > eas3l_schema::limits::MAX_PRIMITIVES
    {
        return Err(TapeError::invalid(
            0,
            "instruction or scope capacity exceeded",
        ));
    }
    for (at, slot) in mirrors.iter().enumerate() {
        if slot
            .origin
            .into_iter()
            .chain(slot.axes.into_iter().flatten())
            .chain([slot.blend_radius, slot.taper])
            .any(|v| !v.is_finite())
        {
            return Err(TapeError::invalid(at, "scope payload is not finite"));
        }
    }
    let mut uses = Vec::with_capacity(tape.len());
    for (at, ins) in tape.iter().enumerate() {
        if Opcode::try_from(ins.op).is_err() {
            return Err(TapeError::invalid(at, "unknown opcode"));
        }
        if matches!(ins.op, OP_ARRAY | OP_BOOL_SCOPE) {
            return Err(TapeError::unsupported(
                at,
                "legacy Array/BoolScope state is not admitted in checked tapes",
            ));
        }
        if [ins.blend, ins.profile, ins.smooth, ins.aux1, ins.aux2]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(TapeError::invalid(at, "instruction payload is not finite"));
        }
        if ins.op == OP_EVAL_PRIM && ins.idx >= primitives {
            return Err(TapeError::invalid(
                at,
                "primitive reference is out of range",
            ));
        }
        if ins.op == OP_EVAL_PRIM
            && profile_owners
                .and_then(|owners| owners.get(ins.idx))
                .is_some_and(|owner| owner.prim_type == PRIM_PROFILE)
        {
            return Err(TapeError::invalid(
                at,
                "PRIM_PROFILE requires a flat profile program",
            ));
        }
        if matches!(
            ins.op,
            OP_PROFILE_LEAF | OP_PROFILE_COMBINE | OP_PROFILE_LIFT
        ) {
            let owner_index = if ins.op == OP_PROFILE_COMBINE {
                ins.pad0
            } else {
                ins.idx
            };
            let payload = checked_profile_owner(profile_owners, owner_index, at)?;
            if ins.op == OP_PROFILE_LEAF {
                let leaf = payload
                    .leaf(ins.pad0)
                    .ok_or_else(|| TapeError::invalid(at, "profile leaf index is out of range"))?;
                if leaf.is_known_empty() {
                    return Err(TapeError::invalid(
                        at,
                        "known-empty profile leaves must be reduced before emission",
                    ));
                }
            }
            // The GPU reads a revolved owner's coordinate from aux1, with no row
            // fetch per leaf. It must say exactly what the payload says.
            let revolved = matches!(payload.lift(), crate::field2::PlanarLift::Revolution)
                && ins.op != OP_PROFILE_COMBINE;
            // The lift carries its rims' profile and Smooth for the GPU, as its f32 slots
            // hold them; every other profile instruction leaves both zero.
            let (profile, smooth) = match payload.lift() {
                crate::field2::PlanarLift::Extrusion(e) if ins.op == OP_PROFILE_LIFT => (
                    f64::from(e.cap_profile() as f32),
                    f64::from(e.cap_smooth() as f32),
                ),
                _ => (0.0, 0.0),
            };
            if ins.pad1 != 0
                || ins.profile.to_bits() != profile.to_bits()
                || ins.smooth.to_bits() != smooth.to_bits()
                || ins.aux1 != if revolved { 1.0 } else { 0.0 }
                || ins.aux2 != 0.0
                || (ins.op != OP_PROFILE_COMBINE && ins.blend != 0.0)
                || (ins.op == OP_PROFILE_LEAF && (ins.src_a != 0 || ins.src_b != 0))
                || (ins.op == OP_PROFILE_LIFT && (ins.pad0 != 0 || ins.src_b != 0))
            {
                return Err(TapeError::invalid(
                    at,
                    "profile instruction has nonzero reserved payload",
                ));
            }
            if ins.op == OP_PROFILE_COMBINE
                && (ins.idx > 5 || ins.blend < 0.0 || (ins.idx < 3 && ins.blend != 0.0))
            {
                return Err(TapeError::invalid(
                    at,
                    "invalid planar Boolean kind or width",
                ));
            }
        }
        if [ins.dst, ins.src_a, ins.src_b]
            .iter()
            .any(|r| *r >= MAX_EVAL_REGISTERS)
        {
            return Err(TapeError::invalid(
                at,
                "register address exceeds the sixteen-slot file",
            ));
        }
        if matches!(ins.op, OP_BOOLEAN | OP_HARD_BOOLEAN | OP_CARVE)
            && (ins.idx > u32::MAX as usize
                || eas3l_schema::booleans::BooleanOp::try_from(ins.idx as u32).is_err()
                || (ins.op == OP_HARD_BOOLEAN && ins.idx > 2))
        {
            return Err(TapeError::invalid(at, "unknown Boolean operation"));
        }
        if matches!(
            ins.op,
            OP_TWIST | OP_TAPER | OP_BEND | OP_REVOLVE | OP_ELONGATE
        ) && mirrors.get(ins.idx).is_some_and(|slot| slot.flags > 2)
        {
            return Err(TapeError::invalid(at, "deform axis must be in 0..2"));
        }
        if ins.op == OP_SMOOTH_UNION_N
            && (ins.blend < 0.0
                || !(ins.blend as f32).is_finite()
                || ins.profile != 0.0
                || ins.smooth != 0.0
                || ins.aux1 != 0.0
                || ins.aux2 != 0.0
                || ins.src_a != 0
                || ins.src_b != 0)
        {
            return Err(TapeError::invalid(
                at,
                "invalid N-way width or reserved payload",
            ));
        }
        slots(ins, mirrors, at)?;
        uses.push(value_operands(ins, at)?);
    }
    let mut live = 0u16;
    let mut after = vec![0u16; tape.len()];
    for at in (0..tape.len()).rev() {
        after[at] = live;
        if let Some(dst) = uses[at].0 {
            live &= !(1 << dst);
        }
        for &src in &uses[at].1 {
            live |= 1 << src;
        }
    }
    let mut levels = vec![PointLevel::Root];
    let mut owner = [None; MAX_EVAL_REGISTERS];
    let mut kinds = [None; MAX_EVAL_REGISTERS];
    let mut query_epoch = 0usize;
    let mut last_value = None;
    let mut epoch = 0;
    let mut produced = false;
    for (at, ins) in tape.iter().enumerate() {
        if matches!(
            ins.op,
            OP_FRAME_ENTER
                | OP_FRAME_EXIT
                | OP_PUSH_POINT
                | OP_POP_POINT
                | OP_MIRROR
                | OP_TWIST
                | OP_TAPER
                | OP_BEND
                | OP_REVOLVE
                | OP_ELONGATE
                | OP_LOFT_COLLAPSE
                | OP_CURVE_SWEEP
                | OP_LATTICE
        ) {
            query_epoch = at + 1;
        }
        match ins.op {
            OP_FRAME_ENTER => {
                let exit = at
                    .checked_add(ins.pad0)
                    .filter(|i| *i < tape.len())
                    .ok_or_else(|| TapeError::invalid(at, "frame exit offset is out of range"))?;
                if ins.pad0 == 0
                    || tape[exit].op != OP_FRAME_EXIT
                    || tape[exit].idx != ins.idx
                    || tape[exit].pad0 != ins.pad0
                {
                    return Err(TapeError::invalid(at, "frame entry/exit pairing disagrees"));
                }
                if ins.dst != 0
                    || ins.src_a != 0
                    || ins.src_b != 0
                    || ins.pad1 != 0
                    || [ins.blend, ins.profile, ins.smooth, ins.aux1, ins.aux2]
                        .iter()
                        .any(|v| *v != 0.0)
                {
                    return Err(TapeError::invalid(at, "frame enter has reserved payload"));
                }
                levels.push(PointLevel::Frame {
                    enter: at,
                    slot: ins.idx,
                    // Child scratch definitions must not erase liveness of
                    // values held in the parent. Only the explicit Exit dst
                    // is allowed to replace a live parent value.
                    protected: after[exit] & !(1 << tape[exit].dst),
                });
                epoch = at + 1;
            }
            OP_PUSH_POINT => levels.push(PointLevel::Legacy),
            OP_POP_POINT => {
                let Some(PointLevel::Legacy) = levels.pop() else {
                    return Err(TapeError::invalid(
                        at,
                        "point pop crosses a frame or underflows",
                    ));
                };
            }
            _ => {}
        }
        if levels.len() > MAX_POINT_STACK {
            return Err(TapeError::invalid(at, "point-stack capacity exceeded"));
        }
        let (dst, inputs) = &uses[at];
        for &src in inputs {
            if owner[src] != Some(epoch) {
                return Err(TapeError::invalid(
                    at,
                    "undefined register or read across an unfinished frame",
                ));
            }
        }
        let value_kind = match ins.op {
            OP_PROFILE_LEAF => ValueKind::Phi {
                owner: ins.idx,
                query_epoch,
            },
            OP_PROFILE_COMBINE | OP_PROFILE_LIFT => {
                let profile_owner = if ins.op == OP_PROFILE_COMBINE {
                    ins.pad0
                } else {
                    ins.idx
                };
                let expected = Some(ValueKind::Phi {
                    owner: profile_owner,
                    query_epoch,
                });
                if inputs.iter().any(|src| kinds[*src] != expected) {
                    return Err(TapeError::invalid(
                        at,
                        "profile inputs must be Phi from this owner and current point epoch",
                    ));
                }
                if ins.op == OP_PROFILE_COMBINE {
                    ValueKind::Phi {
                        owner: profile_owner,
                        query_epoch,
                    }
                } else {
                    ValueKind::Solid
                }
            }
            _ => {
                if inputs
                    .iter()
                    .any(|src| kinds[*src] != Some(ValueKind::Solid))
                {
                    return Err(TapeError::invalid(
                        at,
                        "3D operations cannot consume unlifted Phi",
                    ));
                }
                ValueKind::Solid
            }
        };
        if ins.op == OP_FRAME_EXIT {
            let Some(PointLevel::Frame { enter, slot, .. }) = levels.pop() else {
                return Err(TapeError::invalid(
                    at,
                    "frame exit crosses a point scope or underflows",
                ));
            };
            if slot != ins.idx
                || ins.pad0 == 0
                || at.checked_sub(ins.pad0) != Some(enter)
                || ins.src_b != 0
                || ins.pad1 != 0
                || [ins.blend, ins.profile, ins.smooth, ins.aux1, ins.aux2]
                    .iter()
                    .any(|v| *v != 0.0)
            {
                return Err(TapeError::invalid(
                    at,
                    "frame exit pairing or payload disagrees",
                ));
            }
            epoch = levels
                .iter()
                .rev()
                .find_map(|l| match l {
                    PointLevel::Frame { enter, .. } => Some(enter + 1),
                    _ => None,
                })
                .unwrap_or(0);
        }
        if let Some(dst) = dst {
            if levels.iter().any(
                |l| matches!(l, PointLevel::Frame { protected,.. } if protected & (1 << dst) != 0),
            ) {
                return Err(TapeError::invalid(
                    at,
                    "child overwrites a parent register live across its frame",
                ));
            }
            owner[*dst] = Some(epoch);
            kinds[*dst] = Some(value_kind);
            last_value = Some(*dst);
            produced = true;
        }
    }
    if levels.len() != 1
        || !produced
        || last_value.is_some_and(|r| kinds[r] != Some(ValueKind::Solid))
    {
        return Err(TapeError::invalid(
            tape.len(),
            "incomplete frame/point/value program",
        ));
    }
    Ok(())
}
