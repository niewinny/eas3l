//! Checked portable profile import and the demand of its actual flat schedule.
//!
//! This module never evaluates a nested program. Its immutable numeric payload
//! is separate from source/provenance and the shared-allocator emission plan.
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use eas3l_model::profile::{
    ProfileAxisClosure, ProfileBoolean, ProfileInstruction, ProfileLift, ProfileOp,
    ProfileProgramV1, ProfileSpanGeometry, PROFILE_PROGRAM_FORMAT, PROFILE_PROGRAM_VERSION,
};
use eas3l_schema::limits::{MAX_EVAL_REGISTERS, MAX_INSTRUCTIONS};
use eas3l_sdf::field2::{
    Arc2, Boolean2, BoundaryLoop, BoundaryRegion, BoundarySpan, DistanceGuarantee,
    ExtrusionParameters, Instruction2, Op2, PlanarLeaf, PlanarLeafSpec, PlanarLift, ProfilePayload,
    Program2, Segment2, Span2,
};

mod content_key;
pub use content_key::ProfileContentKey;

mod sources;
pub(crate) use sources::{prepare_sources, resolve_owner, validate_owner_storage};
pub use sources::{CheckedProfileInputs, CheckedProfileTable};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProfileError {
    pub code: String,
    pub message: String,
}

impl ProfileError {
    pub(crate) fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ProfileError {}

impl From<eas3l_sdf::field2::Error2> for ProfileError {
    fn from(error: eas3l_sdf::field2::Error2) -> Self {
        Self {
            code: error.code,
            message: error.message,
        }
    }
}

type Result<T> = std::result::Result<T, ProfileError>;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LeafDemand {
    /// Includes the single final lift, or zero for a typed known-empty result.
    pub instructions: usize,
    pub registers: usize,
    /// Leaves read the owner inverse at the current point; no extra frame.
    pub point_extra: usize,
}

/// Sparse immutable association for a semantic f64 Phi width in a 48-byte
/// transport tape. Consumers verify its encoded entry before using the plan.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ProfileCombineBinding {
    pub instruction_index: usize,
    pub primitive_index: usize,
    pub plan_step: usize,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ProfileBounds<const N: usize> {
    pub minimum: [f64; N],
    pub maximum: [f64; N],
}

impl<const N: usize> ProfileBounds<N> {
    fn checked(minimum: [f64; N], maximum: [f64; N]) -> Result<Self> {
        if (0..N)
            .any(|i| !minimum[i].is_finite() || !maximum[i].is_finite() || minimum[i] > maximum[i])
        {
            return Err(ProfileError::new(
                "PROFILE_BOUNDS",
                "profile bound is not finite and ordered",
            ));
        }
        Ok(Self { minimum, maximum })
    }

    fn union(self, other: Self) -> Self {
        Self {
            minimum: std::array::from_fn(|i| self.minimum[i].min(other.minimum[i])),
            maximum: std::array::from_fn(|i| self.maximum[i].max(other.maximum[i])),
        }
    }

    fn expanded(self, amount: f64) -> Result<Self> {
        if amount == 0.0 {
            return Ok(self);
        }
        Self::checked(
            std::array::from_fn(|i| (self.minimum[i] - amount).next_down()),
            std::array::from_fn(|i| (self.maximum[i] + amount).next_up()),
        )
    }
}

/// Finite boxes additionally certify an outside-box lower bound for Phi.
/// They are deliberately conservative, rather than tight material extents.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ProfileSupport<const N: usize = 3> {
    KnownEmpty,
    Finite(ProfileBounds<N>),
    Unbounded,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckedProfileProgram {
    source: Arc<ProfileProgramV1>,
    content_key: ProfileContentKey,
    numeric: Arc<[Op2]>,
    contributors: Arc<[String]>,
    guarantee: DistanceGuarantee,
}

impl CheckedProfileProgram {
    pub fn import(source: &ProfileProgramV1) -> Result<Self> {
        Self::from_owned(source.clone())
    }

    /// Owned import avoids copying an already owned deserialized description.
    pub fn from_owned(source: ProfileProgramV1) -> Result<Self> {
        if source.format != PROFILE_PROGRAM_FORMAT || source.version != PROFILE_PROGRAM_VERSION {
            return Err(ProfileError::new(
                "PROFILE_FORMAT",
                "unsupported profile program format/version",
            ));
        }
        identifier(&source.units, "units")?;
        identifier(&source.output_id, "output ID")?;
        if let Some(origin) = &source.origin {
            identifier(&origin.document_id, "origin document ID")?;
            identifier(&origin.authoring_output_id, "origin output ID")?;
        }
        let instructions = source
            .instructions
            .iter()
            .map(import_instruction)
            .collect::<Result<Vec<_>>>()?;
        // The common numeric authority validates ALL nodes before reachability,
        // including width rules, unique IDs and earlier-slot references.
        let validated = Program2::new(instructions, source.output_slot as usize)?;
        if validated.output_id() != source.output_id {
            return Err(ProfileError::new(
                "PROFILE_OUTPUT",
                "output ID does not match output slot",
            ));
        }
        // A generic imported boundary does not certify exposed material edges.
        let guarantee = if validated.instructions().len() == 1
            && !matches!(validated.instructions()[0].op, Op2::Boundary(_))
        {
            DistanceGuarantee::ExactDistance
        } else {
            DistanceGuarantee::DistanceBound
        };
        let numeric = validated
            .instructions()
            .iter()
            .map(|i| i.op.clone())
            .collect::<Vec<_>>()
            .into();
        let contributors = validated.contributors().to_vec().into();
        let content_key = content_key::program(&source);
        Ok(Self {
            source: Arc::new(source),
            content_key,
            numeric,
            contributors,
            guarantee,
        })
    }

    pub fn source(&self) -> &ProfileProgramV1 {
        &self.source
    }
    pub fn contributors(&self) -> &[String] {
        &self.contributors
    }
    pub fn guarantee(&self) -> DistanceGuarantee {
        self.guarantee
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ProfileExtrusion {
    /// Explicit conversion; units labels never introduce a second scale.
    pub units_to_model: f64,
    pub depth: f64,
    /// Start of the slab, matching Extrusion2's [offset, offset+depth].
    pub offset: f64,
    pub cap_rounding: f64,
    /// The rims' Chisel edge profile number (0 Round) and its Smooth, authored units.
    pub cap_profile: u32,
    pub cap_smooth: f64,
}

/// One complete turn about the drawing-y line `u = axis_u`. A partial turn needs
/// its own angular origin, handedness and wedge contract, and is not this source.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ProfileRevolution {
    /// Explicit conversion; units labels never introduce a second scale.
    pub units_to_model: f64,
    pub axis_u: f64,
    pub closure: ProfileAxisClosure,
}

/// A checked program's lift, retained for identity and rebuild comparison.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ProfilePlanLift {
    Extrusion(ProfileExtrusion),
    Revolution(ProfileRevolution),
}

impl ProfilePlanLift {
    pub fn new(units_to_model: f64, lift: ProfileLift) -> Self {
        match lift {
            ProfileLift::Extrusion {
                depth,
                offset,
                cap_rounding,
                cap_profile,
                cap_smooth,
            } => Self::Extrusion(ProfileExtrusion {
                units_to_model,
                depth,
                offset,
                cap_rounding,
                cap_profile,
                cap_smooth,
            }),
            ProfileLift::Revolution { axis_u, closure } => Self::Revolution(ProfileRevolution {
                units_to_model,
                axis_u,
                closure,
            }),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DestinationReuse {
    New,
    Left,
    Right,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ProfileStepOp {
    Leaf {
        leaf_index: usize,
    },
    Combine {
        boolean: Boolean2,
        a: usize,
        b: usize,
        width: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProfileStep {
    pub source_slot: u32,
    pub op: ProfileStepOp,
    pub destination: DestinationReuse,
    pub release_a: bool,
    pub release_b: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProfilePlan {
    program: Arc<CheckedProfileProgram>,
    lift: ProfilePlanLift,
    content_key: ProfileContentKey,
    center: [f64; 3],
    support: ProfileSupport,
    payload: Arc<ProfilePayload>,
    steps: Arc<[ProfileStep]>,
    output_value: Option<usize>,
    demand: LeafDemand,
}

/// The complete scaled Phi graph, before a lift chooses its center and support.
struct PlannedProgram {
    nodes: Vec<PlannedNode>,
    output: Option<usize>,
    support: ProfileSupport<2>,
}

fn positive_scale(units_to_model: f64) -> Result<f64> {
    let scale = finite(units_to_model, "units-to-model scale")?;
    if scale <= 0.0 {
        return Err(ProfileError::new(
            "PROFILE_UNITS",
            "units-to-model scale must be positive",
        ));
    }
    Ok(scale)
}

/// Scale every leaf and reduce the graph. `closed_axis` applies material closure
/// to each leaf on its own, which preserves every Boolean's meaning for r >= 0:
/// the leaves change only on and behind the axis, where no query reads.
fn plan_program(
    program: &CheckedProfileProgram,
    scale: f64,
    closed_axis: Option<f64>,
) -> Result<PlannedProgram> {
    let mut nodes = Vec::with_capacity(program.numeric.len());
    let mut values = Vec::with_capacity(program.numeric.len());
    let mut supports = Vec::with_capacity(program.numeric.len());
    for op in program.numeric.iter() {
        match op {
            Op2::Combine { kind, a, b, width } => {
                let width = scaled(*width, scale, *width > 0.0)?;
                let support = combine_support(*kind, supports[*a], supports[*b], width)?;
                let value = match (values[*a], values[*b]) {
                    (None, None) => None,
                    (None, Some(b)) if matches!(kind, Boolean2::Union | Boolean2::SmoothUnion) => {
                        Some(b)
                    }
                    (Some(a), None)
                        if !matches!(
                            kind,
                            Boolean2::Intersection | Boolean2::SmoothIntersection
                        ) =>
                    {
                        Some(a)
                    }
                    (None, _) | (_, None) => None,
                    (Some(a), Some(b)) => {
                        let at = nodes.len();
                        nodes.push(PlannedNode::Combine {
                            boolean: *kind,
                            a,
                            b,
                            width,
                        });
                        supports.push(support);
                        values.push(Some(at));
                        continue;
                    }
                };
                nodes.push(PlannedNode::Removed);
                supports.push(support);
                values.push(value);
            }
            leaf => {
                let mut leaf = scale_leaf(leaf, scale)?;
                if let Some(axis) = closed_axis {
                    leaf = close_on_axis(&leaf, axis, scale)?;
                }
                let support = leaf_support(&leaf)?;
                let value = (!leaf.is_known_empty()).then_some(nodes.len());
                nodes.push(PlannedNode::Leaf(leaf));
                supports.push(support);
                values.push(value);
            }
        }
    }
    let source_output = program.source.output_slot as usize;
    Ok(PlannedProgram {
        nodes,
        output: values[source_output],
        support: supports[source_output],
    })
}

/// Edges closer than this to the axis lie on it: a solver's residual in the
/// program's units, or the coordinates' own rounding if that is larger.
fn axis_tolerance(scale: f64, reach: f64) -> f64 {
    (1e-6 * scale).max(reach.abs() * 1e-12)
}

/// Replace an edge on the axis with the same closure on its far side, as the
/// native revolve builder does. Winding still sees the region from r > 0, the new
/// edges lie behind the axis, and the axis itself becomes interior.
fn close_on_axis(leaf: &PlanarLeaf, axis: f64, scale: f64) -> Result<PlanarLeaf> {
    let closed = match leaf.spec() {
        PlanarLeafSpec::Box {
            center,
            half_extents,
        } => {
            let (near, far) = (center[0] - half_extents[0], center[0] + half_extents[0]);
            if (near - axis).abs() > axis_tolerance(scale, far) || far <= axis {
                return Ok(leaf.clone());
            }
            let behind = axis - (far - axis);
            PlanarLeafSpec::Box {
                center: [behind / 2.0 + far / 2.0, center[1]],
                half_extents: [far / 2.0 - behind / 2.0, half_extents[1]],
            }
        }
        // A clip whose edge is the axis, keeping the positive side. Its value
        // stays the distance past the far edge; a Boolean with the shape it clips
        // then answers from that shape's own boundary on this side.
        PlanarLeafSpec::HalfPlane { origin, normal } => {
            let reach = 1e3 * scale;
            if (origin[0] - axis).abs() > axis_tolerance(scale, axis) || normal[0] > -1.0 + 1e-12 {
                return Ok(leaf.clone());
            }
            PlanarLeafSpec::HalfPlane {
                origin: [axis - reach, origin[1]],
                normal: *normal,
            }
        }
        PlanarLeafSpec::Circle { .. } => return Ok(leaf.clone()),
        PlanarLeafSpec::Boundary(region) => {
            let reach = region
                .boundary()
                .flat_map(|span| {
                    let arc = match span.geometry {
                        Span2::Arc(arc) => arc.center[0] + arc.radius(),
                        Span2::Line(_) => span.start()[0],
                    };
                    [span.start()[0], span.end()[0], arc]
                })
                .fold(axis, f64::max)
                - axis;
            let tolerance = axis_tolerance(scale, axis.abs() + reach);
            let on_axis = |span: &BoundarySpan| {
                matches!(span.geometry, Span2::Line(_))
                    && (span.start()[0] - axis).abs() <= tolerance
                    && (span.end()[0] - axis).abs() <= tolerance
            };
            if !region.boundary().any(on_axis) {
                return Ok(leaf.clone());
            }
            // Past the region's own reach, so no query on r >= 0 is nearer to the
            // closure than to the exposed edge it replaces.
            let behind = axis - reach.max(tolerance * 2.0) - tolerance;
            let loops = region
                .loops
                .iter()
                .map(|loop_| {
                    let mut spans = Vec::with_capacity(loop_.spans.len() + 2);
                    for span in &loop_.spans {
                        if !on_axis(span) {
                            spans.push(span.clone());
                            continue;
                        }
                        let (start, end) = (span.start(), span.end());
                        for (a, b) in [
                            (start, [behind, start[1]]),
                            ([behind, start[1]], [behind, end[1]]),
                            ([behind, end[1]], end),
                        ] {
                            spans.push(BoundarySpan::new(
                                span.source_id.clone(),
                                span.role.clone(),
                                Span2::Line(Segment2::new(a, b)?),
                                span.parameter_start,
                                span.parameter_end,
                            )?);
                        }
                    }
                    Ok(BoundaryLoop::new(spans)?)
                })
                .collect::<Result<Vec<_>>>()?;
            PlanarLeafSpec::Boundary(Arc::new(BoundaryRegion::new(
                loops,
                region.operation_id.clone(),
            )?))
        }
    };
    Ok(PlanarLeaf::new(closed)?)
}

impl ProfilePlan {
    /// The one entry a source attachment takes: its lift says which plan it is.
    pub fn lifted(program: &CheckedProfileProgram, lift: ProfilePlanLift) -> Result<Arc<Self>> {
        match lift {
            ProfilePlanLift::Extrusion(extrusion) => Self::extrude(program, extrusion),
            ProfilePlanLift::Revolution(revolution) => Self::revolve(program, revolution),
        }
    }

    pub fn revolve(
        program: &CheckedProfileProgram,
        revolution: ProfileRevolution,
    ) -> Result<Arc<Self>> {
        let scale = positive_scale(revolution.units_to_model)?;
        let axis = scaled(finite(revolution.axis_u, "revolution axis")?, scale, false)?;
        let closed_axis = (revolution.closure == ProfileAxisClosure::Material).then_some(axis);
        let PlannedProgram {
            nodes,
            output,
            support: planar_support,
        } = plan_program(program, scale, closed_axis)?;
        let center_v = match planar_support {
            ProfileSupport::Finite(b) => b.minimum[1] / 2.0 + b.maximum[1] / 2.0,
            _ => 0.0,
        };
        let center = [axis, center_v, 0.0];
        let support = match planar_support {
            ProfileSupport::KnownEmpty => ProfileSupport::KnownEmpty,
            ProfileSupport::Unbounded => ProfileSupport::Unbounded,
            ProfileSupport::Finite(b) => {
                let radius = finite(b.maximum[0] - axis, "revolution radius")?;
                if radius <= 0.0 {
                    return Err(ProfileError::new(
                        "PROFILE_REVOLVE_AXIS",
                        "the profile has no material on the positive side of its axis",
                    ));
                }
                let radius = radius.next_up();
                ProfileSupport::Finite(ProfileBounds::checked(
                    [(axis - radius).next_down(), b.minimum[1], -radius],
                    [(axis + radius).next_up(), b.maximum[1], radius],
                )?)
            }
        };
        let (steps, leaves, output_value, demand) = schedule(&nodes, output, [axis, center_v])?;
        let payload = Arc::new(ProfilePayload::new(leaves, PlanarLift::Revolution)?);
        let lift = ProfilePlanLift::Revolution(revolution);
        Ok(Arc::new(Self {
            program: Arc::new(program.clone()),
            lift,
            content_key: content_key::lift(program.content_key, lift),
            center,
            support,
            payload,
            steps: steps.into(),
            output_value,
            demand,
        }))
    }

    pub fn extrude(
        program: &CheckedProfileProgram,
        extrusion: ProfileExtrusion,
    ) -> Result<Arc<Self>> {
        let scale = positive_scale(extrusion.units_to_model)?;
        // Validate authored parameters before conversion too: underflow must
        // not turn a negative rounding into an apparently valid signed zero.
        ExtrusionParameters::new(extrusion.depth, extrusion.offset, extrusion.cap_rounding)?
            .with_cap_profile(extrusion.cap_profile, extrusion.cap_smooth)?;
        let depth = scaled(extrusion.depth, scale, true)?;
        let offset = scaled(extrusion.offset, scale, false)?;
        let rounding = scaled(extrusion.cap_rounding, scale, extrusion.cap_rounding > 0.0)?;
        let smooth = scaled(extrusion.cap_smooth, scale, false)?;
        ExtrusionParameters::new(depth, offset, rounding)?
            .with_cap_profile(extrusion.cap_profile, smooth)?;
        let center_z = finite(offset + depth / 2.0, "slab center")?;
        let end_z = finite(offset + depth, "slab end")?;
        let local_offset = finite(offset - center_z, "centered slab offset")?;
        let numeric_extrusion = ExtrusionParameters::new(depth, local_offset, rounding)?
            .with_cap_profile(extrusion.cap_profile, smooth)?;

        let PlannedProgram {
            nodes,
            output,
            support: planar_support,
        } = plan_program(program, scale, None)?;
        let center_xy = match planar_support {
            ProfileSupport::Finite(b) => {
                std::array::from_fn(|i| b.minimum[i] / 2.0 + b.maximum[i] / 2.0)
            }
            _ => [0.0; 2],
        };
        let center = [center_xy[0], center_xy[1], center_z];
        let support = match planar_support {
            ProfileSupport::KnownEmpty => ProfileSupport::KnownEmpty,
            ProfileSupport::Unbounded => ProfileSupport::Unbounded,
            ProfileSupport::Finite(b) => ProfileSupport::Finite(ProfileBounds::checked(
                [b.minimum[0], b.minimum[1], offset.next_down()],
                [b.maximum[0], b.maximum[1], end_z.next_up()],
            )?),
        };
        let (steps, leaves, output_value, demand) = schedule(&nodes, output, center_xy)?;
        let payload = Arc::new(ProfilePayload::new(leaves, numeric_extrusion)?);
        let lift = ProfilePlanLift::Extrusion(extrusion);
        Ok(Arc::new(Self {
            program: Arc::new(program.clone()),
            lift,
            content_key: content_key::lift(program.content_key, lift),
            center,
            support,
            payload,
            steps: steps.into(),
            output_value,
            demand,
        }))
    }

    pub fn program(&self) -> &CheckedProfileProgram {
        &self.program
    }
    pub fn lift(&self) -> ProfilePlanLift {
        self.lift
    }
    pub fn is_revolution(&self) -> bool {
        matches!(self.lift, ProfilePlanLift::Revolution(_))
    }
    /// Cached original program/provenance, unit scale and lift identity.
    /// Excludes placement and owner indices. This cache key is not admission
    /// authority: checked-source reuse still compares the complete f64 bits.
    pub fn content_key(&self) -> ProfileContentKey {
        self.content_key
    }
    pub fn center(&self) -> [f64; 3] {
        self.center
    }
    pub fn support(&self) -> ProfileSupport {
        self.support
    }
    pub fn payload(&self) -> &Arc<ProfilePayload> {
        &self.payload
    }
    pub fn steps(&self) -> &[ProfileStep] {
        &self.steps
    }
    pub fn output_value(&self) -> Option<usize> {
        self.output_value
    }
    pub fn demand(&self) -> LeafDemand {
        self.demand
    }
}

#[derive(Clone)]
enum PlannedNode {
    Removed,
    Leaf(PlanarLeaf),
    Combine {
        boolean: Boolean2,
        a: usize,
        b: usize,
        width: f64,
    },
}

fn identifier(value: &str, label: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(ProfileError::new(
            "INVALID_ID",
            format!("{label} must be nonempty"),
        ));
    }
    Ok(())
}

fn finite(value: f64, label: &str) -> Result<f64> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| ProfileError::new("NONFINITE_NUMBER", format!("{label} must be finite")))
}

fn scaled(value: f64, scale: f64, positive: bool) -> Result<f64> {
    let result = finite(value * scale, "converted parameter")?;
    if positive && result <= 0.0 {
        return Err(ProfileError::new(
            "PROFILE_UNREPRESENTABLE",
            "positive parameter underflowed during unit conversion",
        ));
    }
    Ok(result)
}

fn boolean(value: ProfileBoolean) -> Boolean2 {
    match value {
        ProfileBoolean::Union => Boolean2::Union,
        ProfileBoolean::Intersection => Boolean2::Intersection,
        ProfileBoolean::Difference => Boolean2::Difference,
        ProfileBoolean::SmoothUnion => Boolean2::SmoothUnion,
        ProfileBoolean::SmoothIntersection => Boolean2::SmoothIntersection,
        ProfileBoolean::SmoothDifference => Boolean2::SmoothDifference,
    }
}

/// Explicit mapping: the portable enum declaration order is not the wire ABI.
pub fn encoded_boolean(value: Boolean2) -> eas3l_schema::booleans::BooleanOp {
    use eas3l_schema::booleans::BooleanOp;
    match value {
        Boolean2::Union => BooleanOp::Union,
        Boolean2::Difference => BooleanOp::Subtract,
        Boolean2::Intersection => BooleanOp::Intersect,
        Boolean2::SmoothUnion => BooleanOp::SmoothUnion,
        Boolean2::SmoothDifference => BooleanOp::SmoothSubtract,
        Boolean2::SmoothIntersection => BooleanOp::SmoothIntersect,
    }
}

fn import_instruction(instruction: &ProfileInstruction) -> Result<Instruction2> {
    let op = match &instruction.op {
        ProfileOp::Circle { center, radius } => Op2::Circle {
            center: *center,
            radius: *radius,
        },
        ProfileOp::Box {
            center,
            half_extents,
        } => Op2::Box {
            center: *center,
            half_extents: *half_extents,
        },
        ProfileOp::HalfPlane { origin, normal } => Op2::HalfPlane {
            origin: *origin,
            normal: *normal,
        },
        ProfileOp::Combine {
            boolean: kind,
            a,
            b,
            width,
        } => Op2::Combine {
            kind: boolean(*kind),
            a: *a as usize,
            b: *b as usize,
            width: *width,
        },
        ProfileOp::Boundary {
            loops,
            operation_id,
        } => {
            let loops = loops
                .iter()
                .map(|loop_| {
                    let spans = loop_
                        .spans
                        .iter()
                        .map(|span| {
                            let geometry = match span.geometry {
                                ProfileSpanGeometry::Line { start, end } => {
                                    Span2::Line(Segment2::new(start, end)?)
                                }
                                ProfileSpanGeometry::Arc {
                                    start,
                                    end,
                                    center,
                                    clockwise,
                                } => Span2::Arc(Arc2::new(start, end, center, clockwise)?),
                            };
                            BoundarySpan::new(
                                span.source_id.clone(),
                                span.role.clone(),
                                geometry,
                                span.parameter_start,
                                span.parameter_end,
                            )
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    BoundaryLoop::new(spans)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Op2::Boundary(Arc::new(BoundaryRegion::new(loops, operation_id.clone())?))
        }
    };
    Ok(Instruction2 {
        id: instruction.id.clone(),
        source_ids: instruction.source_ids.clone(),
        op,
    })
}

fn map_leaf(op: &Op2, scale: f64, shift: [f64; 2]) -> Result<PlanarLeaf> {
    let point = |p: [f64; 2]| -> Result<[f64; 2]> {
        Ok([
            finite(
                scaled(p[0], scale, false)? - shift[0],
                "centered coordinate",
            )?,
            finite(
                scaled(p[1], scale, false)? - shift[1],
                "centered coordinate",
            )?,
        ])
    };
    let spec = match op {
        Op2::Circle { center, radius } => PlanarLeafSpec::Circle {
            center: point(*center)?,
            radius: scaled(*radius, scale, true)?,
        },
        Op2::Box {
            center,
            half_extents,
        } => PlanarLeafSpec::Box {
            center: point(*center)?,
            half_extents: [
                scaled(half_extents[0], scale, true)?,
                scaled(half_extents[1], scale, true)?,
            ],
        },
        Op2::HalfPlane { origin, normal } => PlanarLeafSpec::HalfPlane {
            origin: point(*origin)?,
            normal: *normal,
        },
        Op2::Boundary(region) => {
            let loops = region
                .loops
                .iter()
                .map(|loop_| {
                    let spans = loop_
                        .spans
                        .iter()
                        .map(|span| {
                            let geometry = match span.geometry {
                                Span2::Line(line) => Span2::Line(Segment2::new(
                                    point(line.start)?,
                                    point(line.end)?,
                                )?),
                                Span2::Arc(arc) => Span2::Arc(Arc2::new(
                                    point(arc.start)?,
                                    point(arc.end)?,
                                    point(arc.center)?,
                                    arc.clockwise,
                                )?),
                            };
                            Ok(BoundarySpan::new(
                                span.source_id.clone(),
                                span.role.clone(),
                                geometry,
                                span.parameter_start,
                                span.parameter_end,
                            )?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(BoundaryLoop::new(spans)?)
                })
                .collect::<Result<Vec<_>>>()?;
            PlanarLeafSpec::Boundary(Arc::new(BoundaryRegion::new(
                loops,
                region.operation_id.clone(),
            )?))
        }
        Op2::Combine { .. } => {
            return Err(ProfileError::new(
                "PROFILE_INTERNAL",
                "combine is not a numeric leaf",
            ));
        }
    };
    Ok(PlanarLeaf::new(spec)?)
}

fn scale_leaf(op: &Op2, scale: f64) -> Result<PlanarLeaf> {
    map_leaf(op, scale, [0.0; 2])
}

fn recenter_leaf(leaf: &PlanarLeaf, center: [f64; 2]) -> Result<PlanarLeaf> {
    let op = match leaf.spec() {
        PlanarLeafSpec::Circle { center, radius } => Op2::Circle {
            center: *center,
            radius: *radius,
        },
        PlanarLeafSpec::Box {
            center,
            half_extents,
        } => Op2::Box {
            center: *center,
            half_extents: *half_extents,
        },
        PlanarLeafSpec::HalfPlane { origin, normal } => Op2::HalfPlane {
            origin: *origin,
            normal: *normal,
        },
        PlanarLeafSpec::Boundary(region) => Op2::Boundary(Arc::clone(region)),
    };
    map_leaf(&op, 1.0, center)
}

fn leaf_support(leaf: &PlanarLeaf) -> Result<ProfileSupport<2>> {
    let bounds = match leaf.spec() {
        PlanarLeafSpec::HalfPlane { .. } => return Ok(ProfileSupport::Unbounded),
        PlanarLeafSpec::Circle { center, radius } => ProfileBounds::checked(
            std::array::from_fn(|i| (center[i] - radius).next_down()),
            std::array::from_fn(|i| (center[i] + radius).next_up()),
        )?,
        PlanarLeafSpec::Box {
            center,
            half_extents,
        } => ProfileBounds::checked(
            std::array::from_fn(|i| (center[i] - half_extents[i]).next_down()),
            std::array::from_fn(|i| (center[i] + half_extents[i]).next_up()),
        )?,
        PlanarLeafSpec::Boundary(region) => {
            if region.is_empty() {
                return Ok(ProfileSupport::KnownEmpty);
            }
            let mut minimum = [f64::INFINITY; 2];
            let mut maximum = [f64::NEG_INFINITY; 2];
            let mut include = |p: [f64; 2]| -> Result<()> {
                for i in 0..2 {
                    finite(p[i], "boundary bound")?;
                    minimum[i] = minimum[i].min(p[i]);
                    maximum[i] = maximum[i].max(p[i]);
                }
                Ok(())
            };
            for span in region.boundary() {
                include(span.geometry.start())?;
                include(span.geometry.end())?;
                if let Span2::Arc(arc) = span.geometry {
                    for (angle, direction) in [
                        (0.0, [1.0, 0.0]),
                        (std::f64::consts::FRAC_PI_2, [0.0, 1.0]),
                        (std::f64::consts::PI, [-1.0, 0.0]),
                        (3.0 * std::f64::consts::FRAC_PI_2, [0.0, -1.0]),
                    ] {
                        if arc.contains_angle(angle)? {
                            let radius = arc.radius();
                            include([
                                arc.center[0] + radius * direction[0],
                                arc.center[1] + radius * direction[1],
                            ])?;
                        }
                    }
                }
            }
            ProfileBounds::checked(minimum.map(f64::next_down), maximum.map(f64::next_up))?
        }
    };
    Ok(ProfileSupport::Finite(bounds))
}

fn combine_support(
    kind: Boolean2,
    a: ProfileSupport<2>,
    b: ProfileSupport<2>,
    width: f64,
) -> Result<ProfileSupport<2>> {
    use ProfileSupport::{Finite, KnownEmpty, Unbounded};
    let result = match kind {
        Boolean2::Union | Boolean2::SmoothUnion => match (a, b) {
            (KnownEmpty, x) | (x, KnownEmpty) => x,
            (Finite(a), Finite(b)) => Finite(a.union(b).expanded(
                if kind == Boolean2::SmoothUnion && width > 0.0 {
                    (width / 4.0).next_up()
                } else {
                    0.0
                },
            )?),
            _ => Unbounded,
        },
        Boolean2::Intersection | Boolean2::SmoothIntersection => match (a, b) {
            (KnownEmpty, _) | (_, KnownEmpty) => KnownEmpty,
            // Tight intersection boxes do NOT have the same outside-box
            // distance certificate; max of perpendicular strip fields proves it.
            (Finite(a), _) | (_, Finite(a)) => Finite(a),
            _ => Unbounded,
        },
        Boolean2::Difference | Boolean2::SmoothDifference => a,
    };
    Ok(result)
}

fn schedule(
    nodes: &[PlannedNode],
    output: Option<usize>,
    center: [f64; 2],
) -> Result<(Vec<ProfileStep>, Vec<PlanarLeaf>, Option<usize>, LeafDemand)> {
    let Some(output) = output else {
        return Ok((
            vec![],
            vec![],
            None,
            LeafDemand {
                instructions: 0,
                registers: 0,
                point_extra: 0,
            },
        ));
    };
    let mut reachable = HashSet::new();
    let mut stack = vec![output];
    while let Some(node) = stack.pop() {
        if reachable.insert(node) {
            if let PlannedNode::Combine { a, b, .. } = nodes[node] {
                stack.extend([a, b]);
            }
        }
    }
    if reachable.len() >= MAX_INSTRUCTIONS {
        return Err(ProfileError::new(
            "CAPACITY",
            "complete profile and final lift exceed instruction capacity",
        ));
    }
    let mut mapping = vec![usize::MAX; nodes.len()];
    let mut leaves = Vec::new();
    let mut steps = Vec::with_capacity(reachable.len());
    for (source_slot, node) in nodes.iter().enumerate() {
        if !reachable.contains(&source_slot) {
            continue;
        }
        let op = match node {
            PlannedNode::Leaf(leaf) => {
                let leaf_index = leaves.len();
                leaves.push(recenter_leaf(leaf, center)?);
                ProfileStepOp::Leaf { leaf_index }
            }
            PlannedNode::Combine {
                boolean,
                a,
                b,
                width,
            } => ProfileStepOp::Combine {
                boolean: *boolean,
                a: mapping[*a],
                b: mapping[*b],
                width: *width,
            },
            PlannedNode::Removed => {
                return Err(ProfileError::new(
                    "PROFILE_INTERNAL",
                    "removed profile value is reachable",
                ));
            }
        };
        mapping[source_slot] = steps.len();
        steps.push(ProfileStep {
            source_slot: source_slot as u32,
            op,
            destination: DestinationReuse::New,
            release_a: false,
            release_b: false,
        });
    }
    let output_value = mapping[output];
    let mut last_use = vec![0usize; steps.len()];
    for (i, step) in steps.iter().enumerate() {
        if let ProfileStepOp::Combine { a, b, .. } = step.op {
            last_use[a] = i;
            last_use[b] = i;
        }
    }
    last_use[output_value] = steps.len();
    let mut live = 0usize;
    let mut peak = 0usize;
    for (i, step) in steps.iter_mut().enumerate() {
        match step.op {
            ProfileStepOp::Leaf { .. } => {
                live += 1;
                peak = peak.max(live);
            }
            ProfileStepOp::Combine { a, b, .. } => {
                step.release_a = last_use[a] == i;
                step.release_b = b != a && last_use[b] == i;
                step.destination = if step.release_a {
                    DestinationReuse::Left
                } else if step.release_b {
                    DestinationReuse::Right
                } else {
                    DestinationReuse::New
                };
                peak = peak.max(live + usize::from(step.destination == DestinationReuse::New));
                live = live - usize::from(step.release_a) - usize::from(step.release_b) + 1;
            }
        }
    }
    if live != 1 {
        return Err(ProfileError::new(
            "PROFILE_INTERNAL",
            "profile schedule did not retain exactly one result",
        ));
    }
    if peak > MAX_EVAL_REGISTERS {
        return Err(ProfileError::new(
            "CAPACITY",
            "profile schedule exceeds shared register capacity",
        ));
    }
    let demand = LeafDemand {
        instructions: steps.len() + 1,
        registers: peak,
        point_extra: 0,
    };
    Ok((steps, leaves, Some(output_value), demand))
}

#[cfg(test)]
#[path = "profile_tests.rs"]
mod tests;
