//! Portable complete planar field descriptions, independent of sketch authoring.
//!
//! These are untrusted data records. Structural serde rejects unknown fields;
//! the common compiler validates the header, geometry, references and budgets.
//! No bounds, emptiness or distance-guarantee certificate is accepted here.

use serde::{Deserialize, Serialize};

pub const PROFILE_PROGRAM_FORMAT: &str = "easel.profile_program";
pub const PROFILE_PROGRAM_VERSION: u32 = 1;

/// One untrusted, source-indexed profile attachment in a scene transaction.
/// The owning RawPrim supplies placement; the compiler derives its center,
/// bounds and immutable leaf data from this program. No curve rows are used.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawProfileSource {
    pub prim_index: u32,
    pub program: ProfileProgramV1,
    /// Explicit positive scale from authored units to model units, applied once.
    pub units_to_model: f64,
    pub lift: ProfileLift,
}

/// Lengths are in the program's authored units, before units_to_model.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ProfileLift {
    Extrusion {
        depth: f64,
        /// The lower plane of the slab, matching the native Extrusion2 contract.
        offset: f64,
        cap_rounding: f64,
        /// The rims' edge profile, Chisel's profile number (0 Round, 1 Chamfer, 2 Sharp,
        /// 3 Soft, 4 Tight, 5..13 the shaped and inward ones, 32..63 counted Steps), as a
        /// Chisel shape's Cap Rounding takes it. Absent when Round.
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        cap_profile: u32,
        /// The Smooth of a profile that takes one, in the program's authored units like
        /// the rounding. Absent when zero.
        #[serde(default, skip_serializing_if = "is_zero_f64")]
        cap_smooth: f64,
    },
    /// One complete turn about the drawing-y line `u = axis_u`. A point reads
    /// the program at (axis_u + radius, height); nothing behind the axis is read.
    Revolution {
        axis_u: f64,
        closure: ProfileAxisClosure,
    },
}

/// What an edge lying exactly on the revolution axis means. The two are
/// different functions, so a source states which one it wants.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProfileAxisClosure {
    /// The program's field, unchanged: an edge on the axis stays a zero there,
    /// inside what is otherwise solid.
    Field,
    /// Edges on the axis close the profile rather than bound it, so the axis is
    /// interior material. Shells, offsets and meshes then see no inner surface.
    Material,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn is_zero_f64(value: &f64) -> bool {
    value.to_bits() == 0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileProgramV1 {
    pub format: String,
    pub version: u32,
    pub units: String,
    pub instructions: Vec<ProfileInstruction>,
    pub output_slot: u32,
    pub output_id: String,
    pub origin: Option<ProfileOrigin>,
}

impl ProfileProgramV1 {
    pub fn new(
        units: impl Into<String>,
        instructions: Vec<ProfileInstruction>,
        output_slot: u32,
        output_id: impl Into<String>,
    ) -> Self {
        Self {
            format: PROFILE_PROGRAM_FORMAT.into(),
            version: PROFILE_PROGRAM_VERSION,
            units: units.into(),
            instructions,
            output_slot,
            output_id: output_id.into(),
            origin: None,
        }
    }
}

/// Optional saved-authoring provenance; it does not choose the program output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileOrigin {
    pub document_id: String,
    pub revision: u64,
    pub authoring_output_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileInstruction {
    pub id: String,
    pub source_ids: Vec<String>,
    pub op: ProfileOp,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ProfileOp {
    Circle {
        center: [f64; 2],
        radius: f64,
    },
    Box {
        center: [f64; 2],
        half_extents: [f64; 2],
    },
    HalfPlane {
        origin: [f64; 2],
        normal: [f64; 2],
    },
    Boundary {
        loops: Vec<ProfileBoundaryLoop>,
        operation_id: String,
    },
    Combine {
        boolean: ProfileBoolean,
        a: u32,
        b: u32,
        width: f64,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProfileBoolean {
    Union,
    Intersection,
    Difference,
    SmoothUnion,
    SmoothIntersection,
    SmoothDifference,
}

/// Ordered authored spans. Tolerated endpoint gaps retain their implicit joins.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileBoundaryLoop {
    pub spans: Vec<ProfileBoundarySpan>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileBoundarySpan {
    pub source_id: Option<String>,
    pub role: String,
    pub geometry: ProfileSpanGeometry,
    pub parameter_start: f64,
    pub parameter_end: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ProfileSpanGeometry {
    Line {
        start: [f64; 2],
        end: [f64; 2],
    },
    Arc {
        start: [f64; 2],
        end: [f64; 2],
        center: [f64; 2],
        clockwise: bool,
    },
}
