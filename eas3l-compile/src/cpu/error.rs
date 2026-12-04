//! Typed failures from the shared CPU compilation path.

use std::fmt;

use crate::ir::ObjectId;

/// Error category independent of any host application's exception types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuErrorKind {
    InvalidInput,
    MissingPayload,
    UnsupportedGeometry,
    Capacity,
    Build,
}

/// Failures are explicit: invalid or incomplete input never becomes a void field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuCompileError {
    EmptyDelta,
    MissingChain(ObjectId),
    Truncated(ObjectId),
    Capacity(String),
    UnsupportedGeometry(String),
    BuildPanic(String),
    InvalidProfile(String),
    /// Complete portable profile source error, retaining its semantic code.
    ProfileSource(crate::profile::ProfileError),
    InvalidQueryFrame(String),
    InvalidTape(String),
    InvalidGridMetadata {
        prim_index: usize,
    },
    GridDimensionsOverflow {
        prim_index: usize,
    },
    MissingGrid {
        prim_index: usize,
        hash: u64,
    },
    GridLength {
        hash: u64,
        dims: [u32; 3],
        actual: usize,
        expected: usize,
    },
}

impl CpuCompileError {
    #[must_use]
    pub fn kind(&self) -> CpuErrorKind {
        match self {
            Self::ProfileSource(error) => match error.code.as_str() {
                "CAPACITY" => CpuErrorKind::Capacity,
                "PROFILE_UNBOUNDED" | "PROFILE_EMPTY_OPERATION" | "PROFILE_SCENE_RANGE" => {
                    CpuErrorKind::UnsupportedGeometry
                }
                _ => CpuErrorKind::InvalidInput,
            },
            Self::InvalidTape(_)
            | Self::EmptyDelta
            | Self::MissingChain(_)
            | Self::InvalidGridMetadata { .. }
            | Self::GridDimensionsOverflow { .. }
            | Self::GridLength { .. } => CpuErrorKind::InvalidInput,
            Self::MissingGrid { .. } => CpuErrorKind::MissingPayload,
            Self::InvalidProfile(_) | Self::UnsupportedGeometry(_) => {
                CpuErrorKind::UnsupportedGeometry
            }
            Self::Truncated(_) | Self::Capacity(_) => CpuErrorKind::Capacity,
            Self::BuildPanic(_) | Self::InvalidQueryFrame(_) => CpuErrorKind::Build,
        }
    }
}

impl fmt::Display for CpuCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Keep the existing native Python diagnostics while exposing typed
        // categories to applications that compile ordinary Rust inputs.
        match self {
            Self::EmptyDelta => write!(f, "from_esdl: empty SceneDelta"),
            Self::MissingChain(base) => write!(f, "from_esdl: no chain for base {}", base.0),
            Self::Truncated(base) => write!(
                f,
                "from_esdl: chain for base {} exceeds MAX_INSTRUCTIONS ({}) — \
                 too complex to compile into one tape; refusing to mesh a \
                 truncated (spatially inconsistent) field",
                base.0,
                eas3l_schema::limits::MAX_INSTRUCTIONS,
            ),
            Self::Capacity(error) => write!(f, "from_esdl: {error}"),
            Self::UnsupportedGeometry(error) => write!(f, "from_esdl: {error}"),
            Self::BuildPanic(error) => write!(f, "from_esdl: scene build panicked: {error}"),
            Self::InvalidProfile(error) => write!(f, "from_esdl: invalid Sketch profile: {error}"),
            Self::ProfileSource(error) => write!(f, "from_esdl: {error}"),
            Self::InvalidQueryFrame(error) => write!(
                f,
                "from_esdl: LOCAL query frame rejected after validation: {error}"
            ),
            Self::InvalidTape(error) => write!(f,"from_esdl: invalid instruction tape: {error}"),
            Self::InvalidGridMetadata { prim_index } => write!(
                f,
                "from_esdl: MESH prim {prim_index} carries no grid metadata (hash/dims zero) — \
                 the marshal must fill PrimIR.grid before compiling"
            ),
            Self::GridDimensionsOverflow { prim_index } => write!(
                f,
                "from_esdl: MESH prim {prim_index} grid dimensions overflow the address space"
            ),
            Self::MissingGrid { prim_index, hash } => write!(
                f,
                "from_esdl: MESH prim {prim_index} needs mesh_grids[{hash}] (flat float32 \
                 array) but it was not supplied"
            ),
            Self::GridLength { hash, dims, actual, expected } => write!(
                f,
                "from_esdl: mesh_grids[{hash}] has {actual} values but dims {dims:?} need {expected}"
            ),
        }
    }
}

impl std::error::Error for CpuCompileError {}
