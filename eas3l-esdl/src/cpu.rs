//! ESDL-to-CPU adapter, outside geometry compilation.
use crate::{decode_scene_delta, DecodeError};
use eas3l_compile::cpu::{
    prepare_scene_delta, CompiledCpuChain, CpuCompileError, CpuCompileOptions, CpuErrorKind,
    CpuInputs, PreparedCpuChain,
};
use eas3l_model::ObjectId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuEsdlError {
    Decode(DecodeError),
    Compile(CpuCompileError),
}

impl CpuEsdlError {
    #[must_use]
    pub fn kind(&self) -> CpuErrorKind {
        match self {
            Self::Decode(_) => CpuErrorKind::InvalidInput,
            Self::Compile(error) => error.kind(),
        }
    }
}
impl std::fmt::Display for CpuEsdlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(error) => write!(f, "from_esdl: decode failed: {error}"),
            Self::Compile(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for CpuEsdlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Compile(error) => Some(error),
        }
    }
}
impl From<DecodeError> for CpuEsdlError {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}
impl From<CpuCompileError> for CpuEsdlError {
    fn from(error: CpuCompileError) -> Self {
        Self::Compile(error)
    }
}
pub fn prepare_esdl(
    bytes: &[u8],
    base: Option<ObjectId>,
    options: CpuCompileOptions,
) -> Result<PreparedCpuChain, CpuEsdlError> {
    let delta = decode_scene_delta(bytes)?;
    Ok(prepare_scene_delta(&delta, base, options)?)
}
pub fn compile_esdl(
    bytes: &[u8],
    base: Option<ObjectId>,
    options: CpuCompileOptions,
    inputs: CpuInputs<'_>,
) -> Result<CompiledCpuChain, CpuEsdlError> {
    Ok(prepare_esdl(bytes, base, options)?.compile(inputs)?)
}
