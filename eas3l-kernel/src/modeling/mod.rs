//! Immutable, host-independent 3D authoring above the existing scene compiler.
//!
//! Descriptions use caller-selected model units. No Blender or sketch-unit
//! conversion is implicit. Lowering resolves source records, not a new tape;
//! compilation retains the existing compiler's f32 payloads and field semantics.
//! Group transforms are proper rigid; Taper permits accumulated translation
//! only until its AUTO_BOUNDS window can be resolved before a group rotation.
//! In particular, an unculled CPU query is not a promise of Euclidean distance
//! for arbitrary booleans, affine leaf transforms or deformations.

pub mod bend;
pub mod commands;
pub mod conversion;
pub mod dimensions;
mod lower;
pub mod point_edits;
pub mod preparation;
pub mod seeding;
pub mod source_recipes;
pub mod sources;
mod types;
mod validate;

pub use lower::{LoweredShape, Occurrence};
pub use types::*;

use crate::{CompiledCpuChain, CpuCompileError, CpuCompileOptions, CpuErrorKind, CpuInputs};
use eas3l_model::RawChainDelta;
use std::sync::Arc;

pub const MODELING_DESCRIPTION_VERSION: u32 = 1;
pub const MAX_DESCRIPTION_NODES: usize = 4096;
pub const MAX_DESCRIPTION_DEPTH: usize = 256;
pub const MAX_EXPANDED_NODES: usize = 16384;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelingError {
    pub code: String,
    pub message: String,
}
impl ModelingError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}
impl std::fmt::Display for ModelingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for ModelingError {}
impl From<CpuCompileError> for ModelingError {
    fn from(value: CpuCompileError) -> Self {
        let code = match value.kind() {
            CpuErrorKind::InvalidInput => "INVALID_GEOMETRY",
            CpuErrorKind::MissingPayload => "MISSING_PAYLOAD",
            CpuErrorKind::UnsupportedGeometry => "UNSUPPORTED_GEOMETRY",
            CpuErrorKind::Capacity => "CAPACITY",
            CpuErrorKind::Build => "BUILD_FAILURE",
        };
        Self::new(code, value.to_string())
    }
}
pub type Result<T> = std::result::Result<T, ModelingError>;

/// Validated immutable authoring instructions. Reused nodes remain unchanged.
#[derive(Clone, Debug)]
pub struct Shape {
    description: Arc<ShapeDescription>,
    graph: Arc<validate::Graph>,
    assets: Arc<sources::SourceAssets>,
}
impl Shape {
    pub fn new(description: ShapeDescription) -> Result<Self> {
        let graph = validate::validate(&description)?;
        Ok(Self {
            description: Arc::new(description),
            graph: Arc::new(graph),
            assets: Arc::new(sources::SourceAssets::default()),
        })
    }
    pub fn new_with_assets(
        description: ShapeDescription,
        assets: &sources::SourceAssets,
    ) -> Result<Self> {
        let graph = validate::validate_with_assets(&description, assets)?;
        Ok(Self {
            description: Arc::new(description),
            graph: Arc::new(graph),
            assets: Arc::new(assets.clone()),
        })
    }
    pub fn resolved_source(&self, id: &str) -> Option<&Arc<sources::ResolvedSource>> {
        self.graph
            .indices
            .get(id)
            .and_then(|i| self.graph.sources.get(i))
    }
    pub fn description(&self) -> &ShapeDescription {
        &self.description
    }
    pub fn source_assets(&self) -> &sources::SourceAssets {
        &self.assets
    }

    /// Resolve validated source instructions and bounded occurrences. This emits
    /// no tape. Actual VM/register/point-stack limits are checked by `compile`.
    pub fn lower(&self) -> Result<RawChainDelta> {
        Ok(self.lower_with_provenance()?.raw)
    }
    pub fn lower_with_provenance(&self) -> Result<LoweredShape> {
        lower::lower(&self.description, &self.graph)
    }
    pub fn compile(
        &self,
        options: CpuCompileOptions,
        inputs: CpuInputs<'_>,
    ) -> Result<CompiledCpuChain> {
        let lowered = self.lower_with_provenance()?;
        let prepared = crate::compile::cpu::prepare_chain_with_checked_sources(
            &lowered.raw,
            options,
            &lowered.checked_curves,
            &lowered.checked_profiles,
        )?;
        let mut inputs = inputs;
        if matches!(inputs.curves, crate::cpu::CurveInputs::RawSplines)
            && !prepared.checked_curves().is_empty()
        {
            inputs.curves = crate::cpu::CurveInputs::Overrides(prepared.canonical_curve_rows());
        }
        for (hash, samples) in &lowered.required_grids {
            inputs.mesh_grids.entry(*hash).or_insert(samples);
        }
        Ok(prepared.compile(inputs)?)
    }
}
