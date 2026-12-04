//! Headless SceneIR-to-CPU compilation shared by Rust applications and bindings.
//!
//! Python and Blender are not dependencies. Curve overrides and mesh-grid
//! samples are ordinary Rust data. Compilation preserves the existing scene
//! compiler, exact/bounded VM distinction, spatial frames and curve packers.

mod convert;
mod error;
mod mesh_grid_share;
mod profile_tape;

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use crate::ir::{ChainIR, ObjectId, RawChainDelta, SceneDelta, ScopeEntry};
use eas3l_sdf::evaluator::SDFEvaluator;

pub use convert::{validate_compiled_tape, validate_compiled_tape_with_profile_owners};
pub use error::{CpuCompileError, CpuErrorKind};

/// Options applied before compiling the selected chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuCompileOptions {
    /// Remove ARRAY modifiers without reordering the remaining modifier stacks.
    pub strip_arrays: bool,
    /// Compile what the renderer draws. Where an Array's copies are what the
    /// complete field cannot hold, take the point fold the renderer takes for
    /// the same chain, which has its surface but not its distances away from
    /// it. Off, such a chain is refused for capacity: the exact field or none.
    pub match_render: bool,
}

/// Source of the CPU evaluator's per-primitive curve rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum CurveInputs {
    /// Consume complete rows admitted from the selected raw chain's splines.
    #[default]
    RawSplines,
    /// Aligned with primitive order. None/absent entries do not fall back to
    /// raw splines; an explicitly empty list suppresses fallback everywhere.
    Overrides(Vec<Option<Vec<[f64; 4]>>>),
}

/// Explicit, host-independent payloads used to finish CPU compilation.
#[derive(Default)]
pub struct CpuInputs<'a> {
    pub curves: CurveInputs,
    /// Flat samples keyed by the wire grid hash. Dimensions, origin and
    /// spacing come from the selected chain, not from this payload map.
    pub mesh_grids: HashMap<u64, &'a [f32]>,
}

/// One required out-of-band mesh grid, validated during preparation.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshGridRequest {
    pub prim_index: usize,
    pub hash: u64,
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub spacing: f32,
    pub expected_len: usize,
}

/// A CPU field and its colour/Mix context, cheaply shared by callers.
///
/// Dereferencing exposes the core evaluator's exact and bounded query methods.
/// Use `core()` when an existing mesher needs an `Arc<SDFEvaluator>`.
#[derive(Clone)]
pub struct CpuEvaluator {
    inner: Arc<SDFEvaluator>,
    mix: Option<convert::MixEvaluation>,
}

impl CpuEvaluator {
    /// Wrap a directly constructed core evaluator with no scene Mix overlay.
    #[must_use]
    pub fn new(inner: SDFEvaluator) -> Self {
        Self {
            inner: Arc::new(inner),
            mix: None,
        }
    }

    #[must_use]
    pub fn core(&self) -> &Arc<SDFEvaluator> {
        &self.inner
    }

    /// Evaluate material colours and the compiled scene's Mix overlay.
    /// Points are in world space, including for LOCAL-authority chains.
    pub fn evaluate_colors(
        &self,
        points: &[[f64; 3]],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> Vec<[f32; 4]> {
        let mut rgba = self.inner.evaluate_colors(points, prim_colors, prim_blends);
        if let Some(mix) = &self.mix {
            mix.apply(&mut rgba, points);
        }
        rgba
    }

    /// Checked color query retaining the same post-walk scene Mix overlay.
    pub fn try_evaluate_colors(
        &self,
        points: &[[f64; 3]],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> Result<Vec<[f32; 4]>, eas3l_sdf::evaluator::TapeError> {
        let mut rgba = self
            .inner
            .try_evaluate_colors(points, prim_colors, prim_blends)?;
        if let Some(mix) = &self.mix {
            mix.apply(&mut rgba, points);
        }
        if self.inner.has_checked_tape_ops() && rgba.iter().flatten().any(|v| !v.is_finite()) {
            return Err(eas3l_sdf::evaluator::TapeError {
                kind: eas3l_sdf::evaluator::TapeErrorKind::Numeric,
                instruction: None,
                message: "color/Mix result is not representable".into(),
            });
        }
        Ok(rgba)
    }
}

impl Deref for CpuEvaluator {
    type Target = SDFEvaluator;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// The selected output's compiled CPU field and ordinary scene metadata.
pub struct CompiledCpuChain {
    pub base: ObjectId,
    pub evaluator: CpuEvaluator,
    /// Finite surface support, absent only for a certified known-empty field.
    pub bounds: Option<[[f64; 3]; 2]>,
    /// World-space scopes from this build. With strip_arrays=true these are
    /// the stripped build's scopes; LOCAL evaluation keeps its own scopes.
    pub world_scopes: Vec<ScopeEntry>,
}

/// A compiled scene awaiting host-extracted payloads.
///
/// This two-phase API lets Python borrow NumPy arrays only after Rust has
/// selected/compiled the output and identified its payload requirements.
pub struct PreparedCpuChain {
    chain: ChainIR,
    grid_requests: Vec<MeshGridRequest>,
    checked_curves: crate::curve::CheckedCurveTable,
}

impl PreparedCpuChain {
    /// Admitted scene metadata, before host payload binding. The borrowed IR
    /// retains exact profile inverses and typed empty output; transport hints
    /// are not substitutes for this source state.
    #[must_use]
    pub fn chain_ir(&self) -> &ChainIR {
        &self.chain
    }

    #[must_use]
    pub fn primitive_count(&self) -> usize {
        self.chain.prims.len()
    }

    #[must_use]
    pub fn mesh_grid_requests(&self) -> &[MeshGridRequest] {
        &self.grid_requests
    }

    /// Immutable admitted payloads, aligned with primitive occurrence order.
    /// Analytic-only chains return an empty slice and retain no sidecar.
    #[must_use]
    pub fn checked_curves(&self) -> crate::curve::CheckedCurveInputs<'_> {
        &self.checked_curves
    }

    /// Complete semantic profile plans, aligned with source primitive order.
    pub fn checked_profiles(&self) -> crate::profile::CheckedProfileInputs<'_> {
        &self.chain.profile_plans
    }

    /// Owned CPU row buffers from the admitted data, without fitting/packing.
    /// Screw retains its f64 descriptor; other families widen the GPU rows.
    #[must_use]
    pub fn canonical_curve_rows(&self) -> Vec<Option<Vec<[f64; 4]>>> {
        canonical_curve_rows(&self.checked_curves)
    }

    pub fn compile(self, inputs: CpuInputs<'_>) -> Result<CompiledCpuChain, CpuCompileError> {
        convert::compile(
            &self.chain,
            &self.grid_requests,
            inputs,
            &self.checked_curves,
        )
    }
}

pub(super) fn canonical_curve_rows(
    checked: crate::curve::CheckedCurveInputs<'_>,
) -> Vec<Option<Vec<[f64; 4]>>> {
    checked
        .iter()
        .map(|payload| {
            payload.as_ref().map(|payload| {
                payload.screw_cpu_rows().map_or_else(
                    || {
                        payload
                            .gpu_rows()
                            .iter()
                            .map(|row| row.map(f64::from))
                            .collect()
                    },
                    |rows| rows.to_vec(),
                )
            })
        })
        .collect()
}

/// Prepare a single ordinary Rust chain, without decoding a wire envelope.
pub fn prepare_chain(
    raw: &RawChainDelta,
    options: CpuCompileOptions,
) -> Result<PreparedCpuChain, CpuCompileError> {
    prepare_chain_with_checked_curves(raw, options, &[])
}

/// Prepare using complete intrinsic source rows admitted before curve packing.
/// Explicit CPU `CurveInputs::Overrides` remain a separate finishing contract.
pub fn prepare_chain_with_checked_curves(
    raw: &RawChainDelta,
    options: CpuCompileOptions,
    curves: crate::curve::CheckedCurveInputs<'_>,
) -> Result<PreparedCpuChain, CpuCompileError> {
    prepare_chain_with_checked_sources(raw, options, curves, &[])
}

/// Admit immutable source-owned profiles and curves before compiling. Cache
/// equality includes the full program and lift, never caller-provided bounds.
/// Finite-scene owner metadata retains its f32 range limits even when a valid
/// empty owner is later eliminated; this does not invalidate its f64 program.
pub fn prepare_chain_with_checked_sources(
    raw: &RawChainDelta,
    options: CpuCompileOptions,
    curves: crate::curve::CheckedCurveInputs<'_>,
    profiles: crate::profile::CheckedProfileInputs<'_>,
) -> Result<PreparedCpuChain, CpuCompileError> {
    let (chain, checked_curves) = if options.strip_arrays {
        let mut stripped = raw.clone();
        stripped
            .modifiers
            .retain(|modifier| modifier.modifier_type != eas3l_schema::modifiers::MOD_ARRAY as i32);
        let (modifiers, ranges) =
            crate::compile::modifier_ranges(&stripped.modifiers, stripped.prims.len());
        stripped.modifiers = modifiers;
        stripped.modifier_ranges = ranges;
        build_chain_caught(&stripped, curves, profiles, options.match_render)?
    } else {
        build_chain_caught(raw, curves, profiles, options.match_render)?
    };
    if let Some(error) = &chain.profile_error {
        return Err(CpuCompileError::ProfileSource(error.clone()));
    }
    if chain.truncated {
        return Err(CpuCompileError::Truncated(raw.base));
    }
    if let Some(violation) = chain.cap_violation() {
        if chain.curve_error.is_some()
            || chain.bounds.quality == crate::bounds::BoundQuality::Invalid
        {
            return Err(CpuCompileError::UnsupportedGeometry(violation));
        }
        return Err(CpuCompileError::Capacity(violation));
    }

    let mut grid_requests = Vec::new();
    for (prim_index, prim) in chain.prims.iter().enumerate() {
        if prim.prim_type != eas3l_schema::primitives::PRIM_MESH {
            continue;
        }
        let grid = &prim.grid;
        if grid.hash == 0 || grid.dims.contains(&0) {
            return Err(CpuCompileError::InvalidGridMetadata { prim_index });
        }
        let expected_len = grid
            .dims
            .iter()
            .try_fold(1usize, |length, &dimension| {
                length.checked_mul(dimension as usize)
            })
            .ok_or(CpuCompileError::GridDimensionsOverflow { prim_index })?;
        grid_requests.push(MeshGridRequest {
            prim_index,
            hash: grid.hash,
            dims: grid.dims,
            origin: grid.origin,
            spacing: grid.spacing,
            expected_len,
        });
    }
    Ok(PreparedCpuChain {
        chain,
        grid_requests,
        checked_curves,
    })
}

/// Select once using the scene compiler's last-wins rule. The same raw source
/// supplies compilation, array stripping and curve fallback.
pub fn prepare_scene_delta(
    delta: &SceneDelta,
    base: Option<ObjectId>,
    options: CpuCompileOptions,
) -> Result<PreparedCpuChain, CpuCompileError> {
    let target = match base {
        Some(base) => base,
        None => delta
            .dirty
            .first()
            .map(|chain| chain.base)
            .ok_or(CpuCompileError::EmptyDelta)?,
    };
    let raw = delta
        .dirty
        .iter()
        .rev()
        .find(|chain| chain.base == target)
        .ok_or(CpuCompileError::MissingChain(target))?;
    prepare_chain(raw, options)
}

pub fn compile_chain(
    raw: &RawChainDelta,
    options: CpuCompileOptions,
    inputs: CpuInputs<'_>,
) -> Result<CompiledCpuChain, CpuCompileError> {
    prepare_chain(raw, options)?.compile(inputs)
}

pub fn compile_scene_delta(
    delta: &SceneDelta,
    base: Option<ObjectId>,
    options: CpuCompileOptions,
    inputs: CpuInputs<'_>,
) -> Result<CompiledCpuChain, CpuCompileError> {
    prepare_scene_delta(delta, base, options)?.compile(inputs)
}

fn build_chain_caught(
    raw: &RawChainDelta,
    curves: crate::curve::CheckedCurveInputs<'_>,
    profiles: crate::profile::CheckedProfileInputs<'_>,
    match_render: bool,
) -> Result<(ChainIR, crate::curve::CheckedCurveTable), CpuCompileError> {
    // The compiler is pure over its borrowed input. No shared state can be
    // left half-mutated, and no application-wide panic hook is installed here.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::scene_build::build_chain_and_checked_sources_lowered(
            raw,
            curves,
            profiles,
            match_render,
        )
    }))
    .map_err(|payload| {
        let message = if let Some(message) = payload.downcast_ref::<&'static str>() {
            (*message).to_owned()
        } else if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else {
            "panic payload of unknown type — run with RUST_BACKTRACE=1 for native stack".to_owned()
        };
        CpuCompileError::BuildPanic(message)
    })?
    .map_err(|error| match error {
        crate::curve::CurveCheckError::Capacity(message) => CpuCompileError::Capacity(message),
        error => CpuCompileError::UnsupportedGeometry(error.to_string()),
    })
}
