//! The primitive-patch result and error types and the prepared-patch
//! container the two commit paths consume.

use crate::{bounds, local};

use crate::ir::{ObjectId, PrimIR, SceneIR};
use std::collections::HashMap;

/// One primitive value patch accepted and committed to the resident IR.
/// Renderer-side callers use `chain_slot` + `prim_index` to scatter-write the
/// corresponding fixed-stride GPU entries without repacking the chain.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AppliedPrimPatch {
    pub base: ObjectId,
    pub chain_slot: usize,
    pub prim_index: usize,
}

pub(super) enum PreparedPrimGeometry {
    /// Root and standalone patches can change the output enclosure, so they
    /// retain the complete exact bounds/shadow rebuild.
    Full {
        prims: Vec<PrimIR>,
        bounds: bounds::ChainBounds,
        active_bbox: bounds::Aabb32,
        local_shadow: Option<local::LocalShadow>,
    },
    /// In a strict flat hard-Difference chain, non-base leaves cannot enlarge
    /// the output. Only their primitive, per-eval influence, fallback union,
    /// and LOCAL presentation aggregate change.
    SparseDifferenceLeaves {
        updates: Vec<local::SparseLeafUpdate>,
        geometry: local::SparseLeafGeometry,
    },
}

pub(super) struct PreparedPrimChain {
    pub(super) slot: usize,
    pub(super) geometry: PreparedPrimGeometry,
}

/// An opaque primitive-patch candidate whose complete validation and derived
/// bounds work has finished, but which has not changed the resident
/// [`SceneIR`]. This lets a renderer validate the other section of a mixed
/// ESDL21 primitive + world-transform transaction before publishing either
/// section.
///
/// [`commit_prepared_prim_patches`] is infallible. The caller must keep the
/// source `SceneIR` unchanged between prepare and commit.
#[must_use = "a prepared primitive patch transaction must be committed or discarded"]
pub struct PreparedPrimPatches {
    pub(super) applied: Vec<AppliedPrimPatch>,
    pub(super) chains: Vec<PreparedPrimChain>,
    pub(super) chain_by_slot: HashMap<usize, usize>,
}

impl PreparedPrimPatches {
    /// Validated primitive records in input order.
    #[must_use]
    pub fn applied(&self) -> &[AppliedPrimPatch] {
        &self.applied
    }

    /// Whether the transaction contains no primitive records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.applied.is_empty()
    }

    /// Conservative LOCAL presentation envelope for the candidate at `slot`.
    /// Sparse hard-Difference leaves derive this from their resident segment
    /// tree; root/standalone candidates use their completely rebuilt shadow.
    /// Untouched slots return the resident shadow's existing certificate.
    #[must_use]
    pub fn candidate_local_presentation_bounds(
        &self,
        ir: &SceneIR,
        slot: usize,
    ) -> Option<bounds::Aabb32> {
        if let Some(&prepared_index) = self.chain_by_slot.get(&slot) {
            return match &self.chains[prepared_index].geometry {
                PreparedPrimGeometry::Full { local_shadow, .. } => local_shadow
                    .as_ref()
                    .and_then(local::LocalShadow::built)
                    .map(|local| local.presentation_bounds),
                PreparedPrimGeometry::SparseDifferenceLeaves { geometry, .. } => {
                    Some(geometry.presentation_bounds)
                }
            };
        }
        ir.chains
            .get(slot)?
            .local_shadow
            .as_ref()
            .and_then(local::LocalShadow::built)
            .map(|local| local.presentation_bounds)
    }
}

/// A primitive patch failed one of the fail-closed residency/topology/lane
/// checks. Patch application is atomic: every error leaves the complete
/// [`SceneIR`] (including `epoch`) unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrimPatchError {
    /// Primitive patches remain exclusive with full-chain mutation sections.
    /// A v12 WORLD-transform section is allowed to coexist.
    EnvelopeNotPatchOnly,
    InvalidFlags {
        base: ObjectId,
        prim_index: u32,
        flags: u32,
    },
    DuplicatePatch {
        base: ObjectId,
        prim_index: u32,
    },
    MissingChain {
        base: ObjectId,
    },
    StalePrimitiveCount {
        base: ObjectId,
        expected: u32,
        resident: usize,
    },
    PrimitiveIndexOutOfRange {
        base: ObjectId,
        prim_index: u32,
        resident: usize,
    },
    BasePrimitive {
        base: ObjectId,
        prim_index: u32,
    },
    UnsupportedTopology {
        base: ObjectId,
    },
    StaleObject {
        base: ObjectId,
        prim_index: u32,
        expected: ObjectId,
        resident: ObjectId,
    },
    PayloadObjectMismatch {
        base: ObjectId,
        prim_index: u32,
        expected: ObjectId,
        payload: ObjectId,
    },
    PrimitiveTypeChanged {
        base: ObjectId,
        prim_index: u32,
        resident: u32,
        payload: u32,
    },
    UnsupportedPrimitiveType {
        base: ObjectId,
        prim_index: u32,
        prim_type: u32,
    },
    MaterialChanged {
        base: ObjectId,
        prim_index: u32,
    },
    CurvePayloadChanged {
        base: ObjectId,
        prim_index: u32,
    },
    MeshGridChanged {
        base: ObjectId,
        prim_index: u32,
    },
    ShapeFlagMissing {
        base: ObjectId,
        prim_index: u32,
    },
    TransformFlagMissing {
        base: ObjectId,
        prim_index: u32,
    },
    BoundsNotExact {
        base: ObjectId,
        reason: &'static str,
    },
}

impl std::fmt::Display for PrimPatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EnvelopeNotPatchOnly => write!(
                f,
                "primitive patches cannot be mixed with full resync, removals, or chain upserts"
            ),
            Self::InvalidFlags {
                base,
                prim_index,
                flags,
            } => write!(
                f,
                "primitive patch {}/{prim_index} has invalid flags {flags:#x}",
                base.0
            ),
            Self::DuplicatePatch { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} occurs more than once",
                base.0
            ),
            Self::MissingChain { base } => {
                write!(f, "primitive patch base {} is not resident", base.0)
            }
            Self::StalePrimitiveCount {
                base,
                expected,
                resident,
            } => write!(
                f,
                "primitive patch base {} expected {expected} primitives but resident chain has {resident}",
                base.0
            ),
            Self::PrimitiveIndexOutOfRange {
                base,
                prim_index,
                resident,
            } => write!(
                f,
                "primitive patch {}/{prim_index} is outside resident primitive count {resident}",
                base.0
            ),
            Self::BasePrimitive { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} targets the chain minuend/base primitive",
                base.0
            ),
            Self::UnsupportedTopology { base } => write!(
                f,
                "primitive patch base {} is not a strict hard-Difference leaf chain",
                base.0
            ),
            Self::StaleObject {
                base,
                prim_index,
                expected,
                resident,
            } => write!(
                f,
                "primitive patch {}/{prim_index} expected object {} but resident slot contains {}",
                base.0, expected.0, resident.0
            ),
            Self::PayloadObjectMismatch {
                base,
                prim_index,
                expected,
                payload,
            } => write!(
                f,
                "primitive patch {}/{prim_index} payload object {} does not match expected object {}",
                base.0, payload.0, expected.0
            ),
            Self::PrimitiveTypeChanged {
                base,
                prim_index,
                resident,
                payload,
            } => write!(
                f,
                "primitive patch {}/{prim_index} changes primitive type {resident} to {payload}",
                base.0
            ),
            Self::UnsupportedPrimitiveType {
                base,
                prim_index,
                prim_type,
            } => write!(
                f,
                "primitive patch {}/{prim_index} uses non-analytic primitive type {prim_type}",
                base.0
            ),
            Self::MaterialChanged { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} changes material lanes",
                base.0
            ),
            Self::CurvePayloadChanged { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} changes curve payload lanes",
                base.0
            ),
            Self::MeshGridChanged { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} changes mesh-grid metadata",
                base.0
            ),
            Self::ShapeFlagMissing { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} changes shape lanes without PRIM_PATCH_SHAPE",
                base.0
            ),
            Self::TransformFlagMissing { base, prim_index } => write!(
                f,
                "primitive patch {}/{prim_index} changes transform lanes without PRIM_PATCH_TRANSFORM",
                base.0
            ),
            Self::BoundsNotExact { base, reason } => write!(
                f,
                "primitive patch base {} could not re-establish exact bounds: {reason}",
                base.0
            ),
        }
    }
}

impl std::error::Error for PrimPatchError {}
