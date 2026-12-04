//! LOCAL shadow IR and its atomic activation seam.
//!
//! A newly built [`crate::ir::ChainIR`] starts with world-space active fields and
//! a LOCAL shadow beside them. [`activate_local_geometry`] promotes
//! that complete shadow in one all-or-nothing operation. One proper-rigid
//! [`RootFrame`] presents the chain in world; authored scale, shear and
//! reflection remain in each member-local matrix.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;

use nalgebra::Matrix4;

use crate::bounds::{Aabb32, BoundQuality, ChainBounds};
use crate::frame::{FrameError, RootFrame};
use crate::ir::{ChainIR, MixField, ObjectId, PrimIR, RawChainDelta, ScopeEntry, ScopeKind};
use crate::layout::{InstructionEntry, PrimMirrorEntry};

#[cfg(test)]
#[path = "local/field_frame_tests.rs"]
mod field_frame_tests;

/// The coordinate-bearing part of one member in LOCAL space.
/// Shape, curve, grid and material lanes remain shared with the same-index live
/// [`PrimIR`] while this shadow is inert.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPrimSpatial {
    pub obj: ObjectId,
    /// LOCAL query -> bbox-centred member SDF coordinates.
    pub local_to_member: [f32; 16],
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    /// The active evaluator's world-distance scale, retained byte-for-byte.
    pub world_min_scale: f32,
    /// The active evaluator's world-distance fidelity, retained byte-for-byte.
    pub world_dist_fidelity: f32,
}

/// Coordinate-bearing part of an external Mix field in LOCAL space.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalMixSpatial {
    /// LOCAL query -> external field coordinates.
    pub local_to_mix_field: [f32; 16],
}

/// LOCAL spatial representation shadow-built beside a chain.
#[derive(Clone, Debug)]
pub struct LocalChainIR {
    pub root: RootFrame,
    pub prims: Vec<LocalPrimSpatial>,
    /// Semantic profile inverses after the same proper-rigid root change.
    /// Empty for ordinary chains; aligned with source indices otherwise.
    pub profile_owner_inverses: Vec<Option<[f64; 16]>>,
    /// Same slot order and scalar/flag lanes as the live table; geometry lanes
    /// are LOCAL.
    pub mirror_slots: Vec<PrimMirrorEntry>,
    /// Same slot order as `mirror_slots`, with LOCAL geometry.
    pub scopes: Vec<ScopeEntry>,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub bounds: ChainBounds,
    /// Conservative union of every local spatial AABB that must remain
    /// renderer-representable after WORLD presentation. Geometry builds this
    /// certificate once; a pure world move validates one box in O(1).
    pub presentation_bounds: Aabb32,
    pub mix: Option<LocalMixSpatial>,
    /// Exact aggregate used by the strict hard-Difference leaf patch lane.
    /// It is built once with the LOCAL shadow and updated in O(k log n) for a
    /// k-leaf transaction, avoiding a clone/walk of every primitive on each
    /// drag sample.  The field is private to the scene crate because it is a
    /// derived cache, never serialized scene authority.
    pub(crate) patch_bounds_cache: LocalPatchBoundsCache,
    /// True after this shadow has been atomically promoted into the active
    /// `ChainIR` lanes.  Sparse patches may update both copies in place only
    /// in that state; an inert WORLD-side shadow continues to fail closed to
    /// the complete refresh path.
    pub(crate) active: bool,
}

impl PartialEq for LocalChainIR {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root
            && self.prims == other.prims
            && self.profile_owner_inverses == other.profile_owner_inverses
            && self.mirror_slots == other.mirror_slots
            && self.scopes == other.scopes
            && self.bbox_min == other.bbox_min
            && self.bbox_max == other.bbox_max
            && self.bounds == other.bounds
            && self.presentation_bounds == other.presentation_bounds
            && self.mix == other.mix
            && self.patch_bounds_cache == other.patch_bounds_cache
        // `active` is a private lifecycle latch for choosing the sparse
        // update implementation. Activation has always preserved the public
        // LOCAL shadow value, so this cache-only bit is intentionally not
        // part of semantic equality.
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
struct PatchAggregate {
    bbox: Option<Aabb32>,
    min_fidelity: f32,
}

impl PatchAggregate {
    fn from_prim(prim: &PrimIR) -> Option<Self> {
        let bbox = Aabb32 {
            min: prim.bbox_min,
            max: prim.bbox_max,
        };
        (bbox.is_valid() && prim.dist_fidelity.is_finite()).then_some(Self {
            bbox: Some(bbox),
            min_fidelity: prim.dist_fidelity,
        })
    }

    fn empty() -> Self {
        Self {
            bbox: None,
            min_fidelity: f32::INFINITY,
        }
    }

    fn combine(self, other: Self) -> Self {
        let bbox = match (self.bbox, other.bbox) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Self {
            bbox,
            min_fidelity: self.min_fidelity.min(other.min_fidelity),
        }
    }
}

/// Segment-tree aggregate over the LOCAL primitive boxes and fidelities.
/// Preparation computes an overlay root without mutating this cache; commit
/// applies the same leaves only after the complete transaction validates.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LocalPatchBoundsCache {
    leaf_count: usize,
    leaf_base: usize,
    nodes: Vec<PatchAggregate>,
}

impl LocalPatchBoundsCache {
    fn build(prims: &[PrimIR]) -> Self {
        let leaf_base = prims.len().max(1).next_power_of_two();
        let mut nodes = vec![PatchAggregate::empty(); leaf_base * 2];
        for (index, prim) in prims.iter().enumerate() {
            nodes[leaf_base + index] =
                PatchAggregate::from_prim(prim).unwrap_or_else(PatchAggregate::empty);
        }
        for node in (1..leaf_base).rev() {
            nodes[node] = nodes[node * 2].combine(nodes[node * 2 + 1]);
        }
        Self {
            leaf_count: prims.len(),
            leaf_base,
            nodes,
        }
    }

    fn root_after_updates(&self, updates: &[(usize, PrimIR)]) -> Option<PatchAggregate> {
        if updates.is_empty() {
            return self.nodes.get(1).copied();
        }
        if let [(index, prim)] = updates {
            if *index >= self.leaf_count {
                return None;
            }
            let mut node = self.leaf_base + *index;
            let mut aggregate = PatchAggregate::from_prim(prim)?;
            while node > 1 {
                aggregate = if node.is_multiple_of(2) {
                    aggregate.combine(self.nodes[node + 1])
                } else {
                    self.nodes[node - 1].combine(aggregate)
                };
                node /= 2;
            }
            return Some(aggregate);
        }
        // Modal edits normally touch one member per owner (the allocation-free
        // arm above). A real multi-member transaction retains only its
        // k*log(n) ancestor overlay instead of cloning the n-node tree.
        let mut overlay =
            HashMap::<usize, PatchAggregate>::with_capacity(updates.len() * (usize::BITS as usize));
        let mut frontier = HashSet::<usize>::with_capacity(updates.len());
        for (index, prim) in updates {
            if *index >= self.leaf_count {
                return None;
            }
            let aggregate = PatchAggregate::from_prim(prim)?;
            let leaf = self.leaf_base + *index;
            if overlay.insert(leaf, aggregate).is_some() {
                return None;
            }
            if leaf > 1 {
                frontier.insert(leaf / 2);
            }
        }
        while !frontier.is_empty() {
            let mut parents = HashSet::with_capacity(frontier.len());
            for node in frontier.drain() {
                let left = overlay
                    .get(&(node * 2))
                    .copied()
                    .unwrap_or(self.nodes[node * 2]);
                let right = overlay
                    .get(&(node * 2 + 1))
                    .copied()
                    .unwrap_or(self.nodes[node * 2 + 1]);
                overlay.insert(node, left.combine(right));
                if node > 1 {
                    parents.insert(node / 2);
                }
            }
            frontier = parents;
        }
        overlay
            .get(&1)
            .copied()
            .or_else(|| self.nodes.get(1).copied())
    }

    fn apply_updates(&mut self, updates: &[SparseLeafUpdate]) {
        if let [update] = updates {
            let mut node = self.leaf_base + update.prim_index;
            self.nodes[node] = PatchAggregate::from_prim(&update.prim)
                .expect("prepared sparse primitive retained finite bounds");
            while node > 1 {
                node /= 2;
                self.nodes[node] = self.nodes[node * 2].combine(self.nodes[node * 2 + 1]);
            }
            return;
        }
        let mut frontier = HashSet::<usize>::with_capacity(updates.len());
        for update in updates {
            let leaf = self.leaf_base + update.prim_index;
            self.nodes[leaf] = PatchAggregate::from_prim(&update.prim)
                .expect("prepared sparse primitive retained finite bounds");
            if leaf > 1 {
                frontier.insert(leaf / 2);
            }
        }
        while !frontier.is_empty() {
            let mut parents = HashSet::with_capacity(frontier.len());
            for node in frontier.drain() {
                self.nodes[node] = self.nodes[node * 2].combine(self.nodes[node * 2 + 1]);
                if node > 1 {
                    parents.insert(node / 2);
                }
            }
            frontier = parents;
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct SparseLeafGeometry {
    pub fallback_output: Aabb32,
    pub min_fidelity: f32,
    pub presentation_bounds: Aabb32,
}

#[derive(Clone, Debug)]
pub(crate) struct SparseLeafUpdate {
    pub prim_index: usize,
    pub prim: PrimIR,
    pub eval_instr: usize,
}

/// A shadow build is diagnostic and must never make the live chain fail.
#[derive(Clone, Debug, PartialEq)]
pub enum LocalShadow {
    Built(Box<LocalChainIR>),
    Unavailable(LocalBuildError),
}

impl LocalShadow {
    pub fn built(&self) -> Option<&LocalChainIR> {
        match self {
            Self::Built(local) => Some(local),
            Self::Unavailable(_) => None,
        }
    }
}

/// Why only the inert local shadow could not be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalBuildError {
    MissingMainObject,
    DuplicateMainObject,
    PrimitiveCountMismatch,
    SlotScopeCountMismatch,
    Frame(FrameError),
    F32OutOfRange,
    InvalidPresentationBounds,
}

/// Why a LOCAL shadow could not replace the active spatial lanes.
///
/// Every variant is detected before [`activate_local_geometry`] mutates the
/// chain. A shadow-build failure is preserved as its original diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalActivationError {
    MissingShadow,
    ShadowUnavailable(LocalBuildError),
    InvalidRoot(FrameError),
    PrimitiveCountMismatch,
    PrimitiveObjectMismatch,
    SlotScopeCountMismatch,
    BoundPrimitiveCountMismatch,
    BoundInstructionCountMismatch,
    PresentationBoundsMismatch,
    MixPresenceMismatch,
}

impl fmt::Display for LocalActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingShadow => f.write_str("chain has no LOCAL shadow"),
            Self::ShadowUnavailable(error) => {
                write!(f, "LOCAL shadow is unavailable: {error:?}")
            }
            Self::InvalidRoot(error) => write!(f, "LOCAL root is invalid: {error}"),
            Self::PrimitiveCountMismatch => {
                f.write_str("LOCAL primitive count does not match the active chain")
            }
            Self::PrimitiveObjectMismatch => {
                f.write_str("LOCAL primitive object order does not match the active chain")
            }
            Self::SlotScopeCountMismatch => {
                f.write_str("LOCAL mirror-slot/scope cardinality does not match the active chain")
            }
            Self::BoundPrimitiveCountMismatch => {
                f.write_str("LOCAL per-primitive bounds do not match the active primitive count")
            }
            Self::BoundInstructionCountMismatch => {
                f.write_str("LOCAL per-evaluation bounds do not match the active instruction count")
            }
            Self::PresentationBoundsMismatch => f.write_str(
                "LOCAL presentation-bounds certificate does not match its spatial lanes",
            ),
            Self::MixPresenceMismatch => {
                f.write_str("LOCAL Mix spatial lane does not match the active Mix field")
            }
        }
    }
}

impl Error for LocalActivationError {}

impl From<FrameError> for LocalBuildError {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
    }
}

/// Atomically make a built LOCAL shadow authoritative for every
/// active spatial lane and return its presentation root.
///
/// Validation covers the whole same-index contract before any active field is
/// touched. All owned replacements are then cloned before the infallible
/// commit, so every returned error leaves `chain` unchanged. The shadow is
/// retained for renderer sidecar preparation and diagnostics.
///
/// Calling this function again after a successful activation is supported: if
/// every target lane already equals the shadow, it returns the same root
/// without allocating or mutating the chain.
pub fn activate_local_geometry(chain: &mut ChainIR) -> Result<RootFrame, LocalActivationError> {
    let local = match chain.local_shadow.as_ref() {
        Some(LocalShadow::Built(local)) => local.as_ref(),
        Some(LocalShadow::Unavailable(error)) => {
            return Err(LocalActivationError::ShadowUnavailable(*error));
        }
        None => return Err(LocalActivationError::MissingShadow),
    };

    validate_activation_contract(chain, local)?;
    let root = local.root;
    if active_geometry_matches(chain, local) {
        if let Some(LocalShadow::Built(local)) = chain.local_shadow.as_mut() {
            local.active = true;
        }
        return Ok(root);
    }

    // Finish every allocation and copy while the active representation is
    // still untouched. The assignments below are then an infallible commit.
    let prepared = PreparedLocalGeometry {
        prims: local.prims.clone(),
        mirror_slots: local.mirror_slots.clone(),
        scopes: local.scopes.clone(),
        bbox_min: local.bbox_min,
        bbox_max: local.bbox_max,
        bounds: local.bounds.clone(),
        mix_inverse: local.mix.as_ref().map(|mix| mix.local_to_mix_field),
    };

    for (prim, local_prim) in chain.prims.iter_mut().zip(&prepared.prims) {
        prim.inv_matrix = local_prim.local_to_member;
        prim.bbox_min = local_prim.bbox_min;
        prim.bbox_max = local_prim.bbox_max;
        prim.min_scale = local_prim.world_min_scale;
        prim.dist_fidelity = local_prim.world_dist_fidelity;
    }
    chain.mirror_slots = prepared.mirror_slots;
    chain.scopes = prepared.scopes;
    chain.bbox_min = prepared.bbox_min;
    chain.bbox_max = prepared.bbox_max;
    chain.bounds = prepared.bounds;
    match (chain.mix.as_mut(), prepared.mix_inverse) {
        (Some(mix), Some(inverse)) => mix.inv_matrix = inverse,
        (None, None) => {}
        _ => unreachable!("Mix presence was validated before activation"),
    }
    if let Some(LocalShadow::Built(local)) = chain.local_shadow.as_mut() {
        local.active = true;
    }

    Ok(root)
}

struct PreparedLocalGeometry {
    prims: Vec<LocalPrimSpatial>,
    mirror_slots: Vec<PrimMirrorEntry>,
    scopes: Vec<ScopeEntry>,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    bounds: ChainBounds,
    mix_inverse: Option<[f32; 16]>,
}

fn validate_activation_contract(
    chain: &ChainIR,
    local: &LocalChainIR,
) -> Result<(), LocalActivationError> {
    if local.prims.len() != chain.prims.len() {
        return Err(LocalActivationError::PrimitiveCountMismatch);
    }
    if !local
        .prims
        .iter()
        .zip(&chain.prims)
        .all(|(local_prim, active_prim)| local_prim.obj == active_prim.obj)
    {
        return Err(LocalActivationError::PrimitiveObjectMismatch);
    }
    let slot_scope_count = chain.mirror_slots.len();
    if chain.scopes.len() != slot_scope_count
        || local.mirror_slots.len() != slot_scope_count
        || local.scopes.len() != slot_scope_count
    {
        return Err(LocalActivationError::SlotScopeCountMismatch);
    }
    if local.bounds.per_prim_influence.len() != chain.prims.len() {
        return Err(LocalActivationError::BoundPrimitiveCountMismatch);
    }
    if local.bounds.per_eval_influence.len() != chain.instructions.len() {
        return Err(LocalActivationError::BoundInstructionCountMismatch);
    }
    if derive_presentation_bounds(&local.prims, local.bbox_min, local.bbox_max, &local.bounds)
        != Some(local.presentation_bounds)
    {
        return Err(LocalActivationError::PresentationBoundsMismatch);
    }
    if local.mix.is_some() != chain.mix.is_some() {
        return Err(LocalActivationError::MixPresenceMismatch);
    }

    // A Built shadow normally comes from RootFrame::resolve, but the fields
    // are public and fixtures/decoders can construct one manually. Verify both
    // matrices, their inverse relationship, and renderer-precision narrowing
    // before the root can accompany activated geometry.
    local
        .root
        .derive_local_matrix(&local.root.world_matrix)
        .map_err(LocalActivationError::InvalidRoot)?;
    local
        .root
        .narrow()
        .map_err(LocalActivationError::InvalidRoot)?;
    Ok(())
}

fn active_geometry_matches(chain: &ChainIR, local: &LocalChainIR) -> bool {
    chain
        .prims
        .iter()
        .zip(&local.prims)
        .all(|(prim, local_prim)| {
            prim.inv_matrix == local_prim.local_to_member
                && prim.bbox_min == local_prim.bbox_min
                && prim.bbox_max == local_prim.bbox_max
                && prim.min_scale == local_prim.world_min_scale
                && prim.dist_fidelity == local_prim.world_dist_fidelity
        })
        && chain.mirror_slots == local.mirror_slots
        && chain.scopes == local.scopes
        && chain.bbox_min == local.bbox_min
        && chain.bbox_max == local.bbox_max
        && chain.bounds == local.bounds
        && match (&chain.mix, &local.mix) {
            (Some(mix), Some(local_mix)) => mix.inv_matrix == local_mix.local_to_mix_field,
            (None, None) => true,
            _ => false,
        }
}

/// Rebuild the retained shadow after a topology-preserving patch when the
/// active chain was already LOCAL. A world-active chain's inert
/// shadow cannot be updated from a payload whose coordinate convention is
/// chosen by the caller, so that case deliberately returns `None` and keeps
/// the legacy invalidation behavior.
pub(crate) fn refresh_active_shadow(
    chain: &ChainIR,
    prims: &[PrimIR],
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    bounds: &ChainBounds,
) -> Option<LocalShadow> {
    let Some(LocalShadow::Built(local)) = chain.local_shadow.as_ref() else {
        return None;
    };
    if !active_geometry_matches(chain, local) || local.prims.len() != prims.len() {
        return None;
    }

    // Every spatial lane is rewritten from the patched primitives and every
    // derived field is rebuilt, so only the frame, slot tables and Mix carry
    // over; building the struct outright skips cloning the old bounds, prims
    // and patch cache just to overwrite them.
    let spatial: Vec<LocalPrimSpatial> = prims
        .iter()
        .map(|prim| LocalPrimSpatial {
            obj: prim.obj,
            local_to_member: prim.inv_matrix,
            bbox_min: prim.bbox_min,
            bbox_max: prim.bbox_max,
            world_min_scale: prim.min_scale,
            world_dist_fidelity: prim.dist_fidelity,
        })
        .collect();
    let Some(presentation_bounds) =
        derive_presentation_bounds(&spatial, bbox_min, bbox_max, bounds)
    else {
        return Some(LocalShadow::Unavailable(
            LocalBuildError::InvalidPresentationBounds,
        ));
    };
    Some(LocalShadow::Built(Box::new(LocalChainIR {
        profile_owner_inverses: vec![],
        root: local.root,
        prims: spatial,
        mirror_slots: local.mirror_slots.clone(),
        scopes: local.scopes.clone(),
        bbox_min,
        bbox_max,
        bounds: bounds.clone(),
        presentation_bounds,
        mix: local.mix.clone(),
        patch_bounds_cache: LocalPatchBoundsCache::build(prims),
        active: true,
    })))
}

/// Derive the exact aggregate lanes for a strict hard-Difference transaction
/// that touches only non-base leaves.  The topology proof and leaf→eval map
/// live in `SceneIR`; this helper owns only the LOCAL spatial cache.
pub(crate) fn prepare_sparse_difference_leaves(
    chain: &ChainIR,
    updates: &[(usize, PrimIR)],
) -> Option<SparseLeafGeometry> {
    let LocalShadow::Built(local) = chain.local_shadow.as_ref()? else {
        return None;
    };
    if !local.active
        || local.prims.len() != chain.prims.len()
        || local.bounds.quality != BoundQuality::ExactRules
        || local.patch_bounds_cache.leaf_count != chain.prims.len()
    {
        return None;
    }
    let current_root = local.patch_bounds_cache.nodes.get(1).copied()?;
    // For a flat hard-Difference chain every primitive occurs exactly once,
    // without a scope or blend deficit. Consequently the presentation union
    // is exactly the union of primitive boxes. Refuse sparse preparation if a
    // manually-mutated fixture violates that derived-cache invariant.
    if current_root.bbox != Some(local.presentation_bounds) {
        return None;
    }
    let next = local.patch_bounds_cache.root_after_updates(updates)?;
    let bbox = next.bbox?;
    Some(SparseLeafGeometry {
        fallback_output: bbox,
        min_fidelity: next.min_fidelity,
        presentation_bounds: bbox,
    })
}

/// Commit the LOCAL half of a previously prepared sparse leaf transaction.
/// All indexing and finite-bounds checks happened during preparation.
pub(crate) fn commit_sparse_difference_leaves(
    chain: &mut ChainIR,
    updates: &[SparseLeafUpdate],
    geometry: SparseLeafGeometry,
) {
    let Some(LocalShadow::Built(local)) = chain.local_shadow.as_mut() else {
        unreachable!("prepared sparse leaf patch retained its LOCAL shadow");
    };
    local.patch_bounds_cache.apply_updates(updates);
    for update in updates {
        let spatial = &mut local.prims[update.prim_index];
        spatial.obj = update.prim.obj;
        spatial.local_to_member = update.prim.inv_matrix;
        spatial.bbox_min = update.prim.bbox_min;
        spatial.bbox_max = update.prim.bbox_max;
        spatial.world_min_scale = update.prim.min_scale;
        spatial.world_dist_fidelity = update.prim.dist_fidelity;
        let bbox = Aabb32 {
            min: update.prim.bbox_min,
            max: update.prim.bbox_max,
        };
        local.bounds.per_prim_influence[update.prim_index] = Some(bbox);
        local.bounds.per_eval_influence[update.eval_instr] = Some(bbox);
    }
    local.bounds.fallback_output = geometry.fallback_output;
    local.bounds.stats.min_fidelity = geometry.min_fidelity;
    local.presentation_bounds = geometry.presentation_bounds;
    local.active = true;
}

/// Build the inert LOCAL spatial shadow from the same authoritative
/// raw snapshot and compiler output that produced the active [`crate::ir::ChainIR`].
/// Every error is captured in [`LocalShadow::Unavailable`]; callers must still
/// publish the already-built live chain.
#[must_use]
pub fn build_local_shadow(
    raw: &RawChainDelta,
    live_prims: &[PrimIR],
    live_mirror_slots: &[PrimMirrorEntry],
    live_scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
) -> LocalShadow {
    build_local_shadow_with_profiles(
        raw,
        &raw.prims,
        live_prims,
        live_mirror_slots,
        live_scopes,
        instructions,
        &[],
    )
}

pub(crate) fn build_local_shadow_with_profiles(
    raw: &RawChainDelta,
    source_prims: &[crate::ir::RawPrim],
    live_prims: &[PrimIR],
    live_mirror_slots: &[PrimMirrorEntry],
    live_scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
    profile_inverses: &[Option<[f64; 16]>],
) -> LocalShadow {
    match try_build_local_shadow(
        raw,
        source_prims,
        live_prims,
        live_mirror_slots,
        live_scopes,
        instructions,
        profile_inverses,
    ) {
        Ok(local) => LocalShadow::Built(Box::new(local)),
        Err(error) => LocalShadow::Unavailable(error),
    }
}

fn try_build_local_shadow(
    raw: &RawChainDelta,
    source_prims: &[crate::ir::RawPrim],
    live_prims: &[PrimIR],
    live_mirror_slots: &[PrimMirrorEntry],
    live_scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
    profile_inverses: &[Option<[f64; 16]>],
) -> Result<LocalChainIR, LocalBuildError> {
    if source_prims.len() != live_prims.len() {
        return Err(LocalBuildError::PrimitiveCountMismatch);
    }
    if live_mirror_slots.len() != live_scopes.len() {
        return Err(LocalBuildError::SlotScopeCountMismatch);
    }

    let mut roots = source_prims.iter().filter(|prim| prim.obj == raw.base);
    let source_root = roots.next().ok_or(LocalBuildError::MissingMainObject)?;
    if roots.next().is_some() {
        return Err(LocalBuildError::DuplicateMainObject);
    }
    let (root, _) = RootFrame::resolve(&source_root.world_matrix)?;

    // Reuse the established resolver on matrices whose declared "world" is
    // LOCAL. This keeps member shape copying, curve-plane
    // folding, padding and directed f32 rounding single-sourced.  World-unit
    // distance lanes come from the active primitive exactly (the resolver
    // takes them as given instead of deriving local ones to discard).
    let mut local_resolved = Vec::with_capacity(source_prims.len());
    let mut local_prims = Vec::with_capacity(source_prims.len());
    if !profile_inverses.is_empty() && profile_inverses.len() != source_prims.len() {
        return Err(LocalBuildError::PrimitiveCountMismatch);
    }
    let root_matrix =
        (!profile_inverses.is_empty()).then(|| Matrix4::from_column_slice(&root.world_matrix));
    let mut local_profile_inverses = vec![None; profile_inverses.len()];
    for (index, (raw_prim, live_prim)) in source_prims.iter().zip(live_prims).enumerate() {
        let mut local_raw = raw_prim.clone();
        local_raw.world_matrix = root.derive_local_matrix(&raw_prim.world_matrix)?;
        let resolved = if let Some(world_inverse) =
            profile_inverses.get(index).and_then(Option::as_ref)
        {
            // Exact same center and inverse: WORLD member inverse × proper
            // rigid LOCAL-to-WORLD, with no f32 pose reconstruction.
            let inverse = Matrix4::from_column_slice(world_inverse) * root_matrix.as_ref().unwrap();
            if inverse.iter().any(|v| !v.is_finite()) {
                return Err(LocalBuildError::F32OutOfRange);
            }
            let inverse = std::array::from_fn(|i| inverse.as_slice()[i]);
            local_profile_inverses[index] = Some(inverse);
            crate::profile::resolve_owner(
                &local_raw,
                &inverse,
                Some((live_prim.min_scale, live_prim.dist_fidelity)),
            )
            .map_err(|_| LocalBuildError::F32OutOfRange)?
        } else {
            crate::transform::resolve_prim_with_distance(
                &local_raw,
                live_prim.min_scale,
                live_prim.dist_fidelity,
            )
        };
        local_prims.push(LocalPrimSpatial {
            obj: resolved.obj,
            local_to_member: resolved.inv_matrix,
            bbox_min: resolved.bbox_min,
            bbox_max: resolved.bbox_max,
            world_min_scale: live_prim.min_scale,
            world_dist_fidelity: live_prim.dist_fidelity,
        });
        local_resolved.push(resolved);
    }

    let mut mirror_slots = Vec::with_capacity(live_mirror_slots.len());
    let mut scopes = Vec::with_capacity(live_scopes.len());
    for (entry, scope) in live_mirror_slots.iter().zip(live_scopes) {
        mirror_slots.push(localize_slot(root, scope.kind, *entry)?);
        scopes.push(localize_scope(root, scope)?);
    }

    let bounds = crate::bounds::analyze_bounds(&local_resolved, instructions, &scopes);
    let output = if bounds.quality == BoundQuality::ExactRules {
        let fallback = std::env::var_os("CHISEL_EXPR_BOUNDS")
            .is_some_and(|value| value == std::ffi::OsStr::new("0"));
        if fallback {
            bounds.fallback_output
        } else {
            bounds.output
        }
    } else {
        local_resolved
            .iter()
            .map(|prim| Aabb32 {
                min: prim.bbox_min,
                max: prim.bbox_max,
            })
            .reduce(Aabb32::union)
            .unwrap_or_default()
    };
    let mix = raw
        .mix
        .as_ref()
        .map(|mix| localize_mix(root, mix))
        .transpose()?;
    let presentation_bounds =
        derive_presentation_bounds(&local_prims, output.min, output.max, &bounds)
            .ok_or(LocalBuildError::InvalidPresentationBounds)?;

    Ok(LocalChainIR {
        profile_owner_inverses: local_profile_inverses,
        root,
        prims: local_prims,
        mirror_slots,
        scopes,
        bbox_min: output.min,
        bbox_max: output.max,
        bounds,
        presentation_bounds,
        mix,
        patch_bounds_cache: LocalPatchBoundsCache::build(&local_resolved),
        active: false,
    })
}

/// Collapse the exact set of AABBs checked by the renderer into one local
/// certificate. A proper-rigid transform preserves containment, so if this
/// union is representable in WORLD then every contained spatial lane is too.
fn derive_presentation_bounds(
    prims: &[LocalPrimSpatial],
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    bounds: &ChainBounds,
) -> Option<Aabb32> {
    let mut envelope: Option<Aabb32> = None;
    let mut include = |candidate: Aabb32| {
        if !candidate.is_valid() {
            return false;
        }
        envelope = Some(match envelope {
            Some(current) => current.union(candidate),
            None => candidate,
        });
        true
    };

    if !include(Aabb32 {
        min: bbox_min,
        max: bbox_max,
    }) || !include(bounds.core)
        || !include(bounds.output)
        || !include(bounds.fallback_output)
    {
        return None;
    }
    for prim in prims {
        if !include(Aabb32 {
            min: prim.bbox_min,
            max: prim.bbox_max,
        }) {
            return None;
        }
    }
    for influence in bounds.per_prim_influence.iter().flatten().copied() {
        if !include(influence) {
            return None;
        }
    }
    for influence in bounds.per_eval_influence.iter().flatten().copied() {
        if !include(influence) {
            return None;
        }
    }
    envelope
}

/// Localize one frozen 80-byte scope slot without changing any overloaded
/// scalar or flag lane.  The explicit `ScopeKind` match is deliberate: adding
/// a new scope kind must choose point/vector semantics here before it compiles.
fn localize_slot(
    root: RootFrame,
    kind: ScopeKind,
    entry: PrimMirrorEntry,
) -> Result<PrimMirrorEntry, LocalBuildError> {
    let lattice_payload = kind == ScopeKind::Lattice && (entry.flip_flags & 64) != 0;
    let mut result = entry;
    match kind {
        ScopeKind::FieldFrame { .. } => {
            let xyz = |v: [f32; 4]| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
            let (origin, axes) = localize_field_frame(
                root,
                xyz(entry.origin),
                [xyz(entry.axis_x), xyz(entry.axis_y), xyz(entry.axis_z)],
            )?;
            result.origin = narrow_lane(origin, entry.origin[3])?;
            result.axis_x = narrow_lane(axes[0], entry.axis_x[3])?;
            result.axis_y = narrow_lane(axes[1], entry.axis_y[3])?;
            result.axis_z = narrow_lane(axes[2], entry.axis_z[3])?;
        }
        ScopeKind::Mirror
        | ScopeKind::Array
        | ScopeKind::CircleArray
        | ScopeKind::Twist
        | ScopeKind::Taper
        | ScopeKind::Bend
        | ScopeKind::Bisect
        | ScopeKind::Revolve
        | ScopeKind::Elongate
        | ScopeKind::PathSweep
        | ScopeKind::PathSweepHome
        | ScopeKind::Infill
        | ScopeKind::Lattice => {
            result.origin = if lattice_payload {
                localize_lane_vector(root, entry.origin)?
            } else {
                localize_lane_point(root, entry.origin)?
            };
            // Frame directions, line-array offsets, plane normals, lattice
            // inverse rows and lattice displacement lanes all rotate through
            // the same inverse linear map because RootFrame is proper-rigid.
            result.axis_x = localize_lane_vector(root, entry.axis_x)?;
            result.axis_y = localize_lane_vector(root, entry.axis_y)?;
            result.axis_z = localize_lane_vector(root, entry.axis_z)?;
        }
    }
    Ok(result)
}

fn localize_scope(root: RootFrame, scope: &ScopeEntry) -> Result<ScopeEntry, LocalBuildError> {
    let lattice_payload = scope.kind == ScopeKind::Lattice && (scope.flip_flags & 64) != 0;
    let (origin, [axis_x, axis_y, axis_z]) = match scope.kind {
        ScopeKind::FieldFrame { .. } => localize_field_frame(
            root,
            scope.origin,
            [scope.axis_x, scope.axis_y, scope.axis_z],
        )?,
        ScopeKind::Mirror
        | ScopeKind::Array
        | ScopeKind::CircleArray
        | ScopeKind::Twist
        | ScopeKind::Taper
        | ScopeKind::Bend
        | ScopeKind::Bisect
        | ScopeKind::Revolve
        | ScopeKind::Elongate
        | ScopeKind::PathSweep
        | ScopeKind::PathSweepHome
        | ScopeKind::Infill
        | ScopeKind::Lattice => {
            let origin = if lattice_payload {
                root.world_vector_to_local(scope.origin)?
            } else {
                root.world_point_to_local(scope.origin)?
            };
            (
                origin,
                [
                    root.world_vector_to_local(scope.axis_x)?,
                    root.world_vector_to_local(scope.axis_y)?,
                    root.world_vector_to_local(scope.axis_z)?,
                ],
            )
        }
    };
    Ok(ScopeEntry {
        kind: scope.kind,
        origin,
        axis_x,
        axis_y,
        axis_z,
        flags: scope.flags,
        flip_flags: scope.flip_flags,
        blend_radius: scope.blend_radius,
        array_smooth: scope.array_smooth,
        pad5: scope.pad5,
    })
}

/// Conjugate the actual encoded query map, rather than treating its rotation
/// columns as three independent vectors or its translation as a point.
/// An encoded R is only approximately orthogonal: using the ideal forward
/// pose formula can turn R^T R rounding into a large world-origin offset.
fn localize_field_frame(
    root: RootFrame,
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
) -> Result<([f64; 3], [[f64; 3]; 3]), LocalBuildError> {
    let mut query = Matrix4::<f64>::identity();
    for row in 0..3 {
        for column in 0..3 {
            query[(row, column)] = axes[row][column];
        }
        query[(row, 3)] = -(0..3)
            .map(|column| axes[row][column] * origin[column])
            .sum::<f64>();
    }
    let local = Matrix4::from_column_slice(&root.world_inverse)
        * query
        * Matrix4::from_column_slice(&root.world_matrix);
    if local.iter().any(|v| !v.is_finite()) {
        return Err(LocalBuildError::F32OutOfRange);
    }
    let linear = local.fixed_view::<3, 3>(0, 0).into_owned();
    let translation = -local.fixed_view::<3, 1>(0, 3).into_owned();
    let origin = linear
        .lu()
        .solve(&translation)
        .ok_or(LocalBuildError::Frame(FrameError::DegenerateBasis))?;
    let widen = |xyz: [f64; 3]| -> Result<[f64; 3], LocalBuildError> {
        let lane = narrow_lane(xyz, 0.0)?;
        Ok([f64::from(lane[0]), f64::from(lane[1]), f64::from(lane[2])])
    };
    let origin = widen([origin[0], origin[1], origin[2]])?;
    let mut axes = [[0.0; 3]; 3];
    for row in 0..3 {
        axes[row] = widen([linear[(row, 0)], linear[(row, 1)], linear[(row, 2)]])?;
    }
    Ok((origin, axes))
}

fn localize_lane_point(root: RootFrame, lane: [f32; 4]) -> Result<[f32; 4], LocalBuildError> {
    let xyz =
        root.world_point_to_local([f64::from(lane[0]), f64::from(lane[1]), f64::from(lane[2])])?;
    narrow_lane(xyz, lane[3])
}

fn localize_lane_vector(root: RootFrame, lane: [f32; 4]) -> Result<[f32; 4], LocalBuildError> {
    let xyz =
        root.world_vector_to_local([f64::from(lane[0]), f64::from(lane[1]), f64::from(lane[2])])?;
    narrow_lane(xyz, lane[3])
}

fn narrow_lane(xyz: [f64; 3], w: f32) -> Result<[f32; 4], LocalBuildError> {
    let xyz = xyz.map(|value| value as f32);
    if xyz.iter().any(|value| !value.is_finite()) {
        return Err(LocalBuildError::F32OutOfRange);
    }
    Ok([xyz[0], xyz[1], xyz[2], w])
}

fn localize_mix(root: RootFrame, mix_field: &MixField) -> Result<LocalMixSpatial, LocalBuildError> {
    let world_to_mix_field = Matrix4::from_column_slice(&mix_field.inv_matrix.map(f64::from));
    if world_to_mix_field
        .as_slice()
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(LocalBuildError::F32OutOfRange);
    }
    let local_to_world = Matrix4::from_column_slice(&root.world_matrix);
    let local_to_mix_field = world_to_mix_field * local_to_world;
    let mut narrowed = [0.0_f32; 16];
    for (target, source) in narrowed.iter_mut().zip(local_to_mix_field.as_slice()) {
        *target = *source as f32;
        if !target.is_finite() {
            return Err(LocalBuildError::F32OutOfRange);
        }
    }
    Ok(LocalMixSpatial {
        local_to_mix_field: narrowed,
    })
}

/// Bound on how much one member's field changed anywhere inside `region` when
/// its LOCAL→member map moved from `old` to `new` (both `PrimIR::inv_matrix`,
/// with the matching `min_scale` lanes), every other member lane unchanged.
///
/// The member's field is `f(p) = s · F(M p)`. Write `g = M_old⁻¹ ∘ M_new`, the
/// LOCAL motion that carries each point to where the OLD pose held the same
/// member point; then `f_new(p) = (s_new / s_old) · f_old(g(p))`, so
/// `|f_new(p) − f_old(p)| ≤ L · |g(p) − p| + |s_new − s_old| · |F(M_new p)|`
/// with `L` the Lipschitz constant of `f_old`. The renderer's contract makes
/// `L ≤ 1`; `max(1, s·σ_max(M_old))` keeps the bound whatever `min_scale`
/// the lane holds (the least singular value; under a shear
/// the column norm it was before overstated that). `g − id`
/// is affine, so its norm over a box peaks at a corner: the bound sees a
/// rotation about any axis, unlike the corner motion of the member's
/// axis-aligned box, which a half or quarter turn about the box centre leaves
/// at zero. `|F(M_new p)|` is bounded by the member-space reach of the region
/// plus the member's half extents.
/// `None` when the old map cannot be inverted or the bound is not finite.
pub fn member_motion_field_bound(
    old: &[f32; 16],
    old_scale: f32,
    new: &[f32; 16],
    new_scale: f32,
    half_extents: [f32; 3],
    region: Aabb32,
) -> Option<f64> {
    let old = Matrix4::from_column_slice(&old.map(f64::from));
    let new = Matrix4::from_column_slice(&new.map(f64::from));
    let back = old.try_inverse()?;
    let sigma = old
        .fixed_view::<3, 3>(0, 0)
        .into_owned()
        .singular_values()
        .max();
    let (old_scale, new_scale) = (f64::from(old_scale), f64::from(new_scale));
    let reach_pad = half_extents
        .iter()
        .fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
    let (mut motion, mut reach) = (0.0_f64, 0.0_f64);
    for corner in 0..8 {
        let pick = |bit: usize, a: usize| {
            f64::from(if corner & bit == 0 {
                region.min[a]
            } else {
                region.max[a]
            })
        };
        let q = nalgebra::Vector4::new(pick(1, 0), pick(2, 1), pick(4, 2), 1.0);
        let member = new * q;
        reach = reach.max(member.xyz().norm());
        motion = motion.max((back * member - q).xyz().norm());
    }
    let lipschitz = (old_scale.abs() * sigma).max(1.0);
    let bound = lipschitz * motion + (new_scale - old_scale).abs() * (reach + reach_pad);
    bound.is_finite().then_some(bound)
}
