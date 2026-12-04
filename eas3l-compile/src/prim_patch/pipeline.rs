//! The patch pipeline: `prepare_prim_patches` (validate, re-evaluate bounds
//! and boxes off the render thread) and the two commit paths.

use crate::{bbox, bounds, local, transform};

use super::errors::{
    AppliedPrimPatch, PreparedPrimChain, PreparedPrimGeometry, PreparedPrimPatches, PrimPatchError,
};
use super::topology::{
    is_patchable_analytic_primitive, same_curve_lanes, same_material_lanes, same_shape_lanes,
    same_transform_lanes, PrimitivePatchTopology,
};
use crate::ir::{
    ObjectId, PrimIR, SceneEdits, SceneIR, PRIM_PATCH_SHAPE, PRIM_PATCH_TRANSFORM,
    PRIM_PATCH_VALID_FLAGS,
};
use crate::scene_build::active_chain_bbox;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Prepare topology-preserving value patches from an ESDL21 patch
/// transaction without mutating the resident scene. Primitive and
/// WORLD-transform records may coexist; this function owns only the primitive
/// section, leaving the caller free to validate the WORLD-transform section
/// before atomically publishing both.
///
/// Fixed-arity analytic operands of either a proven flat hard-Difference
/// chain (root or leaves) or a canonical one-primitive standalone qualify.
/// Root/standalone changes rebuild exact bounds. Leaf-only hard-Difference
/// batches use the resident topology + LOCAL aggregate caches and touch only
/// the changed primitive/influence records.
pub fn prepare_prim_patches(
    ir: &SceneIR,
    envelope: &SceneEdits,
) -> Result<PreparedPrimPatches, PrimPatchError> {
    if envelope.delta.full_resync
        || !envelope.delta.removed.is_empty()
        || !envelope.delta.dirty.is_empty()
    {
        return Err(PrimPatchError::EnvelopeNotPatchOnly);
    }
    if envelope.prim_patches.is_empty() {
        return Ok(PreparedPrimPatches {
            applied: Vec::new(),
            chains: Vec::new(),
            chain_by_slot: HashMap::new(),
        });
    }

    struct ChainPlan {
        base: ObjectId,
        slot: usize,
        updates: Vec<(usize, PrimIR)>,
    }

    let mut seen = HashSet::with_capacity(envelope.prim_patches.len());
    let mut plans = Vec::<ChainPlan>::new();
    let mut plan_by_slot = HashMap::<usize, usize>::new();
    let mut applied = Vec::with_capacity(envelope.prim_patches.len());

    for patch in &envelope.prim_patches {
        if patch.flags == 0 || patch.flags & !PRIM_PATCH_VALID_FLAGS != 0 {
            return Err(PrimPatchError::InvalidFlags {
                base: patch.base,
                prim_index: patch.prim_index,
                flags: patch.flags,
            });
        }
        if !seen.insert((patch.base, patch.prim_index)) {
            return Err(PrimPatchError::DuplicatePatch {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }

        let Some(slot) = ir.slot_of(patch.base) else {
            return Err(PrimPatchError::MissingChain { base: patch.base });
        };
        let chain = &ir.chains[slot];
        if patch.expected_prim_count as usize != chain.prims.len() {
            return Err(PrimPatchError::StalePrimitiveCount {
                base: patch.base,
                expected: patch.expected_prim_count,
                resident: chain.prims.len(),
            });
        }
        let Ok(prim_index) = usize::try_from(patch.prim_index) else {
            return Err(PrimPatchError::PrimitiveIndexOutOfRange {
                base: patch.base,
                prim_index: patch.prim_index,
                resident: chain.prims.len(),
            });
        };
        let Some(resident_prim) = chain.prims.get(prim_index) else {
            return Err(PrimPatchError::PrimitiveIndexOutOfRange {
                base: patch.base,
                prim_index: patch.prim_index,
                resident: chain.prims.len(),
            });
        };
        let Some(topology) = ir.primitive_patch_topology(slot) else {
            return Err(PrimPatchError::UnsupportedTopology { base: patch.base });
        };
        if !topology.permits(prim_index) {
            return Err(PrimPatchError::UnsupportedTopology { base: patch.base });
        }
        let root_value_must_be_shape_only = prim_index == topology.root_index();
        if root_value_must_be_shape_only
            && (patch.flags & PRIM_PATCH_SHAPE == 0 || patch.flags & PRIM_PATCH_TRANSFORM != 0)
        {
            return Err(PrimPatchError::BasePrimitive {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }
        if patch.expected_obj != resident_prim.obj {
            return Err(PrimPatchError::StaleObject {
                base: patch.base,
                prim_index: patch.prim_index,
                expected: patch.expected_obj,
                resident: resident_prim.obj,
            });
        }
        if patch.prim.obj != patch.expected_obj {
            return Err(PrimPatchError::PayloadObjectMismatch {
                base: patch.base,
                prim_index: patch.prim_index,
                expected: patch.expected_obj,
                payload: patch.prim.obj,
            });
        }

        let candidate = transform::resolve_prim(&patch.prim);
        if candidate.prim_type != resident_prim.prim_type {
            return Err(PrimPatchError::PrimitiveTypeChanged {
                base: patch.base,
                prim_index: patch.prim_index,
                resident: resident_prim.prim_type,
                payload: candidate.prim_type,
            });
        }
        if !is_patchable_analytic_primitive(candidate.prim_type) {
            return Err(PrimPatchError::UnsupportedPrimitiveType {
                base: patch.base,
                prim_index: patch.prim_index,
                prim_type: candidate.prim_type,
            });
        }
        if !same_material_lanes(resident_prim, &candidate) {
            return Err(PrimPatchError::MaterialChanged {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }
        if !same_curve_lanes(resident_prim, &candidate) {
            return Err(PrimPatchError::CurvePayloadChanged {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }
        if resident_prim.grid != candidate.grid {
            return Err(PrimPatchError::MeshGridChanged {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }
        if patch.flags & PRIM_PATCH_SHAPE == 0 && !same_shape_lanes(resident_prim, &candidate) {
            return Err(PrimPatchError::ShapeFlagMissing {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }
        if patch.flags & PRIM_PATCH_TRANSFORM == 0
            && !same_transform_lanes(resident_prim, &candidate)
        {
            return Err(PrimPatchError::TransformFlagMissing {
                base: patch.base,
                prim_index: patch.prim_index,
            });
        }

        let plan_idx = match plan_by_slot.get(&slot).copied() {
            Some(i) => i,
            None => {
                let i = plans.len();
                plans.push(ChainPlan {
                    base: patch.base,
                    slot,
                    updates: Vec::new(),
                });
                plan_by_slot.insert(slot, i);
                i
            }
        };
        plans[plan_idx].updates.push((prim_index, candidate));
        applied.push(AppliedPrimPatch {
            base: patch.base,
            chain_slot: slot,
            prim_index,
        });
    }

    let mut prepared = Vec::with_capacity(plans.len());
    for plan in plans {
        let chain = &ir.chains[plan.slot];
        let topology = ir
            .primitive_patch_topology(plan.slot)
            .expect("validated primitive topology remained resident");
        let sparse_geometry = match topology {
            PrimitivePatchTopology::StrictHardDifference { base_idx, .. }
                if plan
                    .updates
                    .iter()
                    .all(|(prim_index, _prim)| prim_index != base_idx) =>
            {
                local::prepare_sparse_difference_leaves(chain, &plan.updates)
            }
            // A union leaf can move the chain's output box, and a smooth
            // cutter's influence carries its blend: always the full bounds
            // recompute below.
            PrimitivePatchTopology::StrictHardDifference { .. }
            | PrimitivePatchTopology::FlatUnion { .. }
            | PrimitivePatchTopology::FlatDifference { .. }
            | PrimitivePatchTopology::Standalone => None,
        };
        let geometry = if let Some(geometry) = sparse_geometry {
            let PrimitivePatchTopology::StrictHardDifference {
                eval_instr_by_prim, ..
            } = topology
            else {
                unreachable!("only strict Difference leaves prepare sparsely")
            };
            let updates = plan
                .updates
                .into_iter()
                .map(|(prim_index, prim)| local::SparseLeafUpdate {
                    prim_index,
                    prim,
                    eval_instr: eval_instr_by_prim[prim_index],
                })
                .collect();
            PreparedPrimGeometry::SparseDifferenceLeaves { updates, geometry }
        } else {
            let mut prims = chain.prims.clone();
            for (prim_index, prim) in plan.updates {
                prims[prim_index] = prim;
            }
            let derived_bounds = bounds::analyze_bounds(&prims, &chain.instructions, &chain.scopes);
            if derived_bounds.quality != bounds::BoundQuality::ExactRules {
                return Err(PrimPatchError::BoundsNotExact {
                    base: plan.base,
                    reason: derived_bounds
                        .stats
                        .invalid_reason
                        .unwrap_or("bounds analysis did not return ExactRules"),
                });
            }
            let active_bbox = active_chain_bbox(&derived_bounds, || {
                bbox::expand_chain_bbox(&prims, &chain.modifiers, &chain.scopes)
            });
            let local_shadow = local::refresh_active_shadow(
                chain,
                &prims,
                active_bbox.min,
                active_bbox.max,
                &derived_bounds,
            );
            PreparedPrimGeometry::Full {
                prims,
                bounds: derived_bounds,
                active_bbox,
                local_shadow,
            }
        };
        prepared.push(PreparedPrimChain {
            slot: plan.slot,
            geometry,
        });
    }

    let chain_by_slot = prepared
        .iter()
        .enumerate()
        .map(|(index, chain)| (chain.slot, index))
        .collect();
    Ok(PreparedPrimPatches {
        applied,
        chains: prepared,
        chain_by_slot,
    })
}

/// Publish a transaction returned by [`prepare_prim_patches`]. No validation
/// or other fallible work occurs here; the one allocation is copy-on-write — a
/// patched slot still shared with another scene (a staged candidate shares
/// every untouched slot with the published one) is copied before the write.
/// The source [`SceneIR`] must not be mutated between prepare and commit.
fn commit_prepared_prim_patches_inner(
    ir: &mut SceneIR,
    prepared: PreparedPrimPatches,
    advance_epoch: bool,
) -> Vec<AppliedPrimPatch> {
    let PreparedPrimPatches {
        applied,
        chains,
        chain_by_slot: _,
    } = prepared;
    if applied.is_empty() {
        return applied;
    }

    // Every patch and affected chain passed before this boundary.
    for update in chains {
        let chain = Arc::make_mut(&mut ir.chains[update.slot]);
        match update.geometry {
            PreparedPrimGeometry::Full {
                prims,
                bounds,
                active_bbox,
                local_shadow,
            } => {
                chain.prims = prims;
                chain.bounds = bounds;
                chain.bbox_min = active_bbox.min;
                chain.bbox_max = active_bbox.max;
                // LOCAL-active chains retain an equally current shadow.
                // World-active legacy chains still invalidate their inert
                // shadow because a patch alone does not identify its frame.
                chain.local_shadow = local_shadow;
            }
            PreparedPrimGeometry::SparseDifferenceLeaves { updates, geometry } => {
                local::commit_sparse_difference_leaves(chain, &updates, geometry);
                for update in updates {
                    let bbox = bounds::Aabb32 {
                        min: update.prim.bbox_min,
                        max: update.prim.bbox_max,
                    };
                    chain.prims[update.prim_index] = update.prim;
                    chain.bounds.per_prim_influence[update.prim_index] = Some(bbox);
                    chain.bounds.per_eval_influence[update.eval_instr] = Some(bbox);
                }
                chain.bounds.fallback_output = geometry.fallback_output;
                chain.bounds.stats.min_fidelity = geometry.min_fidelity;
            }
        }
        // A patch has no full-chain content hash. Clearing it prevents a later
        // hash-bearing full delta from being incorrectly clean-skipped.
        chain.content_hash = 0;
    }
    if advance_epoch {
        ir.epoch += 1;
    }

    applied
}

/// Publish a transaction returned by [`prepare_prim_patches`] into the live
/// resident scene. The scene epoch advances exactly once for this mutation.
pub fn commit_prepared_prim_patches(
    ir: &mut SceneIR,
    prepared: PreparedPrimPatches,
) -> Vec<AppliedPrimPatch> {
    commit_prepared_prim_patches_inner(ir, prepared, true)
}

/// Merge a prepared primitive transaction into an unpublished scene candidate
/// whose enclosing delta already advanced [`SceneIR::epoch`].
///
/// This is the commit half used by a renderer transaction that combines
/// disjoint incremental chain upserts with resident primitive patches. It is
/// otherwise identical to [`commit_prepared_prim_patches`], but deliberately
/// does not mint a second scene epoch for the same ESDL envelope.
pub fn commit_prepared_prim_patches_into_staged_scene(
    ir: &mut SceneIR,
    prepared: PreparedPrimPatches,
) -> Vec<AppliedPrimPatch> {
    commit_prepared_prim_patches_inner(ir, prepared, false)
}
