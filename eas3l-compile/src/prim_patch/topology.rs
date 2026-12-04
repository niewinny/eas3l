//! Which chains admit a topology-preserving primitive patch: the analytic
//! primitive whitelist, `PrimitivePatchTopology` and its prover, and the
//! per-lane equality tests a SHAPE/TRANSFORM patch must pass.

use super::shapes::{
    flat_difference_leaf_chain, flat_union_leaf_chain, strict_hard_difference_leaf_chain,
};
use crate::ir::{ChainIR, ChainKind, PrimIR};

#[inline]
pub(super) fn is_patchable_analytic_primitive(prim_type: u32) -> bool {
    // PRIM_SCREW is implicit but owns two parameter rows; a fixed primitive
    // patch cannot carry those. It must rebuild through a complete upsert.
    matches!(
        prim_type,
        eas3l_schema::primitives::PRIM_SPHERE
            | eas3l_schema::primitives::PRIM_BOX
            | eas3l_schema::primitives::PRIM_CYLINDER
            | eas3l_schema::primitives::PRIM_CONE
            | eas3l_schema::primitives::PRIM_TORUS
            | eas3l_schema::primitives::PRIM_CAPSULE
            | eas3l_schema::primitives::PRIM_PRISM
            | eas3l_schema::primitives::PRIM_TRAPEZOID
            | eas3l_schema::primitives::PRIM_OBLONG
    )
}

/// Immutable resident topology admitted by the primitive value-patch lane.
/// The certificate is derived once when a full/upsert chain enters a stable
/// SceneIR slot. Primitive patches cannot alter any field represented here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PrimitivePatchTopology {
    StrictHardDifference {
        base_idx: usize,
        /// One canonical `OP_EVAL_PRIM` instruction per primitive. Sparse
        /// leaf patches use this to scatter-update expression influence bounds
        /// without replaying the tape.
        eval_instr_by_prim: Vec<usize>,
    },
    /// `base ∪ leaf_1 ∪ … ∪ leaf_n`, hard or smooth joins.
    /// A moved union leaf can enlarge the chain's output box, so these
    /// plans never prepare sparsely: they take the full bounds recompute
    /// (`analyze_bounds` + `refresh_active_shadow`), which is exact against a
    /// fresh build by construction. The zero-bake Difference deferral, the
    /// prune cache and the winner material mask keep calling
    /// `strict_hard_difference_leaf_chain` and stay Difference-only.
    FlatUnion {
        base_idx: usize,
        eval_instr_by_prim: Vec<usize>,
    },
    /// `base − leaf_1 − … − leaf_n` where at least one leaf is a SMOOTH
    /// subtract with a real blend radius (the
    /// reference 121-primitive chain has one). The sparse Difference arm
    /// writes a leaf's raw box as its influence, which is only right for a
    /// hard cutter (zero downstream deficit), so these plans take the full
    /// bounds recompute like the union arm. The strictly hard chain keeps
    /// the sparse arm and every Difference-only certificate.
    FlatDifference {
        base_idx: usize,
        eval_instr_by_prim: Vec<usize>,
    },
    Standalone,
}

impl PrimitivePatchTopology {
    pub(super) fn permits(&self, prim_index: usize) -> bool {
        match self {
            Self::StrictHardDifference {
                eval_instr_by_prim, ..
            }
            | Self::FlatUnion {
                eval_instr_by_prim, ..
            }
            | Self::FlatDifference {
                eval_instr_by_prim, ..
            } => prim_index < eval_instr_by_prim.len(),
            Self::Standalone => prim_index == 0,
        }
    }

    /// The primitive whose transform belongs to the WORLD lane: a value patch
    /// on it may carry SHAPE only.
    pub(super) fn root_index(&self) -> usize {
        match self {
            Self::StrictHardDifference { base_idx, .. }
            | Self::FlatUnion { base_idx, .. }
            | Self::FlatDifference { base_idx, .. } => *base_idx,
            Self::Standalone => 0,
        }
    }
}

/// One canonical `OP_EVAL_PRIM` instruction index per primitive, or `None`
/// when a primitive is evaluated zero or several times.
fn eval_instr_table(chain: &ChainIR) -> Option<Vec<usize>> {
    use eas3l_schema::opcodes::OP_EVAL_PRIM;

    let mut eval_instr_by_prim = vec![usize::MAX; chain.prims.len()];
    for (instruction_index, instruction) in chain.instructions.iter().enumerate() {
        if instruction.op_type != OP_EVAL_PRIM as i32 {
            continue;
        }
        let prim_index = usize::try_from(instruction.idx).ok()?;
        let entry = eval_instr_by_prim.get_mut(prim_index)?;
        if *entry != usize::MAX {
            return None;
        }
        *entry = instruction_index;
    }
    if eval_instr_by_prim.contains(&usize::MAX) {
        return None;
    }
    Some(eval_instr_by_prim)
}

fn canonical_standalone_primitive(chain: &ChainIR) -> bool {
    use eas3l_schema::opcodes::OP_EVAL_PRIM;

    if chain.kind != ChainKind::Standalone
        || chain.prims.len() != 1
        || chain.truncated
        || chain.mix.is_some()
        || !chain.modifiers.is_empty()
        || chain.modifier_ranges.as_slice() != [(0, 0)]
        || !chain.scopes.is_empty()
        || !chain.mirror_slots.is_empty()
        || chain.instructions.len() != 1
    {
        return false;
    }
    let eval = chain.instructions[0];
    eval.op_type == OP_EVAL_PRIM as i32
        && eval.idx == 0
        && eval.dst >= 0
        && (eval.dst as usize) < eas3l_schema::limits::MAX_EVAL_REGISTERS
}

/// The name of the primitive-patch topology a built chain's certificate would
/// carry (`"standalone"`, `"strict_hard_difference"`, `"flat_difference"`,
/// `"flat_union"`), or `None` when the chain admits no primitive patch. The
/// decision is [`primitive_patch_topology`] itself; the Python producer's
/// raw-chain recognizer is pinned against it by the native drift guard.
#[must_use]
pub fn primitive_patch_topology_kind(chain: &ChainIR) -> Option<&'static str> {
    Some(match primitive_patch_topology(chain)? {
        PrimitivePatchTopology::Standalone => "standalone",
        PrimitivePatchTopology::StrictHardDifference { .. } => "strict_hard_difference",
        PrimitivePatchTopology::FlatDifference { .. } => "flat_difference",
        PrimitivePatchTopology::FlatUnion { .. } => "flat_union",
    })
}

pub(crate) fn primitive_patch_topology(chain: &ChainIR) -> Option<PrimitivePatchTopology> {
    // A Mix field is an additional live shape/material dependency not carried
    // by a RawPrimPatch. Even a coincidentally strict distance tape therefore
    // stays on the owner-targeted full path.
    if chain.mix.is_some() {
        return None;
    }
    if canonical_standalone_primitive(chain) {
        return Some(PrimitivePatchTopology::Standalone);
    }
    if let Some(base_idx) = strict_hard_difference_leaf_chain(chain) {
        return Some(PrimitivePatchTopology::StrictHardDifference {
            base_idx,
            eval_instr_by_prim: eval_instr_table(chain)?,
        });
    }
    if let Some(base_idx) = flat_difference_leaf_chain(chain) {
        return Some(PrimitivePatchTopology::FlatDifference {
            base_idx,
            eval_instr_by_prim: eval_instr_table(chain)?,
        });
    }
    let base_idx = flat_union_leaf_chain(chain)?;
    Some(PrimitivePatchTopology::FlatUnion {
        base_idx,
        eval_instr_by_prim: eval_instr_table(chain)?,
    })
}

#[inline]
pub(super) fn same_material_lanes(a: &PrimIR, b: &PrimIR) -> bool {
    a.material_color == b.material_color
        && a.material_blend == b.material_blend
        && a.material_mix == b.material_mix
}

#[inline]
pub(super) fn same_curve_lanes(a: &PrimIR, b: &PrimIR) -> bool {
    a.curve_cyclic == b.curve_cyclic
        && a.curve_vert_start == b.curve_vert_start
        && a.curve_vert_count == b.curve_vert_count
        && a.curve_plane_matrix == b.curve_plane_matrix
}

#[inline]
pub(super) fn same_shape_lanes(a: &PrimIR, b: &PrimIR) -> bool {
    a.rounding == b.rounding
        && a.profile == b.profile
        && a.chamfer_smooth == b.chamfer_smooth
        && a.shape_param == b.shape_param
        && a.bevel == b.bevel
        && a.bevel_profile == b.bevel_profile
        && a.bevel_chamfer_smooth == b.bevel_chamfer_smooth
        && a.half_extents == b.half_extents
        // The Field's own Taper is a shape value: a PRISM's taper drag is a
        // shape patch (the renderer raises its taper axis on the write).
        && a.taper == b.taper
}

#[inline]
pub(super) fn same_transform_lanes(a: &PrimIR, b: &PrimIR) -> bool {
    a.inv_matrix == b.inv_matrix && a.min_scale == b.min_scale && a.dist_fidelity == b.dist_fidelity
}
