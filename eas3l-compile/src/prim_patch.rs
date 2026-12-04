//! Topology-preserving primitive patches: a SHAPE or TRANSFORM edit of one
//! primitive applied to a compiled SceneIR without recompiling the chain.
//! `errors` holds the types, `topology` decides which chains qualify,
//! `shapes` names the three chain shapes that do, `pipeline` prepares and
//! commits. The crate root re-exports the public surface from here.

mod errors;
mod pipeline;
mod shapes;
mod topology;

pub use errors::{AppliedPrimPatch, PreparedPrimPatches, PrimPatchError};
pub use pipeline::{
    commit_prepared_prim_patches, commit_prepared_prim_patches_into_staged_scene,
    prepare_prim_patches,
};
pub use shapes::{
    flat_difference_leaf_chain, flat_union_leaf_chain, strict_hard_difference_leaf_chain,
};
pub use topology::primitive_patch_topology_kind;
pub(crate) use topology::{primitive_patch_topology, PrimitivePatchTopology};
