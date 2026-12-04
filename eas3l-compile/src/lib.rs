//! Eas3l geometry compilation, derived bounds, LOCAL state and CPU evaluation.

pub use eas3l_schema as schema;

pub mod array_reach;
mod array_route;
pub mod bbox;
pub mod bounds;
pub mod compile;
pub mod cpu;
pub mod curve;
pub mod cutter_scope;
pub mod deform_reach;
pub mod frame;
pub mod instance;
pub mod ir;
pub mod layout;
pub mod lipschitz;
pub mod local;
pub mod mix;
pub mod profile;
pub mod rounding;
pub mod sweep;
pub mod taper;
pub mod transform;
pub mod voi;

mod prim_patch;
mod scene_build;
mod scene_sources;
pub use scene_sources::{stage_scene_delta_with_checked_sources, CheckedSourceError};

pub use ir::{
    ChainIR, ChainKind, CurveKind, DirtyRanges, ObjectId, PrimIR, RawChainDelta, RawCurveSpline,
    RawPrim, RawPrimPatch, RawWorldTransformPatch, SceneDelta, SceneIR, ScopeEntry, ScopeKind,
    PRIM_PATCH_SHAPE, PRIM_PATCH_TRANSFORM, PRIM_PATCH_VALID_FLAGS, WORLD_TRANSFORM_PATCH_RIGID,
    WORLD_TRANSFORM_PATCH_VALID_FLAGS,
};

pub use prim_patch::{
    commit_prepared_prim_patches, commit_prepared_prim_patches_into_staged_scene,
    flat_difference_leaf_chain, flat_union_leaf_chain, prepare_prim_patches,
    primitive_patch_topology_kind, strict_hard_difference_leaf_chain, AppliedPrimPatch,
    PreparedPrimPatches, PrimPatchError,
};
pub(crate) use prim_patch::{primitive_patch_topology, PrimitivePatchTopology};
pub use scene_build::{
    apply_delta, build_chain, build_chain_for_render, build_chain_with_checked_sources,
    build_scene, stage_scene_delta, stage_scene_delta_with_checked_curves,
};

pub use eas3l_model::{MeshGridRef, RawModifier, RawTextContour};
