// Same macro-generated-code lints as the sibling modules — see
// py_evaluator.rs for the rationale.
#![allow(clippy::useless_conversion, unexpected_cfgs)]

//! Test-only window onto four decisions Rust owns and the Python producer
//! re-derives in `engine/scene_delta/frames.py` and `prim_patches.py` — the
//! canonical root of a main object, the ordered member digest, the
//! WORLD-transform rigidity admission and the primitive-patch topology.
//! Python keeps its own copies on the hot path (CPython cannot reproduce
//! these sums bit for bit, and a per-frame FFI hop is the cost the Python
//! copies exist to avoid); `tests/test_frame_drift_native.py` pins them
//! against these, so a tolerance or recipe changed on one side only fails a
//! test instead of shipping (the 1e-9 vs 1e-4 bottom-row split once did).
//!
//! Each function calls the production Rust function itself. Underscored:
//! no addon code calls them.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use eas3l_compile::frame::RootFrame;
use eas3l_compile::instance::{ordered_object_digest, relative_rigid_instance};
use eas3l_model::ObjectId;

/// `RootFrame::resolve` of a column-major source WORLD matrix:
/// `(world_matrix, world_inverse)` column-major, or `None` when Rust refuses
/// the source (non-finite, non-affine, degenerate or unstable basis).
#[pyfunction]
pub(crate) fn _canonical_root(source_world: [f64; 16]) -> Option<([f64; 16], [f64; 16])> {
    RootFrame::resolve(&source_world)
        .ok()
        .map(|(root, _local)| (root.world_matrix, root.world_inverse))
}

/// `eas3l_compile::instance::ordered_object_digest` — FNV-1a/64 over the ids'
/// little-endian bytes, in order.
#[pyfunction]
pub(crate) fn _ordered_object_digest(object_ids: Vec<u32>) -> u64 {
    ordered_object_digest(object_ids.into_iter().map(ObjectId))
}

/// The matrix half of the renderer's WORLD-transform patch admission
/// (`chis3l_renderer::chain_instance`): the move from the full upsert's source main
/// WORLD matrix to `main_world` is proper rigid
/// (`eas3l_compile::instance::relative_rigid_instance`), and `main_world` resolves to
/// a canonical root that narrows to the f32 ABI. Both column-major.
#[pyfunction]
pub(crate) fn _world_transform_patch_admits(
    source_main_world: [f64; 16],
    main_world: [f64; 16],
) -> bool {
    relative_rigid_instance(&source_main_world, &main_world).is_ok()
        && RootFrame::resolve(&main_world)
            .ok()
            .is_some_and(|(root, _)| root.narrow().is_ok())
}

/// The primitive-patch topology `eas3l_compile::primitive_patch_topology_kind`
/// certifies for the chain of `base_id` in a ESDL blob (the last chain of
/// that base, as a scene build keeps it), or `None`.
#[pyfunction]
pub(crate) fn _primitive_patch_topology(
    delta_bytes: &[u8],
    base_id: u32,
) -> PyResult<Option<&'static str>> {
    let delta = eas3l_esdl::decode_scene_delta(delta_bytes)
        .map_err(|e| PyValueError::new_err(format!("decode failed: {e}")))?;
    let raw = delta
        .dirty
        .iter()
        .rev()
        .find(|chain| chain.base == ObjectId(base_id))
        .ok_or_else(|| PyValueError::new_err(format!("no chain for base {base_id}")))?;
    Ok(eas3l_compile::primitive_patch_topology_kind(
        &eas3l_compile::build_chain(raw),
    ))
}
