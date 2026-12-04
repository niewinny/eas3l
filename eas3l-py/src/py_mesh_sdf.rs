// Same macro-generated-code lints as the sibling modules — see
// py_evaluator.rs for the rationale.
#![allow(clippy::useless_conversion, unexpected_cfgs)]

//! `eas3l_native.bake_mesh_sdf` — the mesh→SDF bake entry point.
//!
//! Pure CPU (rayon inside, GIL released), present on every wheel — it needs
//! no renderer, like the meshers. Python extracts the
//! triangle soup on the main thread (`mesh.vertices.foreach_get` /
//! `mesh.loop_triangles.foreach_get`) and calls this from a worker.

use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::panic::{catch_unwind, AssertUnwindSafe};

use eas3l_sdf::mesh_sdf::{bake_mesh_sdf_smooth, grid_geometry, BakeParams, MeshSdfError};

use crate::py_progress::ProgressReporter;
use crate::{panic_payload_to_string, ArmesherError};

/// The lattice `bake_mesh_sdf` would lay over an object-local bounding box,
/// WITHOUT baking: ``((nx, ny, nz), spacing)``.
///
/// The one formula (`eas3l_sdf::mesh_sdf::grid_geometry`), so the admission code
/// prices a grid from the arithmetic the bake itself runs.
///
/// PRICING THE RESULT — two different byte figures, do not confuse them:
///
/// * ``nx*ny*nz*4`` is the BAKED f32 payload (``bake_mesh_sdf``'s
///   ``grid``), what the host cache holds and the .blend blob compresses.
/// * ``nx*ny*nz*eas3l_native.MESH_GRID_POOL_BYTES_PER_SAMPLE`` (= 2, binary16
///   pairs) is what the GPU POOL holds. This docstring used to quote the
///   ``*4`` figure for the pool too, which over-prices VRAM by exactly 2x
///   and refuses bakes that fit — read the exported constant, never a
///   literal.
///
/// EXACTNESS depends on the box the CALLER passes as well as on shading,
/// and the callers pass three KINDS of box
/// (`eas3l_sdf::mesh_sdf::grid_geometry` carries the full account):
///
/// * Given the bounds of the EVALUATED vertices that will be handed to
///   ``bake_mesh_sdf`` — what the gating admission does, in
///   ``convert/to_sdf.py``'s ``execute`` via
///   ``sdf_cache.extract_mesh_arrays`` — the dims are EXACT for a
///   FLAT-shaded bake (``normals=None``), which samples those vertices as
///   given, and a close estimate but NOT a ceiling for a SMOOTH one: the
///   bake PN-tessellates first and takes its bounds from the curved result,
///   whose control points bulge off the hull passed here, so a smooth bake
///   can come out a cell or two per axis larger than the size the admission
///   admitted.
/// * Given Blender's ``obj.bound_box`` — the dialog rows, the object
///   panel's fit and the async re-bake gate, via
///   ``sdf_cache.bound_box_bounds`` — the dims are an estimate for EITHER
///   shading, flat included. Not for the reason once given here: that box
///   DOES track the evaluated mesh for mirror/array/bevel/solidify (probed
///   on Blender 5.3, 2026-09-01). Subsurf is the exception — ``bound_box``
///   keeps the un-subdivided cage, so it over-prices, which is the safe
///   direction.
/// * Given a box no MESH bake will ever see — ``ops/apply_modifiers.py``
///   prices its FIELD bake through here, from the local-frame domain
///   ``field_grid_domain`` derives, and then lays its own lattice inside
///   ``bake_field_grid`` (a numpy transcription of this formula) instead of
///   calling ``bake_mesh_sdf``. Shading does not enter; see
///   ``grid_geometry`` for the one box shape on which the two lattice
///   derivations disagree.
///
/// Raises ValueError for a resolution outside ``4..=1024``, padding under
/// the bake minimum, or a degenerate box.
#[pyfunction]
#[pyo3(signature = (bounds_min, bounds_max, resolution=128, padding=8))]
pub fn mesh_grid_dims(
    bounds_min: (f64, f64, f64),
    bounds_max: (f64, f64, f64),
    resolution: u32,
    padding: u32,
) -> PyResult<((u32, u32, u32), f64)> {
    let params = BakeParams {
        resolution,
        padding,
    };
    let g = grid_geometry(
        [bounds_min.0, bounds_min.1, bounds_min.2],
        [bounds_max.0, bounds_max.1, bounds_max.2],
        &params,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(((g.dims[0], g.dims[1], g.dims[2]), g.spacing))
}

/// Bake a triangle mesh into a signed-distance grid.
///
/// :param verts: ``(N, 3)`` f32 vertex positions in the mesh's LOCAL space.
/// :param tris: ``(M, 3)`` u32 triangle vertex indices
///     (``loop_triangles`` layout).
/// :param resolution: cells along the longest mesh-AABB axis (4..=1024).
/// :param padding: extra voxel layers on every side of the mesh AABB.
/// :param normals: optional ``(M*3, 3)`` f32 per-corner shading normals
///     (``loop_triangles.split_normals`` layout) — smooth shading: the near
///     field is measured along the interpolated corner normal, so
///     smooth-shaded meshes render smooth instead of faceted. None = exact
///     faceted field.
/// :param progress_callback: optional ``(progress: float, message: str)``
///     callable, invoked from worker threads (GIL re-acquired, 100 ms
///     debounced — the mesher contract). RAISING from it cancels the bake,
///     which then raises ``InterruptedError``.
/// :return: dict with ``grid`` (flat f32, x-fastest), ``dims`` (x, y, z),
///     ``origin`` (x, y, z), ``spacing``, ``hash`` (u64 — the grid's
///     identity for the resident pool / brick gates), and
///     ``winding_confidence`` (~1.0 = trustworthy sign; low values mean
///     mixed face orientation — tell the user to fix normals).
#[pyfunction]
#[pyo3(signature = (verts, tris, resolution=128, padding=8, normals=None, progress_callback=None))]
pub fn bake_mesh_sdf<'py>(
    py: Python<'py>,
    verts: PyReadonlyArray2<'py, f32>,
    tris: PyReadonlyArray2<'py, u32>,
    resolution: u32,
    padding: u32,
    normals: Option<PyReadonlyArray2<'py, f32>>,
    progress_callback: Option<pyo3::Py<pyo3::PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let vshape = verts.shape();
    if vshape.len() != 2 || vshape[1] != 3 {
        return Err(PyValueError::new_err("verts must have shape (N, 3)"));
    }
    let tshape = tris.shape();
    if tshape.len() != 2 || tshape[1] != 3 {
        return Err(PyValueError::new_err("tris must have shape (M, 3)"));
    }
    let n_tris = tshape[0];

    let v_slice = crate::py_types::c_order_slice(&verts)
        .ok_or_else(|| PyValueError::new_err("verts array must be C-contiguous"))?;
    let t_slice = crate::py_types::c_order_slice(&tris)
        .ok_or_else(|| PyValueError::new_err("tris array must be C-contiguous"))?;
    // A contiguous (N, 3) array is exactly 3N values, so each checked cast
    // yields N rows (`[T; 3]` shares `T`'s alignment: no alignment check).
    let vert_rows: &[[f32; 3]] = bytemuck::cast_slice(v_slice);
    let tri_rows: &[[u32; 3]] = bytemuck::cast_slice(t_slice);

    let params = BakeParams {
        resolution,
        padding,
    };

    // Input validation errors are the caller's bug → PyValueError; a panic
    // inside the bake is ours → ArmesherError (the fail-loud boundary
    // contract, same as from_esdl).
    let normal_rows: Option<&[[f32; 3]]> = match &normals {
        Some(arr) => {
            let shape = arr.shape();
            if shape.len() != 2 || shape[1] != 3 || shape[0] != n_tris * 3 {
                return Err(PyValueError::new_err(
                    "normals must have shape (3*M, 3) — one per triangle corner",
                ));
            }
            let sl = crate::py_types::c_order_slice(arr)
                .ok_or_else(|| PyValueError::new_err("normals array must be C-contiguous"))?;
            Some(bytemuck::cast_slice(sl))
        }
        None => None,
    };

    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reporter = ProgressReporter::new(progress_callback, cancelled.clone());
    let baked = catch_unwind(AssertUnwindSafe(|| {
        py.detach(|| bake_mesh_sdf_smooth(vert_rows, tri_rows, normal_rows, &params, &reporter))
    }))
    .map_err(|payload| {
        ArmesherError::new_err(format!(
            "bake_mesh_sdf panicked: {}",
            panic_payload_to_string(&payload)
        ))
    })?;

    let grid = baked.map_err(|e: MeshSdfError| match e {
        MeshSdfError::Cancelled => pyo3::exceptions::PyInterruptedError::new_err("bake cancelled"),
        other => PyValueError::new_err(other.to_string()),
    })?;

    let out = PyDict::new(py);
    out.set_item("dims", (grid.dims[0], grid.dims[1], grid.dims[2]))?;
    out.set_item("origin", (grid.origin[0], grid.origin[1], grid.origin[2]))?;
    out.set_item("spacing", grid.spacing)?;
    out.set_item("hash", grid.hash)?;
    out.set_item("winding_confidence", grid.winding_confidence)?;
    out.set_item("grid", PyArray1::from_vec(py, grid.data))?;
    Ok(out)
}
