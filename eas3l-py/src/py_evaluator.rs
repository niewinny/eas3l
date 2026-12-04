// PyO3's ``#[pymethods]`` / ``#[pyfunction]`` macros expand to
// signatures that internally ``.into()`` a ``PyErr`` into itself —
// clippy's ``useless_conversion`` lint fires on every method as a
// result. The lint applies to macro-generated code we don't own, so
// silence it at module scope rather than every signature. Same for
// ``too_many_arguments`` (PyO3 free functions don't compose into a
// builder pattern) and the cosmetic ``unexpected_cfgs`` from PyO3's
// internal feature-cfg checks.
#![allow(clippy::useless_conversion, unexpected_cfgs)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use std::sync::Arc;

use eas3l_compile::ir::{ScopeEntry, ScopeKind};
use eas3l_kernel::cpu::{
    prepare_esdl, CompiledCpuChain, CpuCompileError, CpuCompileOptions, CpuErrorKind, CpuEsdlError,
    CpuEvaluator, CpuInputs, CurveInputs,
};
use eas3l_kernel::meshing::{FieldUnion as CoreFieldUnion, MeshField};
use eas3l_model::ObjectId;
use eas3l_sdf::evaluator::SDFEvaluator as CoreEvaluator;

use crate::py_types::{
    extract_checked_instructions, extract_checked_mirrors, extract_curve_faces,
    extract_instruction_mirrors, extract_instructions, extract_primitives, is_new_tape,
};

/// Preserve the existing Python exception categories at the FFI boundary.
fn cpu_error_to_py(error: CpuCompileError) -> PyErr {
    classified_cpu_error_to_py(error.kind(), error.to_string())
}

fn cpu_esdl_error_to_py(error: CpuEsdlError) -> PyErr {
    classified_cpu_error_to_py(error.kind(), error.to_string())
}

fn classified_cpu_error_to_py(kind: CpuErrorKind, message: String) -> PyErr {
    match kind {
        CpuErrorKind::InvalidInput | CpuErrorKind::MissingPayload => PyValueError::new_err(message),
        CpuErrorKind::UnsupportedGeometry | CpuErrorKind::Capacity | CpuErrorKind::Build => {
            crate::ArmesherError::new_err(message)
        }
    }
}

/// `ScopeEntry` → a Python dict matching the OLD v3 `instruction_mirrors` entry
/// shape `convert/build.py::extract_array_copies` consumes (`is_array` /
/// `is_circle_array` / `is_deform` flags + `flags`=count + geometry). Lets
/// convert re-source array-instancing off the Rust-derived scope table instead
/// of the Python `compile_instructions` output (now deleted along with modifier_tree).
fn scope_to_pydict<'py>(py: Python<'py>, s: &ScopeEntry) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("is_array", matches!(s.kind, ScopeKind::Array))?;
    d.set_item("is_circle_array", matches!(s.kind, ScopeKind::CircleArray))?;
    d.set_item(
        "is_deform",
        matches!(
            s.kind,
            ScopeKind::Twist
                | ScopeKind::Taper
                | ScopeKind::Bend
                | ScopeKind::Revolve
                | ScopeKind::Elongate
                | ScopeKind::Lattice
        ),
    )?;
    // Bisect parks a plane frame in the slot table — it replicates nothing;
    // consumers that treat "no flag" as mirror must skip these entries.
    d.set_item("is_bisect", matches!(s.kind, ScopeKind::Bisect))?;
    if let ScopeKind::FieldFrame {
        modifier_index,
        copy_index,
    } = s.kind
    {
        d.set_item("is_field_frame", true)?;
        d.set_item("modifier_index", modifier_index)?;
        d.set_item("copy_index", copy_index)?;
    }
    d.set_item("flags", s.flags)?;
    d.set_item("flip_flags", s.flip_flags)?;
    d.set_item("origin", s.origin.to_vec())?;
    d.set_item("axis_x", s.axis_x.to_vec())?;
    d.set_item("axis_y", s.axis_y.to_vec())?;
    d.set_item("axis_z", s.axis_z.to_vec())?;
    d.set_item("blend_radius", f64::from(s.blend_radius))?;
    d.set_item("array_smooth", f64::from(s.array_smooth))?;
    Ok(d)
}

/// Python-visible SDF evaluator.
///
/// Wraps `eas3l_sdf::evaluator::SDFEvaluator` behind an `Arc` so it can be
/// cheaply shared with mesher objects.
#[pyclass(name = "SDFEvaluator", frozen)]
pub struct SDFEvaluator {
    inner: CpuEvaluator,
}

impl SDFEvaluator {
    /// Preserve the existing evaluator wrapper for direct native compilation.
    pub(crate) fn from_cpu(inner: CpuEvaluator) -> Self {
        Self { inner }
    }

    /// Borrow the inner evaluator (used by mesher wrappers).
    pub fn inner(&self) -> Arc<CoreEvaluator> {
        self.inner.core().clone()
    }
}

/// Validate an `(N, 3)` f64 numpy array and view it as `&[[f64; 3]]`.
///
/// Written out four times in this file before, cast and
/// both error messages included. The lifetime is what makes one helper safe:
/// `PyReadonlyArray2::as_slice` borrows from `&self`, so taking `&'a points` and
/// returning `&'a [[f64; 3]]` ties the view to the CALLER's `points` binding —
/// exactly the invariant each inline copy relied on. The array therefore outlives
/// every use of the returned slice, including the `py.detach` closures that
/// capture it.
fn points_as_triples<'a>(points: &'a PyReadonlyArray2<'_, f64>) -> PyResult<&'a [[f64; 3]]> {
    let shape = points.shape();
    if shape[1] != 3 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "points must have shape (N, 3)",
        ));
    }
    let slice = crate::py_types::c_order_slice(points).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>("points array must be C-contiguous")
    })?;
    // A contiguous (N, 3) array is exactly 3N values, so the checked cast
    // yields N rows; it cannot fail on a shape that passed the check above.
    Ok(bytemuck::cast_slice(slice))
}

#[pymethods]
impl SDFEvaluator {
    /// Create a new SDF evaluator over an explicit tape, which the flat register
    /// VM walks (the byte-mirror of the GPU's `vmWalk`). New-op tapes always use
    /// checked CPU admission, even with an omitted (empty) scope table.
    #[new]
    #[pyo3(signature = (primitives, instructions, instruction_mirrors=None))]
    fn new(
        primitives: &Bound<'_, PyList>,
        instructions: &Bound<'_, PyList>,
        instruction_mirrors: Option<&Bound<'_, PyList>>,
    ) -> PyResult<Self> {
        let prims = extract_primitives(primitives)?;
        if instructions.is_empty() {
            return Err(PyValueError::new_err(
                "SDFEvaluator needs an instruction tape: use SDFEvaluator.from_esdl for a scene",
            ));
        }
        let evaluator = if is_new_tape(instructions)? {
            let instrs = extract_checked_instructions(instructions)?;
            let mirrors = instruction_mirrors
                .map(extract_checked_mirrors)
                .transpose()?
                .unwrap_or_default();
            CoreEvaluator::try_new_with_instructions(prims, instrs, mirrors).map_err(|issue| {
                crate::py_sketch_common::error(primitives.py(), issue.code(), issue)
            })?
        } else {
            let instrs = extract_instructions(instructions)?;
            let mirrors = instruction_mirrors
                .map(extract_instruction_mirrors)
                .transpose()?
                .unwrap_or_default();
            if instrs.iter().any(|ins| {
                ins.op == eas3l_schema::opcodes::OP_TAPER
                    && mirrors
                        .get(ins.idx)
                        .is_some_and(|entry| entry.flip_flags == 1)
            }) {
                return Err(PyValueError::new_err(
                    "unresolved Taper AUTO_BOUNDS payload: use SDFEvaluator.from_esdl",
                ));
            }
            CoreEvaluator::try_new_with_instructions(prims, instrs, mirrors).map_err(|issue| {
                crate::py_sketch_common::error(primitives.py(), issue.code(), issue)
            })?
        };

        Ok(Self {
            inner: CpuEvaluator::new(evaluator),
        })
    }

    /// Compile ESDL21 through the shared headless Rust compiler.
    ///
    /// With no curve_data, rows come from the selected raw chain's splines.
    /// An explicit list overrides rows by primitive order; None/short entries
    /// suppress fallback. mesh_grids supplies flat float32 NumPy payloads keyed
    /// by the selected chain's grid hashes.
    ///
    /// strip_arrays removes ARRAY modifiers before compilation. Returned scopes
    /// are this selected build's world scopes (stripped when requested).
    ///
    /// match_render compiles what the renderer draws: where an Array's copies
    /// are what the complete field cannot hold, the renderer's fold, which has
    /// the surface but not the distances away from it. Off, such a chain is
    /// refused with CAPACITY.
    #[staticmethod]
    #[pyo3(signature = (delta_bytes, base_id=None, curve_data=None, strip_arrays=false, mesh_grids=None, match_render=false))]
    fn from_esdl<'py>(
        py: Python<'py>,
        delta_bytes: &[u8],
        base_id: Option<u32>,
        curve_data: Option<&Bound<'py, PyList>>,
        strip_arrays: bool,
        mesh_grids: Option<&Bound<'py, PyDict>>,
        match_render: bool,
    ) -> PyResult<(Self, Option<[f64; 3]>, Option<[f64; 3]>, Bound<'py, PyList>)> {
        let prepared = py
            .detach(|| {
                prepare_esdl(
                    delta_bytes,
                    base_id.map(ObjectId),
                    CpuCompileOptions {
                        strip_arrays,
                        match_render,
                    },
                )
            })
            .map_err(cpu_esdl_error_to_py)?;

        let curves = if let Some(overrides) = curve_data {
            let mut rows = Vec::with_capacity(overrides.len().min(prepared.primitive_count()));
            for item in overrides.iter().take(prepared.primitive_count()) {
                rows.push(if item.is_none() {
                    None
                } else {
                    extract_curve_faces(item.cast::<PyDict>()?)?
                });
            }
            CurveInputs::Overrides(rows)
        } else {
            CurveInputs::RawSplines
        };

        // Keep all readonly NumPy guards alive while Rust borrows their slices.
        // Only payloads requested by the selected chain are extracted.
        let mut arrays = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for request in prepared.mesh_grid_requests() {
            if !seen.insert(request.hash) {
                continue;
            }
            let item = mesh_grids
                .and_then(|grids| grids.get_item(request.hash).transpose())
                .transpose()?
                .ok_or_else(|| {
                    cpu_error_to_py(CpuCompileError::MissingGrid {
                        prim_index: request.prim_index,
                        hash: request.hash,
                    })
                })?;
            let array: numpy::PyReadonlyArray1<f32> = item.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "from_esdl: mesh_grids[{}] must be a C-contiguous float32 array",
                    request.hash,
                ))
            })?;
            arrays.push((request.hash, array));
        }
        let mut payloads = std::collections::HashMap::new();
        for (hash, array) in &arrays {
            let data = array.as_slice().map_err(|_| {
                PyValueError::new_err(format!(
                    "from_esdl: mesh_grids[{hash}] must be C-contiguous"
                ))
            })?;
            payloads.insert(*hash, data);
        }
        let compiled = py
            .detach(move || {
                prepared.compile(CpuInputs {
                    curves,
                    mesh_grids: payloads,
                })
            })
            .map_err(cpu_error_to_py)?;
        let CompiledCpuChain {
            evaluator,
            bounds,
            world_scopes,
            ..
        } = compiled;
        let (bbox_min, bbox_max) = crate::py_types::split_surface_bounds(bounds);
        let scopes = PyList::empty(py);
        for scope in &world_scopes {
            scopes.append(scope_to_pydict(py, scope)?)?;
        }
        Ok((Self::from_cpu(evaluator), bbox_min, bbox_max, scopes))
    }

    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let point_slice = points_as_triples(&points)?;

        let inner = self.inner.core().clone();
        let result = py
            .detach(|| inner.try_evaluate(point_slice))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
        Ok(PyArray1::from_vec(py, result))
    }

    /// Cull-free batch eval (`evaluate_exact`): every prim contributes its
    /// true analytic field even far outside its envelope. The
    /// apply-modifiers grid bake needs this — its lattice necessarily
    /// extends past the prim envelopes (padding shell + rotated-AABB
    /// inflation), and the per-point cull of `evaluate` would poison those
    /// cells with the far sentinel.
    fn evaluate_exact<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let point_slice = points_as_triples(&points)?;

        let inner = self.inner.core().clone();
        let result = py
            .detach(|| inner.try_evaluate_exact(point_slice))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
        Ok(PyArray1::from_vec(py, result))
    }

    /// Authoring-only root blend query: `(N, 2)` rows contain the cull-free
    /// joined distance and signed operand balance. Their common zero set is
    /// the blend's middle curve. Compile through that one binary join.
    fn evaluate_blend_midpoint<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let point_slice = points_as_triples(&points)?;
        let n = point_slice.len();
        let inner = self.inner.core().clone();
        let result = py
            .detach(|| inner.try_evaluate_blend_midpoint(point_slice))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
        PyArray1::from_vec(py, result.into_flattened()).reshape([n, 2])
    }

    /// Per-vertex material colour via the lockstep colour VM — the byte-mirror
    /// of the GPU `vmWalk(VM_SHADE)`, so a baked colour attribute MATCHES the
    /// viewport (replacing convert's old decoupled-softmin approximation).
    ///
    /// When the evaluator was built by `from_esdl` and the chain carries a
    /// Mix-Shader overlay, the overlay is applied after the walk — the same
    /// `evalChainMaterial` post-pass the viewport runs (field distance →
    /// smoothstep → mix toward the Shader-B colour).
    ///
    /// :param points: ``(N, 3)`` f64 vertex positions.
    /// :param prim_colors: list of ``(r, g, b)`` per prim (the GPU vmColorTable).
    /// :param prim_blends: list of per-prim colour-blend reach (vmBlendTable).
    /// :return: flat f32 ``RGBA`` array of length ``N*4`` (A = 1).
    fn evaluate_colors<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        prim_colors: Vec<[f32; 3]>,
        prim_blends: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let point_slice = points_as_triples(&points)?;

        let evaluator = self.inner.clone();
        let rgba = py
            .detach(|| evaluator.try_evaluate_colors(point_slice, &prim_colors, &prim_blends))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
        // `[f32; 4]` rows reinterpreted as the flat RGBA run in place — no
        // second N*16 B buffer.
        Ok(PyArray1::from_vec(py, rgba.into_flattened()))
    }

    #[pyo3(signature = (points, eps=None))]
    fn gradient<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        eps: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let eps = eps.unwrap_or(0.001);
        let point_slice = points_as_triples(&points)?;
        let n = point_slice.len();

        let inner = self.inner.core().clone();
        let result = py
            .detach(|| inner.try_gradient(point_slice, eps))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;

        // Rows reinterpreted as the flat xyz run in place (no N*24 B copy).
        let array = PyArray1::from_vec(py, result.into_flattened());
        array.reshape([n, 3])
    }

    fn __repr__(&self) -> String {
        format!("SDFEvaluator(primitives={})", self.inner.primitives.len())
    }

    fn evaluate_single(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<f64> {
        self.inner
            .try_evaluate_single(point)
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))
    }
}

/// Several evaluators as the one solid they make together.
///
/// Its distance is the least of theirs, so a shape that two of them both
/// hold is in its surface once. A mesher takes it where it takes an
/// evaluator (`MarchingCubes`, `DualContouring`, `AdaptiveDualContouring`).
#[pyclass(name = "FieldUnion", frozen)]
pub struct FieldUnion {
    inner: Arc<CoreFieldUnion>,
}

impl FieldUnion {
    /// The field, for a mesher wrapper.
    pub fn field(&self) -> Arc<CoreFieldUnion> {
        self.inner.clone()
    }
}

#[pymethods]
impl FieldUnion {
    #[new]
    fn new(evaluators: Vec<Bound<'_, SDFEvaluator>>) -> Self {
        let parts = evaluators
            .iter()
            .map(|evaluator| evaluator.get().inner())
            .collect();
        Self {
            inner: Arc::new(CoreFieldUnion::new(parts)),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.parts().len()
    }

    /// Cull-free distances of the union at `(N, 3)` points.
    fn evaluate_exact<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let point_slice = points_as_triples(&points)?;

        let inner = self.inner.clone();
        let result = py
            .detach(|| inner.try_evaluate_exact(point_slice))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
        Ok(PyArray1::from_vec(py, result))
    }

    /// Central-difference gradients of the union at `(N, 3)` points.
    #[pyo3(signature = (points, eps=None))]
    fn gradient<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        eps: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let eps = eps.unwrap_or(0.001);
        let point_slice = points_as_triples(&points)?;
        let n = point_slice.len();

        let inner = self.inner.clone();
        let result = py
            .detach(|| inner.try_gradient(point_slice, eps))
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;

        let array = PyArray1::from_vec(py, result.into_flattened());
        array.reshape([n, 3])
    }

    fn __repr__(&self) -> String {
        format!("FieldUnion(parts={})", self.inner.parts().len())
    }
}

#[cfg(test)]
mod tests;
