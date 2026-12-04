// See py_evaluator.rs for the same allow-block; PyO3 macros expand to
// signatures clippy can't usefully audit.
#![allow(clippy::useless_conversion, unexpected_cfgs)]

use pyo3::prelude::*;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use eas3l_kernel::meshing::mesher::{
    marching_cubes_chunk as mesh_chunk, marching_cubes_from_grid as mesh_uniform_grid,
    AdaptiveDualContouringMesher, ChunkLayout, DualContouringMesher, MarchingCubesMesher,
    MeshOutput,
};
use eas3l_kernel::meshing::MeshField;

use crate::py_evaluator::{FieldUnion, SDFEvaluator};
use crate::py_progress::ProgressReporter;

// ---------------------------------------------------------------------------
// Helper: convert MeshOutput -> flat Blender-ready arrays (runs GIL-free)
// ---------------------------------------------------------------------------

/// Optionally apply a 4x4 affine transform to flat f32 vertices,
/// then return Blender-ready arrays.
///
/// Vertices are already flat f32 (xyz interleaved) from the core mesher.
/// Without transform: zero-copy pass-through.
fn mesh_to_flat_arrays(
    mesh: MeshOutput,
    transform: Option<[[f64; 4]; 4]>,
) -> (Vec<f32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let flat_verts = if let Some(m) = transform {
        let mut out = Vec::with_capacity(mesh.vertices.len());
        for chunk in mesh.vertices.as_chunks::<3>().0 {
            let (x, y, z) = (chunk[0] as f64, chunk[1] as f64, chunk[2] as f64);
            out.push((m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) as f32);
            out.push((m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) as f32);
            out.push((m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) as f32);
        }
        out
    } else {
        mesh.vertices // zero-copy: already flat f32
    };

    (
        flat_verts,
        mesh.face_indices,
        mesh.loop_starts,
        mesh.face_sizes,
    )
}

/// Wrap pre-computed flat arrays as numpy arrays for Python.
fn flat_arrays_to_py<'py>(
    py: Python<'py>,
    flat: (Vec<f32>, Vec<i32>, Vec<i32>, Vec<i32>),
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    Ok((
        PyArray1::from_vec(py, flat.0),
        PyArray1::from_vec(py, flat.1),
        PyArray1::from_vec(py, flat.2),
        PyArray1::from_vec(py, flat.3),
    ))
}

/// The marching-cubes mesh of a compiled field at `resolution` over its bounds, as
/// `MarchingCubes.generate_mesh` makes it. A field with no bounds has no surface.
pub(crate) fn compiled_field_mesh<'py>(
    py: Python<'py>,
    evaluator: &SDFEvaluator,
    bounds: Option<[[f64; 3]; 2]>,
    resolution: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let Some([minimum, maximum]) = bounds else {
        return flat_arrays_to_py(py, (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    };
    let mesher = MarchingCubesMesher::new(evaluator.inner(), resolution);
    let reporter = ProgressReporter::new(None, Arc::new(AtomicBool::new(false)));
    let flat = py
        .detach(|| {
            mesher
                .try_generate(minimum, maximum, &reporter)
                .map(|mesh| mesh_to_flat_arrays(mesh, None))
        })
        .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;
    flat_arrays_to_py(py, flat)
}

/// Extract a 4x4 matrix from an optional numpy array before releasing the GIL.
fn extract_matrix4(arr: &Option<PyReadonlyArray2<'_, f64>>) -> PyResult<Option<[[f64; 4]; 4]>> {
    match arr {
        None => Ok(None),
        Some(a) => {
            let shape = a.shape();
            if shape != [4, 4] {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "transform must be 4x4, got {:?}",
                    shape
                )));
            }
            let s = crate::py_types::c_order_slice(a).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "transform array must be C-contiguous",
                )
            })?;
            Ok(Some([
                [s[0], s[1], s[2], s[3]],
                [s[4], s[5], s[6], s[7]],
                [s[8], s[9], s[10], s[11]],
                [s[12], s[13], s[14], s[15]],
            ]))
        }
    }
}

/// The field a mesher is built over: one evaluator, or several as one solid.
fn mesh_field(evaluator: &Bound<'_, PyAny>) -> PyResult<Arc<dyn MeshField>> {
    if let Ok(single) = evaluator.cast::<SDFEvaluator>() {
        return Ok(single.get().inner());
    }
    if let Ok(union) = evaluator.cast::<FieldUnion>() {
        return Ok(union.get().field());
    }
    Err(PyTypeError::new_err(
        "a mesher takes an SDFEvaluator or a FieldUnion",
    ))
}

// ===========================================================================
// MarchingCubes
// ===========================================================================

/// Match the addon's established Marching Cubes safety ceiling. A 1025^3
/// `f32` input at the upper bound already occupies roughly 4 GiB, so accepting
/// larger resolutions across Python would turn a typo into process death.
const GRID_MC_MAX_RESOLUTION: usize = 1024;

fn validate_grid_request(
    values: &[f32],
    bbox_min: &[f64; 3],
    bbox_max: &[f64; 3],
    resolution: usize,
) -> PyResult<()> {
    if !(1..=GRID_MC_MAX_RESOLUTION).contains(&resolution) {
        return Err(PyValueError::new_err(format!(
            "resolution must be in 1..={GRID_MC_MAX_RESOLUTION}, got {resolution}"
        )));
    }

    let n = resolution + 1;
    let expected = n * n * n;
    if values.len() != expected {
        return Err(PyValueError::new_err(format!(
            "values must contain exactly (resolution + 1)^3 = {expected} samples, got {}",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "values must contain only finite samples",
        ));
    }

    for axis in 0..3 {
        let lo = bbox_min[axis];
        let hi = bbox_max[axis];
        let extent = hi - lo;
        if !lo.is_finite() || !hi.is_finite() || !extent.is_finite() || extent <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "bbox must be finite and strictly increasing on every axis; axis {axis} is [{lo}, {hi}]"
            )));
        }
    }

    Ok(())
}

/// Triangulate a pre-sampled uniform scalar grid without evaluating an SDF.
///
/// `values` is a flat `float32` array with `(resolution + 1)^3` entries in
/// x-major order. The bounding box names the exact first and last grid points;
/// it is not automatically expanded. The return tuple matches
/// `MarchingCubes.generate_mesh`: `(vertices, face_indices, loop_starts,
/// face_sizes)`.
#[pyfunction]
#[pyo3(signature = (values, bbox_min, bbox_max, resolution, progress_callback=None, transform=None))]
pub fn marching_cubes_from_grid<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f32>,
    bbox_min: PyReadonlyArray1<'py, f64>,
    bbox_max: PyReadonlyArray1<'py, f64>,
    resolution: usize,
    progress_callback: Option<Py<PyAny>>,
    transform: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let bmin = array3_from_numpy(&bbox_min)?;
    let bmax = array3_from_numpy(&bbox_max)?;
    let mat = extract_matrix4(&transform)?;
    let samples = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values array must be C-contiguous"))?;
    validate_grid_request(samples, &bmin, &bmax, resolution)?;

    // The readonly NumPy owner remains alive for the duration of this call,
    // matching SDFEvaluator.evaluate's borrowed-array detach pattern. Avoid a
    // second full-grid allocation while releasing the GIL for triangulation.
    let reporter = ProgressReporter::new(progress_callback, Arc::new(AtomicBool::new(false)));
    let flat = py.detach(|| {
        let mesh = mesh_uniform_grid(samples, bmin, bmax, resolution, &reporter);
        mesh_to_flat_arrays(mesh, mat)
    });

    flat_arrays_to_py(py, flat)
}

fn usize3_from_py(name: &str, value: (u32, u32, u32)) -> [usize; 3] {
    let _ = name;
    [value.0 as usize, value.1 as usize, value.2 as usize]
}

/// Triangulate ONE chunk of a global uniform lattice (cached viewport mesh).
///
/// `values` is a flat `float32` block in x-major order with `dims` samples per
/// axis, INCLUDING the gradient halo. `block_base` is the global sample index
/// of the block's local `(0, 0, 0)`; `owned_lo` and `owned_cells` name the
/// cells this chunk exclusively triangulates. Vertex positions are derived
/// from the global index, so two chunks meeting on a shared sample plane
/// produce byte-identical vertices and normals.
///
/// Returns `(vertices, normals, indices, surface_cells)` in WORLD space, with
/// `vertices`/`normals` interleaved xyz and `indices` triangle triples. An
/// empty result is valid: the chunk simply holds no surface.
#[pyfunction]
#[pyo3(signature = (values, dims, origin, spacing, block_base, owned_lo, owned_cells, progress_callback=None))]
#[allow(clippy::too_many_arguments)]
pub fn marching_cubes_chunk<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f32>,
    dims: (u32, u32, u32),
    origin: PyReadonlyArray1<'py, f64>,
    spacing: f64,
    block_base: (u32, u32, u32),
    owned_lo: (u32, u32, u32),
    owned_cells: (u32, u32, u32),
    progress_callback: Option<Py<PyAny>>,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    u32,
)> {
    let layout = ChunkLayout {
        dims: usize3_from_py("dims", dims),
        block_base: usize3_from_py("block_base", block_base),
        owned_lo: usize3_from_py("owned_lo", owned_lo),
        owned_cells: usize3_from_py("owned_cells", owned_cells),
        origin: array3_from_numpy(&origin)?,
        spacing,
    };
    if !layout.is_valid() {
        return Err(PyValueError::new_err(
            "chunk layout is degenerate: owned cells plus their halo must fit \
             inside dims, and spacing/origin must be finite and positive",
        ));
    }
    let samples = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values array must be C-contiguous"))?;
    let expected = layout.dims[0] * layout.dims[1] * layout.dims[2];
    if samples.len() != expected {
        return Err(PyValueError::new_err(format!(
            "values must contain exactly dims.x*dims.y*dims.z = {expected} samples, got {}",
            samples.len()
        )));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "values must contain only finite samples",
        ));
    }

    let reporter = ProgressReporter::new(progress_callback, Arc::new(AtomicBool::new(false)));
    let mesh = py.detach(|| mesh_chunk(samples, layout, &reporter));
    Ok((
        PyArray1::from_vec(py, mesh.vertices),
        PyArray1::from_vec(py, mesh.normals),
        PyArray1::from_vec(py, mesh.indices),
        mesh.surface_cells,
    ))
}

#[pyclass(name = "MarchingCubes", frozen)]
pub struct MarchingCubes {
    inner: MarchingCubesMesher,
    cancelled: Arc<AtomicBool>,
}

impl MarchingCubes {
    fn over(field: Arc<dyn MeshField>, resolution: Option<usize>) -> Self {
        Self {
            inner: MarchingCubesMesher::for_field(field, resolution.unwrap_or(128)),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[pymethods]
impl MarchingCubes {
    #[new]
    #[pyo3(signature = (evaluator, resolution=None))]
    fn new(evaluator: &Bound<'_, PyAny>, resolution: Option<usize>) -> PyResult<Self> {
        Ok(Self::over(mesh_field(evaluator)?, resolution))
    }

    #[pyo3(signature = (bbox_min, bbox_max, progress_callback=None, transform=None))]
    fn generate_mesh<'py>(
        &self,
        py: Python<'py>,
        bbox_min: PyReadonlyArray1<'py, f64>,
        bbox_max: PyReadonlyArray1<'py, f64>,
        progress_callback: Option<Py<PyAny>>,
        transform: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        // Keep this boundary consistent in all three meshers
        // (MarchingCubes / DualContouring / AdaptiveDualContouring) — change all
        // three together. Deliberately NOT factored into a shared helper: the
        // three `inner` types share no `generate` trait, so a helper needs a
        // 7-parameter generic with `Ungil + Send` bounds threaded through
        // `py.detach`, whose signature costs as many lines as the three bodies
        // save, while being harder to read.
        let bmin = array3_from_numpy(&bbox_min)?;
        let bmax = array3_from_numpy(&bbox_max)?;
        let mat = extract_matrix4(&transform)?;

        self.cancelled.store(false, Ordering::Relaxed);
        let reporter = ProgressReporter::new(progress_callback, self.cancelled.clone());

        let flat = py
            .detach(|| {
                self.inner
                    .try_generate(bmin, bmax, &reporter)
                    .map(|mesh| mesh_to_flat_arrays(mesh, mat))
            })
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;

        flat_arrays_to_py(py, flat)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn __repr__(&self) -> String {
        format!("MarchingCubes(resolution={})", self.inner.resolution())
    }
}

// ===========================================================================
// DualContouring
// ===========================================================================

#[pyclass(name = "DualContouring", frozen)]
pub struct DualContouring {
    inner: DualContouringMesher,
    cancelled: Arc<AtomicBool>,
}

impl DualContouring {
    fn over(field: Arc<dyn MeshField>, resolution: Option<usize>) -> Self {
        Self {
            inner: DualContouringMesher::for_field(field, resolution.unwrap_or(128)),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[pymethods]
impl DualContouring {
    #[new]
    #[pyo3(signature = (evaluator, resolution=None))]
    fn new(evaluator: &Bound<'_, PyAny>, resolution: Option<usize>) -> PyResult<Self> {
        Ok(Self::over(mesh_field(evaluator)?, resolution))
    }

    #[pyo3(signature = (bbox_min, bbox_max, progress_callback=None, transform=None))]
    fn generate_mesh<'py>(
        &self,
        py: Python<'py>,
        bbox_min: PyReadonlyArray1<'py, f64>,
        bbox_max: PyReadonlyArray1<'py, f64>,
        progress_callback: Option<Py<PyAny>>,
        transform: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        // Keep this boundary consistent in all three meshers
        // (MarchingCubes / DualContouring / AdaptiveDualContouring) — change all
        // three together. Deliberately NOT factored into a shared helper: the
        // three `inner` types share no `generate` trait, so a helper needs a
        // 7-parameter generic with `Ungil + Send` bounds threaded through
        // `py.detach`, whose signature costs as many lines as the three bodies
        // save, while being harder to read.
        let bmin = array3_from_numpy(&bbox_min)?;
        let bmax = array3_from_numpy(&bbox_max)?;
        let mat = extract_matrix4(&transform)?;

        self.cancelled.store(false, Ordering::Relaxed);
        let reporter = ProgressReporter::new(progress_callback, self.cancelled.clone());

        let flat = py
            .detach(|| {
                self.inner
                    .try_generate(bmin, bmax, &reporter)
                    .map(|mesh| mesh_to_flat_arrays(mesh, mat))
            })
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;

        flat_arrays_to_py(py, flat)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn __repr__(&self) -> String {
        format!("DualContouring(resolution={})", self.inner.resolution())
    }
}

// ===========================================================================
// AdaptiveDualContouring
// ===========================================================================

#[pyclass(name = "AdaptiveDualContouring", frozen)]
pub struct AdaptiveDualContouring {
    inner: AdaptiveDualContouringMesher,
    cancelled: Arc<AtomicBool>,
}

impl AdaptiveDualContouring {
    fn over(
        field: Arc<dyn MeshField>,
        resolution: Option<usize>,
        adaptive_depth: Option<usize>,
        feature_angle: Option<f64>,
    ) -> Self {
        Self {
            inner: AdaptiveDualContouringMesher::for_field(
                field,
                resolution.unwrap_or(64),
                adaptive_depth.unwrap_or(2),
                feature_angle.unwrap_or(30.0),
            ),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[pymethods]
impl AdaptiveDualContouring {
    #[new]
    #[pyo3(signature = (evaluator, resolution=None, adaptive_depth=None, feature_angle=None))]
    fn new(
        evaluator: &Bound<'_, PyAny>,
        resolution: Option<usize>,
        adaptive_depth: Option<usize>,
        feature_angle: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self::over(
            mesh_field(evaluator)?,
            resolution,
            adaptive_depth,
            feature_angle,
        ))
    }

    #[pyo3(signature = (bbox_min, bbox_max, progress_callback=None, transform=None))]
    fn generate_mesh<'py>(
        &self,
        py: Python<'py>,
        bbox_min: PyReadonlyArray1<'py, f64>,
        bbox_max: PyReadonlyArray1<'py, f64>,
        progress_callback: Option<Py<PyAny>>,
        transform: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        // Keep this boundary consistent in all three meshers
        // (MarchingCubes / DualContouring / AdaptiveDualContouring) — change all
        // three together. Deliberately NOT factored into a shared helper: the
        // three `inner` types share no `generate` trait, so a helper needs a
        // 7-parameter generic with `Ungil + Send` bounds threaded through
        // `py.detach`, whose signature costs as many lines as the three bodies
        // save, while being harder to read.
        let bmin = array3_from_numpy(&bbox_min)?;
        let bmax = array3_from_numpy(&bbox_max)?;
        let mat = extract_matrix4(&transform)?;

        self.cancelled.store(false, Ordering::Relaxed);
        let reporter = ProgressReporter::new(progress_callback, self.cancelled.clone());

        let flat = py
            .detach(|| {
                self.inner
                    .try_generate(bmin, bmax, &reporter)
                    .map(|mesh| mesh_to_flat_arrays(mesh, mat))
            })
            .map_err(|issue| crate::py_sketch_common::error(py, issue.code(), issue))?;

        flat_arrays_to_py(py, flat)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn __repr__(&self) -> String {
        format!(
            "AdaptiveDualContouring(resolution={})",
            self.inner.resolution()
        )
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn array3_from_numpy(arr: &PyReadonlyArray1<'_, f64>) -> PyResult<[f64; 3]> {
    let slice = arr.as_slice().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>("array must be C-contiguous")
    })?;
    if slice.len() != 3 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "expected array of length 3",
        ));
    }
    Ok([slice[0], slice[1], slice[2]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::PyArrayMethods;

    fn refusing_evaluator() -> SDFEvaluator {
        use eas3l_kernel::{modeling::*, CpuCompileOptions, CpuInputs};
        use eas3l_sdf::evaluator::{
            Instruction, PrimitiveMirror, SDFEvaluator as CoreEvaluator, OP_EVAL_PRIM,
            OP_FRAME_ENTER, OP_FRAME_EXIT, OP_TWIST,
        };
        let shape = Shape::new(ShapeDescription {
            version: 1,
            output_id: "sphere".into(),
            nodes: vec![Node {
                id: "sphere".into(),
                op: Operation::Primitive {
                    primitive: PrimitiveSpec::sphere(0.5),
                },
            }],
        })
        .unwrap();
        let compiled = shape
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        let frame = PrimitiveMirror {
            origin: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        };
        let mut twist = frame.clone();
        twist.flags = 2;
        twist.blend_radius = 1.0e300;
        let warp = Instruction {
            op: OP_TWIST,
            idx: 1,
            ..Default::default()
        };
        let core = CoreEvaluator::try_new_with_instructions(
            compiled.evaluator.primitives.clone(),
            vec![
                Instruction {
                    op: OP_FRAME_ENTER,
                    idx: 0,
                    pad0: 4,
                    ..Default::default()
                },
                warp.clone(),
                warp,
                Instruction {
                    op: OP_EVAL_PRIM,
                    idx: 0,
                    ..Default::default()
                },
                Instruction {
                    op: OP_FRAME_EXIT,
                    idx: 0,
                    pad0: 4,
                    ..Default::default()
                },
            ],
            vec![frame, twist],
        )
        .unwrap();
        SDFEvaluator::from_cpu(eas3l_compile::cpu::CpuEvaluator::new(core))
    }

    #[test]
    fn all_python_meshers_return_structured_query_errors_without_panicking() {
        Python::initialize();
        Python::attach(|py| {
            py.import("numpy")
                .expect("this boundary gate requires the full NumPy test runtime");
            let field = refusing_evaluator();
            let expected = field
                .inner()
                .try_evaluate_single_exact([1.0, 0.0, 0.0])
                .unwrap_err();
            let mc = MarchingCubes::over(field.inner(), Some(8));
            let dc = DualContouring::over(field.inner(), Some(8));
            let adaptive =
                AdaptiveDualContouring::over(field.inner(), Some(8), Some(1), Some(30.0));
            let minimum = PyArray1::from_vec(py, vec![-1.0; 3]);
            let maximum = PyArray1::from_vec(py, vec![1.0; 3]);
            for method in 0..3 {
                for _ in 0..2 {
                    let result = match method {
                        0 => {
                            mc.generate_mesh(py, minimum.readonly(), maximum.readonly(), None, None)
                        }
                        1 => {
                            dc.generate_mesh(py, minimum.readonly(), maximum.readonly(), None, None)
                        }
                        _ => adaptive.generate_mesh(
                            py,
                            minimum.readonly(),
                            maximum.readonly(),
                            None,
                            None,
                        ),
                    };
                    let issue =
                        result.expect_err("a failed native query must not return mesh arrays");
                    assert!(issue.is_instance_of::<PyValueError>(py));
                    assert_eq!(
                        issue
                            .value(py)
                            .getattr("code")
                            .unwrap()
                            .extract::<String>()
                            .unwrap(),
                        expected.code()
                    );
                    assert_eq!(
                        issue.value(py).str().unwrap().to_str().unwrap(),
                        expected.to_string()
                    );
                }
            }
        });
    }

    #[test]
    fn grid_request_validation_accepts_well_formed_input() {
        let values = vec![1.0f32; 27];
        assert!(validate_grid_request(&values, &[0.0; 3], &[1.0; 3], 2).is_ok());
    }

    #[test]
    fn grid_request_validation_rejects_invalid_inputs() {
        let values = vec![1.0f32; 8];
        assert!(validate_grid_request(&values, &[0.0; 3], &[1.0; 3], 0).is_err());
        assert!(
            validate_grid_request(&values, &[0.0; 3], &[1.0; 3], GRID_MC_MAX_RESOLUTION + 1,)
                .is_err()
        );
        assert!(validate_grid_request(&values[..7], &[0.0; 3], &[1.0; 3], 1).is_err());

        let mut non_finite_values = values.clone();
        non_finite_values[3] = f32::NAN;
        assert!(validate_grid_request(&non_finite_values, &[0.0; 3], &[1.0; 3], 1,).is_err());
        assert!(validate_grid_request(&values, &[0.0, 0.0, f64::NAN], &[1.0; 3], 1).is_err());
        assert!(
            validate_grid_request(&values, &[-f64::MAX, 0.0, 0.0], &[f64::MAX, 1.0, 1.0], 1,)
                .is_err()
        );
        assert!(validate_grid_request(&values, &[0.0, 0.0, 1.0], &[1.0, 1.0, 0.0], 1,).is_err());
    }

    #[test]
    fn python_grid_boundary_reports_shape_errors_as_value_error() {
        Python::initialize();
        Python::attach(|py| {
            // The minimal Rust test interpreter used by cross-build jobs does
            // not necessarily have NumPy installed. Exercise the real PyO3
            // boundary wherever its runtime dependency is available.
            if py.import("numpy").is_err() {
                return;
            }
            let values = PyArray1::from_vec(py, vec![1.0f32; 7]);
            let bbox_min = PyArray1::from_vec(py, vec![0.0f64; 3]);
            let bbox_max = PyArray1::from_vec(py, vec![1.0f64; 3]);

            let result = marching_cubes_from_grid(
                py,
                values.readonly(),
                bbox_min.readonly(),
                bbox_max.readonly(),
                1,
                None,
                None,
            );
            let error = match result {
                Ok(_) => panic!("wrong grid length unexpectedly succeeded"),
                Err(error) => error,
            };
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
