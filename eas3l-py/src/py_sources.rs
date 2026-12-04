//! Immutable native source handles. Python supplies instructions and host data.

use eas3l_kernel::cpu::{CpuCompileOptions, CpuInputs};
use eas3l_kernel::model::SceneDelta;
use eas3l_kernel::modeling::sources::{
    build_path, prepare_profile_consumer_pose, query, resolve_source, resolve_source_with_assets,
    BuiltPath, GridAsset, PathQuery, PathSpec, ProfilePoseRequest, ResolvedSource, SourceAssets,
    SourceBounds, SourceControls, SourceQuery, SourceSpatialPacket, SourceSpec,
};
use eas3l_kernel::modeling::{Shape, ShapeDescription};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyType};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::py_evaluator::SDFEvaluator;
use crate::py_modeling::native_work;
use crate::py_sketch_common::{error, from_python};

type Point = (f64, f64, f64);

fn packet<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
    pythonize::pythonize(py, value).map_err(|issue| error(py, "SOURCE_RESULT", issue))
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct GridMetadata {
    hash: u64,
    dims: [u32; 3],
    origin: [f64; 3],
    spacing: f64,
    surface: SourceBounds,
}

#[derive(Clone)]
#[pyclass(
    name = "NativeGridAsset",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub(crate) struct NativeGridAsset {
    pub(crate) inner: Arc<GridAsset>,
}

impl NativeGridAsset {
    pub(crate) fn from_inner(inner: Arc<GridAsset>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl NativeGridAsset {
    #[classmethod]
    fn from_samples(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        samples: PyReadonlyArray1<'_, f32>,
        metadata: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let metadata: GridMetadata = from_python(metadata, "SOURCE_INPUT")?;
        let samples: Arc<[f32]> = Arc::from(samples.as_slice().map_err(|_| {
            error(
                py,
                "SOURCE_INPUT",
                "grid samples must be C-contiguous float32",
            )
        })?);
        let asset = native_work(py, move || {
            GridAsset::new(
                metadata.hash,
                metadata.dims,
                metadata.origin,
                metadata.spacing,
                samples,
                metadata.surface,
            )
        })?;
        Ok(Self::from_inner(Arc::new(asset)))
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
    #[getter]
    fn hash(&self) -> u64 {
        self.inner.hash
    }

    #[getter]
    fn sample_count(&self) -> usize {
        self.inner.samples.len()
    }

    fn with_surface(&self, py: Python<'_>, surface: &Bound<'_, PyAny>) -> PyResult<Self> {
        let surface: SourceBounds = from_python(surface, "SOURCE_INPUT")?;
        let asset = self.inner.clone();
        native_work(py, move || asset.with_surface(surface)).map(Self::from_inner)
    }
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(
            py,
            &serde_json::json!({"hash":self.inner.hash,"dims":self.inner.dims,
            "origin":self.inner.origin,"spacing":self.inner.spacing,"surface":self.inner.surface}),
        )
    }
    /// Explicit independent copy for host storage and legacy payload consumers.
    fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_vec(py, self.inner.samples.to_vec())
    }
}

#[derive(Clone)]
#[pyclass(
    name = "NativeSourceAssets",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub(crate) struct NativeSourceAssets {
    pub(crate) inner: Arc<SourceAssets>,
}

#[pymethods]
impl NativeSourceAssets {
    #[new]
    fn new(py: Python<'_>, entries: Vec<(String, Py<NativeGridAsset>)>) -> PyResult<Self> {
        let entries = entries
            .into_iter()
            .map(|(id, asset)| (id, asset.borrow(py).inner.clone()))
            .collect::<Vec<_>>();
        Ok(Self {
            inner: Arc::new(native_work(py, move || SourceAssets::new(entries))?),
        })
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
    #[getter]
    fn ids(&self) -> Vec<String> {
        self.inner.iter().map(|(id, _)| id.to_owned()).collect()
    }
    fn grid(&self, py: Python<'_>, id: &str) -> PyResult<NativeGridAsset> {
        self.inner
            .grid(id)
            .cloned()
            .map(NativeGridAsset::from_inner)
            .map_err(|issue| error(py, &issue.code, &issue.message))
    }
}

#[derive(Clone)]
#[pyclass(
    name = "NativeBuiltPath",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub(crate) struct NativeBuiltPath {
    pub(crate) inner: Arc<BuiltPath>,
}

impl NativeBuiltPath {
    pub(crate) fn from_inner(inner: Arc<BuiltPath>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl NativeBuiltPath {
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// A source's `path` is a new Python object each time: one path is one value, so a
    /// cache keeps its entry for as long as the source's pose and controls keep the path.
    fn __hash__(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    fn __eq__(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.inner.packet())
    }

    fn query<'py>(
        &self,
        py: Python<'py>,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let request: PathQuery = from_python(request, "SOURCE_INPUT")?;
        let path = self.inner.clone();
        let result = native_work(py, move || path.query(request))?;
        packet(py, &result)
    }

    fn query_many<'py>(
        &self,
        py: Python<'py>,
        requests: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let requests: Vec<PathQuery> = from_python(requests, "SOURCE_INPUT")?;
        let path = self.inner.clone();
        let results = native_work(py, move || {
            requests
                .into_iter()
                .map(|request| path.query(request))
                .collect::<Result<Vec<_>, _>>()
        })?;
        packet(py, &results)
    }
}

/// One compiled field. Its bounds are absent only when the compiler certified it empty.
#[pyclass(
    name = "NativeCompiledField",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub(crate) struct NativeCompiledField {
    evaluator: Py<SDFEvaluator>,
    bounds: Option<[[f64; 3]; 2]>,
}

#[pymethods]
impl NativeCompiledField {
    #[getter]
    fn evaluator(&self, py: Python<'_>) -> Py<SDFEvaluator> {
        self.evaluator.clone_ref(py)
    }

    #[getter]
    fn bounds(&self) -> Option<(Point, Point)> {
        self.bounds.map(|[minimum, maximum]| {
            (
                (minimum[0], minimum[1], minimum[2]),
                (maximum[0], maximum[1], maximum[2]),
            )
        })
    }

    #[getter]
    fn is_known_empty(&self) -> bool {
        self.bounds.is_none()
    }

    /// `(vertices, face_indices, loop_starts, face_sizes)`, empty for an empty field.
    #[pyo3(signature = (*, resolution=64))]
    fn mesh<'py>(
        &self,
        py: Python<'py>,
        resolution: usize,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        crate::py_mesher::compiled_field_mesh(
            py,
            self.evaluator.bind(py).get(),
            self.bounds,
            resolution,
        )
    }
}

/// A source's compiled field and the spatial data the same compilation admitted.
#[pyclass(
    name = "NativePreparedSource",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub(crate) struct NativePreparedSource {
    compiled: Py<NativeCompiledField>,
    spatial: SourceSpatialPacket,
}

#[pymethods]
impl NativePreparedSource {
    #[getter]
    fn compiled(&self, py: Python<'_>) -> Py<NativeCompiledField> {
        self.compiled.clone_ref(py)
    }

    /// A new detached structure each call: callers add keys to it.
    fn spatial_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.spatial)
    }
}

#[pyclass(
    name = "NativeResolvedSource",
    module = "eas3l_native",
    frozen,
    skip_from_py_object
)]
pub struct NativeResolvedSource {
    pub(crate) inner: Arc<ResolvedSource>,
    prepared: PyOnceLock<Py<NativePreparedSource>>,
}

impl NativeResolvedSource {
    /// The resolved source this handle owns, for a host module that reads it
    /// natively instead of through Python.
    pub fn resolved(&self) -> &Arc<ResolvedSource> {
        &self.inner
    }

    pub(crate) fn from_inner(inner: Arc<ResolvedSource>) -> Self {
        Self {
            inner,
            prepared: PyOnceLock::new(),
        }
    }
}

#[pymethods]
impl NativeResolvedSource {
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    #[getter]
    fn path(&self) -> Option<NativeBuiltPath> {
        self.inner.path.clone().map(NativeBuiltPath::from_inner)
    }

    #[getter]
    fn row_count(&self) -> usize {
        self.inner.rows.len()
    }

    #[getter]
    fn profile_content_key(&self) -> Option<String> {
        use std::fmt::Write;
        self.inner.profile_content_key().map(|key| {
            let mut value = String::with_capacity(32);
            for byte in key.as_bytes() {
                write!(&mut value, "{byte:02x}").expect("writing to String cannot fail");
            }
            value
        })
    }

    #[getter]
    fn bounds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &serde_json::json!(self.inner.bounds))
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.inner.packet())
    }

    fn primitive_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.inner.primitive_packet())
    }

    fn profile_source_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.inner.profile_source().as_deref())
    }

    fn legacy_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let source = self.inner.clone();
        let result = native_work(py, move || source.legacy_packet())?;
        packet(py, &result)
    }

    /// Compile this source once, keeping the result on this handle. A failure is not
    /// kept, and a handle derived by `with_*` compiles its own.
    fn prepare_cpu(&self, py: Python<'_>) -> PyResult<Py<NativePreparedSource>> {
        self.prepared
            .get_or_try_init(py, || {
                let source = self.inner.clone();
                let prepared = native_work(py, move || source.prepare_cpu())?;
                let compiled = NativeCompiledField {
                    evaluator: Py::new(py, SDFEvaluator::from_cpu(prepared.compiled.evaluator))?,
                    bounds: prepared.compiled.bounds,
                };
                Py::new(
                    py,
                    NativePreparedSource {
                        compiled: Py::new(py, compiled)?,
                        spatial: prepared.spatial,
                    },
                )
            })
            .map(|prepared| prepared.clone_ref(py))
    }

    fn spline_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet(py, &self.inner.spline_packet())
    }

    fn with_matrix(&self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let matrix: [f64; 16] = from_python(matrix, "SOURCE_INPUT")?;
        let source = self.inner.clone();
        native_work(py, move || source.with_matrix(matrix)).map(Self::from_inner)
    }

    fn with_controls(&self, py: Python<'_>, controls: &Bound<'_, PyAny>) -> PyResult<Self> {
        let controls: SourceControls = from_python(controls, "SOURCE_INPUT")?;
        let source = self.inner.clone();
        native_work(py, move || source.with_controls(controls)).map(Self::from_inner)
    }

    fn with_authoring_bounds(&self, py: Python<'_>, bounds: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bounds: Option<SourceBounds> = from_python(bounds, "SOURCE_INPUT")?;
        let source = self.inner.clone();
        native_work(py, move || source.with_authoring_bounds(bounds)).map(Self::from_inner)
    }
}

#[pyfunction]
#[pyo3(signature=(specification, family=None, legacy_hollow=None))]
fn sources_build_path(
    py: Python<'_>,
    specification: &Bound<'_, PyAny>,
    family: Option<&Bound<'_, PyAny>>,
    legacy_hollow: Option<&Bound<'_, PyAny>>,
) -> PyResult<NativeBuiltPath> {
    let specification: PathSpec = from_python(specification, "SOURCE_INPUT")?;
    let family: Option<eas3l_kernel::modeling::sources::PathFamily> = family
        .map(|value| from_python(value, "SOURCE_INPUT"))
        .transpose()?;
    let hollow: Option<bool> = legacy_hollow
        .map(|value| from_python(value, "SOURCE_INPUT"))
        .transpose()?;
    if hollow.is_some() && family.is_none() {
        return Err(error(
            py,
            "SOURCE_INPUT",
            "legacy_hollow requires an explicit path family",
        ));
    }
    native_work(py, move || {
        let specification = match family {
            Some(family) => {
                eas3l_kernel::modeling::sources::normalize_path(&specification, family, hollow)?
            }
            None => specification,
        };
        build_path(&specification)
    })
    .map(NativeBuiltPath::from_inner)
}

#[pyfunction]
#[pyo3(signature=(specification, assets=None))]
fn sources_resolve(
    py: Python<'_>,
    specification: &Bound<'_, PyAny>,
    assets: Option<PyRef<'_, NativeSourceAssets>>,
) -> PyResult<NativeResolvedSource> {
    let specification: SourceSpec = from_python(specification, "SOURCE_INPUT")?;
    let assets = assets.map(|assets| assets.inner.clone());
    native_work(py, move || match assets {
        Some(assets) => resolve_source_with_assets(&specification, &assets),
        None => resolve_source(&specification),
    })
    .map(NativeResolvedSource::from_inner)
}

#[pyfunction]
#[pyo3(signature=(specifications, assets=None))]
fn sources_resolve_many(
    py: Python<'_>,
    specifications: &Bound<'_, PyAny>,
    assets: Option<PyRef<'_, NativeSourceAssets>>,
) -> PyResult<Vec<NativeResolvedSource>> {
    let specifications: Vec<SourceSpec> = from_python(specifications, "SOURCE_INPUT")?;
    let assets = assets.map(|assets| assets.inner.clone());
    let sources = native_work(py, move || {
        specifications
            .iter()
            .map(|spec| match &assets {
                Some(assets) => resolve_source_with_assets(spec, assets),
                None => resolve_source(spec),
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(sources
        .into_iter()
        .map(NativeResolvedSource::from_inner)
        .collect())
}

#[pyfunction]
fn sources_query<'py>(py: Python<'py>, request: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let request: SourceQuery = from_python(request, "SOURCE_INPUT")?;
    let result = native_work(py, move || query(request))?;
    packet(py, &result)
}

#[pyfunction]
fn sources_query_many<'py>(
    py: Python<'py>,
    requests: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let requests: Vec<SourceQuery> = from_python(requests, "SOURCE_INPUT")?;
    let results = native_work(py, move || {
        requests
            .into_iter()
            .map(query)
            .collect::<Result<Vec<_>, _>>()
    })?;
    packet(py, &results)
}

#[pyfunction]
fn sources_profile_consumer_pose<'py>(
    py: Python<'py>,
    request: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let request: ProfilePoseRequest = from_python(request, "SOURCE_INPUT")?;
    let result = native_work(py, move || prepare_profile_consumer_pose(&request))?;
    packet(py, &result)
}

#[pyfunction]
fn sources_compile(
    py: Python<'_>,
    description: &Bound<'_, PyAny>,
    assets: PyRef<'_, NativeSourceAssets>,
) -> PyResult<(SDFEvaluator, Option<[f64; 3]>, Option<[f64; 3]>)> {
    let description: ShapeDescription = from_python(description, "MODELING_DESCRIPTION")?;
    let assets = assets.inner.clone();
    let compiled = native_work(py, move || {
        Shape::new_with_assets(description, &assets)?
            .compile(CpuCompileOptions::default(), CpuInputs::default())
    })?;
    let (minimum, maximum) = crate::py_types::split_surface_bounds(compiled.bounds);
    Ok((SDFEvaluator::from_cpu(compiled.evaluator), minimum, maximum))
}

#[pyfunction]
fn sources_export<'py>(
    py: Python<'py>,
    description: &Bound<'_, PyAny>,
    assets: PyRef<'_, NativeSourceAssets>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<NativeGridAsset>)> {
    let description: ShapeDescription = from_python(description, "MODELING_DESCRIPTION")?;
    let assets = assets.inner.clone();
    let (bytes, grids) = native_work(py, move || {
        let lowered = Shape::new_with_assets(description, &assets)?.lower_with_provenance()?;
        let mut required = std::collections::BTreeMap::new();
        for (_, asset) in assets.iter() {
            if lowered.required_grids.contains_key(&asset.hash) {
                required.entry(asset.hash).or_insert_with(|| asset.clone());
            }
        }
        let delta = SceneDelta {
            dirty: vec![lowered.raw],
            full_resync: true,
            ..SceneDelta::default()
        };
        Ok((
            eas3l_kernel::esdl::encode_scene_delta(&delta),
            required.into_values().collect::<Vec<_>>(),
        ))
    })?;
    Ok((
        PyBytes::new(py, &bytes),
        grids.into_iter().map(NativeGridAsset::from_inner).collect(),
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeBuiltPath>()?;
    module.add_class::<NativeCompiledField>()?;
    module.add_class::<NativePreparedSource>()?;
    module.add_class::<NativeResolvedSource>()?;
    module.add_class::<NativeGridAsset>()?;
    module.add_class::<NativeSourceAssets>()?;
    module.add_function(wrap_pyfunction!(sources_build_path, module)?)?;
    module.add_function(wrap_pyfunction!(sources_resolve, module)?)?;
    module.add_function(wrap_pyfunction!(sources_resolve_many, module)?)?;
    module.add_function(wrap_pyfunction!(sources_query, module)?)?;
    module.add_function(wrap_pyfunction!(sources_query_many, module)?)?;
    module.add_function(wrap_pyfunction!(sources_compile, module)?)?;
    module.add_function(wrap_pyfunction!(sources_profile_consumer_pose, module)?)?;
    module.add_function(wrap_pyfunction!(sources_export, module)?)?;
    module.add_function(wrap_pyfunction!(sources_recipe, module)?)?;
    module.add("HAS_NATIVE_SOURCES", true)?;
    module.add("SOURCES_API_VERSION", 1u32)?;
    module.add("SOURCES_BUILD_FEATURES", "EAS3L_NATIVE_SOURCES_V1")?;
    Ok(())
}

#[pyfunction]
fn sources_recipe<'py>(py: Python<'py>, request: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let request = from_python::<eas3l_kernel::modeling::source_recipes::SourceRecipe>(
        request,
        "SOURCE_INPUT",
    )?;
    let result = native_work(py, move || {
        eas3l_kernel::modeling::source_recipes::apply(request)
    })?;
    packet(py, &result)
}

#[cfg(test)]
#[path = "py_sources_tests.rs"]
mod tests;
