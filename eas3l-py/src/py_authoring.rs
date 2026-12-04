//! Portable editing services. Host adapters read/publish properties; geometric
//! edits and atomic graph validation execute in the Rust kernel.
use crate::{
    py_evaluator::SDFEvaluator,
    py_sources::{NativeGridAsset, NativeSourceAssets},
};
use crate::{
    py_modeling::native_work,
    py_sketch_common::{error, from_python},
};
use eas3l_kernel::modeling::conversion::{
    self as conversion, Bounds, FieldGridPlan, FieldGridRequest,
};
use eas3l_sdf::progress::ProgressCallback;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use std::{
    panic::AssertUnwindSafe,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
enum ConversionRequest {
    MinimumScale {
        world_matrix: [f64; 16],
    },
    Domain {
        world_bounds: Bounds,
        world_matrix: [f64; 16],
        #[serde(default)]
        surface_local: Option<Bounds>,
    },
    Plan {
        input: FieldGridRequest,
    },
    DisplayPlan {
        world_bounds: Bounds,
        world_matrix: [f64; 16],
        resolution: u32,
    },
}
#[derive(Serialize)]
#[serde(untagged)]
enum ConversionReply {
    Number(f64),
    Bounds(Bounds),
    Plan(FieldGridPlan),
    DisplayPlan(conversion::DisplayMeshPlan),
}
fn conversion_query(request: ConversionRequest) -> eas3l_kernel::modeling::Result<ConversionReply> {
    Ok(match request {
        ConversionRequest::MinimumScale { world_matrix } => {
            ConversionReply::Number(conversion::minimum_scale(world_matrix)?)
        }
        ConversionRequest::Domain {
            world_bounds,
            world_matrix,
            surface_local,
        } => ConversionReply::Bounds(conversion::grid_domain(
            world_bounds,
            world_matrix,
            surface_local,
        )?),
        ConversionRequest::Plan { input } => ConversionReply::Plan(FieldGridPlan::new(&input)?),
        ConversionRequest::DisplayPlan {
            world_bounds,
            world_matrix,
            resolution,
        } => ConversionReply::DisplayPlan(conversion::display_mesh_plan(
            world_bounds,
            world_matrix,
            resolution,
        )?),
    })
}
#[pyfunction]
fn authoring_conversion<'py>(
    py: Python<'py>,
    request: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let request: ConversionRequest = from_python(request, "CONVERSION_INPUT")?;
    let result = native_work(py, move || conversion_query(request))?;
    result_to_python(py, &result)
}

#[pyfunction]
fn authoring_seed<'py>(py: Python<'py>, request: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let request: eas3l_kernel::modeling::seeding::SeedRequest =
        from_python(request, "AUTHORING_INPUT")?;
    let result = native_work(py, move || {
        eas3l_kernel::modeling::seeding::prepare(request)
    })?;
    result_to_python(py, &result)
}

#[pyfunction]
fn authoring_points<'py>(
    py: Python<'py>,
    request: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let request: eas3l_kernel::modeling::point_edits::PointEdit =
        from_python(request, "AUTHORING_INPUT")?;
    let result = native_work(py, move || {
        eas3l_kernel::modeling::point_edits::apply(request)
    })?;
    result_to_python(py, &result)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GridLayout {
    dims: [u32; 3],
    spacing: f64,
}
#[pyfunction]
fn authoring_grid_bound(
    py: Python<'_>,
    samples: PyReadonlyArray1<'_, f32>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let layout: GridLayout = from_python(layout, "CONVERSION_INPUT")?;
    let samples = samples.as_slice()?.to_vec();
    native_work(py, move || {
        conversion::trilinear_bound(&samples, layout.dims, layout.spacing)
    })
}
#[pyfunction]
fn authoring_normalize_grid<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'_, f32>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f32>>, f64)> {
    let layout: GridLayout = from_python(layout, "CONVERSION_INPUT")?;
    let mut samples = samples.as_slice()?.to_vec();
    let (samples, bound) = native_work(py, move || {
        let bound = conversion::normalize_grid(&mut samples, layout.dims, layout.spacing)?;
        Ok((samples, bound))
    })?;
    Ok((PyArray1::from_vec(py, samples), bound))
}
#[pyfunction]
fn authoring_surface_bounds<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'_, f64>,
    margin: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let margin: f64 = from_python(margin, "CONVERSION_INPUT")?;
    if vertices.as_array().shape()[1] != 3 {
        return Err(error(
            py,
            "CONVERSION_INPUT",
            "surface vertices must have shape (N,3)",
        ));
    }
    let vertices = crate::py_types::c_order_slice(&vertices)
        .ok_or_else(|| {
            error(
                py,
                "CONVERSION_INPUT",
                "surface vertices must be C-contiguous",
            )
        })?
        .as_chunks::<3>()
        .0
        .to_vec();
    let bounds = native_work(py, move || conversion::surface_bounds(&vertices, margin))?;
    result_to_python(py, &bounds)
}
struct ConversionProgress {
    callback: Option<Py<PyAny>>,
    cancelled: AtomicBool,
    failure: Mutex<Option<PyErr>>,
}
impl ProgressCallback for ConversionProgress {
    fn report(&self, progress: f64, _message: &str) {
        if self.is_cancelled() {
            return;
        }
        if let Some(callback) = &self.callback {
            Python::attach(|py| {
                if let Err(error) = callback.call1(py, (progress,)) {
                    *self
                        .failure
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner()) = Some(error);
                    self.cancelled.store(true, Ordering::Relaxed);
                }
            });
        }
    }
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}
/// Return the shared asset directly. Python callbacks are progress/cancellation
/// only; they never evaluate geometry. Their original exception is preserved.
#[pyfunction]
#[pyo3(signature=(evaluator,request,progress=None))]
fn authoring_convert_field<'py>(
    py: Python<'py>,
    evaluator: PyRef<'_, SDFEvaluator>,
    request: &Bound<'_, PyAny>,
    progress: Option<Py<PyAny>>,
) -> PyResult<(NativeGridAsset, Bound<'py, PyAny>, f64)> {
    let request: FieldGridRequest = from_python(request, "CONVERSION_INPUT")?;
    let evaluator = evaluator.inner();
    let reporter = Arc::new(ConversionProgress {
        callback: progress,
        cancelled: AtomicBool::new(false),
        failure: Mutex::new(None),
    });
    let worker = reporter.clone();
    let result = native_work(
        py,
        AssertUnwindSafe(move || {
            FieldGridPlan::new(&request)?.convert(&evaluator, worker.as_ref())
        }),
    );
    if let Some(failure) = reporter
        .failure
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .take()
    {
        return Err(failure);
    }
    let result = result?;
    Ok((
        NativeGridAsset::from_inner(result.asset),
        result_to_python(py, &result.plan)?,
        result.lipschitz_before,
    ))
}
use eas3l_kernel::modeling::{
    bend::{self, Bend},
    commands::{self, Command},
    dimensions::{self as dims, DimensionPolicy},
    Shape, ShapeDescription,
};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
enum DimensionRequest {
    IntrinsicRead {
        primitive_type: String,
        half: [f64; 3],
        measure: dims::ScaledMeasure,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    IntrinsicWrite {
        primitive_type: String,
        half: [f64; 3],
        measure: dims::ScaledMeasure,
        value: f64,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    ScaledRead {
        input: dims::ScaledDimensionsInput,
        measure: dims::ScaledMeasure,
    },
    ScaledWrite {
        input: dims::ScaledDimensionsInput,
        measure: dims::ScaledMeasure,
        value: f64,
    },
    PrismSides {
        old_sides: u32,
        new_sides: u32,
        dimensions: dims::Dimensions,
        angle_degrees: f64,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    TriangleAngle {
        half: [f64; 3],
    },
    TriangleHalfWidth {
        apex: f64,
        angle_degrees: f64,
        #[serde(default)]
        fallback_apex: Option<f64>,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    Read {
        input: dims::ReadInput,
    },
    Extent {
        primitive_type: String,
        half: [f64; 3],
        axis: usize,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    Boundary {
        input: dims::BoundaryInput,
    },
    Resize {
        input: dims::ResizeInput,
    },
    Writes {
        input: dims::WriteInput,
    },
    RegularProfile {
        sides: usize,
    },
    Minimum {
        primitive_type: String,
        axis: usize,
        #[serde(default)]
        thread_depth: f64,
        #[serde(default)]
        policy: DimensionPolicy,
    },
    MeshDimensions {
        input: dims::MeshDimensionsInput,
    },
    MeshCenter {
        input: dims::MeshDimensionsInput,
    },
    MeshResize {
        input: dims::MeshDimensionsInput,
        axis: usize,
        side: i32,
        motion: f64,
        #[serde(default)]
        symmetric: bool,
        #[serde(default)]
        policy: DimensionPolicy,
    },
}
#[derive(Serialize)]
#[serde(untagged)]
enum DimensionReply {
    Dimensions(dims::Dimensions),
    Number(f64),
    Point([f64; 3]),
    Profile(Vec<[f64; 2]>),
    Writes(dims::DimensionWrites),
    MeshWrites(dims::MeshDimensionWrites),
    ScaledWrites(dims::ScaledDimensionWrites),
}
fn dimensions_query(request: DimensionRequest) -> eas3l_kernel::modeling::Result<DimensionReply> {
    Ok(match request {
        DimensionRequest::IntrinsicRead {
            primitive_type,
            half,
            measure,
            policy,
        } => DimensionReply::Number(dims::read_intrinsic(
            &primitive_type,
            half,
            measure,
            policy,
        )?),
        DimensionRequest::IntrinsicWrite {
            primitive_type,
            half,
            measure,
            value,
            policy,
        } => DimensionReply::Point(dims::write_intrinsic(
            &primitive_type,
            half,
            measure,
            value,
            policy,
        )?),
        DimensionRequest::ScaledRead { input, measure } => {
            DimensionReply::Number(dims::read_scaled(&input, measure)?)
        }
        DimensionRequest::ScaledWrite {
            input,
            measure,
            value,
        } => DimensionReply::ScaledWrites(dims::write_scaled(&input, measure, value)?),
        DimensionRequest::PrismSides {
            old_sides,
            new_sides,
            dimensions,
            angle_degrees,
            policy,
        } => DimensionReply::Dimensions(dims::prism_sides(
            old_sides,
            new_sides,
            dimensions,
            angle_degrees,
            policy,
        )?),
        DimensionRequest::TriangleAngle { half } => {
            DimensionReply::Number(dims::triangle_angle(half)?)
        }
        DimensionRequest::TriangleHalfWidth {
            apex,
            angle_degrees,
            fallback_apex,
            policy,
        } => DimensionReply::Number(dims::triangle_half_width(
            apex,
            angle_degrees,
            fallback_apex,
            policy,
        )?),
        DimensionRequest::Read { input } => DimensionReply::Dimensions(dims::read(&input)?),
        DimensionRequest::Extent {
            primitive_type,
            half,
            axis,
            policy,
        } => DimensionReply::Number(dims::extent(&primitive_type, half, axis, policy)?),
        DimensionRequest::Boundary { input } => {
            DimensionReply::Point(dims::boundary_point(&input)?)
        }
        DimensionRequest::Resize { input } => DimensionReply::Dimensions(dims::resize(&input)?),
        DimensionRequest::Writes { input } => DimensionReply::Writes(dims::value_writes(&input)?),
        DimensionRequest::RegularProfile { sides } => {
            DimensionReply::Profile(dims::regular_profile(sides)?)
        }
        DimensionRequest::Minimum {
            primitive_type,
            axis,
            thread_depth,
            policy,
        } => DimensionReply::Number(dims::minimum_extent(
            &primitive_type,
            axis,
            thread_depth,
            policy,
        )?),
        DimensionRequest::MeshDimensions { input } => {
            DimensionReply::Dimensions(input.dimensions()?)
        }
        DimensionRequest::MeshCenter { input } => DimensionReply::Point(input.native_center()?),
        DimensionRequest::MeshResize {
            input,
            axis,
            side,
            motion,
            symmetric,
            policy,
        } => DimensionReply::MeshWrites(dims::resize_mesh(
            &input, axis, side, motion, symmetric, policy,
        )?),
    })
}
fn iterations() -> usize {
    64
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
enum BendRequest {
    Reach {
        bend: Bend,
        coordinate: f64,
    },
    Warp {
        bend: Bend,
        point: [f64; 3],
        axis: usize,
    },
    SpineAxial {
        bend: Bend,
        rest: f64,
        #[serde(default = "iterations")]
        iterations: usize,
    },
    SpinePoint {
        bend: Bend,
        rest: f64,
    },
    TipAngle {
        bend: Bend,
        rest: f64,
    },
    StrengthForTip {
        bend: Bend,
        angle: f64,
        rest: f64,
    },
    MaxStrength {
        bend: Bend,
        length: f64,
        #[serde(default)]
        across: f64,
    },
    MaxTipAngle {
        bend: Bend,
        length: f64,
        #[serde(default)]
        across: f64,
    },
    LimitOnShape {
        bend: Bend,
        axial: f64,
        length: f64,
    },
    LimitPoint {
        bend: Bend,
        axial: f64,
        length: f64,
    },
    ShiftedFrame {
        frame: bend::Frame,
        axis: usize,
        direction: f64,
        center: f64,
    },
}
#[derive(Serialize)]
#[serde(untagged)]
enum BendReply {
    Number(f64),
    Optional(Option<f64>),
    Flag(bool),
    Point([f64; 3]),
    Spine([f64; 2]),
    Frame(bend::Frame),
}
fn bend_query(request: BendRequest) -> eas3l_kernel::modeling::Result<BendReply> {
    Ok(match request {
        BendRequest::Reach { bend, coordinate } => BendReply::Number(bend.reach(coordinate)?),
        BendRequest::Warp { bend, point, axis } => BendReply::Point(bend.warp(point, axis)?),
        BendRequest::SpineAxial {
            bend,
            rest,
            iterations,
        } => BendReply::Number(bend.spine_axial(rest, iterations)?),
        BendRequest::SpinePoint { bend, rest } => BendReply::Spine(bend.spine_point(rest)?),
        BendRequest::TipAngle { bend, rest } => BendReply::Number(bend.tip_angle(rest)?),
        BendRequest::StrengthForTip { bend, angle, rest } => {
            BendReply::Optional(bend.strength_for_tip(angle, rest)?)
        }
        BendRequest::MaxStrength {
            bend,
            length,
            across,
        } => BendReply::Optional(bend.max_strength(length, across)?),
        BendRequest::MaxTipAngle {
            bend,
            length,
            across,
        } => BendReply::Number(bend.max_tip_angle(length, across)?),
        BendRequest::LimitOnShape {
            bend,
            axial,
            length,
        } => BendReply::Flag(bend.limit_on_shape(axial, length)?),
        BendRequest::LimitPoint {
            bend,
            axial,
            length,
        } => BendReply::Spine(bend.limit_point(axial, length)?),
        BendRequest::ShiftedFrame {
            frame,
            axis,
            direction,
            center,
        } => BendReply::Frame(bend::shifted_frame(frame, axis, direction, center)?),
    })
}
fn result_to_python<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
    pythonize::pythonize(py, value).map_err(|issue| error(py, "AUTHORING_RESULT", issue))
}
#[pyfunction]
fn authoring_dimensions<'py>(
    py: Python<'py>,
    request: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let request: DimensionRequest = from_python(request, "AUTHORING_INPUT")?;
    let result = native_work(py, move || dimensions_query(request))?;
    result_to_python(py, &result)
}
#[pyfunction]
fn authoring_bend<'py>(py: Python<'py>, request: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let request: BendRequest = from_python(request, "AUTHORING_INPUT")?;
    let result = native_work(py, move || bend_query(request))?;
    result_to_python(py, &result)
}
#[pyfunction]
#[pyo3(signature=(description,edits,assets=None))]
fn authoring_edit<'py>(
    py: Python<'py>,
    description: &Bound<'_, PyAny>,
    edits: &Bound<'_, PyAny>,
    assets: Option<PyRef<'_, NativeSourceAssets>>,
) -> PyResult<Bound<'py, PyAny>> {
    let description: ShapeDescription = from_python(description, "MODELING_DESCRIPTION")?;
    let edits: Vec<Command> = from_python(edits, "AUTHORING_INPUT")?;
    let assets = assets.map(|assets| assets.inner.clone());
    let result = native_work(py, move || {
        let shape = match assets {
            Some(assets) => Shape::new_with_assets(description, &assets)?,
            None => Shape::new(description)?,
        };
        commands::apply(&shape, &edits)
    })?;
    result_to_python(py, result.description())
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(authoring_dimensions, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_bend, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_edit, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_conversion, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_seed, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_points, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_grid_bound, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_normalize_grid, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_surface_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(authoring_convert_field, module)?)?;
    module.add("HAS_NATIVE_AUTHORING", true)?;
    module.add("AUTHORING_API_VERSION", 1u32)?;
    module.add("AUTHORING_BUILD_FEATURES", "EAS3L_NATIVE_AUTHORING_V1")?;
    Ok(())
}
