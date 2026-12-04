//! Immutable 2D sketch geometry: frozen value classes over the `field2` types.
//!
//! Each argument is checked as the kernel's Python layer checked it (plain
//! `ValueError`s), then as the native query checked it (coded `ValueError`s),
//! then the geometry runs. Results are tuples.
use crate::py_sketch_common::{error, from_python, sketch_error};
use crate::py_sketch_values::{points_tuple, scalar, tuple_of, vector};
use eas3l_sdf::field2::{self, Error2};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};

fn checked<T>(py: Python<'_>, value: field2::Result2<T>) -> PyResult<T> {
    value.map_err(|e| sketch_error(py, e.into()))
}

/// The native layer's finiteness check on a value the Python layer passed on.
fn finite(py: Python<'_>, value: f64, code: &str) -> PyResult<f64> {
    if !value.is_finite() {
        return Err(sketch_error(
            py,
            Error2::new(code, "expected a finite real number").into(),
        ));
    }
    Ok(value)
}

fn finite_all<const N: usize>(py: Python<'_>, values: [f64; N], code: &str) -> PyResult<[f64; N]> {
    for value in values {
        finite(py, value, code)?;
    }
    Ok(values)
}

/// A query argument: Python's coercion, then the native finiteness check.
fn query_point<const N: usize>(value: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    finite_all(value.py(), vector::<N>(value, name)?, "INVALID_POINT")
}

fn query_scalar(value: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    finite(value.py(), scalar(value, name)?, "INVALID_POINT")
}

/// Constructor coordinates went through the strict source DTO, which refuses
/// a nonfinite number before the geometry sees it.
fn source_numbers<const N: usize>(py: Python<'_>, values: [f64; N]) -> PyResult<[f64; N]> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(error(py, "INVALID_GEOMETRY", "nonfinite source number"));
    }
    Ok(values)
}

fn query_flag(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .cast::<PyBool>()
        .map(|flag| flag.is_true())
        .map_err(|_| {
            sketch_error(
                value.py(),
                Error2::new("INVALID_FLAG", "expected a boolean flag").into(),
            )
        })
}

fn polyline_count(count: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    match count {
        Some(count) if !count.is_none() => Ok(Some(from_python(count, "INVALID_SIZE")?)),
        _ => Ok(None),
    }
}

fn hash_of(fields: &Bound<'_, PyTuple>) -> PyResult<isize> {
    fields.hash()
}

fn same_type<'py, T: pyo3::PyClass>(other: &Bound<'py, PyAny>) -> Option<Bound<'py, T>> {
    other.cast::<T>().ok().cloned()
}

/// A rigid plane: an origin and two orthonormal axes.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct RigidPlaneFrame {
    pub inner: field2::RigidPlaneFrame,
}

impl RigidPlaneFrame {
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.origin)?,
                tuple_of(py, self.inner.x_axis)?,
                tuple_of(py, self.inner.y_axis)?,
            ],
        )
    }
}

#[pymethods]
impl RigidPlaneFrame {
    #[new]
    #[pyo3(signature = (origin = None, x_axis = None, y_axis = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] origin: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] x_axis: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] y_axis: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let axis = |value: Option<&Bound<'_, PyAny>>, name: &str, default: [f64; 3]| match value {
            Some(value) => vector::<3>(value, name),
            None => Ok(default),
        };
        let origin = axis(origin, "origin", [0.0, 0.0, 0.0])?;
        let x_axis = axis(x_axis, "x_axis", [1.0, 0.0, 0.0])?;
        let y_axis = axis(y_axis, "y_axis", [0.0, 1.0, 0.0])?;
        let origin = source_numbers(py, origin)?;
        let x_axis = source_numbers(py, x_axis)?;
        let y_axis = source_numbers(py, y_axis)?;
        Ok(Self {
            inner: checked(py, field2::RigidPlaneFrame::new(origin, x_axis, y_axis))?,
        })
    }

    /// The frame through `origin` whose x axis is `x_axis` normalized and
    /// whose y axis is `y_axis` made orthogonal to it.
    #[staticmethod]
    fn orthonormalized(
        py: Python<'_>,
        origin: &Bound<'_, PyAny>,
        x_axis: &Bound<'_, PyAny>,
        y_axis: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let origin = vector::<3>(origin, "origin")?;
        let x_axis = vector::<3>(x_axis, "x_axis")?;
        let y_axis = vector::<3>(y_axis, "y_axis")?;
        let origin = source_numbers(py, origin)?;
        let x_axis = source_numbers(py, x_axis)?;
        let y_axis = source_numbers(py, y_axis)?;
        Ok(Self {
            inner: checked(
                py,
                field2::RigidPlaneFrame::orthonormalized(origin, x_axis, y_axis),
            )?,
        })
    }

    #[getter]
    fn origin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.origin)
    }
    #[getter]
    fn x_axis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.x_axis)
    }
    #[getter]
    fn y_axis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.y_axis)
    }
    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.normal())
    }

    #[pyo3(signature = (point, depth = None))]
    fn to_world<'py>(
        &self,
        py: Python<'py>,
        point: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] depth: Option<
            &Bound<'py, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let point = vector::<2>(point, "local point")?;
        let depth = match depth {
            Some(depth) => scalar(depth, "depth")?,
            None => 0.0,
        };
        let [x, y, depth] = finite_all(py, [point[0], point[1], depth], "INVALID_POINT")?;
        tuple_of(py, checked(py, self.inner.to_world([x, y], depth))?)
    }

    fn to_local<'py>(
        &self,
        py: Python<'py>,
        point: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let point = query_point::<3>(point, "world point")?;
        tuple_of(py, checked(py, self.inner.to_local(point))?)
    }

    #[pyo3(signature = (points, depth = None))]
    fn to_world_many<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] depth: Option<
            &Bound<'py, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let points = points
            .try_iter()?
            .map(|point| vector::<2>(&point?, "local point"))
            .collect::<PyResult<Vec<_>>>()?;
        let depth = match depth {
            Some(depth) => scalar(depth, "depth")?,
            None => 0.0,
        };
        for point in &points {
            finite_all(py, *point, "INVALID_POINT")?;
        }
        let depth = finite(py, depth, "INVALID_NUMBER")?;
        let frame = self.inner;
        let world = checked(py, py.detach(move || frame.to_world_many(&points, depth)))?;
        points_tuple(py, &world)
    }

    fn ray_hit<'py>(
        &self,
        py: Python<'py>,
        origin: &Bound<'py, PyAny>,
        direction: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let origin = vector::<3>(origin, "ray origin")?;
        let direction = vector::<3>(direction, "ray direction")?;
        let origin = finite_all(py, origin, "INVALID_POINT")?;
        let direction = finite_all(py, direction, "INVALID_POINT")?;
        checked(py, self.inner.ray_hit(origin, direction))?
            .map(|hit| tuple_of(py, hit))
            .transpose()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&self.fields(py)?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "RigidPlaneFrame(origin={}, x_axis={}, y_axis={})",
            tuple_of(py, self.inner.origin)?.repr()?,
            tuple_of(py, self.inner.x_axis)?.repr()?,
            tuple_of(py, self.inner.y_axis)?.repr()?
        ))
    }
}

/// An axis-aligned rectangle of the sketch plane.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct RectDomain {
    pub inner: field2::RectDomain,
}

#[pymethods]
impl RectDomain {
    #[new]
    fn new(
        py: Python<'_>,
        minimum: &Bound<'_, PyAny>,
        maximum: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let minimum = vector::<2>(minimum, "domain minimum")?;
        let maximum = vector::<2>(maximum, "domain maximum")?;
        let minimum = source_numbers(py, minimum)?;
        let maximum = source_numbers(py, maximum)?;
        Ok(Self {
            inner: checked(py, field2::RectDomain::new(minimum, maximum))?,
        })
    }
    #[getter]
    fn minimum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.minimum)
    }
    #[getter]
    fn maximum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.maximum)
    }
    #[getter]
    fn diagonal(&self) -> f64 {
        self.inner.diagonal()
    }
    fn contains(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<bool> {
        let point = query_point::<2>(point, "query point")?;
        checked(py, self.inner.contains(point))
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.minimum)?,
                tuple_of(py, self.inner.maximum)?,
            ],
        )?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "RectDomain(minimum={}, maximum={})",
            tuple_of(py, self.inner.minimum)?.repr()?,
            tuple_of(py, self.inner.maximum)?.repr()?
        ))
    }
}

/// A line segment with distinct endpoints.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct Segment2 {
    pub inner: field2::Segment2,
}

#[pymethods]
impl Segment2 {
    #[new]
    fn new(py: Python<'_>, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
        let start = vector::<2>(start, "segment start")?;
        let end = vector::<2>(end, "segment end")?;
        let start = source_numbers(py, start)?;
        let end = source_numbers(py, end)?;
        Ok(Self {
            inner: checked(py, field2::Segment2::new(start, end))?,
        })
    }
    #[getter]
    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.start)
    }
    #[getter]
    fn end<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.end)
    }
    #[getter]
    fn length(&self) -> f64 {
        self.inner.length()
    }
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.direction())
    }
    fn point_at<'py>(
        &self,
        py: Python<'py>,
        fraction: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let fraction = query_scalar(fraction, "curve fraction")?;
        tuple_of(py, checked(py, self.inner.point_at(fraction))?)
    }
    #[pyo3(signature = (point, *, support = None))]
    fn closest_point<'py>(
        &self,
        py: Python<'py>,
        point: &Bound<'py, PyAny>,
        support: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let point = query_point::<2>(point, "query point")?;
        let support = support.map(query_flag).transpose()?.unwrap_or(false);
        tuple_of(py, checked(py, self.inner.closest_point(point, support))?)
    }
    #[pyo3(signature = (point, *, support = None))]
    fn distance(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
        support: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let point = query_point::<2>(point, "query point")?;
        let support = support.map(query_flag).transpose()?.unwrap_or(false);
        checked(py, self.inner.distance(point, support))
    }
    #[pyo3(signature = (count = None))]
    fn polyline<'py>(
        &self,
        py: Python<'py>,
        count: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let points = checked(py, self.inner.polyline(polyline_count(count)?))?;
        points_tuple(py, &points)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.start)?,
                tuple_of(py, self.inner.end)?,
            ],
        )?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Segment2(start={}, end={})",
            tuple_of(py, self.inner.start)?.repr()?,
            tuple_of(py, self.inner.end)?.repr()?
        ))
    }
}

/// A circle of positive radius.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct Circle2 {
    pub inner: field2::Circle2,
}

#[pymethods]
impl Circle2 {
    #[new]
    fn new(py: Python<'_>, center: &Bound<'_, PyAny>, radius: &Bound<'_, PyAny>) -> PyResult<Self> {
        let center = vector::<2>(center, "circle center")?;
        let radius = scalar(radius, "circle radius")?;
        let [x, y, radius] = source_numbers(py, [center[0], center[1], radius])?;
        Ok(Self {
            inner: checked(py, field2::Circle2::new([x, y], radius))?,
        })
    }
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.center)
    }
    #[getter]
    fn radius(&self) -> f64 {
        self.inner.radius
    }
    fn point_at<'py>(
        &self,
        py: Python<'py>,
        angle: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let angle = query_scalar(angle, "circle angle")?;
        tuple_of(py, checked(py, self.inner.point_at(angle))?)
    }
    fn distance(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<f64> {
        let point = query_point::<2>(point, "query point")?;
        checked(py, self.inner.distance(point))
    }
    #[pyo3(signature = (count = None))]
    fn polyline<'py>(
        &self,
        py: Python<'py>,
        count: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let points = checked(py, self.inner.polyline(polyline_count(count)?))?;
        points_tuple(py, &points)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.center)?.into_any(),
                self.inner.radius.into_pyobject(py)?.into_any(),
            ],
        )?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Circle2(center={}, radius={})",
            tuple_of(py, self.inner.center)?.repr()?,
            self.inner.radius.into_pyobject(py)?.repr()?
        ))
    }
}

/// A ray from an origin along a unit direction.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct Ray2 {
    pub inner: field2::Ray2,
}

impl Ray2 {
    /// The ray Python rebuilt from a native ray's fields, normalizing again.
    pub(crate) fn rebuilt(py: Python<'_>, ray: field2::Ray2) -> PyResult<Self> {
        Ok(Self {
            inner: checked(py, field2::Ray2::new(ray.origin, ray.direction))?,
        })
    }
}

#[pymethods]
impl Ray2 {
    #[new]
    fn new(
        py: Python<'_>,
        origin: &Bound<'_, PyAny>,
        direction: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let origin = vector::<2>(origin, "ray origin")?;
        let direction = vector::<2>(direction, "ray direction")?;
        let origin = source_numbers(py, origin)?;
        let direction = source_numbers(py, direction)?;
        Ok(Self {
            inner: checked(py, field2::Ray2::new(origin, direction))?,
        })
    }
    #[getter]
    fn origin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.origin)
    }
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.direction)
    }
    fn point_at<'py>(
        &self,
        py: Python<'py>,
        distance: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let distance = query_scalar(distance, "ray distance")?;
        tuple_of(py, checked(py, self.inner.point_at(distance))?)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.origin)?,
                tuple_of(py, self.inner.direction)?,
            ],
        )?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Ray2(origin={}, direction={})",
            tuple_of(py, self.inner.origin)?.repr()?,
            tuple_of(py, self.inner.direction)?.repr()?
        ))
    }
}

/// A minor arc or semicircle from `start` to `end` about `center`.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct Arc2 {
    pub inner: field2::Arc2,
}

#[pymethods]
impl Arc2 {
    #[new]
    fn new(
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        center: &Bound<'_, PyAny>,
        clockwise: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let start = vector::<2>(start, "arc start")?;
        let end = vector::<2>(end, "arc end")?;
        let center = vector::<2>(center, "arc center")?;
        let clockwise = clockwise
            .cast::<PyBool>()
            .map(|v| v.is_true())
            .map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("arc clockwise branch must be a boolean")
            })?;
        let start = source_numbers(py, start)?;
        let end = source_numbers(py, end)?;
        let center = source_numbers(py, center)?;
        Ok(Self {
            inner: checked(py, field2::Arc2::new(start, end, center, clockwise))?,
        })
    }

    /// The minor arc over the chord `start`-`end` whose midpoint stands
    /// `height` off it, to the left for a positive height.
    #[staticmethod]
    fn from_sagitta(
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let start = vector::<2>(start, "segment start")?;
        let end = vector::<2>(end, "segment end")?;
        let height = scalar(height, "arc sagitta")?;
        let start = source_numbers(py, start)?;
        let end = source_numbers(py, end)?;
        let [height] = source_numbers(py, [height])?;
        Ok(Self {
            inner: checked(py, field2::Arc2::from_sagitta(start, end, height))?,
        })
    }

    #[getter]
    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.start)
    }
    #[getter]
    fn end<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.end)
    }
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tuple_of(py, self.inner.center)
    }
    #[getter]
    fn clockwise(&self) -> bool {
        self.inner.clockwise
    }
    #[getter]
    fn radius(&self) -> f64 {
        self.inner.radius()
    }
    #[getter]
    fn start_angle(&self) -> f64 {
        self.inner.start_angle()
    }
    #[getter]
    fn sweep(&self) -> f64 {
        self.inner.sweep()
    }
    fn point_at<'py>(
        &self,
        py: Python<'py>,
        fraction: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let fraction = query_scalar(fraction, "curve fraction")?;
        tuple_of(py, checked(py, self.inner.point_at(fraction))?)
    }
    fn contains_angle(&self, py: Python<'_>, angle: &Bound<'_, PyAny>) -> PyResult<bool> {
        let angle = query_scalar(angle, "query angle")?;
        checked(py, self.inner.contains_angle(angle))
    }
    fn contains_point(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<bool> {
        let point = query_point::<2>(point, "query point")?;
        checked(py, self.inner.contains_point(point))
    }
    fn distance(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<f64> {
        let point = query_point::<2>(point, "query point")?;
        checked(py, self.inner.distance(point))
    }
    /// The rays leaving the arc's two ends along its tangents.
    fn tangent_extensions(&self, py: Python<'_>) -> PyResult<(Ray2, Ray2)> {
        let [first, second] = checked(py, self.inner.tangent_extensions())?;
        Ok((Ray2::rebuilt(py, first)?, Ray2::rebuilt(py, second)?))
    }
    #[pyo3(signature = (count = None))]
    fn polyline<'py>(
        &self,
        py: Python<'py>,
        count: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let points = checked(py, self.inner.polyline(polyline_count(count)?))?;
        points_tuple(py, &points)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        Ok(match same_type::<Self>(other) {
            Some(other) => PyBool::new(py, self.inner == other.get().inner)
                .to_owned()
                .into_any()
                .unbind(),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        hash_of(&PyTuple::new(
            py,
            [
                tuple_of(py, self.inner.start)?.into_any(),
                tuple_of(py, self.inner.end)?.into_any(),
                tuple_of(py, self.inner.center)?.into_any(),
                PyBool::new(py, self.inner.clockwise).to_owned().into_any(),
            ],
        )?)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Arc2(start={}, end={}, center={}, clockwise={})",
            tuple_of(py, self.inner.start)?.repr()?,
            tuple_of(py, self.inner.end)?.repr()?,
            tuple_of(py, self.inner.center)?.repr()?,
            if self.inner.clockwise {
                "True"
            } else {
                "False"
            }
        ))
    }
}

/// Dash spans along `a`-`b`, as tuples of their two endpoints.
#[pyfunction]
#[pyo3(signature = (a, b, count = None))]
fn draw_dashes<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    count: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let a = vector::<2>(a, "dash start")?;
    let b = vector::<2>(b, "dash end")?;
    let a = finite_all(py, a, "INVALID_POINT")?;
    let b = finite_all(py, b, "INVALID_POINT")?;
    let count = match count {
        Some(count) => from_python(count, "INVALID_SIZE")?,
        None => 64,
    };
    let spans = checked(py, field2::draw_dashes(a, b, count))?;
    let spans = spans
        .iter()
        .map(|span| points_tuple(py, span))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, spans)
}

/// The two drawing-axis segments of `length` at `angle`.
#[pyfunction]
fn axis_segments<'py>(
    py: Python<'py>,
    angle: &Bound<'py, PyAny>,
    length: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let angle = scalar(angle, "axis angle")?;
    let length = scalar(length, "axis length")?;
    let [angle, length] = finite_all(py, [angle, length], "INVALID_NUMBER")?;
    let segments = checked(py, field2::axis_segments(angle, length))?;
    let segments = segments
        .iter()
        .map(|segment| points_tuple(py, segment))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, segments)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RigidPlaneFrame>()?;
    module.add_class::<RectDomain>()?;
    module.add_class::<Segment2>()?;
    module.add_class::<Circle2>()?;
    module.add_class::<Ray2>()?;
    module.add_class::<Arc2>()?;
    module.add_function(wrap_pyfunction!(draw_dashes, module)?)?;
    module.add_function(wrap_pyfunction!(axis_segments, module)?)?;
    Ok(())
}
