//! Immutable sketch documents, models and workspaces over the native values.
//!
//! A value built from Python keeps the Python records it was given, so its
//! getters hand them back; a value from native code builds its records once,
//! on first read. A no-op edit returns the same object, and a workspace
//! rebuilt from another reuses the model objects of the sketches it kept.
use crate::py_sketch_common::{error, from_python, sketch_error};
use crate::py_sketch_errors::{mapped, ModelError};
use crate::py_sketch_geometry::{Arc2, Circle2, RectDomain, RigidPlaneFrame, Segment2};
use crate::py_sketch_records::{
    entity_object, entity_packet, or_default, sequence, Constraint, Point, SketchOperation,
};
use eas3l_kernel::sketch::{self, compiler, document};
use eas3l_model::sketch::{Document, Model, Workspace as WorkspaceValue};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};
use std::sync::Arc;

fn checked<T>(py: Python<'_>, value: sketch::Result<T>) -> PyResult<T> {
    value.map_err(|e| sketch_error(py, e))
}

fn model_mapped(py: Python<'_>, error: PyErr) -> PyErr {
    mapped(py, error, &py.get_type::<ModelError>())
}

pub(crate) fn packet_object<'py, T: serde::Serialize>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
    let packet = serde_json::to_value(value).map_err(|e| error(py, "INVALID_SCHEMA", e))?;
    Ok(pythonize::pythonize(py, &packet)?)
}

fn content_hash<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<isize> {
    let text = crate::py_sketch_values::hash_text(value)?;
    PyString::new(py, &text).hash()
}

fn same_class<'py, T: pyo3::PyClass>(
    slf: &Bound<'py, T>,
    other: &Bound<'py, PyAny>,
) -> Option<Bound<'py, T>> {
    if !other.get_type().is(slf.as_any().get_type()) {
        return None;
    }
    other.cast::<T>().ok().cloned()
}

fn boolean(py: Python<'_>, value: bool) -> Py<PyAny> {
    PyBool::new(py, value).to_owned().into_any().unbind()
}

fn missing_is_key_error(py: Python<'_>, id: &str, error: sketch::SketchError) -> PyErr {
    if error.code == "MISSING_SOURCE" {
        PyKeyError::new_err(id.to_string())
    } else {
        sketch_error(py, error)
    }
}

/// A sketch's saved sources: its plane, domain, points and entities.
#[pyclass(module = "eas3l_native.sketch", frozen, weakref, skip_from_py_object)]
pub struct SketchDocument {
    pub(crate) inner: Arc<Document>,
    id: Py<PyAny>,
    plane: Py<RigidPlaneFrame>,
    domain: Py<RectDomain>,
    points: PyOnceLock<Py<PyTuple>>,
    entities: PyOnceLock<Py<PyTuple>>,
    drawing_axis_angle: Py<PyAny>,
    revision: Py<PyAny>,
}

impl SketchDocument {
    /// The view of a native document; `local` lends its point and entity records.
    pub(crate) fn from_inner(
        py: Python<'_>,
        inner: Arc<Document>,
        local: Option<&SketchDocument>,
    ) -> PyResult<Self> {
        let plane = RigidPlaneFrame {
            inner: checked(py, document::plane(&inner.plane))?,
        };
        let domain = RectDomain {
            inner: checked(py, document::domain(&inner.domain))?,
        };
        let points = PyOnceLock::new();
        let entities = PyOnceLock::new();
        if let Some(local) = local {
            let _ = points.set(py, local.points(py)?.unbind());
            let _ = entities.set(py, local.entities(py)?.unbind());
        }
        Ok(Self {
            id: PyString::new(py, &inner.id).into_any().unbind(),
            plane: Py::new(py, plane)?,
            domain: Py::new(py, domain)?,
            points,
            entities,
            drawing_axis_angle: inner
                .drawing_axis_angle
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            revision: inner.revision.into_pyobject(py)?.into_any().unbind(),
            inner,
        })
    }

    pub(crate) fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let tuple = self.points.get_or_try_init(py, || {
            let points = self
                .inner
                .points
                .iter()
                .map(|point| Py::new(py, Point::from_value(py, point)?))
                .collect::<PyResult<Vec<_>>>()?;
            Ok::<_, PyErr>(PyTuple::new(py, points)?.unbind())
        })?;
        Ok(tuple.bind(py).clone())
    }

    pub(crate) fn entities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let tuple = self.entities.get_or_try_init(py, || {
            let entities = self
                .inner
                .entities
                .iter()
                .map(|entity| entity_object(py, entity))
                .collect::<PyResult<Vec<_>>>()?;
            Ok::<_, PyErr>(PyTuple::new(py, entities)?.unbind())
        })?;
        Ok(tuple.bind(py).clone())
    }

    fn same_or_new(slf: &Bound<'_, Self>, raw: Document, local: bool) -> PyResult<Py<Self>> {
        let py = slf.py();
        let this = slf.get();
        if raw == *this.inner {
            return Ok(slf.clone().unbind());
        }
        let local = if local { Some(this) } else { None };
        Py::new(py, Self::from_inner(py, Arc::new(raw), local)?)
    }
}

#[allow(clippy::too_many_arguments)]
fn description<'py>(
    py: Python<'py>,
    id: &Bound<'py, PyAny>,
    plane: &Bound<'py, RigidPlaneFrame>,
    domain: &Bound<'py, RectDomain>,
    points: &Bound<'py, PyTuple>,
    entities: &Bound<'py, PyTuple>,
    drawing_axis_angle: &Bound<'py, PyAny>,
    revision: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let plane_packet = PyDict::new(py);
    plane_packet.set_item("origin", plane.getattr("origin")?)?;
    plane_packet.set_item("x_axis", plane.getattr("x_axis")?)?;
    plane_packet.set_item("y_axis", plane.getattr("y_axis")?)?;
    let domain_packet = PyDict::new(py);
    domain_packet.set_item("minimum", domain.getattr("minimum")?)?;
    domain_packet.set_item("maximum", domain.getattr("maximum")?)?;
    let point_packets = points
        .iter()
        .map(|point| point.cast::<Point>()?.get().packet(py))
        .collect::<PyResult<Vec<_>>>()?;
    let entity_packets = entities
        .iter()
        .map(|entity| entity_packet(&entity))
        .collect::<PyResult<Vec<_>>>()?;
    let packet = PyDict::new(py);
    packet.set_item("format", "easel.sources")?;
    packet.set_item("version", 1)?;
    packet.set_item("units", "mm")?;
    packet.set_item("id", id)?;
    packet.set_item("revision", revision)?;
    packet.set_item("plane", plane_packet)?;
    packet.set_item("domain", domain_packet)?;
    packet.set_item("drawing_axis_angle", drawing_axis_angle)?;
    packet.set_item("points", PyList::new(py, point_packets)?)?;
    packet.set_item("entities", PyList::new(py, entity_packets)?)?;
    Ok(packet)
}

#[pymethods]
impl SketchDocument {
    #[new]
    #[pyo3(signature = (id, plane, domain, points = None, entities = None, drawing_axis_angle = None, revision = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        plane: &Bound<'_, PyAny>,
        domain: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] points: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] entities: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] drawing_axis_angle: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] revision: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let tuple = |value: Option<&Bound<'_, PyAny>>| -> PyResult<Py<PyTuple>> {
            match value {
                Some(value) => Ok(py
                    .get_type::<PyTuple>()
                    .call1((value,))?
                    .cast_into::<PyTuple>()?
                    .unbind()),
                None => Ok(PyTuple::empty(py).unbind()),
            }
        };
        let points = tuple(points)?.into_bound(py);
        let entities = tuple(entities)?.into_bound(py);
        let (Ok(plane), Ok(domain)) =
            (plane.cast::<RigidPlaneFrame>(), domain.cast::<RectDomain>())
        else {
            return Err(PyValueError::new_err(
                "expected a rigid plane and rectangular domain",
            ));
        };
        if !points.iter().all(|point| point.is_instance_of::<Point>()) {
            return Err(PyValueError::new_err("expected Point records"));
        }
        let drawing_axis_angle = or_default(py, drawing_axis_angle, 0.0)?;
        let revision = or_default(py, revision, 0)?;
        let packet = description(
            py,
            id,
            plane,
            domain,
            &points,
            &entities,
            &drawing_axis_angle,
            &revision,
        )?;
        let raw: Document = from_python(packet.as_any(), "INVALID_SCHEMA")?;
        checked(py, document::validate_document(&raw))?;
        let points_cell = PyOnceLock::new();
        let entities_cell = PyOnceLock::new();
        let _ = points_cell.set(py, points.unbind());
        let _ = entities_cell.set(py, entities.unbind());
        Ok(Self {
            inner: Arc::new(raw),
            id: id.clone().unbind(),
            plane: plane.clone().unbind(),
            domain: domain.clone().unbind(),
            points: points_cell,
            entities: entities_cell,
            drawing_axis_angle: drawing_axis_angle.unbind(),
            revision: revision.unbind(),
        })
    }

    #[staticmethod]
    fn from_packet(py: Python<'_>, packet: &Bound<'_, PyAny>) -> PyResult<Self> {
        let raw: Document = from_python(packet, "INVALID_SCHEMA")?;
        checked(py, document::validate_document(&raw))?;
        Self::from_inner(py, Arc::new(raw), None)
    }
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let raw: Document = checked(py, sketch::json::from_json(text))?;
        checked(py, document::validate_document(&raw))?;
        Self::from_inner(py, Arc::new(raw), None)
    }

    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn plane(&self, py: Python<'_>) -> Py<RigidPlaneFrame> {
        self.plane.clone_ref(py)
    }
    #[getter]
    fn domain(&self, py: Python<'_>) -> Py<RectDomain> {
        self.domain.clone_ref(py)
    }
    #[getter(points)]
    fn points_getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.points(py)
    }
    #[getter(entities)]
    fn entities_getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.entities(py)
    }
    #[getter]
    fn drawing_axis_angle(&self, py: Python<'_>) -> Py<PyAny> {
        self.drawing_axis_angle.clone_ref(py)
    }
    #[getter]
    fn revision(&self, py: Python<'_>) -> Py<PyAny> {
        self.revision.clone_ref(py)
    }
    /// The native value's address: equal while both views share one value.
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// The analytic shape of a line, circle or arc; `KeyError` if there is none.
    fn source_geometry(&self, py: Python<'_>, entity_id: &str) -> PyResult<Py<PyAny>> {
        let shape = document::source_geometry(&self.inner, entity_id)
            .map_err(|e| missing_is_key_error(py, entity_id, e))?;
        Ok(match shape {
            document::SourceGeometry::Line(inner) => Py::new(py, Segment2 { inner })?.into_any(),
            document::SourceGeometry::Circle(inner) => Py::new(py, Circle2 { inner })?.into_any(),
            document::SourceGeometry::Arc(inner) => Py::new(py, Arc2 { inner })?.into_any(),
        })
    }

    /// The document with one point moved, or this one if it already stood there.
    fn moved_point(
        slf: &Bound<'_, Self>,
        point_id: &str,
        position: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let py = slf.py();
        let position = from_python(position, "INVALID_SCHEMA")?;
        let raw = document::moved_point(&slf.get().inner, point_id, position)
            .map_err(|e| missing_is_key_error(py, point_id, e))?;
        Self::same_or_new(slf, raw, false)
    }

    /// The document with its drawing axes turned to `angle`; the same records.
    fn with_drawing_axes(slf: &Bound<'_, Self>, angle: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let angle: f64 = from_python(angle, "INVALID_SCHEMA")?;
        let raw = checked(py, document::with_drawing_axes(&slf.get().inner, angle))?;
        Self::same_or_new(slf, raw, true)
    }

    /// A drawing-axes position in the plane's local coordinates.
    fn drawing_to_local<'py>(
        &self,
        py: Python<'py>,
        position: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let position = from_python(position, "INVALID_SCHEMA")?;
        PyTuple::new(
            py,
            checked(
                py,
                document::drawing_coordinates(&self.inner, position, false),
            )?,
        )
    }

    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet_object(py, &*self.inner)
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        checked(py, sketch::json::to_json(&*self.inner))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        Ok(match same_class(slf, other) {
            Some(other) => boolean(
                py,
                Arc::ptr_eq(&slf.get().inner, &other.get().inner)
                    || *slf.get().inner == *other.get().inner,
            ),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        content_hash(py, &*self.inner)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SketchDocument(id={}, plane={}, domain={}, points={}, entities={}, drawing_axis_angle={}, revision={})",
            self.id.bind(py).repr()?,
            self.plane.bind(py).repr()?,
            self.domain.bind(py).repr()?,
            self.points(py)?.repr()?,
            self.entities(py)?.repr()?,
            self.drawing_axis_angle.bind(py).repr()?,
            self.revision.bind(py).repr()?,
        ))
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let kwargs = PyDict::new(py);
        kwargs.set_item("id", &this.id)?;
        kwargs.set_item("plane", &this.plane)?;
        kwargs.set_item("domain", &this.domain)?;
        kwargs.set_item("points", this.points(py)?)?;
        kwargs.set_item("entities", this.entities(py)?)?;
        kwargs.set_item("drawing_axis_angle", &this.drawing_axis_angle)?;
        kwargs.set_item("revision", &this.revision)?;
        if let Some(changes) = changes {
            kwargs.update(changes.as_mapping())?;
        }
        slf.get_type().call((), Some(&kwargs))
    }
}

/// A sketch: its document, operations, output and constraints.
#[pyclass(module = "eas3l_native.sketch", frozen, weakref, skip_from_py_object)]
pub struct SketchModel {
    pub(crate) inner: Arc<Model>,
    document: Py<SketchDocument>,
    operations: PyOnceLock<Py<PyTuple>>,
    constraints: PyOnceLock<Py<PyTuple>>,
    output_id: Py<PyAny>,
    name: Py<PyAny>,
}

impl SketchModel {
    pub(crate) fn from_inner(py: Python<'_>, inner: Arc<Model>) -> PyResult<Self> {
        let document = SketchDocument::from_inner(py, Arc::new(inner.document.clone()), None)?;
        Ok(Self {
            document: Py::new(py, document)?,
            operations: PyOnceLock::new(),
            constraints: PyOnceLock::new(),
            output_id: inner
                .output_id
                .as_deref()
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            name: PyString::new(py, &inner.name).into_any().unbind(),
            inner,
        })
    }

    pub(crate) fn operations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let tuple = self.operations.get_or_try_init(py, || {
            let operations = self
                .inner
                .operations
                .iter()
                .map(|op| Py::new(py, SketchOperation::from_value(py, op)?))
                .collect::<PyResult<Vec<_>>>()?;
            Ok::<_, PyErr>(PyTuple::new(py, operations)?.unbind())
        })?;
        Ok(tuple.bind(py).clone())
    }

    pub(crate) fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let tuple = self.constraints.get_or_try_init(py, || {
            let constraints = self
                .inner
                .constraints
                .iter()
                .map(|c| Py::new(py, Constraint::from_value(py, c)?))
                .collect::<PyResult<Vec<_>>>()?;
            Ok::<_, PyErr>(PyTuple::new(py, constraints)?.unbind())
        })?;
        Ok(tuple.bind(py).clone())
    }

    /// This object when `raw` is its value, else a new view of `raw`.
    pub(crate) fn same_or_new(slf: &Bound<'_, Self>, raw: Model) -> PyResult<Py<Self>> {
        let py = slf.py();
        if raw == *slf.get().inner {
            return Ok(slf.clone().unbind());
        }
        Py::new(py, Self::from_inner(py, Arc::new(raw))?)
    }
}

fn to_packets<'py>(values: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyList>> {
    let packets = values
        .iter()
        .map(|value| value.call_method0("to_packet"))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(values.py(), packets)
}

#[pymethods]
impl SketchModel {
    #[new]
    #[pyo3(signature = (document, operations = None, output_id = None, constraints = None, name = None, *, tape = None, version = None, blends = None))]
    fn new(
        py: Python<'_>,
        document: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] operations: Option<
            &Bound<'_, PyAny>,
        >,
        output_id: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] constraints: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] name: Option<
            &Bound<'_, PyAny>,
        >,
        tape: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] version: Option<
            &Bound<'_, PyAny>,
        >,
        blends: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let empty = PyTuple::empty(py).into_any();
        let operations = sequence(operations.unwrap_or(&empty), "operations")?;
        let constraints = sequence(constraints.unwrap_or(&empty), "constraints")?;
        let output_id = or_default(py, output_id, py.None())?;
        let name = or_default(py, name, "Sketch")?;
        let packet = PyDict::new(py);
        packet.set_item("format", "easel.model")?;
        let blends = match blends.filter(|v| !v.is_none()) {
            Some(value) if value.len()? > 0 => Some(value),
            _ => None,
        };
        if let Some(version) = version {
            packet.set_item("version", version)?;
        } else {
            packet.set_item(
                "version",
                if blends.is_some() {
                    3
                } else if tape.is_some_and(|v| !v.is_none()) {
                    2
                } else {
                    1
                },
            )?;
        }
        if let Some(tape) = tape.filter(|v| !v.is_none()) {
            packet.set_item("tape", tape)?;
        }
        if let Some(blends) = blends {
            packet.set_item("blends", blends)?;
        }
        packet.set_item("name", &name)?;
        packet.set_item("document", document.call_method0("to_packet")?)?;
        packet.set_item("output_id", &output_id)?;
        packet.set_item("operations", to_packets(&operations)?)?;
        packet.set_item("constraints", to_packets(&constraints)?)?;
        let document = document
            .cast::<SketchDocument>()
            .map_err(|_| pyo3::exceptions::PyTypeError::new_err("expected a SketchDocument"))?;
        let raw: Model =
            from_python(packet.as_any(), "INVALID_SCHEMA").map_err(|e| model_mapped(py, e))?;
        checked(py, document::validate_model(&raw)).map_err(|e| model_mapped(py, e))?;
        if *document.get().inner != raw.document {
            return Err(model_mapped(
                py,
                error(
                    py,
                    "INVALID_DOCUMENT",
                    "model description differs from its document handle",
                ),
            ));
        }
        let operations_cell = PyOnceLock::new();
        let constraints_cell = PyOnceLock::new();
        let _ = operations_cell.set(py, operations.unbind());
        let _ = constraints_cell.set(py, constraints.unbind());
        Ok(Self {
            inner: Arc::new(raw),
            document: document.clone().unbind(),
            operations: operations_cell,
            constraints: constraints_cell,
            output_id: output_id.unbind(),
            name: name.unbind(),
        })
    }

    #[staticmethod]
    fn from_packet(py: Python<'_>, packet: &Bound<'_, PyAny>) -> PyResult<Self> {
        let raw: Model = from_python(packet, "INVALID_SCHEMA").map_err(|e| model_mapped(py, e))?;
        checked(py, document::validate_model(&raw)).map_err(|e| model_mapped(py, e))?;
        Self::from_inner(py, Arc::new(raw))
    }
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let raw: Model =
            checked(py, sketch::json::from_json(text)).map_err(|e| model_mapped(py, e))?;
        checked(py, document::validate_model(&raw)).map_err(|e| model_mapped(py, e))?;
        Self::from_inner(py, Arc::new(raw))
    }

    #[getter]
    fn document(&self, py: Python<'_>) -> Py<SketchDocument> {
        self.document.clone_ref(py)
    }
    #[getter(operations)]
    fn operations_getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.operations(py)
    }
    #[getter]
    fn output_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.output_id.clone_ref(py)
    }
    #[getter(constraints)]
    fn constraints_getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.constraints(py)
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> Py<PyAny> {
        self.name.clone_ref(py)
    }
    #[getter]
    fn version(&self) -> u32 {
        self.inner.version
    }
    #[getter]
    fn tape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet_object(py, &self.inner.tape)
    }
    /// The saved corner blends, as detached packets: `id`, `corner` and `radius` in mm.
    #[getter]
    fn blends<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet_object(py, &self.inner.blends)
    }
    /// The document's id: the sketch's id.
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.document.get().id.clone_ref(py)
    }
    #[getter]
    fn revision(&self, py: Python<'_>) -> Py<PyAny> {
        self.document.get().revision.clone_ref(py)
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// The operation with this id, or None.
    fn operation<'py>(
        &self,
        py: Python<'py>,
        operation_id: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        for operation in self.operations(py)?.iter() {
            if operation.getattr("id")?.eq(operation_id)? {
                return Ok(Some(operation));
            }
        }
        Ok(None)
    }

    /// The model with fields replaced, checked as a whole; this object when
    /// nothing changed.
    #[pyo3(signature = (**changes))]
    fn revised(slf: &Bound<'_, Self>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let packet = packet_object(py, &*slf.get().inner)?.cast_into::<PyDict>()?;
        if let Some(changes) = changes {
            for (key, value) in changes.iter() {
                let name: String = key.extract()?;
                let value = match name.as_str() {
                    "document" => value.call_method0("to_packet")?,
                    "operations" | "constraints" => {
                        let items = value
                            .try_iter()?
                            .map(|item| item?.call_method0("to_packet"))
                            .collect::<PyResult<Vec<_>>>()?;
                        PyList::new(py, items)?.into_any()
                    }
                    _ => value,
                };
                packet.set_item(key, value)?;
            }
        }
        let candidate: Model =
            from_python(packet.as_any(), "INVALID_SCHEMA").map_err(|e| model_mapped(py, e))?;
        let raw = checked(py, document::revised_model(&slf.get().inner, candidate))
            .map_err(|e| model_mapped(py, e))?;
        Self::same_or_new(slf, raw)
    }

    /// What the sketch overlay's shader reads: its rows, and whose source each
    /// decoded span is. `profile` is this model's compiled result, if it has
    /// one. With `sources` false only the result draws. `whole` names sources
    /// to draw whole even where the result cut them. A pixel asks the field.
    #[pyo3(signature = (profile = None, *, sources = true, whole = Vec::new()))]
    fn display_field<'py>(
        slf: &Bound<'py, Self>,
        profile: Option<&Bound<'py, crate::py_sketch_compiled::CompiledProfile>>,
        sources: bool,
        whole: Vec<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::py_sketch_compiled::display_field(slf, profile, sources, whole)
    }

    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet_object(py, &*self.inner)
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        checked(py, sketch::json::to_json(&*self.inner)).map_err(|e| model_mapped(py, e))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        Ok(match same_class(slf, other) {
            Some(other) => boolean(
                py,
                Arc::ptr_eq(&slf.get().inner, &other.get().inner)
                    || *slf.get().inner == *other.get().inner,
            ),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        content_hash(py, &*self.inner)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SketchModel(document={}, operations={}, output_id={}, constraints={}, name={})",
            self.document.bind(py).repr()?,
            self.operations(py)?.repr()?,
            self.output_id.bind(py).repr()?,
            self.constraints(py)?.repr()?,
            self.name.bind(py).repr()?,
        ))
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let kwargs = PyDict::new(py);
        kwargs.set_item("document", &this.document)?;
        kwargs.set_item("operations", this.operations(py)?)?;
        kwargs.set_item("output_id", &this.output_id)?;
        kwargs.set_item("constraints", this.constraints(py)?)?;
        kwargs.set_item("name", &this.name)?;
        if this.inner.tape.is_some() {
            kwargs.set_item("tape", packet_object(py, &this.inner.tape)?)?;
        }
        if this.inner.version != 1 {
            kwargs.set_item("version", this.inner.version)?;
        }
        if !this.inner.blends.is_empty() {
            kwargs.set_item("blends", packet_object(py, &this.inner.blends)?)?;
        }
        if let Some(changes) = changes {
            kwargs.update(changes.as_mapping())?;
        }
        slf.get_type().call((), Some(&kwargs))
    }
}

/// Every sketch of a scene and which one is active.
#[pyclass(module = "eas3l_native.sketch", frozen, weakref, skip_from_py_object)]
pub struct Workspace {
    pub(crate) inner: Arc<WorkspaceValue>,
    sketches: Py<PyTuple>,
    active_sketch_id: Py<PyAny>,
}

impl Workspace {
    /// The view of a native workspace. A sketch whose value equals one of
    /// `previous`'s keeps that model object; `replaced` stands for its own id.
    /// The sketch objects, in order.
    pub(crate) fn sketches_tuple<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        self.sketches.bind(py).clone()
    }

    pub(crate) fn from_inner(
        py: Python<'_>,
        inner: Arc<WorkspaceValue>,
        previous: Option<&Bound<'_, PyTuple>>,
        replaced: Option<&Bound<'_, SketchModel>>,
    ) -> PyResult<Self> {
        let mut sketches = Vec::with_capacity(inner.sketches.len());
        for raw in &inner.sketches {
            if let Some(replaced) = replaced {
                if replaced.get().inner.id() == raw.id() {
                    sketches.push(replaced.clone().into_any());
                    continue;
                }
            }
            let kept = match previous {
                Some(previous) => previous.iter().find(|model| {
                    model
                        .cast::<SketchModel>()
                        .map(|model| *model.get().inner == *raw)
                        .unwrap_or(false)
                }),
                None => None,
            };
            match kept {
                Some(model) => sketches.push(model),
                None => sketches.push(
                    Py::new(py, SketchModel::from_inner(py, Arc::new(raw.clone()))?)?
                        .into_bound(py)
                        .into_any(),
                ),
            }
        }
        Ok(Self {
            sketches: PyTuple::new(py, sketches)?.unbind(),
            active_sketch_id: inner
                .active_sketch_id
                .as_deref()
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            inner,
        })
    }
}

#[pymethods]
impl Workspace {
    #[new]
    #[pyo3(signature = (sketches = None, active_sketch_id = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] sketches: Option<
            &Bound<'_, PyAny>,
        >,
        active_sketch_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let empty = PyTuple::empty(py).into_any();
        let sketches = sequence(sketches.unwrap_or(&empty), "sketches")?;
        let active_sketch_id = or_default(py, active_sketch_id, py.None())?;
        let models = sketches
            .iter()
            .map(|model| {
                model
                    .cast::<SketchModel>()
                    .map(|model| (*model.get().inner).clone())
                    .map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err("expected SketchModel records")
                    })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let raw = WorkspaceValue {
            active_sketch_id: active_sketch_id.extract::<Option<String>>()?,
            sketches: models,
            ..WorkspaceValue::default()
        };
        checked(py, document::validate_workspace_selection(&raw))
            .map_err(|e| model_mapped(py, e))?;
        Ok(Self {
            inner: Arc::new(raw),
            sketches: sketches.unbind(),
            active_sketch_id: active_sketch_id.unbind(),
        })
    }

    /// A workspace from its packet; the selection is checked, not every sketch's compile.
    #[staticmethod]
    fn from_packet(py: Python<'_>, packet: &Bound<'_, PyAny>) -> PyResult<Self> {
        let raw: WorkspaceValue =
            from_python(packet, "INVALID_SCHEMA").map_err(|e| model_mapped(py, e))?;
        checked(py, document::validate_workspace(&raw)).map_err(|e| model_mapped(py, e))?;
        Self::from_inner(py, Arc::new(raw), None, None)
    }
    /// A saved workspace: every sketch's constraints are checked and every operation compiles.
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let load = || -> sketch::Result<WorkspaceValue> {
            let raw: WorkspaceValue = sketch::json::from_json(text)?;
            document::validate_workspace(&raw)?;
            for model in &raw.sketches {
                sketch::solver::validate_saved_constraints(&model.document, &model.constraints)?;
                for op in &model.operations {
                    compiler::compile_profile(model, Some(&op.id))?;
                }
            }
            Ok(raw)
        };
        let raw = checked(py, load()).map_err(|e| model_mapped(py, e))?;
        Self::from_inner(py, Arc::new(raw), None, None)
    }

    #[getter(sketches)]
    fn sketches_getter(&self, py: Python<'_>) -> Py<PyTuple> {
        self.sketches.clone_ref(py)
    }
    #[getter]
    fn active_sketch_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.active_sketch_id.clone_ref(py)
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// The sketch with this id, or the active one; None when there is none.
    #[pyo3(signature = (sketch_id = None))]
    fn sketch<'py>(
        &self,
        py: Python<'py>,
        sketch_id: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let key = match sketch_id {
            Some(key) => key.clone(),
            None => self.active_sketch_id.bind(py).clone(),
        };
        for model in self.sketches.bind(py).iter() {
            if model.getattr("id")?.eq(&key)? {
                return Ok(Some(model));
            }
        }
        Ok(None)
    }

    /// The workspace with `model` in its sketch's place, or added; the other
    /// sketches keep their objects.
    #[pyo3(signature = (model, *, activate = false))]
    fn with_sketch(
        &self,
        py: Python<'_>,
        model: &Bound<'_, SketchModel>,
        activate: bool,
    ) -> PyResult<Self> {
        let raw = Arc::new(
            self.inner
                .with_sketch((*model.get().inner).clone(), activate),
        );
        Self::from_inner(py, raw, Some(self.sketches.bind(py)), Some(model))
    }

    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        packet_object(py, &*self.inner)
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        checked(py, sketch::json::to_json(&*self.inner)).map_err(|e| model_mapped(py, e))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        Ok(match same_class(slf, other) {
            Some(other) => boolean(
                py,
                Arc::ptr_eq(&slf.get().inner, &other.get().inner)
                    || *slf.get().inner == *other.get().inner,
            ),
            None => py.NotImplemented(),
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        content_hash(py, &*self.inner)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Workspace(sketches={}, active_sketch_id={})",
            self.sketches.bind(py).repr()?,
            self.active_sketch_id.bind(py).repr()?,
        ))
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SketchDocument>()?;
    module.add_class::<SketchModel>()?;
    module.add_class::<Workspace>()?;
    Ok(())
}
