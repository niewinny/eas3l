//! Sketch interaction: selections, snaps, hits, projections and drawing sessions.
//!
//! The classes and calls of the kernel's former `interaction.py`. A value holds the Python
//! objects it was given, checked as the Python layer checked them and then by the native
//! validators, and is frozen, compared and hashed by its fields. Kinds are plain strings.
//! Every refusal is an `InteractionError` carrying the native code.
use crate::py_sketch_common::{error, from_python, sketch_error};
use crate::py_sketch_compiled::CompiledProfile;
use crate::py_sketch_document::SketchDocument;
use crate::py_sketch_errors::{mapped, raised, InteractionError};
use crate::py_sketch_geometry::RectDomain;
use crate::py_sketch_records::{
    or_default, record_eq, record_hash, record_replace, record_repr, Record,
};
use eas3l_kernel::sketch::{self, interaction as native};
use eas3l_model::sketch::{Domain, Plane};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFrozenSet, PyInt, PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use serde::de::DeserializeOwned;
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

fn refused(py: Python<'_>, code: &str, message: &str) -> PyErr {
    raised(&py.get_type::<InteractionError>(), code, message, &[])
}

/// A coded native refusal as an `InteractionError`, as `_native.call` mapped it.
fn interaction(py: Python<'_>, failure: PyErr) -> PyErr {
    mapped(py, failure, &py.get_type::<InteractionError>())
}

fn checked<T>(py: Python<'_>, value: sketch::Result<T>) -> PyResult<T> {
    value.map_err(|e| interaction(py, sketch_error(py, e)))
}

/// A packet read as native `T`, a refusal being an `InteractionError`.
fn parsed<T: DeserializeOwned>(packet: &Bound<'_, PyAny>) -> PyResult<T> {
    from_python(packet, "INVALID_SCHEMA").map_err(|e| interaction(packet.py(), e))
}

fn lock<'a, T>(py: Python<'_>, mutex: &'a Mutex<T>) -> PyResult<MutexGuard<'a, T>> {
    mutex.lock().map_err(|_| {
        interaction(
            py,
            error(
                py,
                "SESSION_POISONED",
                "native sketch state lock was poisoned",
            ),
        )
    })
}

/// `item.to_packet()`: what a record builds, or what a stand-in's method returns.
fn packet_of<'py>(item: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    item.call_method0("to_packet")
}

/// `[item.to_packet() for item in items]`.
fn packets_of<'py>(items: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let packets = items
        .try_iter()?
        .map(|item| packet_of(&item?))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(items.py(), packets)
}

fn text(py: Python<'_>, value: &str) -> Py<PyAny> {
    PyString::new(py, value).into_any().unbind()
}

/// The serde name of a unit-variant kind.
fn kind_name<T: serde::Serialize>(py: Python<'_>, kind: T) -> PyResult<Py<PyAny>> {
    match serde_json::to_value(kind) {
        Ok(serde_json::Value::String(name)) => Ok(text(py, &name)),
        other => Err(error(
            py,
            "INVALID_SCHEMA",
            format!("kind is not a name: {other:?}"),
        )),
    }
}

fn boolean(py: Python<'_>, value: bool) -> Py<PyAny> {
    PyBool::new(py, value).to_owned().into_any().unbind()
}

/// The native value `value` names, if it is a string and a known name.
fn named<T: DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<Option<T>> {
    let Ok(name) = value.cast::<PyString>() else {
        return Ok(None);
    };
    Ok(serde_json::from_value::<T>(serde_json::Value::String(name.to_str()?.into())).ok())
}

fn document_of<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, SketchDocument>> {
    value
        .cast::<SketchDocument>()
        .map_err(|_| PyTypeError::new_err("expected a SketchDocument"))
}

fn projection_of<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, Projection>> {
    value.cast::<Projection>().map_err(|_| {
        refused(
            value.py(),
            "INVALID_PROJECTION",
            "use a numeric native Projection; Python callbacks are unsupported",
        )
    })
}

/// `tuple(value)`, which the Python layer took before any native call; a value left out is None.
fn tuple_of<'py>(
    py: Python<'py>,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    value
        .map(|value| py.get_type::<PyTuple>().call1((value,)))
        .transpose()
}

/// A tuple read as strings, as the native call's argument; None gives `default`.
fn strings_of(value: Option<&Bound<'_, PyAny>>, default: &[&str]) -> PyResult<Vec<String>> {
    match value {
        Some(value) => value.extract::<Vec<String>>(),
        None => Ok(default.iter().map(|name| name.to_string()).collect()),
    }
}

fn position_tuple<'py>(py: Python<'py>, point: [f64; 2]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, point)
}

fn parameters_tuple<'py>(
    py: Python<'py>,
    parameters: &[(String, f64)],
) -> PyResult<Bound<'py, PyTuple>> {
    let pairs = parameters
        .iter()
        .map(|(name, value)| (name.as_str(), *value).into_pyobject(py))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, pairs)
}

fn points_tuple<'py>(
    py: Python<'py>,
    points: &[native::DrawingPoint],
) -> PyResult<Bound<'py, PyTuple>> {
    let objects = points
        .iter()
        .map(|point| Py::new(py, DrawingPoint::from_value(py, point)?))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, objects)
}

/// A source or selection reference: a kind, an id and a subpart.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SelectionRef {
    kind: Py<PyAny>,
    id: Py<PyAny>,
    subpart: Py<PyAny>,
    value: native::SelectionRef,
}

impl Record for SelectionRef {
    const RECORD_NAME: &'static str = "SelectionRef";
    const FIELDS: &'static [&'static str] = &["kind", "id", "subpart"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.kind, &self.id, &self.subpart])
    }
}

impl SelectionRef {
    fn from_value(py: Python<'_>, value: &native::SelectionRef) -> Self {
        Self {
            kind: text(py, &value.kind),
            id: text(py, &value.id),
            subpart: text(py, &value.subpart),
            value: value.clone(),
        }
    }

    fn object(py: Python<'_>, value: &native::SelectionRef) -> PyResult<Py<Self>> {
        Py::new(py, Self::from_value(py, value))
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("kind", &self.kind)?;
        packet.set_item("id", &self.id)?;
        packet.set_item("subpart", &self.subpart)?;
        Ok(packet)
    }
}

fn references_tuple<'py>(
    py: Python<'py>,
    references: &[native::SelectionRef],
) -> PyResult<Bound<'py, PyTuple>> {
    let objects = references
        .iter()
        .map(|reference| SelectionRef::object(py, reference))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, objects)
}

#[pymethods]
impl SelectionRef {
    #[new]
    #[pyo3(signature = (kind, id, subpart = None))]
    fn new(
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        id: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] subpart: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let subpart = or_default(py, subpart, "")?;
        let given = PyDict::new(py);
        given.set_item("kind", kind)?;
        given.set_item("id", id)?;
        given.set_item("subpart", &subpart)?;
        let value: native::SelectionRef = parsed(given.as_any())?;
        checked(py, value.validate())?;
        Ok(Self {
            kind: kind.clone().unbind(),
            id: id.clone().unbind(),
            subpart: subpart.unbind(),
            value,
        })
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn subpart(&self, py: Python<'_>) -> Py<PyAny> {
        self.subpart.clone_ref(py)
    }
    #[getter]
    fn key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.values(py)
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// An ordered selection without repeats.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct OrderedSelection {
    refs: Py<PyTuple>,
    value: native::OrderedSelection,
}

impl Record for OrderedSelection {
    const RECORD_NAME: &'static str = "OrderedSelection";
    const FIELDS: &'static [&'static str] = &["refs"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.refs])
    }
}

impl OrderedSelection {
    fn from_value(py: Python<'_>, value: native::OrderedSelection) -> PyResult<Self> {
        Ok(Self {
            refs: references_tuple(py, &value.refs)?.unbind(),
            value,
        })
    }
}

#[pymethods]
impl OrderedSelection {
    #[new]
    #[pyo3(signature = (refs = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] refs: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let refs = or_default(py, refs, PyTuple::empty(py))?;
        let mut values = vec![];
        let mut listed = refs.is_instance_of::<PyTuple>() || refs.is_instance_of::<PyList>();
        if listed {
            for item in refs.try_iter()? {
                match item?.cast_into::<SelectionRef>() {
                    Ok(reference) => values.push(reference.get().value.clone()),
                    Err(_) => {
                        listed = false;
                        break;
                    }
                }
            }
        }
        if !listed {
            return Err(refused(
                py,
                "INVALID_SELECTION",
                "expected selection references",
            ));
        }
        Self::from_value(py, checked(py, native::OrderedSelection::new(values))?)
    }
    #[getter]
    fn refs(&self, py: Python<'_>) -> Py<PyTuple> {
        self.refs.clone_ref(py)
    }
    #[getter]
    fn first<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let refs = self.refs.bind(py);
        if refs.is_empty() {
            Ok(py.None().into_bound(py))
        } else {
            refs.get_item(0)
        }
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("refs", packets_of(self.refs.bind(py).as_any())?)?;
        Ok(packet)
    }
    /// The selection after `refs` are applied by `mode`: replace, add, toggle or remove.
    #[pyo3(signature = (refs, mode = None))]
    fn updated(
        &self,
        py: Python<'_>,
        refs: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] mode: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let packets = packets_of(refs)?;
        let mode: String = or_default(py, mode, "replace")?.extract()?;
        let incoming: Vec<native::SelectionRef> = parsed(packets.as_any())?;
        Self::from_value(py, checked(py, self.value.updated(incoming, &mode))?)
    }
    /// The selection without the points and entities `document` no longer has.
    fn pruned(&self, py: Python<'_>, document: &Bound<'_, PyAny>) -> PyResult<Self> {
        let document = document_of(document)?;
        Self::from_value(py, self.value.pruned(&document.get().inner))
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// How close a snap must be to acquire and release, and which kinds are on.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SnapSettings {
    acquire_px: Py<PyAny>,
    release_px: Py<PyAny>,
    grid_step: Py<PyAny>,
    enabled_kinds: Py<PyAny>,
    priority_band_px: Py<PyAny>,
    point_acquire_px: Py<PyAny>,
    point_release_px: Py<PyAny>,
}

impl Record for SnapSettings {
    const RECORD_NAME: &'static str = "SnapSettings";
    const FIELDS: &'static [&'static str] = &[
        "acquire_px",
        "release_px",
        "grid_step",
        "enabled_kinds",
        "priority_band_px",
        "point_acquire_px",
        "point_release_px",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.acquire_px,
                &self.release_px,
                &self.grid_step,
                &self.enabled_kinds,
                &self.priority_band_px,
                &self.point_acquire_px,
                &self.point_release_px,
            ],
        )
    }
}

impl SnapSettings {
    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let kinds = self
            .enabled_kinds
            .bind(py)
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        let packet = PyDict::new(py);
        packet.set_item("acquire_px", &self.acquire_px)?;
        packet.set_item("release_px", &self.release_px)?;
        packet.set_item("grid_step", &self.grid_step)?;
        packet.set_item("enabled_kinds", PyTuple::new(py, kinds)?)?;
        packet.set_item("priority_band_px", &self.priority_band_px)?;
        packet.set_item("point_acquire_px", &self.point_acquire_px)?;
        packet.set_item("point_release_px", &self.point_release_px)?;
        Ok(packet)
    }
}

#[pymethods]
impl SnapSettings {
    #[new]
    #[pyo3(signature = (acquire_px = None, release_px = None, grid_step = None, enabled_kinds = None, priority_band_px = None, point_acquire_px = None, point_release_px = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] acquire_px: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] release_px: Option<
            &Bound<'_, PyAny>,
        >,
        grid_step: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] enabled_kinds: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] priority_band_px: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] point_acquire_px: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] point_release_px: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let all = native::SnapKind::all()
            .into_iter()
            .map(native::SnapKind::name)
            .collect::<Vec<_>>();
        let kinds = or_default(py, enabled_kinds, PyTuple::new(py, all)?)?;
        let kinds = py.get_type::<PyFrozenSet>().call1((kinds,))?;
        for kind in kinds.try_iter()? {
            if named::<native::SnapKind>(&kind?)?.is_none() {
                return Err(refused(
                    py,
                    "INVALID_SNAP_SETTINGS",
                    "expected snap kind names",
                ));
            }
        }
        let given = Self {
            acquire_px: or_default(py, acquire_px, 8.0)?.unbind(),
            release_px: or_default(py, release_px, 12.0)?.unbind(),
            grid_step: or_default(py, grid_step, py.None())?.unbind(),
            enabled_kinds: kinds.unbind(),
            priority_band_px: or_default(py, priority_band_px, 2.0)?.unbind(),
            point_acquire_px: or_default(py, point_acquire_px, 12.0)?.unbind(),
            point_release_px: or_default(py, point_release_px, 16.0)?.unbind(),
        };
        let value: native::SnapSettings = parsed(given.packet(py)?.as_any())?;
        checked(py, value.validate())?;
        // The checked numbers, as floats.
        Ok(Self {
            acquire_px: value.acquire_px.into_py_any(py)?,
            release_px: value.release_px.into_py_any(py)?,
            grid_step: value.grid_step.into_py_any(py)?,
            priority_band_px: value.priority_band_px.into_py_any(py)?,
            point_acquire_px: value.point_acquire_px.into_py_any(py)?,
            point_release_px: value.point_release_px.into_py_any(py)?,
            ..given
        })
    }
    #[getter]
    fn acquire_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.acquire_px.clone_ref(py)
    }
    #[getter]
    fn release_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.release_px.clone_ref(py)
    }
    #[getter]
    fn grid_step(&self, py: Python<'_>) -> Py<PyAny> {
        self.grid_step.clone_ref(py)
    }
    #[getter]
    fn enabled_kinds(&self, py: Python<'_>) -> Py<PyAny> {
        self.enabled_kinds.clone_ref(py)
    }
    #[getter]
    fn priority_band_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.priority_band_px.clone_ref(py)
    }
    #[getter]
    fn point_acquire_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.point_acquire_px.clone_ref(py)
    }
    #[getter]
    fn point_release_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.point_release_px.clone_ref(py)
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// A snap a query found: its kind, position, source and how far it is on screen.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SnapCandidate {
    kind: Py<PyAny>,
    position: Py<PyAny>,
    reference: Py<SelectionRef>,
    distance_px: Py<PyAny>,
    document_id: Py<PyAny>,
    revision: Py<PyAny>,
    point_id: Py<PyAny>,
    relation: Py<PyAny>,
    secondary_reference: Py<PyAny>,
    branch_hint: Py<PyAny>,
    solution: Py<PyAny>,
}

impl Record for SnapCandidate {
    const RECORD_NAME: &'static str = "SnapCandidate";
    const FIELDS: &'static [&'static str] = &[
        "kind",
        "position",
        "reference",
        "distance_px",
        "document_id",
        "revision",
        "point_id",
        "relation",
        "secondary_reference",
        "branch_hint",
        "solution",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                self.kind.bind(py).clone(),
                self.position.bind(py).clone(),
                self.reference.bind(py).clone().into_any(),
                self.distance_px.bind(py).clone(),
                self.document_id.bind(py).clone(),
                self.revision.bind(py).clone(),
                self.point_id.bind(py).clone(),
                self.relation.bind(py).clone(),
                self.secondary_reference.bind(py).clone(),
                self.branch_hint.bind(py).clone(),
                self.solution.bind(py).clone(),
            ],
        )
    }
}

impl SnapCandidate {
    fn from_value(py: Python<'_>, value: &native::SnapCandidate) -> PyResult<Self> {
        let secondary = match &value.secondary_reference {
            Some(reference) => SelectionRef::object(py, reference)?.into_any(),
            None => py.None(),
        };
        Ok(Self {
            kind: text(py, value.kind.name()),
            position: position_tuple(py, value.position)?.into_any().unbind(),
            reference: SelectionRef::object(py, &value.reference)?,
            distance_px: value.distance_px.into_py_any(py)?,
            document_id: text(py, &value.document_id),
            revision: value.revision.into_py_any(py)?,
            point_id: value.point_id.as_deref().into_py_any(py)?,
            relation: value.relation.as_deref().into_py_any(py)?,
            secondary_reference: secondary,
            branch_hint: match value.branch_hint {
                Some(hint) => position_tuple(py, hint)?.into_any().unbind(),
                None => py.None(),
            },
            solution: value.solution.into_py_any(py)?,
        })
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let secondary = self.secondary_reference.bind(py);
        let packet = PyDict::new(py);
        packet.set_item("kind", &self.kind)?;
        packet.set_item("position", &self.position)?;
        packet.set_item("reference", self.reference.get().packet(py)?)?;
        packet.set_item("distance_px", &self.distance_px)?;
        packet.set_item("document_id", &self.document_id)?;
        packet.set_item("revision", &self.revision)?;
        packet.set_item("point_id", &self.point_id)?;
        packet.set_item("relation", &self.relation)?;
        packet.set_item(
            "secondary_reference",
            if secondary.is_none() {
                py.None().into_bound(py)
            } else {
                packet_of(secondary)?
            },
        )?;
        packet.set_item("branch_hint", &self.branch_hint)?;
        packet.set_item("solution", &self.solution)?;
        Ok(packet)
    }
}

#[pymethods]
impl SnapCandidate {
    #[new]
    #[pyo3(signature = (kind, position, reference, distance_px, document_id, revision, point_id = None, relation = None, secondary_reference = None, branch_hint = None, solution = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        distance_px: &Bound<'_, PyAny>,
        document_id: &Bound<'_, PyAny>,
        revision: &Bound<'_, PyAny>,
        point_id: Option<&Bound<'_, PyAny>>,
        relation: Option<&Bound<'_, PyAny>>,
        secondary_reference: Option<&Bound<'_, PyAny>>,
        branch_hint: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] solution: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let known = named::<native::SnapKind>(kind)?.is_some();
        let (true, Ok(reference)) = (known, reference.clone().cast_into::<SelectionRef>()) else {
            return Err(refused(
                py,
                "INVALID_SNAP",
                "snap needs a snap kind name and a source reference",
            ));
        };
        let none = || py.None().into_bound(py);
        let given = Self {
            kind: kind.clone().unbind(),
            position: position.clone().unbind(),
            reference: reference.unbind(),
            distance_px: distance_px.clone().unbind(),
            document_id: document_id.clone().unbind(),
            revision: revision.clone().unbind(),
            point_id: point_id.cloned().unwrap_or_else(none).unbind(),
            relation: relation.cloned().unwrap_or_else(none).unbind(),
            secondary_reference: secondary_reference.cloned().unwrap_or_else(none).unbind(),
            branch_hint: branch_hint.cloned().unwrap_or_else(none).unbind(),
            solution: or_default(py, solution, 0)?.unbind(),
        };
        let value: native::SnapCandidate = parsed(given.packet(py)?.as_any())?;
        checked(py, value.validate())?;
        // The checked coordinates, as tuples of floats.
        Ok(Self {
            position: position_tuple(py, value.position)?.into_any().unbind(),
            branch_hint: match value.branch_hint {
                Some(hint) => position_tuple(py, hint)?.into_any().unbind(),
                None => py.None(),
            },
            ..given
        })
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }
    #[getter]
    fn reference(&self, py: Python<'_>) -> Py<SelectionRef> {
        self.reference.clone_ref(py)
    }
    #[getter]
    fn distance_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.distance_px.clone_ref(py)
    }
    #[getter]
    fn document_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.document_id.clone_ref(py)
    }
    #[getter]
    fn revision(&self, py: Python<'_>) -> Py<PyAny> {
        self.revision.clone_ref(py)
    }
    #[getter]
    fn point_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.point_id.clone_ref(py)
    }
    #[getter]
    fn relation(&self, py: Python<'_>) -> Py<PyAny> {
        self.relation.clone_ref(py)
    }
    #[getter]
    fn secondary_reference(&self, py: Python<'_>) -> Py<PyAny> {
        self.secondary_reference.clone_ref(py)
    }
    #[getter]
    fn branch_hint(&self, py: Python<'_>) -> Py<PyAny> {
        self.branch_hint.clone_ref(py)
    }
    #[getter]
    fn solution(&self, py: Python<'_>) -> Py<PyAny> {
        self.solution.clone_ref(py)
    }
    /// What identifies the snap among a query's: kind, sources and solution.
    #[getter]
    fn key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let secondary = self.secondary_reference.bind(py);
        let secondary = if secondary.is_truthy()? {
            secondary.getattr("key")?
        } else {
            PyTuple::empty(py).into_any()
        };
        PyTuple::new(
            py,
            [
                self.kind.bind(py).clone(),
                self.reference.bind(py).getattr("key")?,
                secondary,
                self.solution.bind(py).clone(),
            ],
        )
    }
    #[getter]
    fn shares_point(&self, py: Python<'_>) -> bool {
        !self.point_id.bind(py).is_none()
    }
    /// A short label: the kind in words and the source id.
    #[getter]
    fn hint(&self, py: Python<'_>) -> PyResult<String> {
        let title = self
            .kind
            .bind(py)
            .call_method1("replace", ("_", " "))?
            .call_method0("title")?;
        let id = self.reference.bind(py).get().id.bind(py).str()?;
        Ok(format!("{title}: {id}"))
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// A source a pointer hit, where, and how far from it on screen. Nothing is checked.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct HitResult {
    reference: Py<PyAny>,
    position: Py<PyAny>,
    distance_px: Py<PyAny>,
}

impl Record for HitResult {
    const RECORD_NAME: &'static str = "HitResult";
    const FIELDS: &'static [&'static str] = &["reference", "position", "distance_px"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.reference, &self.position, &self.distance_px])
    }
}

impl HitResult {
    fn from_value(py: Python<'_>, value: &native::HitResult) -> PyResult<Self> {
        Ok(Self {
            reference: SelectionRef::object(py, &value.reference)?.into_any(),
            position: position_tuple(py, value.position)?.into_any().unbind(),
            distance_px: value.distance_px.into_py_any(py)?,
        })
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("reference", packet_of(self.reference.bind(py))?)?;
        packet.set_item("position", &self.position)?;
        packet.set_item("distance_px", &self.distance_px)?;
        Ok(packet)
    }
}

#[pymethods]
impl HitResult {
    #[new]
    fn new(
        reference: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        distance_px: &Bound<'_, PyAny>,
    ) -> Self {
        Self {
            reference: reference.clone().unbind(),
            position: position.clone().unbind(),
            distance_px: distance_px.clone().unbind(),
        }
    }
    #[getter]
    fn reference(&self, py: Python<'_>) -> Py<PyAny> {
        self.reference.clone_ref(py)
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }
    #[getter]
    fn distance_px(&self, py: Python<'_>) -> Py<PyAny> {
        self.distance_px.clone_ref(py)
    }
    #[getter]
    fn key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.reference.bind(py).getattr("key")
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// A placed drawing input: where, the source point it shares, and the snap behind it.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct DrawingPoint {
    position: Py<PyAny>,
    point_id: Py<PyAny>,
    snap: Py<PyAny>,
}

impl Record for DrawingPoint {
    const RECORD_NAME: &'static str = "DrawingPoint";
    const FIELDS: &'static [&'static str] = &["position", "point_id", "snap"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.position, &self.point_id, &self.snap])
    }
}

impl DrawingPoint {
    fn from_value(py: Python<'_>, value: &native::DrawingPoint) -> PyResult<Self> {
        Ok(Self {
            position: position_tuple(py, value.position)?.into_any().unbind(),
            point_id: value.point_id.as_deref().into_py_any(py)?,
            snap: match &value.snap {
                Some(snap) => Py::new(py, SnapCandidate::from_value(py, snap)?)?.into_any(),
                None => py.None(),
            },
        })
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self.snap.bind(py);
        let packet = PyDict::new(py);
        packet.set_item("position", &self.position)?;
        packet.set_item("point_id", &self.point_id)?;
        packet.set_item(
            "snap",
            if snap.is_none() {
                py.None().into_bound(py)
            } else {
                packet_of(snap)?
            },
        )?;
        Ok(packet)
    }
}

#[pymethods]
impl DrawingPoint {
    #[new]
    #[pyo3(signature = (position, point_id = None, snap = None))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        point_id: Option<&Bound<'_, PyAny>>,
        snap: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let none = || py.None().into_bound(py);
        let given = Self {
            position: position.clone().unbind(),
            point_id: point_id.cloned().unwrap_or_else(none).unbind(),
            snap: snap.cloned().unwrap_or_else(none).unbind(),
        };
        let value: native::DrawingPoint = parsed(given.packet(py)?.as_any())?;
        checked(py, value.validate())?;
        Ok(Self {
            position: position_tuple(py, value.position)?.into_any().unbind(),
            ..given
        })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }
    #[getter]
    fn point_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.point_id.clone_ref(py)
    }
    #[getter]
    fn snap(&self, py: Python<'_>) -> Py<PyAny> {
        self.snap.clone_ref(py)
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

fn unsupported_tool(py: Python<'_>) -> PyErr {
    refused(py, "INVALID_TOOL", "unsupported drawing tool")
}

/// What a finished drawing asks the document for: a tool, two inputs and its parameters.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct DrawingIntent {
    kind: Py<PyAny>,
    points: Py<PyAny>,
    parameters: Py<PyAny>,
    observed_document_id: Py<PyAny>,
    observed_revision: Py<PyAny>,
}

impl Record for DrawingIntent {
    const RECORD_NAME: &'static str = "DrawingIntent";
    const FIELDS: &'static [&'static str] = &[
        "kind",
        "points",
        "parameters",
        "observed_document_id",
        "observed_revision",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.kind,
                &self.points,
                &self.parameters,
                &self.observed_document_id,
                &self.observed_revision,
            ],
        )
    }
}

impl DrawingIntent {
    fn from_value(py: Python<'_>, value: &native::DrawingIntent) -> PyResult<Self> {
        Ok(Self {
            kind: kind_name(py, value.kind)?,
            points: points_tuple(py, &value.points)?.into_any().unbind(),
            parameters: parameters_tuple(py, &value.parameters)?.into_any().unbind(),
            observed_document_id: text(py, &value.observed_document_id),
            observed_revision: value.observed_revision.into_py_any(py)?,
        })
    }

    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("kind", &self.kind)?;
        packet.set_item("points", packets_of(self.points.bind(py))?)?;
        packet.set_item("parameters", &self.parameters)?;
        packet.set_item("observed_document_id", &self.observed_document_id)?;
        packet.set_item("observed_revision", &self.observed_revision)?;
        Ok(packet)
    }
}

#[pymethods]
impl DrawingIntent {
    #[new]
    fn new(
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        points: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        observed_document_id: &Bound<'_, PyAny>,
        observed_revision: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        if named::<native::DrawingKind>(kind)?.is_none() {
            return Err(unsupported_tool(py));
        }
        let given = Self {
            kind: kind.clone().unbind(),
            points: points.clone().unbind(),
            parameters: parameters.clone().unbind(),
            observed_document_id: observed_document_id.clone().unbind(),
            observed_revision: observed_revision.clone().unbind(),
        };
        let value: native::DrawingIntent = parsed(given.packet(py)?.as_any())?;
        checked(py, value.validate())?;
        Ok(Self {
            points: py
                .get_type::<PyTuple>()
                .call1((points,))?
                .into_any()
                .unbind(),
            parameters: parameters_tuple(py, &value.parameters)?.into_any().unbind(),
            ..given
        })
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    #[getter]
    fn points(&self, py: Python<'_>) -> Py<PyAny> {
        self.points.clone_ref(py)
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> Py<PyAny> {
        self.parameters.clone_ref(py)
    }
    #[getter]
    fn observed_document_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.observed_document_id.clone_ref(py)
    }
    #[getter]
    fn observed_revision(&self, py: Python<'_>) -> Py<PyAny> {
        self.observed_revision.clone_ref(py)
    }
    /// The named parameter, or `default` when the intent has none of that name.
    #[pyo3(signature = (name, default = None))]
    fn parameter<'py>(
        &self,
        py: Python<'py>,
        name: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let none = py.None().into_bound(py);
        py.get_type::<PyDict>()
            .call1((self.parameters.bind(py),))?
            .call_method1("get", (name, default.unwrap_or(&none)))
    }
    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.packet(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(
        slf: &Bound<'py, Self>,
        changes: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        record_replace(slf, changes)
    }
}

/// What a drawing session shows now: its stage, hint, inputs and the intent so far.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct DrawingPreview {
    kind: Py<PyAny>,
    method: Py<PyAny>,
    stage: Py<PyAny>,
    hint: Py<PyAny>,
    points: Py<PyAny>,
    parameters: Py<PyAny>,
    valid: Py<PyAny>,
    diagnostic: Py<PyAny>,
    intent: Py<PyAny>,
    centered: Py<PyAny>,
}

impl Record for DrawingPreview {
    const RECORD_NAME: &'static str = "DrawingPreview";
    const FIELDS: &'static [&'static str] = &[
        "kind",
        "method",
        "stage",
        "hint",
        "points",
        "parameters",
        "valid",
        "diagnostic",
        "intent",
        "centered",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.kind,
                &self.method,
                &self.stage,
                &self.hint,
                &self.points,
                &self.parameters,
                &self.valid,
                &self.diagnostic,
                &self.intent,
                &self.centered,
            ],
        )
    }
}

impl DrawingPreview {
    fn object(py: Python<'_>, value: &native::DrawingPreview) -> PyResult<Py<Self>> {
        Py::new(
            py,
            Self {
                kind: kind_name(py, value.kind)?,
                method: text(py, value.method.name()),
                stage: text(py, &value.stage),
                hint: text(py, &value.hint),
                points: points_tuple(py, &value.points)?.into_any().unbind(),
                parameters: parameters_tuple(py, &value.parameters)?.into_any().unbind(),
                valid: boolean(py, value.valid),
                diagnostic: text(py, &value.diagnostic),
                intent: match &value.intent {
                    Some(intent) => Py::new(py, DrawingIntent::from_value(py, intent)?)?.into_any(),
                    None => py.None(),
                },
                centered: boolean(py, value.centered),
            },
        )
    }
}

#[pymethods]
impl DrawingPreview {
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    /// How the session reads its clicks: one of the kind's `DRAWING_METHODS`.
    #[getter]
    fn method(&self, py: Python<'_>) -> Py<PyAny> {
        self.method.clone_ref(py)
    }
    #[getter]
    fn stage(&self, py: Python<'_>) -> Py<PyAny> {
        self.stage.clone_ref(py)
    }
    #[getter]
    fn hint(&self, py: Python<'_>) -> Py<PyAny> {
        self.hint.clone_ref(py)
    }
    #[getter]
    fn points(&self, py: Python<'_>) -> Py<PyAny> {
        self.points.clone_ref(py)
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> Py<PyAny> {
        self.parameters.clone_ref(py)
    }
    #[getter]
    fn valid(&self, py: Python<'_>) -> Py<PyAny> {
        self.valid.clone_ref(py)
    }
    #[getter]
    fn diagnostic(&self, py: Python<'_>) -> Py<PyAny> {
        self.diagnostic.clone_ref(py)
    }
    #[getter]
    fn intent(&self, py: Python<'_>) -> Py<PyAny> {
        self.intent.clone_ref(py)
    }
    /// Whether the first click is the shape's middle: see `DrawingSession.set_centered`.
    #[getter]
    fn centered(&self, py: Python<'_>) -> Py<PyAny> {
        self.centered.clone_ref(py)
    }
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        record_eq(slf, other)
    }
    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        record_hash(slf)
    }
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        record_repr(slf)
    }
}

/// A numeric local-plane to logical-pixel projection; no host callback runs.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct Projection {
    inner: native::Projection,
}

fn raw<T: DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    from_python(value, "INVALID_SCHEMA")
}

#[pymethods]
impl Projection {
    #[new]
    fn new(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: checked(py, native::Projection::new(parsed(matrix)?))?,
        })
    }
    #[staticmethod]
    fn from_camera(
        py: Python<'_>,
        matrix: &Bound<'_, PyAny>,
        viewport: &Bound<'_, PyAny>,
        plane: &Bound<'_, PyAny>,
        scale: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let plane: Plane = parsed(plane)?;
        Ok(Self {
            inner: checked(
                py,
                native::Projection::from_camera(
                    parsed(matrix)?,
                    parsed(viewport)?,
                    &plane,
                    parsed(scale)?,
                ),
            )?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (scale = None, offset = None))]
    fn affine(
        py: Python<'_>,
        scale: Option<&Bound<'_, PyAny>>,
        offset: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: checked(
                py,
                native::Projection::affine(
                    scale.map(parsed).transpose()?.unwrap_or([1.0; 2]),
                    offset.map(parsed).transpose()?.unwrap_or([0.0; 2]),
                ),
            )?,
        })
    }
    /// The logical-pixel point of a local one, or None behind the camera.
    fn project(&self, point: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 2]>> {
        Ok(self.inner.project(raw(point)?))
    }
    fn __call__(&self, point: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 2]>> {
        self.project(point)
    }
    /// The local point under a logical-pixel pointer, or None.
    fn pointer_local(&self, pointer: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 2]>> {
        Ok(self.inner.pointer_local(raw(pointer)?))
    }
}

/// The snaps near a pointer, nearest first. Guides reach to `domain`, a `RectDomain`, when
/// one is given: the domain an edit in progress has grown to, which they are drawn to.
/// `exclude_ids` leaves out points and sources, a source with its points; `stretched_ids`
/// names sources a move reshapes, which offer nothing while their points stay targets.
/// `face_profiles`, `CompiledProfile`s of closed shapes, offer the centres of their faces.
/// The sketch's origin is a vertex and its axes are lines, with the reference kind `datum`:
/// `SKETCH_ORIGIN` or `SKETCH_AXES` in `exclude_ids` leaves them out.
#[pyfunction]
#[pyo3(signature = (document, pointer_local, project, *, pointer_screen = None, settings = None, allowed_kinds = None, exclude_ids = None, stretched_ids = None, acquired = None, anchor = None, profile = None, face_profiles = None, domain = None))]
#[allow(clippy::too_many_arguments)]
fn query_snaps<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    pointer_local: &Bound<'py, PyAny>,
    project: &Bound<'py, PyAny>,
    pointer_screen: Option<&Bound<'py, PyAny>>,
    settings: Option<&Bound<'py, PyAny>>,
    allowed_kinds: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] exclude_ids: Option<
        &Bound<'py, PyAny>,
    >,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] stretched_ids: Option<
        &Bound<'py, PyAny>,
    >,
    acquired: Option<&Bound<'py, PyAny>>,
    anchor: Option<&Bound<'py, PyAny>>,
    profile: Option<&Bound<'py, PyAny>>,
    face_profiles: Option<&Bound<'py, PyAny>>,
    domain: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let faces = match tuple_of(py, face_profiles)? {
        Some(profiles) => profiles
            .try_iter()?
            .map(|profile| {
                Ok(profile?
                    .cast::<CompiledProfile>()
                    .map_err(|_| PyTypeError::new_err("expected CompiledProfile face profiles"))?
                    .get()
                    .inner
                    .clone())
            })
            .collect::<PyResult<Vec<_>>>()?,
        None => vec![],
    };
    let domain = domain
        .map(|domain| {
            domain
                .cast::<RectDomain>()
                .map_err(|_| PyTypeError::new_err("expected a RectDomain"))
                .map(|domain| {
                    let inner = &domain.get().inner;
                    Domain {
                        minimum: inner.minimum,
                        maximum: inner.maximum,
                    }
                })
        })
        .transpose()?;
    // `settings or SnapSettings()`: anything falsy gives the defaults.
    let settings = match settings {
        Some(settings) if settings.is_truthy()? => Some(settings),
        _ => None,
    };
    let document = document_of(document)?;
    let projection = projection_of(project)?;
    let settings = settings.map(packet_of).transpose()?;
    let allowed_kinds = tuple_of(py, allowed_kinds)?;
    let exclude = tuple_of(py, exclude_ids)?;
    let stretched = tuple_of(py, stretched_ids)?;
    let acquired = acquired.map(packet_of).transpose()?;
    let exclude = strings_of(exclude.as_ref(), &[])?;
    let stretched = strings_of(stretched.as_ref(), &[])?;
    let profile = profile
        .map(|profile| {
            profile
                .cast::<CompiledProfile>()
                .map_err(|_| PyTypeError::new_err("expected a CompiledProfile"))
        })
        .transpose()?
        .map(|profile| profile.get().inner.clone());
    let pointer_local = parsed(pointer_local)?;
    let pointer_screen = pointer_screen.map(parsed).transpose()?;
    let allowed_kinds: Option<BTreeSet<native::SnapKind>> =
        allowed_kinds.as_ref().map(parsed).transpose()?;
    let anchor = anchor.map(parsed).transpose()?;
    let settings: native::SnapSettings = settings
        .as_ref()
        .map(parsed)
        .transpose()?
        .unwrap_or_default();
    let acquired: Option<native::SnapCandidate> = acquired.as_ref().map(parsed).transpose()?;
    let inner = document.get().inner.clone();
    let projection = &projection.get().inner;
    let hits = checked(
        py,
        py.detach(|| {
            let faces: Vec<_> = faces.iter().map(|face| face.as_ref()).collect();
            native::query_drawn_snaps(
                &inner,
                profile.as_deref(),
                &faces,
                pointer_local,
                projection,
                pointer_screen,
                &settings,
                allowed_kinds.as_ref(),
                &exclude,
                &stretched,
                acquired.as_ref(),
                anchor,
                domain.as_ref(),
            )
        }),
    )?;
    let objects = hits
        .iter()
        .map(|hit| Py::new(py, SnapCandidate::from_value(py, hit)?))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, objects)
}

/// The sources near a pointer, nearest first.
#[pyfunction]
#[pyo3(signature = (document, pointer_local, project, *, pointer_screen = None, radius_px = None, exclude_ids = None, allowed_kinds = None))]
fn query_hits<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    pointer_local: &Bound<'py, PyAny>,
    project: &Bound<'py, PyAny>,
    pointer_screen: Option<&Bound<'py, PyAny>>,
    radius_px: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] exclude_ids: Option<
        &Bound<'py, PyAny>,
    >,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] allowed_kinds: Option<
        &Bound<'py, PyAny>,
    >,
) -> PyResult<Bound<'py, PyTuple>> {
    let document = document_of(document)?;
    let projection = projection_of(project)?;
    let exclude = tuple_of(py, exclude_ids)?;
    let allowed = tuple_of(py, allowed_kinds)?;
    let exclude = strings_of(exclude.as_ref(), &[])?;
    let allowed = strings_of(allowed.as_ref(), &["point", "entity"])?;
    let pointer_local = parsed(pointer_local)?;
    let pointer_screen = pointer_screen.map(parsed).transpose()?;
    let radius_px = radius_px.map(parsed).transpose()?.unwrap_or(8.0);
    let inner = document.get().inner.clone();
    let projection = &projection.get().inner;
    let hits = checked(
        py,
        py.detach(|| {
            native::query_hits(
                &inner,
                pointer_local,
                projection,
                pointer_screen,
                radius_px,
                &exclude,
                &allowed,
            )
        }),
    )?;
    let objects = hits
        .iter()
        .map(|hit| Py::new(py, HitResult::from_value(py, hit)?))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, objects)
}

/// The source points inside the screen box between two corners.
#[pyfunction]
fn query_box_points<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    project: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let document = document_of(document)?;
    let projection = projection_of(project)?;
    let references = checked(
        py,
        native::query_box_points(
            &document.get().inner,
            parsed(first)?,
            parsed(second)?,
            &projection.get().inner,
        ),
    )?;
    references_tuple(py, &references)
}

/// The domain-clipped construction guides of an entity, as pairs of end points.
#[pyfunction]
fn guide_segments<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    entity_id: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let document = document_of(document)?;
    let segments = checked(py, native::guide_segments(&document.get().inner, entity_id))?
        .into_iter()
        .map(|[start, end]| {
            PyTuple::new(py, [position_tuple(py, start)?, position_tuple(py, end)?])
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, segments)
}

/// Each point's dashed guides along the drawing X and Y axes, clipped to the domain, as
/// (point ID, "horizontal" or "vertical", (start, end)). A guide several points share is
/// listed once, and none lies where a line's support or an arc's tangent ray draws. Points
/// in `exclude_points` have none.
#[pyfunction]
#[pyo3(signature = (document, *, exclude_points = None))]
fn point_guides<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    exclude_points: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let document = document_of(document)?;
    let inner = &document.get().inner;
    let exclude = tuple_of(py, exclude_points)?;
    let exclude = strings_of(exclude.as_ref(), &[])?;
    let excluded: BTreeSet<&str> = exclude.iter().map(String::as_str).collect();
    let guides = checked(
        py,
        native::point_guides(inner, &inner.domain, &excluded, &BTreeSet::new()),
    )?
    .into_iter()
    .map(|guide| {
        let segment = PyTuple::new(
            py,
            [
                position_tuple(py, guide.start)?,
                position_tuple(py, guide.end)?,
            ],
        )?;
        (guide.point_id, guide.axis, segment).into_pyobject(py)
    })
    .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, guides)
}

/// The candidate `step` places after `current`, wrapping; hits and snaps both cycle.
#[pyfunction]
#[pyo3(signature = (candidates, current = None, step = None))]
fn cycle_candidate<'py>(
    py: Python<'py>,
    candidates: &Bound<'py, PyAny>,
    current: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] step: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let step = or_default(py, step, 1)?;
    if !step.is_exact_instance_of::<PyInt>() {
        return Err(refused(
            py,
            "INVALID_CYCLE",
            "cycle step must be an integer",
        ));
    }
    let hits = candidates.is_truthy()? && candidates.get_item(0)?.is_instance_of::<HitResult>();
    if hits {
        for candidate in candidates.try_iter()? {
            if !candidate?.is_instance_of::<HitResult>() {
                return Err(refused(
                    py,
                    "INVALID_CYCLE",
                    "hit cycling needs hit records",
                ));
            }
        }
    }
    let packets = packets_of(candidates)?;
    let current = current.map(packet_of).transpose()?;
    let step: i64 = step.extract()?;
    if hits {
        let candidates: Vec<native::HitResult> = parsed(packets.as_any())?;
        let current: Option<native::HitResult> = current.as_ref().map(parsed).transpose()?;
        let cycled = checked(py, native::cycle_hits(&candidates, current.as_ref(), step))?;
        return cycled
            .map(|hit| -> PyResult<Bound<'py, PyAny>> {
                Ok(Bound::new(py, HitResult::from_value(py, &hit)?)?.into_any())
            })
            .transpose();
    }
    let candidates: Vec<native::SnapCandidate> = parsed(packets.as_any())?;
    let current: Option<native::SnapCandidate> = current.as_ref().map(parsed).transpose()?;
    native::cycle_candidate(&candidates, current.as_ref(), step)
        .map(|snap| -> PyResult<Bound<'py, PyAny>> {
            Ok(Bound::new(py, SnapCandidate::from_value(py, &snap)?)?.into_any())
        })
        .transpose()
}

/// A drawing tool's session: inputs placed one at a time until an intent is ready.
/// `method` is one of the kind's `DRAWING_METHODS`; None is the kind's first. `sides` is a
/// polygon's number of sides, within `POLYGON_SIDES`; None is a triangle's.
#[pyclass(module = "eas3l_native.sketch")]
pub struct DrawingSession {
    inner: Mutex<native::DrawingSession>,
    kind: Py<PyAny>,
    method: Py<PyAny>,
    document: Py<SketchDocument>,
}

#[pymethods]
impl DrawingSession {
    #[new]
    #[pyo3(signature = (kind, document, preselection = None, method = None, sides = None))]
    fn new(
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        document: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] preselection: Option<
            &Bound<'_, PyAny>,
        >,
        method: Option<&Bound<'_, PyAny>>,
        sides: Option<u32>,
    ) -> PyResult<Self> {
        let Ok(document) = document.clone().cast_into::<SketchDocument>() else {
            return Err(refused(
                py,
                "INVALID_DOCUMENT",
                "expected a sketch document",
            ));
        };
        let Some(drawing_kind) = named::<native::DrawingKind>(kind)? else {
            return Err(unsupported_tool(py));
        };
        let drawing_method = match method {
            Some(method) => match named::<native::DrawingMethod>(method)? {
                Some(method) => Some(method),
                None => {
                    return Err(refused(
                        py,
                        "INVALID_METHOD",
                        "this drawing tool has no such method",
                    ))
                }
            },
            None => None,
        };
        let empty = PyTuple::empty(py).into_any();
        let mut references = vec![];
        for item in preselection.unwrap_or(&empty).try_iter()? {
            let item = item?;
            references.push(if item.is_instance_of::<PyString>() {
                let point = PyString::new(py, "point");
                Bound::new(py, SelectionRef::new(py, point.as_any(), &item, None)?)?.into_any()
            } else {
                item
            });
        }
        let packets = PyList::new(
            py,
            references
                .iter()
                .map(packet_of)
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let references: Vec<native::SelectionRef> = parsed(packets.as_any())?;
        let mut session = checked(
            py,
            native::DrawingSession::with_method(
                drawing_kind,
                drawing_method,
                document.get().inner.clone(),
                &references,
            ),
        )?;
        if let Some(sides) = sides {
            checked(py, session.set_sides(sides))?;
        }
        Ok(Self {
            kind: text(py, kind.cast::<PyString>()?.to_str()?),
            method: text(py, session.method.name()),
            inner: Mutex::new(session),
            document: document.unbind(),
        })
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    /// How the session reads its clicks: one of the kind's `DRAWING_METHODS`.
    #[getter]
    fn method(&self, py: Python<'_>) -> Py<PyAny> {
        self.method.clone_ref(py)
    }
    #[getter]
    fn document(&self, py: Python<'_>) -> Py<SketchDocument> {
        self.document.clone_ref(py)
    }
    /// The finished intent, or None until the session completes.
    #[getter]
    fn intent(&self, py: Python<'_>) -> PyResult<Option<Py<DrawingIntent>>> {
        let session = lock(py, &self.inner)?;
        session
            .intent
            .as_ref()
            .map(|intent| Py::new(py, DrawingIntent::from_value(py, intent)?))
            .transpose()
    }
    #[getter]
    fn cancelled(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(lock(py, &self.inner)?.cancelled)
    }
    /// Whether the first click is the shape's middle; a centre circle's is from the start.
    #[getter]
    fn centered(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(lock(py, &self.inner)?.centered())
    }
    /// A polygon's number of sides; a triangle's until set.
    #[getter]
    fn sides(&self, py: Python<'_>) -> PyResult<u32> {
        Ok(lock(py, &self.inner)?.sides())
    }
    #[getter]
    fn stage(&self, py: Python<'_>) -> PyResult<String> {
        Ok(lock(py, &self.inner)?.stage().into())
    }
    #[getter]
    fn hint(&self, py: Python<'_>) -> PyResult<String> {
        Ok(lock(py, &self.inner)?.preview().hint)
    }
    #[getter]
    fn preview(&self, py: Python<'_>) -> PyResult<Py<DrawingPreview>> {
        DrawingPreview::object(py, &lock(py, &self.inner)?.preview())
    }
    /// Move the pointer, optionally onto an acquired snap.
    #[pyo3(signature = (position, snap = None))]
    fn update(
        &self,
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        snap: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<DrawingPreview>> {
        let snap = snap.map(packet_of).transpose()?;
        let snap = snap.as_ref().map(parsed).transpose()?;
        let mut session = lock(py, &self.inner)?;
        let preview = checked(py, session.update(parsed(position)?, snap))?;
        DrawingPreview::object(py, &preview)
    }
    /// Type a size for the current tool; None clears it.
    fn set_numeric(
        &self,
        py: Python<'_>,
        name: &str,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<DrawingPreview>> {
        let mut session = lock(py, &self.inner)?;
        let value = value.map(parsed).transpose()?;
        let preview = checked(py, session.set_numeric(name, value))?;
        DrawingPreview::object(py, &preview)
    }
    /// Place the current input, or finish: the intent once it is complete, else None.
    #[pyo3(signature = (position = None, snap = None))]
    fn confirm(
        &self,
        py: Python<'_>,
        position: Option<&Bound<'_, PyAny>>,
        snap: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Py<DrawingIntent>>> {
        let snap = snap.map(packet_of).transpose()?;
        let snap = snap.as_ref().map(parsed).transpose()?;
        let mut session = lock(py, &self.inner)?;
        let intent = checked(py, session.confirm(position.map(parsed).transpose()?, snap))?;
        intent
            .map(|intent| Py::new(py, DrawingIntent::from_value(py, &intent)?))
            .transpose()
    }
    /// Read the first click as the shape's middle, or not, from now on: the shape grows both
    /// ways from it, and a typed size is still the whole shape's. A circle centred is a centre
    /// circle, else drawn across a diameter. A three-point arc refuses.
    fn set_centered(&self, py: Python<'_>, centered: bool) -> PyResult<Py<DrawingPreview>> {
        let preview = checked(py, lock(py, &self.inner)?.set_centered(centered))?;
        DrawingPreview::object(py, &preview)
    }
    /// Give the polygon being drawn this many sides, within `POLYGON_SIDES`: placed clicks
    /// and typed sizes stay. Any other kind refuses.
    fn set_sides(&self, py: Python<'_>, sides: u32) -> PyResult<Py<DrawingPreview>> {
        let preview = checked(py, lock(py, &self.inner)?.set_sides(sides))?;
        DrawingPreview::object(py, &preview)
    }
    /// Take back the last placed input.
    fn back(&self, py: Python<'_>) -> PyResult<Py<DrawingPreview>> {
        let preview = checked(py, lock(py, &self.inner)?.back())?;
        DrawingPreview::object(py, &preview)
    }
    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        checked(py, lock(py, &self.inner)?.cancel())
    }
}

/// A selection-mode refusal as a `CommandError`, as the add-on's calls mapped it.
fn selection_checked<T>(py: Python<'_>, value: sketch::Result<T>) -> PyResult<T> {
    value.map_err(|e| {
        mapped(
            py,
            sketch_error(py, e),
            &py.get_type::<crate::py_sketch_errors::CommandError>(),
        )
    })
}

fn selection_parsed<T: DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    from_python(value, "INVALID_SCHEMA").map_err(|e| {
        mapped(
            value.py(),
            e,
            &value
                .py()
                .get_type::<crate::py_sketch_errors::CommandError>(),
        )
    })
}

/// The selection mode's elements under the pointer, nearest first. `profile`
/// is the model's compiled output, or None while it cannot compile.
#[pyfunction]
#[pyo3(signature = (mode, document, profile, pointer_local, project, *, pointer_screen = None, radius_px = 8.0))]
#[allow(clippy::too_many_arguments)]
fn query_selection_hits<'py>(
    py: Python<'py>,
    mode: &Bound<'py, PyAny>,
    document: &Bound<'py, SketchDocument>,
    profile: Option<&Bound<'py, CompiledProfile>>,
    pointer_local: &Bound<'py, PyAny>,
    project: &Bound<'py, Projection>,
    pointer_screen: Option<&Bound<'py, PyAny>>,
    radius_px: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let mode = selection_parsed(mode)?;
    let pointer_local = selection_parsed(pointer_local)?;
    let pointer_screen = pointer_screen.map(selection_parsed).transpose()?;
    let document = document.get().inner.clone();
    let profile = profile.map(|p| p.get().inner.clone());
    let projection = project.get().inner.clone();
    let hits = selection_checked(
        py,
        py.detach(|| {
            native::query_selection_hits(
                mode,
                &document,
                profile.as_deref(),
                pointer_local,
                &projection,
                pointer_screen,
                radius_px,
            )
        }),
    )?;
    let hits = hits
        .iter()
        .map(|hit| Py::new(py, HitResult::from_value(py, hit)?))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, hits)
}

/// What a box dragged between two screen points selects in the mode.
#[pyfunction]
fn query_selection_box<'py>(
    py: Python<'py>,
    mode: &Bound<'py, PyAny>,
    document: &Bound<'py, SketchDocument>,
    profile: Option<&Bound<'py, CompiledProfile>>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    project: &Bound<'py, Projection>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mode = selection_parsed(mode)?;
    let (first, second) = (selection_parsed(first)?, selection_parsed(second)?);
    let document = document.get().inner.clone();
    let profile = profile.map(|p| p.get().inner.clone());
    let projection = project.get().inner.clone();
    let references = selection_checked(
        py,
        py.detach(|| {
            native::query_selection_box(
                mode,
                &document,
                profile.as_deref(),
                first,
                second,
                &projection,
            )
        }),
    )?;
    references_tuple(py, &references)
}

/// Everything the mode can select.
#[pyfunction]
fn selectable_refs<'py>(
    py: Python<'py>,
    mode: &Bound<'py, PyAny>,
    document: &Bound<'py, SketchDocument>,
    profile: Option<&Bound<'py, CompiledProfile>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mode = selection_parsed(mode)?;
    let profile = profile.map(|p| p.get().inner.clone());
    let references = selection_checked(
        py,
        native::selectable_refs(mode, &document.get().inner, profile.as_deref()),
    )?;
    references_tuple(py, &references)
}

/// The faces of a compiled output, as packets.
#[pyfunction]
fn profile_faces<'py>(
    py: Python<'py>,
    profile: &Bound<'py, CompiledProfile>,
) -> PyResult<Bound<'py, PyTuple>> {
    let faces = selection_checked(py, sketch::faces::profile_faces(&profile.get().inner))?;
    let faces = faces
        .iter()
        .map(|face| pythonize::pythonize(py, face))
        .collect::<Result<Vec<_>, _>>()?;
    PyTuple::new(py, faces)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SelectionRef>()?;
    module.add_class::<OrderedSelection>()?;
    module.add_class::<SnapSettings>()?;
    module.add_class::<SnapCandidate>()?;
    module.add_class::<HitResult>()?;
    module.add_class::<DrawingPoint>()?;
    module.add_class::<DrawingIntent>()?;
    module.add_class::<DrawingPreview>()?;
    module.add_class::<Projection>()?;
    module.add_class::<DrawingSession>()?;
    // The datums a snap on the sketch's own origin or axes refers to; `exclude_ids` takes them.
    module.add("SKETCH_ORIGIN", native::SKETCH_ORIGIN)?;
    module.add("SKETCH_AXES", native::SKETCH_AXES)?;
    module.add_function(wrap_pyfunction!(query_snaps, module)?)?;
    module.add_function(wrap_pyfunction!(query_hits, module)?)?;
    module.add_function(wrap_pyfunction!(query_box_points, module)?)?;
    module.add_function(wrap_pyfunction!(guide_segments, module)?)?;
    module.add_function(wrap_pyfunction!(point_guides, module)?)?;
    module.add_function(wrap_pyfunction!(cycle_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(query_selection_hits, module)?)?;
    module.add_function(wrap_pyfunction!(query_selection_box, module)?)?;
    module.add_function(wrap_pyfunction!(selectable_refs, module)?)?;
    module.add_function(wrap_pyfunction!(profile_faces, module)?)?;
    Ok(())
}
