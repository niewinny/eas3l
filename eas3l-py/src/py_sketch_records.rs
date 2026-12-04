//! Saved sketch records: source points and entities, operations and
//! constraints. Frozen, compared and hashed by their fields as the Python
//! dataclasses were; each holds the Python values it was given, checked as
//! the kernel's Python layer checked them and then by the native validator.
use crate::py_sketch_common::{from_python, sketch_error};
use crate::py_sketch_errors::{mapped, ConstraintValidationError, ModelError};
use crate::py_sketch_values::{flag, scalar, source_id, vector};
use eas3l_kernel::sketch::{constraints, document};
use eas3l_model::sketch::{self as model, Constraint as ConstraintValue, Entity, Operation};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass::boolean_struct::True;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;

/// A frozen record: its class name, field names and field values in order.
pub(crate) trait Record: pyo3::PyClass<Frozen = True> + Sync {
    const RECORD_NAME: &'static str;
    const FIELDS: &'static [&'static str];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>>;
    /// What `hash` reads; the fields unless one of them is a dict.
    fn hash_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.values(py)
    }
}

/// `==` between two records of exactly the same class, field by field.
pub(crate) fn record_eq<T: Record>(
    slf: &Bound<'_, T>,
    other: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    if !other.get_type().is(slf.as_any().get_type()) {
        return Ok(py.NotImplemented());
    }
    let other = other.cast::<T>()?;
    let equal = slf.get().values(py)?.eq(other.get().values(py)?)?;
    Ok(PyBool::new(py, equal).to_owned().into_any().unbind())
}

pub(crate) fn record_hash<T: Record>(slf: &Bound<'_, T>) -> PyResult<isize> {
    slf.get().hash_values(slf.py())?.hash()
}

pub(crate) fn record_repr<T: Record>(slf: &Bound<'_, T>) -> PyResult<String> {
    let values = slf.get().values(slf.py())?;
    let fields = T::FIELDS
        .iter()
        .zip(values.iter())
        .map(|(name, value)| Ok(format!("{name}={}", value.repr()?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(format!("{}({})", T::RECORD_NAME, fields.join(", ")))
}

/// `copy.replace(record, **changes)`: the constructor again, with every
/// field copied and `changes` applied, so the new values are checked.
pub(crate) fn record_replace<'py, T: Record>(
    slf: &Bound<'py, T>,
    changes: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let kwargs = PyDict::new(py);
    for (name, value) in T::FIELDS.iter().zip(slf.get().values(py)?.iter()) {
        kwargs.set_item(name, value)?;
    }
    if let Some(changes) = changes {
        kwargs.update(changes.as_mapping())?;
    }
    slf.as_any().get_type().call((), Some(&kwargs))
}

fn tuple_from<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    value
        .py()
        .get_type::<PyTuple>()
        .call1((value,))?
        .cast_into::<PyTuple>()
        .map_err(Into::into)
}

fn strings<'py>(py: Python<'py>, values: &[String]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, values)
}

/// `value` unless it was left out (or given as None), else `default`.
pub(crate) fn or_default<'py>(
    py: Python<'py>,
    value: Option<&Bound<'py, PyAny>>,
    default: impl IntoPyObject<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Some(value) => Ok(value.clone()),
        None => default.into_bound_py_any(py),
    }
}

fn validated<T: serde::de::DeserializeOwned>(packet: &Bound<'_, PyAny>) -> PyResult<T> {
    from_python(packet, "INVALID_SCHEMA")
}

/// A source point: a position in the sketch plane's local millimetres.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct Point {
    id: Py<PyAny>,
    position: Py<PyAny>,
    role: Py<PyAny>,
}

impl Record for Point {
    const RECORD_NAME: &'static str = "Point";
    const FIELDS: &'static [&'static str] = &["id", "position", "role"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.id, &self.position, &self.role])
    }
}

impl Point {
    pub(crate) fn from_value(py: Python<'_>, point: &model::Point) -> PyResult<Self> {
        Ok(Self {
            id: PyString::new(py, &point.id).into_any().unbind(),
            position: PyTuple::new(py, point.position)?.into_any().unbind(),
            role: PyString::new(py, &point.role).into_any().unbind(),
        })
    }
    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("id", &self.id)?;
        packet.set_item("position", &self.position)?;
        packet.set_item("role", &self.role)?;
        Ok(packet)
    }
}

#[pymethods]
impl Point {
    #[new]
    #[pyo3(signature = (id, position, role = None))]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] role: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        source_id(id)?;
        let position = PyTuple::new(py, vector::<2>(position, "source coordinates")?)?;
        let role = or_default(py, role, "authored")?;
        if !PyTuple::new(py, ["authored", "implicit_center", "auxiliary"])?.contains(&role)? {
            return Err(PyValueError::new_err("unsupported point role"));
        }
        let value = Self {
            id: id.clone().unbind(),
            position: position.into_any().unbind(),
            role: role.unbind(),
        };
        let point: model::Point = validated(value.packet(py)?.as_any())?;
        document::validate_point(&point).map_err(|e| sketch_error(py, e))?;
        Ok(value)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> Py<PyAny> {
        self.role.clone_ref(py)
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

fn validate_entity(py: Python<'_>, packet: &Bound<'_, PyDict>) -> PyResult<()> {
    let entity: Entity = validated(packet.as_any())?;
    document::validate_entity_value(&entity).map_err(|e| sketch_error(py, e))
}

/// A line between two source points; its support line extends past them.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct LineEntity {
    id: Py<PyAny>,
    start: Py<PyAny>,
    end: Py<PyAny>,
    construction: Py<PyAny>,
    extension: Py<PyAny>,
}

impl Record for LineEntity {
    const RECORD_NAME: &'static str = "LineEntity";
    const FIELDS: &'static [&'static str] = &["id", "start", "end", "construction", "extension"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.id,
                &self.start,
                &self.end,
                &self.construction,
                &self.extension,
            ],
        )
    }
}

impl LineEntity {
    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("id", &self.id)?;
        packet.set_item("construction", &self.construction)?;
        packet.set_item("kind", "line")?;
        packet.set_item("start", &self.start)?;
        packet.set_item("end", &self.end)?;
        packet.set_item("extension", &self.extension)?;
        Ok(packet)
    }
}

#[pymethods]
impl LineEntity {
    #[new]
    #[pyo3(signature = (id, start, end, construction = None, extension = None))]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] construction: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] extension: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        for value in [id, start, end] {
            source_id(value)?;
        }
        let construction = or_default(py, construction, false)?;
        flag(&construction)?;
        let extension = or_default(py, extension, "infinite_support")?;
        if !PyTuple::new(py, ["infinite_support", "none"])?.contains(&extension)? {
            return Err(PyValueError::new_err("unsupported line extension"));
        }
        let value = Self {
            id: id.clone().unbind(),
            start: start.clone().unbind(),
            end: end.clone().unbind(),
            construction: construction.unbind(),
            extension: extension.unbind(),
        };
        validate_entity(py, &value.packet(py)?)?;
        Ok(value)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn start(&self, py: Python<'_>) -> Py<PyAny> {
        self.start.clone_ref(py)
    }
    #[getter]
    fn end(&self, py: Python<'_>) -> Py<PyAny> {
        self.end.clone_ref(py)
    }
    #[getter]
    fn construction(&self, py: Python<'_>) -> Py<PyAny> {
        self.construction.clone_ref(py)
    }
    #[getter]
    fn extension(&self, py: Python<'_>) -> Py<PyAny> {
        self.extension.clone_ref(py)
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

/// A circle about a source point.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct CircleEntity {
    id: Py<PyAny>,
    center: Py<PyAny>,
    radius: Py<PyAny>,
    construction: Py<PyAny>,
}

impl Record for CircleEntity {
    const RECORD_NAME: &'static str = "CircleEntity";
    const FIELDS: &'static [&'static str] = &["id", "center", "radius", "construction"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [&self.id, &self.center, &self.radius, &self.construction],
        )
    }
}

impl CircleEntity {
    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("id", &self.id)?;
        packet.set_item("construction", &self.construction)?;
        packet.set_item("kind", "circle")?;
        packet.set_item("center", &self.center)?;
        packet.set_item("radius", &self.radius)?;
        Ok(packet)
    }
}

#[pymethods]
impl CircleEntity {
    #[new]
    #[pyo3(signature = (id, center, radius, construction = None))]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        center: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] construction: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        source_id(id)?;
        source_id(center)?;
        let construction = or_default(py, construction, false)?;
        flag(&construction)?;
        let radius = scalar(radius, "source number")?;
        if radius <= 0.0 {
            return Err(PyValueError::new_err("circle radius must be positive"));
        }
        let value = Self {
            id: id.clone().unbind(),
            center: center.clone().unbind(),
            radius: radius.into_pyobject(py)?.into_any().unbind(),
            construction: construction.unbind(),
        };
        validate_entity(py, &value.packet(py)?)?;
        Ok(value)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn center(&self, py: Python<'_>) -> Py<PyAny> {
        self.center.clone_ref(py)
    }
    #[getter]
    fn radius(&self, py: Python<'_>) -> Py<PyAny> {
        self.radius.clone_ref(py)
    }
    #[getter]
    fn construction(&self, py: Python<'_>) -> Py<PyAny> {
        self.construction.clone_ref(py)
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

/// A minor arc or semicircle from `start` to `end` about `center`.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct ArcEntity {
    id: Py<PyAny>,
    start: Py<PyAny>,
    end: Py<PyAny>,
    center: Py<PyAny>,
    clockwise: Py<PyAny>,
    construction: Py<PyAny>,
    extension: Py<PyAny>,
}

impl Record for ArcEntity {
    const RECORD_NAME: &'static str = "ArcEntity";
    const FIELDS: &'static [&'static str] = &[
        "id",
        "start",
        "end",
        "center",
        "clockwise",
        "construction",
        "extension",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.id,
                &self.start,
                &self.end,
                &self.center,
                &self.clockwise,
                &self.construction,
                &self.extension,
            ],
        )
    }
}

impl ArcEntity {
    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        packet.set_item("id", &self.id)?;
        packet.set_item("construction", &self.construction)?;
        packet.set_item("kind", "arc")?;
        packet.set_item("start", &self.start)?;
        packet.set_item("end", &self.end)?;
        packet.set_item("center", &self.center)?;
        packet.set_item("clockwise", &self.clockwise)?;
        packet.set_item("extension", &self.extension)?;
        Ok(packet)
    }
}

#[pymethods]
impl ArcEntity {
    #[new]
    #[pyo3(signature = (id, start, end, center, clockwise, construction = None, extension = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        center: &Bound<'_, PyAny>,
        clockwise: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] construction: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] extension: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        for value in [id, start, end, center] {
            source_id(value)?;
        }
        flag(clockwise)?;
        let construction = or_default(py, construction, false)?;
        flag(&construction)?;
        let extension = or_default(py, extension, "tangent_rays")?;
        if !PyTuple::new(py, ["tangent_rays", "none"])?.contains(&extension)? {
            return Err(PyValueError::new_err("unsupported arc extension"));
        }
        let value = Self {
            id: id.clone().unbind(),
            start: start.clone().unbind(),
            end: end.clone().unbind(),
            center: center.clone().unbind(),
            clockwise: clockwise.clone().unbind(),
            construction: construction.unbind(),
            extension: extension.unbind(),
        };
        validate_entity(py, &value.packet(py)?)?;
        Ok(value)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn start(&self, py: Python<'_>) -> Py<PyAny> {
        self.start.clone_ref(py)
    }
    #[getter]
    fn end(&self, py: Python<'_>) -> Py<PyAny> {
        self.end.clone_ref(py)
    }
    #[getter]
    fn center(&self, py: Python<'_>) -> Py<PyAny> {
        self.center.clone_ref(py)
    }
    #[getter]
    fn clockwise(&self, py: Python<'_>) -> Py<PyAny> {
        self.clockwise.clone_ref(py)
    }
    #[getter]
    fn construction(&self, py: Python<'_>) -> Py<PyAny> {
        self.construction.clone_ref(py)
    }
    #[getter]
    fn extension(&self, py: Python<'_>) -> Py<PyAny> {
        self.extension.clone_ref(py)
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

/// The Python record of a native entity, of its own class.
pub(crate) fn entity_object(py: Python<'_>, entity: &Entity) -> PyResult<Py<PyAny>> {
    let text = |value: &str| PyString::new(py, value).into_any().unbind();
    let flag = |value: bool| PyBool::new(py, value).to_owned().into_any().unbind();
    Ok(match entity {
        Entity::Line {
            id,
            start,
            end,
            construction,
            extension,
        } => Py::new(
            py,
            LineEntity {
                id: text(id),
                start: text(start),
                end: text(end),
                construction: flag(*construction),
                extension: text(extension),
            },
        )?
        .into_any(),
        Entity::Circle {
            id,
            center,
            radius,
            construction,
        } => Py::new(
            py,
            CircleEntity {
                id: text(id),
                center: text(center),
                radius: radius.into_pyobject(py)?.into_any().unbind(),
                construction: flag(*construction),
            },
        )?
        .into_any(),
        Entity::Arc {
            id,
            start,
            end,
            center,
            clockwise,
            construction,
            extension,
        } => Py::new(
            py,
            ArcEntity {
                id: text(id),
                start: text(start),
                end: text(end),
                center: text(center),
                clockwise: flag(*clockwise),
                construction: flag(*construction),
                extension: text(extension),
            },
        )?
        .into_any(),
    })
}

/// The saved-source packet of an entity record; anything else is refused.
pub(crate) fn entity_packet<'py>(entity: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = entity.py();
    if let Ok(line) = entity.cast::<LineEntity>() {
        return line.get().packet(py);
    }
    if let Ok(circle) = entity.cast::<CircleEntity>() {
        return circle.get().packet(py);
    }
    if let Ok(arc) = entity.cast::<ArcEntity>() {
        return arc.get().packet(py);
    }
    Err(PyValueError::new_err("unsupported source entity"))
}

/// `list` or `tuple` only, as a tuple; anything else is a `ModelError`.
pub(crate) fn sequence<'py>(
    value: &Bound<'py, PyAny>,
    label: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = value.py();
    if let Ok(tuple) = value.cast_exact::<PyTuple>() {
        return Ok(tuple.clone());
    }
    if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
        return tuple_from(value);
    }
    Err(crate::py_sketch_errors::raised(
        &py.get_type::<ModelError>(),
        "INVALID_SEQUENCE",
        format!("{label} must be an array"),
        &[],
    ))
}

fn model_mapped(py: Python<'_>, error: PyErr) -> PyErr {
    mapped(py, error, &py.get_type::<ModelError>())
}

/// One operation of a sketch: a leaf over sources or a Boolean of inputs.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SketchOperation {
    pub(crate) value: Operation,
    id: Py<PyAny>,
    kind: Py<PyAny>,
    inputs: Py<PyTuple>,
    sources: Py<PyTuple>,
    rings: Py<PyTuple>,
    blend_width: Py<PyAny>,
}

impl Record for SketchOperation {
    const RECORD_NAME: &'static str = "SketchOperation";
    const FIELDS: &'static [&'static str] = &[
        "id",
        "kind",
        "inputs",
        "sources",
        "rings",
        "recipe",
        "blend_width",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                self.id.bind(py).clone(),
                self.kind.bind(py).clone(),
                self.inputs.bind(py).clone().into_any(),
                self.sources.bind(py).clone().into_any(),
                self.rings.bind(py).clone().into_any(),
                self.recipe_object(py)?,
                self.blend_width.bind(py).clone(),
            ],
        )
    }
    fn hash_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let recipe = match &self.value.recipe {
            Some(recipe) => {
                PyString::new(py, &crate::py_sketch_values::hash_text(recipe)?).into_any()
            }
            None => py.None().into_bound(py),
        };
        PyTuple::new(
            py,
            [
                self.id.bind(py).clone(),
                self.kind.bind(py).clone(),
                self.inputs.bind(py).clone().into_any(),
                self.sources.bind(py).clone().into_any(),
                self.rings.bind(py).clone().into_any(),
                recipe,
                self.blend_width.bind(py).clone(),
            ],
        )
    }
}

impl SketchOperation {
    fn recipe_object<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // Fields in declaration order, and each boundary key a list, as the
        // recipe record wrote its packet.
        let Some(recipe) = &self.value.recipe else {
            return Ok(py.None().into_bound(py));
        };
        let packet = pythonize::pythonize(py, recipe)?.cast_into::<PyDict>()?;
        let loops = recipe
            .boundary_signature
            .iter()
            .map(|keys| {
                let keys = keys
                    .iter()
                    .map(|(source, role, side)| {
                        PyList::new(
                            py,
                            [
                                source.into_bound_py_any(py)?,
                                role.into_bound_py_any(py)?,
                                side.into_bound_py_any(py)?,
                            ],
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                PyList::new(py, keys)
            })
            .collect::<PyResult<Vec<_>>>()?;
        packet.set_item("boundary_signature", PyList::new(py, loops)?)?;
        Ok(packet.into_any())
    }

    pub(crate) fn from_value(py: Python<'_>, value: &Operation) -> PyResult<Self> {
        let rings = value
            .rings
            .iter()
            .map(|ring| strings(py, ring))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            id: PyString::new(py, &value.id).into_any().unbind(),
            kind: pythonize::pythonize(py, &value.kind)?.unbind(),
            inputs: strings(py, &value.inputs)?.unbind(),
            sources: strings(py, &value.sources)?.unbind(),
            rings: PyTuple::new(py, rings)?.unbind(),
            blend_width: value.blend_width.into_pyobject(py)?.into_any().unbind(),
            value: value.clone(),
        })
    }

    /// The saved packet, from the Python values this record holds.
    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rings = self
            .rings
            .bind(py)
            .iter()
            .map(|ring| PyList::new(py, ring.cast::<PyTuple>()?.iter()))
            .collect::<PyResult<Vec<_>>>()?;
        let packet = PyDict::new(py);
        packet.set_item("id", &self.id)?;
        packet.set_item("kind", &self.kind)?;
        packet.set_item("inputs", PyList::new(py, self.inputs.bind(py).iter())?)?;
        packet.set_item("sources", PyList::new(py, self.sources.bind(py).iter())?)?;
        packet.set_item("rings", PyList::new(py, rings)?)?;
        packet.set_item("recipe", self.recipe_object(py)?)?;
        packet.set_item("blend_width", &self.blend_width)?;
        Ok(packet)
    }
}

pub(crate) fn operation_kind_name(kind: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(name) = kind.cast::<PyString>() else {
        return Ok(false);
    };
    let name = name.to_str()?;
    Ok(
        serde_json::from_value::<model::OperationKind>(serde_json::Value::String(name.into()))
            .is_ok(),
    )
}

#[pymethods]
impl SketchOperation {
    #[new]
    #[pyo3(signature = (id, kind, inputs = None, sources = None, rings = None, recipe = None, blend_width = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        kind: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] inputs: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] sources: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] rings: Option<
            &Bound<'_, PyAny>,
        >,
        recipe: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] blend_width: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        if !operation_kind_name(kind)? {
            return Err(crate::py_sketch_errors::raised(
                &py.get_type::<ModelError>(),
                "INVALID_OPERATION",
                "expected an operation kind name",
                &[],
            ));
        }
        let empty = PyTuple::empty(py).into_any();
        let inputs = sequence(inputs.unwrap_or(&empty), "inputs")?;
        let sources = sequence(sources.unwrap_or(&empty), "sources")?;
        let rings = sequence(rings.unwrap_or(&empty), "rings")?
            .iter()
            .map(|ring| sequence(&ring, "ring"))
            .collect::<PyResult<Vec<_>>>()?;
        let blend_width = or_default(py, blend_width, 0.0)?;
        let recipe = match recipe {
            Some(recipe) if !recipe.is_none() => {
                Some(validated::<model::RegionRecipe>(recipe).map_err(|e| model_mapped(py, e))?)
            }
            _ => None,
        };
        let mut value = Self {
            value: Operation {
                id: String::new(),
                kind: model::OperationKind::Circle,
                inputs: vec![],
                sources: vec![],
                rings: vec![],
                recipe,
                blend_width: 0.0,
            },
            id: id.clone().unbind(),
            kind: kind.clone().unbind(),
            inputs: inputs.unbind(),
            sources: sources.unbind(),
            rings: PyTuple::new(py, rings)?.unbind(),
            blend_width: blend_width.unbind(),
        };
        let operation: Operation =
            validated(value.packet(py)?.as_any()).map_err(|e| model_mapped(py, e))?;
        document::validate_operation(&operation)
            .map_err(|e| model_mapped(py, sketch_error(py, e)))?;
        value.value = operation;
        Ok(value)
    }
    /// The saved packet of `packet` checked, as a record.
    #[staticmethod]
    fn from_packet(py: Python<'_>, packet: &Bound<'_, PyAny>) -> PyResult<Self> {
        let operation: Operation = validated(packet).map_err(|e| model_mapped(py, e))?;
        document::validate_operation(&operation)
            .map_err(|e| model_mapped(py, sketch_error(py, e)))?;
        Self::from_value(py, &operation)
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    #[getter]
    fn inputs(&self, py: Python<'_>) -> Py<PyTuple> {
        self.inputs.clone_ref(py)
    }
    #[getter]
    fn sources(&self, py: Python<'_>) -> Py<PyTuple> {
        self.sources.clone_ref(py)
    }
    #[getter]
    fn rings(&self, py: Python<'_>) -> Py<PyTuple> {
        self.rings.clone_ref(py)
    }
    /// The region recipe a picked region keeps, as its saved packet, or None.
    #[getter]
    fn recipe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.recipe_object(py)
    }
    #[getter]
    fn blend_width(&self, py: Python<'_>) -> Py<PyAny> {
        self.blend_width.clone_ref(py)
    }
    /// The source ids the operation reads, its sources first and then its rings'.
    #[getter]
    fn source_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        strings(py, &self.value.source_ids())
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

fn constraint_mapped(py: Python<'_>, error: PyErr) -> PyErr {
    mapped(py, error, &py.get_type::<ConstraintValidationError>())
}

fn constraint_raised(py: Python<'_>, code: &str, message: &str) -> PyErr {
    crate::py_sketch_errors::raised(
        &py.get_type::<ConstraintValidationError>(),
        code,
        message,
        &[],
    )
}

fn named<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(name) = value.cast::<PyString>() else {
        return Ok(false);
    };
    Ok(serde_json::from_value::<T>(serde_json::Value::String(name.to_str()?.into())).is_ok())
}

/// A persistent constraint between source points and entities.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct Constraint {
    id: Py<PyAny>,
    kind: Py<PyAny>,
    references: Py<PyAny>,
    value: Py<PyAny>,
    mode: Py<PyAny>,
    provenance: Py<PyAny>,
    datum: Py<PyAny>,
    datum_angle: Py<PyAny>,
    enabled: Py<PyAny>,
}

impl Record for Constraint {
    const RECORD_NAME: &'static str = "Constraint";
    const FIELDS: &'static [&'static str] = &[
        "id",
        "kind",
        "references",
        "value",
        "mode",
        "provenance",
        "datum",
        "datum_angle",
        "enabled",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.id,
                &self.kind,
                &self.references,
                &self.value,
                &self.mode,
                &self.provenance,
                &self.datum,
                &self.datum_angle,
                &self.enabled,
            ],
        )
    }
}

impl Constraint {
    pub(crate) fn from_value(py: Python<'_>, value: &ConstraintValue) -> PyResult<Self> {
        Ok(Self {
            id: PyString::new(py, &value.id).into_any().unbind(),
            kind: pythonize::pythonize(py, &value.kind)?.unbind(),
            references: strings(py, &value.references)?.into_any().unbind(),
            value: value.value.into_pyobject(py)?.into_any().unbind(),
            mode: pythonize::pythonize(py, &value.mode)?.unbind(),
            provenance: pythonize::pythonize(py, &value.provenance)?.unbind(),
            datum: PyTuple::new(py, &value.datum)?.into_any().unbind(),
            datum_angle: value.datum_angle.into_pyobject(py)?.into_any().unbind(),
            enabled: value
                .enabled
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind(),
        })
    }

    pub(crate) fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        for (name, value) in Self::FIELDS.iter().zip(self.values(py)?.iter()) {
            if *name == "enabled" && value.is_truthy()? {
                continue;
            }
            packet.set_item(name, value)?;
        }
        Ok(packet)
    }
}

#[pymethods]
impl Constraint {
    #[new]
    #[pyo3(signature = (id, kind, references, value = None, mode = None, provenance = None, datum = None, datum_angle = None, enabled = true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        id: &Bound<'_, PyAny>,
        kind: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
        value: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] mode: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] provenance: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] datum: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] datum_angle: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::flag)] enabled: bool,
    ) -> PyResult<Self> {
        let mode = or_default(py, mode, "DRIVING")?;
        let provenance = or_default(py, provenance, "EXPLICIT")?;
        if !named::<model::ConstraintKind>(kind)?
            || !named::<model::ConstraintMode>(&mode)?
            || !named::<model::ConstraintProvenance>(&provenance)?
        {
            return Err(constraint_raised(
                py,
                "INVALID_KIND",
                "kind, mode and provenance must name a constraint kind, mode and provenance",
            ));
        }
        let given = Self {
            id: id.clone().unbind(),
            kind: kind.clone().unbind(),
            references: references.clone().unbind(),
            value: or_default(py, value, py.None())?.unbind(),
            mode: mode.unbind(),
            provenance: provenance.unbind(),
            datum: or_default(py, datum, PyTuple::empty(py))?.unbind(),
            datum_angle: or_default(py, datum_angle, 0.0)?.unbind(),
            enabled: enabled.into_pyobject(py)?.to_owned().into_any().unbind(),
        };
        let checked: ConstraintValue =
            validated(given.packet(py)?.as_any()).map_err(|e| constraint_mapped(py, e))?;
        constraints::validate_constraint(&checked)
            .map_err(|e| constraint_mapped(py, sketch_error(py, e)))?;
        // The checked copies, as the Python layer kept them: tuples, floats.
        Ok(Self {
            references: strings(py, &checked.references)?.into_any().unbind(),
            value: checked.value.into_pyobject(py)?.into_any().unbind(),
            datum: PyTuple::new(py, &checked.datum)?.into_any().unbind(),
            datum_angle: checked.datum_angle.into_pyobject(py)?.into_any().unbind(),
            ..given
        })
    }
    /// The original eight fields, with an optional enabled flag for suppression.
    #[staticmethod]
    fn from_packet(py: Python<'_>, packet: &Bound<'_, PyAny>) -> PyResult<Self> {
        let Ok(packet) = packet.cast::<PyDict>() else {
            return Err(constraint_raised(
                py,
                "INVALID_PACKET",
                "unexpected or missing constraint fields",
            ));
        };
        let keys: Vec<String> = packet
            .keys()
            .iter()
            .map(|key| key.extract::<String>())
            .collect::<PyResult<_>>()
            .unwrap_or_default();
        let mut sorted = keys.clone();
        sorted.sort();
        let mut expected: Vec<String> = Self::FIELDS
            .iter()
            .filter(|field| **field != "enabled" || keys.iter().any(|key| key == "enabled"))
            .map(|f| f.to_string())
            .collect();
        expected.sort();
        if sorted != expected || keys.len() != packet.len() {
            return Err(constraint_raised(
                py,
                "INVALID_PACKET",
                "unexpected or missing constraint fields",
            ));
        }
        let item = |name: &str| {
            packet
                .get_item(name)
                .map(|v| v.unwrap_or_else(|| py.None().into_bound(py)))
        };
        if !named::<model::ConstraintKind>(&item("kind")?)?
            || !named::<model::ConstraintMode>(&item("mode")?)?
            || !named::<model::ConstraintProvenance>(&item("provenance")?)?
        {
            return Err(constraint_raised(
                py,
                "INVALID_KIND",
                "unknown kind, mode or provenance",
            ));
        }
        Self::new(
            py,
            &item("id")?,
            &item("kind")?,
            &item("references")?,
            Some(&item("value")?),
            Some(&item("mode")?),
            Some(&item("provenance")?),
            Some(&item("datum")?),
            Some(&item("datum_angle")?),
            packet
                .get_item("enabled")?
                .map(|value| crate::py_sketch_values::flag(&value))
                .transpose()?
                .unwrap_or(true),
        )
    }
    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id.clone_ref(py)
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> Py<PyAny> {
        self.kind.clone_ref(py)
    }
    #[getter]
    fn references(&self, py: Python<'_>) -> Py<PyAny> {
        self.references.clone_ref(py)
    }
    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }
    #[getter]
    fn mode(&self, py: Python<'_>) -> Py<PyAny> {
        self.mode.clone_ref(py)
    }
    #[getter]
    fn provenance(&self, py: Python<'_>) -> Py<PyAny> {
        self.provenance.clone_ref(py)
    }
    #[getter]
    fn datum(&self, py: Python<'_>) -> Py<PyAny> {
        self.datum.clone_ref(py)
    }
    #[getter]
    fn datum_angle(&self, py: Python<'_>) -> Py<PyAny> {
        self.datum_angle.clone_ref(py)
    }
    #[getter]
    fn enabled(&self, py: Python<'_>) -> Py<PyAny> {
        self.enabled.clone_ref(py)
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

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Point>()?;
    module.add_class::<LineEntity>()?;
    module.add_class::<CircleEntity>()?;
    module.add_class::<ArcEntity>()?;
    module.add_class::<SketchOperation>()?;
    module.add_class::<Constraint>()?;
    Ok(())
}
