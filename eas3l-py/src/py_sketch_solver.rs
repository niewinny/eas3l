//! The analytic constraint solver's values and entry points.
use crate::py_sketch_common::{from_python, sketch_error};
use crate::py_sketch_document::SketchDocument;
use crate::py_sketch_errors::{mapped, raised, ConstraintValidationError};
use crate::py_sketch_records::{
    or_default, record_eq, record_hash, record_replace, record_repr, Constraint, Record,
};
use eas3l_kernel::sketch::{
    constraints,
    solver::{self, SolveReport as ReportValue, SolverOptions as OptionsValue},
};
use eas3l_model::sketch::Constraint as ConstraintValue;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple, PyType};
use pyo3::IntoPyObjectExt;
use std::collections::BTreeMap;
use std::sync::Arc;

const SUCCESS: [&str; 3] = ["UNDERCONSTRAINED", "FULLY_CONSTRAINED", "REDUNDANT"];

fn strings<'py>(py: Python<'py>, values: &[String]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, values)
}

/// One finding of a solve: its code, message and the ids it names.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SolveDiagnostic {
    code: Py<PyAny>,
    message: Py<PyAny>,
    references: Py<PyAny>,
}

impl Record for SolveDiagnostic {
    const RECORD_NAME: &'static str = "SolveDiagnostic";
    const FIELDS: &'static [&'static str] = &["code", "message", "references"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.code, &self.message, &self.references])
    }
}

#[pymethods]
impl SolveDiagnostic {
    #[new]
    #[pyo3(signature = (code, message, references = None))]
    fn new(
        py: Python<'_>,
        code: &Bound<'_, PyAny>,
        message: &Bound<'_, PyAny>,
        references: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            code: code.clone().unbind(),
            message: message.clone().unbind(),
            references: or_default(py, references, PyTuple::empty(py))?.unbind(),
        })
    }
    #[getter]
    fn code(&self, py: Python<'_>) -> Py<PyAny> {
        self.code.clone_ref(py)
    }
    #[getter]
    fn message(&self, py: Python<'_>) -> Py<PyAny> {
        self.message.clone_ref(py)
    }
    #[getter]
    fn references(&self, py: Python<'_>) -> Py<PyAny> {
        self.references.clone_ref(py)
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

/// What a solve found: its status, freedom, rank and the ids in conflict.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SolveReport {
    status: Py<PyAny>,
    remaining_dof: Py<PyAny>,
    rank: Py<PyAny>,
    iterations: Py<PyAny>,
    max_residual: Py<PyAny>,
    conflicting_ids: Py<PyAny>,
    redundant_ids: Py<PyAny>,
    measurements: Py<PyAny>,
    diagnostics: Py<PyAny>,
    target_error: Py<PyAny>,
    variable_count: Py<PyAny>,
}

impl Record for SolveReport {
    const RECORD_NAME: &'static str = "SolveReport";
    const FIELDS: &'static [&'static str] = &[
        "status",
        "remaining_dof",
        "rank",
        "iterations",
        "max_residual",
        "conflicting_ids",
        "redundant_ids",
        "measurements",
        "diagnostics",
        "target_error",
        "variable_count",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.status,
                &self.remaining_dof,
                &self.rank,
                &self.iterations,
                &self.max_residual,
                &self.conflicting_ids,
                &self.redundant_ids,
                &self.measurements,
                &self.diagnostics,
                &self.target_error,
                &self.variable_count,
            ],
        )
    }
}

impl SolveReport {
    pub(crate) fn from_value(py: Python<'_>, report: &ReportValue) -> PyResult<Self> {
        let measurements = report
            .measurements
            .iter()
            .map(|(id, value)| (id.as_str(), *value).into_pyobject(py))
            .collect::<PyResult<Vec<_>>>()?;
        let diagnostics = report
            .diagnostics
            .iter()
            .map(|d| {
                Py::new(
                    py,
                    SolveDiagnostic {
                        code: PyString::new(py, &d.code).into_any().unbind(),
                        message: PyString::new(py, &d.message).into_any().unbind(),
                        references: strings(py, &d.references)?.into_any().unbind(),
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            status: pythonize::pythonize(py, &report.status)?.unbind(),
            remaining_dof: report.remaining_dof.into_py_any(py)?,
            rank: report.rank.into_py_any(py)?,
            iterations: report.iterations.into_py_any(py)?,
            max_residual: report.max_residual.into_py_any(py)?,
            conflicting_ids: strings(py, &report.conflicting_ids)?.into_any().unbind(),
            redundant_ids: strings(py, &report.redundant_ids)?.into_any().unbind(),
            measurements: PyTuple::new(py, measurements)?.into_any().unbind(),
            diagnostics: PyTuple::new(py, diagnostics)?.into_any().unbind(),
            target_error: report.target_error.into_py_any(py)?,
            variable_count: report.variable_count.into_py_any(py)?,
        })
    }

    pub(crate) fn object(py: Python<'_>, report: &ReportValue) -> PyResult<Py<Self>> {
        Py::new(py, Self::from_value(py, report)?)
    }
}

#[pymethods]
impl SolveReport {
    #[new]
    #[pyo3(signature = (status, remaining_dof = None, rank = None, iterations = None, max_residual = None, conflicting_ids = None, redundant_ids = None, measurements = None, diagnostics = None, target_error = None, variable_count = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        status: &Bound<'_, PyAny>,
        remaining_dof: Option<&Bound<'_, PyAny>>,
        rank: Option<&Bound<'_, PyAny>>,
        iterations: Option<&Bound<'_, PyAny>>,
        max_residual: Option<&Bound<'_, PyAny>>,
        conflicting_ids: Option<&Bound<'_, PyAny>>,
        redundant_ids: Option<&Bound<'_, PyAny>>,
        measurements: Option<&Bound<'_, PyAny>>,
        diagnostics: Option<&Bound<'_, PyAny>>,
        target_error: Option<&Bound<'_, PyAny>>,
        variable_count: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let empty = || PyTuple::empty(py);
        Ok(Self {
            status: status.clone().unbind(),
            remaining_dof: or_default(py, remaining_dof, 0)?.unbind(),
            rank: or_default(py, rank, 0)?.unbind(),
            iterations: or_default(py, iterations, 0)?.unbind(),
            max_residual: or_default(py, max_residual, 0.0)?.unbind(),
            conflicting_ids: or_default(py, conflicting_ids, empty())?.unbind(),
            redundant_ids: or_default(py, redundant_ids, empty())?.unbind(),
            measurements: or_default(py, measurements, empty())?.unbind(),
            diagnostics: or_default(py, diagnostics, empty())?.unbind(),
            target_error: or_default(py, target_error, 0.0)?.unbind(),
            variable_count: or_default(py, variable_count, 0)?.unbind(),
        })
    }

    /// A report from its saved packet; None stays None and a report is itself.
    #[classmethod]
    fn from_packet<'py>(
        cls: &Bound<'py, PyType>,
        packet: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        if packet.is_none() || packet.is_instance(cls)? {
            return Ok(packet.clone());
        }
        let values = PyDict::new(py);
        values.update(packet.cast::<PyDict>()?.as_mapping())?;
        let status = packet.get_item("status")?;
        let known = match status.cast::<PyString>() {
            Ok(name) => {
                let name = name.to_str()?;
                crate::py_sketch_module::solve_statuses()
                    .iter()
                    .any(|known| known == name)
            }
            Err(_) => false,
        };
        if !known {
            return Err(PyValueError::new_err(format!(
                "{} is not a valid solve status",
                status.repr()?
            )));
        }
        let tuple = |value: Bound<'py, PyAny>| py.get_type::<PyTuple>().call1((value,));
        for name in ["conflicting_ids", "redundant_ids"] {
            values.set_item(name, tuple(packet.get_item(name)?)?)?;
        }
        let measurements = packet
            .get_item("measurements")?
            .try_iter()?
            .map(|value| tuple(value?))
            .collect::<PyResult<Vec<_>>>()?;
        values.set_item("measurements", PyTuple::new(py, measurements)?)?;
        let diagnostics = packet
            .get_item("diagnostics")?
            .try_iter()?
            .map(|value| {
                let value = value?;
                Py::new(
                    py,
                    SolveDiagnostic {
                        code: value.get_item("code")?.unbind(),
                        message: value.get_item("message")?.unbind(),
                        references: tuple(value.get_item("references")?)?.unbind(),
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        values.set_item("diagnostics", PyTuple::new(py, diagnostics)?)?;
        cls.call((), Some(&values))
    }

    #[getter]
    fn status(&self, py: Python<'_>) -> Py<PyAny> {
        self.status.clone_ref(py)
    }
    #[getter]
    fn remaining_dof(&self, py: Python<'_>) -> Py<PyAny> {
        self.remaining_dof.clone_ref(py)
    }
    #[getter]
    fn rank(&self, py: Python<'_>) -> Py<PyAny> {
        self.rank.clone_ref(py)
    }
    #[getter]
    fn iterations(&self, py: Python<'_>) -> Py<PyAny> {
        self.iterations.clone_ref(py)
    }
    #[getter]
    fn max_residual(&self, py: Python<'_>) -> Py<PyAny> {
        self.max_residual.clone_ref(py)
    }
    #[getter]
    fn conflicting_ids(&self, py: Python<'_>) -> Py<PyAny> {
        self.conflicting_ids.clone_ref(py)
    }
    #[getter]
    fn redundant_ids(&self, py: Python<'_>) -> Py<PyAny> {
        self.redundant_ids.clone_ref(py)
    }
    #[getter]
    fn measurements(&self, py: Python<'_>) -> Py<PyAny> {
        self.measurements.clone_ref(py)
    }
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> Py<PyAny> {
        self.diagnostics.clone_ref(py)
    }
    #[getter]
    fn target_error(&self, py: Python<'_>) -> Py<PyAny> {
        self.target_error.clone_ref(py)
    }
    #[getter]
    fn variable_count(&self, py: Python<'_>) -> Py<PyAny> {
        self.variable_count.clone_ref(py)
    }
    /// The sketch solved: under, fully or redundantly constrained.
    #[getter]
    fn success(&self, py: Python<'_>) -> PyResult<bool> {
        PyTuple::new(py, SUCCESS)?.contains(self.status.bind(py))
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

/// A solve's document (the given one when nothing moved) and its report.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SolveResult {
    document: Py<PyAny>,
    report: Py<PyAny>,
}

impl Record for SolveResult {
    const RECORD_NAME: &'static str = "SolveResult";
    const FIELDS: &'static [&'static str] = &["document", "report"];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [&self.document, &self.report])
    }
}

#[pymethods]
impl SolveResult {
    #[new]
    fn new(document: &Bound<'_, PyAny>, report: &Bound<'_, PyAny>) -> Self {
        Self {
            document: document.clone().unbind(),
            report: report.clone().unbind(),
        }
    }
    #[getter]
    fn document(&self, py: Python<'_>) -> Py<PyAny> {
        self.document.clone_ref(py)
    }
    #[getter]
    fn report(&self, py: Python<'_>) -> Py<PyAny> {
        self.report.clone_ref(py)
    }
    #[getter]
    fn success<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.report.bind(py).getattr("success")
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

/// The solver's tolerances and iteration limits.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct SolverOptions {
    length_tolerance: Py<PyAny>,
    angle_tolerance: Py<PyAny>,
    rank_tolerance: Py<PyAny>,
    max_iterations: Py<PyAny>,
    target_iterations: Py<PyAny>,
}

impl Record for SolverOptions {
    const RECORD_NAME: &'static str = "SolverOptions";
    const FIELDS: &'static [&'static str] = &[
        "length_tolerance",
        "angle_tolerance",
        "rank_tolerance",
        "max_iterations",
        "target_iterations",
    ];
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                &self.length_tolerance,
                &self.angle_tolerance,
                &self.rank_tolerance,
                &self.max_iterations,
                &self.target_iterations,
            ],
        )
    }
}

impl SolverOptions {
    fn packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let packet = PyDict::new(py);
        for (name, value) in Self::FIELDS.iter().zip(self.values(py)?.iter()) {
            packet.set_item(name, value)?;
        }
        Ok(packet)
    }
    fn value(&self, py: Python<'_>) -> PyResult<OptionsValue> {
        let options: OptionsValue = from_python(self.packet(py)?.as_any(), "INVALID_SCHEMA")?;
        options.validate().map_err(|e| sketch_error(py, e))?;
        Ok(options)
    }
}

#[pymethods]
impl SolverOptions {
    #[new]
    #[pyo3(signature = (length_tolerance = None, angle_tolerance = None, rank_tolerance = None, max_iterations = None, target_iterations = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] length_tolerance: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] angle_tolerance: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] rank_tolerance: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] max_iterations: Option<
            &Bound<'_, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] target_iterations: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let defaults = OptionsValue::default();
        let value = Self {
            length_tolerance: or_default(py, length_tolerance, defaults.length_tolerance)?.unbind(),
            angle_tolerance: or_default(py, angle_tolerance, defaults.angle_tolerance)?.unbind(),
            rank_tolerance: or_default(py, rank_tolerance, defaults.rank_tolerance)?.unbind(),
            max_iterations: or_default(py, max_iterations, defaults.max_iterations)?.unbind(),
            target_iterations: or_default(py, target_iterations, defaults.target_iterations)?
                .unbind(),
        };
        value.value(py)?;
        Ok(value)
    }
    #[getter]
    fn length_tolerance(&self, py: Python<'_>) -> Py<PyAny> {
        self.length_tolerance.clone_ref(py)
    }
    #[getter]
    fn angle_tolerance(&self, py: Python<'_>) -> Py<PyAny> {
        self.angle_tolerance.clone_ref(py)
    }
    #[getter]
    fn rank_tolerance(&self, py: Python<'_>) -> Py<PyAny> {
        self.rank_tolerance.clone_ref(py)
    }
    #[getter]
    fn max_iterations(&self, py: Python<'_>) -> Py<PyAny> {
        self.max_iterations.clone_ref(py)
    }
    #[getter]
    fn target_iterations(&self, py: Python<'_>) -> Py<PyAny> {
        self.target_iterations.clone_ref(py)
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

/// The constraint packets of `values`: records by their packets, anything else as given.
fn constraint_packets<'py>(values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let py = values.py();
    let packets = values
        .try_iter()?
        .map(|value| {
            let value = value?;
            match value.cast::<Constraint>() {
                Ok(constraint) => Ok(constraint.get().packet(py)?.into_any()),
                Err(_) => Ok(value),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, packets)
}

/// Solve `constraints` on `document`, toward `point_targets` if given.
///
/// The document comes back unchanged (the same object) when nothing moved.
#[pyfunction]
#[pyo3(signature = (document, constraints = None, point_targets = None, *, exact_targets = None, options = None))]
fn solve_constraints(
    py: Python<'_>,
    document: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] constraints: Option<
        &Bound<'_, PyAny>,
    >,
    point_targets: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] exact_targets: Option<
        &Bound<'_, PyAny>,
    >,
    options: Option<&Bound<'_, SolverOptions>>,
) -> PyResult<Py<SolveResult>> {
    let options = match options {
        Some(options) => options.get().value(py)?,
        None => OptionsValue::default(),
    };
    let document = document
        .cast::<SketchDocument>()
        .map_err(|_| PyTypeError::new_err("expected a SketchDocument"))?;
    let exact_targets = match exact_targets {
        Some(flag) => flag
            .cast::<PyBool>()
            .map(|flag| flag.is_true())
            .map_err(|_| PyTypeError::new_err("exact_targets must be boolean"))?,
        None => false,
    };
    let empty = PyTuple::empty(py).into_any();
    let packets = constraint_packets(constraints.unwrap_or(&empty))?;
    let values: Vec<ConstraintValue> = from_python(packets.as_any(), "INVALID_SCHEMA")?;
    let targets: Option<BTreeMap<String, [f64; 2]>> = match point_targets {
        Some(targets) if !targets.is_none() => Some(from_python(targets, "INVALID_SCHEMA")?),
        _ => None,
    };
    let inner = document.get().inner.clone();
    let result = py.detach(|| {
        solver::solve_constraints(&inner, &values, targets.as_ref(), options, exact_targets)
    });
    let solved = if result.document == *inner {
        document.clone().unbind().into_any()
    } else {
        Py::new(
            py,
            SketchDocument::from_inner(py, Arc::new(result.document), None)?,
        )?
        .into_any()
    };
    Py::new(
        py,
        SolveResult {
            document: solved,
            report: SolveReport::object(py, &result.report)?.into_any(),
        },
    )
}

/// The constraints as a tuple when the document can hold them all.
#[pyfunction]
fn validate_constraints<'py>(
    py: Python<'py>,
    document: &Bound<'py, PyAny>,
    constraints: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let class = py.get_type::<ConstraintValidationError>();
    let document = document
        .cast::<SketchDocument>()
        .map_err(|_| raised(&class, "INVALID_DOCUMENT", "expected a SketchDocument", &[]))?;
    let values = py
        .get_type::<PyTuple>()
        .call1((constraints,))
        .map_err(|error| {
            if error.is_instance_of::<PyTypeError>(py) {
                raised(
                    &class,
                    "INVALID_CONSTRAINTS",
                    "expected constraint records",
                    &[],
                )
            } else {
                error
            }
        })?
        .cast_into::<PyTuple>()?;
    if !values
        .iter()
        .all(|value| value.is_instance_of::<Constraint>())
    {
        return Err(raised(
            &class,
            "INVALID_CONSTRAINTS",
            "expected Constraint records",
            &[],
        ));
    }
    let packets = constraint_packets(values.as_any())?;
    let checked = || -> PyResult<()> {
        let parsed: Vec<ConstraintValue> = from_python(packets.as_any(), "INVALID_SCHEMA")?;
        constraints::validate_constraints(&document.get().inner, &parsed)
            .map_err(|e| sketch_error(py, e))
    };
    checked().map_err(|e| mapped(py, e, &class))?;
    Ok(values)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SolveDiagnostic>()?;
    module.add_class::<SolveReport>()?;
    module.add_class::<SolveResult>()?;
    module.add_class::<SolverOptions>()?;
    module.add_function(wrap_pyfunction!(solve_constraints, module)?)?;
    module.add_function(wrap_pyfunction!(validate_constraints, module)?)?;
    Ok(())
}
