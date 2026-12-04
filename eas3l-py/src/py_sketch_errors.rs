//! The sketch kernel's error classes. Each is a `ValueError` carrying a stable
//! `.code`; Python constructs them as `(code, message)` and Rust raises them
//! with the native `source_ids` attached.
use pyo3::exceptions::{PyBaseException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use std::fmt::Display;

fn init_coded(
    slf: &Bound<'_, PyAny>,
    code: &Bound<'_, PyAny>,
    message: &Bound<'_, PyAny>,
) -> PyResult<()> {
    slf.setattr("code", code)?;
    // `str(error)` is the message alone, as `super().__init__(message)` made it.
    slf.py()
        .get_type::<PyBaseException>()
        .call_method1("__init__", (slf, message))?;
    Ok(())
}

/// A model, workspace or compile refusal.
#[pyclass(extends = PyValueError, subclass, module = "eas3l_native.sketch")]
pub struct ModelError;

#[pymethods]
impl ModelError {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }

    fn __init__(
        slf: &Bound<'_, Self>,
        code: &Bound<'_, PyAny>,
        message: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        init_coded(slf.as_any(), code, message)
    }
}

/// A refused command or edit; `.report` is the solver's report when it has one.
#[pyclass(extends = ModelError, module = "eas3l_native.sketch")]
pub struct CommandError;

#[pymethods]
impl CommandError {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyClassInitializer<Self> {
        PyClassInitializer::from(ModelError).add_subclass(Self)
    }

    #[pyo3(signature = (code, message, report = None))]
    fn __init__(
        slf: &Bound<'_, Self>,
        code: &Bound<'_, PyAny>,
        message: &Bound<'_, PyAny>,
        report: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        slf.setattr("report", report)?;
        init_coded(slf.as_any(), code, message)
    }
}

/// A constraint record or constraint set the document cannot hold.
#[pyclass(extends = PyValueError, module = "eas3l_native.sketch")]
pub struct ConstraintValidationError;

#[pymethods]
impl ConstraintValidationError {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }

    fn __init__(
        slf: &Bound<'_, Self>,
        code: &Bound<'_, PyAny>,
        message: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        init_coded(slf.as_any(), code, message)
    }
}

/// A refused selection, snap, projection or drawing step.
#[pyclass(extends = PyValueError, module = "eas3l_native.sketch")]
pub struct InteractionError;

#[pymethods]
impl InteractionError {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }

    fn __init__(
        slf: &Bound<'_, Self>,
        code: &Bound<'_, PyAny>,
        message: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        init_coded(slf.as_any(), code, message)
    }
}

/// An instance of `class` raised with `code`, `message` and the native source ids.
pub(crate) fn raised(
    class: &Bound<'_, PyType>,
    code: &str,
    message: impl Display,
    source_ids: &[String],
) -> PyErr {
    let py = class.py();
    let value = match class.call1((code, message.to_string())) {
        Ok(value) => value,
        Err(error) => return error,
    };
    match PyTuple::new(py, source_ids).and_then(|ids| value.setattr("source_ids", ids)) {
        Ok(()) => PyErr::from_value(value),
        Err(error) => error,
    }
}

/// Re-raise a coded native `ValueError` as `class`, as the kernel's
/// `_native.call(error_type=...)` did: other errors, and `ValueError`s without
/// a code, pass through unchanged.
pub(crate) fn mapped(py: Python<'_>, error: PyErr, class: &Bound<'_, PyType>) -> PyErr {
    if !error.is_instance_of::<PyValueError>(py) {
        return error;
    }
    let value = error.value(py);
    let Ok(code) = value.getattr("code") else {
        return error;
    };
    if code.is_none() {
        return error;
    }
    let message = value.str().map(|s| s.to_string()).unwrap_or_default();
    let mapped = match class.call1((code, message)) {
        Ok(mapped) => mapped,
        Err(failure) => return failure,
    };
    let source_ids = value
        .getattr("source_ids")
        .ok()
        .and_then(|ids| py.get_type::<PyTuple>().call1((ids,)).ok());
    let source_ids = match source_ids {
        Some(ids) => ids,
        None => PyTuple::empty(py).into_any(),
    };
    if let Err(failure) = mapped.setattr("source_ids", source_ids) {
        return failure;
    }
    let mapped = PyErr::from_value(mapped);
    mapped.set_cause(py, Some(error));
    mapped
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ModelError>()?;
    module.add_class::<CommandError>()?;
    module.add_class::<ConstraintValidationError>()?;
    module.add_class::<InteractionError>()?;
    Ok(())
}
