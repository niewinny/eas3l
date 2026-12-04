//! Value/error conversion shared by native sketch binding surfaces.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use std::fmt::Display;

/// Retain Python's boolean/number distinction before typed DTO extraction.
/// `pythonize`'s typed float/integer extraction follows Python coercion rules;
/// sketch source records instead follow the strict saved-document contract.
pub fn from_python<T: DeserializeOwned>(value: &Bound<'_, PyAny>, code: &str) -> PyResult<T> {
    let raw: eas3l_kernel::sketch::json::StrictValue =
        pythonize::depythonize(value).map_err(|issue| error(value.py(), code, issue))?;
    serde_json::from_value(raw.0).map_err(|issue| error(value.py(), code, issue))
}

pub(crate) fn error(py: Python<'_>, code: &str, message: impl Display) -> PyErr {
    let error = PyValueError::new_err(message.to_string());
    // Keep the public domain category alongside the ordinary Python message.
    if let Err(attribute_error) = error.value(py).setattr("code", code) {
        return attribute_error;
    }
    error
}

pub(crate) fn sketch_error(
    py: Python<'_>,
    error_value: eas3l_kernel::sketch::SketchError,
) -> PyErr {
    let error = error(py, &error_value.code, &error_value.message);
    if let Err(attribute_error) = error
        .value(py)
        .setattr("source_ids", error_value.source_ids)
    {
        return attribute_error;
    }
    error
}
