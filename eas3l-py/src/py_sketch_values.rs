//! Python-side coercion for the `eas3l_native.sketch` classes.
//!
//! The sketch kernel's Python layer checked caller values before any native
//! call, with plain `ValueError`s and these exact messages; the classes that
//! replace it check the same things in the same order.
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyFloat, PyInt, PyString, PyTuple, PyType};

static REAL: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// A content-hash key with Python's numeric equality for signed zero. Saved
/// packets keep their original values; only the hash key normalizes them.
pub(crate) fn hash_text<T: serde::Serialize>(value: &T) -> PyResult<String> {
    fn normalize_zeros(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Number(number)
                if number.is_f64() && number.as_f64() == Some(0.0) =>
            {
                *number = serde_json::Number::from_f64(0.0).unwrap();
            }
            serde_json::Value::Array(values) => values.iter_mut().for_each(normalize_zeros),
            serde_json::Value::Object(values) => values.values_mut().for_each(normalize_zeros),
            _ => {}
        }
    }
    let mut packet =
        serde_json::to_value(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    normalize_zeros(&mut packet);
    serde_json::to_string(&packet).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn is_real(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
        return Ok(true);
    }
    let real = REAL.import(value.py(), "numbers", "Real")?;
    value.is_instance(real)
}

/// A real number other than `bool`, as `float(value)`. Finiteness is the
/// native layer's check, not this one.
pub(crate) fn scalar(value: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    let message = || PyValueError::new_err(format!("{name} must be a finite real number"));
    if value.is_instance_of::<PyBool>() || !is_real(value)? {
        return Err(message());
    }
    if let Ok(float) = value.cast::<PyFloat>() {
        return Ok(float.value());
    }
    value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))
        .and_then(|float| float.extract::<f64>())
        .map_err(|_| message())
}

/// Exactly `size` real numbers from any iterable, as a tuple of floats would hold them.
pub(crate) fn vector<const N: usize>(value: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    let wrong = || PyValueError::new_err(format!("{name} must contain {N} coordinates"));
    let items = match value.try_iter() {
        Ok(items) => items.collect::<PyResult<Vec<_>>>()?,
        Err(error) if error.is_instance_of::<PyTypeError>(value.py()) => return Err(wrong()),
        Err(error) => return Err(error),
    };
    if items.len() != N {
        return Err(wrong());
    }
    let mut result = [0.0; N];
    for (slot, item) in result.iter_mut().zip(&items) {
        *slot = scalar(item, name)?;
    }
    Ok(result)
}

/// A nonblank `str` source id.
pub(crate) fn source_id(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let blank = || PyValueError::new_err("source IDs must be nonempty strings");
    let text = value.cast::<PyString>().map_err(|_| blank())?;
    if !text.call_method0("strip")?.is_truthy()? {
        return Err(blank());
    }
    Ok(())
}

/// A strict `bool`; `1` and `0` are not flags.
pub(crate) fn flag(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .cast::<PyBool>()
        .map(|flag| flag.is_true())
        .map_err(|_| PyValueError::new_err("expected a boolean flag"))
}

/// Floats as a Python tuple.
pub(crate) fn tuple_of<'py, const N: usize>(
    py: Python<'py>,
    values: [f64; N],
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, values)
}

/// Points as a tuple of float tuples.
pub(crate) fn points_tuple<'py, const N: usize>(
    py: Python<'py>,
    points: &[[f64; N]],
) -> PyResult<Bound<'py, PyTuple>> {
    let rows = points
        .iter()
        .map(|point| tuple_of(py, *point))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, rows)
}

/// Keep an explicitly supplied `None` distinct from an omitted argument.
///
/// PyO3 normally extracts both as `Option::None`. A `from_py_with` argument
/// calls this only for supplied objects, leaving the omitted-argument default
/// alone, so the existing validator still rejects a supplied Python `None`.
pub(crate) fn explicit_arg<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
) -> PyResult<Option<&'a Bound<'py, PyAny>>> {
    Ok(Some(value))
}
