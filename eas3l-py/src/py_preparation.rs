//! Host-neutral modifier preparation. Python supplies source values only.

use eas3l_kernel::modeling::preparation::{
    prepare, PreparationPolicy, PreparationRequest, SmoothContext, SmoothDeclaration,
    SmoothResolver,
};
use pyo3::prelude::*;
use serde::Serialize;

use crate::py_modeling::native_work;
use crate::py_sketch_common::{error, from_python};

fn result_to_python<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
    pythonize::pythonize(py, value).map_err(|issue| error(py, "PREPARATION_RESULT", issue))
}

/// Resolve source modifier parameters and payloads through the native kernel.
/// Input dictionaries follow the versioned preparation DTO contract; returned
/// values are ordinary numbers, booleans, dictionaries or None, without JSON
/// text conversion or a Python geometry implementation.
#[pyfunction]
fn preparation_prepare<'py>(
    py: Python<'py>,
    request: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let request: PreparationRequest = from_python(request, "PREPARATION_INPUT")?;
    let reply = native_work(py, move || prepare(request))?;
    result_to_python(py, &reply)
}

/// Resolve an ordered batch with one DTO conversion and detached native call.
#[pyfunction]
fn preparation_prepare_many<'py>(
    py: Python<'py>,
    requests: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let requests: Vec<PreparationRequest> = from_python(requests, "PREPARATION_INPUT")?;
    let replies = native_work(py, move || {
        requests
            .into_iter()
            .map(prepare)
            .collect::<Result<Vec<_>, _>>()
    })?;
    result_to_python(py, &replies)
}

/// One ordered source traversal's native smoothing state.
#[pyclass(name = "NativeSmoothResolver", module = "eas3l_native")]
struct NativeSmoothResolver {
    inner: SmoothResolver,
}

#[pymethods]
impl NativeSmoothResolver {
    #[new]
    fn new() -> Self {
        Self {
            inner: SmoothResolver::default(),
        }
    }

    /// Resolve local declarations and inherited context once per source ID.
    /// Reentering an ID returns its original context with first_visit=False.
    #[pyo3(signature = (source_id, declarations, inherited=None, policy=None))]
    fn enter<'py>(
        &mut self,
        py: Python<'py>,
        source_id: &str,
        declarations: &Bound<'_, PyAny>,
        inherited: Option<&Bound<'_, PyAny>>,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let declarations: Vec<SmoothDeclaration> = from_python(declarations, "PREPARATION_INPUT")?;
        let inherited: Option<SmoothContext> = inherited
            .map(|value| from_python(value, "PREPARATION_INPUT"))
            .transpose()?;
        let policy: PreparationPolicy = policy
            .map(|value| from_python(value, "PREPARATION_INPUT"))
            .transpose()?
            .unwrap_or_default();
        let reply = self
            .inner
            .enter(source_id, &declarations, inherited, policy)
            .map_err(|issue| error(py, &issue.code, &issue.message))?;
        result_to_python(py, &reply)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(preparation_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(preparation_prepare_many, module)?)?;
    module.add_class::<NativeSmoothResolver>()?;
    module.add("HAS_NATIVE_PREPARATION", true)?;
    module.add("PREPARATION_API_VERSION", 1u32)?;
    module.add("PREPARATION_BUILD_FEATURES", "EAS3L_NATIVE_PREPARATION_V1")?;
    Ok(())
}

#[cfg(test)]
#[path = "py_preparation_tests.rs"]
mod tests;
