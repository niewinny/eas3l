//! Typed modeling instructions cross this boundary once at compile or export.
//! Geometry validation, lowering, field compilation and ESDL encoding stay native.

use eas3l_kernel::cpu::{CpuCompileOptions, CpuInputs};
use eas3l_kernel::model::SceneDelta;
use eas3l_kernel::modeling::{ModelingError, Shape, ShapeDescription};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::panic::{catch_unwind, UnwindSafe};

use crate::py_evaluator::SDFEvaluator;
use crate::py_sketch_common::{error, from_python};

pub(crate) fn native_work<T: Send>(
    py: Python<'_>,
    work: impl FnOnce() -> Result<T, ModelingError> + Send + UnwindSafe,
) -> PyResult<T> {
    py.detach(move || catch_unwind(work))
        .map_err(|payload| {
            crate::ArmesherError::new_err(format!(
                "native modeling failed: {}",
                crate::panic_payload_to_string(&payload)
            ))
        })?
        .map_err(|issue| error(py, &issue.code, &issue.message))
}

/// Compile a typed native description without a serialization round trip.
///
/// Returns the ordinary SDFEvaluator and its world-space minimum/maximum bounds.
/// The descriptor uses explicit model units; this function performs no Blender
/// or sketch unit conversion. Invalid source descriptions raise ValueError
/// carrying the native diagnostic category in ``code``.
#[pyfunction]
fn modeling_compile(
    py: Python<'_>,
    description: &Bound<'_, PyAny>,
) -> PyResult<(SDFEvaluator, Option<[f64; 3]>, Option<[f64; 3]>)> {
    let description: ShapeDescription = from_python(description, "MODELING_DESCRIPTION")?;
    let compiled = native_work(py, move || {
        Shape::new(description)?.compile(CpuCompileOptions::default(), CpuInputs::default())
    })?;
    let (minimum, maximum) = crate::py_types::split_surface_bounds(compiled.bounds);
    Ok((SDFEvaluator::from_cpu(compiled.evaluator), minimum, maximum))
}

/// Export validated typed source through the canonical Rust ESDL21 writer.
///
/// This exports source records rather than compiling a field. Source expansion
/// budgets are checked during lowering; tape and register limits are checked
/// by ``modeling_compile`` or the eventual ``SDFEvaluator.from_esdl`` consumer.
#[pyfunction]
fn modeling_esdl<'py>(
    py: Python<'py>,
    description: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let description: ShapeDescription = from_python(description, "MODELING_DESCRIPTION")?;
    let bytes = native_work(py, move || {
        let raw = Shape::new(description)?.lower()?;
        let delta = SceneDelta {
            dirty: vec![raw],
            full_resync: true,
            ..SceneDelta::default()
        };
        Ok(eas3l_kernel::esdl::encode_scene_delta(&delta))
    })?;
    Ok(PyBytes::new(py, &bytes))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(modeling_compile, module)?)?;
    module.add_function(wrap_pyfunction!(modeling_esdl, module)?)?;
    module.add("HAS_NATIVE_MODELING", true)?;
    module.add("MODELING_API_VERSION", 1u32)?;
    module.add("MODELING_BUILD_FEATURES", "EAS3L_NATIVE_MODELING_V1")?;
    Ok(())
}

#[cfg(test)]
#[path = "py_modeling_tests.rs"]
mod tests;
