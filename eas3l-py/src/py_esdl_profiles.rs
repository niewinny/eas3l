//! Structural conversion of the raw ESDL profile table, without geometry admission.
//!
//! The model's serde schema owns fields, variants and integer ranges. These
//! checks retain the Python writer's scalar rules before serde extracts them:
//! PyO3's numeric extraction also accepts bool and user-defined conversions.
//! Deserialize straight from Python: a serde_json::Value round trip would lose
//! nonfinite floats, which this transport must preserve for later admission.

use eas3l_model::profile::RawProfileSource;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyMapping, PyMappingMethods, PyString};

fn record<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PyMapping>> {
    value
        .cast::<PyMapping>()
        .map_err(|_| PyValueError::new_err("profile record must be a mapping"))
}

fn field<'py>(value: &Bound<'py, PyMapping>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    value
        .get_item(name)
        .map_err(|_| PyValueError::new_err("profile record has missing or unknown fields"))
}

fn string(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyString>() {
        Ok(())
    } else {
        Err(PyValueError::new_err("profile string must be text"))
    }
}

fn integer(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>() {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "profile integer must be an integer, excluding bool",
        ))
    }
}

fn number(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if (value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>())
        && !value.is_instance_of::<PyBool>()
    {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "profile number must be numeric, excluding bool",
        ))
    }
}

fn point(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.len()? != 2 {
        return Err(PyValueError::new_err(
            "profile point must contain two coordinates",
        ));
    }
    for coordinate in value.try_iter()? {
        number(&coordinate?)?;
    }
    Ok(())
}

fn named(value: &Bound<'_, PyMapping>, name: &str) -> PyResult<String> {
    let value = field(value, name)?;
    string(&value)?;
    value.extract()
}

fn span(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let value = record(value)?;
    if value.contains("source_id")? {
        let source = field(value, "source_id")?;
        if !source.is_none() {
            string(&source)?;
        }
    }
    string(&field(value, "role")?)?;
    number(&field(value, "parameter_start")?)?;
    number(&field(value, "parameter_end")?)?;
    let geometry = field(value, "geometry")?;
    let geometry = record(&geometry)?;
    let kind = named(geometry, "kind")?;
    point(&field(geometry, "start")?)?;
    point(&field(geometry, "end")?)?;
    match kind.as_str() {
        "LINE" => {}
        "ARC" => {
            point(&field(geometry, "center")?)?;
            if !field(geometry, "clockwise")?.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err("profile clockwise must be bool"));
            }
        }
        _ => return Err(PyValueError::new_err("unknown profile span kind")),
    }
    Ok(())
}

fn instruction(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let value = record(value)?;
    string(&field(value, "id")?)?;
    let sources = field(value, "source_ids")?;
    sources.len()?;
    for source in sources.try_iter()? {
        string(&source?)?;
    }
    let op = field(value, "op")?;
    let op = record(&op)?;
    match named(op, "kind")?.as_str() {
        "CIRCLE" => {
            point(&field(op, "center")?)?;
            number(&field(op, "radius")?)?;
        }
        "BOX" => {
            point(&field(op, "center")?)?;
            point(&field(op, "half_extents")?)?;
        }
        "HALF_PLANE" => {
            point(&field(op, "origin")?)?;
            point(&field(op, "normal")?)?;
        }
        "BOUNDARY" => {
            string(&field(op, "operation_id")?)?;
            let loops = field(op, "loops")?;
            loops.len()?;
            for boundary in loops.try_iter()? {
                let boundary = boundary?;
                let spans = field(record(&boundary)?, "spans")?;
                spans.len()?;
                for boundary_span in spans.try_iter()? {
                    span(&boundary_span?)?;
                }
            }
        }
        "COMBINE" => {
            string(&field(op, "boolean")?)?;
            integer(&field(op, "a")?)?;
            integer(&field(op, "b")?)?;
            number(&field(op, "width")?)?;
        }
        _ => return Err(PyValueError::new_err("unknown profile operation")),
    }
    Ok(())
}

fn source(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let value = record(value)?;
    integer(&field(value, "prim_index")?)?;
    number(&field(value, "units_to_model")?)?;
    let lift = field(value, "lift")?;
    let lift = record(&lift)?;
    match named(lift, "kind")?.as_str() {
        "EXTRUSION" => {
            for name in ["depth", "offset", "cap_rounding"] {
                number(&field(lift, name)?)?;
            }
            // (Absent on a Round rim, as the model writes it.)
            if lift.contains("cap_profile")? {
                integer(&field(lift, "cap_profile")?)?;
            }
            if lift.contains("cap_smooth")? {
                number(&field(lift, "cap_smooth")?)?;
            }
        }
        "REVOLUTION" => {
            number(&field(lift, "axis_u")?)?;
            string(&field(lift, "closure")?)?;
        }
        _ => return Err(PyValueError::new_err("unknown profile lift")),
    }
    let program = field(value, "program")?;
    let program = record(&program)?;
    for name in ["format", "units", "output_id"] {
        string(&field(program, name)?)?;
    }
    for name in ["version", "output_slot"] {
        integer(&field(program, name)?)?;
    }
    let instructions = field(program, "instructions")?;
    instructions.len()?;
    for operation in instructions.try_iter()? {
        instruction(&operation?)?;
    }
    if program.contains("origin")? {
        let origin = field(program, "origin")?;
        if !origin.is_none() {
            let origin = record(&origin)?;
            string(&field(origin, "document_id")?)?;
            integer(&field(origin, "revision")?)?;
            string(&field(origin, "authoring_output_id")?)?;
        }
    }
    Ok(())
}

/// Convert the ordered profile-source table. Empty tables do no schema walk.
pub(crate) fn profile_sources(value: &Bound<'_, PyAny>) -> PyResult<Vec<RawProfileSource>> {
    if value.len()? == 0 {
        return Ok(Vec::new());
    }
    for profile in value.try_iter()? {
        source(&profile?)?;
    }
    pythonize::depythonize(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
