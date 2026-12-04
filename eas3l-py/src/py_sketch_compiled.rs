//! A sketch's compiled profile: its selected planar field, what the overlay
//! draws from it, and the solid specifications lifted from it.
use crate::py_sketch_common::{error, from_python, sketch_error};
use crate::py_sketch_document::SketchModel;
use crate::py_sketch_errors::{mapped, raised, ModelError};
use eas3l_kernel::modeling::sources::{SourceInput, SourceSpec};
use eas3l_kernel::sketch::{self, compiler, document};
use eas3l_model::profile::{ProfileAxisClosure, ProfileLift};
use numpy::{
    PyArray1, PyArrayDescrMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyTuple};
use std::sync::Arc;

fn checked<T>(py: Python<'_>, value: sketch::Result<T>) -> PyResult<T> {
    value.map_err(|e| sketch_error(py, e))
}

fn model_mapped(py: Python<'_>, error: PyErr) -> PyErr {
    mapped(py, error, &py.get_type::<ModelError>())
}

fn parameter_f64(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    from_python(value, "INVALID_NUMBER")
}

fn parameter_usize(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    from_python(value, "INVALID_INTEGER")
}

/// A compiled operation of a sketch model.
#[pyclass(module = "eas3l_native.sketch", frozen, weakref, skip_from_py_object)]
pub struct CompiledProfile {
    pub(crate) inner: Arc<compiler::CompiledProfile>,
    model: Py<SketchModel>,
}

impl CompiledProfile {
    /// The selected program on its native plane, with the origin scaled once. A
    /// `corner_rounding` rounds every corner of a hard output first, for this
    /// solid alone; a turn leaves the corners on its axis sharp.
    fn lifted_source_spec<'py>(
        &self,
        py: Python<'py>,
        units_to_model: f64,
        lift: ProfileLift,
        corner_rounding: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        if units_to_model <= 0.0 {
            return Err(error(
                py,
                "PROFILE_UNITS",
                "units-to-model scale must be positive",
            ));
        }
        let plane = checked(py, document::plane(&self.inner.model.document.plane))?;
        let normal = plane.normal();
        let origin = plane.origin.map(|coordinate| coordinate * units_to_model);
        if origin.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(error(
                py,
                "NUMBER_RANGE",
                "scaled sketch plane origin is not finite",
            ));
        }
        let program = if corner_rounding == 0.0 {
            checked(py, self.inner.export_program())?
        } else {
            let axis_u = match lift {
                ProfileLift::Revolution { axis_u, .. } => Some(axis_u),
                ProfileLift::Extrusion { .. } => None,
            };
            let rounded = checked(py, self.inner.with_rounded_corners(corner_rounding, axis_u))?;
            checked(py, rounded.export_program())?
        };
        let mut source = SourceSpec::new(SourceInput::Profile {
            program,
            units_to_model,
            lift,
        });
        source.matrix = [
            plane.x_axis[0],
            plane.x_axis[1],
            plane.x_axis[2],
            0.0,
            plane.y_axis[0],
            plane.y_axis[1],
            plane.y_axis[2],
            0.0,
            normal[0],
            normal[1],
            normal[2],
            0.0,
            origin[0],
            origin[1],
            origin[2],
            1.0,
        ];
        Ok(pythonize::pythonize(py, &source)?)
    }
}

#[pymethods]
impl CompiledProfile {
    #[getter]
    fn model(&self, py: Python<'_>) -> Py<SketchModel> {
        self.model.clone_ref(py)
    }
    #[getter]
    fn output_id(&self) -> &str {
        &self.inner.output_id
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
    /// What the field's value promises: an exact distance, a bound, or only its sign.
    #[getter]
    fn guarantee<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize::pythonize(py, &self.inner.guarantee())?)
    }
    #[getter]
    fn source_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.source_ids)
    }
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    /// The field's bounds as `((low_x, low_y), (high_x, high_y))`, or None.
    #[getter]
    fn bounds<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.inner
            .bounds
            .map(|(low, high)| PyTuple::new(py, [PyTuple::new(py, low)?, PyTuple::new(py, high)?]))
            .transpose()
    }

    /// The field's value at a plane point.
    fn evaluate(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<f64> {
        let point = from_python(point, "INVALID_SCHEMA")?;
        checked(py, self.inner.evaluate(point))
    }
    /// The field's distance bound at a plane point, from its fast program.
    fn evaluate_fast(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<f64> {
        let point = from_python(point, "INVALID_SCHEMA")?;
        checked(py, self.inner.evaluate_fast(point))
    }
    /// The field's values at many points: an `(N, 2)` array or a sequence of pairs.
    fn values<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let owned: Vec<[f64; 2]> = if let Ok(array) = points.cast::<PyUntypedArray>() {
            if !"iuf".contains(array.dtype().kind() as char) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "profile coordinates must be real numbers",
                ));
            }
            let contiguous = py.import("numpy")?.call_method1(
                "ascontiguousarray",
                (points, py.import("numpy")?.getattr("float64")?),
            )?;
            let array: PyReadonlyArray2<'py, f64> = contiguous.extract()?;
            let values = array.as_array();
            if values.ncols() != 2 {
                return Err(error(
                    py,
                    "INVALID_POINT",
                    "profile points must have shape (N,2)",
                ));
            }
            values.outer_iter().map(|row| [row[0], row[1]]).collect()
        } else {
            let list = py.get_type::<pyo3::types::PyList>().call1((points,))?;
            from_python(&list, "INVALID_SCHEMA")?
        };
        let result = checked(py, py.detach(|| self.inner.evaluate_many(&owned)))?;
        Ok(PyArray1::from_vec(py, result))
    }

    fn to_packet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize::pythonize(
            py,
            &checked(py, compiler::profile_packet(&self.inner))?,
        )?)
    }
    /// The selected field as portable planar instructions, a fresh copy each call.
    fn export_program<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let program = checked(py, self.inner.export_program()).map_err(|e| model_mapped(py, e))?;
        Ok(pythonize::pythonize(py, &program)?)
    }
    /// The source specification of a solid extruded from this field on its
    /// sketch plane: an `EXTRUSION` lift and the plane as its matrix. A
    /// `corner_rounding`, in the sketch's units, rounds every corner of a hard
    /// outline for this solid, each as far as its two edges have room. A
    /// `cap_profile` shapes the rounded rims as a Chisel shape's Cap Rounding
    /// (its profile number: 0 Round, 1 Chamfer, 2 Sharp, 3 Soft, 4 Tight, the
    /// shaped and inward 5..13, Steps 32..63), with its `cap_smooth`.
    #[pyo3(signature = (depth, *, units_to_model, offset = None, cap_rounding = None, corner_rounding = None, cap_profile = None, cap_smooth = None))]
    #[allow(clippy::too_many_arguments)]
    fn source_spec<'py>(
        &self,
        py: Python<'py>,
        depth: &Bound<'py, PyAny>,
        units_to_model: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] offset: Option<
            &Bound<'py, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] cap_rounding: Option<
            &Bound<'py, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] corner_rounding: Option<
            &Bound<'py, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] cap_profile: Option<
            &Bound<'py, PyAny>,
        >,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] cap_smooth: Option<
            &Bound<'py, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Argument refusals map to ModelError too, as the call did.
        let lift = || -> PyResult<Bound<'py, PyAny>> {
            let cap_profile = cap_profile.map(parameter_usize).transpose()?.unwrap_or(0);
            let cap_profile = u32::try_from(cap_profile).map_err(|_| {
                error(
                    py,
                    "PROFILE_CAP",
                    "cap profile is not a Chisel edge profile",
                )
            })?;
            let cap_smooth = cap_smooth.map(parameter_f64).transpose()?.unwrap_or(0.0);
            let depth = parameter_f64(depth)?;
            let units_to_model = parameter_f64(units_to_model)?;
            let offset = offset.map(parameter_f64).transpose()?.unwrap_or(0.0);
            let cap_rounding = cap_rounding.map(parameter_f64).transpose()?.unwrap_or(0.0);
            let corner_rounding = corner_rounding
                .map(parameter_f64)
                .transpose()?
                .unwrap_or(0.0);
            if units_to_model <= 0.0 {
                return Err(error(
                    py,
                    "PROFILE_UNITS",
                    "units-to-model scale must be positive",
                ));
            }
            eas3l_sdf::field2::ExtrusionParameters::new(depth, offset, cap_rounding)
                .and_then(|slab| slab.with_cap_profile(cap_profile, cap_smooth))
                .map_err(|issue| error(py, &issue.code, issue.message))?;
            self.lifted_source_spec(
                py,
                units_to_model,
                ProfileLift::Extrusion {
                    depth,
                    offset,
                    cap_rounding,
                    cap_profile,
                    cap_smooth,
                },
                corner_rounding,
            )
        };
        lift().map_err(|e| model_mapped(py, e))
    }
    /// The source specification of one complete turn of this field about the
    /// line `u = axis_u`. MATERIAL closes the solid across a profile edge on
    /// the axis; FIELD keeps the program's own field there. A
    /// `corner_rounding` rounds every corner of a hard outline that is off
    /// the axis: the edges the turn makes of them.
    #[pyo3(signature = (*, units_to_model, axis_u = None, closure = "MATERIAL", corner_rounding = None))]
    fn revolved_source_spec<'py>(
        &self,
        py: Python<'py>,
        units_to_model: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] axis_u: Option<
            &Bound<'py, PyAny>,
        >,
        closure: &str,
        #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] corner_rounding: Option<
            &Bound<'py, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        let lift = || -> PyResult<Bound<'py, PyAny>> {
            let units_to_model = parameter_f64(units_to_model)?;
            let axis_u = axis_u.map(parameter_f64).transpose()?.unwrap_or(0.0);
            let corner_rounding = corner_rounding
                .map(parameter_f64)
                .transpose()?
                .unwrap_or(0.0);
            let closure = match closure {
                "FIELD" => ProfileAxisClosure::Field,
                "MATERIAL" => ProfileAxisClosure::Material,
                _ => {
                    return Err(error(
                        py,
                        "PROFILE_CLOSURE",
                        "axis closure must be FIELD or MATERIAL",
                    ))
                }
            };
            self.lifted_source_spec(
                py,
                units_to_model,
                ProfileLift::Revolution { axis_u, closure },
                corner_rounding,
            )
        };
        lift().map_err(|e| model_mapped(py, e))
    }
    /// Polylines along the result, for a host that cannot draw its field.
    #[pyo3(signature = (chord_error = 0.03, smooth_resolution = 56))]
    fn display_outlines<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = parameter_f64)] chord_error: f64,
        #[pyo3(from_py_with = parameter_usize)] smooth_resolution: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let outlines = checked(
            py,
            py.detach(|| {
                sketch::display::display_outlines(&self.inner, chord_error, smooth_resolution)
            }),
        )?;
        Ok(pythonize::pythonize(py, &outlines)?)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if !other.get_type().is(slf.as_any().get_type()) {
            return Ok(py.NotImplemented());
        }
        let other = other.cast::<Self>()?;
        let equal = slf.get().model.bind(py).eq(other.get().model.bind(py))?
            && slf.get().inner.output_id == other.get().inner.output_id;
        Ok(PyBool::new(py, equal).to_owned().into_any().unbind())
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(
            py,
            [
                self.model.bind(py).clone().into_any(),
                self.inner.output_id.as_str().into_pyobject(py)?.into_any(),
            ],
        )?
        .hash()
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "CompiledProfile(model={}, output_id={})",
            self.model.bind(py).repr()?,
            self.inner.output_id.as_str().into_pyobject(py)?.repr()?
        ))
    }
}

/// The compiled field of `model`'s output, or of `output_id`.
#[pyfunction]
#[pyo3(signature = (model, output_id = None))]
fn compile_profile(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    output_id: Option<String>,
) -> PyResult<CompiledProfile> {
    let model = model.cast::<SketchModel>().map_err(|_| {
        raised(
            &py.get_type::<ModelError>(),
            "INVALID_MODEL",
            "expected a saved sketch model",
            &[],
        )
    })?;
    let inner = model.get().inner.clone();
    let mut profile = checked(
        py,
        py.detach(|| compiler::compile_profile(&inner, output_id.as_deref())),
    )
    .map_err(|e| model_mapped(py, e))?;
    profile.model = inner;
    Ok(CompiledProfile {
        inner: Arc::new(profile),
        model: model.clone().unbind(),
    })
}

/// What the sketch overlay's shader reads: its rows, and whose source each
/// decoded span is. `profile` is this model's compiled result, if it has one.
/// With `sources` false only the result draws. `whole` names sources to draw
/// whole even where the result cut them.
pub(crate) fn display_field<'py>(
    model: &Bound<'py, SketchModel>,
    profile: Option<&Bound<'py, CompiledProfile>>,
    sources: bool,
    whole: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = model.py();
    let model = &model.get().inner;
    let profile = profile.map(|p| p.get().inner.clone());
    let profile = profile.as_deref();
    let lone = if sources {
        checked(py, sketch::display::lone_spans(model, profile, &whole))?
    } else {
        vec![]
    };
    let bounds = checked(py, sketch::display::display_bounds(profile, &lone))?;
    let program = profile
        .filter(|p| !p.is_empty())
        .map(|p| p.program.as_ref());
    let encoded = eas3l_wgsl::profile::display::display_rows(program, &lone)
        .map_err(|issue| error(py, "DISPLAY_FIELD", issue.message))?;
    let out = PyDict::new(py);
    out.set_item("rows", PyBytes::new(py, &encoded.bytes()))?;
    out.set_item("row_count", encoded.rows.len())?;
    out.set_item("owners", encoded.owners)?;
    out.set_item("lone_start", encoded.lone_start)?;
    out.set_item("loop_starts", encoded.loop_starts)?;
    out.set_item("bounds", bounds)?;
    out.set_item("has_field", program.is_some())?;
    Ok(out)
}

/// Every corner of a hard output that can be blended, as packets: `key` (what a `SET_BLENDS`
/// command takes), `position`, `inward`, `angle`, `blend_id`, `radius`, `state` (`SHARP`,
/// `BLENDED` or `UNFIT`) and the blend's `arc` as start, end and centre. A smooth output has none.
#[pyfunction]
fn blend_corners<'py>(
    py: Python<'py>,
    profile: &Bound<'py, CompiledProfile>,
) -> PyResult<Bound<'py, PyAny>> {
    let inner = profile.get().inner.clone();
    let corners = match &inner.sharp_region {
        Some(sharp) => checked(py, sketch::blends::corners(sharp, &inner.model.blends))?,
        None => vec![],
    };
    crate::py_sketch_document::packet_object(py, &corners)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CompiledProfile>()?;
    module.add_function(wrap_pyfunction!(compile_profile, module)?)?;
    module.add_function(wrap_pyfunction!(blend_corners, module)?)?;
    Ok(())
}
