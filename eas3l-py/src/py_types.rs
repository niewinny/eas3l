use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use eas3l_sdf::evaluator::{Instruction, Primitive, PrimitiveMirror};
mod checked_instructions;
pub(crate) use checked_instructions::{
    extract_checked_instructions, extract_checked_mirrors, is_new_tape,
};

/// Marshal absent surface bounds without inventing a finite domain.
pub(crate) fn split_surface_bounds(
    bounds: Option<[[f64; 3]; 2]>,
) -> (Option<[f64; 3]>, Option<[f64; 3]>) {
    match bounds {
        Some([minimum, maximum]) => (Some(minimum), Some(maximum)),
        None => (None, None),
    }
}

/// Convert a Python list of primitive dicts to `Vec<Primitive>`.
///
/// Each dict is expected to have keys matching the fields of
/// `eas3l_sdf::evaluator::Primitive`.  Optional keys default to
/// sensible zero/identity values.
pub fn extract_primitives(py_primitives: &Bound<'_, PyList>) -> PyResult<Vec<Primitive>> {
    let mut primitives = Vec::with_capacity(py_primitives.len());

    for item in py_primitives.iter() {
        let dict: &Bound<'_, PyDict> = item.cast()?;

        let inv_matrix = extract_matrix4(
            &dict
                .get_item("inv_matrix")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("inv_matrix"))?,
        )?;

        let prim_type: u32 = dict
            .get_item("type")?
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("type"))?
            .extract()?;

        if prim_type == eas3l_schema::primitives::PRIM_PROFILE {
            return Err(crate::py_sketch_common::error(
                py_primitives.py(),
                "PROFILE_SOURCE_REQUIRED",
                "profile owners require a complete native source; use Shape.compile or SDFEvaluator.from_esdl",
            ));
        }

        let rounding: f64 = match dict.get_item("rounding")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let profile: f64 = match dict.get_item("profile")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let chamfer_smooth: f64 = match dict.get_item("chamfer_smooth")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let shape_param: f64 = match dict.get_item("shape_param")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let bevel: f64 = match dict.get_item("bevel")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };
        let bevel_profile: f64 = match dict.get_item("bevel_profile")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };
        let bevel_chamfer_smooth: f64 = match dict.get_item("bevel_chamfer_smooth")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };
        let taper: f64 = match dict.get_item("taper")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let half_extents = extract_vec3(
            &dict
                .get_item("half_extents")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("half_extents"))?,
        )?;

        // World-space AABB used by OP_BOOL_SCOPE for safe short-circuiting.
        // Falls back to a degenerate bbox at the origin so older callers that
        // don't supply these keys still work; in that case the bbox check
        // will conservatively keep the target evaluation in.
        let bbox_min = match dict.get_item("bbox_min")? {
            Some(v) => extract_vec3(&v)?,
            None => [f64::NEG_INFINITY; 3],
        };
        let bbox_max = match dict.get_item("bbox_max")? {
            Some(v) => extract_vec3(&v)?,
            None => [f64::INFINITY; 3],
        };

        let min_scale: f64 = match dict.get_item("min_scale")? {
            Some(v) => v.extract()?,
            None => 1.0,
        };

        let is_cyclic: bool = match dict.get_item("curve_cyclic")? {
            Some(v) => v.extract()?,
            None => false,
        };

        let curve_faces = extract_curve_faces(dict)?;

        primitives.push(Primitive {
            profile_payload: None,
            inv_matrix,
            prim_type,
            rounding,
            profile,
            chamfer_smooth,
            shape_param,
            half_extents,
            bbox_min,
            bbox_max,
            min_scale,
            curve_faces,
            precomp_r: 0.0,
            cone_n_x: 0.0,
            cone_n_y: 0.0,
            is_cyclic,
            bevel,
            bevel_profile,
            bevel_chamfer_smooth,
            taper,
            // Legacy dict ctor carries no baked grids — MESH prims are a
            // from_esdl(mesh_grids=...) feature.
            grid: None,
        });
    }

    Ok(primitives)
}

// ---------------------------------------------------------------------------
// Helper extractors
// ---------------------------------------------------------------------------

/// Extract a 4x4 matrix from a nested Python object (list-of-lists, tuple-
/// of-tuples, numpy 2-D array, or `mathutils.Matrix`).
///
/// Uses `PyAny::get_item()` (the `__getitem__` protocol) instead of
/// `downcast::<PySequence>()` because Blender's `mathutils.Matrix` may
/// only implement `tp_as_mapping`, not `tp_as_sequence`.
fn extract_matrix4(obj: &Bound<'_, PyAny>) -> PyResult<[[f64; 4]; 4]> {
    let mut mat = [[0.0f64; 4]; 4];
    for i in 0..4 {
        let row = obj.get_item(i)?;
        for j in 0..4 {
            mat[i][j] = row.get_item(j)?.extract()?;
        }
    }
    Ok(mat)
}

/// Extract a 3-element vector from a Python sequence (list, tuple, or numpy array).
fn extract_vec3(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let vals: Vec<f64> = obj.extract()?;
    if vals.len() != 3 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "expected 3-element vector",
        ));
    }
    Ok([vals[0], vals[1], vals[2]])
}

/// An array's memory, when that memory holds it row by row. `as_slice` alone also
/// takes an array stored by columns (`a.T`), whose memory would then read as rows
/// and give a wrong answer with no error.
pub(crate) fn c_order_slice<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(
    array: &'a numpy::PyReadonlyArray<'_, T, D>,
) -> Option<&'a [T]> {
    if array.is_c_contiguous() {
        array.as_slice().ok()
    } else {
        None
    }
}

/// Shared body of the three `(M, N)` f64 row extractors below.
///
/// All three were written out separately and differed ONLY in the dict key, the
/// column count, and the name of the local vector — same None handling, same
/// numpy fast path with its `shape[1]` guard and contiguous memcpy, same
/// sequence-protocol fallback, same error points, same ascending element order.
/// Const-generic over N so the three call sites keep their exact signatures.
fn extract_f64_rows<const N: usize>(
    dict: &Bound<'_, PyDict>,
    key: &str,
) -> PyResult<Option<Vec<[f64; N]>>> {
    let obj = match dict.get_item(key)? {
        Some(v) => {
            if v.is_none() {
                return Ok(None);
            }
            v
        }
        None => return Ok(None),
    };

    // Fast path: numpy array (direct memcpy from contiguous buffer)
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<f64>>() {
        let shape = arr.shape();
        let n = shape[0];
        if shape[1] == N {
            if let Some(s) = c_order_slice(&arr) {
                let mut rows = Vec::with_capacity(n);
                for i in 0..n {
                    rows.push(std::array::from_fn(|k| s[i * N + k]));
                }
                return Ok(Some(rows));
            }
        }
    }

    // Slow fallback: Python sequence protocol
    let n: usize = obj.len()?;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let row = obj.get_item(i)?;
        let mut out = [0.0f64; N];
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = row.get_item(k)?.extract::<f64>()?;
        }
        rows.push(out);
    }
    Ok(Some(rows))
}

/// Extract the optional packed curve rows from the dict's `"curve_faces"`
/// key — the rounded-polygon buffer of a CURVE / NGON / TEXT prim, or the
/// tube buffer of a CURVE_TUBE.
///
/// Expects an (M, 4) numpy array or nested sequence of rows.
pub(crate) fn extract_curve_faces(dict: &Bound<'_, PyDict>) -> PyResult<Option<Vec<[f64; 4]>>> {
    extract_f64_rows::<4>(dict, "curve_faces")
}

// ---------------------------------------------------------------------------
// Instruction VM extractors
// ---------------------------------------------------------------------------

/// Convert a Python list of instruction dicts to `Vec<Instruction>`.
///
/// Each dict has keys: `type` (u32 opcode), `idx` (usize), `blend` (f64),
/// `profile` (f64), `smooth` (f64).
pub fn extract_instructions(py_instructions: &Bound<'_, PyList>) -> PyResult<Vec<Instruction>> {
    let mut instructions = Vec::with_capacity(py_instructions.len());

    for item in py_instructions.iter() {
        let dict: &Bound<'_, PyDict> = item.cast()?;

        let op: u32 = dict
            .get_item("type")?
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("type"))?
            .extract()?;

        let idx: usize = match dict.get_item("idx")? {
            Some(v) => v.extract()?,
            None => 0,
        };

        let blend: f64 = match dict.get_item("blend")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let profile: f64 = match dict.get_item("profile")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let smooth: f64 = match dict.get_item("smooth")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        // OP_BOOL_SCOPE stores the target primitive index here so the
        // evaluator can look up the target's bbox for safe short-circuiting.
        // OP_EMBOSS reuses this slot for the inner edge profile class (0–4).
        let pad0: usize = match dict.get_item("_pad0")? {
            Some(v) => v.extract()?,
            None => 0,
        };

        // Aux floats — currently used by OP_EMBOSS for inner edge controls.
        let aux1: f64 = match dict.get_item("aux1")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };
        let aux2: f64 = match dict.get_item("aux2")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        // Register slots (SSA dst/src_a/src_b). The legacy Python instruction dicts are
        // STACK-ORDER and don't carry these; left at 0, `new_with_instructions`
        // back-fills stack-position slots via `assign_register_slots`. A future
        // dict that DOES carry `dst`/`src_a`/`src_b` is honoured as-is.
        let reg = |k: &str| -> PyResult<usize> {
            Ok(match dict.get_item(k)? {
                Some(v) => v.extract()?,
                None => 0,
            })
        };
        instructions.push(Instruction {
            op,
            idx,
            blend,
            profile,
            smooth,
            pad0,
            aux1,
            aux2,
            dst: reg("dst")?,
            src_a: reg("src_a")?,
            src_b: reg("src_b")?,
            // OP_EMBOSS colour flags; absent from the legacy dicts (0).
            pad1: reg("_pad1")?,
        });
    }

    Ok(instructions)
}

/// Convert a Python list of mirror entry dicts to `Vec<PrimitiveMirror>`.
///
/// Each dict holds origin, axis_x, axis_y, axis_z, flags, flip_flags and
/// blend_radius.
pub fn extract_instruction_mirrors(
    py_mirrors: &Bound<'_, PyList>,
) -> PyResult<Vec<PrimitiveMirror>> {
    let mut mirrors = Vec::with_capacity(py_mirrors.len());

    for item in py_mirrors.iter() {
        let dict: &Bound<'_, PyDict> = item.cast()?;

        let origin = extract_vec3(
            &dict
                .get_item("origin")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("origin"))?,
        )?;

        let axis_x = extract_vec3(
            &dict
                .get_item("axis_x")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("axis_x"))?,
        )?;
        let axis_y = extract_vec3(
            &dict
                .get_item("axis_y")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("axis_y"))?,
        )?;
        let axis_z = extract_vec3(
            &dict
                .get_item("axis_z")?
                .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("axis_z"))?,
        )?;

        let flags: u32 = dict
            .get_item("flags")?
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("flags"))?
            .extract()?;

        let flip_flags: u32 = match dict.get_item("flip_flags")? {
            Some(v) => v.extract()?,
            None => 0,
        };

        let blend_radius: f64 = match dict.get_item("blend_radius")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let taper: f64 = match dict.get_item("taper")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };

        let pad5: i32 = match dict.get_item("pad5")? {
            Some(v) => v.extract()?,
            None => 0,
        };

        mirrors.push(PrimitiveMirror {
            origin,
            axes: [axis_x, axis_y, axis_z],
            flags,
            flip_flags,
            blend_radius,
            taper,
            pad5: pad5 as u32,
        });
    }

    Ok(mirrors)
}
