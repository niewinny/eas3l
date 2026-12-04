//! ESDL transport over the host's raw dictionaries, with cached encoded records
//! copied directly. The shared eas3l-esdl codec owns every wire record and table.
use eas3l_esdl::{
    encode_chain_prefix, encode_mix, encode_profile_sources, encode_raw_modifier, encode_raw_prim,
    encode_scope, encode_spline_with_section_joints, PrimitivePatchHeader, SceneDeltaWriter,
    UpsertHeader,
};
use eas3l_model::{
    ChainKind, CurveKind, MeshGridRef, MixField, ObjectId, RawCurveSpline, RawModifier, RawPrim,
    RawTextContour, RawWorldTransformPatch, ScopeEntry, ScopeKind, ScopeSlot,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyMemoryView};

macro_rules! required {
    ($dict:expr, $key:literal) => {
        $dict
            .get_item(pyo3::intern!($dict.py(), $key))?
            .ok_or_else(|| PyKeyError::new_err($key))?
    };
}
macro_rules! optional {
    ($dict:expr, $key:literal) => {
        $dict.get_item(pyo3::intern!($dict.py(), $key))?
    };
}

fn unsigned(value: &Bound<'_, PyAny>, mask: u64) -> PyResult<u64> {
    if let Ok(value) = value.extract::<i64>() {
        return Ok(value as u64 & mask);
    }
    if let Ok(value) = value.extract::<u64>() {
        return Ok(value & mask);
    }
    // Python's writer masks IDs/hashes, including negative or arbitrary-size ints.
    value.call_method1("__and__", (mask,))?.extract()
}
fn u32_value(value: &Bound<'_, PyAny>) -> PyResult<u32> {
    Ok(unsigned(value, u64::from(u32::MAX))? as u32)
}
fn integer<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.is_instance_of::<PyInt>() {
        Ok(value.clone())
    } else {
        value.py().get_type::<PyInt>().call1((value,))
    }
}
fn i32_value(value: &Bound<'_, PyAny>) -> PyResult<i32> {
    integer(value)?.extract()
}
fn f32_value(value: &Bound<'_, PyAny>) -> PyResult<f32> {
    let value: f64 = value.extract()?;
    narrow_f32(value)
}
fn narrow_f32(value: f64) -> PyResult<f32> {
    let narrowed = value as f32;
    if value.is_finite() && !narrowed.is_finite() {
        return Err(PyOverflowError::new_err(
            "float too large to pack with f format",
        ));
    }
    Ok(narrowed)
}
fn coerced_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value.py().get_type::<PyFloat>().call1((value,))?.extract()
}
fn numeric_pairs(value: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    value
        .try_iter()?
        .map(|value| {
            let value = value?;
            Ok([value.get_item(0)?.extract()?, value.get_item(1)?.extract()?])
        })
        .collect()
}
fn f32_array<const N: usize>(value: &Bound<'_, PyAny>) -> PyResult<[f32; N]> {
    let values: [Bound<'_, PyAny>; N] = value.extract()?;
    let mut result = [0.; N];
    for (slot, value) in result.iter_mut().zip(&values) {
        *slot = f32_value(value)?;
    }
    Ok(result)
}
fn raw_prim(value: &Bound<'_, PyAny>) -> PyResult<RawPrim> {
    let p = value.cast::<PyDict>()?;
    let grid_dims = match optional!(p, "grid_dims") {
        Some(v) if v.is_truthy()? => {
            let v: [Bound<'_, PyAny>; 3] = v.extract()?;
            [u32_value(&v[0])?, u32_value(&v[1])?, u32_value(&v[2])?]
        }
        _ => [0; 3],
    };
    let grid_origin = match optional!(p, "grid_origin") {
        Some(v) if v.is_truthy()? => f32_array(&v)?,
        _ => [0.; 3],
    };
    Ok(RawPrim {
        obj: ObjectId(u32_value(&required!(p, "obj"))?),
        prim_type: u32_value(&required!(p, "prim_type"))?,
        world_matrix: required!(p, "world_matrix").extract()?,
        bbox_center: required!(p, "bbox_center").extract()?,
        rounding: f32_value(&required!(p, "rounding"))?,
        profile: f32_value(&required!(p, "profile"))?,
        chamfer_smooth: f32_value(&required!(p, "chamfer_smooth"))?,
        shape_param: f32_value(&required!(p, "shape_param"))?,
        bevel: f32_value(&required!(p, "bevel"))?,
        bevel_profile: f32_value(&required!(p, "bevel_profile"))?,
        bevel_chamfer_smooth: f32_value(&required!(p, "bevel_chamfer_smooth"))?,
        half_extents: f32_array(&required!(p, "half_extents"))?,
        min_scale_unused: f32_value(&required!(p, "min_scale_unused"))?,
        curve_cyclic: required!(p, "curve_cyclic").is_truthy()?,
        curve_vert_start: u32_value(&required!(p, "curve_vert_start"))?,
        curve_vert_count: u32_value(&required!(p, "curve_vert_count"))?,
        taper: f32_value(&required!(p, "taper"))?,
        material_color: f32_array(&required!(p, "material_color"))?,
        material_blend: f32_value(&required!(p, "material_blend"))?,
        material_mix: f32_value(&required!(p, "material_mix"))?,
        curve_plane_matrix: optional!(p, "curve_plane_matrix")
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?,
        grid: MeshGridRef {
            hash: optional!(p, "grid_hash")
                .map(|v| unsigned(&v, u64::MAX))
                .transpose()?
                .unwrap_or(0),
            dims: grid_dims,
            origin: grid_origin,
            spacing: optional!(p, "grid_spacing")
                .map(|v| f32_value(&v))
                .transpose()?
                .unwrap_or(0.),
        },
    })
}

fn slot(value: &Bound<'_, PyAny>) -> PyResult<ScopeSlot> {
    let d = value.cast::<PyDict>()?;
    Ok(ScopeSlot {
        origin: f32_array(&required!(d, "origin"))?,
        axis_x: f32_array(&required!(d, "axis_x"))?,
        axis_y: f32_array(&required!(d, "axis_y"))?,
        axis_z: f32_array(&required!(d, "axis_z"))?,
        flags: i32_value(&required!(d, "flags"))?,
        flip_flags: i32_value(&required!(d, "flip_flags"))?,
        blend_radius: f32_value(&required!(d, "blend_radius"))?,
        _pad5: optional!(d, "pad5")
            .map(|v| i32_value(&v))
            .transpose()?
            .unwrap_or(0),
    })
}
fn raw_modifier(value: &Bound<'_, PyAny>) -> PyResult<RawModifier> {
    let m = value.cast::<PyDict>()?;
    let slot_entry = optional!(m, "slot_entry")
        .filter(|v| !v.is_none())
        .map(|v| slot(&v))
        .transpose()?;
    let mut fence_entries = Vec::new();
    match optional!(m, "fence_entries") {
        Some(values) if values.is_truthy()? => {
            for value in values.try_iter()? {
                fence_entries.push(slot(&value?)?);
            }
        }
        _ => {}
    }
    Ok(RawModifier {
        modifier_type: i32_value(&required!(m, "modifier_type"))?,
        source_idx: i32_value(&required!(m, "source_idx"))?,
        target_idx: i32_value(&required!(m, "target_idx"))?,
        operation: i32_value(&required!(m, "operation"))?,
        blend: f32_value(&required!(m, "blend"))?,
        blend_profile: f32_value(&required!(m, "blend_profile"))?,
        blend_smooth: f32_value(&required!(m, "blend_smooth"))?,
        emboss_radius: f32_value(&required!(m, "emboss_radius"))?,
        emboss_inner_radius: f32_value(&required!(m, "emboss_inner_radius"))?,
        emboss_inner_profile: f32_value(&required!(m, "emboss_inner_profile"))?,
        emboss_inner_smooth: f32_value(&required!(m, "emboss_inner_smooth"))?,
        material_blend: f32_value(&required!(m, "material_blend"))?,
        slot_entry,
        fence_entries,
    })
}
fn scope(value: &Bound<'_, PyAny>) -> PyResult<ScopeEntry> {
    let s = value.cast::<PyDict>()?;
    let kind_value = required!(s, "kind");
    let kind = match kind_value.extract::<&str>()? {
        "mirror" => ScopeKind::Mirror,
        "array" => ScopeKind::Array,
        "circle_array" => ScopeKind::CircleArray,
        "twist" => ScopeKind::Twist,
        "bend" => ScopeKind::Bend,
        _ => return Err(PyKeyError::new_err(kind_value.to_string())),
    };
    Ok(ScopeEntry {
        kind,
        origin: required!(s, "origin").extract()?,
        axis_x: required!(s, "axis_x").extract()?,
        axis_y: required!(s, "axis_y").extract()?,
        axis_z: required!(s, "axis_z").extract()?,
        flags: i32_value(&required!(s, "flags"))?,
        flip_flags: i32_value(&required!(s, "flip_flags"))?,
        blend_radius: f32_value(&required!(s, "blend_radius"))?,
        array_smooth: f32_value(&required!(s, "array_smooth"))?,
        pad5: 0,
    })
}
fn mix(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<MixField>> {
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let m = value.cast::<PyDict>()?;
    Ok(Some(MixField {
        color: f32_array(&required!(m, "color"))?,
        smoothness: f32_value(&required!(m, "smoothness"))?,
        field_type: u32_value(&required!(m, "field_type"))?,
        rounding: f32_value(&required!(m, "rounding"))?,
        min_scale: f32_value(&required!(m, "min_scale"))?,
        shape_param: f32_value(&required!(m, "shape_param"))?,
        half_extents: f32_array(&required!(m, "half_extents"))?,
        inv_matrix: f32_array(&required!(m, "inv_matrix"))?,
    }))
}

fn spline(value: &Bound<'_, PyAny>) -> PyResult<(RawCurveSpline, Vec<u32>)> {
    let sp = value.cast::<PyDict>()?;
    let kind = optional!(sp, "kind");
    let name = kind
        .as_ref()
        .map(|v| v.extract::<&str>())
        .transpose()?
        .unwrap_or("faces");
    let mut section_joints = Vec::new();
    let mut result = RawCurveSpline {
        is_cyclic: required!(sp, "is_cyclic").is_truthy()?,
        ..Default::default()
    };
    match name {
        "faces" => {
            result.kind = CurveKind::Faces;
            result.segments = required!(sp, "segments").extract()?;
        }
        "tube" | "rail" => {
            result.kind = if name == "rail" {
                CurveKind::Rail
            } else {
                CurveKind::Tube
            };
            result.segments_3d = required!(sp, "segments_3d").extract()?;
            result.seg_radii = numeric_pairs(&required!(sp, "seg_radii"))?;
            if name == "rail" {
                result.seg_twists = numeric_pairs(&required!(sp, "seg_twists"))?;
                result.section_sides = optional!(sp, "section_sides")
                    .map(|v| integer(&v).and_then(|v| u32_value(&v)))
                    .transpose()?
                    .unwrap_or(0);
                result.section_mirror = optional!(sp, "section_mirror")
                    .map(|v| v.is_truthy())
                    .transpose()?
                    .unwrap_or(true);
                result.section_inner = optional!(sp, "section_inner")
                    .map(|v| coerced_float(&v))
                    .transpose()?
                    .unwrap_or(0.);
                result.section_line = optional!(sp, "section_line")
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                if let Some(joints) = optional!(sp, "section_joints") {
                    for value in joints.try_iter()? {
                        section_joints.push(u32_value(&integer(&value?)?)?);
                    }
                }
                result.section_keep_height = optional!(sp, "section_keep_height")
                    .map(|v| v.is_truthy())
                    .transpose()?
                    .unwrap_or(false);
            }
        }
        "revolve" => {
            result.kind = CurveKind::Revolve;
            result.resolution_u = optional!(sp, "resolution_u")
                .map(|v| integer(&v).and_then(|v| u32_value(&v)))
                .transpose()?
                .unwrap_or(0);
            result.rounding = optional!(sp, "rounding")
                .map(|v| narrow_f32(coerced_float(&v)?))
                .transpose()?
                .unwrap_or(0.);
            result.segments = required!(sp, "segments").extract()?;
        }
        "ngon" => {
            result.kind = CurveKind::Ngon;
            result.poly_verts = required!(sp, "poly_verts").extract()?;
            result.poly_radii = required!(sp, "poly_radii")
                .try_iter()?
                .map(|v| v?.extract())
                .collect::<PyResult<_>>()?;
            if let Some(profiles) = optional!(sp, "poly_profiles") {
                for value in profiles.try_iter()? {
                    result.poly_profiles.push(integer(&value?)?.extract()?);
                }
            }
            if let Some(values) = optional!(sp, "poly_smooths") {
                values.len()?;
                result.poly_smooths = values
                    .try_iter()?
                    .map(|v| coerced_float(&v?))
                    .collect::<PyResult<_>>()?;
            }
        }
        "screw" => {
            result.kind = CurveKind::Screw;
            let pairs = required!(sp, "poly_verts");
            if pairs.len()? != 3 {
                return Err(PyValueError::new_err(
                    "Screw requires exactly three parameter pairs",
                ));
            }
            for pair in pairs.try_iter()? {
                let pair = pair?;
                if pair.len()? != 2 {
                    return Err(PyValueError::new_err(
                        "Screw requires exactly three parameter pairs",
                    ));
                }
                result.poly_verts.push([
                    coerced_float(&pair.get_item(0)?)?,
                    coerced_float(&pair.get_item(1)?)?,
                ]);
            }
        }
        "text" => {
            result.kind = CurveKind::Text;
            if let Some(contours) = optional!(sp, "contours") {
                for value in contours.try_iter()? {
                    let value = value?;
                    let c = value.cast::<PyDict>()?;
                    result.contours.push(RawTextContour {
                        is_cyclic: optional!(c, "is_cyclic")
                            .map(|v| v.is_truthy())
                            .transpose()?
                            .unwrap_or(true),
                        segments: required!(c, "segments").extract()?,
                    });
                }
            }
        }
        _ => return Err(PyKeyError::new_err(name.to_owned())),
    }
    Ok((result, section_joints))
}

fn append_record(data: &mut Vec<u8>, kind: &str, record: &Bound<'_, PyAny>) -> PyResult<()> {
    match kind {
        "primitive" => encode_raw_prim(data, &raw_prim(record)?),
        "modifier" => encode_raw_modifier(data, &raw_modifier(record)?),
        "scope" => encode_scope(data, &scope(record)?),
        "spline" => {
            let (value, joints) = spline(record)?;
            encode_spline_with_section_joints(data, &value, &joints);
        }
        "mix" => encode_mix(data, &mix(Some(record))?),
        "profile_sources" => {
            encode_profile_sources(data, &crate::py_esdl_profiles::profile_sources(record)?)
        }
        _ => return Err(PyValueError::new_err("unknown ESDL record kind")),
    }
    Ok(())
}
fn append_cached(data: &mut Vec<u8>, kind: &str, record: &Bound<'_, PyAny>) -> PyResult<()> {
    let dict = record.cast::<PyDict>()?;
    if let Some(packed) = optional!(dict, "_easel_packed").filter(|v| !v.is_none()) {
        if let Ok(bytes) = packed.cast::<PyBytes>() {
            data.extend_from_slice(bytes.as_bytes());
        } else {
            let view = record.py().get_type::<PyMemoryView>().call1((packed,))?;
            let bytes = view.call_method1("cast", ("B",))?;
            data.extend_from_slice(&PyBuffer::<u8>::get(&bytes)?.to_vec(record.py())?);
        }
        Ok(())
    } else {
        append_record(data, kind, record)
    }
}

#[pyfunction]
fn esdl_encode_record<'py>(
    py: Python<'py>,
    kind: &str,
    record: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut data = Vec::new();
    append_record(&mut data, kind, record)?;
    Ok(PyBytes::new(py, &data))
}

#[pyfunction]
#[pyo3(signature = (chains, removed, full_resync, prim_patches = None, world_transform_patches = None, *, pose_patches = None))]
fn esdl_pack_scene_delta<'py>(
    py: Python<'py>,
    chains: &Bound<'py, PyAny>,
    removed: &Bound<'py, PyAny>,
    full_resync: &Bound<'py, PyAny>,
    prim_patches: Option<&Bound<'py, PyAny>>,
    world_transform_patches: Option<&Bound<'py, PyAny>>,
    pose_patches: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    if pose_patches.is_some() && world_transform_patches.is_some() {
        return Err(PyValueError::new_err(
            "world_transform_patches and legacy pose_patches are exclusive",
        ));
    }
    let removed = removed
        .try_iter()?
        .map(|v| Ok(ObjectId(u32_value(&v?)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let mut writer = SceneDeltaWriter::new();
    if let Some(patches) = prim_patches {
        for patch in patches.try_iter()? {
            let patch = patch?;
            let p = patch.cast::<PyDict>()?;
            let header = PrimitivePatchHeader {
                base: ObjectId(u32_value(&required!(p, "base"))?),
                prim_index: u32_value(&required!(p, "prim_index"))?,
                expected_obj: ObjectId(u32_value(&required!(p, "expected_obj"))?),
                expected_prim_count: u32_value(&required!(p, "expected_prim_count"))?,
                flags: u32_value(&required!(p, "flags"))?,
                expected_geometry_generation: unsigned(
                    &required!(p, "expected_geometry_generation"),
                    u64::MAX,
                )?,
            };
            encode_raw_prim(
                writer.primitive_patch_payload(header),
                &raw_prim(&required!(p, "prim"))?,
            );
        }
    }
    if let Some(patches) = pose_patches.or(world_transform_patches) {
        for patch in patches.try_iter()? {
            let patch = patch?;
            let p = patch.cast::<PyDict>()?;
            let main_id = optional!(p, "main_id").or(optional!(p, "base"));
            let main_id = main_id
                .filter(|v| !v.is_none())
                .ok_or_else(|| PyValueError::new_err("WORLD-transform patch requires main_id"))?;
            let matrix = optional!(p, "main_world_matrix").or(optional!(p, "current_root_world"));
            let matrix = matrix.filter(|v| !v.is_none()).ok_or_else(|| {
                PyValueError::new_err("main_world_matrix must contain exactly 16 f64 values")
            })?;
            let matrix = matrix.extract::<[f64; 16]>().map_err(|_| {
                PyValueError::new_err("main_world_matrix must contain exactly 16 f64 values")
            })?;
            writer.world_transform_patch(&RawWorldTransformPatch {
                main_id: ObjectId(u32_value(&main_id)?),
                flags: u32_value(&required!(p, "flags"))?,
                expected_geometry_generation: unsigned(
                    &required!(p, "expected_geometry_generation"),
                    u64::MAX,
                )?,
                main_world_matrix: matrix,
            });
        }
    }
    for chain in chains.try_iter()? {
        let chain = chain?;
        let ch = chain.cast::<PyDict>()?;
        let prims = required!(ch, "prims");
        let modifiers = required!(ch, "modifiers");
        let scopes = required!(ch, "scopes");
        let splines = required!(ch, "curve_splines");
        let header = UpsertHeader {
            base: ObjectId(u32_value(&required!(ch, "base"))?),
            kind: if required!(ch, "kind").eq("standalone")? {
                ChainKind::Standalone
            } else {
                ChainKind::Chain
            },
            content_hash: unsigned(&required!(ch, "content_hash"), u64::MAX)?,
            prim_count: prims.len()?,
            modifier_count: modifiers.len()?,
            scope_count: scopes.len()?,
            curve_spline_count: splines.len()?,
        };
        let data = writer.upsert_payload(header);
        let mut ranges = Vec::new();
        for range in required!(ch, "modifier_ranges").try_iter()? {
            let range: [Bound<'_, PyAny>; 2] = range?.extract()?;
            ranges.push((
                u32_value(&range[0])? as usize,
                u32_value(&range[1])? as usize,
            ));
        }
        let names = required!(ch, "object_names")
            .try_iter()?
            .map(|v| Ok(ObjectId(u32_value(&v?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        encode_chain_prefix(data, &ranges, &names);
        for prim in prims.try_iter()? {
            append_cached(data, "primitive", &prim?)?;
        }
        for modifier in modifiers.try_iter()? {
            append_cached(data, "modifier", &modifier?)?;
        }
        for value in scopes.try_iter()? {
            encode_scope(data, &scope(&value?)?);
        }
        for value in splines.try_iter()? {
            append_cached(data, "spline", &value?)?;
        }
        encode_mix(data, &mix(optional!(ch, "mix").as_ref())?);
        if let Some(sources) = optional!(ch, "profile_sources") {
            encode_profile_sources(data, &crate::py_esdl_profiles::profile_sources(&sources)?);
        } else {
            encode_profile_sources(data, &[]);
        }
    }
    Ok(PyBytes::new(
        py,
        &writer.finish(full_resync.is_truthy()?, &removed),
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(esdl_pack_scene_delta, module)?)?;
    module.add_function(wrap_pyfunction!(esdl_encode_record, module)?)?;
    Ok(())
}
