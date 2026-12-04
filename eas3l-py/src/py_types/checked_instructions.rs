//! Strict direct-CPU instruction transport, used only for new-op tapes.
use super::*;
use crate::py_sketch_common::{error, from_python};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictInstruction {
    #[serde(rename = "type")]
    op: u32,
    #[serde(default)]
    idx: usize,
    #[serde(default)]
    blend: f64,
    #[serde(default)]
    profile: f64,
    #[serde(default)]
    smooth: f64,
    #[serde(default, rename = "_pad0")]
    pad0: i64,
    #[serde(default)]
    aux1: f64,
    #[serde(default)]
    aux2: f64,
    #[serde(default)]
    dst: usize,
    #[serde(default)]
    src_a: usize,
    #[serde(default)]
    src_b: usize,
    #[serde(default, rename = "_pad1")]
    pad1: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictMirror {
    origin: [f64; 3],
    axis_x: [f64; 3],
    axis_y: [f64; 3],
    axis_z: [f64; 3],
    #[serde(default)]
    flags: u32,
    #[serde(default)]
    flip_flags: u32,
    #[serde(default)]
    blend_radius: f64,
    #[serde(default)]
    taper: f64,
    #[serde(default)]
    pad5: i32,
}

pub(crate) fn is_new_tape(list: &Bound<'_, PyList>) -> PyResult<bool> {
    for row in list.iter() {
        let Ok(row) = row.cast::<PyDict>() else {
            continue;
        };
        if let Some(value) = row.get_item("type")? {
            // A malformed explicit opcode cannot select the no-instruction
            // fallback merely because its scope table was omitted. Preserve
            // valid ordinary tags while reporting invalid transport directly.
            let op = value.extract::<u32>().map_err(|_| {
                error(
                    list.py(),
                    "INVALID_TAPE",
                    "instruction type must be an unsigned integer",
                )
            })?;
            if matches!(
                op,
                eas3l_schema::opcodes::OP_FRAME_ENTER
                    | eas3l_schema::opcodes::OP_SMOOTH_UNION_N
                    | eas3l_schema::opcodes::OP_FRAME_EXIT
                    | eas3l_schema::opcodes::OP_PROFILE_LEAF
                    | eas3l_schema::opcodes::OP_PROFILE_COMBINE
                    | eas3l_schema::opcodes::OP_PROFILE_LIFT
            ) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(crate) fn extract_checked_instructions(list: &Bound<'_, PyList>) -> PyResult<Vec<Instruction>> {
    let rows: Vec<StrictInstruction> = from_python(list.as_any(), "INVALID_TAPE")?;
    let word = |value: i64, packed: bool| -> PyResult<usize> {
        if packed && (i32::MIN as i64..=u32::MAX as i64).contains(&value) {
            Ok(value as u32 as usize)
        } else {
            usize::try_from(value)
                .map_err(|_| error(list.py(), "INVALID_TAPE", "negative instruction address"))
        }
    };
    rows.into_iter()
        .map(|row| {
            Ok(Instruction {
                op: row.op,
                idx: row.idx,
                blend: row.blend,
                profile: row.profile,
                smooth: row.smooth,
                pad0: word(row.pad0, row.op == eas3l_schema::opcodes::OP_SMOOTH_UNION_N)?,
                aux1: row.aux1,
                aux2: row.aux2,
                dst: row.dst,
                src_a: row.src_a,
                src_b: row.src_b,
                pad1: word(row.pad1, row.op == eas3l_schema::opcodes::OP_SMOOTH_UNION_N)?,
            })
        })
        .collect()
}

pub(crate) fn extract_checked_mirrors(list: &Bound<'_, PyList>) -> PyResult<Vec<PrimitiveMirror>> {
    let rows: Vec<StrictMirror> = from_python(list.as_any(), "INVALID_TAPE")?;
    Ok(rows
        .into_iter()
        .map(|row| PrimitiveMirror {
            origin: row.origin,
            axes: [row.axis_x, row.axis_y, row.axis_z],
            flags: row.flags,
            flip_flags: row.flip_flags,
            blend_radius: row.blend_radius,
            taper: row.taper,
            pad5: row.pad5 as u32,
        })
        .collect())
}
