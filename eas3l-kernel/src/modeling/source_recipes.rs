//! Portable writes for named source variants and their editor-local placement.
//! Results are complete packets; clients publish them only after success.
pub mod field_switch;
use super::point_edits::{self, PointEdit, PointEditReply, PointMotion};
use super::sources::{
    self, GeneratedStorage, PathSpec, SourceControls, SourceInput, SourceQuery, ThreadProfile,
    TurnedSpec,
};
use super::{ModelingError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Variant {
    Sketch,
    Ellipsoid,
    Stadium,
    Plane,
    Line,
    Screw,
    Spring,
    Ring,
    Countersink,
    Counterbore,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantState {
    pub variant: Variant,
    pub shape_width: f64,
    pub shape_length: f64,
    pub shape_height: f64,
    pub shape_outer_radius: f64,
    pub shape_wall_thickness: f64,
    pub shape_head_radius: f64,
    pub shape_hole_radius: f64,
    pub shape_angle: f64,
    pub shape_clearance: f64,
    pub shape_head_depth: f64,
    pub shape_wire_radius: f64,
    pub shape_pitch: f64,
    pub shape_turns: f64,
    pub shape_thread_depth: f64,
    pub shape_bevel: f64,
    pub shape_thread_profile: ThreadProfile,
    pub shape_centered: bool,
    pub shape_left_handed: bool,
    pub shape_flip: bool,
    pub shape_datum: [f64; 3],
    pub rounding: f64,
    pub profile: u32,
    pub chamfer_smooth: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum SourceRecipe {
    FieldSwitch {
        request: Box<field_switch::FieldSwitch>,
    },
    WriteGeometry {
        state: VariantState,
        #[serde(default)]
        storage: GeneratedStorage,
    },
    FillBox {
        state: VariantState,
        center: [f64; 3],
        half: [f64; 3],
        #[serde(default)]
        storage: GeneratedStorage,
    },
    Place {
        value: [f64; 3],
        axes: [bool; 3],
    },
    Move {
        center: [f64; 3],
        place: [f64; 3],
        #[serde(default = "one")]
        share: f64,
    },
    Frame {
        matrix: [f64; 16],
        place: [f64; 3],
    },
}
fn one() -> f64 {
    1.0
}
fn invalid(message: &str) -> ModelingError {
    ModelingError::new("INVALID_SOURCE_RECIPE", message)
}
fn finite(values: impl IntoIterator<Item = f64>) -> Result<()> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(invalid("source recipe values must be finite"))
    }
}
fn stored(value: f64, storage: GeneratedStorage) -> Result<f64> {
    let value = match storage {
        GeneratedStorage::F64 => value,
        GeneratedStorage::BlenderF32 => f64::from(value as f32),
    };
    finite([value])?;
    Ok(value)
}
fn set(out: &mut Map<String, Value>, key: &str, value: impl Serialize) {
    out.insert(key.into(), json!(value));
}
fn scalar(
    out: &mut Map<String, Value>,
    key: &str,
    field: &mut f64,
    value: f64,
    storage: GeneratedStorage,
) -> Result<()> {
    finite([value])?;
    set(out, key, value);
    *field = stored(value, storage)?;
    Ok(())
}
fn state_finite(state: &VariantState) -> Result<()> {
    finite(
        [
            state.shape_width,
            state.shape_length,
            state.shape_height,
            state.shape_outer_radius,
            state.shape_wall_thickness,
            state.shape_head_radius,
            state.shape_hole_radius,
            state.shape_angle,
            state.shape_clearance,
            state.shape_head_depth,
            state.shape_wire_radius,
            state.shape_pitch,
            state.shape_turns,
            state.shape_thread_depth,
            state.shape_bevel,
            state.rounding,
            state.chamfer_smooth,
        ]
        .into_iter()
        .chain(state.shape_datum),
    )
}
fn profile(state: &VariantState) -> TurnedSpec {
    match state.variant {
        Variant::Ring => TurnedSpec::Ring {
            outer_radius: state.shape_outer_radius,
            wall_thickness: state.shape_wall_thickness,
            height: state.shape_height,
        },
        Variant::Countersink => TurnedSpec::Countersink {
            head_radius: state.shape_head_radius,
            hole_radius: state.shape_hole_radius,
            depth: state.shape_height,
            included_angle: state.shape_angle,
            clearance: state.shape_clearance,
        },
        _ => TurnedSpec::Counterbore {
            head_radius: state.shape_head_radius,
            hole_radius: state.shape_hole_radius,
            depth: state.shape_height,
            head_depth: state.shape_head_depth,
            clearance: state.shape_clearance,
        },
    }
}
fn number(value: &Value, key: &str) -> Result<f64> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| invalid("native source result lacks a required numeric field"))
}
fn path_rows(path: PathSpec) -> Vec<Value> {
    path.points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let kind = path.kinds.get(i).copied().unwrap_or(0);
            let mut fields = Map::new();
            let row = &mut fields;
            set(row, "co", point);
            set(row, "kind", kind);
            set(
                row,
                "rounding",
                path.roundings.get(i).copied().unwrap_or(0.0),
            );
            if let Some(radius) = path.radii.get(i) {
                set(row, "radius", radius)
            }
            if let Some(profile) = path.profiles.get(i) {
                set(row, "profile", profile)
            }
            if let Some(smooth) = path.smooths.get(i) {
                set(row, "smooth", smooth)
            }
            if kind == 2 {
                if let Some([incoming, outgoing]) = &path.handles {
                    if let Some(value) = incoming.get(i) {
                        set(row, "handle_in", value)
                    }
                    if let Some(value) = outgoing.get(i) {
                        set(row, "handle_out", value)
                    }
                }
            }
            Value::Object(fields)
        })
        .collect()
}
fn write_geometry(
    mut state: VariantState,
    storage: GeneratedStorage,
    out: &mut Map<String, Value>,
) -> Result<()> {
    state_finite(&state)?;
    match state.variant {
        Variant::Sketch => {}
        Variant::Line => {
            let result = sources::query(SourceQuery::RectangleOfSize {
                width: state.shape_height,
                height: state.shape_width,
                keep: "width".into(),
            })?;
            let radius = result[0]
                .as_f64()
                .ok_or_else(|| invalid("invalid rectangle dimensions"))?;
            let aspect = result[1]
                .as_f64()
                .ok_or_else(|| invalid("invalid rectangle aspect"))?;
            let sizes = sources::query(SourceQuery::RectangleSize { radius, aspect })?;
            set(out, "shape_height", &sizes[0]);
            set(out, "shape_width", &sizes[1]);
            set(out, "rail_shape", 6);
            set(out, "rail_aspect", aspect);
            set(out, "tube_radius", radius);
        }
        Variant::Screw => {
            let dims = sources::query(SourceQuery::ScrewDimensions {
                core_radius: state.shape_outer_radius,
                thread_depth: state.shape_thread_depth,
                pitch: state.shape_pitch,
                length: state.shape_length,
                bevel: state.shape_bevel,
                thread_profile: state.shape_thread_profile,
                left_handed: state.shape_left_handed,
                centered: state.shape_centered,
                datum: state.shape_datum,
            })?;
            set(out, "half_extents", &dims["half_extents"]);
            set(out, "bbox_center", &dims["bbox_center"]);
        }
        Variant::Spring => {
            let input = SourceInput::Spring {
                radius: state.shape_outer_radius,
                pitch: state.shape_pitch,
                turns: state.shape_turns,
                wire_radius: state.shape_wire_radius,
                left_handed: state.shape_left_handed,
                centered: state.shape_centered,
                tolerance: sources::default_tolerance(),
                max_segments: sources::default_segments(),
            };
            let path = sources::generated_spring_path(&input, state.shape_datum, storage)?;
            set(out, "tube_points", path_rows(path));
            set(out, "tube_cyclic", false);
            set(out, "tube_radius", state.shape_wire_radius);
        }
        Variant::Ellipsoid | Variant::Stadium | Variant::Plane => {
            let half = [state.shape_width, state.shape_length, state.shape_height]
                .map(|v| (v * 0.5).max(0.001));
            finite(half)?;
            set(out, "half_extents", half);
            if matches!(state.variant, Variant::Stadium) {
                set(out, "bevel", half[0].min(half[1]));
                set(out, "bevel_profile", 0);
                set(out, "bevel_chamfer_smooth", 0.0);
            } else if matches!(state.variant, Variant::Plane) {
                let sign = if state.shape_flip { 1.0 } else { -1.0 };
                let center = [
                    state.shape_datum[0],
                    state.shape_datum[1],
                    state.shape_datum[2] + sign * half[2],
                ];
                finite(center)?;
                set(out, "bbox_center", center);
            }
        }
        Variant::Ring | Variant::Countersink | Variant::Counterbore => {
            let effective = sources::query(SourceQuery::Turned {
                profile: profile(&state),
            })?;
            let effective = &effective["effective"];
            if matches!(state.variant, Variant::Ring) {
                let value = number(effective, "outer_radius")?;
                scalar(
                    out,
                    "shape_outer_radius",
                    &mut state.shape_outer_radius,
                    value,
                    storage,
                )?;
                let value = number(effective, "wall_thickness")?;
                scalar(
                    out,
                    "shape_wall_thickness",
                    &mut state.shape_wall_thickness,
                    value,
                    storage,
                )?;
                let value = number(effective, "height")?;
                scalar(out, "shape_height", &mut state.shape_height, value, storage)?;
            } else {
                let clearance = number(effective, "clearance")?;
                let value = number(effective, "head_radius")? - clearance;
                scalar(
                    out,
                    "shape_head_radius",
                    &mut state.shape_head_radius,
                    value,
                    storage,
                )?;
                let value = number(effective, "hole_radius")? - clearance;
                scalar(
                    out,
                    "shape_hole_radius",
                    &mut state.shape_hole_radius,
                    value,
                    storage,
                )?;
                if matches!(state.variant, Variant::Counterbore) {
                    let value = number(effective, "head_depth")?;
                    scalar(
                        out,
                        "shape_head_depth",
                        &mut state.shape_head_depth,
                        value,
                        storage,
                    )?;
                }
            }
            let controls = SourceControls {
                rounding: state.rounding,
                profile: f64::from(state.profile),
                chamfer_smooth: state.chamfer_smooth,
                ..Default::default()
            };
            let (path, _) = sources::generated_turned_path(
                &profile(&state),
                state.shape_datum,
                &controls,
                storage,
            )?;
            set(out, "lathe_source", 0);
            set(out, "tube_cyclic", true);
            set(out, "revolve_angle", std::f64::consts::TAU);
            set(out, "tube_points", path_rows(path));
        }
    }
    Ok(())
}
fn fill_box(
    mut state: VariantState,
    center: [f64; 3],
    half: [f64; 3],
    storage: GeneratedStorage,
) -> Result<Value> {
    state_finite(&state)?;
    finite(center.into_iter().chain(half))?;
    if half.iter().any(|v| *v < 0.0) {
        return Err(invalid("box half extents must be nonnegative"));
    }
    let mut out = Map::new();
    if matches!(state.variant, Variant::Sketch) {
        set(&mut out, "curve_depth", (2.0 * half[2]).max(0.002));
        return Ok(Value::Object(out));
    }
    set(&mut out, "bbox_center", center);
    scalar(
        &mut out,
        "shape_height",
        &mut state.shape_height,
        2.0 * half[2],
        storage,
    )?;
    match state.variant {
        Variant::Line => {
            scalar(
                &mut out,
                "shape_width",
                &mut state.shape_width,
                2.0 * half[1],
                storage,
            )?;
            set(
                &mut out,
                "tube_points",
                [
                    json!({"co":[center[0]-half[0],center[1],center[2]],"kind":0,"radius":1.0,"rounding":0.0}),
                    json!({"co":[center[0]+half[0],center[1],center[2]],"kind":0,"radius":1.0,"rounding":0.0}),
                ],
            );
            set(&mut out, "tube_cyclic", false);
        }
        Variant::Screw => {
            let radius = half[0].min(half[1]).max(0.000002);
            let height = (2.0 * half[2]).max(0.000002);
            scalar(
                &mut out,
                "shape_outer_radius",
                &mut state.shape_outer_radius,
                radius * 0.8,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_thread_depth",
                &mut state.shape_thread_depth,
                radius * 0.2,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_bevel",
                &mut state.shape_bevel,
                radius * 0.2,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_length",
                &mut state.shape_length,
                height,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_pitch",
                &mut state.shape_pitch,
                (height / 4.0).max(0.000001),
                storage,
            )?;
            state.shape_datum = center
                .map(|v| stored(v, storage))
                .into_iter()
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .expect("three coordinates");
            set(&mut out, "shape_datum", center);
        }
        Variant::Spring => {
            let radius = half[0].min(half[1]);
            let wire = radius.min(half[2]) * 0.1;
            scalar(
                &mut out,
                "shape_wire_radius",
                &mut state.shape_wire_radius,
                wire.max(0.001),
                storage,
            )?;
            scalar(
                &mut out,
                "shape_outer_radius",
                &mut state.shape_outer_radius,
                (radius - wire).max(0.001),
                storage,
            )?;
            scalar(
                &mut out,
                "shape_pitch",
                &mut state.shape_pitch,
                ((2.0 * half[2] - 2.0 * wire) / 4.0).max(0.001),
                storage,
            )?;
            state.shape_datum = center;
            set(&mut out, "shape_datum", center);
        }
        Variant::Ellipsoid | Variant::Stadium | Variant::Plane => {
            scalar(
                &mut out,
                "shape_width",
                &mut state.shape_width,
                2.0 * half[0],
                storage,
            )?;
            scalar(
                &mut out,
                "shape_length",
                &mut state.shape_length,
                2.0 * half[1],
                storage,
            )?;
            state.shape_datum = [center[0], center[1], center[2] + half[2]];
            set(&mut out, "shape_datum", state.shape_datum);
        }
        Variant::Ring => {
            let radius = half[0].min(half[1]);
            scalar(
                &mut out,
                "shape_outer_radius",
                &mut state.shape_outer_radius,
                radius,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_wall_thickness",
                &mut state.shape_wall_thickness,
                radius * 0.2,
                storage,
            )?;
            set(&mut out, "place", [center[0], center[1], 0.0]);
            state.shape_datum = [0.0, 0.0, center[2]];
            set(&mut out, "shape_datum", state.shape_datum);
        }
        Variant::Countersink | Variant::Counterbore => {
            let radius = half[0].min(half[1]);
            scalar(
                &mut out,
                "shape_head_radius",
                &mut state.shape_head_radius,
                radius,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_hole_radius",
                &mut state.shape_hole_radius,
                radius * 0.5,
                storage,
            )?;
            scalar(
                &mut out,
                "shape_head_depth",
                &mut state.shape_head_depth,
                half[2] * 0.5,
                storage,
            )?;
            set(&mut out, "place", [center[0], center[1], 0.0]);
            state.shape_datum = [0.0, 0.0, center[2] + half[2]];
            set(&mut out, "shape_datum", state.shape_datum);
        }
        Variant::Sketch => unreachable!("handled above"),
    }
    state.shape_datum = state
        .shape_datum
        .map(|v| stored(v, storage))
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .expect("three coordinates");
    write_geometry(state, storage, &mut out)?;
    Ok(Value::Object(out))
}
pub fn apply(request: SourceRecipe) -> Result<Value> {
    let result = match request {
        SourceRecipe::FieldSwitch { request } => field_switch::apply(*request),
        SourceRecipe::WriteGeometry { state, storage } => {
            let mut out = Map::new();
            write_geometry(state, storage, &mut out)?;
            Ok(Value::Object(out))
        }
        SourceRecipe::FillBox {
            state,
            center,
            half,
            storage,
        } => fill_box(state, center, half, storage),
        SourceRecipe::Place { value, axes } => move_point(value, [0.0; 3], axes, 1.0),
        SourceRecipe::Move {
            center,
            place,
            share,
        } => move_point(center, place, [true; 3], share),
        SourceRecipe::Frame { matrix, place } => {
            finite(matrix.into_iter().chain(place))?;
            let m = nalgebra::Matrix4::<f32>::from_column_slice(&matrix.map(|v| v as f32));
            let p = nalgebra::Matrix4::<f32>::new_translation(&nalgebra::Vector3::from(
                place.map(|v| v as f32),
            ));
            let out = (m * p).map(f64::from);
            finite(out.as_slice().iter().copied())?;
            Ok(json!(out.as_slice()))
        }
    }?;
    reject_null(&result)?;
    Ok(result)
}
fn reject_null(value: &Value) -> Result<()> {
    match value {
        Value::Null => Err(invalid(
            "derived source recipe values exceed finite precision",
        )),
        Value::Array(values) => {
            for v in values {
                reject_null(v)?;
            }
            Ok(())
        }
        Value::Object(values) => {
            for v in values.values() {
                reject_null(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
fn move_point(
    position: [f64; 3],
    motion: [f64; 3],
    allowed: [bool; 3],
    share: f64,
) -> Result<Value> {
    let PointEditReply::Points(rows) = point_edits::apply(PointEdit::Move {
        points: vec![PointMotion {
            id: 0,
            position,
            motion,
            allowed,
            nonnegative: [false; 3],
        }],
        storage: GeneratedStorage::F64,
        share,
    })?
    else {
        unreachable!("point reply")
    };
    Ok(json!(rows[0].1))
}
