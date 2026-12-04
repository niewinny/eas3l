//! Batched scalar and point edits. Inputs are snapshots, and every result is
//! validated before the caller publishes any edit or mutates an undo record.
use super::{sources::GeneratedStorage, ModelingError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
const MAX_POINTS: usize = 65536;
fn all() -> [bool; 3] {
    [true; 3]
}
fn one() -> f64 {
    1.0
}
fn finite(values: impl IntoIterator<Item = f64>) -> Result<()> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_POINT_EDIT",
            "point edit values must be finite",
        ))
    }
}
fn unique(ids: impl IntoIterator<Item = usize>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(ModelingError::new(
                "DUPLICATE_ID",
                "point edit IDs must be unique",
            ));
        }
    }
    if seen.len() > MAX_POINTS {
        return Err(ModelingError::new(
            "CAPACITY",
            "point edit batch exceeds65536 points",
        ));
    }
    Ok(())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarValue {
    pub id: usize,
    pub value: f64,
    #[serde(default)]
    pub maximum: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointMotion {
    pub id: usize,
    pub position: [f64; 3],
    pub motion: [f64; 3],
    #[serde(default = "all")]
    pub allowed: [bool; 3],
    #[serde(default)]
    pub nonnegative: [bool; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum PointEdit {
    Shift {
        grabbed: f64,
        now: f64,
        values: Vec<ScalarValue>,
    },
    ShiftSnapped {
        delta: f64,
        step: f64,
        values: Vec<ScalarValue>,
    },
    Scale {
        grabbed: f64,
        now: f64,
        values: Vec<ScalarValue>,
        #[serde(default)]
        ratio_epsilon: f64,
    },
    Move {
        points: Vec<PointMotion>,
        #[serde(default)]
        storage: GeneratedStorage,
        #[serde(default = "one")]
        share: f64,
    },
}
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum PointEditReply {
    Scalars(Vec<(usize, f64)>),
    Points(Vec<(usize, [f64; 3])>),
}
fn scalar_edit(
    grabbed: f64,
    now: f64,
    values: Vec<ScalarValue>,
    ratio_epsilon: Option<f64>,
    snap_step: Option<f64>,
) -> Result<PointEditReply> {
    finite([grabbed, now])?;
    if let Some(epsilon) = ratio_epsilon {
        finite([epsilon])?;
        if epsilon < 0.0 {
            return Err(ModelingError::new(
                "INVALID_POINT_EDIT",
                "ratio threshold must be nonnegative",
            ));
        }
    }
    if let Some(step) = snap_step {
        finite([step])?;
        if step < 0.0 {
            return Err(ModelingError::new(
                "INVALID_POINT_EDIT",
                "snap step must be nonnegative",
            ));
        }
    }
    unique(values.iter().map(|value| value.id))?;
    let mut result = Vec::with_capacity(values.len());
    for value in values {
        finite([value.value])?;
        if let Some(maximum) = value.maximum {
            finite([maximum])?;
            if maximum < 0.0 {
                return Err(ModelingError::new(
                    "INVALID_POINT_EDIT",
                    "scalar maximum must be nonnegative",
                ));
            }
        }
        let mut edited = if ratio_epsilon.is_some_and(|epsilon| grabbed > epsilon) {
            value.value * (now / grabbed)
        } else {
            value.value + (now - grabbed)
        };
        finite([edited])?;
        if let Some(step) = snap_step.filter(|step| *step != 0.0) {
            let steps = edited / step;
            finite([steps])?;
            edited = steps.round_ties_even() * step;
            finite([edited])?;
        }
        let edited = edited.max(0.0).min(value.maximum.unwrap_or(f64::INFINITY));
        result.push((value.id, edited));
    }
    Ok(PointEditReply::Scalars(result))
}
pub fn apply(request: PointEdit) -> Result<PointEditReply> {
    match request {
        PointEdit::Shift {
            grabbed,
            now,
            values,
        } => scalar_edit(grabbed, now, values, None, None),
        PointEdit::ShiftSnapped {
            delta,
            step,
            values,
        } => scalar_edit(0.0, delta, values, None, Some(step)),
        PointEdit::Scale {
            grabbed,
            now,
            values,
            ratio_epsilon,
        } => scalar_edit(grabbed, now, values, Some(ratio_epsilon), None),
        PointEdit::Move {
            points,
            storage,
            share,
        } => {
            finite([share])?;
            unique(points.iter().map(|value| value.id))?;
            let mut result = Vec::with_capacity(points.len());
            for point in points {
                finite(point.position)?;
                finite(point.motion)?;
                let moved: [f64; 3] = std::array::from_fn(|axis| match storage {
                    GeneratedStorage::F64 => point.position[axis] + point.motion[axis] * share,
                    GeneratedStorage::BlenderF32 => f64::from(
                        point.position[axis] as f32
                            + (f64::from(point.motion[axis] as f32) * share) as f32,
                    ),
                });
                finite(moved)?;
                let position = std::array::from_fn(|axis| {
                    if !point.allowed[axis] {
                        0.0
                    } else if point.nonnegative[axis] {
                        moved[axis].max(0.0)
                    } else {
                        moved[axis]
                    }
                });
                finite(position)?;
                result.push((point.id, position));
            }
            Ok(PointEditReply::Points(result))
        }
    }
}
