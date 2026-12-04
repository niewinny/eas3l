//! Persistent constraint values; geometric validation belongs to eas3l-sketch.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ConstraintKind {
    FixedPoint,
    Coincident,
    Horizontal,
    Vertical,
    PointOnLine,
    PointOnSegment,
    PointOnCircle,
    PointOnArc,
    Parallel,
    Perpendicular,
    Collinear,
    Distance,
    Length,
    HorizontalDistance,
    VerticalDistance,
    SignedOffset,
    Angle,
    Radius,
    Diameter,
    EqualLength,
    EqualRadius,
    Midpoint,
    Concentric,
    Tangent,
}
impl ConstraintKind {
    pub fn is_dimension(self) -> bool {
        matches!(
            self,
            Self::Distance
                | Self::Length
                | Self::HorizontalDistance
                | Self::VerticalDistance
                | Self::SignedOffset
                | Self::Angle
                | Self::Radius
                | Self::Diameter
        )
    }
    pub fn arity_valid(self, count: usize) -> bool {
        match self {
            Self::FixedPoint | Self::Length | Self::Radius | Self::Diameter => count == 1,
            Self::Horizontal | Self::Vertical | Self::Angle => matches!(count, 1 | 2),
            Self::Midpoint | Self::Tangent => matches!(count, 2 | 3),
            _ => count == 2,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ConstraintMode {
    #[default]
    Driving,
    Reference,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ConstraintProvenance {
    #[default]
    Explicit,
    Inferred,
    Intrinsic,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    pub id: String,
    pub kind: ConstraintKind,
    pub references: Vec<String>,
    pub value: Option<f64>,
    pub mode: ConstraintMode,
    pub provenance: ConstraintProvenance,
    pub datum: Vec<f64>,
    pub datum_angle: f64,
    #[serde(default = "enabled_by_default", skip_serializing_if = "is_enabled")]
    pub enabled: bool,
}
fn enabled_by_default() -> bool {
    true
}
fn is_enabled(value: &bool) -> bool {
    *value
}
impl Constraint {
    pub fn new(id: impl Into<String>, kind: ConstraintKind, references: Vec<String>) -> Self {
        Self {
            id: id.into(),
            kind,
            references,
            value: None,
            mode: ConstraintMode::Driving,
            provenance: ConstraintProvenance::Explicit,
            datum: vec![],
            datum_angle: 0.0,
            enabled: true,
        }
    }
}
