//! Saved 2D authoring values. Geometry validation and evaluation live above this model.
use serde::{Deserialize, Serialize};

pub type Vec2 = [f64; 2];
pub type Vec3 = [f64; 3];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub origin: Vec3,
    pub x_axis: Vec3,
    pub y_axis: Vec3,
}
impl Default for Plane {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    pub minimum: Vec2,
    pub maximum: Vec2,
}
impl Default for Domain {
    fn default() -> Self {
        Self {
            minimum: [-100.0; 2],
            maximum: [100.0; 2],
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub id: String,
    pub position: Vec2,
    pub role: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Entity {
    Line {
        id: String,
        start: String,
        end: String,
        construction: bool,
        extension: String,
    },
    Circle {
        id: String,
        center: String,
        radius: f64,
        construction: bool,
    },
    Arc {
        id: String,
        start: String,
        end: String,
        center: String,
        clockwise: bool,
        construction: bool,
        extension: String,
    },
}
impl Entity {
    pub fn id(&self) -> &str {
        match self {
            Self::Line { id, .. } | Self::Circle { id, .. } | Self::Arc { id, .. } => id,
        }
    }
    pub fn construction(&self) -> bool {
        match self {
            Self::Line { construction, .. }
            | Self::Circle { construction, .. }
            | Self::Arc { construction, .. } => *construction,
        }
    }
    pub fn point_ids(&self) -> Vec<&str> {
        match self {
            Self::Line { start, end, .. } => vec![start, end],
            Self::Circle { center, .. } => vec![center],
            Self::Arc {
                start, end, center, ..
            } => vec![start, end, center],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub format: String,
    pub version: u32,
    pub units: String,
    pub id: String,
    pub revision: u64,
    pub plane: Plane,
    pub domain: Domain,
    pub drawing_axis_angle: f64,
    pub points: Vec<Point>,
    pub entities: Vec<Entity>,
}
impl Document {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            format: "easel.sources".into(),
            version: 1,
            units: "mm".into(),
            id: id.into(),
            revision: 0,
            plane: Plane::default(),
            domain: Domain::default(),
            drawing_axis_angle: 0.0,
            points: vec![],
            entities: vec![],
        }
    }
    pub fn point(&self, id: &str) -> Option<&Point> {
        self.points.iter().find(|p| p.id == id)
    }
    pub fn entity(&self, id: &str) -> Option<&Entity> {
        self.entities.iter().find(|e| e.id() == id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OperationKind {
    Circle,
    Path,
    Pick,
    Left,
    Right,
    Union,
    Intersection,
    Difference,
    SmoothUnion,
    SmoothIntersection,
    SmoothDifference,
}
impl OperationKind {
    pub fn is_leaf(self) -> bool {
        matches!(
            self,
            Self::Circle | Self::Path | Self::Pick | Self::Left | Self::Right
        )
    }
    pub fn is_smooth(self) -> bool {
        matches!(
            self,
            Self::SmoothUnion | Self::SmoothIntersection | Self::SmoothDifference
        )
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpanReference {
    pub source_id: Option<String>,
    pub role: String,
    pub parameter_start: f64,
    pub parameter_end: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceWitness {
    pub source_id: Option<String>,
    pub role: String,
    pub parameter: f64,
    pub normal_offset: f64,
}
pub type BoundaryKey = (String, String, i32);
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionRecipe {
    pub format: String,
    pub version: u32,
    pub document_id: String,
    pub operation_id: String,
    pub source_ids: Vec<String>,
    pub boundary_signature: Vec<Vec<BoundaryKey>>,
    pub intervals: Vec<SpanReference>,
    pub witness: SourceWitness,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub id: String,
    pub kind: OperationKind,
    pub inputs: Vec<String>,
    pub sources: Vec<String>,
    pub rings: Vec<Vec<String>>,
    pub recipe: Option<RegionRecipe>,
    pub blend_width: f64,
}
impl Operation {
    pub fn source_ids(&self) -> Vec<String> {
        let mut result = self.sources.clone();
        for id in self.rings.iter().flatten() {
            if !result.contains(id) {
                result.push(id.clone());
            }
        }
        result
    }
}

// Persistent constraints are supplied by the native solver lane.
pub mod constraints;
pub use constraints::{Constraint, ConstraintKind, ConstraintMode, ConstraintProvenance};

/// Ordered authoring metadata. The checked operation graph remains the compiler input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TapeEntry {
    pub id: String,
    pub operation_id: Option<String>,
    pub source_ids: Vec<String>,
    pub boolean: String,
    pub blend_width: f64,
    pub side: String,
    pub kind: String,
    pub join_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoringTape {
    pub entries: Vec<TapeEntry>,
    pub output_id: String,
}

/// One side of a corner: a source and which of its parts runs there. `CURVE` is the line, arc or
/// circle itself, a line's support included; an arc's tangent rays are `START_EXTENSION` and
/// `END_EXTENSION`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CornerSide {
    pub source: String,
    pub part: String,
}

/// A corner of a hard output, named by what meets there and never by a coordinate. `sides` are
/// in order. Two curves can cross twice, and `branch` says which crossing: 0 for two lines; for a
/// line and a circle the sign of the corner's place along the line from the circle's centre; for
/// two circles the side of the line from the first centre to the second.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CornerKey {
    pub sides: [CornerSide; 2],
    pub branch: i32,
}

/// A corner rounded by a tangent arc of `radius`, in millimetres. It applies wherever a hard
/// output has that corner and does nothing elsewhere.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CornerBlend {
    pub id: String,
    pub corner: CornerKey,
    pub radius: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub format: String,
    pub version: u32,
    pub name: String,
    pub document: Document,
    pub operations: Vec<Operation>,
    pub output_id: Option<String>,
    pub constraints: Vec<Constraint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tape: Option<AuthoringTape>,
    /// Corner blends, in the order they claim room on an edge. Version 3 permits them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blends: Vec<CornerBlend>,
    /// The edge offsets of version 4, since retired: a sketch
    /// saved with them still loads, and they are dropped, never applied or written again.
    #[serde(default, rename = "offsets", skip_serializing)]
    pub retired_offsets: Option<serde::de::IgnoredAny>,
}
impl Model {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            format: "easel.model".into(),
            version: 1,
            name: "Sketch".into(),
            document: Document::new(id),
            operations: vec![],
            output_id: None,
            constraints: vec![],
            tape: None,
            blends: vec![],
            retired_offsets: None,
        }
    }
    pub fn id(&self) -> &str {
        &self.document.id
    }
    pub fn revision(&self) -> u64 {
        self.document.revision
    }
    pub fn operation(&self, id: &str) -> Option<&Operation> {
        self.operations.iter().find(|op| op.id == id)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workspace {
    pub format: String,
    pub version: u32,
    pub active_sketch_id: Option<String>,
    pub sketches: Vec<Model>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collection {
    pub format: String,
    pub version: u32,
    pub units: String,
    pub active_sketch_id: Option<String>,
    pub sketches: Vec<Document>,
}
impl Default for Workspace {
    fn default() -> Self {
        Self {
            format: "easel.workspace".into(),
            version: 1,
            active_sketch_id: None,
            sketches: vec![],
        }
    }
}
impl Workspace {
    pub fn sketch(&self, id: Option<&str>) -> Option<&Model> {
        let key = id.or(self.active_sketch_id.as_deref())?;
        self.sketches.iter().find(|m| m.id() == key)
    }
    pub fn with_sketch(&self, model: Model, activate: bool) -> Self {
        let mut next = self.clone();
        let id = model.id().to_string();
        if let Some(slot) = next.sketches.iter_mut().find(|m| m.id() == id) {
            *slot = model;
        } else {
            next.sketches.push(model);
        }
        if activate {
            next.active_sketch_id = Some(id);
        }
        next
    }
}
