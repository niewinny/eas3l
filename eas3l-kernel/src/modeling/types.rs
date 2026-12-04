use serde::{Deserialize, Serialize};

pub type Matrix4 = [f64; 16];
pub fn identity_matrix() -> Matrix4 {
    eas3l_compile::frame::IDENTITY_MATRIX_F64
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeDescription {
    pub version: u32,
    pub output_id: String,
    pub nodes: Vec<Node>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: String,
    pub op: Operation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
// Authoring descriptors are validated and resolved once. Evaluation owns the
// compact compiled program and immutable source handles, not this DTO enum.
#[allow(clippy::large_enum_variant)]
pub enum Operation {
    Source {
        source: super::sources::SourceSpec,
    },
    Primitive {
        primitive: PrimitiveSpec,
    },
    Boolean {
        left: String,
        right: String,
        operation: BooleanKind,
        #[serde(default)]
        blend: f64,
        #[serde(default)]
        profile: f64,
        #[serde(default)]
        smooth: f64,
    },
    Modifier {
        child: String,
        modifier: ModifierSpec,
    },
    Transform {
        child: String,
        matrix: Matrix4,
    },
}
impl Operation {
    pub(crate) fn inputs(&self) -> Vec<&str> {
        match self {
            Self::Primitive { .. } | Self::Source { .. } => vec![],
            Self::Boolean { left, right, .. } => vec![left, right],
            Self::Modifier { child, .. } | Self::Transform { child, .. } => vec![child],
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AnalyticKind {
    Sphere,
    Box,
    Cylinder,
    Cone,
    Torus,
    Capsule,
    Prism,
    Trapezoid,
    Oblong,
}
impl AnalyticKind {
    pub(crate) fn primitive_id(self) -> u32 {
        use eas3l_schema::primitives::*;
        match self {
            Self::Sphere => PRIM_SPHERE,
            Self::Box => PRIM_BOX,
            Self::Cylinder => PRIM_CYLINDER,
            Self::Cone => PRIM_CONE,
            Self::Torus => PRIM_TORUS,
            Self::Capsule => PRIM_CAPSULE,
            Self::Prism => PRIM_PRISM,
            Self::Trapezoid => PRIM_TRAPEZOID,
            Self::Oblong => PRIM_OBLONG,
        }
    }
}

/// Exactly one dimensional mode is required: half_extents; full size; sphere
/// radius; or cylinder radius plus full height. Other fields retain the current
/// fixed-parameter primitive meanings (including per-kind ignored controls).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveSpec {
    pub kind: AnalyticKind,
    #[serde(default)]
    pub half_extents: Option<[f64; 3]>,
    #[serde(default)]
    pub size: Option<[f64; 3]>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(default = "identity_matrix")]
    pub matrix: Matrix4,
    #[serde(default)]
    pub rounding: f64,
    #[serde(default)]
    pub profile: f64,
    #[serde(default)]
    pub chamfer_smooth: f64,
    #[serde(default)]
    pub shape_param: f64,
    #[serde(default)]
    pub bevel: f64,
    #[serde(default)]
    pub bevel_profile: f64,
    #[serde(default)]
    pub bevel_chamfer_smooth: f64,
    #[serde(default)]
    pub taper: f64,
}
impl PrimitiveSpec {
    pub fn from_half_extents(kind: AnalyticKind, half_extents: [f64; 3]) -> Self {
        Self {
            kind,
            half_extents: Some(half_extents),
            size: None,
            radius: None,
            height: None,
            matrix: identity_matrix(),
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            taper: 0.0,
        }
    }
    pub fn box_size(size: [f64; 3]) -> Self {
        Self {
            half_extents: None,
            size: Some(size),
            ..Self::from_half_extents(AnalyticKind::Box, [1.0; 3])
        }
    }
    pub fn sphere(radius: f64) -> Self {
        Self {
            half_extents: None,
            radius: Some(radius),
            ..Self::from_half_extents(AnalyticKind::Sphere, [1.0; 3])
        }
    }
    pub fn cylinder(radius: f64, height: f64) -> Self {
        Self {
            half_extents: None,
            radius: Some(radius),
            height: Some(height),
            ..Self::from_half_extents(AnalyticKind::Cylinder, [1.0; 3])
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BooleanKind {
    Union,
    Difference,
    Intersection,
    SmoothUnion,
    SmoothDifference,
    SmoothIntersection,
}
impl BooleanKind {
    pub(crate) fn operation_id(self) -> i32 {
        use eas3l_schema::booleans::*;
        (match self {
            Self::Union => BOOL_OP_UNION,
            Self::Difference => BOOL_OP_SUBTRACT,
            Self::Intersection => BOOL_OP_INTERSECT,
            Self::SmoothUnion => BOOL_OP_SMOOTH_UNION,
            Self::SmoothDifference => BOOL_OP_SMOOTH_SUBTRACT,
            Self::SmoothIntersection => BOOL_OP_SMOOTH_INTERSECT,
        }) as i32
    }
    pub(crate) fn smooth(self) -> bool {
        matches!(
            self,
            Self::SmoothUnion | Self::SmoothDifference | Self::SmoothIntersection
        )
    }
}
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
    #[default]
    Z,
}
impl Axis {
    pub(crate) fn index(self) -> i32 {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum InfillPattern {
    #[default]
    Gyroid,
    Diamond,
    SchwarzP,
}
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum InfillMode {
    #[default]
    Sheet,
    Positive,
    Negative,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ModifierSpec {
    Solidify {
        thickness: f64,
    },
    Mirror {
        axes: [bool; 3],
        #[serde(default)]
        flipped: [bool; 3],
        #[serde(default)]
        blend: f64,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
    /// Replay the complete child field at j*offset, including j=0. Spacing is
    /// in the Array parent's graph context. A nonzero blend requests one
    /// symmetric N-way union; complete tape/register budgets are checked at
    /// compilation. Sources and their out-of-band assets are not duplicated.
    Array {
        count: u32,
        offset: [f64; 3],
        #[serde(default)]
        blend: f64,
    },
    Twist {
        strength: f64,
        #[serde(default)]
        axis: Axis,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
    Bend {
        strength: f64,
        #[serde(default)]
        axis: Axis,
        #[serde(default)]
        limits: Option<[f64; 2]>,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
    Taper {
        amount: f64,
        #[serde(default)]
        axis: Axis,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
    Bisect {
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
        #[serde(default)]
        blend: f64,
        #[serde(default)]
        profile: f64,
        #[serde(default)]
        smooth: f64,
    },
    Revolve {
        radius: f64,
        #[serde(default)]
        axis: Axis,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
    Infill {
        #[serde(default)]
        pattern: InfillPattern,
        #[serde(default)]
        mode: InfillMode,
        cell_size: [f64; 3],
        wall: f64,
        #[serde(default)]
        shell: f64,
        #[serde(default)]
        offset: f64,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
    },
}
