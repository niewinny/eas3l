use crate::modeling::{identity_matrix, Matrix4};
use serde::{Deserialize, Serialize};

pub type Vec3 = [f64; 3];
fn yes() -> bool {
    true
}
fn zero() -> Vec3 {
    [0.0; 3]
}
fn one() -> Vec3 {
    [1.0; 3]
}
fn z() -> Vec3 {
    [0.0, 0.0, 1.0]
}
fn relative() -> Vec3 {
    [1.0, 0.0, 0.0]
}
fn half() -> Vec3 {
    [0.5; 3]
}
fn two() -> i32 {
    2
}
fn radius() -> f64 {
    1.0
}
fn wall() -> f64 {
    0.05
}
fn line() -> String {
    "LINE".into()
}
fn axis_z() -> String {
    "Z".into()
}
fn object() -> String {
    "OBJECT".into()
}
fn plane() -> String {
    "PLANE".into()
}
fn union() -> String {
    "UNION".into()
}
fn gyroid() -> String {
    "GYROID".into()
}
fn sheet() -> String {
    "SHEET".into()
}
fn bspline() -> String {
    "BSPLINE".into()
}
fn emboss() -> String {
    "EMBOSS".into()
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PreparationPolicy {
    pub smooth_blend_floor: f64,
    pub primitive_round_limit: f64,
}
impl Default for PreparationPolicy {
    fn default() -> Self {
        Self {
            smooth_blend_floor: 0.0,
            primitive_round_limit: 0.995,
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothDeclaration {
    pub radius: f64,
    #[serde(default)]
    pub profile: f64,
    #[serde(default)]
    pub chamfer: f64,
    #[serde(default)]
    pub override_all: bool,
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothContext {
    pub blend: f64,
    pub profile: f64,
    pub chamfer: f64,
    pub override_all: bool,
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize)]
pub struct SmoothVisit {
    pub first_visit: bool,
    pub context: Option<SmoothContext>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeInput {
    #[serde(default)]
    pub radius: f64,
    #[serde(default)]
    pub profile: f64,
    #[serde(default)]
    pub smooth: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinSource {
    #[serde(default)]
    pub operation: Option<String>,
    #[serde(default)]
    pub use_smooth: bool,
    #[serde(default)]
    pub blend_radius: f64,
    #[serde(default)]
    pub blend_profile: f64,
    #[serde(default)]
    pub blend_smooth: f64,
    #[serde(default = "yes")]
    pub floor_authored: bool,
}
impl Default for JoinSource {
    fn default() -> Self {
        Self {
            operation: None,
            use_smooth: false,
            blend_radius: 0.0,
            blend_profile: 0.0,
            blend_smooth: 0.0,
            floor_authored: true,
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize)]
pub struct JoinParams {
    pub operation: i32,
    pub blend: f64,
    pub blend_profile: f64,
    pub blend_smooth: f64,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PrimitiveOverrides {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rounding: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chamfer_smooth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bevel: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bevel_profile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bevel_chamfer_smooth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_rounding: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepPoint {
    pub co: Vec3,
    #[serde(default)]
    pub rounding: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FencePlane {
    pub location: Vec3,
    pub normal: Vec3,
    #[serde(default = "union")]
    pub fold: String,
    #[serde(default)]
    pub blend_radius: f64,
    #[serde(default)]
    pub blend_profile: f64,
    #[serde(default)]
    pub blend_smooth: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ScopeSpec {
    Mirror {
        axes: [bool; 3],
        #[serde(default)]
        flipped: [bool; 3],
        #[serde(default)]
        blend_radius: f64,
    },
    Bisect {
        #[serde(default = "object")]
        source: String,
        #[serde(default = "plane")]
        bisect_kind: String,
        #[serde(default = "zero")]
        location: Vec3,
        #[serde(default = "z")]
        normal: Vec3,
        #[serde(default)]
        flip: bool,
        #[serde(default)]
        planes: Vec<FencePlane>,
        #[serde(default)]
        join: JoinSource,
    },
    Array {
        #[serde(default = "line")]
        array_type: String,
        #[serde(default = "two")]
        count: i32,
        #[serde(default = "axis_z")]
        axis: String,
        #[serde(default = "yes")]
        use_relative: bool,
        #[serde(default = "relative")]
        relative_offset: Vec3,
        #[serde(default = "zero")]
        offset: Vec3,
        #[serde(default = "radius")]
        radius: f64,
        #[serde(default)]
        smooth: f64,
    },
    /// Complete-field source descriptor, prepared independently of the legacy
    /// `Array` fold. LINE/CIRCLE, X/Y/Z and a positive count are strict.
    /// The optional pivot supplies the Circle frame and either mode's origin;
    /// relative Line spacing uses the owner's world matrix and source halfs.
    /// Circle axes are N, projected unit U, N x U: shear along N is removed
    /// from U rather than retained as a nonorthogonal rotation basis.
    FieldArray {
        #[serde(default = "line")]
        array_type: String,
        #[serde(default = "two")]
        count: i32,
        #[serde(default = "axis_z")]
        axis: String,
        #[serde(default = "yes")]
        use_relative: bool,
        #[serde(default = "relative")]
        relative_offset: Vec3,
        #[serde(default = "zero")]
        offset: Vec3,
        #[serde(default = "radius")]
        radius: f64,
        #[serde(default)]
        smooth: f64,
    },
    Deform {
        deform_type: String,
        axis: String,
        strength: f64,
        #[serde(default)]
        direction: f64,
        #[serde(default)]
        center: f64,
        #[serde(default)]
        use_limits: bool,
        #[serde(default)]
        limits: Option<[f64; 2]>,
    },
    Sweep {
        points: Vec<SweepPoint>,
    },
    Lattice {
        resolution: [i32; 3],
        center: Vec3,
        size: Vec3,
        #[serde(default = "bspline")]
        interpolation: String,
        offsets: Vec<Vec3>,
    },
    Infill {
        #[serde(default = "gyroid")]
        pattern: String,
        #[serde(default = "sheet")]
        mode: String,
        #[serde(default = "half")]
        cell_size: Vec3,
        #[serde(default = "zero")]
        rotation: Vec3,
        #[serde(default = "zero")]
        phase: Vec3,
        #[serde(default = "zero")]
        origin: Vec3,
        #[serde(default = "wall")]
        wall: f64,
        #[serde(default)]
        shell: f64,
        #[serde(default)]
        use_shell: bool,
        #[serde(default = "yes")]
        include_shell: bool,
        #[serde(default)]
        offset: f64,
    },
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeInput {
    #[serde(default = "identity_matrix")]
    pub world: Matrix4,
    #[serde(default)]
    pub pivot: Option<Matrix4>,
    #[serde(default = "one")]
    pub half_extents: Vec3,
    #[serde(default)]
    pub bbox_center: Option<Vec3>,
    pub spec: ScopeSpec,
}

/// Numeric source payload, preserving legacy f64 results and optional keys.
/// It crosses the existing f32 packing boundary only through `to_slot`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyScope {
    pub origin: Vec3,
    pub axis_x: Vec3,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub flags: i32,
    pub flip_flags: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad5: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_array: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_circle_array: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array_smooth: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_deform: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deform_type: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PreparedScope {
    pub modifier_type: i32,
    pub target_idx: i32,
    pub blend: f64,
    pub blend_profile: f64,
    pub blend_smooth: f64,
    pub entry: Option<LegacyScope>,
    pub fence: Vec<LegacyScope>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ModifierInput {
    Boolean {
        join: JoinSource,
        #[serde(default = "radius")]
        material_blend: f64,
    },
    Carve {
        join: JoinSource,
        #[serde(default)]
        offset: f64,
    },
    Solidify {
        thickness: f64,
    },
    Displace {
        strength: f64,
        #[serde(default = "emboss")]
        mode: String,
        outer: EdgeInput,
        inner: EdgeInput,
        #[serde(default)]
        color_edge: bool,
    },
    Scope {
        input: Box<ScopeInput>,
    },
}
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct LegacyModifier {
    pub modifier_type: i32,
    pub source_idx: i32,
    pub target_idx: i32,
    pub operation: i32,
    pub blend: f64,
    pub blend_profile: f64,
    pub blend_smooth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub material_blend: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emboss_radius: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emboss_inner_radius: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emboss_inner_profile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emboss_inner_smooth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirror_entry: Option<LegacyScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub array_entry: Option<LegacyScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deform_entry: Option<LegacyScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bisect_entry: Option<LegacyScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub infill_entry: Option<LegacyScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bisect_fence: Option<Vec<LegacyScope>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum PreparationRequest {
    ResolveSmooth {
        declarations: Vec<SmoothDeclaration>,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    SmoothBlend {
        use_smooth: bool,
        radius: f64,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    SmoothTakes {
        context: Option<SmoothContext>,
        authored: f64,
        #[serde(default)]
        value: Option<f64>,
    },
    PrimitiveSmooth {
        context: Option<SmoothContext>,
        primitive_type: String,
        rounding: f64,
        bevel: f64,
        half_extents: Vec3,
        min_scale: f64,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    Join {
        context: Option<SmoothContext>,
        operation: Option<String>,
        use_smooth: bool,
        blend_radius: f64,
        blend_profile: f64,
        blend_smooth: f64,
        #[serde(default = "yes")]
        floor_authored: bool,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    Displace {
        context: Option<SmoothContext>,
        strength: f64,
        mode: String,
        outer: EdgeInput,
        inner: EdgeInput,
        color_edge: bool,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    FieldScale {
        matrix: Matrix4,
    },
    EulerRotation {
        angles: Vec3,
    },
    ScaleMoved {
        recorded_scale: f64,
        diagonal: Option<Vec3>,
        matrix: Matrix4,
    },
    Scope {
        input: Box<ScopeInput>,
        #[serde(default)]
        context: Option<SmoothContext>,
        #[serde(default)]
        policy: PreparationPolicy,
    },
    Modifier {
        source_idx: i32,
        target_idx: i32,
        #[serde(default)]
        context: Option<SmoothContext>,
        #[serde(default)]
        policy: PreparationPolicy,
        input: ModifierInput,
    },
}
#[derive(Clone, Debug, Serialize)]
pub struct EulerRotation {
    pub rows: [Vec3; 3],
}
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum PreparationReply {
    Scalar(f64),
    Bool(bool),
    Context(Option<SmoothContext>),
    Primitive(Option<PrimitiveOverrides>),
    Join(JoinParams),
    Modifier(Option<Box<LegacyModifier>>),
    Scope(Option<PreparedScope>),
    EulerRotation(EulerRotation),
}
