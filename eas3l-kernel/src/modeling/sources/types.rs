//! Plain, language-independent inputs to native source construction.
use super::super::{identity_matrix, AnalyticKind, InfillMode, InfillPattern, Matrix4};
use serde::{Deserialize, Serialize};

pub type Vec2 = [f64; 2];
pub type Vec3 = [f64; 3];
pub type Segment3 = [Vec3; 4];
pub type Segment2 = [Vec2; 4];
pub fn one() -> f64 {
    1.0
}
pub fn full_turn() -> f64 {
    std::f64::consts::TAU
}
pub fn default_radius() -> f64 {
    0.2
}
pub fn default_major() -> f64 {
    0.7
}
pub fn default_inner() -> f64 {
    0.5
}
pub fn default_sides() -> u32 {
    5
}
pub fn default_true() -> bool {
    true
}
pub fn default_tolerance() -> f64 {
    0.001
}
pub fn default_minor() -> f64 {
    0.3
}
pub fn default_segments() -> usize {
    256
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathSpec {
    pub points: Vec<Vec3>,
    #[serde(default)]
    pub radii: Vec<f64>,
    #[serde(default)]
    pub kinds: Vec<u8>,
    #[serde(default)]
    pub roundings: Vec<f64>,
    #[serde(default)]
    pub cyclic: bool,
    #[serde(default)]
    pub handles: Option<[Vec<Vec3>; 2]>,
    #[serde(default)]
    pub profiles: Vec<u32>,
    #[serde(default)]
    pub smooths: Vec<f64>,
    #[serde(default = "default_true")]
    pub profiles_enabled: bool,
    #[serde(default = "default_true")]
    pub smooths_enabled: bool,
    #[serde(default)]
    pub twists: Vec<f64>,
    #[serde(default)]
    pub point_ids: Vec<String>,
}
impl Default for PathSpec {
    fn default() -> Self {
        Self {
            points: vec![],
            radii: vec![],
            kinds: vec![],
            roundings: vec![],
            cyclic: false,
            handles: None,
            profiles: vec![],
            smooths: vec![],
            profiles_enabled: true,
            smooths_enabled: true,
            twists: vec![],
            point_ids: vec![],
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SectionKind {
    Raw,
    Star,
    Polygon,
    Gear,
    Flower,
    Ratchet,
    #[default]
    Custom,
    Rectangle,
    Points,
    Cross,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionSpec {
    #[serde(default)]
    pub kind: SectionKind,
    #[serde(default)]
    pub line: Vec<Vec2>,
    /// Raw CurveProfile widget records (x,y,handle-in-kind,handle-out-kind).
    #[serde(default)]
    pub widget: Vec<[f64; 4]>,
    #[serde(default = "default_sides")]
    pub sides: u32,
    #[serde(default = "default_inner")]
    pub inner: f64,
    #[serde(default = "default_true")]
    pub mirror: bool,
    #[serde(default = "one")]
    pub aspect: f64,
    #[serde(default)]
    pub points: Vec<Vec2>,
    /// Optional explicit already-extracted joint kinds (0 corner,1 smooth,2 none).
    #[serde(default)]
    pub joints: Vec<u8>,
    /// A point's scale moves the width alone, the height stays (a Line's
    /// rectangle: `eas3l_compile::curve::RailSection::keep_height`). Honoured
    /// for a Rectangle and a resolved (Raw) section only.
    #[serde(default)]
    pub keep_height: bool,
}
impl Default for SectionSpec {
    fn default() -> Self {
        Self {
            kind: SectionKind::Custom,
            line: vec![],
            widget: vec![],
            sides: 5,
            inner: 0.5,
            mirror: true,
            aspect: 1.0,
            points: vec![],
            joints: vec![],
            keep_height: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceControls {
    #[serde(default)]
    pub rounding: f64,
    #[serde(default)]
    pub profile: f64,
    #[serde(default)]
    pub chamfer_smooth: f64,
    #[serde(default)]
    pub bevel: f64,
    #[serde(default)]
    pub bevel_profile: f64,
    #[serde(default)]
    pub bevel_chamfer_smooth: f64,
    #[serde(default)]
    pub taper: f64,
    /// A supplied Draft angle selects Draft; otherwise taper is Scale.
    #[serde(default)]
    pub draft_angle: Option<f64>,
    #[serde(default)]
    pub profile_rounding: f64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LatheSource {
    #[default]
    Points,
    Ring,
    Ball,
}
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ThreadProfile {
    #[default]
    Triangle,
    Trapezoid,
    Round,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum TurnedSpec {
    Ring {
        outer_radius: f64,
        wall_thickness: f64,
        height: f64,
    },
    Countersink {
        head_radius: f64,
        hole_radius: f64,
        depth: f64,
        included_angle: f64,
        #[serde(default)]
        clearance: f64,
    },
    Counterbore {
        head_radius: f64,
        hole_radius: f64,
        depth: f64,
        head_depth: f64,
        #[serde(default)]
        clearance: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ExtractedSpline {
    Bezier {
        points: Vec<Vec3>,
        handles_in: Vec<Vec3>,
        handles_out: Vec<Vec3>,
        #[serde(default)]
        radii: Vec<f64>,
        #[serde(default)]
        cyclic: bool,
    },
    /// NURBS intentionally retains the current control-polygon contract.
    Poly {
        points: Vec<Vec3>,
        #[serde(default)]
        radii: Vec<f64>,
        #[serde(default)]
        cyclic: bool,
    },
    Nurbs {
        points: Vec<Vec3>,
        #[serde(default)]
        radii: Vec<f64>,
        #[serde(default)]
        weights: Vec<f64>,
        #[serde(default)]
        cyclic: bool,
        #[serde(default = "default_order")]
        order: usize,
        #[serde(default)]
        endpoint: bool,
        #[serde(default)]
        bezier: bool,
        #[serde(default = "default_resolution")]
        resolution: usize,
    },
}
pub fn default_order() -> usize {
    4
}
pub fn default_resolution() -> usize {
    12
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CurveBody {
    Outline,
    Tube,
    Lathe,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum SourceInput {
    /// Complete selected planar field, lifted once before ordinary 3D operations.
    Profile {
        program: eas3l_model::profile::ProfileProgramV1,
        units_to_model: f64,
        lift: eas3l_model::profile::ProfileLift,
    },
    Analytic {
        primitive_kind: AnalyticKind,
        half_extents: Vec3,
        #[serde(default)]
        shape_param: f64,
    },
    Ellipsoid {
        half_extents: Vec3,
    },
    Torus {
        major_radius: f64,
        minor_radius: f64,
    },
    Tube {
        path: PathSpec,
        radius: f64,
    },
    Outline {
        path: PathSpec,
        depth: f64,
    },
    Lathe {
        #[serde(default)]
        path: PathSpec,
        #[serde(default)]
        source: LatheSource,
        #[serde(default)]
        section: SectionSpec,
        #[serde(default = "default_radius")]
        radius: f64,
        #[serde(default = "default_major")]
        major_radius: f64,
        #[serde(default = "full_turn")]
        angle: f64,
        #[serde(default)]
        legacy_hollow: Option<bool>,
    },
    Rail {
        path: PathSpec,
        section: SectionSpec,
        radius: f64,
        #[serde(default)]
        twists: [f64; 2],
    },
    Section {
        section: SectionSpec,
        half_extents: Vec3,
    },
    Turned {
        profile: TurnedSpec,
        #[serde(default = "full_turn")]
        angle: f64,
    },
    Spring {
        radius: f64,
        pitch: f64,
        turns: f64,
        wire_radius: f64,
        #[serde(default)]
        left_handed: bool,
        #[serde(default = "default_true")]
        centered: bool,
        #[serde(default = "default_tolerance")]
        tolerance: f64,
        #[serde(default = "default_segments")]
        max_segments: usize,
    },
    Screw {
        core_radius: f64,
        thread_depth: f64,
        pitch: f64,
        length: f64,
        #[serde(default)]
        bevel: f64,
        #[serde(default)]
        thread_profile: ThreadProfile,
        #[serde(default)]
        left_handed: bool,
        #[serde(default = "default_true")]
        centered: bool,
    },
    Ngon {
        points: Vec<Vec2>,
        #[serde(default)]
        radii: Vec<f64>,
        #[serde(default)]
        profiles: Vec<u32>,
        #[serde(default)]
        smooths: Vec<f64>,
        half_depth: f64,
    },
    Curve {
        splines: Vec<ExtractedSpline>,
        body: CurveBody,
        #[serde(default = "one")]
        depth: f64,
        #[serde(default = "default_radius")]
        radius: f64,
        #[serde(default = "full_turn")]
        angle: f64,
    },
    Text {
        contours: Vec<TextContour>,
        half_depth: f64,
    },
    /// Forward extrusion with an explicit host bounds policy. Resolution
    /// refuses a policy that cannot contain the complete fitted profile.
    TextFromPlane {
        contours: Vec<TextContour>,
        depth: f64,
        bounds_policy: TextBoundsPolicy,
    },
    Mesh {
        asset_id: String,
        #[serde(default = "unit_scale")]
        scale: Vec3,
        #[serde(default)]
        offset: Vec3,
    },
    Infill {
        half_extents: Vec3,
        #[serde(default)]
        pattern: InfillPattern,
        #[serde(default)]
        mode: InfillMode,
        cell_size: Vec3,
        wall: f64,
        #[serde(default)]
        shell: f64,
        #[serde(default)]
        offset: f64,
        #[serde(default = "identity_matrix")]
        frame: Matrix4,
        #[serde(default)]
        rotation: Vec3,
        #[serde(default)]
        phase: Vec3,
        #[serde(default)]
        origin: Vec3,
        #[serde(default)]
        use_shell: bool,
        #[serde(default)]
        include_shell: bool,
    },
}
pub fn unit_scale() -> Vec3 {
    [1.0; 3]
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextContour {
    pub segments: Vec<Segment2>,
    #[serde(default = "default_true")]
    pub is_cyclic: bool,
}

/// Explicit source-construction policy. Defaults contain no editor-unit floor
/// or padding. storage_f32 selects stored input/extrema/final-bounds arithmetic.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextBoundsPolicy {
    #[serde(default)]
    pub storage_f32: bool,
    #[serde(default)]
    pub absolute_padding: f64,
    #[serde(default)]
    pub relative_padding: f64,
    #[serde(default)]
    pub minimum_depth: f64,
    #[serde(default)]
    pub minimum_half_extent: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    #[serde(default = "identity_matrix")]
    pub matrix: Matrix4,
    #[serde(default)]
    pub bbox_center: Vec3,
    #[serde(default)]
    pub datum: Vec3,
    #[serde(default)]
    pub place: Vec3,
    #[serde(default)]
    pub controls: SourceControls,
    /// Host-selected storage boundary for newly generated editable points.
    /// Supplied points are already stored values and are never requantized.
    #[serde(default)]
    pub generated_storage: GeneratedStorage,
    /// Editor metadata only. An empty source may retain this box in its legacy
    /// authoring view; it never creates physical support or changes field rows.
    #[serde(default)]
    pub authoring_bounds: Option<SourceBounds>,
    pub input: SourceInput,
}
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GeneratedStorage {
    #[default]
    F64,
    BlenderF32,
}
impl SourceSpec {
    pub fn new(input: SourceInput) -> Self {
        Self {
            matrix: identity_matrix(),
            bbox_center: [0.0; 3],
            datum: [0.0; 3],
            place: [0.0; 3],
            controls: SourceControls::default(),
            generated_storage: GeneratedStorage::F64,
            authoring_bounds: None,
            input,
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceBounds {
    pub center: Vec3,
    pub half_extents: Vec3,
}
