use super::*;
use serde::{Deserialize, Serialize};
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PathFamily {
    Tube,
    Outline,
    Lathe,
    Rail,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum PathQuery {
    MaxRadiusFactor,
    SelfBlendReach {
        radius: f64,
    },
    OutlineSpline,
    LatheSpline {
        rounding: f64,
    },
    RailSpline {
        twists: [f64; 2],
        section: SectionSpec,
    },
    RailReach {
        #[serde(default)]
        twists: [f64; 2],
        #[serde(default)]
        keep_height: bool,
    },
    RailBounds {
        radius: f64,
        #[serde(default)]
        twists: [f64; 2],
        #[serde(default)]
        keep_height: bool,
    },
    Bounds,
    TubeBounds {
        radius: f64,
    },
    OutlineBounds {
        depth: f64,
    },
    LatheBounds,
    SamplePath {
        per_segment: usize,
    },
    SampleOutline {
        per_segment: usize,
    },
    ProfileLoop {
        per_segment: usize,
    },
    TurnSteps {
        per_segment: usize,
        budget: usize,
    },
    SplitSpan {
        span: usize,
        t: f64,
    },
    PointHandles {
        index: usize,
    },
    FreeHandles {
        index: usize,
    },
    SpanMidpoint {
        span: usize,
    },
    EndDirection {
        end: usize,
    },
    BuiltRadii {
        radius: f64,
        per_segment: usize,
    },
    TubeMesh {
        radius: f64,
        sides: usize,
        per_segment: usize,
        cap_rings: usize,
        #[serde(default)]
        radii: Option<Vec<Vec<f64>>>,
    },
    OutlineMesh {
        depth: f64,
        per_segment: usize,
    },
    LatheMesh {
        angle: f64,
        around: usize,
        per_segment: usize,
    },
    SegTwists {
        twists: [f64; 2],
    },
    RailMesh {
        radius: f64,
        twists: [f64; 2],
        section: SectionSpec,
        per_piece: usize,
        #[serde(default)]
        rounding: f64,
        #[serde(default)]
        profile: u32,
        #[serde(default)]
        smooth: f64,
    },
    LobeAxes {
        twists: [f64; 2],
        section: SectionSpec,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum SourceQuery {
    MixField {
        primitive_kind: String,
        matrix: Matrix4,
        half_extents: Vec3,
        rounding: f64,
        shape_param: f64,
        #[serde(default = "default_major")]
        major_radius: f64,
        #[serde(default = "default_minor")]
        minor_radius: f64,
    },
    LineJoints {
        line: Vec<Vec2>,
        #[serde(default)]
        widget: Vec<f64>,
    },
    RailJoints {
        joints: Vec<u8>,
        #[serde(default = "default_true")]
        smooth_arcs: bool,
    },
    LatheDefaultBore {
        radii: Vec<f64>,
    },
    LatheOpenBore {
        radii: Vec<f64>,
    },
    LatheOpeningSpan {
        radii: Vec<f64>,
    },
    LatheSideRoundingState {
        angle: f64,
    },
    LatheOpenAtAxis {
        segments: Vec<Segment2>,
        cyclic: bool,
    },
    LatheKeyLoop {
        source: LatheSource,
        vertices: Vec<Vec2>,
        radii: Vec<f64>,
        #[serde(default)]
        profiles: Vec<u32>,
    },
    LatheRingOffset {
        major_radius: f64,
        vertices: Vec<Vec2>,
    },
    LatheSectionProfile {
        source: LatheSource,
        section: SectionSpec,
        radius: f64,
        major_radius: f64,
        side: f64,
        profile: u32,
        smooth: f64,
        #[serde(default)]
        height: f64,
    },
    GridAssetMetadata {
        hash: u64,
        dims: [u32; 3],
        origin: Vec3,
        spacing: f64,
        bbox_center: Vec3,
        half_extents: Vec3,
        #[serde(default)]
        placement: Vec3,
    },
    ReadSection {
        section: SectionSpec,
        radius: f64,
        rounding: f64,
        profile: u32,
        smooth: f64,
    },
    SectionRadius {
        section: SectionSpec,
        radius: f64,
    },
    SectionUnitJointData {
        section: SectionSpec,
    },
    SectionWireHalfExtents {
        section: SectionSpec,
        half_extents: Vec3,
    },
    RadiusOf {
        half_extents: Vec3,
    },
    HalfDepthOf {
        half_extents: Vec3,
    },
    ConvertCurvePoints {
        shape: CurveBody,
        segments: Vec<[Vec<f64>; 4]>,
        #[serde(default)]
        radii: Option<Vec<[f64; 2]>>,
        #[serde(default)]
        cyclic: bool,
    },
    CurveJoints {
        segments: Vec<Segment3>,
        #[serde(default)]
        radii: Option<Vec<[f64; 2]>>,
        #[serde(default)]
        cyclic: bool,
    },
    CurveSize {
        segments: Vec<[Vec<f64>; 4]>,
    },
    IsStraight {
        segment: [Vec<f64>; 4],
    },
    IsEdge {
        segment: [Vec<f64>; 4],
    },
    TubeSelfBlend {
        segments: Vec<Segment3>,
        radii: Vec<[f64; 2]>,
        cyclic: bool,
        radius: f64,
    },
    RegularPolygon {
        sides: i64,
        radius: f64,
    },
    NgonOutwardNormal {
        vertices: Vec<Vec2>,
        index: usize,
        #[serde(default)]
        orientation: Option<f64>,
    },
    NgonOutwardNormals {
        vertices: Vec<Vec2>,
        #[serde(default)]
        indices: Option<Vec<usize>>,
        #[serde(default)]
        orientation: Option<f64>,
    },
    NgonMaxRounding {
        vertices: Vec<Vec2>,
        index: usize,
    },
    NgonMaxRoundings {
        vertices: Vec<Vec2>,
        #[serde(default)]
        indices: Option<Vec<usize>>,
    },
    RoundedNgon {
        vertices: Vec<Vec2>,
        radii: Vec<f64>,
        #[serde(default)]
        profiles: Vec<u32>,
        #[serde(default = "default_arc_step")]
        segment_angle: f64,
    },
    PrismSideOutline {
        vertices: Vec<Vec2>,
        radii: Vec<f64>,
        #[serde(default)]
        profiles: Vec<u32>,
        #[serde(default)]
        cap_rounding: f64,
    },
    RoundedPolyline {
        points: Vec<Vec3>,
        roundings: Vec<f64>,
        max_nodes: usize,
        arc_step: f64,
    },
    OffAxis {
        point: Vec3,
    },
    HeldKinds {
        kinds: Vec<u8>,
        rule: Option<u8>,
    },
    SmoothPoints {
        path: PathSpec,
    },
    WorstSegments {
        kinds: Vec<u8>,
        smooths: usize,
    },
    LeavingFreeFits {
        kinds: Vec<u8>,
        smooths: usize,
        max_segments: usize,
    },
    SmoothFits {
        kinds: Vec<u8>,
        smooths: usize,
        max_segments: usize,
    },
    ProfileFits {
        path: PathSpec,
        choices: Vec<(usize, u32)>,
        max_segments: usize,
    },
    PlaneFrame {
        points: Vec<Vec3>,
    },
    PlaneDeviation {
        points: Vec<Vec3>,
        origin: Vec3,
        normal: Vec3,
    },
    PlaneFrameToFlat {
        frame: Option<[Vec3; 4]>,
        #[serde(default)]
        revolve: bool,
    },
    PlaneFrameFromFlat {
        matrix: Option<Matrix4>,
        #[serde(default)]
        revolve: bool,
    },
    BezierPoint {
        segment: [Vec<f64>; 4],
        t: f64,
    },
    BezierTangent {
        segment: [Vec<f64>; 4],
        t: f64,
    },
    SplitSegment {
        segment: Segment3,
        t: f64,
    },
    SegmentTurn {
        segment: Segment3,
    },
    SegmentLength {
        segment: Segment3,
    },
    CurveBounds {
        segments: Vec<[Vec<f64>; 4]>,
        #[serde(default)]
        storage_f32: bool,
    },
    SignedArea {
        points: Vec<Vec2>,
    },
    FilletCorner {
        previous: Vec3,
        corner: Vec3,
        next: Vec3,
        radius: f64,
    },
    FilletSegments {
        arc: Fillet,
    },
    Profiled {
        arc: Fillet,
        corner: Vec3,
        profile: u32,
        #[serde(default)]
        smooth: f64,
    },
    CustomProfileMin {
        x: f64,
        y: f64,
        radius: f64,
        profile: u32,
        #[serde(default)]
        smooth: f64,
    },
    CustomProfileKnots {
        radius: f64,
        profile: u32,
        #[serde(default)]
        smooth: f64,
    },
    CustomProfilePieces {
        profile: u32,
    },
    NormalizePath {
        path: PathSpec,
        family: PathFamily,
        #[serde(default)]
        legacy_hollow: Option<bool>,
    },
    RadiusTangents {
        radii: Vec<[f64; 2]>,
        cyclic: bool,
    },
    HermiteRadius {
        start: f64,
        end: f64,
        tangent_start: f64,
        tangent_end: f64,
        t: f64,
    },
    SectionPlain {
        section: SectionSpec,
    },
    SectionJoints {
        section: SectionSpec,
    },
    SectionPolygon {
        section: SectionSpec,
        radius: f64,
        side: f64,
        profile: u32,
        smooth: f64,
    },
    SectionOutline {
        section: SectionSpec,
        #[serde(default)]
        rounding: f64,
        #[serde(default)]
        profile: u32,
        #[serde(default)]
        smooth: f64,
    },
    RectangleOutline {
        aspect: f64,
    },
    RectangleSize {
        radius: f64,
        aspect: f64,
    },
    RectangleOfSize {
        width: f64,
        height: f64,
        keep: String,
    },
    RectangleSet {
        radius: f64,
        aspect: f64,
        side: String,
        value: f64,
        #[serde(default)]
        minimum_radius: f64,
    },
    CrossOutline {
        span: f64,
        arm_width: f64,
    },
    PointsSection {
        points: Vec<Vec2>,
    },
    Turned {
        profile: TurnedSpec,
    },
    HelixPath {
        radius: f64,
        pitch: f64,
        turns: f64,
        centered: bool,
        tolerance: f64,
        max_segments: usize,
    },
    ScrewDimensions {
        core_radius: f64,
        thread_depth: f64,
        pitch: f64,
        length: f64,
        bevel: f64,
        thread_profile: ThreadProfile,
        left_handed: bool,
        centered: bool,
        #[serde(default)]
        datum: Vec3,
    },
    ScrewEnvelope {
        crest: f64,
        half_length: f64,
        bevel: f64,
    },
    EllipsoidScale {
        half_extents: Vec3,
    },
    MeshDimensions {
        source_center: Vec3,
        source_half: Vec3,
        scale: Vec3,
        offset: Vec3,
    },
    ExtractCurve {
        splines: Vec<ExtractedSpline>,
        #[serde(default)]
        three_dimensional: bool,
        #[serde(default)]
        profile_xz: bool,
        #[serde(default)]
        plane: Option<Matrix4>,
        #[serde(default)]
        projection: Option<[Vec3; 3]>,
    },
    NurbsKnots {
        count: usize,
        order: usize,
        cyclic: bool,
        endpoint: bool,
        bezier: bool,
    },
    NurbsSample {
        spline: ExtractedSpline,
    },
    CloseChain {
        segments: Vec<Segment2>,
        cyclic: bool,
    },
    RevolveMesh {
        points: Vec<Vec2>,
        angle: f64,
        around: usize,
    },
}
pub fn default_arc_step() -> f64 {
    std::f64::consts::PI / 12.0
}
