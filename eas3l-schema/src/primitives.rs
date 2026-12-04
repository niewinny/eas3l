//! SDF primitive type IDs.
//!
//! Values are stable wire format — used in `PrimEntry.primInfo.x` on
//! the GPU side and in the prim dict's `prim_type` field on the
//! Python side. NEVER renumber; only append new variants.

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PrimitiveType {
    Sphere = 0,
    Box = 1,
    Cylinder = 2,
    Cone = 3,
    Torus = 4,
    Capsule = 5,
    Prism = 6,
    Trapezoid = 7,
    // Bezier-curve primitives: extruded 2D profile, 3D tube along a
    // path, revolved 2D profile. The cross-section/path is sampled from
    // a Blender Curve object into the `curveVerts` SSBO. (The mesh-prim
    // experiment at slots 11/12/13 was reverted; curves are the
    // user-facing system again.)
    Curve = 8,
    CurveTube = 9,
    CurveRevolve = 10,
    // Oblong: a rectangular box whose 4 vertical edges bevel-round
    // seamlessly into a cylinder (square section) / stadium (rectangular)
    // and stop there, with independently rounded top/bottom caps. Shares
    // the trapezoid SDF math with no taper (cap_ratio = 1).
    Oblong = 11,
    // Ngon: a user-editable arbitrary rounded polygon on local XY (Z=0),
    // extruded symmetrically ±half_z. Carries variable-length vertex data
    // (points + per-vertex fillet radius) in the shared curve-verts SSBO and
    // EVALUATES through the CURVE "faces" path (sd_curve_faces / sdCurveFaces),
    // NOT the fixed-arity eval_primitive dispatch. Object-mode gizmo-edited.
    Ngon = 12,
    // Mesh: an arbitrary triangle mesh baked once into a signed-distance
    // grid (eas3l_sdf::mesh_sdf), sampled trilinearly as the prim's SDF.
    // The prim carries only the grid's
    // METADATA (content hash + dims/origin/spacing on `PrimIR.grid`); the
    // f32 payload travels out-of-band (CPU: `from_esdl(mesh_grids=...)`;
    // GPU: the resident grid pool). Evaluates through a dedicated
    // grid-sampling dispatch, NOT eval_primitive. (Unrelated to the old
    // reverted mesh-prim experiment that once held slots 11-13.)
    Mesh = 13,
    // Text: a Blender text (FONT) object's glyph outlines — MANY closed
    // contours (outer shapes + counters/holes) packed one after another in
    // the shared curve-verts SSBO, each as its own CURVE "faces" rounded
    // polygon with a `(n, cx, cy, r)` header (bounding circle for the
    // per-contour cull). EVALUATES through the CURVE faces path
    // (sd_curve_faces / sdCurveFaces), whose walk loops over contours with
    // one shared even-odd parity, so holes render as holes. Extruded
    // symmetrically ±half_z like CURVE.
    Text = 14,
    // CurveRail: a closed cross-section — a lobe pattern round the path,
    // from a star to a gear — swept along a 3D cubic-Bezier path with a
    // scale and a twist per point, mitred at the path's corners and flat at
    // an open path's two ends. Its rows in the shared curve-verts SSBO are
    // its own (`eas3l_compile::curve::rail`: the section's edges, group boxes, eight
    // rows a piece); `sd_curve_rail` / `sdCurveRail` walk them.
    CurveRail = 15,
    /// Analytic threaded part; two parameter rows in the shared data SSBO.
    Screw = 16,
    /// Complete planar field lifted once into a 3D field. Its immutable leaf
    /// table is evaluated by the shared tape's ProfileLeaf/Combine/Lift ops.
    Profile = 17,
}

impl PrimitiveType {
    pub const COUNT: usize = 18;

    pub const ALL: [PrimitiveType; Self::COUNT] = [
        Self::Sphere,
        Self::Box,
        Self::Cylinder,
        Self::Cone,
        Self::Torus,
        Self::Capsule,
        Self::Prism,
        Self::Trapezoid,
        Self::Curve,
        Self::CurveTube,
        Self::CurveRevolve,
        Self::Oblong,
        Self::Ngon,
        Self::Mesh,
        Self::Text,
        Self::CurveRail,
        Self::Screw,
        Self::Profile,
    ];

    /// Stable Python-side enum string. Matches the EnumProperty items in
    /// `properties/primitive_props.py` and the `PRIMITIVE_TYPES` dict in
    /// `engine/_schema.py`. These tokens are stored in `.blend` files,
    /// so they MUST NOT change once shipped.
    #[must_use]
    pub fn py_name(self) -> &'static str {
        match self {
            Self::Sphere => "SPHERE",
            Self::Box => "BOX",
            Self::Cylinder => "CYLINDER",
            Self::Cone => "CONE",
            Self::Torus => "TORUS",
            Self::Capsule => "CAPSULE",
            Self::Prism => "PRISM",
            Self::Trapezoid => "TRAPEZOID",
            Self::Curve => "CURVE",
            Self::CurveTube => "CURVE_TUBE",
            Self::CurveRevolve => "CURVE_REVOLVE",
            Self::Oblong => "OBLONG",
            Self::Ngon => "NGON",
            Self::Mesh => "MESH",
            Self::Text => "TEXT",
            Self::CurveRail => "CURVE_RAIL",
            Self::Screw => "SCREW",
            Self::Profile => "PROFILE",
        }
    }

    /// Shared shader-side identifier (e.g. `PRIM_SPHERE`). Same token
    /// is used by the WGSL preamble and by Python's `PRIMITIVE_TYPES`
    /// map — both ultimately resolve back to the same wire integer.
    #[must_use]
    fn shader_name(self) -> &'static str {
        match self {
            Self::Sphere => "PRIM_SPHERE",
            Self::Box => "PRIM_BOX",
            Self::Cylinder => "PRIM_CYLINDER",
            Self::Cone => "PRIM_CONE",
            Self::Torus => "PRIM_TORUS",
            Self::Capsule => "PRIM_CAPSULE",
            Self::Prism => "PRIM_PRISM",
            Self::Trapezoid => "PRIM_TRAPEZOID",
            Self::Curve => "PRIM_CURVE",
            Self::CurveTube => "PRIM_CURVE_TUBE",
            Self::CurveRevolve => "PRIM_CURVE_REVOLVE",
            Self::Oblong => "PRIM_OBLONG",
            Self::Ngon => "PRIM_NGON",
            Self::Mesh => "PRIM_MESH",
            Self::Text => "PRIM_TEXT",
            Self::CurveRail => "PRIM_CURVE_RAIL",
            Self::Screw => "PRIM_SCREW",
            Self::Profile => "PRIM_PROFILE",
        }
    }

    /// WGSL form: `const PRIM_SPHERE: u32 = 0u;`. Used by the chain
    /// pipeline's WGSL composition (`eas3l_schema::wgsl_preamble`).
    #[must_use]
    pub fn wgsl_define(self) -> String {
        format!("const {}: u32 = {}u;", self.shader_name(), self as u32)
    }
}

impl TryFrom<u32> for PrimitiveType {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            v if v == Self::Sphere as u32 => Ok(Self::Sphere),
            v if v == Self::Box as u32 => Ok(Self::Box),
            v if v == Self::Cylinder as u32 => Ok(Self::Cylinder),
            v if v == Self::Cone as u32 => Ok(Self::Cone),
            v if v == Self::Torus as u32 => Ok(Self::Torus),
            v if v == Self::Capsule as u32 => Ok(Self::Capsule),
            v if v == Self::Prism as u32 => Ok(Self::Prism),
            v if v == Self::Trapezoid as u32 => Ok(Self::Trapezoid),
            v if v == Self::Curve as u32 => Ok(Self::Curve),
            v if v == Self::CurveTube as u32 => Ok(Self::CurveTube),
            v if v == Self::CurveRevolve as u32 => Ok(Self::CurveRevolve),
            v if v == Self::Oblong as u32 => Ok(Self::Oblong),
            v if v == Self::Ngon as u32 => Ok(Self::Ngon),
            v if v == Self::Mesh as u32 => Ok(Self::Mesh),
            v if v == Self::Text as u32 => Ok(Self::Text),
            v if v == Self::CurveRail as u32 => Ok(Self::CurveRail),
            v if v == Self::Screw as u32 => Ok(Self::Screw),
            v if v == Self::Profile as u32 => Ok(Self::Profile),
            _ => Err(()),
        }
    }
}

pub const PRIM_SPHERE: u32 = PrimitiveType::Sphere as u32;
pub const PRIM_BOX: u32 = PrimitiveType::Box as u32;
pub const PRIM_CYLINDER: u32 = PrimitiveType::Cylinder as u32;
pub const PRIM_CONE: u32 = PrimitiveType::Cone as u32;
pub const PRIM_TORUS: u32 = PrimitiveType::Torus as u32;
pub const PRIM_CAPSULE: u32 = PrimitiveType::Capsule as u32;
pub const PRIM_PRISM: u32 = PrimitiveType::Prism as u32;
pub const PRIM_TRAPEZOID: u32 = PrimitiveType::Trapezoid as u32;
pub const PRIM_CURVE: u32 = PrimitiveType::Curve as u32;
pub const PRIM_CURVE_TUBE: u32 = PrimitiveType::CurveTube as u32;
pub const PRIM_CURVE_REVOLVE: u32 = PrimitiveType::CurveRevolve as u32;
pub const PRIM_OBLONG: u32 = PrimitiveType::Oblong as u32;
pub const PRIM_NGON: u32 = PrimitiveType::Ngon as u32;
pub const PRIM_MESH: u32 = PrimitiveType::Mesh as u32;
pub const PRIM_TEXT: u32 = PrimitiveType::Text as u32;
pub const PRIM_CURVE_RAIL: u32 = PrimitiveType::CurveRail as u32;
pub const PRIM_SCREW: u32 = PrimitiveType::Screw as u32;
pub const PRIM_PROFILE: u32 = PrimitiveType::Profile as u32;

/// The Lathe's (curve revolve's) full-turn threshold, in radians: a turn of
/// at least this is a closed revolution with no cut. Deliberately just below
/// TAU — the byte match with the shader literal (`sdCurveRevolve`'s
/// `angle >= 6.2831`) is the contract, so the mesher and the viewport flip to
/// "full" at the same slider value. Every site compares against this value
/// with its own operator and type; WGSL keeps its literal, pinned by
/// `eas3l_wgsl::source`'s threshold test.
///
/// The f32 sites (WGSL, the renderer's gradient rule, the field admission)
/// compare the f32 `shape_param` with this f32; the f64 sites (the CPU
/// evaluator, the outline's rounding rules) compare the widened angle with
/// [`REVOLVE_FULL_TURN_F64`]. Unlike the blend floor they agree on every f32
/// turn: f32(6.2831) rounds UP (`6.283100128173828`), and no f32 lies between
/// the two thresholds (`full_turn_tests`).
#[allow(clippy::approx_constant)]
pub const REVOLVE_FULL_TURN: f32 = 6.2831;

/// [`REVOLVE_FULL_TURN`] for the f64 sites: the f64 literal `6.2831`, not the
/// widened f32 (which is `6.283100128173828`).
#[allow(clippy::approx_constant)]
pub const REVOLVE_FULL_TURN_F64: f64 = 6.2831;

#[cfg(test)]
mod full_turn_tests {
    use super::*;

    #[test]
    #[allow(clippy::approx_constant)]
    fn the_full_turn_constants_are_the_literals_every_site_used() {
        assert_eq!(REVOLVE_FULL_TURN.to_bits(), 6.2831_f32.to_bits());
        // The field admission spelled it as these bits.
        assert_eq!(REVOLVE_FULL_TURN.to_bits(), 0x40c9_0f28);
        assert_eq!(REVOLVE_FULL_TURN_F64.to_bits(), 6.2831_f64.to_bits());
    }

    /// The f32 and f64 sites agree on every f32 turn: the f32 threshold sits
    /// just above the f64 one with no f32 between them, so the f32 below it
    /// is a cut on both sides and the f32 threshold itself a full turn on both.
    #[test]
    fn the_f32_and_f64_full_turn_sites_agree_on_every_f32_turn() {
        let turn = REVOLVE_FULL_TURN;
        assert_eq!(f64::from(turn), 6.283_100_128_173_828);
        assert!(f64::from(turn) >= REVOLVE_FULL_TURN_F64, "both: full turn");
        let below = f32::from_bits(turn.to_bits() - 1);
        assert!(below < turn, "f32 sites: cut");
        assert!(f64::from(below) < REVOLVE_FULL_TURN_F64, "f64 sites: cut");
    }
}
