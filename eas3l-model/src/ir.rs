//! Portable authoring values and model edits, without codec/compiler dependencies.

pub use crate::layout::{CurveVert, PrimMirrorEntry};
use crate::modifier::RawModifier;

/// Stable per-object identity (Python-assigned monotonic, free-list reused).
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct ObjectId(pub u32);

/// Scope-modifier kind discriminant (mirror/array/circle-array/twist/bend/revolve).
/// Carried alongside the GPU `PrimMirrorEntry` because that frozen struct
/// loses the `is_array`/`is_circle_array`/`is_deform` flags the bbox
/// expansion needs (the v3 dict carried them; the SSBO does not).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScopeKind {
    Mirror,
    Array,
    CircleArray,
    Twist,
    /// Bounded radial taper; spare scalar lanes carry the resolved source window.
    Taper,
    /// Cheap bend: `flags` = axis, `blend_radius` = k (radians per unit).
    /// `flip_flags` bit 0 = limits on, with the lower limit in spare
    /// `origin.w`/`array_smooth` and the upper limit's f32 bits in
    /// `pad5`. The warp rotates about the frame origin either way, so the
    /// bbox expansion needs neither limit.
    Bend,
    /// Planar cut. NOT a point-transforming scope: it neither replicates nor
    /// deforms geometry (bbox expansion = no-op, replication = identity); the
    /// entry only parks the plane frame in the slot table for `OP_BISECT`.
    Bisect,
    /// Revolve (lathe) deform: `flags` = axis, `blend_radius` = radial
    /// offset. Bbox expansion is a RESHAPE (the profile's radial reach
    /// swept 360° around the axis), not a pad; never replicable.
    Revolve,
    /// Elongate deform (the EXTRUDE modifier): `flags` = axis,
    /// `blend_radius` = length, `flip_flags` = mode (0 = one-sided,
    /// 1 = symmetric). Bbox expansion stretches the axis interval by the
    /// inserted length — a strict superset of the child box; never
    /// replicable.
    Elongate,
    /// CAD path-sweep NODE (`flip_flags` bit 2). Bounds buffer the node run
    /// until its [`ScopeKind::PathSweepHome`] arrives in the reversed scope
    /// walk, then expand the whole group from one child-radius snapshot;
    /// never replicable.
    PathSweep,
    /// Lattice (FFD cage) slot — the LATTICE modifier's head entry AND its
    /// control-point payload entries (which carry cage-local displacement
    /// data in the origin/axis lanes, not frames; payload entries set
    /// `flip_flags` bit 6 so box math can skip them — the head's packed
    /// interpolation codes only use bits 0-5). Head overloads: `flags` =
    /// packed resolution u|v<<8|w<<16, `flip_flags` = packed per-axis
    /// interpolation types, `blend_radius` = falloff band width, spare
    /// `origin.w`/`array_smooth` = max control displacement. Bbox
    /// expansion inflates the child box by exactly that displacement
    /// bound (the falloff band only fades motion, it adds none); never
    /// replicable.
    Lattice,
    /// CAD path-sweep HOME slot. Kept distinct from [`ScopeKind::PathSweep`]
    /// nodes so bounds can delimit adjacent/nested sweep groups without
    /// guessing from overloaded flags (a home and node 2 can have identical
    /// bytes). The home origin is the section's rotation/scale centre.
    PathSweepHome,
    /// TPMS inverse pattern frame. Covectors include frequency; no bbox
    /// expansion because the infill always intersects its source field.
    Infill,
}

/// A fully-resolved scope entry (the bbox-expansion view of an
/// `instruction_mirror`). `flags` is octant-mask for mirror / count for
/// array+circle / axis for deform — exactly as the v3 entry overloads it.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeEntry {
    pub kind: ScopeKind,
    pub origin: [f64; 3],
    pub axis_x: [f64; 3],
    pub axis_y: [f64; 3],
    pub axis_z: [f64; 3],
    pub flags: i32,
    pub flip_flags: i32,
    pub blend_radius: f32,
    pub array_smooth: f32,
    /// The slot's spare `_pad5` lane, verbatim (a limited bend's upper
    /// limit, f32 bits; zero for every other kind). Not on the ESDL scope
    /// record: Python ships no scopes (`build_chain` derives them from the
    /// modifiers' `slot_entry`, which carries the lane), and that record
    /// stays layout-pinned.
    pub pad5: i32,
}

/// Mesh-SDF grid reference for PRIM_MESH (13) — METADATA only, the f32
/// payload travels out-of-band keyed by `hash` (CPU: `from_esdl`'s
/// `mesh_grids` side-channel; GPU: the resident grid pool). `hash` is
/// `eas3l_sdf::mesh_sdf::content_hash` of the source triangles + bake
/// params; `dims`/`origin`/`spacing` describe the cell-centered grid in the
/// PRIM-LOCAL (bbox-centered) frame — Python shifts the bake origin by
/// `-bbox_center` at marshal time. All-zero = no grid (every non-MESH prim).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct MeshGridRef {
    pub hash: u64,
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub spacing: f32,
}

/// Raw per-prim input as Python reads it (no math done yet — that's
/// `transform::resolve_prim`). Carries the f64 world matrix (so the inversion
/// happens in Rust f64).
#[derive(Clone, Debug, PartialEq)]
pub struct RawPrim {
    pub obj: ObjectId,
    pub world_matrix: [f64; 16], // column-major (mathutils matrix_world)
    pub bbox_center: [f64; 3],
    pub prim_type: u32,
    pub rounding: f32,
    pub profile: f32,
    pub chamfer_smooth: f32,
    pub shape_param: f32,
    pub bevel: f32,
    pub bevel_profile: f32,
    pub bevel_chamfer_smooth: f32,
    pub half_extents: [f32; 3],
    pub min_scale_unused: f32, // reserved (min_scale derived in transform.rs)
    pub curve_cyclic: bool,
    pub curve_vert_start: u32,
    pub curve_vert_count: u32,
    /// The Field's taper (0 = straight sides, 1 = pointed at the top) of a
    /// taper-capable prim; 0 on every other one. The wire slot that was
    /// `curve_offset`.
    pub taper: f32,
    pub material_color: [f32; 3],
    pub material_blend: f32,
    pub material_mix: f32,
    pub curve_plane_matrix: Option<[f64; 16]>, // None = identity frame
    pub grid: MeshGridRef,                     // PRIM_MESH metadata (v9)
}

/// A control-point spline as Python extracted it (irreducibly bpy). Tagged by
/// `kind` so the ONE per-curve-prim spline record can carry the data each curve
/// type needs:
///
/// * `CurveKind::Faces` (CURVE 8) — 2D cubic Bézier `segments` in the curve's
///   plane frame; `build_chain` runs `curve::outline_buffer` → the
///   rounded-faces buffer.
/// * `CurveKind::Tube` (CURVE_TUBE 9) — 3D cubic Bézier `segments_3d` + the
///   per-segment endpoint radii `seg_radii` (`[r_start, r_end]`). `build_chain`
///   centres the control points on the prim `bbox_center`, derives Catmull-Rom
///   radius tangents, and packs the 4-vec4/segment `sdCurveTube` buffer.
/// * `CurveKind::Revolve` (CURVE_REVOLVE 10) — 2D profile `segments` (already in
///   the revolve plane frame / XZ profile) PLUS the profile's `rounding`
///   (and `resolution_u`, which nothing reads any more). `build_chain` builds
///   CURVE's rounded-faces rows from the profile (`curve::revolve_buffer`),
///   closed round the far side of the axis, its convex corners rounded by
///   the rounding. That rounding is a chain-wide Smooth's floor: the
///   shape's own Rounding is the PRIM's `rounding`, which the kernel reads
///   as the rounding of the edges a partial turn's cut makes
///   (`sd_curve_revolve`) and which never reaches the profile. The prim
///   `chamfer_smooth` is the BUILD's on a revolve, whatever the wire carried:
///   the rounding of the notch the two cut faces make past half a turn
///   (`curve::revolve_notch_rounding`: the held side rounding for a solid,
///   0 for a profile off the axis and for any other sweep). A revolve takes
///   no taper: the marshal sends 0.
/// * `CurveKind::Rail` (CURVE_RAIL 15) — the Tube's 3D `segments_3d` and
///   `seg_radii` (here each point's SCALE of the section), the per-segment
///   endpoint twists `seg_twists` (radians), and the section: its `line` in
///   the unit square with `section_sides` lobes, the valleys at
///   `section_inner` of the radius, mirrored or not. `build_chain` packs the
///   rail rows (`curve::rail_buffer`) and holds the prim `rounding` — the
///   rounding of an open path's two flat ends — to what the ends can take
///   (`curve::rail_end_rounding`).
///
/// The unused fields for a given kind are empty / zero. The wire encodes
/// `kind` first, then only that kind's payload (see `encode_spline`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RawCurveSpline {
    pub kind: CurveKind,
    pub is_cyclic: bool,
    /// CURVE/REVOLVE: 2D cubic Bézier segments. Empty for TUBE.
    pub segments: Vec<[[f64; 2]; 4]>,
    /// TUBE / RAIL: 3D cubic Bézier segments. Empty for CURVE/REVOLVE.
    pub segments_3d: Vec<[[f64; 3]; 4]>,
    /// TUBE: per-segment endpoint radii `[r_start, r_end]`; RAIL: the
    /// section's scale at the same two points. Empty otherwise.
    pub seg_radii: Vec<[f64; 2]>,
    /// REVOLVE: spline `resolution_u` (Blender's per-segment subdivision).
    /// Carried on the wire and no longer read: the profile is fitted to a
    /// tolerance, not sampled. 0 otherwise.
    pub resolution_u: u32,
    /// REVOLVE: the profile's rounding — the fillet of its convex corners
    /// (`curve::revolve_buffer`): a chain-wide Smooth's radius, never the
    /// shape's own Rounding (that is the prim's, and the cut edges'). 0
    /// otherwise.
    pub rounding: f32,
    /// NGON (12): the user's edited 2D polygon vertices in the object-origin
    /// frame (local XY). SCREW uses three parameter pairs, packed to two rows;
    /// empty for other kinds. NGON pairs 1:1 with `poly_radii`.
    pub poly_verts: Vec<[f64; 2]>,
    /// NGON (12): per-vertex fillet radius, one per `poly_verts` entry. Empty
    /// otherwise.
    pub poly_radii: Vec<f64>,
    /// NGON (12): per-vertex corner profile `0..4`
    /// (round/chamfer/sharp/soft/tight), one per `poly_verts` entry. Empty =
    /// all-round (also the decode default for any short/absent list). Empty for
    /// other kinds.
    pub poly_profiles: Vec<u32>,
    /// NGON (12): PER-VERTEX corner chamfer smooth (junction-arc radius of
    /// the chord cut), one per `poly_verts` entry. Empty = all 0. Empty for
    /// other kinds.
    pub poly_smooths: Vec<f64>,
    /// TEXT (14): the glyph outlines — one closed 2D cubic-Bézier contour per
    /// entry (outer shapes AND counters/holes, in the object's local XY, as
    /// Blender's `Object.to_curve()` lays them out). Empty for other kinds.
    /// `build_chain` packs each through `curve::text_faces_buffer` (nesting
    /// depth decides the orientation: outers CCW, holes CW).
    pub contours: Vec<RawTextContour>,
    /// RAIL (15): per-segment endpoint twists `[start, end]` of the section
    /// about the path, radians. Empty otherwise.
    pub seg_twists: Vec<[f64; 2]>,
    /// RAIL (15): the section's line in the unit square — `x` across a
    /// sector, `y` the radius between `section_inner` and 1, the square's
    /// diagonal a star's straight side (`curve::RailSection`). Fewer than
    /// two points is that diagonal. Empty otherwise.
    pub section_line: Vec<[f64; 2]>,
    /// RAIL (15): how many lobes go round. 0 otherwise.
    pub section_sides: u32,
    /// RAIL (15): the valleys' radius as a share of the outer one. 0
    /// otherwise.
    pub section_inner: f64,
    /// RAIL (15): a lobe is mirrored about its own axis.
    pub section_mirror: bool,
    /// RAIL (15): per point of `section_line`, what the outline does there
    /// (`curve::JOINT_CORNER` / `JOINT_SMOOTH` / `JOINT_NONE`). Empty (or
    /// not one a point): every point a corner.
    pub section_joints: Vec<u8>,
    /// RAIL (15): a point's scale moves the section's width alone and its
    /// height stays (`curve::RailSection::keep_height`): a Line. False
    /// otherwise.
    pub section_keep_height: bool,
}

/// One glyph contour of a TEXT (14) spline: cubic-Bézier segments in local
/// XY plus the spline's cyclic flag (glyph contours are always closed; an
/// open one is auto-closed like a CURVE).
#[derive(Clone, Debug, PartialEq)]
pub struct RawTextContour {
    pub is_cyclic: bool,
    pub segments: Vec<[[f64; 2]; 4]>,
}

/// Curve-type discriminant for `RawCurveSpline` (wire-encoded as `u32`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum CurveKind {
    /// CURVE (8) — rounded faces from 2D Bézier.
    #[default]
    Faces,
    /// CURVE_TUBE (9) — 3D tube sweep with per-point radius.
    Tube,
    /// CURVE_REVOLVE (10) — a 2D profile turned round an axis.
    Revolve,
    /// NGON (12) — direct rounded polygon (user points + per-vertex radii),
    /// NOT Bézier-sampled. Reuses the CURVE "faces" buffer + evaluator.
    Ngon,
    /// TEXT (14) — many closed 2D Bézier contours (glyph outlines), each
    /// packed as its own "faces" rounded polygon, concatenated. Reuses the
    /// CURVE faces evaluator (multi-contour walk).
    Text,
    /// CURVE_RAIL (15) — a closed section swept along a 3D path with a
    /// scale and a twist per point.
    Rail,
    /// SCREW (16): three analytic parameter pairs, packed into two rows.
    Screw,
}

impl RawCurveSpline {
    /// A `Faces` (CURVE 8) spline from 2D segments — the legacy constructor
    /// shape, kept so existing call sites / the golden builder stay terse.
    #[must_use]
    pub fn faces(is_cyclic: bool, segments: Vec<[[f64; 2]; 4]>) -> Self {
        Self {
            kind: CurveKind::Faces,
            is_cyclic,
            segments,
            ..Self::default()
        }
    }

    /// A `Text` (14) spline from the glyph contours (each a closed 2D cubic
    /// Bézier loop). `is_cyclic` is informational for this kind (each contour
    /// carries its own flag).
    #[must_use]
    pub fn text(contours: Vec<RawTextContour>) -> Self {
        Self {
            kind: CurveKind::Text,
            is_cyclic: true,
            contours,
            ..Self::default()
        }
    }

    /// An `Ngon` (12) spline from a direct 2D polygon + per-vertex radii, all
    /// corners ROUND (empty `poly_profiles`).
    #[must_use]
    pub fn ngon(is_cyclic: bool, poly_verts: Vec<[f64; 2]>, poly_radii: Vec<f64>) -> Self {
        Self {
            kind: CurveKind::Ngon,
            is_cyclic,
            poly_verts,
            poly_radii,
            ..Self::default()
        }
    }
}

/// Resolved external Mix-Shader field overlay (ONE per chain, carried on the
/// chain base object's material). Python's `read_chain_mix` + field-object
/// resolution produces every value — the `inv_matrix` is the referenced field
/// object's inverse world matrix, irreducibly bpy — so the IR is a straight
/// passthrough (no math in transform.rs). `resident_delta::
/// pack_chain_material_bytes` writes it as the flag=2.0 external-field
/// `MaterialEntry` after the table's per-prim rows, the same overlay values
/// the old path's `material_pack._pack_chain_material_ubo` packed from
/// `_resolve_mix_field`. `None` when the base material has no Mix Shader, or its
/// Field references a missing / non-SDF / non-invertible object (the old path
/// then left flag=0 → the shader skips the overlay, identical to absent).
#[derive(Clone, Debug, PartialEq)]
pub struct MixField {
    pub color: [f32; 3],        // Shader B colour (mix_color)
    pub smoothness: f32,        // overlay half-width (mix_smoothness)
    pub field_type: u32,        // PRIMITIVE_TYPES enum of the field prim
    pub rounding: f32,          // field prim rounding
    pub min_scale: f32,         // min world scale
    pub shape_param: f32,       // type-specific scalar (prism sides, cone cap…)
    pub half_extents: [f32; 3], // field prim half-extents
    pub inv_matrix: [f32; 16],  // inverse world matrix, column-major
}

/// Raw per-chain input as Python marshals it (no math yet).
#[derive(Clone, Debug, PartialEq)]
pub struct RawChainDelta {
    pub base: ObjectId,
    pub kind: ChainKind,
    pub content_hash: u64,
    pub prims: Vec<RawPrim>,
    pub modifiers: Vec<RawModifier>,
    pub modifier_ranges: Vec<(usize, usize)>,
    pub scopes: Vec<ScopeEntry>,
    pub curve_splines: Vec<RawCurveSpline>,
    pub profile_sources: Vec<crate::profile::RawProfileSource>,
    pub object_names: Vec<ObjectId>,
    pub mix: Option<MixField>,
}

/// One topology-preserving primitive value patch inside an already-resident
/// chain. The full [`RawPrim`] snapshot keeps Python/Rust transform and shape
/// ingestion single-sourced; the preconditions prevent a stale cached index
/// from updating the wrong member after a structural edit.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPrimPatch {
    pub base: ObjectId,
    pub prim_index: u32,
    pub expected_obj: ObjectId,
    pub expected_prim_count: u32,
    pub flags: u32,
    /// Renderer-owned identity of the LOCAL geometry this patch was
    /// authored against. Stored in the final eight bytes of the fixed 32-byte
    /// v12 table record.
    pub expected_geometry_generation: u64,
    pub prim: RawPrim,
}

/// The patch carries a fresh world transform/bounds snapshot.
pub const PRIM_PATCH_TRANSFORM: u32 = 1 << 0;
/// The patch may also carry analytic primitive shape parameters.
pub const PRIM_PATCH_SHAPE: u32 = 1 << 1;
pub const PRIM_PATCH_VALID_FLAGS: u32 = PRIM_PATCH_TRANSFORM | PRIM_PATCH_SHAPE;

/// One topology-preserving absolute WORLD-transform update for an already-
/// resident main object. The geometry generation is the O(1) authority tying
/// the transform to its immutable LOCAL field.
#[derive(Clone, Debug, PartialEq)]
pub struct RawWorldTransformPatch {
    pub main_id: ObjectId,
    pub flags: u32,
    pub expected_geometry_generation: u64,
    /// Current main-object WORLD matrix, column-major, in f64 wire precision.
    pub main_world_matrix: [f64; 16],
}

/// The patch describes one rigid main-object WORLD-transform update.
pub const WORLD_TRANSFORM_PATCH_RIGID: u32 = 1 << 0;
pub const WORLD_TRANSFORM_PATCH_VALID_FLAGS: u32 = WORLD_TRANSFORM_PATCH_RIGID;

/// Chain vs Standalone (a standalone object is a 1-prim, 0-modifier chain).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChainKind {
    Chain,
    Standalone,
}

/// What Python marshals per edit: only the dirtied objects' raw bpy reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneDelta {
    pub dirty: Vec<RawChainDelta>,
    pub removed: Vec<ObjectId>,
    pub full_resync: bool, // full-resync safety net: rebuild everything from this delta
}

/// One atomic model edit transaction. Geometry updates and topology-preserving
/// value/world-transform patches can be validated before publishing any section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneEdits {
    pub delta: SceneDelta,
    pub prim_patches: Vec<RawPrimPatch>,
    pub world_transform_patches: Vec<RawWorldTransformPatch>,
}
