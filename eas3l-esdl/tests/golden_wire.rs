//! Cross-language ESDL wire golden for the SceneDelta wire format.
//!
//! Rust is the BYTE AUTHORITY for the ESDL `SceneDelta` wire format
//! (`eas3l_model::ir::EsdlEncode::encode_esdl`). This test builds a `SceneDelta`
//! from the SHARED fixture `tests/golden/v4/scene_delta_fixture_input.json`,
//! encodes it, and:
//!   * with `CHISEL_REGEN_GOLDEN=1` — WRITES the bytes to
//!     `tests/golden/esdl21/scene_delta_fixture.bin` (authoring the golden), or
//!   * otherwise — ASSERTS `encode_esdl()` equals the committed `.bin`.
//!
//! The SAME JSON is consumed by the Python marshal test
//! (`tests/test_scene_delta_layout.py`), so the `.bin` pins Rust↔Python wire
//! parity. Rust cannot change the wire format without regenerating + committing
//! the golden (which would then fail the Python pin until Python is updated).
//!
//! Author the golden once:
//!     CHISEL_REGEN_GOLDEN=1 cargo test -p eas3l-esdl --release golden_wire
//! then confirm it pins:
//!     cargo test -p eas3l-esdl --release golden_wire

use eas3l_esdl::EsdlEncode;
use std::path::PathBuf;

use eas3l_model::ir::{
    ChainKind, CurveKind, MeshGridRef, PrimMirrorEntry, RawChainDelta, RawCurveSpline,
    RawTextContour, SceneDelta,
};
use eas3l_model::RawModifier;
use eas3l_model::{ObjectId, RawPrim, ScopeEntry, ScopeKind};
use serde::Deserialize;

// --- JSON schema mirrors (see README_scene_delta_fixture.md) ----------------

#[derive(Deserialize)]
struct FixtureInput {
    full_resync: bool,
    removed: Vec<u32>,
    chains: Vec<JChain>,
}

#[derive(Deserialize)]
struct JChain {
    base: u32,
    kind: String,
    content_hash: u64,
    object_names: Vec<u32>,
    modifier_ranges: Vec<[usize; 2]>,
    prims: Vec<JPrim>,
    modifiers: Vec<JModifier>,
    scopes: Vec<JScope>,
    curve_splines: Vec<JSpline>,
}

#[derive(Deserialize)]
struct JPrim {
    obj: u32,
    prim_type: u32,
    world_matrix: [f64; 16],
    bbox_center: [f64; 3],
    rounding: f32,
    profile: f32,
    chamfer_smooth: f32,
    shape_param: f32,
    bevel: f32,
    bevel_profile: f32,
    bevel_chamfer_smooth: f32,
    half_extents: [f32; 3],
    min_scale_unused: f32,
    curve_cyclic: bool,
    curve_vert_start: u32,
    curve_vert_count: u32,
    taper: f32,
    material_color: [f32; 3],
    material_blend: f32,
    material_mix: f32,
    curve_plane_matrix: Option<[f64; 16]>,
    // v9 mesh-SDF grid reference — defaults keep pre-v9 fixture JSON valid
    // (all-zero = no grid, byte-identical to what Python packs for
    // non-MESH prims).
    #[serde(default)]
    grid_hash: u64,
    #[serde(default)]
    grid_dims: [u32; 3],
    #[serde(default)]
    grid_origin: [f32; 3],
    #[serde(default)]
    grid_spacing: f32,
}

#[derive(Deserialize)]
struct JModifier {
    modifier_type: i32,
    source_idx: i32,
    target_idx: i32,
    operation: i32,
    blend: f32,
    blend_profile: f32,
    blend_smooth: f32,
    emboss_radius: f32,
    emboss_inner_radius: f32,
    emboss_inner_profile: f32,
    emboss_inner_smooth: f32,
    material_blend: f32,
    slot_entry: Option<JSlot>,
}

#[derive(Deserialize)]
struct JSlot {
    origin: [f32; 4],
    axis_x: [f32; 4],
    axis_y: [f32; 4],
    axis_z: [f32; 4],
    flags: i32,
    flip_flags: i32,
    blend_radius: f32,
    pad5: i32,
}

#[derive(Deserialize)]
struct JScope {
    kind: String,
    origin: [f64; 3],
    axis_x: [f64; 3],
    axis_y: [f64; 3],
    axis_z: [f64; 3],
    flags: i32,
    flip_flags: i32,
    blend_radius: f32,
    array_smooth: f32,
}

#[derive(Deserialize)]
struct JSpline {
    /// "faces" (CURVE 8, default) | "tube" (9) | "revolve" (10).
    #[serde(default = "default_curve_kind")]
    kind: String,
    is_cyclic: bool,
    #[serde(default)]
    segments: Vec<[[f64; 2]; 4]>,
    #[serde(default)]
    segments_3d: Vec<[[f64; 3]; 4]>,
    #[serde(default)]
    seg_radii: Vec<[f64; 2]>,
    #[serde(default)]
    resolution_u: u32,
    #[serde(default)]
    rounding: f32,
    #[serde(default)]
    poly_verts: Vec<[f64; 2]>,
    #[serde(default)]
    poly_radii: Vec<f64>,
    #[serde(default)]
    poly_profiles: Vec<u32>,
    #[serde(default)]
    poly_smooths: Vec<f64>,
    #[serde(default)]
    contours: Vec<FixtureContour>,
    #[serde(default)]
    seg_twists: Vec<[f64; 2]>,
    #[serde(default)]
    section_line: Vec<[f64; 2]>,
    #[serde(default)]
    section_sides: u32,
    #[serde(default)]
    section_inner: f64,
    #[serde(default)]
    section_mirror: bool,
    #[serde(default)]
    section_joints: Vec<u8>,
    #[serde(default)]
    section_keep_height: bool,
}

/// One TEXT (14) glyph contour (format v13).
#[derive(Deserialize)]
struct FixtureContour {
    is_cyclic: bool,
    segments: Vec<[[f64; 2]; 4]>,
}

fn default_curve_kind() -> String {
    "faces".to_string()
}

fn curve_kind(s: &str) -> CurveKind {
    match s {
        "faces" => CurveKind::Faces,
        "tube" => CurveKind::Tube,
        "revolve" => CurveKind::Revolve,
        "ngon" => CurveKind::Ngon,
        "text" => CurveKind::Text,
        "rail" => CurveKind::Rail,
        other => panic!("unknown curve kind {other:?}"),
    }
}

// --- JSON → IR --------------------------------------------------------------

fn scope_kind(s: &str) -> ScopeKind {
    match s {
        "mirror" => ScopeKind::Mirror,
        "array" => ScopeKind::Array,
        "circle_array" => ScopeKind::CircleArray,
        "twist" => ScopeKind::Twist,
        "bend" => ScopeKind::Bend,
        "revolve" => ScopeKind::Revolve,
        other => panic!("unknown scope kind {other:?}"),
    }
}

fn build_delta(input: &FixtureInput) -> SceneDelta {
    let dirty = input
        .chains
        .iter()
        .map(|c| RawChainDelta {
            profile_sources: Vec::new(),
            base: ObjectId(c.base),
            kind: match c.kind.as_str() {
                "chain" => ChainKind::Chain,
                "standalone" => ChainKind::Standalone,
                other => panic!("unknown chain kind {other:?}"),
            },
            content_hash: c.content_hash,
            prims: c
                .prims
                .iter()
                .map(|p| RawPrim {
                    obj: ObjectId(p.obj),
                    world_matrix: p.world_matrix,
                    bbox_center: p.bbox_center,
                    prim_type: p.prim_type,
                    rounding: p.rounding,
                    profile: p.profile,
                    chamfer_smooth: p.chamfer_smooth,
                    shape_param: p.shape_param,
                    bevel: p.bevel,
                    bevel_profile: p.bevel_profile,
                    bevel_chamfer_smooth: p.bevel_chamfer_smooth,
                    half_extents: p.half_extents,
                    min_scale_unused: p.min_scale_unused,
                    curve_cyclic: p.curve_cyclic,
                    curve_vert_start: p.curve_vert_start,
                    curve_vert_count: p.curve_vert_count,
                    taper: p.taper,
                    material_color: p.material_color,
                    material_blend: p.material_blend,
                    material_mix: p.material_mix,
                    curve_plane_matrix: p.curve_plane_matrix,
                    grid: MeshGridRef {
                        hash: p.grid_hash,
                        dims: p.grid_dims,
                        origin: p.grid_origin,
                        spacing: p.grid_spacing,
                    },
                })
                .collect(),
            modifiers: c
                .modifiers
                .iter()
                .map(|m| RawModifier {
                    modifier_type: m.modifier_type,
                    source_idx: m.source_idx,
                    target_idx: m.target_idx,
                    operation: m.operation,
                    blend: m.blend,
                    blend_profile: m.blend_profile,
                    blend_smooth: m.blend_smooth,
                    emboss_radius: m.emboss_radius,
                    emboss_inner_radius: m.emboss_inner_radius,
                    emboss_inner_profile: m.emboss_inner_profile,
                    emboss_inner_smooth: m.emboss_inner_smooth,
                    material_blend: m.material_blend,
                    slot_entry: m.slot_entry.as_ref().map(|s| PrimMirrorEntry {
                        origin: s.origin,
                        axis_x: s.axis_x,
                        axis_y: s.axis_y,
                        axis_z: s.axis_z,
                        flags: s.flags,
                        flip_flags: s.flip_flags,
                        blend_radius: s.blend_radius,
                        _pad5: s.pad5,
                    }),
                    fence_entries: Vec::new(),
                })
                .collect(),
            modifier_ranges: c.modifier_ranges.iter().map(|r| (r[0], r[1])).collect(),
            scopes: c
                .scopes
                .iter()
                .map(|s| ScopeEntry {
                    kind: scope_kind(&s.kind),
                    origin: s.origin,
                    axis_x: s.axis_x,
                    axis_y: s.axis_y,
                    axis_z: s.axis_z,
                    flags: s.flags,
                    flip_flags: s.flip_flags,
                    blend_radius: s.blend_radius,
                    array_smooth: s.array_smooth,
                    pad5: 0,
                })
                .collect(),
            curve_splines: c
                .curve_splines
                .iter()
                .map(|sp| RawCurveSpline {
                    kind: curve_kind(&sp.kind),
                    is_cyclic: sp.is_cyclic,
                    segments: sp.segments.clone(),
                    segments_3d: sp.segments_3d.clone(),
                    seg_radii: sp.seg_radii.clone(),
                    resolution_u: sp.resolution_u,
                    rounding: sp.rounding,
                    poly_verts: sp.poly_verts.clone(),
                    poly_radii: sp.poly_radii.clone(),
                    poly_profiles: sp.poly_profiles.clone(),
                    poly_smooths: sp.poly_smooths.clone(),
                    contours: sp
                        .contours
                        .iter()
                        .map(|c| RawTextContour {
                            is_cyclic: c.is_cyclic,
                            segments: c.segments.clone(),
                        })
                        .collect(),
                    seg_twists: sp.seg_twists.clone(),
                    section_line: sp.section_line.clone(),
                    section_sides: sp.section_sides,
                    section_inner: sp.section_inner,
                    section_mirror: sp.section_mirror,
                    section_joints: sp.section_joints.clone(),
                    section_keep_height: sp.section_keep_height,
                })
                .collect(),
            object_names: c.object_names.iter().map(|&n| ObjectId(n)).collect(),
            mix: None,
        })
        .collect();

    SceneDelta {
        dirty,
        removed: input.removed.iter().map(|&r| ObjectId(r)).collect(),
        full_resync: input.full_resync,
    }
}

fn golden_dir() -> PathBuf {
    // CARGO_MANIFEST_DIR = <the kernel's folder>/eas3l-esdl
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tests")
        .join("golden")
        .join("v4")
}

#[test]
fn golden_wire_pins_esdl_layout() {
    let dir = golden_dir();
    let json = std::fs::read_to_string(dir.join("scene_delta_fixture_input.json"))
        .expect("read fixture input json");
    let input: FixtureInput = serde_json::from_str(&json).expect("parse fixture json");
    let delta = build_delta(&input);
    let bytes = delta.encode_esdl();

    let bin_path = dir
        .parent()
        .expect("golden parent")
        .join("esdl21")
        .join("scene_delta_fixture.bin");
    if std::env::var("CHISEL_REGEN_GOLDEN").as_deref() == Ok("1") {
        std::fs::write(&bin_path, &bytes).expect("write golden bin");
        eprintln!(
            "WROTE golden {} ({} bytes)",
            bin_path.display(),
            bytes.len()
        );
        return;
    }

    let golden = std::fs::read(&bin_path).unwrap_or_else(|e| {
        panic!(
            "missing golden {} ({e}); author it with CHISEL_REGEN_GOLDEN=1",
            bin_path.display()
        )
    });
    if golden != bytes {
        // Report the first diverging offset to make a wire-format break obvious.
        let n = golden.len().min(bytes.len());
        let first = (0..n).find(|&i| golden[i] != bytes[i]);
        panic!(
            "encode_esdl() != golden: golden_len={} encode_len={} first_diff_at={:?}",
            golden.len(),
            bytes.len(),
            first
        );
    }
}

#[test]
fn golden_wire_complete_profiles_match_the_shared_python_input() {
    use eas3l_esdl::decode_scene_delta;
    use eas3l_model::profile::RawProfileSource;

    let dir = golden_dir();
    let input: FixtureInput = serde_json::from_str(
        &std::fs::read_to_string(dir.join("scene_delta_fixture_input.json")).unwrap(),
    )
    .unwrap();
    let profile_dir = dir.parent().unwrap().join("esdl21");
    let sources: Vec<RawProfileSource> = serde_json::from_str(
        &std::fs::read_to_string(profile_dir.join("profile_source_fixture_input.json")).unwrap(),
    )
    .unwrap();
    let mut delta = build_delta(&input);
    assert!(delta.dirty.len() >= sources.len());
    for (chain, source) in delta.dirty.iter_mut().zip(sources) {
        chain.prims[source.prim_index as usize].prim_type =
            eas3l_model::schema::primitives::PRIM_PROFILE;
        chain.profile_sources.push(source);
    }
    let bytes = delta.encode_esdl();
    assert_eq!(decode_scene_delta(&bytes).unwrap(), delta);
    let bin_path = profile_dir.join("profile_scene_fixture.bin");
    if std::env::var("CHISEL_REGEN_GOLDEN").as_deref() == Ok("1") {
        std::fs::write(&bin_path, &bytes).expect("write complete profile golden");
        eprintln!(
            "WROTE golden {} ({} bytes)",
            bin_path.display(),
            bytes.len()
        );
    } else {
        assert_eq!(
            std::fs::read(&bin_path).expect("read complete profile golden"),
            bytes
        );
    }
}
