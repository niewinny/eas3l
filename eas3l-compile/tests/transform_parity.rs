//! transform.rs parity vs the v3 Python fixtures.
//! Fixtures frozen from the v3 Python get_prim_data linalg formula @ 2507ffd
//! (the generator, gen_scene_fixtures.py, is deleted — regenerate only from
//! git history).
//!
//! Tolerance: the inversion is f64 in BOTH the fixture (numpy) and Rust
//! (nalgebra), but the stored values are f32; we assert within an absolute f32
//! epsilon (1e-5) — a bit-exact f32 match is not guaranteed because the LU
//! pivot order can differ between numpy and nalgebra (documented in the return
//! notes).

use eas3l_compile::transform;
use eas3l_compile::{ObjectId, RawPrim};
use serde::Deserialize;

const FIX: &str = include_str!("fixtures/transform.json");

#[derive(Deserialize)]
struct Expected {
    inv_matrix: [f64; 16],
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    min_scale: f64,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    world: [f64; 16],
    center: [f64; 3],
    half_extents: [f32; 3],
    prim_type: String,
    plane: Option<[f64; 16]>,
    expected: Expected,
}

#[derive(Deserialize)]
struct Doc {
    cases: Vec<Case>,
    prim_type_ids: std::collections::HashMap<String, u32>,
}

const EPS: f32 = 1e-5;

fn make_raw(c: &Case, prim_type: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(0),
        world_matrix: c.world,
        bbox_center: c.center,
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: c.half_extents,
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8, 0.8, 0.8],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: c.plane,
        grid: Default::default(),
    }
}

#[test]
fn transform_matches_v3_fixtures() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    for c in &doc.cases {
        let pt = doc.prim_type_ids[&c.prim_type];
        let raw = make_raw(c, pt);
        let ir = transform::resolve_prim(&raw);

        for i in 0..16 {
            assert!(
                (ir.inv_matrix[i] - c.expected.inv_matrix[i] as f32).abs() <= EPS,
                "{}: inv_matrix[{i}] {} != {} (fixture)",
                c.name,
                ir.inv_matrix[i],
                c.expected.inv_matrix[i]
            );
        }
        for a in 0..3 {
            assert!(
                (ir.bbox_min[a] - c.expected.bbox_min[a] as f32).abs() <= EPS,
                "{}: bbox_min[{a}] {} != {}",
                c.name,
                ir.bbox_min[a],
                c.expected.bbox_min[a]
            );
            assert!(
                (ir.bbox_max[a] - c.expected.bbox_max[a] as f32).abs() <= EPS,
                "{}: bbox_max[{a}] {} != {}",
                c.name,
                ir.bbox_max[a],
                c.expected.bbox_max[a]
            );
        }
        assert!(
            (ir.min_scale - c.expected.min_scale as f32).abs() <= EPS,
            "{}: min_scale {} != {}",
            c.name,
            ir.min_scale,
            c.expected.min_scale
        );
    }
}

/// T1-transform-inv-identity (test 3): identity world + unit prim → identity
/// inv_matrix with bbox-center pre-translate baked in (here center=0 → exact
/// identity).
#[test]
fn identity_world_yields_identity_inv() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let c = doc
        .cases
        .iter()
        .find(|c| c.name == "identity_unit_box")
        .unwrap();
    let raw = make_raw(c, doc.prim_type_ids[&c.prim_type]);
    let ir = transform::resolve_prim(&raw);
    let id: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    for i in 0..16 {
        assert!(
            (ir.inv_matrix[i] - id[i]).abs() <= EPS,
            "inv[{i}] = {}",
            ir.inv_matrix[i]
        );
    }
}

/// T1-transform-minscale-curve (test 5): every curve kind's `min_scale` is the
/// world scale alone. The tube and the revolve used to carry a ×0.7 march
/// shrink; both fields are 1-Lipschitz (`tube_field.rs`, `revolve_field.rs`).
#[test]
fn min_scale_is_the_world_scale_for_every_curve_kind() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    // Same world for all three (non-uniform scale, min = 0.5).
    for (case, kind) in [
        ("minscale_curve_tube", "CURVE_TUBE"),
        ("minscale_curve_depth_noshrink", "CURVE"),
        ("minscale_curve_revolve", "CURVE_REVOLVE"),
    ] {
        let c = doc.cases.iter().find(|c| c.name == case).unwrap();
        let ir = transform::resolve_prim(&make_raw(c, doc.prim_type_ids[kind]));
        assert!(
            (ir.min_scale - 0.5).abs() <= EPS,
            "{kind} min_scale {}",
            ir.min_scale
        );
    }
}

/// T1-transform-unify (test 6): the same RawPrim through `resolve_prim` twice
/// is byte-identical (the unified path has no hidden state — this pins the
/// "two parallel paths drift" fix by construction).
#[test]
fn resolve_prim_is_deterministic() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let c = doc
        .cases
        .iter()
        .find(|c| c.name == "scale_trans_center")
        .unwrap();
    let raw = make_raw(c, doc.prim_type_ids[&c.prim_type]);
    let a = transform::resolve_prim(&raw);
    let b = transform::resolve_prim(&raw);
    assert_eq!(a, b);
}
