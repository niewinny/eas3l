//! Independent source-authoring proof against frozen, real Blender inputs.
//!
//! The adapter below only names captured input fields. It never consumes a
//! captured path, bound, spline or primitive while constructing SourceSpec.

use eas3l_kernel::modeling::sources::{
    build_path, query, resolve_source, resolve_source_with_assets, GridAsset, PathSpec,
    SourceAssets, SourceBounds, SourceInput, SourceQuery, SourceSpec,
};
use eas3l_kernel::modeling::{Node, Operation, Shape, ShapeDescription};
use eas3l_kernel::{CpuCompileOptions, CpuInputs};
use eas3l_model::{ChainKind, CurveKind, ObjectId, RawChainDelta, RawCurveSpline, RawPrim};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::Arc;

fn fixture() -> Value {
    exact_fixture_json(include_str!("fixtures/generators_v1.json"))
}

fn exact_fixture_json(text: &str) -> Value {
    // serde_json's default float parser can move a captured Python double by
    // one ULP. Keep production parsing unchanged. In this test-only loader,
    // protect floating tokens as strings, parse the JSON structure normally,
    // then recover each double through Rust's correctly rounded decimal parser.
    // The committed oracle's bytes are never rewritten.
    const PREFIX: &str = "__EASEL_FROZEN_F64__:";
    assert!(!text.contains(PREFIX), "reserved fixture parser marker");
    serde_json::from_str::<serde::de::IgnoredAny>(text).unwrap();
    let bytes = text.as_bytes();
    let mut protected = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'"' {
            i += 1;
            loop {
                match bytes[i] {
                    b'\\' => i += 2,
                    b'"' => {
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            protected.extend_from_slice(&bytes[start..i]);
        } else if bytes[i] == b'-' || bytes[i].is_ascii_digit() {
            while i < bytes.len()
                && matches!(bytes[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                i += 1;
            }
            let token = &text[start..i];
            if token.contains(['.', 'e', 'E']) || token == "-0" {
                protected.push(b'"');
                protected.extend_from_slice(PREFIX.as_bytes());
                protected.extend_from_slice(token.as_bytes());
                protected.push(b'"');
            } else {
                protected.extend_from_slice(token.as_bytes());
            }
        } else {
            protected.push(bytes[i]);
            i += 1;
        }
    }
    fn recover(value: &mut Value) {
        match value {
            Value::String(token) if token.starts_with(PREFIX) => {
                *value =
                    serde_json::Number::from_f64(token[PREFIX.len()..].parse::<f64>().unwrap())
                        .unwrap()
                        .into();
            }
            Value::Array(values) => values.iter_mut().for_each(recover),
            Value::Object(values) => values.values_mut().for_each(recover),
            _ => {}
        }
    }
    let mut result: Value = serde_json::from_slice(&protected).unwrap();
    recover(&mut result);
    result
}

fn path_input(source: &Value) -> Value {
    let points = source["points"].as_array().unwrap();
    let a = &source["attributes"];
    let storage = &source["profile_storage_numbers"];
    json!({
        "points": points.iter().map(|p| p["co"].clone()).collect::<Vec<_>>(),
        "radii": points.iter().map(|p| p["radius"].clone()).collect::<Vec<_>>(),
        "kinds": storage["point_kinds"],
        "roundings": points.iter().map(|p| p["rounding"].clone()).collect::<Vec<_>>(),
        "cyclic": a["tube_cyclic"],
        "handles": [
            points.iter().map(|p| p["handle_in"].clone()).collect::<Vec<_>>(),
            points.iter().map(|p| p["handle_out"].clone()).collect::<Vec<_>>(),
        ],
        "profiles": storage["point_profiles"],
        "smooths": points.iter().map(|p| p["smooth"].clone()).collect::<Vec<_>>(),
        "profiles_enabled": a["tube_profiles"],
        "smooths_enabled": a["tube_smooths"],
        "twists": points.iter().map(|p| p["twist"].clone()).collect::<Vec<_>>(),
        "point_ids": (0..points.len()).map(|i| format!("authored-point-{i}")).collect::<Vec<_>>(),
    })
}

fn section_input(source: &Value) -> Value {
    let a = &source["attributes"];
    let asset = &source["profile_asset"];
    let line = asset["sampled_line"].as_array().map_or_else(Vec::new, |v| {
        assert_eq!(v.len() % 2, 0);
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|p| json!([p[0], p[1]]))
            .collect()
    });
    let widget = asset["control_points"]
        .as_array()
        .map_or_else(Vec::new, |rows| {
            rows.iter()
                .map(|p| {
                    let handle = |key| match p[key].as_str().unwrap() {
                        "AUTO" => 0,
                        "VECTOR" => 1,
                        other => panic!("unmapped captured widget handle {other}"),
                    };
                    json!([
                        p["location"][0],
                        p["location"][1],
                        handle("handle_type_1"),
                        handle("handle_type_2")
                    ])
                })
                .collect()
        });
    json!({
        "kind": a["rail_shape"], "line": line, "widget": widget,
        "sides": a["rail_sides"], "inner": a["rail_inner"],
        "mirror": a["rail_mirror"], "aspect": a["rail_aspect"],
        "points": source["polygon"].as_array().unwrap().iter().map(|p| p["co"].clone()).collect::<Vec<_>>(),
    })
}

fn source_input(source: &Value) -> Value {
    let a = &source["attributes"];
    let kind = a["primitive_type"].as_str().unwrap();
    let variant = a["function_variant"].as_str().unwrap();
    match variant {
        "RING" => {
            return json!({"kind":"TURNED", "profile":{
            "kind":"RING", "outer_radius":a["shape_outer_radius"],
            "wall_thickness":a["shape_wall_thickness"], "height":a["shape_height"],
        }, "angle":a["revolve_angle"]})
        }
        "COUNTERSINK" => {
            return json!({"kind":"TURNED", "profile":{
            "kind":"COUNTERSINK", "head_radius":a["shape_head_radius"],
                "hole_radius":a["shape_hole_radius"], "depth":a["shape_height"],
            "included_angle":a["shape_angle"], "clearance":a["shape_clearance"],
        }, "angle":a["revolve_angle"]})
        }
        "COUNTERBORE" => {
            return json!({"kind":"TURNED", "profile":{
            "kind":"COUNTERBORE", "head_radius":a["shape_head_radius"],
                "hole_radius":a["shape_hole_radius"], "depth":a["shape_height"],
            "head_depth":a["shape_head_depth"], "clearance":a["shape_clearance"],
        }, "angle":a["revolve_angle"]})
        }
        "SPRING" => {
            return json!({"kind":"SPRING", "radius":a["shape_outer_radius"],
                "pitch":a["shape_pitch"], "turns":a["shape_turns"],
                "wire_radius":a["shape_wire_radius"], "centered":a["shape_centered"],
                "left_handed":a["shape_left_handed"],
            })
        }
        "ELLIPSOID" => return json!({"kind":"ELLIPSOID", "half_extents":a["half_extents"]}),
        _ => {}
    }
    match kind {
        "TUBE" => json!({"kind":"TUBE", "path":path_input(source), "radius":a["tube_radius"]}),
        "OUTLINE" => json!({"kind":"OUTLINE", "path":path_input(source), "depth":a["curve_depth"]}),
        "LATHE" => json!({"kind":"LATHE", "path":path_input(source),
            "source":a["lathe_source"], "section":section_input(source),
            "radius":a["tube_radius"], "major_radius":a["major_radius"],
            "angle":a["revolve_angle"], "legacy_hollow":a["lathe_profile"] == "HOLLOW",
        }),
        "RAIL" => json!({"kind":"RAIL", "path":path_input(source),
            "section":section_input(source), "radius":a["tube_radius"],
        }),
        "SECTION" => {
            json!({"kind":"SECTION", "section":section_input(source), "half_extents":a["half_extents"]})
        }
        "SCREW" => json!({"kind":"SCREW", "core_radius":a["shape_outer_radius"],
            "thread_depth":a["shape_thread_depth"], "pitch":a["shape_pitch"],
            "length":a["shape_length"], "bevel":a["shape_bevel"],
            "thread_profile":a["shape_thread_profile"], "left_handed":a["shape_left_handed"],
            "centered":a["shape_centered"],
        }),
        "TORUS" => {
            json!({"kind":"TORUS", "major_radius":a["major_radius"], "minor_radius":a["minor_radius"]})
        }
        "SPHERE" | "BOX" | "CYLINDER" | "CONE" | "CAPSULE" | "PRISM" | "TRAPEZOID" | "OBLONG" => {
            json!({
                "kind":"ANALYTIC", "primitive_kind":kind, "half_extents":a["half_extents"],
                "shape_param":match kind { "CONE" => a["cone_cap"].clone(), "PRISM" => a["prism_sides"].clone(), _ => json!(0.0) },
            })
        }
        other => panic!("uncaptured source family {other}"),
    }
}

fn specification(case: &Value) -> SourceSpec {
    // The sole permitted input to this adapter is the actual, post-callback
    // RNA snapshot. Requested settings and expected build products are absent.
    let s = &case["source"];
    let a = &s["attributes"];
    let storage = &s["profile_storage_numbers"];
    serde_json::from_value(json!({
        "matrix":s["world_matrix"], "bbox_center":a["bbox_center"],
        "datum":a["shape_datum"], "place":a["place"], "generated_storage":"BLENDER_F32",
        "controls":{
            "rounding":a["rounding"], "profile":storage["profile"],
            "chamfer_smooth":a["chamfer_smooth"], "bevel":a["bevel"],
            "bevel_profile":storage["bevel_profile"], "bevel_chamfer_smooth":a["bevel_chamfer_smooth"],
            "taper":a["taper"], "draft_angle":if a["taper_kind"] == "DRAFT" { a["taper_angle"].clone() } else { Value::Null },
        },
        "input":source_input(s),
    }))
    .unwrap_or_else(|e| panic!("{}: source DTO adapter: {e}", case["id"]))
}

fn primitive_packet(p: &RawPrim) -> Value {
    json!({
        "prim_type":p.prim_type, "world_matrix":p.world_matrix,
        "bbox_center":p.bbox_center, "half_extents":p.half_extents,
        "rounding":p.rounding, "profile":p.profile, "chamfer_smooth":p.chamfer_smooth,
        "shape_param":p.shape_param, "bevel":p.bevel, "bevel_profile":p.bevel_profile,
        "bevel_chamfer_smooth":p.bevel_chamfer_smooth, "taper":p.taper,
        "curve_cyclic":p.curve_cyclic, "curve_plane_matrix":p.curve_plane_matrix,
        "grid_hash":p.grid.hash, "grid_dims":p.grid.dims,
        "grid_origin":p.grid.origin, "grid_spacing":p.grid.spacing,
    })
}

fn spline_packet(s: &RawCurveSpline) -> Value {
    match s.kind {
        CurveKind::Tube => {
            json!({"kind":"tube", "is_cyclic":s.is_cyclic, "segments_3d":s.segments_3d, "seg_radii":s.seg_radii})
        }
        CurveKind::Faces => json!({"kind":"faces", "is_cyclic":s.is_cyclic, "segments":s.segments}),
        CurveKind::Revolve => {
            json!({"kind":"revolve", "is_cyclic":s.is_cyclic, "segments":s.segments, "resolution_u":s.resolution_u, "rounding":s.rounding})
        }
        CurveKind::Ngon => {
            json!({"kind":"ngon", "is_cyclic":s.is_cyclic, "poly_verts":s.poly_verts, "poly_radii":s.poly_radii, "poly_profiles":s.poly_profiles, "poly_smooths":s.poly_smooths})
        }
        CurveKind::Rail => {
            json!({"kind":"rail", "is_cyclic":s.is_cyclic, "segments_3d":s.segments_3d, "seg_radii":s.seg_radii, "seg_twists":s.seg_twists, "section_line":s.section_line, "section_sides":s.section_sides, "section_inner":s.section_inner, "section_mirror":s.section_mirror, "section_joints":s.section_joints})
        }
        CurveKind::Screw => {
            json!({"kind":"screw", "is_cyclic":s.is_cyclic, "poly_verts":s.poly_verts})
        }
        CurveKind::Text => {
            panic!("the frozen 93 contain no Text source")
        }
    }
}

fn frozen_spline(packet: &Value) -> RawCurveSpline {
    fn field<T: serde::de::DeserializeOwned + Default>(packet: &Value, name: &str) -> T {
        packet
            .get(name)
            .map_or_else(T::default, |v| serde_json::from_value(v.clone()).unwrap())
    }
    RawCurveSpline {
        kind: match packet["kind"].as_str().unwrap() {
            "tube" => CurveKind::Tube,
            "faces" => CurveKind::Faces,
            "revolve" => CurveKind::Revolve,
            "ngon" => CurveKind::Ngon,
            "rail" => CurveKind::Rail,
            "screw" => CurveKind::Screw,
            other => panic!("uncaptured frozen spline kind {other}"),
        },
        is_cyclic: field(packet, "is_cyclic"),
        segments: field(packet, "segments"),
        segments_3d: field(packet, "segments_3d"),
        seg_radii: field(packet, "seg_radii"),
        resolution_u: field(packet, "resolution_u"),
        rounding: field(packet, "rounding"),
        poly_verts: field(packet, "poly_verts"),
        poly_radii: field(packet, "poly_radii"),
        poly_profiles: field(packet, "poly_profiles"),
        poly_smooths: field(packet, "poly_smooths"),
        seg_twists: field(packet, "seg_twists"),
        section_line: field(packet, "section_line"),
        section_sides: field(packet, "section_sides"),
        section_inner: field(packet, "section_inner"),
        section_mirror: field(packet, "section_mirror"),
        section_joints: field(packet, "section_joints"),
        ..Default::default()
    }
}

fn frozen_curve_rows(case: &Value, template: &RawPrim) -> Vec<[f32; 4]> {
    let mut p = template.clone();
    let e = &case["raw"]["prims"][0];
    p.obj = ObjectId(1);
    p.prim_type = e["prim_type"].as_u64().unwrap() as u32;
    p.world_matrix = serde_json::from_value(e["world_matrix"].clone()).unwrap();
    p.bbox_center = serde_json::from_value(e["bbox_center"].clone()).unwrap();
    let half: [f64; 3] = serde_json::from_value(e["half_extents"].clone()).unwrap();
    p.half_extents = half.map(|v| v as f32);
    p.curve_plane_matrix = serde_json::from_value(e["curve_plane_matrix"].clone()).unwrap();
    p.rounding = e["rounding"].as_f64().unwrap() as f32;
    p.profile = e["profile"].as_f64().unwrap() as f32;
    p.chamfer_smooth = e["chamfer_smooth"].as_f64().unwrap() as f32;
    p.shape_param = e["shape_param"].as_f64().unwrap() as f32;
    p.bevel = e["bevel"].as_f64().unwrap() as f32;
    p.bevel_profile = e["bevel_profile"].as_f64().unwrap() as f32;
    p.bevel_chamfer_smooth = e["bevel_chamfer_smooth"].as_f64().unwrap() as f32;
    p.taper = e["taper"].as_f64().unwrap() as f32;
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 0,
        prims: vec![p],
        modifiers: vec![],
        modifier_ranges: vec![(0, 0)],
        scopes: vec![],
        curve_splines: case["raw"]["curve_splines"]
            .as_array()
            .unwrap()
            .iter()
            .map(frozen_spline)
            .collect(),
        object_names: vec![ObjectId(1)],
        mix: None,
    };
    let compiled = eas3l_compile::build_chain(&raw);
    assert!(!compiled.truncated);
    assert!(compiled.curve_error.is_none());
    compiled.curve_verts.into_iter().map(|v| v.data).collect()
}

fn transport_differences(
    actual: &Value,
    expected: &Value,
    path: &str,
    output: &mut Vec<(String, f64, f64)>,
) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            if a.to_bits() != b.to_bits() {
                output.push((path.into(), a, b));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                transport_differences(a, b, &format!("{path}/{i}"), output);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (key, b) in b {
                if let Some(a) = a.get(key) {
                    transport_differences(a, b, &format!("{path}/{key}"), output);
                }
            }
        }
        _ => {}
    }
}

#[test]
fn all_source_f32_payloads_and_compiled_rows_match_with_separate_f64_transport_diagnostics() {
    let data = fixture();
    let mut failures = vec![];
    let mut diagnosed = 0;
    for case in data["generator_cases"].as_array().unwrap() {
        let label = case["id"].as_str().unwrap();
        let source = resolve_source(&specification(case)).unwrap();
        let expected = &case["raw"]["prims"][0];
        let primitive = primitive_packet(&source.primitive);
        let spline = source.spline_packet();
        let expected_spline = case["raw"]["curve_splines"]
            .as_array()
            .unwrap()
            .first()
            .cloned()
            .unwrap_or(Value::Null);
        let mut path = source.path.as_ref().map_or(Value::Null, |p| p.packet());
        if let Some(map) = path.as_object_mut() {
            map.remove("point_ids");
        }
        let mut differences = vec![];
        for key in ["world_matrix", "bbox_center", "curve_plane_matrix"] {
            transport_differences(&primitive[key], &expected[key], key, &mut differences);
        }
        transport_differences(&spline, &expected_spline, "spline", &mut differences);
        if let Some(expected) = case["built"].get("path") {
            transport_differences(&path, expected, "path", &mut differences);
        }
        if !differences.is_empty() {
            diagnosed += 1;
            let worst = differences
                .iter()
                .max_by(|a, b| (a.1 - a.2).abs().total_cmp(&(b.1 - b.2).abs()))
                .unwrap();
            eprintln!(
                "SOURCE_F64_TRANSPORT: {}",
                json!({"case":label,"changed_values":differences.len(),"max_absolute":(worst.1-worst.2).abs(),"worst_path":worst.0,"actual":worst.1,"frozen":worst.2,"changed_f32":differences.iter().filter(|v|(v.1 as f32).to_bits()!=(v.2 as f32).to_bits()).count()})
            );
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for (key, value) in primitive.as_object().unwrap() {
                assert_f32(value, &expected[key], &format!("{label}/primitive/{key}"));
            }
            assert_f32(&spline, &expected_spline, &format!("{label}/spline"));
            if let Some(expected) = case["built"].get("path") {
                assert_f32(&path, expected, &format!("{label}/path"));
            }
            let rows = frozen_curve_rows(case, &source.primitive);
            assert_eq!(
                source.rows.len(),
                rows.len(),
                "{label}: complete compiled row count"
            );
            for (i, (a, b)) in source.rows.iter().zip(&rows).enumerate() {
                for lane in 0..4 {
                    assert_eq!(
                        a[lane].to_bits(),
                        b[lane].to_bits(),
                        "{label}/compiled-row/{i}/{lane}: {} !={}",
                        a[lane],
                        b[lane]
                    );
                }
            }
        }));
        if result.is_err() {
            failures.push(label.to_string());
        }
    }
    eprintln!("SOURCE_F64_TRANSPORT_SUMMARY: diagnosed={diagnosed} total=93");
    assert!(
        failures.is_empty(),
        "f32 source/compiled-row failures: {failures:?}"
    );
}

fn assert_f32(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!(a.is_finite() && b.is_finite(), "{path}: finite geometry");
            assert_eq!(
                (a as f32).to_bits(),
                (b as f32).to_bits(),
                "{path}: {a} != {b} packed f32"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: complete array length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_f32(a, b, &format!("{path}/{i}"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path}: complete keys"
            );
            for (key, b) in b {
                assert_f32(&a[key], b, &format!("{path}/{key}"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

fn assert_f64(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            let tolerance = 2e-12 * a.abs().max(b.abs()).max(1.0);
            assert!(
                (a - b).abs() <= tolerance,
                "{path}: f64 geometry {a} != {b}"
            );
            assert_f32(actual, expected, path);
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: complete array length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_f64(a, b, &format!("{path}/{i}"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path}: complete keys"
            );
            for (key, b) in b {
                assert_f64(&a[key], b, &format!("{path}/{key}"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

#[test]
fn frozen_host_primitive_views_preserve_stored_words_and_f64_bounds() {
    fn exact(actual: &Value, expected: &Value, path: &str) {
        match (actual, expected) {
            (Value::Number(a), Value::Number(b)) => {
                let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                assert_eq!(a.to_bits(), b.to_bits(), "{path}: host f64 {a} != {b}");
            }
            (Value::Array(a), Value::Array(b)) => {
                assert_eq!(a.len(), b.len(), "{path}: complete host array");
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    exact(a, b, &format!("{path}/{i}"));
                }
            }
            _ => assert_eq!(actual, expected, "{path}"),
        }
    }
    let data = fixture();
    let mut failures = vec![];
    for case in data["generator_cases"].as_array().unwrap() {
        let label = case["id"].as_str().unwrap();
        let source = resolve_source(&specification(case)).unwrap();
        let actual = source.legacy_packet().unwrap();
        for (key, expected) in case["host_primitive"].as_object().unwrap() {
            // Object naming is supplied by the host. It is not a geometric
            // source property; all captured numeric source fields are checked.
            if key == "obj_name" {
                continue;
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let value = actual
                    .get(key)
                    .unwrap_or_else(|| panic!("{label}: missing host field {key}"));
                if matches!(key.as_str(), "bbox_min" | "bbox_max" | "min_scale") {
                    exact(value, expected, &format!("{label}/host/{key}"));
                } else {
                    assert_f32(value, expected, &format!("{label}/host/{key}"));
                }
            }));
            if result.is_err() {
                failures.push(format!("{label}/{key}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "frozen host source view failures: {failures:?}"
    );
}

#[test]
fn all_93_actual_rna_sources_preserve_complete_primitive_spline_and_provenance() {
    let data = fixture();
    assert_eq!(data["format"], "EASEL_GENERATORS_BASELINE_V1");
    assert_eq!(
        data["capture"]["base_commit"],
        "6945c420cd7fb55ce3a0ec96aecf3f0616ddfb18"
    );
    let cases = data["generator_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 93);
    let mut profiles = BTreeSet::new();
    for case in cases {
        let label = case["id"].as_str().unwrap();
        let source =
            resolve_source(&specification(case)).unwrap_or_else(|e| panic!("{label}: {e}"));
        let expected = &case["raw"]["prims"][0];
        for (key, value) in primitive_packet(&source.primitive).as_object().unwrap() {
            assert_f32(value, &expected[key], &format!("{label}/primitive/{key}"));
            if matches!(
                key.as_str(),
                "world_matrix" | "bbox_center" | "curve_plane_matrix"
            ) {
                assert_f64(value, &expected[key], &format!("{label}/primitive/{key}"));
            }
        }
        let expected_splines = case["raw"]["curve_splines"].as_array().unwrap();
        match (&source.spline, expected_splines.as_slice()) {
            (None, []) => {}
            (Some(actual), [expected]) => {
                assert_f64(&spline_packet(actual), expected, &format!("{label}/spline"))
            }
            _ => panic!("{label}: lost/additional spline"),
        }
        if let Some(expected) = case["built"].get("path") {
            let mut actual =
                serde_json::to_value(source.path.as_ref().expect("source owns path").as_ref())
                    .unwrap();
            let ids = actual.as_object_mut().unwrap().remove("point_ids").unwrap();
            // Generated named sources own positional provenance. Ordinary
            // authored paths must preserve each explicit caller point ID.
            let variant = case["source"]["attributes"]["function_variant"]
                .as_str()
                .unwrap();
            if !matches!(variant, "RING" | "COUNTERSINK" | "COUNTERBORE" | "SPRING") {
                let count = case["source"]["points"].as_array().unwrap().len();
                assert_eq!(
                    ids,
                    json!((0..count)
                        .map(|i| format!("authored-point-{i}"))
                        .collect::<Vec<_>>()),
                    "{label}: caller point IDs"
                );
            }
            assert_f64(&actual, expected, &format!("{label}/path"));
        }
        if let Some(profile) = case["requested"].get("custom_profile_number") {
            profiles.insert(profile.as_u64().unwrap());
        }
    }
    assert_eq!(profiles, (9..=13).chain(32..=63).collect());
}

#[test]
fn all_1120_independent_frozen_fields_survive_source_lowering_and_native_compilation() {
    let data = fixture();
    let mut samples = 0;
    for case in data["generator_cases"].as_array().unwrap() {
        let label = case["id"].as_str().unwrap();
        let shape = Shape::new(ShapeDescription {
            version: 1,
            output_id: "source".into(),
            nodes: vec![Node {
                id: "source".into(),
                op: Operation::Source {
                    source: specification(case),
                },
            }],
        })
        .unwrap_or_else(|e| panic!("{label}: {e}"));
        let field = shape
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let points: Vec<[f64; 3]> = serde_json::from_value(case["world_points"].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(case["values"].clone()).unwrap();
        let actual = field.evaluator.evaluate_exact(&points);
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: no missing field samples"
        );
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            // Both ends are the existing f32 VM. No distance tolerance may
            // conceal different source rows, which are checked above as well.
            assert_eq!(a.to_bits(), b.to_bits(), "{label}/sample/{i}: {a} != {b}");
        }
        samples += actual.len();
    }
    assert_eq!(samples, 1120);
}

fn run_query(request: Value) -> Value {
    let request: SourceQuery = serde_json::from_value(request).unwrap();
    query(request).unwrap()
}

fn source_spec(packet: Value) -> SourceSpec {
    serde_json::from_value(packet).unwrap()
}

fn source_shape(source: SourceSpec) -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "source".into(),
        nodes: vec![Node {
            id: "source".into(),
            op: Operation::Source { source },
        }],
    })
    .unwrap()
}

#[test]
fn frozen_decimal_tokens_keep_python_double_and_f32_tie_bits() {
    let value = exact_fixture_json(
        r#"{"control":0.3900000005960465,"id":42,"text":"0.3900000005960465","signed_zero":-0.0}"#,
    );
    let expected: f64 = "0.3900000005960465".parse().unwrap();
    assert_eq!(
        value["control"].as_f64().unwrap().to_bits(),
        expected.to_bits()
    );
    assert_eq!(
        (value["control"].as_f64().unwrap() as f32).to_bits(),
        (expected as f32).to_bits()
    );
    assert_eq!(value["id"].as_u64(), Some(42));
    assert_eq!(value["text"], "0.3900000005960465");
    assert_eq!(
        value["signed_zero"].as_f64().unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn lowering_and_pose_reuse_the_resolved_path_and_actual_row_allocations() {
    let spec = source_spec(
        json!({"input":{"kind":"TUBE","radius":0.25,"path":{"points":[[-1,0,0],[1,0,0]],"kinds":[1,1],"point_ids":["a","b"]}}}),
    );
    let shape = source_shape(spec);
    let source = shape.resolved_source("source").unwrap();
    let first = shape.lower_with_provenance().unwrap();
    let second = shape.lower_with_provenance().unwrap();
    let admitted = source.checked_curve().unwrap();
    assert!(Arc::ptr_eq(
        first.checked_curves[0].as_ref().unwrap(),
        &admitted
    ));
    assert!(Arc::ptr_eq(
        second.checked_curves[0].as_ref().unwrap(),
        &admitted
    ));
    assert!(Arc::ptr_eq(admitted.gpu_rows(), &source.rows));
    let mut matrix = eas3l_kernel::modeling::identity_matrix();
    matrix[12] = 3.0;
    let posed = source.with_matrix(matrix).unwrap();
    assert!(Arc::ptr_eq(
        posed.path.as_ref().unwrap(),
        source.path.as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(&posed.rows, &source.rows));
    assert_eq!(source.path.as_ref().unwrap().point_ids, ["a", "b"]);
}

#[test]
fn all_five_frozen_helix_helpers_preserve_geometry_and_refuse_the_original_errors() {
    let data = fixture();
    let cases = data["helper_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    for (i, case) in cases.iter().enumerate() {
        let mut request =
            json!({"kind":"HELIX_PATH", "centered":true, "tolerance":0.001, "max_segments":256});
        request
            .as_object_mut()
            .unwrap()
            .extend(case["input"].as_object().unwrap().clone());
        let result = query(serde_json::from_value(request).unwrap());
        if let Some(expected) = case.get("error") {
            let error = result.unwrap_err();
            assert_eq!(
                error.code,
                if expected["type"] == "GeometryBudgetError" {
                    "CAPACITY"
                } else {
                    "INVALID_SOURCE"
                }
            );
            for word in if expected["type"] == "GeometryBudgetError" {
                ["helix", "quarter-turn"]
            } else {
                ["pitch", "nonzero"]
            } {
                assert!(
                    error.message.contains(word),
                    "helper/{i}: useful native diagnostic: {}",
                    error.message
                );
            }
        } else {
            assert_f64(&result.unwrap(), &case["rows"], &format!("helper/{i}"));
        }
    }
}

#[test]
fn caller_provenance_reverses_with_free_handles_and_documented_tail_defaults_remain() {
    let input = json!({
        "points":[[-2.0,0.0,0.1],[-0.2,0.6,0.3],[1.7,-0.3,0.8]],
        "radii":[1.0,1.3,0.8],"kinds":[2,2,2],
        "handles":[[[0.0,0.0,0.0],[-0.4,0.0,-0.1],[-0.3,0.2,0.0]],[[0.6,0.3,0.1],[0.3,-0.1,0.2],[0.0,0.0,0.0]]],
        "point_ids":["start","bend","end"],
    });
    let forward: PathSpec = serde_json::from_value(input.clone()).unwrap();
    let mut reversed = forward.clone();
    reversed.points.reverse();
    reversed.radii.reverse();
    reversed.kinds.reverse();
    reversed.point_ids.reverse();
    if let Some(h) = &mut reversed.handles {
        h[0].reverse();
        h[1].reverse();
        h.swap(0, 1);
    }
    let a = build_path(&forward).unwrap();
    let b = build_path(&reversed).unwrap();
    assert_eq!(a.point_ids, ["start", "bend", "end"]);
    assert_eq!(b.point_ids, ["end", "bend", "start"]);
    assert_eq!(a.segments.len(), 2);
    for (i, (a, b)) in a.segments.iter().zip(b.segments.iter().rev()).enumerate() {
        let mut backwards = *b;
        backwards.reverse();
        assert_f64(&json!(a), &json!(backwards), &format!("reversed/span/{i}"));
    }
    let defaults: PathSpec =
        serde_json::from_value(json!({"points":[[0,0,0],[2,0,0]],"radii":[2.0]})).unwrap();
    assert_eq!(build_path(&defaults).unwrap().seg_radii, vec![[2.0, 1.0]]);
    for points in [json!([]), json!([[0, 0, 0]]), json!([[0, 0, 0], [0, 0, 0]])] {
        let path: PathSpec = serde_json::from_value(json!({"points":points})).unwrap();
        assert!(build_path(&path).unwrap().segments.is_empty());
        let source = resolve_source(&source_spec(
            json!({"input":{"kind":"TUBE","radius":0.1,"path":path}}),
        ))
        .unwrap();
        assert!(
            source.rows.is_empty(),
            "a degenerate source is explicit void, never Box"
        );
        assert_eq!(
            source.primitive.prim_type,
            eas3l_schema::primitives::PRIM_CURVE_TUBE
        );
    }
    for invalid in [
        json!({"points":[[0,0,0],[1,0,0]],"radii":[1,1,1]}),
        json!({"points":[[0,0,0],[1,0,0]],"point_ids":["same","same"]}),
    ] {
        assert_eq!(
            build_path(&serde_json::from_value(invalid).unwrap())
                .unwrap_err()
                .code,
            "INVALID_SOURCE"
        );
    }
}

#[test]
fn complete_path_and_text_row_budgets_refuse_instead_of_dropping_geometry() {
    let make_tube = |count| {
        source_spec(json!({"input":{"kind":"TUBE","radius":0.1,"path":{
            "points":(0..count).map(|i|[i as f64 * 0.01,0.0,0.0]).collect::<Vec<_>>(),
            "kinds":vec![1;count],
        }}}))
    };
    let accepted = resolve_source(&make_tube(257)).unwrap();
    assert_eq!(accepted.path.as_ref().unwrap().segments.len(), 256);
    assert!(!accepted.rows.is_empty());
    let packet = accepted.packet();
    assert_eq!(
        resolve_source(&make_tube(258)).unwrap_err().code,
        "CAPACITY"
    );
    assert_eq!(
        accepted.packet(),
        packet,
        "a failed candidate cannot mutate an accepted source"
    );

    let polygon_source = |count| {
        let points = (0..count)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / count as f64;
                [100.0 * angle.cos(), 100.0 * angle.sin()]
            })
            .collect::<Vec<_>>();
        let segments = (0..count)
            .map(|i| {
                let a = points[i];
                let b = points[(i + 1) % count];
                [
                    a,
                    [(2.0 * a[0] + b[0]) / 3.0, (2.0 * a[1] + b[1]) / 3.0],
                    [(a[0] + 2.0 * b[0]) / 3.0, (a[1] + 2.0 * b[1]) / 3.0],
                    b,
                ]
            })
            .collect::<Vec<_>>();
        source_spec(
            json!({"input":{"kind":"TEXT","half_depth":0.5,"contours":[{"segments":segments,"is_cyclic":true}]}}),
        )
    };
    let count = (eas3l_schema::limits::MAX_TEXT_ROWS - 1) / 3;
    let complete = resolve_source(&polygon_source(count)).unwrap();
    assert_eq!(
        complete.spline.as_ref().unwrap().contours[0].segments.len(),
        count
    );
    assert_eq!(
        complete.rows.len(),
        1 + 3 * count,
        "complete straight polygon rows"
    );
    assert_eq!(
        resolve_source(&polygon_source(count + 1)).unwrap_err().code,
        "CAPACITY"
    );
    assert_eq!(complete.rows.len(), 1 + 3 * count);
}

#[test]
fn rational_3d_nurbs_and_2d_control_polygon_are_distinct_independent_contracts() {
    let spline = json!({"kind":"NURBS","points":[[1,0,0],[1,1,0],[0,1,0]],
        "weights":[1.0,std::f64::consts::FRAC_1_SQRT_2,1.0],"order":3,"endpoint":true,"resolution":16,
    });
    let sampled = run_query(json!({"kind":"NURBS_SAMPLE","spline":spline}));
    let points: Vec<[f64; 3]> = serde_json::from_value(sampled[0].clone()).unwrap();
    assert_eq!(points.len(), 5);
    for p in &points {
        assert!((p[0].hypot(p[1]) - 1.0).abs() < 2e-12);
        assert_eq!(p[2], 0.0);
    }
    assert!((points[2][0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 2e-12);
    assert!((points[2][1] - std::f64::consts::FRAC_1_SQRT_2).abs() < 2e-12);
    let planar =
        run_query(json!({"kind":"EXTRACT_CURVE","splines":[spline],"three_dimensional":false}));
    let segments = planar[0]["segments"].as_array().unwrap();
    assert_eq!(segments.len(), 2);
    assert_f64(&segments[0][0], &json!([1, 0]), "planar/start");
    assert_f64(&segments[0][3], &json!([1, 1]), "planar/control corner");
    assert_f64(&segments[1][3], &json!([0, 1]), "planar/end");
    let spatial =
        run_query(json!({"kind":"EXTRACT_CURVE","splines":[spline],"three_dimensional":true}));
    let segments = spatial[0]["segments_3d"].as_array().unwrap();
    assert_eq!(segments.len(), 4);
    assert_f64(
        &segments[1][3],
        &json!(points[2]),
        "spatial/rational midpoint",
    );
    assert_f64(
        &run_query(
            json!({"kind":"NURBS_KNOTS","count":7,"order":4,"cyclic":false,"endpoint":true,"bezier":true}),
        ),
        &json!([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2]),
        "Bezier-U knots",
    );
}

#[test]
fn mesh_assets_are_explicit_shared_and_preserved_by_control_and_pose_queries() {
    let spec = SourceSpec::new(SourceInput::Mesh {
        asset_id: "authored-grid".into(),
        scale: [1.0; 3],
        offset: [0.0; 3],
    });
    assert_eq!(resolve_source(&spec).unwrap_err().code, "MISSING_PAYLOAD");
    let samples: Arc<[f32]> = vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0].into();
    let asset = Arc::new(
        GridAsset::new(
            42,
            [2; 3],
            [-2.0; 3],
            2.0,
            samples.clone(),
            SourceBounds {
                center: [0.0; 3],
                half_extents: [1.0; 3],
            },
        )
        .unwrap(),
    );
    let assets = SourceAssets::new([("authored-grid".into(), asset.clone())]).unwrap();
    let source = resolve_source_with_assets(&spec, &assets).unwrap();
    assert_eq!(
        source.primitive.prim_type,
        eas3l_schema::primitives::PRIM_MESH
    );
    assert!(Arc::ptr_eq(&source.assets[0], &asset));
    let controls = source.with_controls(Default::default()).unwrap();
    assert!(Arc::ptr_eq(&controls.assets[0], &asset));
    let mut matrix = eas3l_kernel::modeling::identity_matrix();
    matrix[12] = 3.0;
    let posed = source.with_matrix(matrix).unwrap();
    assert!(Arc::ptr_eq(&posed.assets[0], &asset));
    assert!(Arc::ptr_eq(&posed.rows, &source.rows));
    assert!(Arc::ptr_eq(&posed.assets[0].samples, &samples));
    let shape = Shape::new_with_assets(
        ShapeDescription {
            version: 1,
            output_id: "source".into(),
            nodes: vec![Node {
                id: "source".into(),
                op: Operation::Source { source: spec },
            }],
        },
        &assets,
    )
    .unwrap();
    let lowered = shape.lower_with_provenance().unwrap();
    assert_eq!(lowered.required_grids.len(), 1);
    assert!(Arc::ptr_eq(
        lowered.required_grids.get(&42).unwrap(),
        &samples
    ));
    let field = shape
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let actual =
        field
            .evaluator
            .evaluate_exact(&[[-0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]);
    for (a, b) in actual.into_iter().zip([-0.25, 0.0, 0.25]) {
        assert!((a - b).abs() < 2e-7, "grid field {a} !={b}");
    }
}
