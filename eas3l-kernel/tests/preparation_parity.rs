//! Independent real-Blender preparation goldens. Adapters below only rename
//! source fields; expected payloads are never produced by native preparation.

use eas3l_kernel::modeling::preparation::{
    prepare, PreparationPolicy, PreparationRequest, SmoothContext, SmoothDeclaration,
    SmoothResolver,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/preparation_v1.json")).unwrap()
}

fn policy() -> Value {
    json!({"smooth_blend_floor": 0.0002, "primitive_round_limit": 0.995})
}

fn profile(value: &Value) -> f64 {
    if let Some(value) = value.as_f64() {
        return value;
    }
    match value.as_str().unwrap_or("ROUND") {
        "ROUND" => 0.0,
        "CHAMFER" => 1.0,
        "SHARP" => 2.0,
        "SOFT" => 3.0,
        "TIGHT" => 4.0,
        "SPHERE_IN" => 5.0,
        "SPHERE_OUT" => 6.0,
        "STEP_IN" => 7.0,
        "STEP_OUT" => 8.0,
        name => panic!("unmapped captured profile {name}"),
    }
}

fn get(source: &Value, key: &str, default: Value) -> Value {
    source.get(key).cloned().unwrap_or(default)
}

fn declaration(source: &Value) -> Value {
    json!({
        "radius": source["smooth_radius"], "profile": profile(&source["smooth_profile"]),
        "chamfer": get(source, "smooth_chamfer", json!(0.0)),
        "override_all": get(source, "smooth_override", json!(false)),
    })
}

fn context(source: &Value) -> Value {
    if source.is_null() {
        return Value::Null;
    }
    json!({
        "blend": source["smooth_radius"], "profile": profile(&source["smooth_profile"]),
        "chamfer": get(source, "smooth_chamfer", json!(0.0)),
        "override_all": get(source, "smooth_override", json!(false)),
    })
}

fn join(source: &Value, operation: Value, floor: bool) -> Value {
    json!({
        "operation": operation,
        "use_smooth": get(source, "use_smooth", json!(false)),
        "blend_radius": get(source, "blend_radius", json!(0.0)),
        "blend_profile": profile(&source["blend_profile"]),
        "blend_smooth": get(source, "blend_smooth", json!(0.0)),
        "floor_authored": floor,
    })
}

fn scope_spec(case: &Value) -> Value {
    let a = &case["attributes"];
    match case["kind"].as_str().unwrap() {
        "MIRROR" => json!({
            "kind": "MIRROR",
            "axes": [get(a,"mirror_x",json!(false)), get(a,"mirror_y",json!(false)), get(a,"mirror_z",json!(false))],
            "flipped": [get(a,"flip_x",json!(false)), get(a,"flip_y",json!(false)), get(a,"flip_z",json!(false))],
            "blend_radius": get(a,"mirror_blend",json!(0.0)),
        }),
        "BISECT" => {
            let planes = a
                .get("bisect_planes")
                .and_then(Value::as_array)
                .map_or_else(Vec::new, |rows| {
                    rows.iter()
                        .map(|p| {
                            let mut p = p.clone();
                            p["blend_profile"] = json!(profile(&p["blend_profile"]));
                            p
                        })
                        .collect()
                });
            json!({
                "kind": "BISECT", "source": get(a,"bisect_source",json!("OBJECT")),
                "bisect_kind": get(a,"bisect_kind",json!("PLANE")),
                "location": get(a,"bisect_location",json!([0.0,0.0,0.0])),
                "normal": get(a,"bisect_normal",json!([0.0,0.0,1.0])),
                "flip": get(a,"bisect_flip",json!(false)), "planes": planes,
                "join": join(a,Value::Null,false),
            })
        }
        "ARRAY" => json!({
            "kind": "ARRAY", "array_type": get(a,"array_type",json!("LINE")),
            "count": get(a,"array_count",json!(2)), "axis": get(a,"array_axis",json!("Z")),
            "use_relative": get(a,"array_use_relative",json!(true)),
            "relative_offset": get(a,"array_relative_offset",json!([1.0,0.0,0.0])),
            "offset": get(a,"array_offset",json!([0.0,0.0,0.0])),
            "radius": get(a,"array_radius",json!(1.0)), "smooth": get(a,"array_smooth",json!(0.0)),
        }),
        "TWIST" | "TAPER" | "BEND" | "REVOLVE" => {
            let kind = case["kind"].as_str().unwrap();
            let prefix = kind.to_lowercase();
            let parameter = match kind {
                "TAPER" => "amount",
                "REVOLVE" => "offset",
                _ => "strength",
            };
            json!({
                "kind": "DEFORM", "deform_type": kind,
                "axis": get(a,&format!("{prefix}_axis"),json!("Z")),
                "strength": a[format!("{prefix}_{parameter}")],
                "direction": get(a,"bend_direction",json!(0.0)),
                "center": get(a,"bend_center",json!(0.0)),
                "use_limits": get(a,"bend_use_limits",json!(false)),
                "limits": get(a,"bend_limits",Value::Null),
            })
        }
        "SWEEP" => json!({"kind":"SWEEP", "points":a["sweep_points"]}),
        "LATTICE" => json!({
            "kind":"LATTICE", "resolution":a["lattice_res"],
            "center":a["lattice_center"], "size":a["lattice_size"],
            "interpolation":a["lattice_interp"],
            "offsets":a["lattice_points"].as_array().unwrap().iter().map(|p|p["offset"].clone()).collect::<Vec<_>>(),
        }),
        "INFILL" => json!({
            "kind":"INFILL", "pattern":a["infill_pattern"], "mode":a["infill_mode"],
            "cell_size":a["infill_cell_size"], "rotation":a["infill_rotation"],
            "phase":a["infill_phase"], "origin":a["infill_origin"], "wall":a["infill_wall"],
            "shell":a["infill_shell"], "use_shell":a["infill_use_shell"],
            "include_shell":true, "offset":a["infill_offset"],
        }),
        other => panic!("uncaptured scope kind {other}"),
    }
}

fn run(request: Value, label: &str) -> Value {
    let request: PreparationRequest = serde_json::from_value(request)
        .unwrap_or_else(|e| panic!("{label}: invalid test request: {e}"));
    serde_json::to_value(prepare(request).unwrap_or_else(|e| panic!("{label}: {e}"))).unwrap()
}

fn assert_payload(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let a = a.as_f64().unwrap();
            let b = b.as_f64().unwrap();
            assert!(a.is_finite() && b.is_finite(), "{path}: nonfinite number");
            let tolerance = 2e-12 * a.abs().max(b.abs()).max(1.0);
            assert!((a - b).abs() <= tolerance, "{path}: {a} != {b}");
            assert_eq!(
                (a as f32).to_bits(),
                (b as f32).to_bits(),
                "{path}: packed f32 differs"
            );
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path}: optional keys differ"
            );
            for (key, value) in b {
                assert_payload(&a[key], value, &format!("{path}/{key}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: array length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_payload(a, b, &format!("{path}/{i}"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

fn geometry_payload(mut expected: Value) -> Value {
    if let Some(object) = expected.as_object_mut() {
        // Stack indices belong to the host's live RNA inventory; they are not
        // geometry prepared by the native service.
        for key in [
            "mirror_item_idx",
            "bisect_item_idx",
            "array_item_idx",
            "deform_item_idx",
        ] {
            object.remove(key);
        }
    }
    expected
}

#[test]
fn all_frozen_real_mathutils_scope_payloads_and_optional_keys_match() {
    let data = fixture();
    let cases = data["scope_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 171);
    for case in cases {
        let label = case["id"].as_str().unwrap();
        assert!(
            case.get("error").is_none(),
            "unexpected frozen error: {label}"
        );
        let actual = run(
            json!({
                "op":"MODIFIER", "source_idx":0,"target_idx":0,"context":null,"policy":policy(),
                "input":{"kind":"SCOPE","input":{
                    "world":case["world_matrix"],"pivot":case["pivot_matrix"],
                    "half_extents":case["half_extents"],"bbox_center":case["bbox_center"],
                    "spec":scope_spec(case),
                }},
            }),
            label,
        );
        assert_payload(&actual, &geometry_payload(case["prepared"].clone()), label);
    }
}

#[test]
fn all_frozen_smooth_resolution_primitive_overrides_and_joins_match() {
    let data = fixture();
    let cases = data["smooth_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 109);
    for case in cases {
        let label = case["id"].as_str().unwrap();
        let a = &case["attributes"];
        let actual = match case["operation"].as_str().unwrap() {
            "resolve" => {
                let declarations = a
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(declaration)
                    .collect::<Vec<_>>();
                let mut actual = run(
                    json!({"op":"RESOLVE_SMOOTH","declarations":declarations,"policy":policy()}),
                    label,
                );
                if let Some(object) = actual.as_object_mut() {
                    let override_all = object.remove("override_all").unwrap();
                    object.insert("override".into(), override_all);
                }
                actual
            }
            "primitive" => {
                let scale = run(
                    json!({"op":"FIELD_SCALE","matrix":case["world_matrix"]}),
                    label,
                );
                assert_payload(&scale, &case["field_scale"], label);
                run(
                    json!({"op":"PRIMITIVE_SMOOTH","context":context(&case["declaration"]),
                    "primitive_type":a["primitive_type"],"rounding":a["rounding"],"bevel":a["bevel"],
                    "half_extents":case["half_extents"],"min_scale":scale,"policy":policy()}),
                    label,
                )
            }
            "join" => {
                let mut request = join(a, case["boolean"].clone(), !case["boolean"].is_null());
                let object = request.as_object_mut().unwrap();
                object.insert("op".into(), json!("JOIN"));
                object.insert("context".into(), context(&case["declaration"]));
                object.insert("policy".into(), policy());
                let result = run(request, label);
                json!([
                    result["operation"],
                    result["blend"],
                    result["blend_profile"],
                    result["blend_smooth"]
                ])
            }
            other => panic!("uncaptured Smooth operation {other}"),
        };
        assert_payload(&actual, &case["expected"], label);
    }
}

#[test]
fn real_rna_shared_target_graphs_keep_the_first_native_smooth_visit() {
    let data = fixture();
    let cases = data["graph_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let label = case["id"].as_str().unwrap();
        let sources = case["source"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (s["id"].as_str().unwrap(), s))
            .collect::<BTreeMap<_, _>>();
        let mut resolver = SmoothResolver::default();
        let mut visits = Vec::new();
        let mut pending = vec![("PreparationRoot", None)];
        while let Some((id, inherited)) = pending.pop() {
            let source = sources[id];
            let declarations = source["items"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|i| i["kind"] == "SMOOTH")
                .map(|i| serde_json::from_value::<SmoothDeclaration>(declaration(i)).unwrap())
                .collect::<Vec<_>>();
            let visit = resolver
                .enter(
                    id,
                    &declarations,
                    inherited,
                    PreparationPolicy {
                        smooth_blend_floor: 0.0002,
                        primitive_round_limit: 0.995,
                    },
                )
                .unwrap();
            if !visit.first_visit {
                continue;
            }
            visits.push(id);
            let expected = case["primitives"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["obj_name"] == id)
                .unwrap();
            let scale = run(
                json!({"op":"FIELD_SCALE","matrix":source["world_matrix"]}),
                label,
            );
            let actual = run(
                json!({"op":"PRIMITIVE_SMOOTH","context":visit.context,
                "primitive_type":"BOX","rounding":0.0,"bevel":0.0,
                "half_extents":source["half_extents"],"min_scale":scale,"policy":policy()}),
                label,
            );
            assert_payload(&actual, &expected["smooth_prim"], &format!("{label}/{id}"));
            for item in source["items"].as_array().unwrap().iter().rev() {
                if let Some(target) = item["target"].as_str() {
                    pending.push((target, visit.context));
                }
            }
        }
        assert_eq!(
            visits,
            case["primitive_order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap())
                .collect::<Vec<_>>(),
            "{label}"
        );
        let again = resolver
            .enter(
                "PreparationShared",
                &[],
                Some(SmoothContext {
                    blend: 99.0,
                    profile: 0.0,
                    chamfer: 0.0,
                    override_all: false,
                }),
                PreparationPolicy::default(),
            )
            .unwrap();
        assert!(!again.first_visit);
        let expected = case["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["obj_name"] == "PreparationShared")
            .unwrap();
        assert_payload(
            &json!(again.context.unwrap().blend),
            &expected["rounding"],
            label,
        );
    }
}

#[test]
fn real_rna_carve_displace_solidify_and_boolean_wrapper_keys_match() {
    let data = fixture();
    let cases = data["join_graph_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 51);
    for case in cases {
        let label = case["id"].as_str().unwrap();
        let a = &case["settings"];
        let input = match case["kind"].as_str().unwrap() {
            "SOLIDIFY" => json!({"kind":"SOLIDIFY","thickness":a["thickness"]}),
            "BOOLEAN" => {
                json!({"kind":"BOOLEAN","join":join(a,a["operation"].clone(),true),"material_blend":a["material_blend"]})
            }
            "CARVE" => {
                json!({"kind":"CARVE","join":join(a,json!("DIFFERENCE"),true),"offset":a["carve_offset"]})
            }
            "DISPLACE" => {
                json!({"kind":"DISPLACE","strength":a["emboss_strength"],"mode":a["displace_mode"],
                "outer":{"radius":a["blend_radius"],"profile":profile(&a["blend_profile"]),"smooth":a["blend_smooth"]},
                "inner":{"radius":a["emboss_inner_radius"],"profile":profile(&a["emboss_inner_profile"]),"smooth":a["emboss_inner_smooth"]},
                "color_edge":a["emboss_color_edge"]})
            }
            other => panic!("uncaptured modifier {other}"),
        };
        let expected = case["modifiers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["source_idx"] == 0)
            .unwrap();
        let actual = run(
            json!({"op":"MODIFIER","source_idx":0,"target_idx":expected["target_idx"],
            "input":input,"context":context(&case["style"]),"policy":policy()}),
            label,
        );
        assert_payload(&actual, expected, label);
    }
}
