//! Independent field-switch oracles captured before this native implementation.
use eas3l_kernel::modeling::source_recipes::field_switch::{apply, FieldState, FieldSwitch};
use serde_json::{json, Map, Value};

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

fn attr(a: &Value, key: &str, default: Value) -> Value {
    a.get(key).cloned().unwrap_or(default)
}
fn profile(raw: &Value, key: &str) -> Value {
    raw.get(key).cloned().unwrap_or(json!(0))
}
fn phase_state(phase: &Value) -> FieldState {
    let a = &phase["rna"]["attributes"];
    let raw = &phase["raw"];
    let points = phase["rna"]["points"].as_array().unwrap();
    let polygon = phase["rna"]["polygon"].as_array().unwrap();
    let raw_points = raw
        .get("tube_points")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_polygon = raw
        .get("ngon_verts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = Map::new();
    if let Some(storage) = phase.get("raw_array_types") {
        out.insert("raw_array_types".into(), storage.clone());
    }
    for key in [
        "primitive_type",
        "function_variant",
        "half_extents",
        "bbox_center",
        "place",
        "cone_cap",
        "taper",
        "rounding",
        "chamfer_smooth",
        "bevel",
        "bevel_chamfer_smooth",
        "prism_sides",
        "major_radius",
        "minor_radius",
        "ngon_depth",
        "tube_radius",
        "curve_depth",
        "revolve_angle",
        "lathe_source",
    ] {
        out.insert(key.into(), a[key].clone());
    }
    out.insert("profile".into(), profile(raw, "profile"));
    out.insert("bevel_profile".into(), profile(raw, "bevel_profile"));
    out.insert(
        "twists".into(),
        if points.len() >= 2 {
            json!([points[0]["twist"], points[points.len() - 1]["twist"]])
        } else {
            json!([0, 0])
        },
    );
    let handles = points.iter().any(|p| p["kind"] == "FREE");
    let mut path = json!({
        "points":points.iter().map(|p|p["co"].clone()).collect::<Vec<_>>(),
        "radii":points.iter().map(|p|p["radius"].clone()).collect::<Vec<_>>(),
        "kinds":raw_points.iter().map(|p|attr(p,"kind",json!(0))).collect::<Vec<_>>(),
        "roundings":points.iter().map(|p|p["rounding"].clone()).collect::<Vec<_>>(),
        "profiles":raw_points.iter().map(|p|profile(p,"profile")).collect::<Vec<_>>(),
        "smooths":points.iter().map(|p|p["smooth"].clone()).collect::<Vec<_>>(),
        "cyclic":a["tube_cyclic"],"profiles_enabled":a["tube_profiles"],"smooths_enabled":a["tube_smooths"]
    });
    if handles {
        path["handles"] = json!([
            points
                .iter()
                .map(|p| p["handle_in"].clone())
                .collect::<Vec<_>>(),
            points
                .iter()
                .map(|p| p["handle_out"].clone())
                .collect::<Vec<_>>()
        ]);
    }
    out.insert("path".into(), path);
    out.insert("path_raw".into(), json!(raw_points));
    let section_points = polygon.iter().map(|p| p["co"].clone()).collect::<Vec<_>>();
    let pairs = |key: &str, width: usize| -> Vec<Value> {
        raw.get(key)
            .and_then(Value::as_array)
            .map(|a| a.chunks_exact(width).map(|p| json!(p)).collect())
            .unwrap_or_default()
    };
    out.insert("section".into(),json!({"kind":a["rail_shape"],"sides":a["rail_sides"],"inner":a["rail_inner"],"mirror":a["rail_mirror"],"aspect":a["rail_aspect"],"points":section_points,"line":pairs("rail_line",2),"widget":pairs("rail_line_from",4)}));
    out.insert("ngon".into(),json!(polygon.iter().zip(raw_polygon).map(|(p,r)|json!({"co":p["co"],"rounding":p["rounding"],"profile":profile(&r,"profile"),"smooth":p["smooth"],"raw":r})).collect::<Vec<_>>()));
    out.insert(
        "legacy_hollow".into(),
        attr(raw, "lathe_hollow", Value::Null),
    );
    serde_json::from_value(Value::Object(out)).unwrap()
}
fn policy() -> Value {
    json!({"dimensions":{"min_half":0.001,"screw_min_half":0.000001},"collapsed_span":1e-9,"cage_floor":0.1,"triangle_angles":[5,175]})
}
fn destination(value: &Value) -> Value {
    json!({"center":value[0],"half_extents":value[1]})
}

fn is_path(kind: &str) -> bool {
    matches!(kind, "OUTLINE" | "TUBE" | "LATHE" | "RAIL")
}
fn sweep(kind: &str) -> bool {
    matches!(kind, "TUBE" | "RAIL")
}
fn fill_request(case: &Value) -> FieldSwitch {
    let src = case["requested"]["src"].as_str().unwrap();
    let target = case["requested"]["target"].as_str().unwrap();
    let phase = &case["expected"]["after_type"];
    let state = phase_state(phase);
    let owner = case["input"]["data"]["mem"]
        .get("points_owner")
        .and_then(Value::as_str)
        .or_else(|| if is_path(src) { Some(src) } else { None });
    let min_points = if target == "OUTLINE" { 3 } else { 2 };
    let reuse = owner.is_some_and(|o| o == target || (sweep(o) && sweep(target)))
        && state.path.points.len() >= min_points;
    let mut request = json!({"op":"FILL","state":state,"source":src,"source_section":case["input"]["source"]["rail_shape"],"destination":destination(&case["input"]["fill_box"]),"reuse_path":reuse,"storage":"BLENDER_F32","policy":policy()});
    if !reuse {
        let key = if sweep(target) { "SWEEP" } else { target };
        if let Some(kept) = case["input"]["data"]["stash"].get(key) {
            if kept["points"].as_array().unwrap().len() >= min_points {
                let mut restored =
                    json!({"points":kept["points"],"cyclic":attr(kept,"cyclic",json!(false))});
                if sweep(target) {
                    restored["radius"] = attr(kept, "radius", json!(state.tube_radius));
                }
                request["restored"] = restored;
            }
        }
    }
    serde_json::from_value(request).unwrap()
}
fn compare(actual: &Value, expected: &Value, path: &str, words: bool) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            if words {
                assert_eq!(
                    (a as f32).to_bits(),
                    (b as f32).to_bits(),
                    "{path}: {a:?} != {b:?}"
                );
            } else {
                assert!(
                    (a - b).abs() <= 2e-12 * b.abs().max(1.0),
                    "{path}: {a:?} != {b:?}"
                );
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path} length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                compare(a, b, &format!("{path}/{i}"), words);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path} keys"
            );
            for (k, a) in a {
                compare(a, &b[k], &format!("{path}/{k}"), words);
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}
fn publish(raw: &Value, packet: &Value, expected: &Value) -> Value {
    let mut raw = raw.clone();
    for key in packet["remove"].as_array().unwrap() {
        raw.as_object_mut().unwrap().remove(key.as_str().unwrap());
    }
    for (key, value) in packet["writes"].as_object().unwrap() {
        raw[key] = if key == "lathe_source" && value.is_string() {
            json!(match value.as_str().unwrap() {
                "POINTS" => 0,
                "RING" => 1,
                "BALL" => 2,
                _ => panic!("unknown source"),
            })
        } else if key == "tube_cyclic" && value.is_boolean() && raw[key].is_number() {
            // Preserve an existing integer Boolean ID-property container.
            json!(i32::from(value.as_bool().unwrap()))
        } else if value.is_number()
            && expected["raw"][key].is_number()
            && expected["raw"][key] == expected["rna"]["attributes"][key]
        {
            // The service returns validated setter arguments. Blender owns
            // scalar ID-property coercion; the capture distinguishes final
            // f32 scalar storage from its ten retained f64 scalar writes.
            json!(f64::from(value.as_f64().unwrap() as f32))
        } else {
            value.clone()
        };
    }
    raw
}

#[test]
fn real_rna_boxes_and_complete_fits_preserve_frozen_storage_words() {
    let fixture = exact_fixture_json(include_str!("fixtures/field_switch_v1.json"));
    assert_eq!(fixture["transition_cases"].as_array().unwrap().len(), 41);
    let mut failures = vec![];
    for case in fixture["transition_cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let checked = std::panic::catch_unwind(|| {
            let state = phase_state(&case["input"]["before"]);
            let measured = apply(
                serde_json::from_value(json!({"op":"BOX","state":state,"policy":policy()}))
                    .unwrap(),
            )
            .unwrap();
            compare(
                &measured,
                &destination(&case["input"]["drawn_box"]),
                &format!("{id}/box"),
                false,
            );
            let packet = apply(fill_request(case)).unwrap();
            let result = publish(
                &case["expected"]["after_type"]["raw"],
                &packet,
                &case["expected"]["after_fill"],
            );
            compare(
                &result,
                &case["expected"]["after_fill"]["raw"],
                &format!("{id}/raw"),
                false,
            );
            // Real RNA reads all declared float properties as f32. Check
            // those physical storage words independently of raw f64 writes.
            for (key, value) in packet["writes"].as_object().unwrap() {
                if matches!(
                    key.as_str(),
                    "tube_points"
                        | "ngon_verts"
                        | "lathe_source"
                        | "tube_active_point"
                        | "ngon_active_vertex"
                        | "tube_cyclic"
                ) {
                    continue;
                }
                if let Some(expected) = case["expected"]["after_fill"]["rna"]["attributes"].get(key)
                {
                    if value.is_number() || value.is_array() {
                        compare(value, expected, &format!("{id}/RNA/{key}"), true);
                    }
                }
            }
            for (key, view) in [("tube_points", "points"), ("ngon_verts", "polygon")] {
                if let Some(rows) = packet["writes"].get(key).and_then(Value::as_array) {
                    for (i, row) in rows.iter().enumerate() {
                        for (name, value) in row.as_object().unwrap() {
                            if matches!(name.as_str(), "kind" | "profile") {
                                continue;
                            }
                            if let Some(expected) =
                                case["expected"]["after_fill"]["rna"][view][i].get(name)
                            {
                                if value.is_number() || value.is_array() {
                                    compare(
                                        value,
                                        expected,
                                        &format!("{id}/RNA/{key}/{i}/{name}"),
                                        true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        });
        if checked.is_err() {
            failures.push(id.to_owned());
        }
    }
    assert!(
        failures.is_empty(),
        "failed frozen transitions: {failures:?}"
    );
}

fn base_state() -> Value {
    let fixture = exact_fixture_json(include_str!("fixtures/field_switch_v1.json"));
    json!(phase_state(
        &fixture["transition_cases"][0]["input"]["before"]
    ))
}

fn section_bevel(kind: &str, lathe: &Value) -> bool {
    matches!(kind, "OBLONG" | "TRAPEZOID" | "PRISM" | "SECTION")
        || (kind == "LATHE" && lathe != "POINTS")
}
#[test]
fn real_rna_carry_parameters_match_every_captured_pre_write_stage() {
    let fixture = exact_fixture_json(include_str!("fixtures/field_switch_v1.json"));
    for case in fixture["transition_cases"].as_array().unwrap() {
        let src = case["requested"]["src"].as_str().unwrap();
        let target = case["requested"]["target"].as_str().unwrap();
        let source = &case["input"]["source"];
        let choices = &case["requested"]["writes"];
        let target_lathe = choices
            .get("lathe_source")
            .unwrap_or(&source["lathe_source"]);
        let polygon = src == "PRISM"
            || (matches!(src, "SECTION" | "RAIL" | "LATHE")
                && source["rail_shape"] == "POLYGON"
                && (src != "LATHE" || source["lathe_source"] != "POINTS"));
        let request = json!({"op":"CARRY","state":phase_state(&case["input"]["before"]),"source":src,"target":target,"source_bevel":section_bevel(src,&source["lathe_source"]),"target_bevel":section_bevel(target,target_lathe),"source_polygon":polygon,"target_polygon":choices.get("rail_shape").is_some_and(|v|v=="POLYGON"),"taper":case["input"]["data"]["mem"].get("taper")});
        let packet = apply(serde_json::from_value(request).unwrap()).unwrap();
        let result = publish(
            &case["input"]["before"]["raw"],
            &packet,
            &case["expected"]["after_pre"],
        );
        // Catalog choices and lazy resource creation observed by Blender
        // belong to the client; this service owns the numeric carry writes.
        for key in packet["writes"].as_object().unwrap().keys() {
            if choices.get(key).is_none() {
                compare(
                    &result[key],
                    &case["expected"]["after_pre"]["raw"][key],
                    &format!("{}/carry/{key}", case["id"]),
                    false,
                );
            }
        }
    }
}

#[test]
fn old_independent_headless_switches_keep_all_49_numeric_write_contracts() {
    let fixture = exact_fixture_json(include_str!("fixtures/field_switch_headless_c8.json"));
    assert_eq!(fixture["cases"].as_array().unwrap().len(), 49);
    let base = base_state();
    for (i, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let mut state = base.clone();
        for (key, value) in case["values"].as_object().unwrap() {
            if key == "rail_shape" {
                state["section"]["kind"] = value.clone();
            } else if key == "rail_sides" {
                state["section"]["sides"] = value.clone();
            } else if state.get(key).is_some() {
                state[key] = value.clone();
            }
        }
        state["primitive_type"] = case["target"].clone();
        state["raw_array_types"] = json!({});
        for key in ["infill_cell_size", "infill_wall"] {
            if let Some(value) = case["raw"].get(key) {
                state[key] = value.clone();
            }
        }
        let packet=apply(serde_json::from_value(json!({"op":"FILL","state":state,"source":case["source"],"source_section":case["source_metadata"]["rail_shape"],"destination":destination(&case["box"]),"reuse_path":false,"policy":policy(),"storage":"F64","infill_policy":{"minimum_cell":0.0001,"cell_fraction":0.5,"wall_fraction":0.1}})).unwrap()).unwrap();
        let mut result = case["raw"].clone();
        for (key, value) in packet["writes"].as_object().unwrap() {
            result[key] = value.clone();
        }
        compare(
            &result,
            &case["expected_raw"],
            &format!("headless/{i}"),
            false,
        );
    }
}

#[test]
fn source_descriptors_reject_wrong_types_domains_and_capacity_without_results() {
    let state = base_state();
    let box_request = |state: Value| json!({"op":"BOX","state":state,"policy":policy()});
    for key in [
        "tube_radius",
        "curve_depth",
        "rounding",
        "bevel",
        "cone_cap",
        "taper",
        "prism_sides",
    ] {
        for invalid in [json!(true), json!("1"), Value::Null] {
            let mut bad = state.clone();
            bad[key] = invalid;
            assert!(
                serde_json::from_value::<FieldSwitch>(box_request(bad)).is_err(),
                "{key}"
            );
        }
    }
    for (key, value) in [
        ("primitive_type", json!("UNKNOWN")),
        ("profile", json!(14)),
        ("bevel_profile", json!(31)),
    ] {
        let mut bad = state.clone();
        bad[key] = value;
        assert!(apply(serde_json::from_value(box_request(bad)).unwrap()).is_err());
    }
    let mut bad: FieldState = serde_json::from_value(state.clone()).unwrap();
    bad.half_extents[0] = f64::NAN;
    assert!(apply(FieldSwitch::Box {
        state: Box::new(bad),
        policy: serde_json::from_value(policy()).unwrap()
    })
    .is_err());
    let mut bad = state.clone();
    bad["raw_geometry"] = json!({"tube_radius":true,"selected":true});
    assert!(apply(serde_json::from_value(box_request(bad)).unwrap()).is_err());
    let mut valid = state.clone();
    valid["raw_geometry"] = json!({"selected":true});
    assert!(apply(serde_json::from_value(box_request(valid)).unwrap()).is_ok());
    let mut bad = state.clone();
    bad["raw_array_types"] = json!({"top":{"half_extents":"i"}});
    assert!(apply(serde_json::from_value(box_request(bad)).unwrap()).is_err());
    let mut bad = state.clone();
    bad["path"]["points"] = json!(vec![[0.0; 3]; 4097]);
    bad["path_raw"] = json!(vec![json!({"co":[0,0,0]}); 4097]);
    assert!(apply(serde_json::from_value(box_request(bad)).unwrap()).is_err());
    let mut bad = state.clone();
    bad["path"]["points"] = json!([[0, 0, 0]]);
    bad["path_raw"] = json!([{"co":[0,0,0],"radius":true,"selected":true}]);
    assert!(apply(serde_json::from_value(box_request(bad)).unwrap()).is_err());
    let mut valid = state.clone();
    valid["path"]["points"] = json!([[0, 0, 0]]);
    valid["path_raw"] = json!([{"co":[0,0,0],"selected":true}]);
    assert!(apply(serde_json::from_value(box_request(valid)).unwrap()).is_ok());
    let bad = json!({"op":"FILL","state":state,"source":"BOX","source_section":"POLYGON","destination":{"center":[0,0,0],"half_extents":[1e100,1,1]},"reuse_path":false,"policy":policy(),"storage":"BLENDER_F32"});
    assert!(apply(serde_json::from_value(bad).unwrap()).is_err());
}

#[test]
fn section_lathe_bounds_use_the_callers_small_model_unit_floor() {
    let mut state = base_state();
    state["primitive_type"] = json!("LATHE");
    state["lathe_source"] = json!("RING");
    state["section"]["kind"] = json!("RECTANGLE");
    state["section"]["aspect"] = json!(1.0);
    state["tube_radius"] = json!(2e-6);
    state["major_radius"] = json!(5e-6);
    state["bevel"] = json!(0.0);
    state["place"] = json!([0, 0, 0]);
    state["revolve_angle"] = json!(0.5);
    let mut tiny_policy = policy();
    tiny_policy["dimensions"]["min_half"] = json!(1e-9);
    let result = apply(
        serde_json::from_value(json!({"op":"TURN_BOX","state":state,
        "drawn":{"center":[0,0,0],"half_extents":[1,1,1]},"policy":tiny_policy}))
        .unwrap(),
    )
    .unwrap();
    // A square of circumradius2um has half-side sqrt(2)um; its Ring is
    // centred5um off the axis. A viewport-size floor would erase both.
    let half_side = std::f64::consts::SQRT_2 * 1e-6;
    let hx = result["half_extents"][0].as_f64().unwrap();
    let hz = result["half_extents"][2].as_f64().unwrap();
    assert!((hx - (5e-6 + half_side)).abs() < 1e-18);
    assert!((hz - half_side).abs() < 1e-18);
    assert!(hx < 1e-4 && hz < 1e-4);
}

#[test]
fn restored_rows_validate_reserved_profiles_and_every_interior_twist_before_fitting() {
    let fixture = exact_fixture_json(include_str!("fixtures/field_switch_v1.json"));
    let case = fixture["transition_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "outline/restore-sweep")
        .unwrap();
    let request = json!(fill_request(case));
    let unchanged = request.clone();
    assert!(request["restored"]["points"].as_array().unwrap().len() >= 3);
    for (field, value) in [
        ("profile", json!(14)),
        ("twist", json!(true)),
        ("twist", json!("1")),
    ] {
        let mut invalid = request.clone();
        invalid["restored"]["points"][1][field] = value;
        let result = std::panic::catch_unwind(|| apply(serde_json::from_value(invalid).unwrap()));
        assert!(result.is_ok(), "restored {field} must not panic");
        assert!(
            result.unwrap().is_err(),
            "restored {field} produced a write packet"
        );
        assert_eq!(request, unchanged);
    }
    assert!(apply(serde_json::from_value(request).unwrap()).is_ok());
}

#[test]
fn refit_refuses_missing_typed_handle_slots_without_changing_general_tail_defaults() {
    let mut state = base_state();
    state["primitive_type"] = json!("TUBE");
    state["path"] = json!({"points":[[0,0,0],[0,0,2]],"kinds":[2,2],"handles":[[],[]]});
    state["path_raw"] = json!([
        {"co":[0,0,0],"kind":2,"handle_in":[0,0,0],"handle_out":[1,0,1]},
        {"co":[0,0,2],"kind":2,"handle_in":[-1,0,-1],"handle_out":[0,0,0]}]);
    let path = serde_json::from_value(state["path"].clone()).unwrap();
    assert!(eas3l_kernel::modeling::sources::build_path(&path).is_ok());
    let request = json!({"op":"FILL","state":state,"source":"TUBE",
        "source_section":"POLYGON","destination":{"center":[0,0,0],"half_extents":[1,1,2]},
        "reuse_path":true,"policy":policy(),"storage":"F64"});
    let result =
        std::panic::catch_unwind(|| apply(serde_json::from_value(request.clone()).unwrap()));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
    // Raw handles retained while every point is Smooth remain inactive
    // metadata; the source API does not require unused typed handle arrays.
    let mut inactive = request;
    inactive["state"]["path"]["kinds"] = json!([0, 0]);
    inactive["state"]["path"]["handles"] = Value::Null;
    assert!(apply(serde_json::from_value(inactive).unwrap()).is_ok());
}
