//! Independent native profile/source fixtures; no Python or renderer dependency.
use crate::{
    compiler::compile_profile,
    document::validate_document,
    json,
    regions::{make_recipe, rebind_recipe},
    topology::build_arrangement,
};
use eas3l_model::sketch::*;
use std::f64::consts::PI;

fn circle(document: &mut Document, id: &str, center: [f64; 2], radius: f64) {
    let center_id = format!("{id}:center");
    document.points.push(Point {
        id: center_id.clone(),
        position: center,
        role: "authored".into(),
    });
    document.entities.push(Entity::Circle {
        id: id.into(),
        center: center_id,
        radius,
        construction: false,
    });
}
fn leaf(id: &str, source: &str) -> Operation {
    Operation {
        id: id.into(),
        kind: OperationKind::Circle,
        inputs: vec![],
        sources: vec![source.into()],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    }
}
fn difference_model() -> Model {
    let mut model = Model::new("annulus");
    model.document.domain = Domain {
        minimum: [-10.0; 2],
        maximum: [10.0; 2],
    };
    circle(&mut model.document, "outer", [0.0; 2], 4.0);
    circle(&mut model.document, "inner", [0.0; 2], 2.0);
    model.operations = vec![
        leaf("disk", "outer"),
        leaf("cut", "inner"),
        Operation {
            id: "result".into(),
            kind: OperationKind::Difference,
            inputs: vec!["disk".into(), "cut".into()],
            sources: vec![],
            rings: vec![],
            recipe: None,
            blend_width: 0.0,
        },
    ];
    model.output_id = Some("result".into());
    model
}
#[test]
fn annulus_exact_distance_holes_and_bounds() {
    let model = difference_model();
    let profile = compile_profile(&model, None).unwrap();
    assert_eq!(profile.source_ids, vec!["outer", "inner"]);
    assert_eq!(
        profile.program.contributors(),
        &["outer".to_string(), "inner".to_string()]
    );
    let region = profile.region.as_ref().unwrap();
    assert!((region.area() - 12.0 * PI).abs() < 1e-9);
    assert_eq!(region.loops.len(), 2);
    assert_eq!(profile.bounds, Some(([-4.0; 2], [4.0; 2])));
    for (p, want) in [
        ([0.0, 0.0], 2.0),
        ([3.0, 0.0], -1.0),
        ([5.0, 0.0], 1.0),
        ([2.0, 0.0], 0.0),
    ] {
        assert!((profile.evaluate(p).unwrap() - want).abs() < 1e-10);
    }
}
#[test]
fn identical_difference_has_no_zero_contact_surface() {
    let mut model = difference_model();
    model.operations.pop();
    model.operations.truncate(1);
    model.operations.push(Operation {
        id: "empty".into(),
        kind: OperationKind::Difference,
        inputs: vec!["disk".into(), "disk".into()],
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    });
    model.output_id = Some("empty".into());
    let profile = compile_profile(&model, None).unwrap();
    assert!(profile.is_empty());
    assert_eq!(profile.bounds, None);
    assert_eq!(profile.evaluate([4.0, 0.0]).unwrap(), f64::INFINITY);
    assert_eq!(profile.evaluate_fast([4.0, 0.0]).unwrap(), 0.0);
}
#[test]
fn smooth_output_keeps_ordered_native_bound_program() {
    let mut model = difference_model();
    model.operations[2].kind = OperationKind::SmoothDifference;
    model.operations[2].blend_width = 0.5;
    let profile = compile_profile(&model, None).unwrap();
    assert!(profile.region.is_none());
    assert_eq!(
        profile.evaluate([3.0, 0.0]).unwrap(),
        profile.evaluate_fast([3.0, 0.0]).unwrap()
    );
}
#[test]
fn domain_clipping_is_resolved_material_boundary() {
    let mut model = Model::new("clipped");
    model.document.domain = Domain {
        minimum: [-2.0, -1.0],
        maximum: [2.0, 1.0],
    };
    circle(&mut model.document, "disk", [0.0; 2], 5.0);
    model.operations.push(leaf("result", "disk"));
    model.output_id = Some("result".into());
    let p = compile_profile(&model, None).unwrap();
    assert!((p.region.as_ref().unwrap().area() - 8.0).abs() < 1e-10);
    assert_eq!(p.evaluate([0.0; 2]).unwrap(), -1.0);
    assert_eq!(p.evaluate([3.0, 0.0]).unwrap(), 1.0);
}
#[test]
fn tangent_nested_and_disjoint_cells_do_not_create_phantom_faces() {
    let mut d = Document::new("tangent");
    d.domain = Domain {
        minimum: [-10.0; 2],
        maximum: [10.0; 2],
    };
    circle(&mut d, "a", [0.0; 2], 5.0);
    circle(&mut d, "b", [4.0, 0.0], 1.0);
    let arrangement = build_arrangement(&d, None).unwrap();
    assert_eq!(arrangement.cells.len(), 3);
    assert!(
        (arrangement
            .cells
            .iter()
            .map(|c| c.region.area())
            .sum::<f64>()
            - 400.0)
            .abs()
            < 1e-8
    );
    assert!(arrangement.pick([5.0, 0.0]).is_err());
    d.entities.clear();
    d.points.clear();
    circle(&mut d, "left", [-2.0, 0.0], 2.0);
    circle(&mut d, "right", [2.0, 0.0], 2.0);
    let arrangement = build_arrangement(&d, None).unwrap();
    assert_eq!(arrangement.cells.len(), 3);
    assert!(
        (arrangement
            .cells
            .iter()
            .map(|c| c.region.area())
            .sum::<f64>()
            - 400.0)
            .abs()
            < 1e-8
    );
}
#[test]
fn recipe_uses_source_continuation_and_rejects_split() {
    let mut d = Document::new("picked");
    circle(&mut d, "round", [0.0; 2], 4.0);
    let arrangement = build_arrangement(&d, None).unwrap();
    let cell = arrangement.pick([0.0; 2]).unwrap().unwrap();
    let recipe = make_recipe(&arrangement, cell, "kept").unwrap();
    let saved = json::to_json(&recipe).unwrap();
    let recipe = json::from_json::<RegionRecipe>(&saved).unwrap();
    d.revision += 1;
    d.points[0].position = [2.0, 1.0];
    let moved = build_arrangement(&d, None).unwrap();
    assert!((rebind_recipe(&recipe, &moved).unwrap().region.area() - 16.0 * PI).abs() < 1e-8);
    d.points.extend([
        Point {
            id: "p".into(),
            position: [2.0, -5.0],
            role: "authored".into(),
        },
        Point {
            id: "q".into(),
            position: [2.0, 5.0],
            role: "authored".into(),
        },
    ]);
    d.entities.push(Entity::Line {
        id: "split".into(),
        start: "p".into(),
        end: "q".into(),
        construction: false,
        extension: "infinite_support".into(),
    });
    let split = build_arrangement(&d, None).unwrap();
    assert_eq!(
        rebind_recipe(&recipe, &split).unwrap_err().code,
        "RegionAmbiguous"
    );
}
#[test]
fn strict_source_json_rejects_duplicates_unknowns_nonfinite_and_bool_numbers() {
    let d = Document::new("json");
    let text = json::to_json(&d).unwrap();
    assert_eq!(json::from_json::<Document>(&text).unwrap(), d);
    validate_document(&d).unwrap();
    for text in [
        "{\"id\":1,\"id\":2}",
        "{\"nested\":{\"id\":1,\"id\":2}}",
        "{\"x\":NaN}",
        "{\"x\":1e400}",
    ] {
        assert!(json::from_json::<Document>(text).is_err());
    }
    let mut packet = serde_json::to_value(&d).unwrap();
    packet["drawing_axis_angle"] = true.into();
    assert!(json::from_json::<Document>(&packet.to_string()).is_err());
    packet["drawing_axis_angle"] = 0.0.into();
    packet["unknown"] = 1.into();
    assert!(json::from_json::<Document>(&packet.to_string()).is_err());
}

#[test]
fn explicit_source_values_reject_nonfinite_and_nonpositive_radii() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(crate::document::validate_point(&Point {
            id: "p".into(),
            position: [value, 0.0],
            role: "authored".into()
        })
        .is_err());
        assert!(crate::document::validate_entity_value(&Entity::Circle {
            id: "c".into(),
            center: "p".into(),
            radius: value,
            construction: false
        })
        .is_err());
    }
    for radius in [0.0, -1.0] {
        assert!(crate::document::validate_entity_value(&Entity::Circle {
            id: "c".into(),
            center: "p".into(),
            radius,
            construction: false
        })
        .is_err());
    }
}

#[test]
fn saved_source_json_preserves_finite_float64_bits() {
    let values = [
        -7.347880794884119e-16,
        7.347880794884119e-16,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-300,
        1e300,
        f64::MAX / 4.0,
        -0.0,
        0.0,
        std::f64::consts::PI,
    ];
    let mut document = Document::new("float64");
    for (i, value) in values.into_iter().enumerate() {
        document.points.push(Point {
            id: format!("p{i}"),
            position: [value, -value],
            role: "authored".into(),
        });
    }
    crate::document::validate_document(&document).unwrap();
    let loaded: Document = json::from_json(&json::to_json(&document).unwrap()).unwrap();
    for (before, after) in document.points.iter().zip(loaded.points) {
        for axis in 0..2 {
            assert_eq!(
                before.position[axis].to_bits(),
                after.position[axis].to_bits(),
                "source scalar changed on JSON roundtrip"
            );
        }
    }
}

#[test]
fn raw_source_json_preserves_integer_kinds_and_rejects_hidden_duplicates() {
    let values: serde_json::Value =
        json::from_json("[18446744073709551615,-9223372036854775808,-0,-0.0,1.0,1e0,true,null]")
            .unwrap();
    assert_eq!(values[0].as_u64(), Some(u64::MAX));
    assert_eq!(values[1].as_i64(), Some(i64::MIN));
    assert_eq!(values[2].as_f64().unwrap().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(values[3].as_f64().unwrap().to_bits(), (-0.0_f64).to_bits());
    assert!(
        values[4].is_f64() && values[5].is_f64() && values[6].is_boolean() && values[7].is_null()
    );
    for text in [
        r#"{"x":{"a":1,"\u0061":2}}"#,
        r#"[{"value":1e400}]"#,
        r#"{"x":NaN}"#,
        r#"[1,]"#,
        r#"{"x":1} trailing"#,
    ] {
        assert!(
            json::from_json::<serde_json::Value>(text).is_err(),
            "accepted {text}"
        );
    }
    let mut packet = serde_json::to_value(Document::new("schema")).unwrap();
    packet["revision"] = serde_json::Number::from_f64(1.0).unwrap().into();
    assert!(
        json::from_json::<Document>(&packet.to_string()).is_err(),
        "floating revision accepted"
    );
}

fn with_free_line(model: &mut Model, id: &str, construction: bool) {
    let (start, end) = (format!("{id}:a"), format!("{id}:b"));
    for (point, position) in [(&start, [-9.0, 8.0]), (&end, [-3.0, 8.0])] {
        model.document.points.push(Point {
            id: point.clone(),
            position,
            role: "authored".into(),
        });
    }
    model.document.entities.push(Entity::Line {
        id: id.into(),
        start,
        end,
        construction,
        extension: "none".into(),
    });
}
fn span_ids(spans: &[eas3l_sdf::field2::BoundarySpan]) -> Vec<&str> {
    spans
        .iter()
        .map(|s| s.source_id.as_deref().unwrap())
        .collect()
}
#[test]
fn only_sources_the_result_was_not_made_from_draw_whole() {
    let mut model = difference_model();
    with_free_line(&mut model, "free", false);
    let profile = compile_profile(&model, None).unwrap();
    let lone = crate::display::lone_spans(&model, Some(&profile), &[]).unwrap();
    assert_eq!(span_ids(&lone), ["free"]);
    let (low, high) = crate::display::display_bounds(Some(&profile), &lone)
        .unwrap()
        .unwrap();
    assert_eq!(low, [-9.0, -4.0], "the free line and the disk");
    assert_eq!(high, [4.0, 8.0]);
}
#[test]
fn without_a_result_every_source_draws_whole_and_a_circle_as_its_quarters() {
    let mut model = difference_model();
    with_free_line(&mut model, "free", false);
    let lone = crate::display::lone_spans(&model, None, &[]).unwrap();
    assert_eq!(
        span_ids(&lone),
        ["outer", "outer", "outer", "outer", "inner", "inner", "inner", "inner", "free"]
    );
    let (low, high) = crate::display::display_bounds(None, &lone)
        .unwrap()
        .unwrap();
    assert_eq!(low, [-9.0, -4.0]);
    assert_eq!(high, [4.0, 8.0]);
    assert_eq!(crate::display::display_bounds(None, &[]).unwrap(), None);
}
#[test]
fn a_construction_source_draws_whole_and_a_cut_source_does_not() {
    let mut model = difference_model();
    with_free_line(&mut model, "helper", true);
    // A hole outside the disk: the result is made from it and exposes none of it.
    if let Entity::Circle { .. } = &model.document.entities[1] {
        model.document.points[1].position = [8.0, 8.0];
        model.document.entities[1] = Entity::Circle {
            id: "inner".into(),
            center: "inner:center".into(),
            radius: 1.0,
            construction: false,
        };
    }
    let profile = compile_profile(&model, None).unwrap();
    assert!(profile.source_ids.iter().any(|id| id == "inner"));
    let region = profile.region.as_ref().unwrap();
    assert!(region
        .boundary()
        .all(|span| span.source_id.as_deref() == Some("outer")));
    let lone = crate::display::lone_spans(&model, Some(&profile), &[]).unwrap();
    assert_eq!(span_ids(&lone), ["helper"]);
    // Still being drawn, it draws whole, or nothing would show what is being placed.
    let lone = crate::display::lone_spans(&model, Some(&profile), &["inner".to_string()]).unwrap();
    assert_eq!(
        span_ids(&lone),
        ["inner", "inner", "inner", "inner", "helper"]
    );
}

#[test]
fn outlines_follow_each_loop_of_a_hard_result() {
    let profile = compile_profile(&difference_model(), None).unwrap();
    let outlines = crate::display::display_outlines(&profile, 0.03, 56).unwrap();
    assert_eq!(outlines.len(), 2);
    assert!(outlines.iter().all(|line| line.len() >= 205));
    for point in outlines.iter().flatten() {
        assert!(profile.evaluate(*point).unwrap().abs() < 1e-7);
    }
}
#[test]
fn a_smooth_result_outlines_its_zero_crossings() {
    let mut model = difference_model();
    model.operations[2].kind = OperationKind::SmoothDifference;
    model.operations[2].blend_width = 0.5;
    let profile = compile_profile(&model, None).unwrap();
    let outlines = crate::display::display_outlines(&profile, 0.03, 56).unwrap();
    assert!(!outlines.is_empty());
    assert!(outlines.iter().all(|line| line.len() == 2));
    assert!(outlines.iter().flatten().flatten().all(|x| x.is_finite()));
    assert!(outlines
        .iter()
        .flatten()
        .any(|p| profile.evaluate(*p).unwrap().abs() < 0.01));
}
