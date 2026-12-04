//! Rust counterpart of
//! `tests/test_easel_rust2d.py::RustSketchBoundaryTests::test_native_extrusion_matches_frozen_oracle_on_a_rotated_plane`.
//!
//! The Python test built the `frozen_model` sketch (a 12 x 8 plate with a radius-3 hole at
//! (2, 0)), moved it onto the plane origin (10, 20, 30) / x (0, 1, 0) / y (0, 0, 1),
//! extruded it through the facade and through the frozen pure-Python oracle
//! (`tests/oracles/easel2d/extrusion.py`) and compared the two. Rust cannot run the oracle, so
//! its outputs are frozen in `tests/fixtures/easel2d_oracle_extrusion_v1.json` (the header
//! records how). This file rebuilds the sketch through the same native commands
//! (`DrawingSession`, `apply_drawing`), extrudes the way `NativeSketchProfile.extrude` does
//! (`Extrusion2::new` over the profile's program, exact region and sketch plane) and compares
//! `Extrusion2::evaluate_many` with the frozen values at the Python tolerance
//! (`atol=1e-8, rtol=1e-10`), with the guarantee for each rounding.

use eas3l_model::sketch::{Model, Plane};
use eas3l_sdf::field2::{DistanceGuarantee, Extrusion2};
use eas3l_sketch::commands::{apply_drawing, create_sketch};
use eas3l_sketch::compiler::compile_profile;
use eas3l_sketch::document::{placed, plane, revised_model};
use eas3l_sketch::interaction::{DrawingKind, DrawingSession};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

const FIXTURE: &str = include_str!("fixtures/easel2d_oracle_extrusion_v1.json");

/// `tests/test_easel_rust2d.py::frozen_model` drawing step: the tool's two confirmed positions,
/// then the command with the given identity and Boolean operation.
fn draw(
    model: &Model,
    kind: DrawingKind,
    positions: [[f64; 2]; 2],
    key: &str,
    boolean: &str,
) -> Model {
    let mut tool = DrawingSession::new(kind, Arc::new(model.document.clone()), &[]).unwrap();
    for position in positions {
        tool.confirm(Some(position), None).unwrap();
    }
    let intent = tool.intent.expect("actual drawing tool did not complete");
    apply_drawing(model, &intent, key, boolean, None, &BTreeMap::new())
        .unwrap()
        .model
}

/// `frozen_model` of the Python test: plate (-6,-4)-(6,4) UNION, circle (2,0) through (5,0) DIFFERENCE.
fn frozen_model() -> Model {
    let value = create_sketch("migration-parity", "Sketch", None, None).unwrap();
    let value = draw(
        &value,
        DrawingKind::Rectangle,
        [[-6.0, -4.0], [6.0, 4.0]],
        "plate",
        "UNION",
    );
    draw(
        &value,
        DrawingKind::Circle,
        [[2.0, 0.0], [5.0, 0.0]],
        "circle",
        "DIFFERENCE",
    )
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn triple(value: &Value) -> [f64; 3] {
    let v = numbers(value);
    [v[0], v[1], v[2]]
}

fn guarantee_name(guarantee: DistanceGuarantee) -> String {
    serde_json::to_value(guarantee)
        .unwrap()
        .as_str()
        .unwrap()
        .to_string()
}

/// tests/test_easel_rust2d.py::RustSketchBoundaryTests::test_native_extrusion_matches_frozen_oracle_on_a_rotated_plane
#[test]
fn native_extrusion_matches_frozen_oracle_on_a_rotated_plane() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(fixture["format"], "EASEL2D_EXTRUSION_ORACLE_V1");
    // The Python test's `atol=1e-8, rtol=1e-10`, as the header records it.
    let (atol, rtol) = (1e-8, 1e-10);
    assert_eq!(fixture["capture"]["tolerance"]["atol"], atol);
    assert_eq!(fixture["capture"]["tolerance"]["rtol"], rtol);

    // The test's rotated plane: `frozen.revised(document=replace(document, plane=OldFrame(..)))`.
    let target = Plane {
        origin: [10.0, 20.0, 30.0],
        x_axis: [0.0, 1.0, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    assert_eq!(triple(&fixture["plane"]["origin"]), target.origin);
    assert_eq!(triple(&fixture["plane"]["x_axis"]), target.x_axis);
    assert_eq!(triple(&fixture["plane"]["y_axis"]), target.y_axis);
    let model = frozen_model();
    let mut candidate = model.clone();
    candidate.document = placed(&model.document, target.clone()).unwrap();
    let model = revised_model(&model, candidate).unwrap();
    let profile = compile_profile(&model, None).unwrap();

    // The oracle profile the extrusion rests on.
    let expected_profile = &fixture["profile"];
    assert_eq!(profile.output_id, expected_profile["output_id"]);
    assert_eq!(
        guarantee_name(profile.guarantee()),
        expected_profile["guarantee"].as_str().unwrap()
    );
    assert_eq!(profile.is_empty(), expected_profile["is_empty"]);
    assert_eq!(
        profile.source_ids,
        expected_profile["source_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    );

    // The Python points: (10 + z, 20 + x, 30 + y) for z outer, (x, y) inner.
    let mut points = Vec::new();
    for z in [-1.0, 0.0, 1.0, 3.0, 6.0, 7.0] {
        for (x, y) in [(0.0, 0.0), (2.0, 0.0), (7.0, 5.0), (-3.0, 1.0)] {
            points.push([10.0 + z, 20.0 + x, 30.0 + y]);
        }
    }
    let frozen_points: Vec<[f64; 3]> = fixture["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(triple)
        .collect();
    assert_eq!(frozen_points, points);
    assert_eq!(points.len(), 24);

    let cases = fixture["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 2);
    for (name, rounding) in [("0.0", 0.0), ("0.4", 0.4)] {
        let frozen = &cases[name];
        assert_eq!(frozen["cap_rounding"], rounding, "{name}");
        // `ExtrudedProfile(profile, 6, cap_rounding=rounding)`, offset 0.
        assert_eq!(fixture["depth"], 6.0);
        assert_eq!(fixture["offset"], 0.0);
        let result = Extrusion2::new(
            profile.program.clone(),
            profile.region.clone(),
            plane(&profile.model.document.plane).unwrap(),
            6.0,
            0.0,
            rounding,
        )
        .unwrap();
        assert_eq!(
            guarantee_name(result.guarantee()),
            frozen["guarantee"].as_str().unwrap(),
            "rounding {name}"
        );
        let expected = numbers(&frozen["values"]);
        let actual = result.evaluate_many(&points).unwrap();
        assert_eq!(actual.len(), expected.len(), "rounding {name}");
        for (i, (a, d)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - d).abs() <= atol + rtol * d.abs(),
                "rounding {name} point {i} {:?}: {a} is not close to {d}",
                points[i]
            );
        }
    }
}
