//! Rust counterparts of the Python assertions that read `CompiledProfile.region`, the Python view
//! of `CompiledProfile::region`, the profile's exact `BoundaryRegion`: those in
//! `tests/test_easel_workflow.py` and the one in
//! `tests/test_easel_profile_host_native.py::NativeProfileHostTests::test_smooth_and_certified_empty_outputs_bind_as_full_profile_sources`.
//!
//! Each test rebuilds the Python fixture through the same native path (`DrawingSession` then
//! `apply_drawing`, or `choose_region`, then `compile_profile`) with the same values and asserts
//! the same region values. `assertAlmostEqual(a, b, places=n)` is `almost(a, b, n)`: the difference
//! rounds to zero at `n` decimals, `|a - b| < 0.5e-n` (5e-8 at the default 7 places).
use eas3l_model::sketch::{Domain, Entity, Model, Operation, OperationKind, Plane, Point};
use eas3l_sketch::commands::{apply_drawing, choose_region, create_sketch};
use eas3l_sketch::compiler::{compile_profile, profile_packet, CompiledProfile};
use eas3l_sketch::document::{drawing_coordinates, revised_model, with_drawing_axes};
use eas3l_sketch::interaction::{DrawingKind, DrawingSession};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// `assertAlmostEqual(a, b, places=places)`.
fn almost(a: f64, b: f64, places: i32) {
    assert!(
        (a - b).abs() < 0.5 * 10f64.powi(-places),
        "{a} is not {b} to {places} places"
    );
}

/// `draw` of `tests/test_easel_workflow.py`: the tool's two confirmed positions, then the command.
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

/// `plate` of `tests/test_easel_workflow.py`: a rectangle from (-5, -5) to (5, 5).
fn plate() -> Model {
    draw(
        &create_sketch("front", "Sketch", None, None).unwrap(),
        DrawingKind::Rectangle,
        [[-5.0, -5.0], [5.0, 5.0]],
        "square",
        "UNION",
    )
}

/// `tests/test_easel_workflow.py::MaterialWorkflowTests::test_rectangle_circle_difference_then_union_keeps_sources`
///
/// Only its region assertion; the rest of the test never read the region.
#[test]
fn rectangle_circle_difference_then_union_keeps_sources() {
    let cut = draw(
        &plate(),
        DrawingKind::Circle,
        [[0.0, 0.0], [2.0, 0.0]],
        "circle",
        "DIFFERENCE",
    );
    let result = compile_profile(&cut, None).unwrap();
    almost(result.region.as_ref().unwrap().area(), 100.0 - 4.0 * PI, 7);
}

/// `tests/test_easel_workflow.py::MaterialWorkflowTests::test_identical_difference_has_no_contact_surface`
///
/// Only its region assertion and the two it stands beside (`is_empty`, the infinite distance).
#[test]
fn identical_difference_has_no_contact_surface() {
    let sketch = draw(
        &create_sketch("front", "Sketch", None, None).unwrap(),
        DrawingKind::Circle,
        [[0.0, 0.0], [2.0, 0.0]],
        "a",
        "UNION",
    );
    let output = sketch.output_id.clone().unwrap();
    let mut candidate = sketch.clone();
    candidate.operations.push(Operation {
        id: "empty".into(),
        kind: OperationKind::Difference,
        inputs: vec![output.clone(), output],
        sources: Vec::new(),
        rings: Vec::new(),
        recipe: None,
        blend_width: 0.0,
    });
    candidate.output_id = Some("empty".into());
    let sketch = revised_model(&sketch, candidate).unwrap();
    let profile = compile_profile(&sketch, None).unwrap();
    assert!(profile.is_empty());
    assert_eq!(profile.region.as_ref().unwrap().boundary().count(), 0);
    assert_eq!(profile.evaluate([2.0, 0.0]).unwrap(), f64::INFINITY);
}

/// `tests/test_easel_workflow.py::MaterialWorkflowTests::test_final_domain_clip_and_portable_packet`
///
/// The region area, and the packet's `exposed_region` that the Python read through
/// `profile.to_packet()` (`profile_packet`, which the Python dumped to JSON with `allow_nan=False`).
#[test]
fn final_domain_clip_and_portable_packet() {
    let mut small = Model::new("small");
    small.document.domain = Domain {
        minimum: [-2.0, -1.0],
        maximum: [2.0, 1.0],
    };
    let sketch = draw(
        &small,
        DrawingKind::Circle,
        [[0.0, 0.0], [5.0, 0.0]],
        "circle",
        "UNION",
    );
    let profile = compile_profile(&sketch, None).unwrap();
    almost(profile.region.as_ref().unwrap().area(), 8.0, 7);
    let packet: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&profile_packet(&profile).unwrap()).unwrap())
            .unwrap();
    assert_eq!(packet["sketch_id"], sketch.id());
    assert_eq!(packet["guarantee"], "EXACT_DISTANCE");
    assert!(!packet["exposed_region"]["loops"]
        .as_array()
        .expect("loops")
        .is_empty());
}

fn point(id: &str, x: f64, y: f64, role: &str) -> Point {
    Point {
        id: id.into(),
        position: [x, y],
        role: role.into(),
    }
}

/// `LineEntity` with the Python default extension, `infinite_support`.
fn line(id: &str, start: &str, end: &str) -> Entity {
    Entity::Line {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        construction: false,
        extension: "infinite_support".into(),
    }
}

/// `tests/test_easel_workflow.py::MaterialWorkflowTests::test_automatic_triangle_to_circular_cap`
///
/// The two region areas, with the sign checks and the point count of the same test.
#[test]
fn automatic_triangle_to_circular_cap() {
    let mut cap_sketch = Model::new("cap");
    cap_sketch.document.domain = Domain {
        minimum: [-50.0, 0.0],
        maximum: [50.0, 60.0],
    };
    cap_sketch.document.points = vec![
        point("B", -20.0, 10.0, "authored"),
        point("A", 0.0, 35.0, "authored"),
        point("C", 20.0, 10.0, "authored"),
    ];
    cap_sketch.document.entities = vec![line("L1", "B", "A"), line("L2", "A", "C")];
    let triangle = choose_region(&cap_sketch, [0.0, 15.0], "triangle", None, true)
        .unwrap()
        .model;
    almost(
        compile_profile(&triangle, None)
            .unwrap()
            .region
            .as_ref()
            .unwrap()
            .area(),
        980.0,
        7,
    );
    // `replace(triangle.document, points=(.., O), entities=(.., arc))`, then `triangle.revised(..)`.
    let mut candidate = triangle.clone();
    candidate
        .document
        .points
        .push(point("O", 0.0, -11.0, "implicit_center"));
    candidate.document.entities.push(Entity::Arc {
        id: "arc".into(),
        start: "B".into(),
        end: "C".into(),
        center: "O".into(),
        clockwise: true,
        construction: false,
        extension: "tangent_rays".into(),
    });
    let revised = revised_model(&triangle, candidate).unwrap();
    let cap = choose_region(&revised, [0.0, 25.0], "cap-result", None, true)
        .unwrap()
        .model;
    let result = compile_profile(&cap, None).unwrap();
    almost(result.region.as_ref().unwrap().area(), 279.988273697, 7);
    assert!(result.evaluate([0.0, 25.0]).unwrap() < 0.0);
    assert!(result.evaluate([0.0, 15.0]).unwrap() > 0.0);
    assert_eq!(cap.document.points.len(), 4);
}

/// `tests/test_easel_workflow.py::MaterialWorkflowTests::test_draw_rectangle_in_rotated_datum_then_solve_it`
///
/// Only its region assertion (the constraint datum angles and `validate_model` never read it).
#[test]
fn draw_rectangle_in_rotated_datum_then_solve_it() {
    let model = create_sketch("rotated", "Sketch", None, None).unwrap();
    let mut candidate = model.clone();
    candidate.document = with_drawing_axes(&model.document, PI / 4.0).unwrap();
    let model = revised_model(&model, candidate).unwrap();
    let opposite = drawing_coordinates(&model.document, [6.0, 4.0], false).unwrap();
    let rectangle = draw(
        &model,
        DrawingKind::Rectangle,
        [[0.0, 0.0], opposite],
        "r",
        "UNION",
    );
    almost(
        compile_profile(&rectangle, None)
            .unwrap()
            .region
            .as_ref()
            .unwrap()
            .area(),
        24.0,
        8,
    );
}

/// `selected` of `tests/test_easel_profile_sources_native.py`: an outer circle of radius 2 and an
/// inner one of radius `inner`, combined by `kind`. An inner radius of 2 aliases the outer entity
/// (A-A; distinct coincident authored spans are outside the sketch topology contract).
fn selected(
    kind: OperationKind,
    inner: f64,
    width: f64,
    domain: f64,
    plane: Option<Plane>,
) -> CompiledProfile {
    let mut model = Model::new("profile-source-consumer");
    if let Some(plane) = plane {
        model.document.plane = plane;
    }
    model.document.domain = Domain {
        minimum: [-domain; 2],
        maximum: [domain; 2],
    };
    model.document.drawing_axis_angle = 0.7;
    model
        .document
        .points
        .push(point("center", 0.0, 0.0, "authored"));
    for (id, radius) in [("outer", 2.0), ("inner", inner)] {
        if id == "inner" && inner == 2.0 {
            continue;
        }
        model.document.entities.push(Entity::Circle {
            id: id.into(),
            center: "center".into(),
            radius,
            construction: false,
        });
    }
    let leaf = |id: &str, source: &str| Operation {
        id: id.into(),
        kind: OperationKind::Circle,
        inputs: Vec::new(),
        sources: vec![source.into()],
        rings: Vec::new(),
        recipe: None,
        blend_width: 0.0,
    };
    model.operations.push(leaf("outer", "outer"));
    model
        .operations
        .push(leaf("inner", if inner == 2.0 { "outer" } else { "inner" }));
    model.operations.push(Operation {
        id: "selected".into(),
        kind,
        inputs: vec!["outer".into(), "inner".into()],
        sources: Vec::new(),
        rings: Vec::new(),
        recipe: None,
        blend_width: width,
    });
    model.output_id = Some("selected".into());
    compile_profile(&model, None).unwrap()
}

/// `tests/test_easel_profile_host_native.py::NativeProfileHostTests::test_smooth_and_certified_empty_outputs_bind_as_full_profile_sources`
///
/// A smooth operation's profile has no exact region (`assertIsNone(profile.region)`); the
/// certified-empty difference of a circle with itself has one, and it is empty.
#[test]
fn smooth_and_certified_empty_outputs_bind_as_full_profile_sources() {
    let smooth = selected(OperationKind::SmoothUnion, 2.0, 1e-6, 5.0, None);
    assert!(smooth.region.is_none());
    let empty = selected(OperationKind::Difference, 2.0, 0.0, 5.0, None);
    let region = empty
        .region
        .as_ref()
        .expect("certified empty keeps its region");
    assert!(region.is_empty());
    assert_eq!(region.boundary().count(), 0);
    assert!(empty.is_empty());
}
