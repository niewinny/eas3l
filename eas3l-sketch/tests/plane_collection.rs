//! Rust counterparts of `tests/test_easel_sources.py::PlaneAndCollectionTests`.
//!
//! The Python tests reached `SketchDocument.placed`, `with_drawing_axes`,
//! `drawing_to_local`, `local_to_drawing`, `moved_point`, `source_geometry` and
//! `SketchCollection` (`activate`, `with_sketch`, the duplicate and missing-active
//! refusals) through `integrations/easel/kernel/document.py`, the
//! `NativeSketchDocument` methods and the `sketch_collection_*` /
//! `sketch_validate_collection` bindings in `py_sketch_profile.rs`. These tests call
//! the functions in `eas3l_sketch::document` those bindings call, on the Python
//! file's `fixture()` rebuilt value for value. `assertAlmostEqual` (7 places) is
//! `< 5e-8` here.
//!
//! The Python tests also assert `assertIs`: the facade hands back the same Python
//! tuples, or the same `SketchDocument`, when nothing changed. That identity is a
//! Python caching layer (`_DOCUMENT_VIEWS`); the contract Rust holds is value
//! equality, with the revision left alone when the edit changes nothing.
use eas3l_model::sketch::{Collection, Document, Domain, Entity, Plane, Point};
use eas3l_sketch::document::{
    collection_activate, collection_with, drawing_coordinates, moved_point, placed, plane,
    source_geometry, validate_collection, validate_document, with_drawing_axes, SourceGeometry,
};
use std::f64::consts::PI;

fn point(id: &str, position: [f64; 2], role: &str) -> Point {
    Point {
        id: id.into(),
        position,
        role: role.into(),
    }
}

fn line(id: &str, start: &str, end: &str) -> Entity {
    Entity::Line {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        construction: false,
        extension: "infinite_support".into(),
    }
}

/// `fixture(arc=...)` of `tests/test_easel_sources.py`.
fn fixture(arc: bool) -> Document {
    let mut document = Document::new("front");
    document.domain = Domain {
        minimum: [-50.0, 0.0],
        maximum: [50.0, 60.0],
    };
    document.points = vec![
        point("B", [-20.0, 10.0], "authored"),
        point("A", [0.0, 35.0], "authored"),
        point("C", [20.0, 10.0], "authored"),
    ];
    document.entities = vec![line("L1", "B", "A"), line("L2", "A", "C")];
    if arc {
        document
            .points
            .push(point("O", [0.0, -11.0], "implicit_center"));
        document.entities.push(Entity::Arc {
            id: "cap".into(),
            start: "B".into(),
            end: "C".into(),
            center: "O".into(),
            clockwise: true,
            construction: false,
            extension: "tangent_rays".into(),
        });
    }
    // `SketchDocument(...)` validates the description it builds the native document from.
    validate_document(&document).unwrap();
    document
}

/// `SketchCollection(sketches, active)`, which validates through `sketch_validate_collection`.
fn collection(sketches: Vec<Document>, active: Option<&str>) -> Collection {
    Collection {
        format: "easel.collection.sources".into(),
        version: 1,
        units: "mm".into(),
        active_sketch_id: active.map(str::to_string),
        sketches,
    }
}

fn line_geometry(document: &Document, id: &str) -> eas3l_sdf::field2::Segment2 {
    match source_geometry(document, id).unwrap() {
        SourceGeometry::Line(segment) => segment,
        other => panic!("{id} is not a line: {other:?}"),
    }
}

fn assert_almost_equal(first: f64, second: f64) {
    assert!((first - second).abs() < 5e-8, "{first} != {second}");
}

/// `tests/test_easel_sources.py::PlaneAndCollectionTests::test_placement_moves_geometry_while_preserving_local_identity`
#[test]
fn placement_moves_geometry_while_preserving_local_identity() {
    let sketch = fixture(false);
    let target = Plane {
        origin: [100.0, 200.0, 300.0],
        x_axis: [0.0, 1.0, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    let moved = placed(&sketch, target).unwrap();
    // The Python test says `assertIs`; the same sources are all Rust can state.
    assert_eq!(moved.points, sketch.points);
    assert_eq!(moved.entities, sketch.entities);
    assert_eq!(moved.revision, sketch.revision + 1);
    let local = line_geometry(&moved, "L1").start;
    assert_eq!(
        plane(&moved.plane).unwrap().to_world(local, 0.0).unwrap(),
        [100.0, 180.0, 310.0]
    );
    assert_eq!(
        plane(&sketch.plane).unwrap().to_world(local, 0.0).unwrap(),
        [-20.0, 10.0, 0.0]
    );
    // `assertIs(sketch.placed(sketch.plane), sketch)`: placing it where it is changes nothing.
    assert_eq!(placed(&sketch, sketch.plane.clone()).unwrap(), sketch);
}

/// `tests/test_easel_sources.py::PlaneAndCollectionTests::test_drawing_axis_rotation_preserves_every_world_point`
#[test]
fn drawing_axis_rotation_preserves_every_world_point() {
    let sketch = fixture(true);
    let adjusted = with_drawing_axes(&sketch, PI / 2.0).unwrap();
    assert_eq!(adjusted.plane, sketch.plane);
    assert_eq!(adjusted.points, sketch.points);
    assert_eq!(adjusted.entities, sketch.entities);
    for p in &sketch.points {
        assert_eq!(
            plane(&adjusted.plane)
                .unwrap()
                .to_world(p.position, 0.0)
                .unwrap(),
            plane(&sketch.plane)
                .unwrap()
                .to_world(p.position, 0.0)
                .unwrap()
        );
    }
    // `drawing_to_local` is `drawing_coordinates(.., inverse=False)`, `local_to_drawing` the inverse.
    let [x, y] = drawing_coordinates(&adjusted, [2.0, 0.0], false).unwrap();
    assert_almost_equal(x, 0.0);
    assert_almost_equal(y, 2.0);
    let [x, y] = drawing_coordinates(&adjusted, [0.0, 2.0], true).unwrap();
    assert_almost_equal(x, 2.0);
    assert_almost_equal(y, 0.0);
    for point in [[7.0, -9.0], [0.0, 0.0], [-11.0, 2.0]] {
        let local = drawing_coordinates(&adjusted, point, false).unwrap();
        let result = drawing_coordinates(&adjusted, local, true).unwrap();
        assert_almost_equal(result[0], point[0]);
        assert_almost_equal(result[1], point[1]);
    }
}

/// `tests/test_easel_sources.py::PlaneAndCollectionTests::test_drawing_axis_queries_reject_finite_input_overflow`
#[test]
fn drawing_axis_queries_reject_finite_input_overflow() {
    let sketch = with_drawing_axes(&fixture(false), PI / 4.0).unwrap();
    for inverse in [false, true] {
        let error = drawing_coordinates(&sketch, [1.5e308, 1.5e308], inverse).unwrap_err();
        assert_eq!(error.code, "INVALID_NUMBER", "inverse {inverse}");
    }
}

/// `tests/test_easel_sources.py::PlaneAndCollectionTests::test_multiple_planes_keep_local_ids_and_active_selection_independent`
#[test]
fn multiple_planes_keep_local_ids_and_active_selection_independent() {
    let front = fixture(false);
    let mut side = front.clone();
    side.id = "side".into();
    side.plane = Plane {
        origin: [10.0, 0.0, 0.0],
        x_axis: [0.0, 1.0, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    validate_document(&side).unwrap();
    let scene = collection(vec![front.clone(), side.clone()], Some("front"));
    validate_collection(&scene).unwrap();
    let selected = collection_activate(&scene, Some("side".into())).unwrap();
    assert_eq!(selected.active_sketch_id.as_deref(), Some("side"));
    assert_eq!(selected.sketches, scene.sketches);
    let edited = collection_with(
        &selected,
        moved_point(&side, "A", [5.0, 36.0]).unwrap(),
        false,
    )
    .unwrap();
    assert_eq!(edited.sketches[0], front);
    assert_eq!(line_geometry(&edited.sketches[1], "L2").start, [5.0, 36.0]);
    assert_eq!(line_geometry(&scene.sketches[1], "L2").start, [0.0, 35.0]);
    assert_eq!(scene.active_sketch_id.as_deref(), Some("front"));
}

/// `tests/test_easel_sources.py::PlaneAndCollectionTests::test_collection_rejects_duplicate_ids_and_missing_active_sketch`
#[test]
fn collection_rejects_duplicate_ids_and_missing_active_sketch() {
    let duplicate = collection(vec![fixture(false), fixture(false)], None);
    assert_eq!(
        validate_collection(&duplicate).unwrap_err().code,
        "DUPLICATE_ID"
    );
    let missing = collection(vec![fixture(false)], Some("missing"));
    assert_eq!(
        validate_collection(&missing).unwrap_err().code,
        "MISSING_SKETCH"
    );
    let empty = collection(vec![], None);
    validate_collection(&empty).unwrap();
    let scene = collection_with(&empty, fixture(false), false).unwrap();
    let scene = collection_activate(&scene, Some("front".into())).unwrap();
    assert_eq!(scene.sketches.len(), 1);
    assert_eq!(
        collection_activate(&scene, None).unwrap().active_sketch_id,
        None
    );
    // The edits are refused as well as the constructor: a missing active sketch cannot be chosen.
    assert_eq!(
        collection_activate(&scene, Some("missing".into()))
            .unwrap_err()
            .code,
        "MISSING_SKETCH"
    );
}
