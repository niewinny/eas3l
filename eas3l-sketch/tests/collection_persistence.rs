//! Rust counterpart of
//! `tests/test_easel_sources.py::SourcePersistenceTests::test_collection_round_trip_preserves_independent_documents`.
//!
//! The Python test went through `SketchCollection.to_json` and `SketchCollection.from_json`:
//! the strict source JSON writer and loader (`sketch_json_dump`, `sketch_json_load`) around
//! `sketch_validate_collection`. Those are `eas3l_sketch::json::{to_json, from_json}` and
//! `eas3l_sketch::document::validate_collection`, called here on the Python file's
//! `fixture()` rebuilt value for value. The Python `==` on two collections is `PartialEq` on
//! the `Collection` value here.

use eas3l_model::sketch::{Collection, Document, Domain, Entity, Point};
use eas3l_sketch::document::{validate_collection, validate_document};
use eas3l_sketch::json::{from_json, to_json};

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
    let collection = Collection {
        format: "easel.collection.sources".into(),
        version: 1,
        units: "mm".into(),
        active_sketch_id: active.map(str::to_string),
        sketches,
    };
    validate_collection(&collection).unwrap();
    collection
}

/// tests/test_easel_sources.py::SourcePersistenceTests::test_collection_round_trip_preserves_independent_documents
#[test]
fn collection_round_trip_preserves_independent_documents() {
    let first = fixture(true);
    // `replace(fixture(), id="other")`
    let mut second = fixture(false);
    second.id = "other".into();
    validate_document(&second).unwrap();
    let scene = collection(vec![first, second], Some("other"));

    let text = to_json(&scene).unwrap();
    let restored: Collection = from_json(&text).unwrap();
    validate_collection(&restored).unwrap();
    assert_eq!(restored, scene);
    assert_eq!(to_json(&restored).unwrap(), text);

    // The two documents stay independent through the text: own IDs, own entities, the active
    // selection on the second.
    let ids: Vec<_> = restored.sketches.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["front", "other"]);
    assert_eq!(restored.sketches[0].entities.len(), 3);
    assert_eq!(restored.sketches[1].entities.len(), 2);
    assert_eq!(restored.active_sketch_id.as_deref(), Some("other"));
}
