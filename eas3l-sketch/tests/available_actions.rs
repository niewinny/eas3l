//! Rust counterpart of
//! `tests/test_easel_interaction.py::SelectionTests::test_capability_query_labels_compatible_sources_and_missing_reasons`.
//!
//! The Python test went through `interaction.available_actions`, which called the
//! `sketch_available_actions` binding in `py_sketch_authoring.rs`; the binding is one line over
//! `eas3l_sketch::interaction::available_actions`, called here on the Python file's `fixture()`
//! rebuilt value for value.

use eas3l_model::sketch::{Document, Domain, Entity, Point};
use eas3l_sketch::interaction::SelectionRef;
use eas3l_sketch::interaction::{available_actions, ActionAvailability, OrderedSelection};
use std::collections::BTreeMap;

fn point(id: &str, position: [f64; 2]) -> Point {
    Point {
        id: id.into(),
        position,
        role: "authored".into(),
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

/// `fixture()` of `tests/test_easel_interaction.py`: points B, A, C and lines L1 (B-A), L2 (A-C)
/// on the domain (-50, -50) to (50, 60).
fn fixture() -> Document {
    let mut document = Document::new("front");
    document.domain = Domain {
        minimum: [-50.0, -50.0],
        maximum: [50.0, 60.0],
    };
    document.points = vec![
        point("B", [-20.0, 10.0]),
        point("A", [0.0, 35.0]),
        point("C", [20.0, 10.0]),
    ];
    document.entities = vec![line("L1", "B", "A"), line("L2", "A", "C")];
    document
}

fn selection(refs: &[(&str, &str)]) -> OrderedSelection {
    OrderedSelection::new(
        refs.iter()
            .map(|(kind, id)| SelectionRef::new(kind, id, ""))
            .collect(),
    )
    .unwrap()
}

/// `{action.id: action for action in available_actions(source, selection)}`
fn by_id(
    document: &Document,
    selection: &OrderedSelection,
) -> BTreeMap<String, ActionAvailability> {
    available_actions(document, selection)
        .into_iter()
        .map(|action| (action.id.clone(), action))
        .collect()
}

/// tests/test_easel_interaction.py::SelectionTests::test_capability_query_labels_compatible_sources_and_missing_reasons
#[test]
fn capability_query_labels_compatible_sources_and_missing_reasons() {
    let source = fixture();
    let pair = selection(&[("point", "B"), ("point", "C")]);
    let actions = by_id(&source, &pair);
    assert!(actions["ARC"].enabled);
    assert!(actions["DISTANCE"].enabled);
    assert!(!actions["RADIUS"].enabled);
    assert!(!actions["RADIUS"].reason.is_empty());

    let missing = available_actions(&source, &selection(&[("point", "missing")]));
    assert!(!missing.is_empty());
    assert!(missing.iter().all(|action| !action.enabled));

    let operations = selection(&[("operation", "one"), ("operation", "two")]);
    let actions = by_id(&source, &operations);
    assert!(actions["DIFFERENCE"].enabled);
    assert!(!actions["MOVE"].enabled);
}
