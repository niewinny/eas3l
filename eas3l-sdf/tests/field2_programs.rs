//! Rust counterparts of `tests/test_easel_fields.py` (PrimitiveTests, BooleanTests,
//! GraphTests). They drive the 2D field programs in `eas3l_sdf::field2` directly:
//! `FieldNode2`, `compile_graph`, `validate_graph`, `program_from_tape` and `Program2`.
//!
//! The Python facade added an envelope and a type layer on top of these functions
//! (`NativeProgram2` in `eas3l-py/src/py_sketch_numeric.rs`). What that layer
//! does with plain Python types (a `bool`, a string, a one-number point) is carried here
//! by the Rust types themselves: `f64`, `[f64; 2]`, serde. The packet version and unit
//! check, `deny_unknown_fields` on the envelope and `replaced` live in the binding, not in
//! `eas3l-sdf`; this file ports the node-level and graph-level contract they rest on.

use eas3l_sdf::field2::{
    compile_graph, program_from_tape, validate_graph, DistanceGuarantee, FieldKind2, FieldNode2,
    Program2, Result2,
};
use serde_json::{json, Value};

type K = FieldKind2;
type G = DistanceGuarantee;

/// `assertAlmostEqual` with its default 7 places.
fn almost(a: f64, b: f64) {
    assert!((a - b).abs() < 5e-8, "{a} is not almost {b}");
}

fn node(id: &str, kind: FieldKind2, inputs: &[&str], parameters: &[f64]) -> FieldNode2 {
    node_from(id, kind, inputs, parameters, &[])
}

fn node_from(
    id: &str,
    kind: FieldKind2,
    inputs: &[&str],
    parameters: &[f64],
    sources: &[&str],
) -> FieldNode2 {
    FieldNode2 {
        id: id.into(),
        kind,
        inputs: inputs.iter().map(|x| x.to_string()).collect(),
        parameters: parameters.to_vec(),
        source_ids: sources.iter().map(|x| x.to_string()).collect(),
    }
}

/// The Python test module's `circle(node_id, radius, center, sources)` helper.
fn circle_of(id: &str, radius: f64, center: [f64; 2], sources: &[&str]) -> FieldNode2 {
    node_from(id, K::Circle, &[], &[center[0], center[1], radius], sources)
}

fn circle(id: &str, radius: f64, center: [f64; 2]) -> FieldNode2 {
    circle_of(id, radius, center, &[])
}

/// The Python helper `tape(*nodes, output=None)`: output is the last node.
fn tape(nodes: &[FieldNode2]) -> Program2 {
    tape_to(nodes, &nodes[nodes.len() - 1].id)
}

fn tape_to(nodes: &[FieldNode2], output: &str) -> Program2 {
    compile_graph(nodes, output).unwrap()
}

fn code<T: std::fmt::Debug>(result: Result2<T>) -> String {
    result.unwrap_err().code
}

/// `dataclasses.replace` followed by `FieldGraph.replaced`: the binding swaps the node
/// with the same ID in its reference list and recompiles with `compile_graph`.
fn replace_node(nodes: &[FieldNode2], replacement: FieldNode2) -> Vec<FieldNode2> {
    nodes
        .iter()
        .map(|n| {
            if n.id == replacement.id {
                replacement.clone()
            } else {
                n.clone()
            }
        })
        .collect()
}

fn sorted_ids(nodes: &[FieldNode2]) -> Vec<String> {
    let mut ids = nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>();
    ids.sort();
    ids
}

// ---------------------------------------------------------------------------
// PrimitiveTests
// ---------------------------------------------------------------------------

/// tests/test_easel_fields.py::PrimitiveTests::test_circle_exact_distance_and_batch
#[test]
fn circle_exact_distance_and_batch() {
    let program = tape(&[circle_of("circle", 3.0, [1.0, 2.0], &["entity-circle"])]);
    let values = program
        .evaluate_many(&[[1.0, 2.0], [4.0, 2.0], [4.0, 6.0]])
        .unwrap();
    assert_eq!(values, vec![-3.0, 0.0, 2.0]);
    assert_eq!(program.guarantee(), G::ExactDistance);
    assert_eq!(program.output_id(), "circle");
    assert_eq!(program.contributors(), ["entity-circle"]);
}

/// tests/test_easel_fields.py::PrimitiveTests::test_box_faces_and_outside_corner
#[test]
fn box_faces_and_outside_corner() {
    let program = tape(&[node("box", K::Box, &[], &[1.0, 2.0, 3.0, 4.0])]);
    assert_eq!(program.evaluate([1.0, 2.0]).unwrap(), -3.0);
    assert_eq!(program.evaluate([4.0, 2.0]).unwrap(), 0.0);
    almost(program.evaluate([5.0, 7.0]).unwrap(), 2f64.sqrt());
    assert_eq!(program.guarantee(), G::ExactDistance);
}

/// tests/test_easel_fields.py::PrimitiveTests::test_half_plane_oriented_normal
#[test]
fn half_plane_oriented_normal() {
    let program = tape(&[node("plane", K::HalfPlane, &[], &[2.0, 3.0, 0.6, 0.8])]);
    almost(program.evaluate([5.0, 7.0]).unwrap(), 5.0);
    almost(program.evaluate([-1.0, -1.0]).unwrap(), -5.0);
    assert_eq!(program.evaluate([2.0, 3.0]).unwrap(), 0.0);
    let bad = node("bad", K::HalfPlane, &[], &[0.0, 0.0, 2.0, 0.0]);
    assert_eq!(code(bad.validate()), "INVALID_NORMAL");
    assert_eq!(code(compile_graph(&[bad], "bad")), "INVALID_NORMAL");
}

/// tests/test_easel_fields.py::PrimitiveTests::test_primitive_values_and_queries_reject_invalid_numbers
///
/// Python's `True`, `"2"`, one-number points and `-(10**1000)` are refused by the facade's
/// type conversion; in Rust the same inputs are refused by serde (`true`, `"2"`, `-1e1000`)
/// or cannot be written (`[f64; 2]` has two coordinates). NaN and infinity reach the Rust
/// code, which names them `NONFINITE_NUMBER` (the facade said `INVALID_NUMBER` earlier).
#[test]
fn primitive_values_and_queries_reject_invalid_numbers() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = circle("circle", value, [0.0, 0.0]);
        assert_eq!(code(bad.validate()), "NONFINITE_NUMBER", "{value}");
        assert_eq!(code(compile_graph(&[bad], "circle")), "NONFINITE_NUMBER");
    }
    let bad_center = circle("circle", 2.0, [f64::NAN, 0.0]);
    assert_eq!(code(bad_center.validate()), "NONFINITE_NUMBER");
    for radius in [0.0, -1.0] {
        let bad = circle("circle", radius, [0.0, 0.0]);
        assert_eq!(code(bad.validate()), "INVALID_SIZE", "{radius}");
        assert_eq!(code(compile_graph(&[bad], "circle")), "INVALID_SIZE");
    }
    let flat_box = node("bad", K::Box, &[], &[0.0, 0.0, 1.0, 0.0]);
    assert_eq!(code(flat_box.validate()), "INVALID_SIZE");
    assert_eq!(code(compile_graph(&[flat_box], "bad")), "INVALID_SIZE");

    // The type-level refusals serde holds for the same inputs.
    let record = |parameters: &str| {
        format!(
            r#"{{"id":"circle","kind":"CIRCLE","inputs":[],"parameters":{parameters},"source_ids":[]}}"#
        )
    };
    assert!(serde_json::from_str::<FieldNode2>(&record("[0,0,2]")).is_ok());
    for parameters in ["[0,0,true]", r#"[0,0,"2"]"#, "[0,0,-1e1000]", "[0,0,NaN]"] {
        assert!(
            serde_json::from_str::<FieldNode2>(&record(parameters)).is_err(),
            "{parameters}"
        );
    }

    let program = tape(&[circle("circle", 2.0, [0.0, 0.0])]);
    for point in [
        [f64::NAN, 0.0],
        [0.0, f64::NAN],
        [f64::INFINITY, 0.0],
        [0.0, f64::NEG_INFINITY],
    ] {
        assert_eq!(code(program.evaluate(point)), "NONFINITE_NUMBER");
        assert_eq!(
            code(program.evaluate_many(&[[0.0, 0.0], point])),
            "NONFINITE_NUMBER"
        );
    }
    let far = tape(&[circle("circle", 2.0, [1e308, 0.0])]);
    assert_eq!(code(far.evaluate([-1e308, 0.0])), "NONFINITE_RESULT");
}

// ---------------------------------------------------------------------------
// BooleanTests
// ---------------------------------------------------------------------------

/// tests/test_easel_fields.py::BooleanTests::test_sign_truth_tables_away_from_boundaries
#[test]
fn sign_truth_tables_away_from_boundaries() {
    let a = circle("a", 2.0, [-1.0, 0.0]);
    let b = circle("b", 2.0, [1.0, 0.0]);
    let points = [[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0], [0.0, 4.0]];
    for (kind, expected) in [
        (K::Union, [true, true, true, false]),
        (K::Intersection, [false, true, false, false]),
        (K::Difference, [true, false, false, false]),
    ] {
        let program = tape(&[a.clone(), b.clone(), node("result", kind, &["a", "b"], &[])]);
        let inside = program
            .evaluate_many(&points)
            .unwrap()
            .iter()
            .map(|&v| v < 0.0)
            .collect::<Vec<_>>();
        assert_eq!(inside, expected, "{kind:?}");
        assert_eq!(program.guarantee(), G::DistanceBound, "{kind:?}");
    }
}

/// tests/test_easel_fields.py::BooleanTests::test_replace_difference_with_union_preserves_ids_and_old_tape
///
/// `FieldGraph.replaced` is a binding method; its contract here is "swap the node with the
/// same ID, recompile with `compile_graph`", with the old program left alone.
#[test]
fn replace_difference_with_union_preserves_ids_and_old_tape() {
    let boxed = node_from(
        "box",
        K::Box,
        &[],
        &[0.0, 0.0, 3.0, 3.0],
        &["square-source"],
    );
    let cut = circle_of("cut", 1.0, [0.0, 0.0], &["circle-source"]);
    let difference = node("result", K::Difference, &["box", "cut"], &[]);
    let original = vec![boxed.clone(), cut.clone(), difference.clone()];
    let old_program = tape_to(&original, "result");
    let changed = replace_node(
        &original,
        FieldNode2 {
            kind: K::Union,
            ..difference.clone()
        },
    );
    let new_program = tape_to(&changed, "result");
    assert!(old_program.evaluate([0.0, 0.0]).unwrap() > 0.0);
    assert!(new_program.evaluate([0.0, 0.0]).unwrap() < 0.0);
    assert_eq!(sorted_ids(&changed), sorted_ids(&original));
    assert_eq!(new_program.output_id(), old_program.output_id());
    assert_eq!(
        old_program.contributors(),
        ["square-source", "circle-source"]
    );
    assert_eq!(original, vec![boxed, cut, difference]);
    // The program compiled before the replacement still answers as before.
    assert!(old_program.evaluate([0.0, 0.0]).unwrap() > 0.0);
    assert_eq!(old_program, tape_to(&original, "result"));
}

/// tests/test_easel_fields.py::BooleanTests::test_boolean_order_is_persistent
#[test]
fn boolean_order_is_persistent() {
    let (a, b, c) = (
        circle("a", 3.0, [0.0, 0.0]),
        circle("b", 2.0, [0.0, 0.0]),
        circle("c", 1.0, [0.0, 0.0]),
    );
    let first = tape(&[
        a.clone(),
        b.clone(),
        c.clone(),
        node("ab", K::Difference, &["a", "b"], &[]),
        node("result", K::Difference, &["ab", "c"], &[]),
    ]);
    let second = tape(&[
        a,
        b,
        c,
        node("bc", K::Difference, &["b", "c"], &[]),
        node("result", K::Difference, &["a", "bc"], &[]),
    ]);
    assert_eq!(first.evaluate([0.0, 0.0]).unwrap(), 2.0);
    assert_eq!(second.evaluate([0.0, 0.0]).unwrap(), -1.0);
}

/// tests/test_easel_fields.py::BooleanTests::test_cancelled_material_retains_zero_contacts_without_exact_claim
#[test]
fn cancelled_material_retains_zero_contacts_without_exact_claim() {
    let program = tape(&[
        circle("a", 2.0, [0.0, 0.0]),
        node("empty", K::Difference, &["a", "a"], &[]),
    ]);
    let values = program
        .evaluate_many(&[[0.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        .unwrap();
    assert_eq!(values, vec![2.0, 0.0, 1.0]);
    assert_eq!(program.guarantee(), G::DistanceBound);
    assert_ne!(program.guarantee(), G::ExactDistance);
}

/// tests/test_easel_fields.py::BooleanTests::test_overlapping_union_is_not_exact_exposed_boundary_distance
#[test]
fn overlapping_union_is_not_exact_exposed_boundary_distance() {
    let program = tape(&[
        circle("a", 2.0, [-1.0, 0.0]),
        circle("b", 2.0, [1.0, 0.0]),
        node("u", K::Union, &["a", "b"], &[]),
    ]);
    let distance = program.evaluate([0.0, 0.0]).unwrap().abs();
    assert_eq!(distance, 1.0);
    assert!(distance < 3f64.sqrt());
    assert_eq!(program.guarantee(), G::DistanceBound);
}

/// tests/test_easel_fields.py::BooleanTests::test_composed_field_is_one_lipschitz_at_deterministic_samples
#[test]
fn composed_field_is_one_lipschitz_at_deterministic_samples() {
    for kind in [K::Union, K::Intersection, K::Difference] {
        let program = tape(&[
            circle("a", 2.0, [-1.0, 0.0]),
            circle("b", 1.0, [1.0, 1.0]),
            node("r", kind, &["a", "b"], &[]),
        ]);
        let points = (-8..=8)
            .flat_map(|x| (-5..=5).map(move |y| [f64::from(x) / 3.0, f64::from(y) / 3.0]))
            .collect::<Vec<_>>();
        assert_eq!(points.len(), 17 * 11);
        let values = program.evaluate_many(&points).unwrap();
        for index in 0..points.len() - 1 {
            let distance = (points[index][0] - points[index + 1][0])
                .hypot(points[index][1] - points[index + 1][1]);
            assert!(
                (values[index] - values[index + 1]).abs() <= distance + 1e-12,
                "{kind:?} at {index}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// GraphTests
// ---------------------------------------------------------------------------

/// tests/test_easel_fields.py::GraphTests::test_shared_nodes_evaluate_once_and_unused_nodes_are_omitted
#[test]
fn shared_nodes_evaluate_once_and_unused_nodes_are_omitted() {
    let a = circle_of("a", 2.0, [0.0, 0.0], &["source-a"]);
    let unused = circle_of("unused", 2.0, [0.0, 0.0], &["unused-source"]);
    let program = tape(&[a, unused, node("union", K::Union, &["a", "a"], &[])]);
    let ids = program
        .instructions()
        .iter()
        .map(|i| i.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["a", "union"]);
    assert_eq!(program.instructions()[1].op.input_slots(), vec![0, 0]);
    assert_eq!(program.contributors(), ["source-a"]);
}

/// tests/test_easel_fields.py::GraphTests::test_record_order_cannot_change_compiled_packet
///
/// The compiled packet is the program's instructions, output slot, guarantee and
/// contributors; `Program2` equality covers all of them.
#[test]
fn record_order_cannot_change_compiled_packet() {
    let a = circle("a", 2.0, [0.0, 0.0]);
    let b = circle("b", 3.0, [0.0, 0.0]);
    let result = node("r", K::Difference, &["a", "b"], &[]);
    let forward = tape(&[a.clone(), b.clone(), result.clone()]);
    let shuffled = tape_to(&[result, b, a], "r");
    assert_eq!(forward, shuffled);
    assert_eq!(forward.instructions(), shuffled.instructions());
    assert_eq!(forward.output_slot(), shuffled.output_slot());
    assert_eq!(forward.guarantee(), shuffled.guarantee());
    assert_eq!(forward.contributors(), shuffled.contributors());
}

/// tests/test_easel_fields.py::GraphTests::test_deep_chain_does_not_use_python_recursion
///
/// The Rust contract: compile and evaluation walk a 1500-deep chain without recursion.
#[test]
fn deep_chain_does_not_use_recursion() {
    let mut nodes = vec![circle("seed", 2.0, [0.0, 0.0])];
    for index in 0..1500 {
        let prior = nodes[nodes.len() - 1].id.clone();
        nodes.push(node(
            &format!("union-{index}"),
            K::Union,
            &[&prior, "seed"],
            &[],
        ));
    }
    let program = tape(&nodes);
    assert_eq!(program.instructions().len(), 1501);
    assert_eq!(program.evaluate([0.0, 0.0]).unwrap(), -2.0);
}

/// tests/test_easel_fields.py::GraphTests::test_duplicate_missing_and_disconnected_cycles_are_rejected
#[test]
fn duplicate_missing_and_disconnected_cycles_are_rejected() {
    let a = circle("a", 2.0, [0.0, 0.0]);
    let cases = [
        (vec![a.clone(), a.clone()], "a", "DUPLICATE_ID"),
        (vec![a.clone()], "missing", "MISSING_OUTPUT"),
        (
            vec![a.clone(), node("unused", K::Union, &["a", "missing"], &[])],
            "a",
            "MISSING_INPUT",
        ),
        (
            vec![a.clone(), node("unused", K::Union, &["a", "unused"], &[])],
            "a",
            "CYCLE",
        ),
        (
            vec![
                node("a", K::Union, &["b", "b"], &[]),
                node("b", K::Union, &["a", "a"], &[]),
            ],
            "a",
            "CYCLE",
        ),
    ];
    for (nodes, output, expected) in cases {
        assert_eq!(code(validate_graph(&nodes, output)), expected);
        assert_eq!(code(compile_graph(&nodes, output)), expected);
    }
}

/// tests/test_easel_fields.py::GraphTests::test_failed_replacement_leaves_original_unchanged
#[test]
fn failed_replacement_leaves_original_unchanged() {
    let a = circle("a", 2.0, [0.0, 0.0]);
    let result = node("r", K::Union, &["a", "a"], &[]);
    let graph = vec![a, result.clone()];
    let before = tape_to(&graph, "r");
    let bad = FieldNode2 {
        inputs: vec!["a".into(), "r".into()],
        ..result.clone()
    };
    let attempt = replace_node(&graph, bad);
    assert_eq!(code(compile_graph(&attempt, "r")), "CYCLE");
    assert_eq!(graph[1], result);
    assert_eq!(tape_to(&graph, "r"), before);
    assert_eq!(before.instructions()[1].op.input_slots(), vec![0, 0]);
}

/// tests/test_easel_fields.py::GraphTests::test_external_lists_are_frozen
///
/// Python's `FrozenInstanceError` has no Rust counterpart (fields are plain data). What
/// carries over: a compiled program owns its data, so later changes to the caller's
/// parameter, source and node lists do not reach it.
#[test]
fn external_lists_are_frozen() {
    let mut parameters = vec![0.0, 0.0, 2.0];
    let mut sources = vec!["source".to_string()];
    let mut nodes = vec![FieldNode2 {
        id: "circle".into(),
        kind: K::Circle,
        inputs: vec![],
        parameters: parameters.clone(),
        source_ids: sources.clone(),
    }];
    let program = compile_graph(&nodes, "circle").unwrap();
    parameters[2] = 100.0;
    sources.clear();
    nodes[0].parameters[2] = 100.0;
    nodes[0].source_ids.clear();
    nodes.clear();
    assert_eq!(parameters[2], 100.0);
    assert!(sources.is_empty() && nodes.is_empty());
    assert_eq!(program.evaluate([0.0, 0.0]).unwrap(), -2.0);
    assert_eq!(program.instructions()[0].source_ids, ["source"]);
    assert_eq!(program.contributors(), ["source"]);
}

/// tests/test_easel_fields.py::GraphTests::test_packet_round_trip_and_metadata_are_portable
///
/// The node list round-trips through JSON text (serde_json refuses NaN and infinity on
/// write, as `allow_nan=False` did). The envelope keys `version` and `units` belong to
/// the binding's packet struct and are not reachable from `eas3l-sdf`.
#[test]
fn packet_round_trip_and_metadata_are_portable() {
    let graph = vec![
        circle_of("a", 2.0, [0.0, 0.0], &["source"]),
        node("r", K::Union, &["a", "a"], &[]),
    ];
    let text = serde_json::to_string(&graph).unwrap();
    let mut packet: Vec<Value> = serde_json::from_str(&text).unwrap();
    assert_eq!(
        packet[0],
        json!({
            "id": "a",
            "kind": "CIRCLE",
            "inputs": [],
            "parameters": [0.0, 0.0, 2.0],
            "source_ids": ["source"],
        })
    );
    assert_eq!(packet[1]["kind"], "UNION");
    packet.reverse();
    let mut restored: Vec<FieldNode2> = serde_json::from_value(Value::Array(packet)).unwrap();
    restored.sort_by(|a, b| a.id.cmp(&b.id));
    assert_eq!(graph, restored);
    let program = tape_to(&graph, "r");
    assert_eq!(program, tape_to(&restored, "r"));
    assert_eq!(
        serde_json::to_value(program.guarantee()).unwrap(),
        json!("DISTANCE_BOUND")
    );
}

/// tests/test_easel_fields.py::GraphTests::test_packet_loader_rejects_unknown_schema_or_malformed_records
///
/// Version, units and extra-key checks on the envelope are in the binding (`from_packet`,
/// `deny_unknown_fields`), not in `eas3l-sdf`: no Rust counterpart here. The record-level
/// refusals below are the ones `FieldNode2` and `compile_graph` hold.
#[test]
fn packet_loader_rejects_unknown_schema_or_malformed_records() {
    let base = json!({
        "id": "circle",
        "kind": "CIRCLE",
        "inputs": [],
        "parameters": [0.0, 0.0, 2.0],
        "source_ids": [],
    });
    assert!(serde_json::from_value::<FieldNode2>(base.clone()).is_ok());
    for changes in [
        json!({"parameters": [0, 0, true]}),
        json!({"kind": "EXTERNAL"}),
        json!({"extra": 1}),
    ] {
        let mut record = base.clone();
        record
            .as_object_mut()
            .unwrap()
            .extend(changes.as_object().unwrap().clone());
        assert!(
            serde_json::from_value::<FieldNode2>(record).is_err(),
            "{changes}"
        );
    }

    let good = circle("circle", 2.0, [0.0, 0.0]);
    let nan = FieldNode2 {
        parameters: vec![0.0, 0.0, f64::NAN],
        ..good.clone()
    };
    assert_eq!(code(compile_graph(&[nan], "circle")), "NONFINITE_NUMBER");
    let with_input = FieldNode2 {
        inputs: vec!["missing".into()],
        ..good.clone()
    };
    assert_eq!(
        code(compile_graph(&[with_input], "circle")),
        "INVALID_ARITY"
    );
    assert_eq!(
        code(compile_graph(&[good.clone(), good], "circle")),
        "DUPLICATE_ID"
    );
}

/// tests/test_easel_fields.py::GraphTests::test_manual_tape_cannot_forge_input_slots_or_output_guarantees
///
/// Python's `TypeError` for a `guarantee=` argument is a facade-only check. The Rust
/// contract behind it: `Program2` has no guarantee argument, it derives the guarantee
/// from the output operation.
#[test]
fn manual_tape_cannot_forge_input_slots_or_output_guarantees() {
    let a = circle("a", 2.0, [0.0, 0.0]);
    let b = circle("b", 2.0, [0.0, 0.0]);
    let result = node("r", K::Difference, &["a", "b"], &[]);
    let nodes = [a.clone(), b.clone(), result];
    // Slots (1, 0) name b and a where the node's references are a and b.
    assert_eq!(
        code(program_from_tape(&nodes, &[vec![], vec![], vec![1, 0]], 2)),
        "INVALID_SLOT"
    );
    // Output slot 0 leaves b unreachable.
    assert_eq!(
        code(program_from_tape(
            &[a.clone(), b.clone()],
            &[vec![], vec![]],
            0
        )),
        "UNREACHABLE_INSTRUCTION"
    );
    // Further slot lies: an output past the tape, a slot not before its reader.
    assert_eq!(
        code(program_from_tape(&nodes, &[vec![], vec![], vec![0, 1]], 3)),
        "INVALID_SLOT"
    );
    assert_eq!(
        code(program_from_tape(&nodes, &[vec![], vec![], vec![0, 2]], 2)),
        "INVALID_SLOT"
    );
    // The honest tape passes, and the guarantee follows the output operation.
    let honest = program_from_tape(&nodes, &[vec![], vec![], vec![0, 1]], 2).unwrap();
    assert_eq!(honest.guarantee(), G::DistanceBound);
    assert_eq!(honest.instructions()[2].op.input_slots(), vec![0, 1]);
    let leaf = program_from_tape(&[a], &[vec![]], 0).unwrap();
    assert_eq!(leaf.guarantee(), G::ExactDistance);
}
