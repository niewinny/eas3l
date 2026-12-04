//! Rust counterpart of
//! `tests/test_easel_rust2d.py::RustSketchBoundaryTests::test_checked_native_program_batch_matches_frozen_field_oracle`.
//!
//! The Python test compiled the same three-node graph through the facade (`fields`) and
//! through the frozen pure-Python oracle (`tests/oracles/easel2d/fields.py`) and compared
//! the two. Rust cannot run the oracle, so its outputs are frozen in
//! `tests/fixtures/easel2d_oracle_v1.json` (the header records how: the 233 seeded points
//! of `random.Random(120319)`, the graph, the oracle file hashes). The test below compiles
//! the same graph with `compile_graph` (what `NativeProgram2.from_graph` calls) and compares
//! `Program2::evaluate_many` with the frozen values at the Python tolerance.
//!
//! The facade's `to_packet()` equality line has two halves. The tape content
//! (`output_slot`, `guarantee`, `contributors` and each instruction's `id`, `kind`,
//! `input_slots`, `parameters`, `source_ids`) is read off `Program2` and compared with the
//! frozen oracle packet. The envelope keys `version` and `units` belong to the pyo3 binding
//! (`NativeProgram2`), not to `eas3l-sdf`, and go with it.

use eas3l_sdf::field2::{compile_graph, FieldKind2, FieldNode2, Op2, Program2};
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/easel2d_oracle_v1.json");

/// `numpy.testing.assert_allclose(actual, desired, atol, rtol)`:
/// `|actual - desired| <= atol + rtol * |desired|` for every element.
fn assert_allclose(actual: &[f64], desired: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(actual.len(), desired.len(), "{label}: length");
    for (i, (a, d)) in actual.iter().zip(desired).enumerate() {
        assert!(
            (a - d).abs() <= atol + rtol * d.abs(),
            "{label}[{i}]: {a} is not close to {d}"
        );
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_str().expect("string").to_string())
        .collect()
}

/// The three-node graph of the Python test: circle `a`, box `b` and `result = kind(a, b)`.
fn nodes(kind: FieldKind2) -> Vec<FieldNode2> {
    let node = |id: &str, kind, inputs: &[&str], parameters: &[f64], source: &[&str]| FieldNode2 {
        id: id.into(),
        kind,
        inputs: inputs.iter().map(|x| x.to_string()).collect(),
        parameters: parameters.to_vec(),
        source_ids: source.iter().map(|x| x.to_string()).collect(),
    };
    vec![
        node("a", FieldKind2::Circle, &[], &[-1.0, 0.0, 2.5], &["ca"]),
        node("b", FieldKind2::Box, &[], &[1.0, 1.0, 3.0, 1.5], &["bb"]),
        node("result", kind, &["a", "b"], &[], &[]),
    ]
}

/// The packet `kind` string of one instruction (`Op2` has no `FieldKind2`).
fn kind_name(op: &Op2) -> String {
    match op {
        Op2::Circle { .. } => "CIRCLE".into(),
        Op2::Box { .. } => "BOX".into(),
        Op2::HalfPlane { .. } => "HALF_PLANE".into(),
        Op2::Boundary(_) => "BOUNDARY".into(),
        Op2::Combine { kind, .. } => serde_json::to_value(kind)
            .unwrap()
            .as_str()
            .unwrap()
            .to_string(),
    }
}

fn parameters(op: &Op2) -> Vec<f64> {
    match op {
        Op2::Circle { center, radius } => vec![center[0], center[1], *radius],
        Op2::Box {
            center,
            half_extents,
        } => vec![center[0], center[1], half_extents[0], half_extents[1]],
        Op2::HalfPlane { origin, normal } => vec![origin[0], origin[1], normal[0], normal[1]],
        Op2::Boundary(_) => unreachable!("the graph holds no boundary"),
        Op2::Combine { .. } => vec![],
    }
}

fn guarantee_name(program: &Program2) -> String {
    serde_json::to_value(program.guarantee())
        .unwrap()
        .as_str()
        .unwrap()
        .to_string()
}

/// tests/test_easel_rust2d.py::RustSketchBoundaryTests::test_checked_native_program_batch_matches_frozen_field_oracle
#[test]
fn checked_native_program_batch_matches_frozen_field_oracle() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(fixture["format"], "EASEL2D_FIELD_ORACLE_V1");
    // The Python test's `atol=1e-12, rtol=1e-12`, as the header records it.
    let (atol, rtol) = (1e-12, 1e-12);
    assert_eq!(fixture["capture"]["tolerance"]["atol"], atol);
    assert_eq!(fixture["capture"]["tolerance"]["rtol"], rtol);

    let points: Vec<[f64; 2]> = fixture["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = numbers(p);
            [p[0], p[1]]
        })
        .collect();
    assert_eq!(points.len(), 233, "the 233 seeded points of the test");

    let kinds = fixture["kinds"].as_object().unwrap();
    assert_eq!(
        kinds.keys().cloned().collect::<Vec<_>>(),
        ["DIFFERENCE", "INTERSECTION", "UNION"]
    );
    for (name, kind) in [
        ("UNION", FieldKind2::Union),
        ("INTERSECTION", FieldKind2::Intersection),
        ("DIFFERENCE", FieldKind2::Difference),
    ] {
        let frozen = &kinds[name];
        let expected = numbers(&frozen["values"]);
        assert_eq!(expected.len(), points.len(), "{name}");
        let program = compile_graph(&nodes(kind), "result").unwrap();

        let actual = program.evaluate_many(&points).unwrap();
        assert_allclose(&actual, &expected, atol, rtol, name);

        // `points[::-2]` of the Python test: a noncontiguous reversed view, indices 232, 230, ..., 0.
        let picked: Vec<usize> = (0..points.len()).rev().step_by(2).collect();
        assert_eq!(picked.len(), 117);
        assert_eq!((picked[0], picked[116]), (232, 0));
        let strided_points: Vec<[f64; 2]> = picked.iter().map(|&i| points[i]).collect();
        let strided_expected: Vec<f64> = picked.iter().map(|&i| expected[i]).collect();
        assert_allclose(
            &program.evaluate_many(&strided_points).unwrap(),
            &strided_expected,
            atol,
            rtol,
            &format!("{name} points[::-2]"),
        );

        // The tape content of `to_packet()`: everything but the binding's `version` and `units`.
        let packet = &frozen["tape_packet"];
        assert_eq!(packet["guarantee"], frozen["guarantee"], "{name}");
        assert_eq!(
            guarantee_name(&program),
            frozen["guarantee"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            program.output_slot() as u64,
            packet["output_slot"].as_u64().unwrap()
        );
        assert_eq!(program.contributors(), strings(&packet["contributors"]));
        let frozen_instructions = packet["instructions"].as_array().unwrap();
        assert_eq!(program.instructions().len(), frozen_instructions.len());
        for (instruction, frozen) in program.instructions().iter().zip(frozen_instructions) {
            let label = format!("{name} instruction {}", instruction.id);
            assert_eq!(instruction.id, frozen["id"].as_str().unwrap(), "{label}");
            assert_eq!(kind_name(&instruction.op), frozen["kind"], "{label}");
            assert_eq!(
                instruction
                    .op
                    .input_slots()
                    .iter()
                    .map(|&s| s as f64)
                    .collect::<Vec<_>>(),
                numbers(&frozen["input_slots"]),
                "{label}"
            );
            assert_eq!(
                parameters(&instruction.op),
                numbers(&frozen["parameters"]),
                "{label}"
            );
            assert_eq!(
                instruction.source_ids,
                strings(&frozen["source_ids"]),
                "{label}"
            );
        }
    }
}
