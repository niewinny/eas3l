//! The sketch's use of the numerical core: row layout, typed groups and its budget.
//!
//! The relation mathematics stay pinned by the finite-difference and solve tests in
//! `solver.rs`; these cover what the adapter adds around them.
use crate::commands::{apply_command, validate_for_publication, Command};
use crate::solver::*;
use eas3l_constraints::{CapacityError, EquationSystem, NumericStatus};
use eas3l_model::sketch::{
    Constraint, ConstraintKind as K, ConstraintMode, Document, Entity, Model, Point, Workspace,
};
use std::collections::BTreeMap;

fn point(id: impl Into<String>, position: [f64; 2]) -> Point {
    Point {
        id: id.into(),
        position,
        role: "authored".into(),
    }
}
fn line(id: &str, a: &str, b: &str) -> Entity {
    Entity::Line {
        id: id.into(),
        start: a.into(),
        end: b.into(),
        construction: false,
        extension: "infinite_support".into(),
    }
}
fn arc(id: &str, s: &str, e: &str, o: &str) -> Entity {
    Entity::Arc {
        id: id.into(),
        start: s.into(),
        end: e.into(),
        center: o.into(),
        clockwise: false,
        construction: false,
        extension: "tangent_rays".into(),
    }
}
fn relation(id: &str, kind: K, refs: &[&str], value: Option<f64>) -> Constraint {
    let mut c = Constraint::new(id, kind, refs.iter().map(|x| (*x).into()).collect());
    c.value = value;
    c
}
fn fixed(id: &str, target: &str, at: [f64; 2]) -> Constraint {
    let mut c = relation(id, K::FixedPoint, &[target], None);
    c.datum = at.to_vec();
    c
}

fn all_kinds_document() -> Document {
    let mut d = Document::new("kinds");
    d.points = [
        ("a", [1., 2.]),
        ("b", [5., 3.]),
        ("c", [-2., 4.]),
        ("d", [1., 8.]),
        ("p", [2., 5.]),
        ("o", [0., 0.]),
        ("s", [3., 0.]),
        ("e", [0., 3.]),
        ("o2", [6., 0.]),
        ("e2", [6., -3.]),
        ("t", [3., -4.]),
        ("ca", [-3., -2.]),
    ]
    .into_iter()
    .map(|(id, position)| point(id, position))
    .collect();
    d.entities = vec![
        line("lineA", "a", "b"),
        line("lineB", "c", "d"),
        line("tangent", "t", "s"),
        Entity::Circle {
            id: "circleA".into(),
            center: "ca".into(),
            radius: 2.7,
            construction: false,
        },
        arc("arcA", "s", "e", "o"),
        arc("arcB", "s", "e2", "o2"),
    ];
    d
}

/// Every relation kind and reference shape, with the rows each one must emit.
fn all_kinds() -> Vec<(Constraint, usize)> {
    vec![
        (fixed("fixed", "a", [0.5, 1.0]), 2),
        (relation("coincident", K::Coincident, &["a", "c"], None), 2),
        (relation("horizontal", K::Horizontal, &["lineA"], None), 1),
        (
            relation("horizontal-2", K::Horizontal, &["a", "b"], None),
            1,
        ),
        (relation("vertical", K::Vertical, &["lineA"], None), 1),
        (relation("vertical-2", K::Vertical, &["a", "b"], None), 1),
        (
            relation("on-line", K::PointOnLine, &["p", "lineA"], None),
            1,
        ),
        (
            relation("on-seg", K::PointOnSegment, &["p", "lineA"], None),
            1,
        ),
        (
            relation("on-round", K::PointOnCircle, &["p", "circleA"], None),
            1,
        ),
        (relation("on-arc", K::PointOnArc, &["p", "arcA"], None), 1),
        (
            relation("parallel", K::Parallel, &["lineA", "lineB"], None),
            1,
        ),
        (
            relation("perp", K::Perpendicular, &["lineA", "lineB"], None),
            1,
        ),
        (
            relation("collinear", K::Collinear, &["lineA", "lineB"], None),
            2,
        ),
        (relation("distance", K::Distance, &["a", "c"], Some(3.4)), 1),
        (relation("length", K::Length, &["lineA"], Some(4.5)), 1),
        (
            relation("h-dist", K::HorizontalDistance, &["a", "c"], Some(-2.3)),
            1,
        ),
        (
            relation("v-dist", K::VerticalDistance, &["a", "c"], Some(1.7)),
            1,
        ),
        (
            relation("point-off", K::SignedOffset, &["p", "lineB"], Some(-1.2)),
            1,
        ),
        (
            relation("line-off", K::SignedOffset, &["lineA", "lineB"], Some(-1.2)),
            2,
        ),
        (relation("angle", K::Angle, &["lineA"], Some(-0.2)), 1),
        (
            relation("angle-2", K::Angle, &["lineA", "lineB"], Some(0.8)),
            1,
        ),
        (relation("radius", K::Radius, &["circleA"], Some(2.0)), 1),
        (
            relation("diameter", K::Diameter, &["circleA"], Some(5.5)),
            1,
        ),
        (
            relation("eq-len", K::EqualLength, &["lineA", "lineB"], None),
            1,
        ),
        (
            relation("eq-rad", K::EqualRadius, &["circleA", "arcA"], None),
            1,
        ),
        (relation("mid", K::Midpoint, &["p", "lineA"], None), 2),
        (relation("mid-3", K::Midpoint, &["p", "a", "b"], None), 2),
        (
            relation("concentric", K::Concentric, &["circleA", "arcA"], None),
            2,
        ),
        (
            relation("tan-line", K::Tangent, &["tangent", "arcA", "s"], None),
            1,
        ),
        (
            relation("tan-arc", K::Tangent, &["arcA", "arcB", "s"], None),
            1,
        ),
    ]
}

fn problem_rows(document: &Document, constraints: &[Constraint]) -> (usize, usize) {
    let p = Problem::new(
        document,
        constraints,
        &BTreeMap::new(),
        SolverOptions::default(),
    )
    .unwrap();
    let (r, j, owners) = p.equations(&p.initial).unwrap();
    assert_eq!((r.len(), owners.len()), (j.nrows(), j.nrows()));
    (p.layout().rows, j.nrows())
}

#[test]
fn the_declared_row_count_is_exact_for_every_relation_kind() {
    let d = all_kinds_document();
    let arcs = 2;
    for (c, expected) in all_kinds() {
        let name = c.id.clone();
        let (declared, actual) = problem_rows(&d, &[c]);
        assert_eq!(declared, actual, "{name}");
        assert_eq!(declared, arcs + expected, "{name}");
    }
    let (declared, actual) = problem_rows(&d, &[]);
    assert_eq!((declared, actual), (arcs, arcs));
}

#[test]
fn every_relation_kind_is_in_the_row_table() {
    let mut kinds: Vec<String> = all_kinds()
        .iter()
        .map(|(c, _)| format!("{:?}", c.kind))
        .collect();
    kinds.sort();
    kinds.dedup();
    assert_eq!(kinds.len(), 24, "{kinds:?}");
}

#[test]
fn reference_dimensions_add_no_row_and_no_equation() {
    let d = all_kinds_document();
    for (mut c, _) in all_kinds() {
        if c.kind.is_dimension() {
            c.mode = ConstraintMode::Reference;
            let (declared, actual) = problem_rows(&d, &[c]);
            assert_eq!((declared, actual), (2, 2));
        }
    }
}

fn line_document() -> Document {
    let mut d = Document::new("pair");
    d.revision = 9;
    d.points = vec![point("a", [0.0, 0.0]), point("b", [4.0, 3.0])];
    d.entities = vec![line("line", "a", "b")];
    d
}
fn arc_document() -> Document {
    let mut d = Document::new("arc");
    d.points = vec![
        point("s", [3.0, 0.0]),
        point("e", [0.0, 3.0]),
        point("o", [0.0, 0.0]),
    ];
    d.entities = vec![arc("arc", "s", "e", "o")];
    d
}

#[test]
fn the_report_keeps_its_labels_for_ordinary_ids_and_intrinsic_arcs() {
    let d = arc_document();
    let constraints = [fixed("pin", "o", [0.0, 0.0])];
    let p = Problem::new(&d, &constraints, &BTreeMap::new(), SolverOptions::default()).unwrap();
    let (_, _, owners) = p.equations(&p.initial).unwrap();
    assert_eq!(owners, ["@arc:arc", "pin", "pin"]);
    assert_eq!(p.group_label(RowGroup::IntrinsicArc(0)), "@arc:arc");
    assert_eq!(p.group_label(RowGroup::Constraint(0)), "pin");

    // An arc pinned out of round reports its intrinsic row under the same label.
    let conflict = [
        fixed("first", "e", [0.0, 3.0]),
        fixed("second", "o", [0.0, 0.0]),
        fixed("third", "s", [9.0, 0.0]),
    ];
    let result = solve_constraints(&d, &conflict, None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Inconsistent);
    assert!(
        result
            .report
            .conflicting_ids
            .contains(&"@arc:arc".to_string()),
        "{:?}",
        result.report
    );
    assert_eq!(result.document, d);
}

#[test]
fn intrinsic_arc_rows_add_rank_without_ever_being_reported_redundant() {
    let d = arc_document();
    let result = solve_constraints(&d, &[], None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Underconstrained);
    assert_eq!(result.report.rank, 1);
    assert!(result.report.redundant_ids.is_empty());

    // An explicit copy of what the arc already imposes is the caller's redundancy.
    let again = relation("same", K::EqualRadius, &["arc", "arc"], None);
    let result = solve_constraints(&d, &[again], None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Redundant);
    assert_eq!(result.report.redundant_ids, ["same"]);

    // A second arc over the same points adds no rank, yet nobody authored its row.
    let mut twins = arc_document();
    twins.entities.push(arc("twin", "s", "e", "o"));
    let result = solve_constraints(&twins, &[], None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Underconstrained);
    assert_eq!(result.report.rank, 1);
    assert!(result.report.redundant_ids.is_empty());
}

/// A relation whose ID spells an arc's label is still an ordinary relation. The old
/// string prefix merged it into the arc's group and hid its redundancy.
#[test]
fn a_relation_named_like_an_arc_row_keeps_its_own_group() {
    let d = arc_document();
    let spelled = |id: &str| fixed(id, "o", [0.0, 0.0]);
    let constraints = [
        fixed("pin", "o", [0.0, 0.0]),
        spelled("@arc:arc"),
        spelled("@arc:other"),
    ];
    let p = Problem::new(&d, &constraints, &BTreeMap::new(), SolverOptions::default()).unwrap();
    let linear = p.linearize(&p.initial).unwrap();
    assert_eq!(linear.groups[0], RowGroup::IntrinsicArc(0));
    assert_eq!(linear.groups[3], RowGroup::Constraint(1));
    assert_ne!(linear.groups[0], linear.groups[3]);

    let result = solve_constraints(&d, &constraints, None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Redundant);
    assert_eq!(result.report.redundant_ids, ["@arc:arc", "@arc:other"]);
    // The numbers are those of the same relations under ordinary names.
    let renamed = [
        fixed("pin", "o", [0.0, 0.0]),
        spelled("first"),
        spelled("second"),
    ];
    let plain = solve_constraints(&d, &renamed, None, SolverOptions::default(), false);
    assert_eq!(plain.report.redundant_ids, ["first", "second"]);
    assert_eq!(result.report.rank, plain.report.rank);
    assert_eq!(result.report.remaining_dof, plain.report.remaining_dof);
    assert_eq!(result.document, plain.document);

    // In conflict the arc's row and that relation are two groups with one report
    // label, and a report names each ID once.
    let conflict = [
        fixed("pin", "o", [0.0, 0.0]),
        fixed("@arc:arc", "o", [1.0, 0.0]),
    ];
    let p = Problem::new(&d, &conflict, &BTreeMap::new(), SolverOptions::default()).unwrap();
    let outcome = eas3l_constraints::solve(
        &p,
        &p.initial,
        &eas3l_constraints::Targets::none(),
        &eas3l_constraints::SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(
        outcome.conflicting_groups,
        [
            RowGroup::IntrinsicArc(0),
            RowGroup::Constraint(0),
            RowGroup::Constraint(1)
        ]
    );
    let result = solve_constraints(&d, &conflict, None, SolverOptions::default(), false);
    assert_eq!(result.report.conflicting_ids, ["@arc:arc", "pin"]);
}

#[test]
fn a_problem_solves_directly_through_the_generic_entry_point() {
    let d = line_document();
    let constraints = [
        fixed("pin", "a", [0.0, 0.0]),
        relation("length", K::Length, &["line"], Some(5.0)),
    ];
    let p = Problem::new(&d, &constraints, &BTreeMap::new(), SolverOptions::default()).unwrap();
    let outcome = eas3l_constraints::solve(
        &p,
        &p.initial,
        &eas3l_constraints::Targets::none(),
        &eas3l_constraints::SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert_eq!(outcome.rank, 3);
    assert_eq!(outcome.remaining_dof, 1);
    assert!(outcome.candidate.admitted().is_some());
}

/// `count` points in a row, spaced apart, so `2 * count` variables and no rows.
fn point_row(count: usize) -> Document {
    let mut d = Document::new("capacity");
    d.points = (0..count)
        .map(|i| point(format!("p{i:05}"), [i as f64 * 0.01, 0.0]))
        .collect();
    d
}
fn add_circle(d: &mut Document) {
    d.entities.push(Entity::Circle {
        id: "circle".into(),
        center: "p00000".into(),
        radius: 1.0,
        construction: false,
    });
}

#[test]
fn the_named_budget_is_the_policy_every_solve_is_admitted_against() {
    assert_eq!(MAX_SOLVER_VARIABLES, 4096);
    assert_eq!(MAX_SOLVER_ROWS, 8192);
    assert_eq!(SOLVER_BUDGET.max_variables, MAX_SOLVER_VARIABLES);
    assert_eq!(SOLVER_BUDGET.max_rows, MAX_SOLVER_ROWS);
}

#[test]
fn the_variable_limit_admits_its_exact_value_and_refuses_the_next() {
    let at_limit = point_row(MAX_SOLVER_VARIABLES / 2);
    let empty = BTreeMap::new();
    let options = SolverOptions::default();
    let p = Problem::new(&at_limit, &[], &empty, options).unwrap();
    assert_eq!(p.count(), MAX_SOLVER_VARIABLES);

    let mut over = at_limit.clone();
    add_circle(&mut over);
    let error = Problem::new(&over, &[], &empty, options).err().unwrap();
    assert_eq!(error.code, CAPACITY_EXCEEDED);
    assert_eq!(
        error.message,
        format!(
            "this sketch is too large for the constraint solver: {}",
            CapacityError::Variables {
                requested: MAX_SOLVER_VARIABLES + 1,
                limit: MAX_SOLVER_VARIABLES,
            }
        )
    );
}

#[test]
fn a_sketch_at_the_variable_limit_really_solves() {
    let d = point_row(MAX_SOLVER_VARIABLES / 2);
    let pin = [fixed("pin", "p00000", [0.0, 0.0])];
    let result = solve_constraints(&d, &pin, None, SolverOptions::default(), false);
    assert_eq!(result.report.status, SolveStatus::Underconstrained);
    assert_eq!(result.report.variable_count, MAX_SOLVER_VARIABLES);
    assert_eq!(result.report.rank, 2);
    assert_eq!(result.report.remaining_dof, MAX_SOLVER_VARIABLES - 2);
    assert_eq!(result.document, d);
}

fn rows_at_limit() -> (Document, Vec<Constraint>) {
    let d = line_document();
    let constraints = (0..MAX_SOLVER_ROWS / 2)
        .map(|i| fixed(&format!("pin{i:05}"), "a", [0.0, 0.0]))
        .collect();
    (d, constraints)
}

#[test]
fn the_row_limit_admits_its_exact_value_and_refuses_the_next() {
    let (d, mut constraints) = rows_at_limit();
    let empty = BTreeMap::new();
    let options = SolverOptions::default();
    let p = Problem::new(&d, &constraints, &empty, options).unwrap();
    assert_eq!(p.layout().rows, MAX_SOLVER_ROWS);

    constraints.push(relation("one-more", K::Horizontal, &["line"], None));
    let error = Problem::new(&d, &constraints, &empty, options)
        .err()
        .unwrap();
    assert_eq!(error.code, CAPACITY_EXCEEDED);
    assert_eq!(
        error.message,
        format!(
            "this sketch is too large for the constraint solver: {}",
            CapacityError::Rows {
                requested: MAX_SOLVER_ROWS + 1,
                limit: MAX_SOLVER_ROWS,
            }
        )
    );
}

#[test]
fn reference_dimensions_do_not_spend_the_row_budget() {
    let (d, mut constraints) = rows_at_limit();
    let mut measure = relation("measure", K::Length, &["line"], None);
    measure.mode = ConstraintMode::Reference;
    constraints.push(measure);
    let p = Problem::new(&d, &constraints, &BTreeMap::new(), SolverOptions::default()).unwrap();
    assert_eq!(p.layout().rows, MAX_SOLVER_ROWS);
}

#[test]
fn a_refused_solve_reports_its_own_status_and_returns_the_original_document() {
    let mut d = point_row(MAX_SOLVER_VARIABLES / 2);
    add_circle(&mut d);
    let targets = BTreeMap::from([("p00000".to_string(), [1.0, 1.0])]);
    for exact in [false, true] {
        let result = solve_constraints(&d, &[], Some(&targets), SolverOptions::default(), exact);
        assert_eq!(result.report.status, SolveStatus::CapacityExceeded);
        assert!(!result.success());
        assert_eq!(result.document, d);
        assert_eq!(result.report.diagnostics.len(), 1);
        assert_eq!(result.report.diagnostics[0].code, CAPACITY_EXCEEDED);
        assert_eq!(
            result.report.capacity_error().unwrap().code,
            CAPACITY_EXCEEDED
        );
        assert_eq!(
            serde_json::to_value(result.report.status).unwrap(),
            serde_json::json!("CAPACITY_EXCEEDED")
        );
    }
    let accepted = solve_constraints(&line_document(), &[], None, SolverOptions::default(), false);
    assert_eq!(accepted.report.capacity_error(), None);
}

#[test]
fn saved_validation_names_the_capacity_refusal_rather_than_blaming_the_geometry() {
    let mut d = point_row(MAX_SOLVER_VARIABLES / 2);
    add_circle(&mut d);
    let error = validate_saved_constraints(&d, &[]).unwrap_err();
    assert_eq!(error.code, CAPACITY_EXCEEDED);
    assert!(error.message.contains("too large"), "{}", error.message);

    let conflict = [fixed("one", "a", [0.0, 0.0]), fixed("two", "a", [1.0, 0.0])];
    let error = validate_saved_constraints(&line_document(), &conflict).unwrap_err();
    assert_eq!(error.code, "INVALID_SAVED_CONSTRAINTS");
}

#[test]
fn an_edit_past_the_budget_fails_as_a_capacity_command_error() {
    let mut model = Model::new("big");
    model.document.points = point_row(MAX_SOLVER_VARIABLES / 2).points;
    add_circle(&mut model.document);
    let workspace = Workspace::default().with_sketch(model.clone(), true);
    let error = apply_command(
        &workspace,
        &Command::AddConstraint {
            sketch_id: "big".into(),
            constraint: fixed("pin", "p00000", [0.0, 0.0]),
        },
    )
    .unwrap_err();
    assert_eq!(error.error.code, CAPACITY_EXCEEDED);
    assert!(error.error.message.contains("variables"));
    assert_eq!(
        error.report.as_ref().unwrap().status,
        SolveStatus::CapacityExceeded
    );

    // A sketch with no relation asks the solver nothing and stays publishable.
    assert!(validate_for_publication(&model).is_ok());
}
