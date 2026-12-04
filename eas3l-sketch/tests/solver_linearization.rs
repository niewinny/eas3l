//! Rust counterparts of the `_Problem` tests in `tests/test_easel_solver_contracts.py`.
//!
//! `_Problem` was the Python face of `NativeSketchLinearization` (`py_sketch_authoring.rs`), a
//! thin pyclass over `eas3l_sketch::solver::Problem`: `layout` reads `initial`, `count`,
//! `scale`, `origin`, `linear_tol`, `point_indices`, `circle_indices` and
//! `intrinsic_arc_tolerances`; `equations` is `Problem::equations`. All of those are public, so
//! these tests call `Problem` directly.
//!
//! The Jacobian test keeps what made the Python test independent: its residual and derivative
//! oracle (`oracle_rows`) is written from elementary geometry (cross and dot products, `atan2`,
//! distances), shares no code with the solver's forward-mode jets, and is differentiated by
//! central differences here. (The unit test in `solver.rs` differences the solver's own
//! `equations`, which does not check the equations against the geometry.)

use eas3l_model::sketch::{Constraint, ConstraintKind as K, Document, Domain, Entity, Point};
use eas3l_sketch::solver::{
    solve_constraints, validate_constraints, Problem, SolveStatus, SolverOptions, CAPACITY_EXCEEDED,
};
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

type P = [f64; 2];

/// `assert_allclose(actual, desired, rtol, atol)`: `|actual - desired| <= atol + rtol * |desired|`.
fn assert_close(actual: f64, desired: f64, rtol: f64, atol: f64, label: &str) {
    assert!(
        (actual - desired).abs() <= atol + rtol * desired.abs(),
        "{label}: {actual} is not close to {desired}"
    );
}

/// `document(points, entities)` of the Python module at its default scale 1 and offset (0, 0):
/// id `contracts`, domain (-20, -20) to (20, 20), revision 11.
fn document(points: Vec<(String, P)>, entities: Vec<Entity>) -> Document {
    let mut document = Document::new("contracts");
    document.revision = 11;
    document.domain = Domain {
        minimum: [-20.0, -20.0],
        maximum: [20.0, 20.0],
    };
    document.points = points
        .into_iter()
        .map(|(id, position)| Point {
            id,
            position,
            role: "authored".into(),
        })
        .collect();
    document.entities = entities;
    document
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

fn circle(id: &str, center: &str, radius: f64) -> Entity {
    Entity::Circle {
        id: id.into(),
        center: center.into(),
        radius,
        construction: false,
    }
}

/// `ArcEntity(id, start, end, center, False)`: the Python default extension is `tangent_rays`.
fn arc(id: &str, start: &str, end: &str, center: &str) -> Entity {
    Entity::Arc {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        center: center.into(),
        clockwise: false,
        construction: false,
        extension: "tangent_rays".into(),
    }
}

/// `jacobian_document()` of the Python module.
fn jacobian_document() -> Document {
    document(
        [
            ("a", [1.0, 2.0]),
            ("b", [5.0, 3.0]),
            ("c", [-2.0, 4.0]),
            ("d", [1.0, 8.0]),
            ("p", [2.0, 5.0]),
            ("o", [0.0, 0.0]),
            ("s", [3.0, 0.0]),
            ("e", [0.0, 3.0]),
            ("o2", [6.0, 0.0]),
            ("e2", [6.0, -3.0]),
            ("t", [3.0, -4.0]),
            ("ca", [-3.0, -2.0]),
            ("cb", [4.0, -2.0]),
        ]
        .into_iter()
        .map(|(id, position)| (id.to_string(), position))
        .collect(),
        vec![
            line("lineA", "a", "b"),
            line("lineB", "c", "d"),
            line("tangent", "t", "s"),
            circle("circleA", "ca", 2.7),
            circle("circleB", "cb", 1.6),
            arc("arcA", "s", "e", "o"),
            arc("arcB", "s", "e2", "o2"),
        ],
    )
}

/// `Constraint(id, kind, references, value, datum=..., datum_angle=...)`.
fn constraint(
    id: &str,
    kind: K,
    references: &[&str],
    value: Option<f64>,
    datum: &[f64],
    datum_angle: f64,
) -> Constraint {
    let mut constraint =
        Constraint::new(id, kind, references.iter().map(|r| r.to_string()).collect());
    constraint.value = value;
    constraint.datum = datum.to_vec();
    constraint.datum_angle = datum_angle;
    constraint
}

/// `constraint_cases()` of the Python module: every supported kind, with the variants that
/// change the row shape (one line against two points, a point against a line offset, ...).
fn constraint_cases() -> Vec<Constraint> {
    let plain = |id, kind, refs: &[&str]| constraint(id, kind, refs, None, &[], 0.0);
    let valued = |id, kind, refs: &[&str], value| constraint(id, kind, refs, Some(value), &[], 0.0);
    vec![
        constraint("fixed", K::FixedPoint, &["a"], None, &[0.5, 1.0], 0.0),
        plain("coincident", K::Coincident, &["a", "c"]),
        constraint("horizontal", K::Horizontal, &["lineA"], None, &[], 0.37),
        constraint(
            "horizontal-points",
            K::Horizontal,
            &["a", "b"],
            None,
            &[],
            -0.2,
        ),
        constraint("vertical", K::Vertical, &["lineA"], None, &[], 0.37),
        constraint("vertical-points", K::Vertical, &["a", "b"], None, &[], -0.2),
        plain("on-line", K::PointOnLine, &["p", "lineA"]),
        plain("on-segment", K::PointOnSegment, &["p", "lineA"]),
        plain("on-circle", K::PointOnCircle, &["p", "circleA"]),
        plain("on-arc", K::PointOnArc, &["p", "arcA"]),
        plain("parallel", K::Parallel, &["lineA", "lineB"]),
        plain("perpendicular", K::Perpendicular, &["lineA", "lineB"]),
        plain("collinear", K::Collinear, &["lineA", "lineB"]),
        valued("distance", K::Distance, &["a", "c"], 3.4),
        valued("length", K::Length, &["lineA"], 4.5),
        constraint(
            "horizontal-distance",
            K::HorizontalDistance,
            &["a", "c"],
            Some(-2.3),
            &[],
            0.37,
        ),
        constraint(
            "vertical-distance",
            K::VerticalDistance,
            &["a", "c"],
            Some(1.7),
            &[],
            0.37,
        ),
        valued("point-offset", K::SignedOffset, &["p", "lineB"], -1.2),
        valued("line-offset", K::SignedOffset, &["lineA", "lineB"], -1.2),
        constraint("axis-angle", K::Angle, &["lineA"], Some(-0.2), &[], 0.37),
        valued("pair-angle", K::Angle, &["lineA", "lineB"], 0.8),
        valued("circle-radius", K::Radius, &["circleA"], 2.0),
        valued("arc-radius", K::Radius, &["arcA"], 2.5),
        valued("diameter", K::Diameter, &["circleA"], 5.5),
        plain("equal-length", K::EqualLength, &["lineA", "lineB"]),
        plain("equal-radius", K::EqualRadius, &["circleA", "arcA"]),
        plain("midpoint-line", K::Midpoint, &["p", "lineA"]),
        plain("midpoint-points", K::Midpoint, &["p", "a", "b"]),
        plain("concentric", K::Concentric, &["circleA", "arcA"]),
        plain("line-arc-tangent", K::Tangent, &["tangent", "arcA", "s"]),
        constraint(
            "arc-arc-tangent",
            K::Tangent,
            &["arcA", "arcB", "s"],
            None,
            &[-1.0],
            0.0,
        ),
    ]
}

/// Every `ConstraintKind`. The exhaustive `match` makes a new kind a compile error here, so
/// the "cases cover every kind" assertion cannot go stale (`set(K)` of the Python test).
fn every_kind() -> Vec<K> {
    let all = [
        K::FixedPoint,
        K::Coincident,
        K::Horizontal,
        K::Vertical,
        K::PointOnLine,
        K::PointOnSegment,
        K::PointOnCircle,
        K::PointOnArc,
        K::Parallel,
        K::Perpendicular,
        K::Collinear,
        K::Distance,
        K::Length,
        K::HorizontalDistance,
        K::VerticalDistance,
        K::SignedOffset,
        K::Angle,
        K::Radius,
        K::Diameter,
        K::EqualLength,
        K::EqualRadius,
        K::Midpoint,
        K::Concentric,
        K::Tangent,
    ];
    for kind in all {
        match kind {
            K::FixedPoint
            | K::Coincident
            | K::Horizontal
            | K::Vertical
            | K::PointOnLine
            | K::PointOnSegment
            | K::PointOnCircle
            | K::PointOnArc
            | K::Parallel
            | K::Perpendicular
            | K::Collinear
            | K::Distance
            | K::Length
            | K::HorizontalDistance
            | K::VerticalDistance
            | K::SignedOffset
            | K::Angle
            | K::Radius
            | K::Diameter
            | K::EqualLength
            | K::EqualRadius
            | K::Midpoint
            | K::Concentric
            | K::Tangent => {}
        }
    }
    all.to_vec()
}

fn vector(a: P, b: P) -> P {
    [b[0] - a[0], b[1] - a[1]]
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn norm(a: P) -> f64 {
    a[0].hypot(a[1])
}

fn distance(a: P, b: P) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// `(value + pi) % tau - pi` with Python's non-negative modulo.
fn wrap(value: f64) -> f64 {
    (value + PI).rem_euclid(TAU) - PI
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    Length,
    Angle,
}

/// World-unit residuals from elementary geometry, without solver jet math: the Python
/// `oracle_rows`, branch for branch. Returns the rows and the unit of each.
fn oracle_rows(
    document: &Document,
    constraint: &Constraint,
    points: &BTreeMap<String, P>,
    circles: &BTreeMap<String, f64>,
) -> (Vec<f64>, Vec<Unit>) {
    let refs = &constraint.references;
    let kind = constraint.kind;
    let linear = |values: Vec<f64>| {
        let units = vec![Unit::Length; values.len()];
        (values, units)
    };
    let angular = |value: f64| (vec![value], vec![Unit::Angle]);
    let point = |key: &str| points[key];
    // A line's start and its direction vector.
    let line_of = |key: &str| match document.entity(key) {
        Some(Entity::Line { start, end, .. }) => {
            let start = point(start);
            (start, vector(start, point(end)))
        }
        other => panic!("{key} is not a line: {other:?}"),
    };
    // A circle or arc's centre and radius; an arc's radius is its centre-to-start distance.
    let round_of = |key: &str| match document.entity(key) {
        Some(Entity::Circle { center, .. }) => (point(center), circles[key]),
        Some(Entity::Arc { center, start, .. }) => {
            (point(center), distance(point(center), point(start)))
        }
        other => panic!("{key} is not round: {other:?}"),
    };

    let axis = [constraint.datum_angle.cos(), constraint.datum_angle.sin()];
    let normal = [-axis[1], axis[0]];
    let value = || constraint.value.expect("a driving dimension has a value");
    let measured = match kind {
        K::FixedPoint => {
            let datum = [constraint.datum[0], constraint.datum[1]];
            return linear(vector(datum, point(&refs[0])).to_vec());
        }
        K::Coincident => return linear(vector(point(&refs[1]), point(&refs[0])).to_vec()),
        K::Horizontal | K::Vertical => {
            let direction = if refs.len() == 1 {
                line_of(&refs[0]).1
            } else {
                vector(point(&refs[0]), point(&refs[1]))
            };
            return linear(vec![dot(
                direction,
                if kind == K::Horizontal { normal } else { axis },
            )]);
        }
        K::PointOnLine | K::PointOnSegment => {
            let (anchor, direction) = line_of(&refs[1]);
            return linear(vec![
                cross(direction, vector(anchor, point(&refs[0]))) / norm(direction),
            ]);
        }
        K::PointOnCircle | K::PointOnArc => {
            let (center, radius) = round_of(&refs[1]);
            return linear(vec![distance(center, point(&refs[0])) - radius]);
        }
        K::Parallel | K::Perpendicular | K::Collinear => {
            let (a, u) = line_of(&refs[0]);
            let (b, v) = line_of(&refs[1]);
            let orientation = (if kind == K::Perpendicular {
                dot(u, v)
            } else {
                cross(u, v)
            }) / (norm(u) * norm(v));
            if kind == K::Collinear {
                return (
                    vec![orientation, cross(v, vector(b, a)) / norm(v)],
                    vec![Unit::Angle, Unit::Length],
                );
            }
            return angular(orientation);
        }
        K::Midpoint => {
            let (a, b) = match (refs.len() == 2)
                .then(|| document.entity(&refs[1]))
                .flatten()
            {
                Some(Entity::Line { start, end, .. }) => (point(start), point(end)),
                _ => (point(&refs[1]), point(&refs[2])),
            };
            let midpoint = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            return linear(vector(midpoint, point(&refs[0])).to_vec());
        }
        K::Concentric => {
            return linear(vector(round_of(&refs[1]).0, round_of(&refs[0]).0).to_vec())
        }
        K::EqualLength => {
            return linear(vec![norm(line_of(&refs[0]).1) - norm(line_of(&refs[1]).1)])
        }
        K::EqualRadius => return linear(vec![round_of(&refs[0]).1 - round_of(&refs[1]).1]),
        K::Tangent => {
            let a = document.entity(&refs[0]).expect("tangent entity");
            let b = document.entity(&refs[1]).expect("tangent entity");
            let shared = point(&refs[2]);
            let is_line = |e: &Entity| matches!(e, Entity::Line { .. });
            if is_line(a) || is_line(b) {
                let (segment, arc) = if is_line(a) { (a, b) } else { (b, a) };
                let Entity::Arc { center, .. } = arc else {
                    panic!("a tangent line pairs with an arc")
                };
                let u = line_of(segment.id()).1;
                let v = vector(point(center), shared);
                return angular(dot(u, v) / (norm(u) * norm(v)));
            }
            let (Entity::Arc { center: ca, .. }, Entity::Arc { center: cb, .. }) = (a, b) else {
                panic!("two tangent arcs")
            };
            let u = vector(point(ca), shared);
            let v = vector(point(cb), shared);
            return angular(cross(u, v) / (norm(u) * norm(v)));
        }
        K::Distance => distance(point(&refs[0]), point(&refs[1])),
        K::Length => norm(line_of(&refs[0]).1),
        K::HorizontalDistance | K::VerticalDistance => dot(
            vector(point(&refs[0]), point(&refs[1])),
            if kind == K::HorizontalDistance {
                axis
            } else {
                normal
            },
        ),
        K::Radius | K::Diameter => {
            round_of(&refs[0]).1 * if kind == K::Diameter { 2.0 } else { 1.0 }
        }
        K::SignedOffset => {
            let a = if points.contains_key(&refs[0]) {
                point(&refs[0])
            } else {
                line_of(&refs[0]).0
            };
            let (b, direction) = line_of(&refs[1]);
            let measured = cross(direction, vector(b, a)) / norm(direction);
            if document.entity(&refs[0]).is_some() {
                let other = line_of(&refs[0]).1;
                return (
                    vec![
                        measured - value(),
                        cross(other, direction) / (norm(other) * norm(direction)),
                    ],
                    vec![Unit::Length, Unit::Angle],
                );
            }
            measured
        }
        K::Angle => {
            let direction = line_of(&refs[0]).1;
            let mut measured = direction[1].atan2(direction[0]) - constraint.datum_angle;
            if refs.len() == 2 {
                let other = line_of(&refs[1]).1;
                measured = cross(direction, other).atan2(dot(direction, other));
            }
            return angular(wrap(measured - value()));
        }
    };
    linear(vec![measured - value()])
}

/// tests/test_easel_solver_contracts.py::AnalyticJacobianContracts::test_every_supported_kind_matches_an_independent_geometry_derivative
#[test]
fn every_supported_kind_matches_an_independent_geometry_derivative() {
    let doc = jacobian_document();
    let cases = constraint_cases();
    // `{constraint.kind for constraint in constraint_cases()} == set(K)`
    let mut covered: Vec<String> = cases.iter().map(|c| format!("{:?}", c.kind)).collect();
    covered.sort();
    covered.dedup();
    let mut all: Vec<String> = every_kind().iter().map(|k| format!("{k:?}")).collect();
    all.sort();
    assert_eq!(covered, all);
    assert_eq!(cases.len(), 31);

    let options = SolverOptions::default();
    for constraint in cases {
        let label = format!("{:?} {}", constraint.kind, constraint.id);
        let constraints = [constraint.clone()];
        validate_constraints(&doc, &constraints).unwrap();
        let problem = Problem::new(&doc, &constraints, &BTreeMap::new(), options).unwrap();
        let scale = problem.scale;

        // `oracle(coordinates)`: the elementary-geometry rows at a coordinate vector, with the
        // intrinsic arc rows (start and end equally far from the centre) first.
        let oracle = |coordinates: &DVector<f64>| -> (Vec<f64>, Vec<Unit>) {
            let points: BTreeMap<String, P> = problem
                .point_indices()
                .iter()
                .map(|(key, &index)| {
                    (
                        key.clone(),
                        [
                            problem.origin[0] + coordinates[index] * scale,
                            problem.origin[1] + coordinates[index + 1] * scale,
                        ],
                    )
                })
                .collect();
            let radii: BTreeMap<String, f64> = problem
                .circle_indices()
                .iter()
                .map(|(key, &index)| (key.clone(), coordinates[index] * scale))
                .collect();
            let mut rows: Vec<f64> = doc
                .entities
                .iter()
                .filter_map(|entity| match entity {
                    Entity::Arc {
                        start, end, center, ..
                    } => Some(
                        distance(points[start], points[center])
                            - distance(points[end], points[center]),
                    ),
                    _ => None,
                })
                .collect();
            let (own, units) = oracle_rows(&doc, &constraint, &points, &radii);
            rows.extend(own);
            (rows, units)
        };

        let (residual, jacobian, owners) = problem.equations(&problem.initial).unwrap();
        let (expected, units) = oracle(&problem.initial);
        let mut multipliers: Vec<f64> = owners
            .iter()
            .filter_map(|owner| owner.strip_prefix("@arc:"))
            .map(|arc| problem.intrinsic_arc_tolerances()[arc] * scale)
            .collect();
        multipliers.extend(units.iter().map(|unit| match unit {
            Unit::Length => options.length_tolerance,
            Unit::Angle => options.angle_tolerance,
        }));
        assert_eq!(residual.len(), expected.len(), "{label}: row count");
        assert_eq!(multipliers.len(), expected.len(), "{label}: multipliers");
        for row in 0..expected.len() {
            assert_close(
                residual[row] * multipliers[row],
                expected[row],
                1e-11,
                1e-12,
                &format!("{label} residual row {row}"),
            );
        }

        let count = problem.count();
        assert_eq!(jacobian.shape(), (expected.len(), count), "{label}");
        let step = 1e-6;
        let mut numerical = DMatrix::<f64>::zeros(expected.len(), count);
        for column in 0..count {
            let mut up = problem.initial.clone();
            let mut down = problem.initial.clone();
            up[column] += step;
            down[column] -= step;
            let (high, _) = oracle(&up);
            let (low, _) = oracle(&down);
            for row in 0..expected.len() {
                numerical[(row, column)] = (high[row] - low[row]) / (2.0 * step * scale);
            }
        }
        for row in 0..expected.len() {
            for column in 0..count {
                assert_close(
                    jacobian[(row, column)] * multipliers[row] / scale,
                    numerical[(row, column)],
                    3e-6,
                    2e-8,
                    &format!("{label} jacobian row {row} column {column}"),
                );
            }
        }
    }
}

/// tests/test_easel_solver_contracts.py::SupportedSolveContracts::test_a_sketch_past_the_solver_budget_refuses_with_its_own_status
#[test]
fn a_sketch_past_the_solver_budget_refuses_with_its_own_status() {
    // Two coordinates per point and one per radius: 4097, one past the limit.
    let original = document(
        (0..2048)
            .map(|i| (format!("p{i:04}"), [i as f64 * 0.01, 0.0]))
            .collect(),
        vec![circle("circle", "p0000", 1.0)],
    );
    let result = solve_constraints(&original, &[], None, SolverOptions::default(), false);
    assert!(!result.success());
    assert_eq!(result.report.status, SolveStatus::CapacityExceeded);
    assert_eq!(result.report.diagnostics[0].code, "CAPACITY_EXCEEDED");
    assert!(
        result.report.diagnostics[0]
            .message
            .contains("4097 variables exceed the limit of 4096"),
        "{}",
        result.report.diagnostics[0].message
    );
    // `assertIs(result.document, original)`: the original source comes back unchanged.
    assert_eq!(result.document, original);

    // `_Problem(np, original, (), None, SolverOptions())` raised with the same code.
    let refused = Problem::new(&original, &[], &BTreeMap::new(), SolverOptions::default())
        .err()
        .expect("the linearization is refused past the budget");
    assert_eq!(refused.code, CAPACITY_EXCEEDED);
    assert_eq!(refused.code, "CAPACITY_EXCEEDED");
    assert!(
        refused
            .message
            .contains("4097 variables exceed the limit of 4096"),
        "{}",
        refused.message
    );
}
