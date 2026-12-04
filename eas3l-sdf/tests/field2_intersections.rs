//! Rust counterparts of `tests/test_easel_geometry.py::IntersectionTests`.
//!
//! The Python tests reached `line_line`, `line_circle`, `circle_circle`,
//! `IntersectionKind` and the `Segment2`/`Ray2`/`Circle2`/`RigidPlaneFrame`
//! input checks through `integrations/easel/kernel/geometry.py` and the
//! `sketch_numeric_intersection` / `NativeGeometry2` bindings. These tests call
//! the Rust functions those bindings call, with the same inputs, assertions and
//! tolerances. `assertAlmostEqual(.., places=7)` is `< 5e-8` here.
//!
//! `far_along_line_offset_does_not_merge_parallel_supports` is not repeated:
//! `field2::numeric_tests::frame_subnormal_direction_and_parallel_translation_are_stable`
//! asserts the same two segments and the same `Parallel` kind.

use eas3l_sdf::field2::{
    circle_circle, line_circle, line_line, Circle2, IntersectionKind, IntersectionResult, Ray2,
    RigidPlaneFrame, Segment2, Vec2,
};

fn segment(start: Vec2, end: Vec2) -> Segment2 {
    Segment2::new(start, end).unwrap()
}

fn circle(center: Vec2, radius: f64) -> Circle2 {
    Circle2::new(center, radius).unwrap()
}

fn assert_vector_almost_equal(first: Vec2, second: Vec2, places: i32) {
    let tolerance = 0.5 * 10f64.powi(-places);
    for (a, b) in first.into_iter().zip(second) {
        assert!((a - b).abs() < tolerance, "{first:?} != {second:?}");
    }
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_line_crossing_parallel_coincident_and_nearly_parallel`
#[test]
fn line_crossing_parallel_coincident_and_nearly_parallel() {
    let horizontal = segment([0.0, 0.0], [1.0, 0.0]);
    let crossing = line_line(&horizontal, &segment([2.0, -1.0], [2.0, 1.0])).unwrap();
    assert_eq!(crossing.kind, IntersectionKind::Point);
    // Beyond the finite first segment: the lines meet at their supports.
    assert_eq!(crossing.points, vec![[2.0, 0.0]]);
    assert_eq!(
        line_line(&horizontal, &segment([0.0, 1.0], [1.0, 1.0]))
            .unwrap()
            .kind,
        IntersectionKind::Parallel
    );
    assert_eq!(
        line_line(&horizontal, &segment([2.0, 0.0], [3.0, 0.0]))
            .unwrap()
            .kind,
        IntersectionKind::Coincident
    );
    assert_eq!(
        line_line(&horizontal, &segment([0.0, 1.0], [1.0, 1.0 + 1e-12]))
            .unwrap()
            .kind,
        IntersectionKind::Parallel
    );
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_tiny_directions_normalize_without_reciprocal_overflow`
#[test]
fn tiny_directions_normalize_without_reciprocal_overflow() {
    let tiny = segment([0.0, 0.0], [1e-310, 0.0]);
    assert_eq!(tiny.direction(), [1.0, 0.0]);
    assert_vector_almost_equal(
        Ray2::new([0.0, 0.0], [1e-320, 1e-320]).unwrap().direction,
        [0.5f64.sqrt(), 0.5f64.sqrt()],
        9,
    );
    assert_eq!(
        RigidPlaneFrame::default()
            .ray_hit([3.0, 4.0, 1.0], [0.0, 0.0, -1e-310])
            .unwrap(),
        Some([3.0, 4.0])
    );
    assert_eq!(circle([0.0, 0.0], 1e-300).radius, 1e-300);
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_malformed_numeric_input_is_a_value_error`
///
/// The Python test sends `True`, `"2"`, `None`, `complex(1, 0)` and `10**1000`,
/// and a non-iterable plane frame (`None`, `1`, `True`). The facade refuses every
/// one of those before Rust sees a number (Python types, a Python integer that
/// overflows a float, a non-sequence): facade-only, no Rust counterpart. The
/// contract Rust holds for the same constructors is that a non-finite number is
/// refused with `INVALID_GEOMETRY`, which the binding raises as the `ValueError`.
#[test]
fn malformed_numeric_input_is_refused() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let refused = [
            Circle2::new([0.0, 0.0], invalid).map(|_| ()),
            Circle2::new([invalid, 0.0], 1.0).map(|_| ()),
            Segment2::new([0.0, 0.0], [1.0, invalid]).map(|_| ()),
            Segment2::new([invalid, 0.0], [1.0, 0.0]).map(|_| ()),
            Ray2::new([0.0, invalid], [1.0, 0.0]).map(|_| ()),
            Ray2::new([0.0, 0.0], [invalid, 1.0]).map(|_| ()),
            RigidPlaneFrame::new([0.0, 0.0, invalid], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).map(|_| ()),
            RigidPlaneFrame::new([0.0; 3], [invalid, 0.0, 0.0], [0.0, 1.0, 0.0]).map(|_| ()),
            RigidPlaneFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, invalid, 0.0]).map(|_| ()),
        ];
        for result in refused {
            assert_eq!(
                result
                    .expect_err("a non-finite number must be refused")
                    .code,
                "INVALID_GEOMETRY",
                "{invalid}"
            );
        }
    }
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_line_circle_roots_and_tangency`
#[test]
fn line_circle_roots_and_tangency() {
    let disk = circle([0.0, 0.0], 2.0);
    let roots = line_circle(&segment([-1.0, 0.0], [1.0, 0.0]), &disk).unwrap();
    assert_eq!(roots.kind, IntersectionKind::TwoPoints);
    assert_eq!(roots.points, vec![[-2.0, 0.0], [2.0, 0.0]]);
    let tangent = line_circle(&segment([-1.0, 2.0], [1.0, 2.0]), &disk).unwrap();
    assert_eq!(tangent.kind, IntersectionKind::Tangent);
    assert_eq!(tangent.points, vec![[0.0, 2.0]]);
    assert_eq!(
        line_circle(&segment([-1.0, 3.0], [1.0, 3.0]), &disk)
            .unwrap()
            .kind,
        IntersectionKind::None
    );
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_circle_circle_crossing_tangent_contained_and_coincident`
#[test]
fn circle_circle_crossing_tangent_contained_and_coincident() {
    let a = circle([0.0, 0.0], 2.0);
    let crossing = circle_circle(&a, &circle([2.0, 0.0], 2.0)).unwrap();
    assert_eq!(crossing.kind, IntersectionKind::TwoPoints);
    assert_vector_almost_equal(crossing.points[0], [1.0, -(3f64.sqrt())], 9);
    assert_vector_almost_equal(crossing.points[1], [1.0, 3f64.sqrt()], 9);
    for (other, point) in [
        (circle([4.0, 0.0], 2.0), [2.0, 0.0]),
        (circle([1.0, 0.0], 1.0), [2.0, 0.0]),
    ] {
        let tangent = circle_circle(&a, &other).unwrap();
        assert_eq!(tangent.kind, IntersectionKind::Tangent);
        assert_eq!(tangent.points, vec![point]);
    }
    for other in [
        circle([0.0, 0.0], 1.0),
        circle([0.5, 0.0], 1.0),
        circle([5.0, 0.0], 2.0),
    ] {
        assert_eq!(
            circle_circle(&a, &other).unwrap().kind,
            IntersectionKind::None
        );
    }
    assert_eq!(
        circle_circle(&a, &a).unwrap().kind,
        IntersectionKind::Coincident
    );
}

/// `tests/test_easel_geometry.py::IntersectionTests::test_intersections_are_scale_and_translation_aware`
#[test]
fn intersections_are_scale_and_translation_aware() {
    for scale in [1e-3, 1.0, 1e6] {
        let c = [1000.0 * scale, -2000.0 * scale];
        let disk = circle(c, 2.0 * scale);
        let line = segment([c[0] - scale, c[1]], [c[0] + scale, c[1]]);
        let result = line_circle(&line, &disk).unwrap();
        assert_eq!(result.kind, IntersectionKind::TwoPoints, "scale {scale}");
        for root in &result.points {
            assert!(
                (disk.distance(*root).unwrap() / scale).abs() < 5e-8,
                "scale {scale}: line root {root:?}"
            );
        }
        let result =
            circle_circle(&disk, &circle([c[0] + 2.0 * scale, c[1]], 2.0 * scale)).unwrap();
        assert_eq!(result.kind, IntersectionKind::TwoPoints, "scale {scale}");
        for root in &result.points {
            assert!(
                (disk.distance(*root).unwrap() / scale).abs() < 5e-8,
                "scale {scale}: circle root {root:?}"
            );
        }
    }
}

/// `tests/test_easel_geometry.py::IntersectionTests` (`IntersectionKind` and the
/// `kind`/`points` payload the facade's enum and `IntersectionResult` were built from).
///
/// The Python `IntersectionKind` enum is a facade type; the contract Rust holds
/// for it is the serialized name of each kind and the result's shape.
#[test]
fn intersection_kinds_and_results_serialize_under_the_facade_names() {
    for (kind, name) in [
        (IntersectionKind::None, "none"),
        (IntersectionKind::Point, "point"),
        (IntersectionKind::Tangent, "tangent"),
        (IntersectionKind::TwoPoints, "two_points"),
        (IntersectionKind::Parallel, "parallel"),
        (IntersectionKind::Coincident, "coincident"),
    ] {
        assert_eq!(serde_json::to_value(kind).unwrap(), name);
        assert_eq!(
            serde_json::from_value::<IntersectionKind>(serde_json::json!(name)).unwrap(),
            kind
        );
    }
    let roots = line_circle(&segment([-1.0, 0.0], [1.0, 0.0]), &circle([0.0, 0.0], 2.0)).unwrap();
    assert_eq!(
        serde_json::to_value(&roots).unwrap(),
        serde_json::json!({"kind": "two_points", "points": [[-2.0, 0.0], [2.0, 0.0]]})
    );
    let restored: IntersectionResult =
        serde_json::from_value(serde_json::to_value(&roots).unwrap()).unwrap();
    assert_eq!(restored, roots);
}
