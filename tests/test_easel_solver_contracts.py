"""Independent geometry/Jacobian oracles and supported solver behavior contracts."""

import copy
import math
import unittest

import numpy as np

from eas3l_native.sketch import (
    ArcEntity,
    CircleEntity,
    Constraint,
    LineEntity,
    Point,
    RectDomain,
    RigidPlaneFrame,
    SketchDocument,
    SolverOptions,
    solve_constraints,
)


def document(points, entities=(), *, scale=1.0, offset=(0.0, 0.0)):
    def transformed(position):
        return tuple(offset[i] + position[i] * scale for i in (0, 1))

    return SketchDocument(
        "contracts",
        RigidPlaneFrame(),
        RectDomain(transformed((-20, -20)), transformed((20, 20))),
        tuple(Point(key, transformed(position)) for key, position in points),
        tuple(
            copy.replace(entity, radius=entity.radius * scale)
            if isinstance(entity, CircleEntity)
            else entity
            for entity in entities
        ),
        revision=11,
    )


def fixed(point_id, position):
    return Constraint("fix-" + point_id, "FIXED_POINT", (point_id,), datum=position)


def positions(doc):
    return {point.id: point.position for point in doc.points}


def vector(a, b):
    return (b[0] - a[0], b[1] - a[1])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def norm(a):
    return math.hypot(*a)


class SupportedSolveContracts(unittest.TestCase):
    def assertSuccess(self, result):
        self.assertTrue(result.success, result.report)
        self.assertLessEqual(result.report.max_residual, 1)
        self.assertEqual(result.document.revision, 11)

    def test_coincident_keeps_distinct_source_ids(self):
        original = document((("a", (1, 2)), ("p", (3, 4))))
        result = solve_constraints(
            original, (fixed("a", (1, 2)), Constraint("same", "COINCIDENT", ("a", "p")))
        )
        self.assertSuccess(result)
        self.assertEqual({point.id for point in result.document.points}, {"a", "p"})
        self.assertAlmostEqual(math.dist(*positions(result.document).values()), 0)
        self.assertEqual(positions(original)["p"], (3, 4))

    def test_point_pair_vertical_and_signed_datum_distances(self):
        original = document((("a", (1, 2)), ("p", (4, 5))))
        constraints = (
            fixed("a", (1, 2)),
            Constraint(
                "horizontal-distance",
                "HORIZONTAL_DISTANCE",
                ("a", "p"),
                -3,
                datum_angle=math.pi / 2,
            ),
            Constraint(
                "vertical-distance",
                "VERTICAL_DISTANCE",
                ("a", "p"),
                2,
                datum_angle=math.pi / 2,
            ),
        )
        result = solve_constraints(original, constraints)
        self.assertSuccess(result)
        np.testing.assert_allclose(positions(result.document)["p"], (-1, -1), atol=1e-7)
        vertical = solve_constraints(
            original,
            (fixed("a", (1, 2)), Constraint("vertical", "VERTICAL", ("a", "p"))),
        )
        self.assertSuccess(vertical)
        self.assertAlmostEqual(positions(vertical.document)["p"][0], 1)

    def test_parallel_perpendicular_and_equal_length_are_real_solves(self):
        original = document(
            (("a", (0, 0)), ("b", (4, 0)), ("c", (0, 2)), ("d", (3, 3))),
            (LineEntity("first", "a", "b"), LineEntity("second", "c", "d")),
        )
        anchors = (fixed("a", (0, 0)), fixed("b", (4, 0)), fixed("c", (0, 2)))
        for kind in ("PARALLEL", "PERPENDICULAR"):
            with self.subTest(kind=kind):
                result = solve_constraints(
                    original,
                    (
                        *anchors,
                        Constraint("relation", kind, ("first", "second")),
                        Constraint("length", "LENGTH", ("second",), 3),
                    ),
                )
                self.assertSuccess(result)
                points = positions(result.document)
                u, v = (
                    vector(points["a"], points["b"]),
                    vector(points["c"], points["d"]),
                )
                residual = cross(u, v) if kind == "PARALLEL" else dot(u, v)
                self.assertLess(abs(residual) / (norm(u) * norm(v)), 1e-8)
                self.assertAlmostEqual(norm(v), 3, places=7)
        result = solve_constraints(
            original,
            (
                *anchors,
                Constraint("equal", "EQUAL_LENGTH", ("first", "second")),
                Constraint("horizontal", "HORIZONTAL", ("second",)),
            ),
        )
        self.assertSuccess(result)
        points = positions(result.document)
        self.assertAlmostEqual(math.dist(points["c"], points["d"]), 4)

    def test_collinear_and_signed_line_offset_include_parallelism(self):
        original = document(
            (("a", (0, 0)), ("b", (4, 0)), ("c", (0, 2)), ("d", (3, 3))),
            (LineEntity("first", "a", "b"), LineEntity("second", "c", "d")),
        )
        anchors = (fixed("a", (0, 0)), fixed("b", (4, 0)))
        collinear = solve_constraints(
            original,
            (*anchors, Constraint("same-line", "COLLINEAR", ("first", "second"))),
        )
        self.assertSuccess(collinear)
        points = positions(collinear.document)
        self.assertAlmostEqual(points["c"][1], 0, places=7)
        self.assertAlmostEqual(points["d"][1], 0, places=7)
        offset = solve_constraints(
            original,
            (
                *anchors,
                Constraint("offset", "SIGNED_OFFSET", ("second", "first"), -1.5),
            ),
        )
        self.assertSuccess(offset)
        points = positions(offset.document)
        self.assertAlmostEqual(points["c"][1], -1.5, places=7)
        self.assertAlmostEqual(points["d"][1], -1.5, places=7)

    def test_midpoint_forms_preserve_authored_reference_identity(self):
        original = document(
            (("a", (0, 0)), ("b", (4, 2)), ("p", (4, 4))),
            (LineEntity("line", "a", "b"),),
        )
        for references in (("p", "line"), ("p", "a", "b")):
            with self.subTest(references=references):
                result = solve_constraints(
                    original,
                    (
                        fixed("a", (0, 0)),
                        fixed("b", (4, 2)),
                        Constraint("midpoint", "MIDPOINT", references),
                    ),
                )
                self.assertSuccess(result)
                np.testing.assert_allclose(
                    positions(result.document)["p"], (2, 1), atol=1e-7
                )
                self.assertEqual(len(result.document.points), 3)

    def test_concentric_equal_radius_and_diameter(self):
        original = document(
            (("a", (0, 0)), ("b", (4, 2))),
            (CircleEntity("first", "a", 2), CircleEntity("second", "b", 1)),
        )
        result = solve_constraints(
            original,
            (
                fixed("a", (0, 0)),
                Constraint("center", "CONCENTRIC", ("first", "second")),
                Constraint("diameter", "DIAMETER", ("first",), 6),
                Constraint("equal-radius", "EQUAL_RADIUS", ("first", "second")),
            ),
        )
        self.assertSuccess(result)
        np.testing.assert_allclose(positions(result.document)["b"], (0, 0), atol=1e-7)
        for entity in result.document.entities:
            self.assertAlmostEqual(entity.radius, 3)
        self.assertEqual(original.entities[1].radius, 1)

    def test_distance_and_point_on_circle_preserve_hard_radius_during_drag(self):
        original = document(
            (("o", (0, 0)), ("p", (2, 2))), (CircleEntity("circle", "o", 3),)
        )
        result = solve_constraints(
            original,
            (
                fixed("o", (0, 0)),
                Constraint("radius", "RADIUS", ("circle",), 3),
                Constraint("on", "POINT_ON_CIRCLE", ("p", "circle")),
            ),
            {"p": (4, 4)},
        )
        self.assertSuccess(result)
        p = positions(result.document)["p"]
        self.assertAlmostEqual(math.hypot(*p), 3, places=7)
        self.assertAlmostEqual(p[0], p[1], places=7)
        self.assertAlmostEqual(result.report.target_error, math.sqrt(32) - 3, places=6)
        distance = solve_constraints(
            original,
            (fixed("o", (0, 0)), Constraint("distance", "DISTANCE", ("o", "p"), 5)),
        )
        self.assertSuccess(distance)
        self.assertAlmostEqual(math.hypot(*positions(distance.document)["p"]), 5)

    def test_finite_segment_and_arc_accept_feasible_interior_drags(self):
        line = document(
            (("a", (0, 0)), ("b", (5, 0)), ("p", (2, 1))),
            (LineEntity("line", "a", "b"),),
        )
        result = solve_constraints(
            line,
            (
                fixed("a", (0, 0)),
                fixed("b", (5, 0)),
                Constraint("on", "POINT_ON_SEGMENT", ("p", "line")),
            ),
            {"p": (4, 3)},
        )
        self.assertSuccess(result)
        np.testing.assert_allclose(positions(result.document)["p"], (4, 0), atol=1e-7)
        arc = document(
            (("a", (3, 0)), ("b", (0, 3)), ("o", (0, 0)), ("p", (2, 2))),
            (ArcEntity("arc", "a", "b", "o", False),),
        )
        result = solve_constraints(
            arc,
            (
                fixed("a", (3, 0)),
                fixed("b", (0, 3)),
                fixed("o", (0, 0)),
                Constraint("on", "POINT_ON_ARC", ("p", "arc")),
            ),
            {"p": (1, 4)},
        )
        self.assertSuccess(result)
        point = positions(result.document)["p"]
        self.assertAlmostEqual(norm(point), 3, places=7)
        self.assertGreater(point[0], 0)
        self.assertGreater(point[1], 0)
        # Solver feasibility uses its positional tolerance, separately from the
        # stricter analytic point-on-curve query and soft-target objective.
        self.assertLessEqual(
            abs(result.report.target_error - (math.sqrt(17) - 3)),
            SolverOptions().length_tolerance,
        )
        arc_geometry = result.document.source_geometry("arc")
        self.assertLessEqual(
            arc_geometry.distance(point), SolverOptions().length_tolerance
        )
        self.assertTrue(arc_geometry.contains_angle(math.atan2(point[1], point[0])))

    def test_point_offset_and_one_line_angle_follow_oriented_datums(self):
        original = document(
            (("a", (0, 0)), ("b", (0, 3)), ("p", (1, 2))),
            (LineEntity("line", "a", "b"),),
        )
        result = solve_constraints(
            original,
            (
                fixed("a", (0, 0)),
                fixed("b", (0, 3)),
                Constraint("offset", "SIGNED_OFFSET", ("p", "line"), -2),
            ),
        )
        self.assertSuccess(result)
        np.testing.assert_allclose(positions(result.document)["p"], (2, 2), atol=1e-7)
        result = solve_constraints(
            original,
            (
                fixed("a", (0, 0)),
                Constraint("length", "LENGTH", ("line",), 5),
                Constraint("angle", "ANGLE", ("line",), -0.3, datum_angle=0.7),
            ),
        )
        self.assertSuccess(result)
        direction = vector(*[positions(result.document)[key] for key in ("a", "b")])
        self.assertAlmostEqual(norm(direction), 5, places=7)
        self.assertAlmostEqual(math.atan2(direction[1], direction[0]), 0.4, places=7)
        self.assertAlmostEqual(
            dict(result.report.measurements)["angle"], -0.3, places=7
        )

    def test_oriented_angle_crosses_atan_wrap_without_changing_length(self):
        initial = math.pi - 0.1
        target = -math.pi + 0.1
        original = document(
            (
                ("a", (0, 0)),
                ("b", (1, 0)),
                ("c", (0, 2)),
                ("d", (math.cos(initial), 2 + math.sin(initial))),
            ),
            (LineEntity("first", "a", "b"), LineEntity("second", "c", "d")),
        )
        result = solve_constraints(
            original,
            (
                fixed("a", (0, 0)),
                fixed("b", (1, 0)),
                fixed("c", (0, 2)),
                Constraint("length", "LENGTH", ("second",), 1),
                Constraint("angle", "ANGLE", ("first", "second"), target),
            ),
        )
        self.assertSuccess(result)
        points = positions(result.document)
        direction = vector(points["c"], points["d"])
        self.assertAlmostEqual(math.atan2(direction[1], direction[0]), target, places=7)
        self.assertAlmostEqual(norm(direction), 1, places=7)
        self.assertAlmostEqual(
            dict(result.report.measurements)["angle"], target, places=7
        )

    def test_arc_arc_tangency_keeps_the_requested_radius_branch(self):
        original = document(
            (
                ("o", (0, 0)),
                ("o2", (6, 0)),
                ("s", (3, 0)),
                ("e", (0, 3)),
                ("f", (6, -3)),
            ),
            (
                ArcEntity("first", "s", "e", "o", False),
                ArcEntity("second", "s", "f", "o2", False),
            ),
        )
        anchors = (fixed("o", (0, 0)), fixed("o2", (6, 0)), fixed("s", (3, 0)))
        relation = Constraint(
            "tangent", "TANGENT", ("first", "second", "s"), datum=(-1,)
        )
        result = solve_constraints(
            original, (*anchors, relation), {"e": (1, 3), "f": (5, -3)}
        )
        self.assertSuccess(result)
        points = positions(result.document)
        self.assertLess(
            dot(vector(points["o"], points["s"]), vector(points["o2"], points["s"])), 0
        )
        self.assertAlmostEqual(math.dist(points["o"], points["e"]), 3, places=8)
        self.assertAlmostEqual(math.dist(points["o2"], points["f"]), 3, places=8)
        wrong = solve_constraints(original, (*anchors, copy.replace(relation, datum=(1,))))
        self.assertFalse(wrong.success)
        self.assertEqual(wrong.report.status, "BRANCH_VIOLATION")
        self.assertIs(wrong.document, original)

    def test_coupled_rectangle_uses_hard_nullspace_without_scaling_dimensions(self):
        original = document(
            (("a", (0, 0)), ("b", (4, 0)), ("c", (4, 3)), ("d", (0, 3))),
            (
                LineEntity("bottom", "a", "b"),
                LineEntity("right", "b", "c"),
                LineEntity("top", "c", "d"),
                LineEntity("left", "d", "a"),
            ),
        )
        constraints = (
            Constraint("bottom-h", "HORIZONTAL", ("bottom",)),
            Constraint("top-h", "HORIZONTAL", ("top",)),
            Constraint("right-v", "VERTICAL", ("right",)),
            Constraint("left-v", "VERTICAL", ("left",)),
            Constraint("width", "LENGTH", ("bottom",), 4),
            Constraint("height", "LENGTH", ("right",), 3),
        )
        result = solve_constraints(
            original, constraints, {"c": (7, 8)}, exact_targets=True
        )
        self.assertSuccess(result)
        self.assertEqual(result.report.remaining_dof, 2)
        for key, expected in (
            ("a", (3, 5)),
            ("b", (7, 5)),
            ("c", (7, 8)),
            ("d", (3, 8)),
        ):
            np.testing.assert_allclose(
                positions(result.document)[key], expected, atol=1e-7
            )
        self.assertEqual(
            tuple(constraint.value for constraint in constraints[-2:]), (4, 3)
        )
        blocked = solve_constraints(
            original,
            (*constraints, fixed("a", (0, 0))),
            {"c": (7, 8)},
            exact_targets=True,
        )
        self.assertFalse(blocked.success)
        self.assertEqual(blocked.report.status, "BLOCKED_BY_CONSTRAINTS")
        self.assertIs(blocked.document, original)

    def test_inconsistent_driving_dimensions_return_the_original_source(self):
        original = document((("o", (1, 2)),), (CircleEntity("circle", "o", 2),))
        result = solve_constraints(
            original,
            (
                Constraint("radius", "RADIUS", ("circle",), 3),
                Constraint("diameter", "DIAMETER", ("circle",), 8),
            ),
        )
        self.assertFalse(result.success)
        self.assertEqual(result.report.status, "INCONSISTENT")
        self.assertEqual(set(result.report.conflicting_ids), {"radius", "diameter"})
        self.assertIs(result.document, original)
        self.assertEqual(result.document.entities[0].radius, 2)

    def test_a_sketch_past_the_solver_budget_refuses_with_its_own_status(self):
        # Two coordinates per point and one per radius: 4097, one past the limit.
        original = document(
            tuple((f"p{i:04}", (i * 0.01, 0)) for i in range(2048)),
            (CircleEntity("circle", "p0000", 1),),
        )
        result = solve_constraints(original)
        self.assertFalse(result.success)
        self.assertEqual(result.report.status, "CAPACITY_EXCEEDED")
        self.assertEqual(result.report.diagnostics[0].code, "CAPACITY_EXCEEDED")
        self.assertIn(
            "4097 variables exceed the limit of 4096",
            result.report.diagnostics[0].message,
        )
        self.assertIs(result.document, original)

    def test_lengths_are_millimetres_angles_are_radians_across_scales(self):
        for scale in (1e-3, 1, 1e6):
            with self.subTest(scale=scale):
                original = document(
                    (("a", (0, 0)), ("b", (4, 3))),
                    (LineEntity("line", "a", "b"),),
                    scale=scale,
                    offset=(100 * scale, -200 * scale),
                )
                constraints = (
                    fixed("a", positions(original)["a"]),
                    Constraint(
                        "horizontal", "HORIZONTAL", ("line",), datum_angle=math.pi / 4
                    ),
                    Constraint("length", "LENGTH", ("line",), 5 * scale),
                )
                result = solve_constraints(original, constraints)
                self.assertSuccess(result)
                points = positions(result.document)
                direction = vector(points["a"], points["b"])
                self.assertLessEqual(abs(norm(direction) - 5 * scale), 2e-7)
                self.assertAlmostEqual(
                    math.atan2(direction[1], direction[0]), math.pi / 4, places=7
                )
                self.assertEqual(constraints[-1].value, 5 * scale)

    def test_reference_dimensions_measure_signed_values_without_adding_equations(self):
        original = document(
            (("a", (1, 2)), ("b", (4, 6)), ("p", (0, 1)), ("o", (0, 0))),
            (LineEntity("line", "a", "b"), CircleEntity("circle", "o", 2)),
        )
        constraints = (
            Constraint(
                "length", "LENGTH", ("line",), 999, mode="REFERENCE"
            ),
            Constraint(
                "distance", "DISTANCE", ("a", "b"), mode="REFERENCE"
            ),
            Constraint("radius", "RADIUS", ("circle",), mode="REFERENCE"),
            Constraint(
                "diameter", "DIAMETER", ("circle",), mode="REFERENCE"
            ),
            Constraint(
                "horizontal",
                "HORIZONTAL_DISTANCE",
                ("a", "b"),
                mode="REFERENCE",
                datum_angle=math.pi / 2,
            ),
            Constraint(
                "vertical",
                "VERTICAL_DISTANCE",
                ("a", "b"),
                mode="REFERENCE",
                datum_angle=math.pi / 2,
            ),
            Constraint(
                "offset", "SIGNED_OFFSET", ("p", "line"), mode="REFERENCE"
            ),
            Constraint("angle", "ANGLE", ("line",), mode="REFERENCE"),
        )
        result = solve_constraints(original, constraints)
        self.assertSuccess(result)
        self.assertIs(result.document, original)
        self.assertEqual(result.report.rank, 0)
        measured = dict(result.report.measurements)
        for key, expected in (
            ("length", 5),
            ("distance", 5),
            ("radius", 2),
            ("diameter", 4),
            ("horizontal", 4),
            ("vertical", -3),
            ("offset", 0.2),
            ("angle", math.atan2(4, 3)),
        ):
            self.assertAlmostEqual(measured[key], expected)

    def test_free_tangency_is_rejected_with_an_explicit_scope_diagnostic(self):
        original = document(
            (("a", (0, 0)), ("b", (2, 0))),
            (CircleEntity("first", "a", 1), CircleEntity("second", "b", 1)),
        )
        result = solve_constraints(
            original, (Constraint("tangent", "TANGENT", ("first", "second")),)
        )
        self.assertFalse(result.success)
        self.assertIs(result.document, original)
        self.assertEqual(result.report.diagnostics[0].code, "UNSUPPORTED_TANGENCY")
