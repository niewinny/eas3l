"""Real equation, failure rollback, domain and constrained-drag solver fixtures."""

import copy
import json
import math
import unittest

from eas3l_native.sketch import (
    ArcEntity,
    CircleEntity,
    Constraint,
    ConstraintValidationError,
    LineEntity,
    Point,
    RectDomain,
    RigidPlaneFrame,
    SketchDocument,
    solve_constraints,
    validate_constraints,
)


def document(points, entities=()):
    return SketchDocument(
        "sketch",
        RigidPlaneFrame(),
        RectDomain((-100, -100), (100, 100)),
        tuple(Point(key, position) for key, position in points),
        tuple(entities),
        revision=7,
    )


def fixed(point_id, position, constraint_id=None):
    return Constraint(
        constraint_id or "fix-" + point_id, "FIXED_POINT", (point_id,), datum=position
    )


def positions(doc):
    return {point.id: point.position for point in doc.points}


def line_document():
    return document((("a", (0, 0)), ("b", (4, 3))), (LineEntity("line", "a", "b"),))


def arc_document():
    return document(
        (("b", (-20, 10)), ("c", (20, 10)), ("o", (0, -11)), ("p", (-40, -12))),
        (ArcEntity("arc", "b", "c", "o", True), LineEntity("line", "p", "b")),
    )


class FeasibilityTests(unittest.TestCase):
    def test_disabled_relations_allow_exact_targets_and_keep_stored_datums(self):
        original = line_document()
        relation = Constraint(
            "pin", "FIXED_POINT", ("a",), datum=(0, 0), enabled=False
        )
        result = solve_constraints(
            original, (relation,), {"a": (7, 8)}, exact_targets=True
        )
        self.assertTrue(result.success, result.report)
        for actual, expected in zip(positions(result.document)["a"], (7, 8)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(result.report.remaining_dof, 4)
        self.assertEqual(relation.datum, (0, 0))
        self.assertFalse(relation.enabled)

    def test_disabled_segment_guard_and_reference_measurement_do_not_participate(self):
        original = document(
            (("a", (0, 0)), ("b", (5, 0)), ("p", (7, 0))),
            (LineEntity("line", "a", "b"),),
        )
        relations = (
            Constraint("outside", "POINT_ON_SEGMENT", ("p", "line"), enabled=False),
            Constraint("measure", "LENGTH", ("line",), mode="REFERENCE", enabled=False),
        )
        result = solve_constraints(original, relations)
        self.assertTrue(result.success, result.report)
        self.assertEqual(result.document, original)
        self.assertEqual(result.report.measurements, ())

    def assertSuccess(self, result):
        self.assertTrue(result.success, result.report)
        self.assertLessEqual(result.report.max_residual, 1.0)
        self.assertEqual(result.document.revision, 7)

    def test_fixed_horizontal_length_fully_constrains_line(self):
        result = solve_constraints(
            line_document(),
            (
                fixed("a", (0, 0)),
                Constraint("horizontal", "HORIZONTAL", ("line",)),
                Constraint("length", "LENGTH", ("line",), 5),
            ),
        )
        self.assertSuccess(result)
        self.assertEqual(result.report.remaining_dof, 0)
        self.assertEqual(result.report.status, "FULLY_CONSTRAINED")
        self.assertAlmostEqual(positions(result.document)["b"][0], 5)
        self.assertAlmostEqual(positions(result.document)["b"][1], 0)

    def test_unanchored_line_reports_local_degrees_of_freedom(self):
        result = solve_constraints(
            line_document(),
            (
                Constraint("horizontal", "HORIZONTAL", ("line",)),
                Constraint("length", "LENGTH", ("line",), 5),
            ),
        )
        self.assertSuccess(result)
        self.assertEqual(result.report.remaining_dof, 2)
        self.assertEqual(result.report.status, "UNDERCONSTRAINED")

    def test_reference_dimension_measures_without_equations(self):
        original = line_document()
        result = solve_constraints(
            original,
            (
                Constraint(
                    "measurement", "LENGTH", ("line",), mode="REFERENCE"
                ),
            ),
        )
        self.assertSuccess(result)
        self.assertIs(result.document, original)
        self.assertEqual(result.report.remaining_dof, 4)
        self.assertEqual(dict(result.report.measurements), {"measurement": 5})

    def test_circle_driving_radius_is_a_real_variable(self):
        original = document(
            (("center", (1, 2)),), (CircleEntity("circle", "center", 2),)
        )
        result = solve_constraints(
            original, (Constraint("radius", "RADIUS", ("circle",), 4),)
        )
        self.assertSuccess(result)
        self.assertAlmostEqual(result.document.entities[0].radius, 4, places=12)
        self.assertEqual(positions(result.document)["center"], (1, 2))
        self.assertEqual(original.entities[0].radius, 2)
        self.assertEqual(result.report.remaining_dof, 2)

    def test_redundant_fixed_relationship_is_distinct_from_conflict(self):
        original = document((("a", (0, 0)),))
        redundant = solve_constraints(
            original, (fixed("a", (0, 0), "first"), fixed("a", (0, 0), "second"))
        )
        self.assertSuccess(redundant)
        self.assertEqual(redundant.report.status, "REDUNDANT")
        self.assertEqual(redundant.report.redundant_ids, ("second",))
        conflict = solve_constraints(
            original, (fixed("a", (0, 0), "first"), fixed("a", (1, 0), "second"))
        )
        self.assertFalse(conflict.success)
        self.assertEqual(conflict.report.status, "INCONSISTENT")
        self.assertIs(conflict.document, original)
        self.assertEqual(set(conflict.report.conflicting_ids), {"first", "second"})

    def test_dragging_uses_free_directions_and_preserves_driving_length(self):
        original = line_document()
        constraints = (fixed("a", (0, 0)), Constraint("length", "LENGTH", ("line",), 5))
        result = solve_constraints(original, constraints, {"b": (4, 4)})
        self.assertSuccess(result)
        p = positions(result.document)
        self.assertAlmostEqual(math.dist(p["a"], p["b"]), 5, places=6)
        self.assertAlmostEqual(p["a"][0], 0, places=7)
        self.assertAlmostEqual(p["a"][1], 0, places=7)
        self.assertAlmostEqual(p["b"][0], p["b"][1], places=5)
        self.assertAlmostEqual(result.report.target_error, math.sqrt(32) - 5, places=5)
        self.assertEqual(constraints[1].value, 5)
        self.assertEqual(positions(original)["b"], (4, 3))

    def test_exact_transform_blocked_by_length_rolls_back(self):
        original = line_document()
        result = solve_constraints(
            original,
            (fixed("a", (0, 0)), Constraint("length", "LENGTH", ("line",), 5)),
            {"b": (4, 4)},
            exact_targets=True,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.report.status, "BLOCKED_BY_CONSTRAINTS")
        self.assertIs(result.document, original)

    def test_rotated_horizontal_datum_uses_radians(self):
        result = solve_constraints(
            line_document(),
            (
                fixed("a", (0, 0)),
                Constraint("axis", "HORIZONTAL", ("line",), datum_angle=math.pi / 4),
                Constraint("length", "LENGTH", ("line",), math.sqrt(8)),
            ),
        )
        self.assertSuccess(result)
        self.assertAlmostEqual(positions(result.document)["b"][0], 2, places=6)
        self.assertAlmostEqual(positions(result.document)["b"][1], 2, places=6)

    def test_arc_intrinsic_shared_endpoint_and_tangent_drag(self):
        original = arc_document()
        constraints = (
            fixed("o", (0, -11)),
            fixed("b", (-20, 10)),
            Constraint("tangent", "TANGENT", ("line", "arc", "b")),
            Constraint("length", "LENGTH", ("line",), 29),
        )
        result = solve_constraints(
            original, constraints, {"p": (-38, -13), "c": (21, 11)}
        )
        self.assertSuccess(result)
        p = positions(result.document)
        self.assertEqual(
            len([point for point in result.document.points if point.id == "b"]), 1
        )
        self.assertAlmostEqual(
            math.dist(p["b"], p["o"]), math.dist(p["c"], p["o"]), places=8
        )
        radial = tuple(p["b"][axis] - p["o"][axis] for axis in (0, 1))
        direction = tuple(p["b"][axis] - p["p"][axis] for axis in (0, 1))
        self.assertAlmostEqual(
            sum(radial[axis] * direction[axis] for axis in (0, 1)), 0, places=5
        )
        self.assertTrue(result.document.entities[0].clockwise)
        self.assertEqual(positions(original)["c"], (20, 10))

    def test_arc_branch_change_is_rejected(self):
        original = arc_document()
        result = solve_constraints(
            original, (fixed("o", (0, 31)), fixed("b", (-20, 10)), fixed("c", (20, 10)))
        )
        self.assertFalse(result.success)
        self.assertEqual(result.report.status, "BRANCH_VIOLATION")
        self.assertIs(result.document, original)

    def test_finite_segment_relation_rejects_support_only_solution(self):
        original = document(
            (("a", (0, 0)), ("b", (5, 0)), ("p", (7, 0))),
            (LineEntity("line", "a", "b"),),
        )
        fixed_all = tuple(fixed(point.id, point.position) for point in original.points)
        support = solve_constraints(
            original, (*fixed_all, Constraint("on", "POINT_ON_LINE", ("p", "line")))
        )
        self.assertSuccess(support)
        finite = solve_constraints(
            original, (*fixed_all, Constraint("on", "POINT_ON_SEGMENT", ("p", "line")))
        )
        self.assertFalse(finite.success)
        self.assertEqual(finite.report.status, "BRANCH_VIOLATION")
        self.assertIs(finite.document, original)

    def test_finite_arc_relation_rejects_other_side_of_circle(self):
        original = document(
            (("start", (1, 0)), ("end", (0, 1)), ("o", (0, 0)), ("p", (-1, 0))),
            (ArcEntity("arc", "start", "end", "o", False),),
        )
        fixed_all = tuple(fixed(point.id, point.position) for point in original.points)
        circle = solve_constraints(
            original, (*fixed_all, Constraint("on", "POINT_ON_CIRCLE", ("p", "arc")))
        )
        self.assertSuccess(circle)
        finite = solve_constraints(
            original, (*fixed_all, Constraint("on", "POINT_ON_ARC", ("p", "arc")))
        )
        self.assertFalse(finite.success)
        self.assertEqual(finite.report.status, "BRANCH_VIOLATION")

    def test_invalid_reference_returns_original_with_diagnostic(self):
        original = line_document()
        result = solve_constraints(
            original, (Constraint("wrong", "RADIUS", ("line",), 3),)
        )
        self.assertFalse(result.success)
        self.assertIs(result.document, original)
        self.assertEqual(result.report.diagnostics[0].code, "INVALID_REFERENCE")


class ConstraintRecordTests(unittest.TestCase):
    def test_disabled_flag_round_trips_without_changing_existing_packets(self):
        active = Constraint("size", "LENGTH", ("line",), 5)
        self.assertTrue(active.enabled)
        self.assertNotIn("enabled", active.to_packet())
        self.assertTrue(Constraint.from_packet(active.to_packet()).enabled)
        disabled = Constraint.from_packet({**active.to_packet(), "enabled": False})
        self.assertFalse(disabled.enabled)
        self.assertEqual(disabled.to_packet(), {**active.to_packet(), "enabled": False})
        self.assertNotEqual(active, disabled)
        self.assertEqual(copy.replace(disabled, enabled=True), active)
        for invalid in (None, 0, 1, "false"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Constraint.from_packet({**active.to_packet(), "enabled": invalid})

    def test_packets_freeze_lists_and_validate_kind_mode_and_numbers(self):
        refs, datum = ["point"], [1, 2]
        constraint = Constraint(
            "fixed",
            "FIXED_POINT",
            refs,
            datum=datum,
            provenance="INFERRED",
        )
        refs.clear()
        datum[0] = 100
        restored = Constraint.from_packet(
            json.loads(json.dumps(constraint.to_packet()))
        )
        self.assertEqual(restored, constraint)
        self.assertEqual(restored.datum, (1, 2))
        for changes in (
            {"kind": "UNKNOWN"},
            {"mode": "UNKNOWN"},
            {"datum_angle": True},
            {"datum_angle": float("nan")},
            {"unknown": 0},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(ConstraintValidationError),
            ):
                Constraint.from_packet({**constraint.to_packet(), **changes})

    def test_lightweight_reference_validation_has_no_solver_dependency(self):
        original = line_document()
        constraints = (Constraint("line", "LENGTH", ("line",), 5),)
        self.assertEqual(validate_constraints(original, constraints), constraints)
        with self.assertRaises(ConstraintValidationError):
            validate_constraints(original, (Constraint("wrong", "LENGTH", ("a",), 1),))
        with self.assertRaises(ConstraintValidationError):
            validate_constraints(original, constraints * 2)
        with self.assertRaises(ConstraintValidationError):
            Constraint("bad", "HORIZONTAL", ("line",), mode="REFERENCE")


if __name__ == "__main__":
    unittest.main()
