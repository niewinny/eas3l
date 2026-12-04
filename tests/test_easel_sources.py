"""Behavioral tests for Eas3l's source-only immutable document foundation."""

from __future__ import annotations

import copy
import math
import unittest

from eas3l_native.sketch import (
    ArcEntity,
    CircleEntity,
    LineEntity,
    Point,
    RectDomain,
    RigidPlaneFrame,
    SketchDocument,
)


def fixture(*, arc=False):
    points = (Point("B", (-20, 10)), Point("A", (0, 35)), Point("C", (20, 10)))
    entities = (LineEntity("L1", "B", "A"), LineEntity("L2", "A", "C"))
    if arc:
        points += (Point("O", (0, -11), "implicit_center"),)
        entities += (ArcEntity("cap", "B", "C", "O", True),)
    return SketchDocument(
        "front", RigidPlaneFrame(), RectDomain((-50, 0), (50, 60)), points, entities
    )


class SharedSourceTests(unittest.TestCase):
    def test_two_connected_lines_have_three_authored_points(self):
        sketch = fixture()
        self.assertEqual(len(sketch.points), 3)
        self.assertEqual(sketch.entities[0].end, sketch.entities[1].start)
        moved = sketch.moved_point("A", (5, 36))
        self.assertEqual(moved.source_geometry("L1").end, (5.0, 36.0))
        self.assertEqual(moved.source_geometry("L2").start, (5.0, 36.0))
        self.assertEqual(len(moved.points), 3)
        self.assertEqual(sketch.source_geometry("L1").end, (0.0, 35.0))
        self.assertEqual(moved.revision, sketch.revision + 1)

    def test_arc_reuses_both_line_endpoints_and_only_adds_center(self):
        sketch = fixture(arc=True)
        self.assertEqual(len(sketch.points), 4)
        arc = sketch.entities[2]
        self.assertEqual(arc.start, sketch.entities[0].start)
        self.assertEqual(arc.end, sketch.entities[1].end)
        shape = sketch.source_geometry("cap")
        self.assertEqual(shape.center, (0.0, -11.0))
        self.assertAlmostEqual(shape.radius, 29.0)
        self.assertEqual(shape.start, sketch.source_geometry("L1").start)
        self.assertEqual(shape.end, sketch.source_geometry("L2").end)

    def test_coincident_positions_do_not_merge_authored_ids(self):
        sketch = copy.replace(
            fixture(), points=(*fixture().points, Point("other-A", (0, 35)))
        )
        self.assertEqual(len(sketch.points), 4)
        moved = sketch.moved_point("other-A", (1, 35))
        self.assertEqual(moved.source_geometry("L1").end, (0.0, 35.0))

    def test_invalid_source_edit_preserves_previous_document(self):
        sketch = fixture()
        before = sketch.to_json()
        with self.assertRaises(ValueError):
            sketch.moved_point("A", (-20, 10))
        self.assertEqual(sketch.to_json(), before)
        self.assertIs(sketch.moved_point("A", (0, 35)), sketch)

    def test_off_circle_shared_endpoint_edit_is_rejected_without_a_solver(self):
        sketch = fixture(arc=True)
        before = sketch.to_json()
        with self.assertRaises(ValueError):
            sketch.moved_point("B", (-22, 10))
        self.assertEqual(sketch.to_json(), before)

    def test_missing_points_and_duplicate_source_ids_are_rejected(self):
        sketch = fixture()
        for bad in (
            {"entities": (*sketch.entities, LineEntity("bad", "missing", "A"))},
            {"points": (*sketch.points, Point("A", (0, 1)))},
            {"entities": (*sketch.entities, CircleEntity("A", "B", 2))},
            {"entities": (*sketch.entities, LineEntity("L1", "B", "C"))},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                copy.replace(sketch, **bad)
        with self.assertRaises(KeyError):
            sketch.moved_point("missing", (0, 1))
        with self.assertRaises(KeyError):
            sketch.source_geometry("missing")

    def test_control_centers_outside_domain_are_valid(self):
        sketch = copy.replace(
            fixture(),
            points=(*fixture().points, Point("O", (0, -11))),
            entities=(*fixture().entities, CircleEntity("circle", "O", 29)),
        )
        self.assertEqual(sketch.source_geometry("circle").center, (0, -11))

    def test_user_owned_lists_cannot_mutate_sources(self):
        coords = [0, 35]
        point = Point("A", coords)
        coords[0] = 9
        self.assertEqual(point.position, (0, 35))
        points = list(fixture().points)
        sketch = copy.replace(fixture(), points=points)
        points.clear()
        self.assertEqual(len(sketch.points), 3)
        with self.assertRaises(AttributeError):
            sketch.points[0].position = (0, 0)

    def test_nonfinite_and_boolean_numbers_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf, True, "1", 10**1000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Point("P", (value, 0))
                with self.assertRaises(ValueError):
                    CircleEntity("circle", "P", value)
                with self.assertRaises(ValueError):
                    fixture().with_drawing_axes(value)
        for value in (0, -1):
            with self.assertRaises(ValueError):
                CircleEntity("circle", "P", value)
        for value in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                copy.replace(fixture(), revision=value)


class SourcePersistenceTests(unittest.TestCase):
    def test_canonical_round_trip_preserves_ids_frames_roles_and_branch(self):
        sketch = fixture(arc=True).with_drawing_axes(math.pi / 3)
        restored = SketchDocument.from_json(sketch.to_json())
        self.assertEqual(restored, sketch)
        self.assertEqual(restored.to_json(), sketch.to_json())
        self.assertTrue(restored.entities[2].clockwise)
        self.assertEqual(restored.points[3].role, "implicit_center")
        self.assertEqual(restored.entities[0].extension, "infinite_support")
        self.assertEqual(restored.entities[2].extension, "tangent_rays")
        packet = sketch.to_packet()
        packet["points"][0]["position"][0] = 900
        self.assertEqual(sketch.points[0].position, (-20, 10))

    def test_unknown_schema_units_and_unimplemented_data_are_rejected(self):
        original = fixture().to_packet()
        for key, value in (
            ("version", 2),
            ("version", True),
            ("units", "m"),
            ("format", "easel.future"),
            ("constraints", []),
            ("operations", []),
        ):
            packet = copy.deepcopy(original)
            packet[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                SketchDocument.from_packet(packet)

    def test_load_validates_references_geometry_and_record_keys(self):
        original = fixture(arc=True).to_packet()
        bad_packets = []
        p = copy.deepcopy(original)
        p["entities"][0]["end"] = "missing"
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["entities"][2]["clockwise"] = "yes"
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["points"][0]["position"][0] = math.nan
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["points"][1]["id"] = "B"
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["plane"]["unknown"] = 0
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["entities"][0]["kind"] = "spline"
        bad_packets.append(p)
        p = copy.deepcopy(original)
        p["entities"][0]["kind"] = []
        bad_packets.append(p)
        for packet in bad_packets:
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                SketchDocument.from_packet(packet)
        self.assertEqual(SketchDocument.from_packet(original), fixture(arc=True))

    def test_duplicate_json_keys_and_nonfinite_tokens_are_rejected(self):
        text = fixture().to_json()
        with self.assertRaises(ValueError):
            SketchDocument.from_json(
                text.replace('"version":1', '"version":1,"version":1')
            )
        with self.assertRaises(ValueError):
            SketchDocument.from_json(
                text.replace('"drawing_axis_angle":0.0', '"drawing_axis_angle":NaN')
            )
        with self.assertRaises(ValueError):
            SketchDocument.from_json("[]")


if __name__ == "__main__":
    unittest.main()
