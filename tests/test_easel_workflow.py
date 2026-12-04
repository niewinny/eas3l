"""Saved source operations, exact outputs, atomic previews and real tool replay."""

from __future__ import annotations

import copy
import json
import math
import unittest

from eas3l_native.sketch import (
    ArcEntity,
    CommandError,
    Constraint,
    DrawingSession,
    Eas3lSession,
    LineEntity,
    Point,
    RectDomain,
    RigidPlaneFrame,
    SketchDocument,
    SketchModel,
    SketchOperation,
    Workspace,
    add_constraint,
    apply_drawing,
    change_operation,
    choose_region,
    compile_profile,
    create_sketch,
    transform_sources,
    validate_model,
)


def draw(model, kind, positions, key, **kwargs):
    tool = DrawingSession(kind, model.document)
    for position in positions:
        tool.confirm(position)
    if tool.intent is None:
        raise AssertionError("actual drawing tool did not complete")
    return apply_drawing(model, tool.intent, key, **kwargs)


def plate():
    return draw(create_sketch("front"), "RECTANGLE", ((-5, -5), (5, 5)), "square")


class MaterialWorkflowTests(unittest.TestCase):
    def test_rectangle_circle_difference_then_union_keeps_sources(self):
        square = plate()
        cut = draw(square, "CIRCLE", ((0, 0), (2, 0)), "circle", boolean="DIFFERENCE")
        result = compile_profile(cut)
        self.assertGreater(result.evaluate((0, 0)), 0)
        self.assertLess(result.evaluate((4, 0)), 0)
        self.assertEqual(result.guarantee, "EXACT_DISTANCE")
        joined = change_operation(cut, cut.output_id, kind="UNION")
        self.assertLess(compile_profile(joined).evaluate((0, 0)), 0)
        self.assertEqual(joined.document.points, cut.document.points)
        self.assertEqual(joined.document.entities, cut.document.entities)
        self.assertEqual(joined.constraints, cut.constraints)
        self.assertEqual(joined.output_id, cut.output_id)
        self.assertGreater(result.evaluate((0, 0)), 0)

    def test_union_distance_ignores_internal_source_edges(self):
        first = draw(create_sketch("front"), "CIRCLE", ((-1, 0), (1, 0)), "a")
        both = draw(first, "CIRCLE", ((1, 0), (3, 0)), "b")
        profile = compile_profile(both)
        self.assertAlmostEqual(profile.evaluate((0, 0)), -math.sqrt(3), places=8)
        self.assertAlmostEqual(profile.evaluate_fast((0, 0)), -1)
        # The fast value no longer carries its own DISTANCE_BOUND label: it is a
        # bound inside the exact distance, and the profile labels the exact one.
        self.assertLess(
            abs(profile.evaluate_fast((0, 0))), abs(profile.evaluate((0, 0)))
        )
        self.assertEqual(profile.guarantee, "EXACT_DISTANCE")

    def test_identical_difference_has_no_contact_surface(self):
        sketch = draw(create_sketch("front"), "CIRCLE", ((0, 0), (2, 0)), "a")
        empty = SketchOperation(
            "empty",
            "DIFFERENCE",
            inputs=(sketch.output_id, sketch.output_id),
        )
        sketch = sketch.revised(
            operations=(*sketch.operations, empty), output_id="empty"
        )
        profile = compile_profile(sketch)
        self.assertTrue(profile.is_empty)
        self.assertEqual(profile.evaluate((2, 0)), math.inf)

    def test_final_domain_clip_and_portable_packet(self):
        doc = SketchDocument("small", RigidPlaneFrame(), RectDomain((-2, -1), (2, 1)))
        sketch = draw(SketchModel(doc), "CIRCLE", ((0, 0), (5, 0)), "circle")
        profile = compile_profile(sketch)
        self.assertAlmostEqual(profile.evaluate((0, 0)), -1)
        self.assertAlmostEqual(profile.evaluate((3, 2)), math.sqrt(2))
        packet = json.loads(json.dumps(profile.to_packet(), allow_nan=False))
        self.assertEqual(packet["sketch_id"], sketch.id)
        self.assertEqual(packet["guarantee"], "EXACT_DISTANCE")
        self.assertTrue(packet["exposed_region"]["loops"])

    def test_automatic_triangle_to_circular_cap(self):
        doc = SketchDocument(
            "cap",
            RigidPlaneFrame(),
            RectDomain((-50, 0), (50, 60)),
            (Point("B", (-20, 10)), Point("A", (0, 35)), Point("C", (20, 10))),
            (LineEntity("L1", "B", "A"), LineEntity("L2", "A", "C")),
        )
        triangle = choose_region(SketchModel(doc), (0, 15), "triangle")
        doc = copy.replace(
            triangle.document,
            points=(*triangle.document.points, Point("O", (0, -11), "implicit_center")),
            entities=(
                *triangle.document.entities,
                ArcEntity("arc", "B", "C", "O", True),
            ),
        )
        cap = choose_region(triangle.revised(document=doc), (0, 25), "cap-result")
        result = compile_profile(cap)
        self.assertLess(result.evaluate((0, 25)), 0)
        self.assertGreater(result.evaluate((0, 15)), 0)
        self.assertEqual(len(cap.document.points), 4)

    def test_shared_transform_once_and_driving_radius_blocks_scale(self):
        doc = SketchDocument(
            "lines",
            RigidPlaneFrame(),
            RectDomain((-20, -20), (20, 20)),
            (Point("A", (0, 0)), Point("B", (2, 0)), Point("C", (2, 3))),
            (LineEntity("a", "A", "B"), LineEntity("b", "B", "C")),
        )
        moved = transform_sources(SketchModel(doc), ("a", "b"), translation=(4, 5))
        self.assertEqual(moved.document.source_geometry("a").end, (6, 5))
        self.assertEqual(moved.document.source_geometry("b").start, (6, 5))
        circle = draw(create_sketch("front"), "CIRCLE", ((0, 0), (2, 0)), "a")
        radius = Constraint("r", "RADIUS", ("a:circle",), value=2)
        fixed = add_constraint(circle, radius)
        before = fixed.to_json()
        with self.assertRaises(CommandError):
            transform_sources(fixed, ("a:circle",), scale=2, exact=True)
        self.assertEqual(fixed.to_json(), before)

    def test_drawing_axes_leave_authored_constraint_datums_unchanged(self):
        sketch = plate()
        adjusted = sketch.revised(
            document=sketch.document.with_drawing_axes(math.pi / 3)
        )
        self.assertEqual(adjusted.constraints, sketch.constraints)
        self.assertEqual(adjusted.document.points, sketch.document.points)
        self.assertTrue(all(c.datum_angle == 0 for c in adjusted.constraints))

    def test_draw_rectangle_in_rotated_datum_then_solve_it(self):
        model = create_sketch("rotated")
        model = model.revised(document=model.document.with_drawing_axes(math.pi / 4))
        opposite = model.document.drawing_to_local((6, 4))
        rectangle = draw(model, "RECTANGLE", ((0, 0), opposite), "r")
        self.assertTrue(
            all(c.datum_angle == math.pi / 4 for c in rectangle.constraints)
        )
        validate_model(rectangle)


class CommandHistoryTests(unittest.TestCase):
    def test_disable_move_enable_preserves_relations_other_sketches_and_history(self):
        front = draw(create_sketch("front"), "CIRCLE", ((0, 0), (2, 0)), "ring")
        front = add_constraint(front, Constraint("size", "RADIUS", ("ring:circle",), 2))
        front = add_constraint(
            front, Constraint("measure", "DIAMETER", ("ring:circle",), mode="REFERENCE")
        )
        side = create_sketch("side")
        session = Eas3lSession(Workspace((front, side), "front"))
        original = session.workspace.to_json()

        def perform(enabled):
            candidate = session.preview_commands(
                ({"kind": "SET_CONSTRAINTS_ENABLED", "sketch_id": "front", "enabled": enabled},)
            )
            self.assertTrue(candidate.valid, candidate.message)
            return session.commit(candidate)

        disabled = perform(False)
        self.assertEqual(disabled.sketch().document.points, front.document.points)
        self.assertEqual(disabled.sketch("side"), side)
        self.assertTrue(all(not c.enabled for c in disabled.sketch().constraints))
        self.assertEqual(Workspace.from_json(disabled.to_json()), disabled)
        moved = session.preview_commands(
            ({
                "kind": "TRANSFORM_SOURCES", "sketch_id": "front",
                "references": ("ring:circle",), "scale": 2, "exact": True,
            },)
        )
        self.assertTrue(moved.valid, moved.message)
        session.commit(moved)
        self.assertAlmostEqual(
            session.workspace.sketch().document.source_geometry("ring:circle").radius, 4
        )
        enabled = perform(True)
        self.assertEqual(enabled.sketch().constraints, front.constraints)
        self.assertAlmostEqual(
            enabled.sketch().document.source_geometry("ring:circle").radius, 2
        )
        session.undo()
        self.assertTrue(all(not c.enabled for c in session.workspace.sketch().constraints))
        session.undo()
        session.undo()
        self.assertEqual(session.workspace.to_json(), original)
        session.redo()
        self.assertTrue(all(not c.enabled for c in session.workspace.sketch().constraints))

    def test_conflicting_reenable_is_atomic(self):
        front = draw(create_sketch("front"), "CIRCLE", ((0, 0), (2, 0)), "ring")
        front = add_constraint(
            front, Constraint("old", "RADIUS", ("ring:circle",), 2, enabled=False)
        )
        front = add_constraint(front, Constraint("new", "RADIUS", ("ring:circle",), 3))
        session = Eas3lSession(Workspace((front,), "front"))
        original = session.workspace.to_json()
        candidate = session.preview_commands(
            ({"kind": "SET_CONSTRAINTS_ENABLED", "sketch_id": "front", "enabled": True},)
        )
        self.assertFalse(candidate.valid)
        self.assertEqual(session.workspace.to_json(), original)

    def session(self):
        sketch = create_sketch("front")
        return Eas3lSession(Workspace((sketch,), sketch.id))

    def test_cancel_commit_undo_redo_preserve_complete_ids(self):
        session = self.session()
        before = session.workspace.to_json()
        candidate = session.preview_model(
            lambda model: draw(model, "RECTANGLE", ((0, 0), (6, 4)), "r")
        )
        self.assertTrue(candidate.valid, candidate.message)
        self.assertEqual(session.workspace.to_json(), before)
        session.cancel()
        with self.assertRaises(CommandError):
            session.commit(candidate)
        candidate = session.preview_model(
            lambda model: draw(model, "RECTANGLE", ((0, 0), (6, 4)), "r")
        )
        accepted = session.commit(candidate).to_json()
        session.undo()
        self.assertEqual(session.workspace.to_json(), before)
        session.redo()
        self.assertEqual(session.workspace.to_json(), accepted)
        with self.assertRaises(CommandError):
            session.commit(candidate)

    def test_previews_cannot_cross_sessions_or_survive_new_commands(self):
        first, second = self.session(), self.session()
        preview = first.preview_model(
            lambda m: draw(m, "CIRCLE", ((0, 0), (1, 0)), "a")
        )
        with self.assertRaises(CommandError):
            second.commit(preview)
        first.commit(preview)
        with self.assertRaises(CommandError):
            first.commit(preview)

    def test_new_preview_supersedes_old_and_tokens_cannot_be_replaced(self):
        session = self.session()
        older = session.preview_model(
            lambda m: draw(m, "CIRCLE", ((0, 0), (1, 0)), "a")
        )
        newer = session.preview_model(
            lambda m: draw(m, "CIRCLE", ((0, 0), (2, 0)), "b")
        )
        with self.assertRaises(CommandError):
            session.commit(older)
        with self.assertRaises(CommandError):
            session.commit(copy.replace(newer, workspace=older.workspace))
        session.commit(newer)
        self.assertEqual(session.workspace.sketch().output_id, "b:profile")

    def test_noop_edits_do_not_create_source_revisions(self):
        model = plate()
        self.assertIs(model.revised(), model)
        self.assertIs(
            change_operation(
                model, model.output_id, kind=model.operation(model.output_id).kind
            ),
            model,
        )

    def test_inconsistent_constraint_and_cycle_preserve_last_valid_workspace(self):
        session = Eas3lSession(Workspace((plate(),), "front"))
        before = session.workspace.to_json()
        failed = session.preview_model(
            lambda m: add_constraint(
                m,
                Constraint(
                    "impossible", "LENGTH", ("square:edge0",), value=-1
                ),
            )
        )
        self.assertFalse(failed.valid)
        self.assertEqual(session.workspace.to_json(), before)
        first = draw(session.workspace.sketch(), "CIRCLE", ((0, 0), (1, 0)), "c")
        session = Eas3lSession(Workspace((first,), "front"))
        failed = session.preview_model(
            lambda m: change_operation(
                m, m.output_id, inputs=(m.output_id, "c:profile")
            )
        )
        self.assertFalse(failed.valid)
        self.assertEqual(session.workspace.sketch(), first)

    def test_full_model_round_trip_and_new_edit_truncates_redo(self):
        model = draw(plate(), "CIRCLE", ((0, 0), (2, 0)), "c", boolean="DIFFERENCE")
        session = Eas3lSession.from_json(Workspace((model,), model.id).to_json())
        restored = session.workspace.sketch()
        self.assertEqual(restored, model)
        self.assertEqual(
            compile_profile(restored).to_packet(), compile_profile(model).to_packet()
        )
        preview = session.preview_model(
            lambda m: change_operation(m, m.output_id, kind="UNION")
        )
        session.commit(preview)
        session.undo()
        preview = session.preview_model(
            lambda m: change_operation(m, m.output_id, kind="INTERSECTION")
        )
        session.commit(preview)
        state = session.workspace
        session.redo()
        self.assertEqual(session.workspace, state)

    def test_future_full_schema_and_unfulfilled_saved_dimensions_rejected(self):
        packet = Workspace((plate(),), "front").to_packet()
        packet["version"] = 2
        with self.assertRaises(ValueError):
            Workspace.from_packet(packet)
        model = draw(create_sketch("front"), "CIRCLE", ((0, 0), (2, 0)), "a")
        invalid = copy.replace(
            model,
            constraints=(
                Constraint("r", "RADIUS", ("a:circle",), value=9),
            ),
        )
        with self.assertRaises(CommandError):
            validate_model(invalid)


if __name__ == "__main__":
    unittest.main()
