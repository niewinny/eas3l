"""Native 2D migration parity, immutable programs and the actual command boundary."""

import copy
from dataclasses import replace
import importlib
import math
import random
import unittest
from unittest import mock

import numpy as np

from eas3l_native.sketch import (
    CompiledProfile,
    DrawingSession,
    Eas3lSession,
    SketchModel,
    Workspace,
    compile_profile,
)

from .oracles.easel2d import commands as old_commands
from .oracles.easel2d import compiler as old_compiler
from .oracles.easel2d import interaction as old_interaction
from .oracles.easel2d import model as old_model


def frozen_model():
    value = old_commands.create_sketch("migration-parity")
    for kind, points, identity, operation in (
        ("RECTANGLE", ((-6, -4), (6, 4)), "plate", "UNION"),
        ("CIRCLE", ((2, 0), (5, 0)), "circle", "DIFFERENCE"),
    ):
        drawing = old_interaction.DrawingSession(kind, value.document)
        for point in points:
            drawing.confirm(point)
        value = old_commands.apply_drawing(
            value, drawing.intent, identity, boolean=operation
        )
    return value


class RustSketchBoundaryTests(unittest.TestCase):
    def test_selected_program_exports_as_detached_portable_instructions(self):
        current = compile_profile(SketchModel.from_packet(frozen_model().to_packet()))
        before = current.values(((0, 0), (2, 0), (8, 0))).copy()
        packet = current.export_program()
        self.assertEqual(packet["format"], "easel.profile_program")
        self.assertEqual(packet["version"], 1)
        self.assertEqual(packet["units"], current.model.document.to_packet()["units"])
        self.assertEqual(packet["origin"]["document_id"], current.model.id)
        self.assertEqual(packet["origin"]["revision"], current.model.revision)
        self.assertEqual(packet["origin"]["authoring_output_id"], current.output_id)
        selected = packet["instructions"][packet["output_slot"]]
        self.assertEqual(selected["id"], packet["output_id"])
        self.assertEqual(selected["op"]["kind"], "BOUNDARY")
        self.assertEqual(len(selected["op"]["loops"]), 2)
        packet["instructions"].clear()
        self.assertTrue(current.export_program()["instructions"])
        np.testing.assert_array_equal(current.values(((0, 0), (2, 0), (8, 0))), before)

    def test_native_sketch_classes_are_canonical_in_cpu_facade(self):
        canonical = importlib.import_module("eas3l_native")
        self.assertIs(canonical.HAS_NATIVE_SKETCH, True)
        self.assertEqual(canonical.SKETCH_API_VERSION, 1)
        self.assertEqual(canonical.SKETCH_BUILD_FEATURES, "EAS3L_NATIVE_SKETCH_V1")
        # The sketch classes live once, in the canonical submodule, and the
        # submodule imports as the attribute does.
        self.assertIs(canonical.sketch, importlib.import_module("eas3l_native.sketch"))
        for name in (
            "SketchDocument",
            "SketchModel",
            "Workspace",
            "CompiledProfile",
            "Projection",
            "Segment2",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    getattr(canonical.sketch, name).__module__, "eas3l_native.sketch"
                )

    def test_direct_native_dto_conversion_preserves_boolean_and_nonfinite_rejection(
        self,
    ):
        packet = frozen_model().to_packet()
        for path, invalid in (
            (("version",), True),
            (("document", "revision"), True),
            (("document", "points", 0, "position", 0), False),
            (("document", "plane", "origin", 0), float("inf")),
        ):
            candidate = copy.deepcopy(packet)
            parent = candidate
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = invalid
            with self.subTest(path=path), self.assertRaises(ValueError):
                SketchModel.from_packet(candidate)
        # NaN must not turn into None on the optional value of a reference
        # dimension, which would otherwise be a valid persistent record.
        packet["constraints"].append(
            {
                "id": "reference-radius",
                "kind": "RADIUS",
                "references": ["circle:circle"],
                "value": float("nan"),
                "mode": "REFERENCE",
                "provenance": "EXPLICIT",
                "datum": [],
                "datum_angle": 0.0,
            }
        )
        with self.assertRaises(ValueError):
            SketchModel.from_packet(packet)

    def test_hard_and_smooth_profiles_match_frozen_oracle_and_keep_old_tapes(self):
        frozen = frozen_model()
        current = SketchModel.from_json(frozen.to_json())
        old_profile = compile_profile(current)
        self.assertIsInstance(old_profile, CompiledProfile)
        rng = random.Random(4207)
        points = [(rng.uniform(-9, 9), rng.uniform(-7, 7)) for _ in range(73)]
        for kind in (
            "DIFFERENCE",
            "UNION",
            "INTERSECTION",
            "SMOOTH_UNION",
            "SMOOTH_DIFFERENCE",
            "SMOOTH_INTERSECTION",
        ):
            smooth = kind.startswith("SMOOTH_")
            prior = replace(
                frozen.operations[-1],
                kind=old_model.OperationKind(kind),
                blend_width=0.7 if smooth else 0.0,
            )
            frozen_variant = frozen.revised(operations=(*frozen.operations[:-1], prior))
            candidate = SketchModel.from_json(frozen_variant.to_json())
            expected = old_compiler.compile_profile(frozen_variant)
            result = compile_profile(candidate)
            with self.subTest(kind=kind):
                self.assertEqual(result.guarantee, expected.guarantee.value)
                self.assertEqual(result.source_ids, expected.source_ids)
                self.assertEqual(result.is_empty, expected.is_empty)
                for point in points:
                    self.assertAlmostEqual(
                        result.evaluate(point),
                        expected.evaluate(point).value,
                        places=8,
                    )
                    self.assertEqual(
                        result.source_ids,
                        expected.evaluate(point).contributors,
                    )
                    self.assertAlmostEqual(
                        result.evaluate_fast(point),
                        expected.evaluate_fast(point).value,
                        places=8,
                    )
        self.assertGreater(old_profile.evaluate((2, 0)), 0)
        self.assertEqual(current.to_packet(), frozen.to_packet())

    def test_typed_preview_drawing_and_undo_do_not_serialize_json_on_pointer_path(self):
        session = Eas3lSession(Workspace())
        with (
            mock.patch.object(
                Workspace,
                "to_json",
                side_effect=AssertionError("pointer path serialized a workspace"),
            ),
            mock.patch(
                "json.dumps",
                side_effect=AssertionError("pointer path serialized JSON"),
            ),
            mock.patch(
                "json.loads",
                side_effect=AssertionError("pointer path parsed JSON"),
            ),
        ):
            created = session.preview_commands(
                ({"kind": "CREATE_SKETCH", "id": "plate", "name": "Plate"},)
            )
            self.assertTrue(created.valid, created.message)
            session.commit(created)
            before = session.workspace
            drawing = DrawingSession("RECTANGLE", before.sketch().document)
            drawing.confirm((0, 0))
            intent = drawing.confirm((4, 3))
            preview = session.preview_commands(
                (
                    {
                        "kind": "APPLY_DRAWING",
                        "sketch_id": "plate",
                        "intent": intent.to_packet(),
                        "id_base": "rect",
                        "driving_dimensions": {"width": 4.0, "height": 3.0},
                    },
                )
            )
            self.assertTrue(preview.valid, preview.message)
            self.assertEqual(preview.created["edge0"], "rect:edge0")
            self.assertTrue(preview.report.success)
            after = session.commit(preview)
            self.assertEqual(len(after.sketch().constraints), 6)
            self.assertEqual(session.undo().identity, before.identity)
            self.assertEqual(session.redo().identity, after.identity)
            invalid = session.preview_commands(
                (
                    {
                        "kind": "TRANSFORM_SOURCES",
                        "sketch_id": "plate",
                        "references": ["missing"],
                        "translation": [1, 0],
                    },
                )
            )
            self.assertFalse(invalid.valid)
            self.assertEqual(session.workspace.identity, after.identity)
        self.assertTrue(
            math.isfinite(compile_profile(after.sketch()).evaluate((2, 1)))
        )
