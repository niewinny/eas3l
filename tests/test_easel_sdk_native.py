"""Native-tier SDK examples use the actual canonical extension and meshers."""

import importlib
import unittest

from eas3l_native.sketch import (
    DrawingSession,
    SketchDocument,
    SketchModel,
    create_sketch,
)
from eas3l import examples, native


class StandaloneNativeSDKTests(unittest.TestCase):
    def test_sketch_construction_and_drawing_use_native_handles(self):
        sketch = create_sketch("external")
        self.assertIsInstance(sketch, SketchModel)
        self.assertIsInstance(sketch.document, SketchDocument)
        self.assertEqual(DrawingSession("LINE", sketch.document).stage, "FIRST_POINT")

    def test_sketches_are_importable_from_the_modeling_package(self):
        from eas3l import sketch

        canonical = importlib.import_module("eas3l_native.sketch")
        self.assertEqual(sketch.__all__, canonical.__all__)
        self.assertEqual(dir(sketch), sorted(canonical.__all__))
        namespace = {}
        exec("from eas3l.sketch import *", namespace)
        namespace.pop("__builtins__")
        self.assertEqual(set(namespace), set(canonical.__all__))
        for name in canonical.__all__:
            with self.subTest(name=name):
                self.assertIs(getattr(sketch, name), getattr(canonical, name))
        self.assertIs(native.sketch, canonical)
        self.assertRaisesRegex(
            AttributeError,
            "'eas3l.sketch' has no attribute",
            getattr,
            sketch,
            "NotASketchName",
        )
        with self.assertRaises(ImportError):
            exec("from eas3l.sketch import NotASketchName")

    def test_a_sketch_becomes_a_solid(self):
        from eas3l.modeling import source
        from eas3l.sketch import apply_drawing, compile_profile

        sketch = create_sketch("front")
        plate = DrawingSession("RECTANGLE", sketch.document)
        plate.confirm((0, 0))
        sketch = apply_drawing(sketch, plate.confirm((40, 30)), "plate")
        hole = DrawingSession("CIRCLE", sketch.document)
        hole.confirm((20, 15))
        sketch = apply_drawing(
            sketch, hole.confirm((25, 15)), "hole", boolean="DIFFERENCE"
        )
        profile = compile_profile(sketch)
        self.assertEqual(profile.evaluate((5, 5)), -5.0)
        self.assertEqual(profile.evaluate((20, 15)), 5.0)
        solid = source(profile.source_spec(6, units_to_model=1.0))
        self.assertAlmostEqual(solid.evaluate((5, 5, 3)), -3.0, places=5)
        self.assertAlmostEqual(solid.evaluate((20, 15, 3)), 5.0, places=5)
        again = SketchModel.from_json(sketch.to_json())
        self.assertEqual(compile_profile(again).evaluate((5, 5)), -5.0)

    def test_esdl_is_the_only_scene_protocol(self):
        self.assertEqual(native.SCHEMA["FORMATS"]["ESDL_VERSION"], 21)
        self.assertNotIn("CSDL_VERSION", native.SCHEMA["FORMATS"])
        self.assertTrue(callable(native.SDFEvaluator.from_esdl))
        self.assertFalse(hasattr(native.SDFEvaluator, "from_csdl"))

    def test_native_names_preserve_one_class_universe(self):
        canonical = importlib.import_module("eas3l_native")
        extension = importlib.import_module("eas3l_native.eas3l_native")
        for name in ("SDFEvaluator", "MarchingCubes", "ArmesherError", "SCHEMA"):
            self.assertIs(getattr(native, name), getattr(canonical, name))
        # Nothing copies these across any more: the package must export them itself.
        for name in (
            "_canonical_root",
            "_ordered_object_digest",
            "_primitive_patch_topology",
            "_world_transform_patch_admits",
        ):
            self.assertIs(getattr(canonical, name), getattr(extension, name), name)

    def test_the_real_block_boolean_compiles_queries_and_meshes(self):
        result = examples.run()
        self.assertEqual(set(result), {"block_boolean"})
        for name, fixture in result.items():
            with self.subTest(name=name):
                self.assertGreater(fixture["vertices"], 0)
                self.assertGreater(fixture["faces"], 0)
                self.assertGreater(fixture["distances"][0], 0)
                self.assertLess(fixture["distances"][1], 0)
