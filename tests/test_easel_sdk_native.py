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
