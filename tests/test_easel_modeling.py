"""Portable modeling descriptions, lazy imports and immutable source capture."""

import subprocess
import sys
import types
import unittest
from unittest import mock

from eas3l import modeling
from eas3l._version import VERSION
from eas3l.native import NativeBuildMismatch

from ._support import easelpy_env


class ModelingDescriptionTests(unittest.TestCase):
    def test_certified_empty_output_has_no_bounds_or_meshing_backend_work(self):
        import numpy as np
        from eas3l import native

        compiled = modeling.CompiledShape._from_native(object(), None, None)
        self.assertIsNone(compiled.bounds)
        self.assertTrue(compiled.is_known_empty)
        with mock.patch.object(
            native, "_backend", side_effect=AssertionError("unexpected meshing backend")
        ):
            for method in (
                "MARCHING_CUBES",
                "DUAL_CONTOURING",
                "ADAPTIVE_DUAL_CONTOURING",
            ):
                with self.subTest(method=method):
                    mesh = compiled.mesh(resolution=sys.maxsize, method=method)
                    self.assertEqual(mesh.vertices.dtype, np.float32)
                    self.assertEqual(mesh.face_indices.dtype, np.int32)
                    self.assertEqual(mesh.loop_starts.dtype, np.int32)
                    self.assertEqual(mesh.face_sizes.dtype, np.int32)
                    self.assertTrue(
                        all(
                            array.size == 0
                            for array in (
                                mesh.vertices,
                                mesh.face_indices,
                                mesh.loop_starts,
                                mesh.face_sizes,
                            )
                        )
                    )
            with self.assertRaises(ValueError):
                compiled.mesh(method="unknown")

    def test_finite_native_reply_keeps_its_existing_bounds(self):
        compiled = modeling.CompiledShape._from_native("field", [-1, -2, -3], [1, 2, 3])
        self.assertEqual(compiled.bounds, ((-1, -2, -3), (1, 2, 3)))
        self.assertFalse(compiled.is_known_empty)

    def test_describing_and_importing_modeling_needs_no_host_or_native(self):
        script = """
import importlib.abc
import sys
blocked = {'bpy', 'bmesh', 'mathutils', 'gpu', 'gpu_extras', 'chisel',
           'engine', 'integrations', 'eas3l_native', 'numpy'}
class BlockHost(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('unexpected dependency: ' + fullname)
sys.meta_path.insert(0, BlockHost())
from eas3l.modeling import box, cylinder
import eas3l.modeling_examples
source = box((4,4,2)).difference(cylinder(0.5, 4)).solidify(0.2).array(3, (5,0,0))
description = source.description()
assert description['version'] == 1
assert len(description['nodes']) == 5
assert not blocked.intersection(sys.modules)
print('EASEL_MODELING_LAZY_IMPORT: PASS')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            capture_output=True,
            text=True,
            check=False,
            env=easelpy_env(),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("EASEL_MODELING_LAZY_IMPORT: PASS", result.stdout)

    def test_source_snapshots_do_not_retain_mutable_user_parameters(self):
        size = [4.0, 3.0, 2.0]
        source = modeling.box(size)
        expected = source.description()
        size[0] = 999.0
        exported = source.description()
        exported["nodes"][0]["op"]["primitive"]["size"][1] = 999.0
        self.assertEqual(source.description(), expected)
        self.assertEqual(
            source.union(modeling.sphere()).description()["nodes"][0],
            expected["nodes"][0],
        )

    def test_shared_sources_remain_a_linear_description_before_native_expansion(self):
        shape = modeling.sphere()
        for _ in range(40):
            shape = shape.union(shape)
        description = shape.description()
        self.assertEqual(len(description["nodes"]), 41)
        self.assertEqual(description, shape.description())

    def test_compilation_refuses_stale_native_capabilities_without_fallback(self):
        backend = types.ModuleType("eas3l_native")
        backend.__file__ = "capability-fixture-only"
        backend.SCHEMA = {"VERSION": VERSION, "FORMATS": {"ESDL_VERSION": 21}}
        with mock.patch.dict(sys.modules, {"eas3l_native": backend}):
            for capability in (False, True):
                backend.HAS_NATIVE_MODELING = capability
                with (
                    self.subTest(capability=capability),
                    self.assertRaises(NativeBuildMismatch),
                ):
                    modeling.box().compile()
            backend.MODELING_API_VERSION = 1
            backend.MODELING_BUILD_FEATURES = "EAS3L_NATIVE_MODELING_V1"
            backend.modeling_compile = mock.Mock(
                return_value=("evaluator", (0, 0, 0), (1, 1, 1))
            )
            compiled = modeling.box().compile()
            self.assertEqual(compiled.evaluator, "evaluator")
            backend.modeling_compile.assert_called_once()
