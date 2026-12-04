"""Source instructions and capability admission remain independent of geometry."""

import subprocess
import sys
import types
import unittest
from unittest.mock import Mock, patch

from eas3l import modeling, sources
from eas3l.native import NativeBuildMismatch

from ._support import easelpy_env


class SourceInstructionTests(unittest.TestCase):
    def test_profile_extrusion_describes_detached_instructions_without_native(self):
        program = {
            "format": "easel.profile_program",
            "version": 1,
            "units": "mm",
            "instructions": [
                {
                    "id": "circle",
                    "source_ids": ["authored"],
                    "op": {
                        "kind": "CIRCLE",
                        "center": [1.0000000000000002, -0.0],
                        "radius": 2.0,
                    },
                }
            ],
            "output_slot": 0,
            "output_id": "circle",
            "origin": None,
        }
        with patch.object(
            sources,
            "_backend",
            side_effect=AssertionError("instruction building loaded native"),
        ):
            shape = sources.profile_extrusion(
                program, 4, units_to_model=0.001, offset=-1, cap_rounding=0.25
            )
            program["instructions"][0]["op"]["radius"] = 99
            specification = shape.description()["nodes"][0]["op"]["source"]
        self.assertEqual(specification["input"]["kind"], "PROFILE")
        self.assertEqual(
            specification["input"]["program"]["instructions"][0]["op"]["radius"], 2
        )
        self.assertEqual(
            specification["input"]["program"]["instructions"][0]["op"]["center"],
            [1.0000000000000002, -0.0],
        )
        self.assertEqual(specification["input"]["units_to_model"], 0.001)
        self.assertEqual(
            specification["input"]["lift"],
            {"kind": "EXTRUSION", "depth": 4, "offset": -1, "cap_rounding": 0.25},
        )

    def test_generator_settings_are_in_the_source_input_and_controls_remain_separate(
        self,
    ):
        shape = sources.spring(left_handed=True, controls={"rounding": 0.1})
        specification = shape.description()["nodes"][0]["op"]["source"]
        self.assertIs(specification["input"]["left_handed"], True)
        self.assertNotIn("left_handed", specification)
        self.assertEqual(specification["controls"], {"rounding": 0.1})

    def test_import_and_composed_instructions_do_not_load_native(self):
        script = """
import importlib.abc
import sys
class DenyNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'eas3l_native':
            raise AssertionError('instruction building imported native code')
sys.meta_path.insert(0, DenyNative())
from eas3l import modeling, sources
shape = sources.tube({'points': [[0,0,0],[1,0,0],[0,1,0]]})
shape = shape.difference(modeling.sphere(.1)).solidify(.01)
assert [n['op']['kind'] for n in shape.description()['nodes']] == [
    'SOURCE', 'PRIMITIVE', 'BOOLEAN', 'MODIFIER']
assert 'eas3l_native' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            capture_output=True,
            text=True,
            env=easelpy_env(),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_source_instructions_keep_independent_saved_values(self):
        specification = {
            "input": {
                "kind": "TUBE",
                "path": {"points": [[0, 0, 0], [1, 0, 0]]},
                "radius": 0.2,
            }
        }
        shape = modeling.source(specification)
        specification["input"]["path"]["points"][0][0] = 9
        packet = shape.description()
        self.assertEqual(
            packet["nodes"][0]["op"]["source"]["input"]["path"]["points"][0], [0, 0, 0]
        )
        packet["nodes"][0]["op"]["source"]["input"]["path"]["points"][0][0] = 4
        self.assertEqual(
            shape.description()["nodes"][0]["op"]["source"]["input"]["path"]["points"][
                0
            ],
            [0, 0, 0],
        )

    def test_source_marker_requires_the_compiled_version_and_feature(self):
        valid = {
            "HAS_NATIVE_SOURCES": True,
            "SOURCES_API_VERSION": 1,
            "SOURCES_BUILD_FEATURES": "EAS3L_NATIVE_SOURCES_V1",
        }
        for field, value in (
            ("HAS_NATIVE_SOURCES", 1),
            ("SOURCES_API_VERSION", True),
            ("SOURCES_API_VERSION", 2),
            ("SOURCES_BUILD_FEATURES", ""),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(NativeBuildMismatch),
            ):
                sources._ensure_backend(
                    types.SimpleNamespace(**{**valid, field: value})
                )
        backend = types.SimpleNamespace(**valid)
        self.assertIs(sources._ensure_backend(backend), backend)

    def test_source_composition_uses_the_existing_direct_compiler(self):
        evaluator = object()
        backend = types.SimpleNamespace(
            HAS_NATIVE_SOURCES=True,
            SOURCES_API_VERSION=1,
            SOURCES_BUILD_FEATURES="EAS3L_NATIVE_SOURCES_V1",
            modeling_compile=Mock(return_value=(evaluator, [-1, -2, -3], [1, 2, 3])),
        )
        shape = sources.spring().difference(modeling.box())
        with patch.object(modeling, "_backend", return_value=backend):
            compiled = shape.compile()
        self.assertIs(compiled.evaluator, evaluator)
        self.assertEqual(compiled.bounds, ((-1, -2, -3), (1, 2, 3)))
        backend.modeling_compile.assert_called_once_with(shape.description())


if __name__ == "__main__":
    unittest.main()
