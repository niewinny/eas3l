"""The front door's import, descriptions and file layouts, without the native wheel."""

import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import eas3l
from eas3l import modeling, shapes
from eas3l.shapes import (
    Box,
    Capsule,
    Cone,
    Cylinder,
    Ellipsoid,
    GridLocations,
    Lathe,
    Locations,
    Oblong,
    Polygon,
    PolarLocations,
    Pos,
    Prism,
    Rot,
    Screw,
    Sphere,
    Spring,
    Torus,
    Trapezoid,
    Tube,
)

from ._support import easelpy_env

ROOT = Path(__file__).resolve().parents[1]


def run_python(script):
    return subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=easelpy_env(),
    )


class ImportTests(unittest.TestCase):
    def assertPasses(self, script):
        result = run_python(script + "\nprint('PASS')\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_import_eas3l_loads_no_other_module(self):
        self.assertPasses(
            """
import sys
before = set(sys.modules)
import eas3l
loaded = set(sys.modules) - before
assert loaded == {'eas3l'}, loaded
assert not hasattr(eas3l, '__version__')
"""
        )

    def test_the_star_import_and_building_a_shape_load_no_native_numpy_or_host(self):
        self.assertPasses(
            """
import importlib.abc
import sys
blocked = {'bpy', 'bmesh', 'mathutils', 'gpu', 'gpu_extras', 'chisel', 'engine',
           'integrations', 'eas3l_native', 'numpy'}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('unexpected dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from eas3l import *
part = Box(4, 4, 2) - GridLocations(2, 2, 2, 2) * Cylinder(0.5, 4)
part = Rot(z=45) * (part + Pos(z=2) * Sphere(1)).smooth_union(Torus(2, 0.5), 0.1)
part = part.solidify(0.2).mirror('X').bisect(Pos(z=3))
part = part + Polygon([(0, 0), (1, 0), (0, 1)], 1) + Tube([(0, 0, 0), (1, 0, 0)], 0.1)
part = part + Lathe([(1, 0), (2, 0), (2, 1)]) + Spring(1, 1, 2, 0.1) + Screw(1, 0.1, 0.5, 2)
part = part + PolarLocations(3, 4) * Prism(1, 1, 3) + Locations((1, 2)) * Ellipsoid(1, 2, 3)
assert part.description()['version'] == 1
assert repr(part)
assert not blocked.intersection(sys.modules)
"""
        )

    def test_a_shape_loads_the_wheel_only_when_it_compiles(self):
        backend = mock.Mock(side_effect=AssertionError("loaded the wheel"))
        with mock.patch.object(modeling, "_backend", backend):
            part = Box(1, 1, 1) - Sphere(1)
            part.description()
            backend.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "loaded the wheel"):
                part.compile()

    def test_the_lower_modules_leave_the_front_door_unloaded(self):
        self.assertPasses(
            """
import sys
import eas3l.native
assert 'eas3l.modeling' not in sys.modules
assert 'eas3l.shapes' not in sys.modules
import eas3l.sources
from eas3l import sources, native
assert 'eas3l.shapes' not in sys.modules
assert 'eas3l_native' not in sys.modules and 'numpy' not in sys.modules
"""
        )

    def test_importing_sketches_loads_no_kernel(self):
        self.assertPasses(
            """
import sys
import eas3l.sketch
from eas3l import sketch
assert sketch is eas3l.sketch
# What import machinery and tools probe a module for.
for name in ('__path__', '__wrapped__', '_private'):
    assert not hasattr(sketch, name), name
assert 'eas3l_native' not in sys.modules and 'numpy' not in sys.modules
assert 'eas3l.shapes' not in sys.modules and 'eas3l.modeling' not in sys.modules
"""
        )

    def test_sketches_refuse_a_kernel_without_the_sketch_api(self):
        from eas3l import sketch
        from eas3l.native import NativeBuildMismatch

        for kernel in (
            mock.Mock(spec=[]),
            mock.Mock(spec=["HAS_NATIVE_SKETCH"], HAS_NATIVE_SKETCH=True),
            mock.Mock(HAS_NATIVE_SKETCH=True, SKETCH_API_VERSION=2),
        ):
            with self.subTest(kernel=kernel):
                with mock.patch.object(sketch, "import_module", return_value=kernel):
                    self.assertRaises(
                        NativeBuildMismatch, getattr, sketch, "create_sketch"
                    )

    def test_the_package_names_the_front_door_and_nothing_else_changes(self):
        self.assertEqual(eas3l.__all__, shapes.__all__)
        namespace = {}
        exec("from eas3l import *", namespace)
        namespace.pop("__builtins__")
        self.assertEqual(set(namespace), set(eas3l.__all__))
        for name in eas3l.__all__:
            with self.subTest(name=name):
                self.assertIs(getattr(eas3l, name), getattr(shapes, name))
                self.assertIn(name, dir(eas3l))
        self.assertFalse(hasattr(eas3l, "NotAShape"))
        with self.assertRaises(ImportError):
            exec("from eas3l import NotAShape")


def nodes(shape):
    return shape.description()["nodes"]


def top(shape):
    return nodes(shape)[-1]["op"]


class ConstructorTests(unittest.TestCase):
    def test_each_shape_is_the_description_the_lower_layer_builds(self):
        half_turn = Rot(x=90).matrix
        for front, lower in (
            (Box(4, 3, 2), modeling.box((4, 3, 2))),
            (Box(4, 3, 2, rounding=1), modeling.box((4, 3, 2), rounding=1)),
            (Sphere(2), modeling.sphere(2)),
            (Cylinder(1, 2), modeling.cylinder(1, 2)),
            (Cylinder(1, 2, rounding=0.1), modeling.cylinder(1, 2, rounding=0.1)),
            (Cone(2, 5), modeling.primitive("CONE", size=(4, 4, 5), shape_param=0)),
            (
                Cone(2, 5, top=0.5),
                modeling.primitive("CONE", size=(4, 4, 5), shape_param=0.5),
            ),
            (
                Torus(3, 1),
                modeling.primitive("TORUS", half_extents=(4, 1, 4), matrix=half_turn),
            ),
            (Capsule(1, 6), modeling.primitive("CAPSULE", size=(2, 2, 6))),
            (Prism(2, 3), modeling.primitive("PRISM", size=(4, 4, 3), shape_param=6)),
            (
                Prism(2, 3, sides=8, bevel=0.1),
                modeling.primitive("PRISM", size=(4, 4, 3), shape_param=8, bevel=0.1),
            ),
            (
                Trapezoid(4, 3, 2),
                modeling.primitive("TRAPEZOID", size=(4, 3, 2), shape_param=0.5),
            ),
            (Oblong(6, 2, 1), modeling.primitive("OBLONG", size=(6, 2, 1), bevel=1.0)),
            (
                Oblong(6, 2, 1, bevel=0.25),
                modeling.primitive("OBLONG", size=(6, 2, 1), bevel=0.25),
            ),
        ):
            with self.subTest(front=nodes(front)):
                self.assertEqual(front.description(), lower.description())

    def test_a_triangular_prism_is_the_kernels_triangle_made_equilateral(self):
        operation = top(Prism(2, 4, sides=3))
        self.assertEqual(operation["kind"], "TRANSFORM")
        self.assertEqual(operation["matrix"][12:15], [-0.5, 0.0, 0.0])
        primitive = nodes(Prism(2, 4, sides=3))[0]["op"]["primitive"]
        self.assertEqual(primitive["kind"], "PRISM")
        self.assertEqual(primitive["shape_param"], 3)
        self.assertEqual(primitive["half_extents"], [1.5, math.sqrt(3.0), 2.0])

    def test_a_torus_stands_on_z_through_an_exact_quarter_turn(self):
        matrix = nodes(Torus(3, 1))[0]["op"]["primitive"]["matrix"]
        self.assertEqual(matrix, [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1])

    def test_source_shapes_describe_the_native_inputs(self):
        ellipsoid = nodes(Ellipsoid(4, 2, 1))[0]["op"]["source"]
        self.assertEqual(
            ellipsoid["input"], {"kind": "ELLIPSOID", "half_extents": [2.0, 1.0, 0.5]}
        )
        corners = [(0, 0), (2, 0), (0, 2)]
        polygon = nodes(Polygon(corners, 3))[0]["op"]["source"]["input"]
        self.assertEqual(polygon["kind"], "NGON")
        self.assertEqual(polygon["points"], [[0, 0], [2, 0], [0, 2]])
        self.assertEqual(polygon["radii"], [0.0, 0.0, 0.0])
        self.assertEqual(polygon["half_depth"], 1.5)
        each = nodes(Polygon(corners, 3, radii=(0.1, 0.2, 0.3)))[0]["op"]["source"]
        self.assertEqual(each["input"]["radii"], [0.1, 0.2, 0.3])
        capped = nodes(Polygon(corners, 3, rounding=0.1, profile="CHAMFER"))[0]
        self.assertEqual(
            capped["op"]["source"]["controls"], {"rounding": 0.1, "profile": 1}
        )
        lathe = nodes(Lathe([(1, 0), (2, 0), (2, 3)], radii=0.1))[0]["op"]["source"]
        self.assertEqual(lathe["input"]["kind"], "LATHE")
        self.assertEqual(
            lathe["input"]["path"],
            {
                "points": [[1, 0.0, 0], [2, 0.0, 0], [2, 0.0, 3]],
                "kinds": [1, 1, 1],
                "roundings": [0.1, 0.1, 0.1],
                "cyclic": True,
            },
        )
        run = ((0, 0, 0), (1, 0, 0), (1, 1, 0))
        straight = nodes(Tube(run, 0.5))[0]["op"]["source"]["input"]
        self.assertEqual(straight["kind"], "TUBE")
        self.assertEqual(straight["radius"], 0.5)
        self.assertEqual(straight["path"]["kinds"], [1, 1, 1])
        self.assertIs(straight["path"]["cyclic"], False)
        curve = nodes(Tube(run, 0.5, smooth=True, closed=True))[0]["op"]["source"]
        self.assertEqual(curve["input"]["path"]["kinds"], [0, 0, 0])
        self.assertIs(curve["input"]["path"]["cyclic"], True)
        spring = nodes(Spring(2, 1, 4, 0.2, left_handed=True))[0]["op"]["source"]
        self.assertEqual(
            (
                spring["input"]["kind"],
                spring["input"]["radius"],
                spring["input"]["pitch"],
                spring["input"]["turns"],
                spring["input"]["wire_radius"],
                spring["input"]["left_handed"],
            ),
            ("SPRING", 2, 1, 4, 0.2, True),
        )
        screw = nodes(Screw(1, 0.2, 0.5, 4))[0]["op"]["source"]["input"]
        self.assertEqual(
            (
                screw["kind"],
                screw["core_radius"],
                screw["thread_depth"],
                screw["pitch"],
                screw["length"],
                screw["bevel"],
            ),
            ("SCREW", 1, 0.2, 0.5, 4, 0.0),
        )
        self.assertEqual(
            nodes(Screw(1, 0.2, 0.5, 4, bevel=0.1))[0]["op"]["source"]["input"][
                "bevel"
            ],
            0.1,
        )

    def test_numpy_numbers_become_the_python_numbers_the_boundary_reads(self):
        built = Box(np.int64(2), np.float32(1.5), np.float64(3))
        size = nodes(built)[0]["op"]["primitive"]["size"]
        self.assertEqual(size, [2, 1.5, 3.0])
        self.assertEqual([type(value) for value in size], [int, float, float])
        array = nodes(Polygon(np.array([(0, 0), (2, 0), (0, 2)]), 1))[0]
        self.assertEqual(
            array["op"]["source"]["input"]["points"], [[0, 0], [2, 0], [0, 2]]
        )

    def test_what_the_kernel_would_quietly_change_is_refused_here(self):
        for label, call in (
            ("torus", lambda: Torus(1, 2)),
            ("prism sides", lambda: Prism(1, 1, 2)),
            ("prism fraction", lambda: Prism(1, 1, 4.5)),
            ("polygon", lambda: Polygon([(0, 0), (1, 0)], 1)),
            ("polygon depth", lambda: Polygon([(0, 0), (1, 0), (0, 1)], 0)),
            ("lathe", lambda: Lathe([(1, 0), (2, 0)])),
            ("lathe axis", lambda: Lathe([(-1, 0), (2, 0), (2, 1)])),
            ("tube", lambda: Tube([(0, 0, 0)], 1)),
            ("tube radius", lambda: Tube([(0, 0, 0), (1, 0, 0)], 0)),
            ("ellipsoid", lambda: Ellipsoid(0, 1, 1)),
            ("spring", lambda: Spring(1, 1, 0, 0.1)),
            ("screw", lambda: Screw(1, 0.1, 0.5, 0)),
            ("nan", lambda: Ellipsoid(float("nan"), 1, 1)),
            ("grid", lambda: GridLocations(1, 1, 0, 2)),
            ("circle", lambda: PolarLocations(1, 0)),
            ("no points", lambda: Locations()),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                call()


class OperatorTests(unittest.TestCase):
    def test_operators_are_the_boolean_methods(self):
        a, b = Box(1, 2, 3), Sphere(1)
        for front, method in (
            (a - b, a.difference(b)),
            (a + b, a.union(b)),
            (a & b, a.intersection(b)),
        ):
            with self.subTest(top(method)["operation"]):
                self.assertEqual(front.description(), method.description())

    def test_rebinding_leaves_the_old_value_alone(self):
        original = Box(1, 2, 3)
        kept = original
        expected = kept.description()
        original -= Sphere(1)
        self.assertIsNot(original, kept)
        self.assertEqual(kept.description(), expected)
        self.assertEqual(top(original)["operation"], "DIFFERENCE")

    def test_shapes_refuse_what_is_not_a_shape(self):
        shape = Box(1, 1, 1)
        for call in (
            lambda: shape + 1,
            lambda: shape - 1,
            lambda: shape & 1,
            lambda: 1 + shape,
            lambda: shape * Pos(1),
            lambda: Pos(1) * 3,
            lambda: GridLocations(1, 1, 2, 2) * "shape",
        ):
            with self.assertRaises(TypeError):
                call()

    def test_a_long_shared_chain_prints_shortly(self):
        shape = Sphere(1)
        for _ in range(60):
            shape = shape + shape
        self.assertEqual(repr(shape), "Shape(BOOLEAN)")
        self.assertEqual(repr(Box(1, 1, 1)), "Shape(PRIMITIVE)")

    def test_smooth_joins_take_their_width_either_way_and_a_named_profile(self):
        a, b = Box(1, 2, 3), Sphere(1)
        self.assertEqual(
            a.smooth_union(b, 0.5).description(),
            a.smooth_union(b, blend=0.5).description(),
        )
        self.assertEqual(top(a.smooth_difference(b, 0.5))["blend"], 0.5)
        self.assertEqual(top(a.smooth_intersection(b, 0.5))["blend"], 0.5)
        self.assertEqual(top(a.smooth_union(b, 0.5, profile="CHAMFER"))["profile"], 1)
        self.assertEqual(top(a.smooth_union(b, 0.5, profile=1))["profile"], 1)

    def test_profile_names_are_the_numbers_a_primitive_stores(self):
        named = Box(1, 2, 3, rounding=0.1, profile="CHAMFER")
        self.assertEqual(
            named.description(),
            Box(1, 2, 3, rounding=0.1, profile=1).description(),
        )
        beveled = Prism(1, 1, bevel=0.1, bevel_profile="SHARP")
        self.assertEqual(nodes(beveled)[0]["op"]["primitive"]["bevel_profile"], 2)
        with self.assertRaisesRegex(ValueError, "unknown profile 'WAVY'"):
            Box(1, 2, 3, rounding=0.1, profile="WAVY")
        with self.assertRaisesRegex(ValueError, "unknown profile"):
            Box(1, 2, 3).smooth_union(Sphere(1), 0.1, profile="WAVY")
        with self.assertRaisesRegex(ValueError, "unknown profile"):
            Sphere(1).bisect(blend=0.1, profile="WAVY")


class ModifierTests(unittest.TestCase):
    def test_plain_spellings_are_the_modifier_records(self):
        shape = Box(1, 2, 3)
        frame = Pos(z=1) * Rot(x=30)
        for plain, explicit in (
            (
                shape.mirror(),
                shape.modifier(
                    "MIRROR", axes=(1 == 1, 0 == 1, 0 == 1), flipped=(False,) * 3
                ),
            ),
            (
                shape.mirror("XZ", flipped="Z", blend=0.1),
                shape.modifier(
                    "MIRROR",
                    axes=(True, False, True),
                    flipped=(False, False, True),
                    blend=0.1,
                ),
            ),
            (
                shape.mirror((True, False, False)),
                shape.modifier(
                    "MIRROR", axes=(True, False, False), flipped=(False,) * 3
                ),
            ),
            (shape.bisect(), shape.modifier("BISECT")),
            (
                shape.bisect(frame, blend=0.1),
                shape.modifier("BISECT", frame=frame.matrix, blend=0.1),
            ),
            (
                shape.bisect(frame=frame.matrix),
                shape.modifier("BISECT", frame=frame.matrix),
            ),
            (
                shape.bisect(blend=0.2, profile="CHAMFER"),
                shape.modifier("BISECT", blend=0.2, profile=1),
            ),
            (
                shape.infill(2, 0.1),
                shape.modifier("INFILL", cell_size=(2, 2, 2), wall=0.1),
            ),
            (
                shape.infill((1, 2, 3), 0.1, shell=0.2),
                shape.modifier("INFILL", cell_size=(1, 2, 3), wall=0.1, shell=0.2),
            ),
            (
                shape.infill(cell_size=(1, 2, 3), wall=0.1),
                shape.modifier("INFILL", cell_size=(1, 2, 3), wall=0.1),
            ),
            (
                shape.twist(0.3, "X"),
                shape.modifier("TWIST", strength=0.3, axis="X"),
            ),
            (shape.twist(0.3), shape.modifier("TWIST", strength=0.3, axis="Z")),
            (
                shape.twist(0.3, frame=frame),
                shape.modifier("TWIST", strength=0.3, axis="Z", frame=frame.matrix),
            ),
            (
                shape.bend(0.3, axis="Y", limits=(-1, 1)),
                shape.modifier("BEND", strength=0.3, axis="Y", limits=(-1, 1)),
            ),
            (shape.taper(0.3, "Y"), shape.modifier("TAPER", amount=0.3, axis="Y")),
            (shape.revolve(2, "X"), shape.modifier("REVOLVE", radius=2, axis="X")),
        ):
            with self.subTest(top(explicit)["modifier"]):
                self.assertEqual(plain.description(), explicit.description())

    def test_bad_axes_and_copies_as_a_frame_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown axes"):
            Sphere(1).mirror("Q")
        with self.assertRaisesRegex(ValueError, "unknown axes"):
            Sphere(1).mirror("x")
        with self.assertRaisesRegex(ValueError, "one rigid placement"):
            Sphere(1).bisect(GridLocations(1, 1, 2, 2))
        with self.assertRaisesRegex(ValueError, "one rigid placement"):
            Sphere(1).twist(1, frame=Pos(1) * Locations((0, 0)))


class PlacementTests(unittest.TestCase):
    def test_a_move_is_a_translation(self):
        shape = Box(1, 2, 3)
        self.assertEqual(
            (Pos(1, 2, 3) * shape).description(),
            shape.translated((1, 2, 3)).description(),
        )
        self.assertEqual(Pos(z=5).matrix[12:15], (0.0, 0.0, 5))
        self.assertEqual(Pos().matrix[12:15], (0.0, 0.0, 0.0))

    def test_a_list_where_a_number_belongs_is_refused_at_the_call(self):
        with self.assertRaises(TypeError):
            Pos((1, 2, 3))
        with self.assertRaises(TypeError):
            Locations([(0, 0), (1, 1)])

    def test_quarter_turns_are_exact(self):
        # Column-major: each row here is the image of one axis.
        for turn, images in (
            (Rot(), ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
            (Rot(z=90), ((0, 1, 0), (-1, 0, 0), (0, 0, 1))),
            (Rot(z=-90), ((0, -1, 0), (1, 0, 0), (0, 0, 1))),
            (Rot(z=180), ((-1, 0, 0), (0, -1, 0), (0, 0, 1))),
            (Rot(z=450), ((0, 1, 0), (-1, 0, 0), (0, 0, 1))),
            (Rot(x=90), ((1, 0, 0), (0, 0, 1), (0, -1, 0))),
            (Rot(y=90), ((0, 0, -1), (0, 1, 0), (1, 0, 0))),
            # X first, then Z: Y turns onto Z and stays; X stays and turns onto Y.
            (Rot(x=90, z=90), ((0, 1, 0), (0, 0, 1), (1, 0, 0))),
        ):
            with self.subTest(images=images):
                self.assertEqual(
                    turn.matrix,
                    (*images[0], 0, *images[1], 0, *images[2], 0, 0, 0, 0, 1),
                )

    def test_other_angles_stay_rigid(self):
        columns = Rot(10, 20, 30).matrix
        axes = [columns[i : i + 3] for i in (0, 4, 8)]
        for i, a in enumerate(axes):
            for j, b in enumerate(axes):
                dot = sum(x * y for x, y in zip(a, b))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=14)
        cross = (
            axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1],
            axes[0][2] * axes[1][0] - axes[0][0] * axes[1][2],
            axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0],
        )
        for computed, stored in zip(cross, axes[2]):
            self.assertAlmostEqual(computed, stored, places=14)

    def test_a_product_places_by_the_right_hand_first(self):
        product = Pos(1, 2, 3) * Rot(z=90)
        self.assertEqual(
            product.matrix,
            (0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1),
        )
        flipped = Rot(z=90) * Pos(1, 2, 3)
        self.assertEqual(flipped.matrix[12:15], (-2, 1, 3))
        shape = Box(1, 2, 3)
        self.assertEqual(
            [node["op"]["kind"] for node in nodes(product * shape)],
            ["PRIMITIVE", "TRANSFORM", "TRANSFORM"],
        )

    def test_a_placement_is_immutable(self):
        with self.assertRaises(AttributeError):
            Pos(1).matrix = None

    def test_a_grid_is_the_kernels_array_centred_on_the_origin(self):
        grid = GridLocations(60, 40, 3, 2) * Cylinder(4, 10)
        records = nodes(grid)
        self.assertEqual(
            [record["op"]["kind"] for record in records],
            ["PRIMITIVE", "MODIFIER", "MODIFIER", "TRANSFORM"],
        )
        self.assertEqual(records[1]["op"]["modifier"]["count"], 3)
        self.assertEqual(records[1]["op"]["modifier"]["offset"], [60, 0.0, 0.0])
        self.assertEqual(records[2]["op"]["modifier"]["count"], 2)
        self.assertEqual(records[2]["op"]["modifier"]["offset"], [0.0, 40, 0.0])
        self.assertEqual(records[3]["op"]["matrix"][12:15], [-60, -20, 0.0])

    def test_a_grid_of_one_needs_no_array(self):
        records = nodes(GridLocations(60, 0, 3, 1) * Sphere(1))
        self.assertEqual(
            [record["op"]["kind"] for record in records],
            ["PRIMITIVE", "MODIFIER", "TRANSFORM"],
        )
        records = nodes(GridLocations(0, 0, 1, 1) * Sphere(1))
        self.assertEqual(
            [record["op"]["kind"] for record in records], ["PRIMITIVE", "TRANSFORM"]
        )

    def test_copies_are_a_union_of_placed_shapes(self):
        records = nodes(Locations((1, 2), (3, 4, 5)) * Sphere(1))
        kinds = [record["op"]["kind"] for record in records]
        self.assertEqual(kinds, ["PRIMITIVE", "TRANSFORM", "TRANSFORM", "BOOLEAN"])
        self.assertEqual(records[1]["op"]["matrix"][12:15], [1, 2, 0.0])
        self.assertEqual(records[2]["op"]["matrix"][12:15], [3, 4, 5])
        self.assertEqual(records[3]["op"]["operation"], "UNION")

    def test_a_circle_of_copies_starts_on_x_and_turns_with_the_circle(self):
        records = nodes(PolarLocations(2, 4) * Sphere(1))
        matrices = [
            r["op"]["matrix"] for r in records if r["op"]["kind"] == "TRANSFORM"
        ]
        self.assertEqual(len(matrices), 4)
        self.assertEqual(matrices[0][12:15], [2.0, 0.0, 0.0])
        self.assertEqual(matrices[1][12:15], [0.0, 2.0, 0.0])
        self.assertEqual(matrices[1][:3], [0.0, 1.0, 0.0])
        self.assertEqual(matrices[2][12:15], [-2.0, 0.0, 0.0])
        self.assertEqual(matrices[2][:3], [-1.0, 0.0, 0.0])
        fixed = nodes(PolarLocations(2, 4, rotate=False) * Sphere(1))
        matrices = [r["op"]["matrix"] for r in fixed if r["op"]["kind"] == "TRANSFORM"]
        self.assertEqual(matrices[1][:3], [1.0, 0.0, 0.0])
        self.assertEqual(matrices[1][12:15], [0.0, 2.0, 0.0])
        started = nodes(PolarLocations(2, 2, start=90) * Sphere(1))
        matrices = [
            r["op"]["matrix"] for r in started if r["op"]["kind"] == "TRANSFORM"
        ]
        self.assertEqual(matrices[0][12:15], [0.0, 2.0, 0.0])
        self.assertEqual(matrices[1][12:15], [0.0, -2.0, 0.0])


def square_and_triangle():
    """One quad and one triangle, wound counter-clockwise seen from +Z."""
    vertices = np.array(
        [0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1],
        dtype=np.float32,
    )
    return modeling.Mesh(
        vertices,
        np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int32),
        np.array([0, 4], dtype=np.int32),
        np.array([4, 3], dtype=np.int32),
    )


class MeshFileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_binary_stl_layout_fans_the_quad_and_keeps_its_winding(self):
        path = self.folder / "part.stl"
        square_and_triangle().write(path)
        data = path.read_bytes()
        self.assertEqual(data[:16], b"Eas3l binary STL")
        self.assertEqual(len(data), 84 + 3 * 50)
        self.assertNotEqual(data[:5], b"solid")
        self.assertEqual(struct.unpack_from("<I", data, 80), (3,))
        triangles = [
            struct.unpack_from("<12fH", data, 84 + index * 50) for index in range(3)
        ]
        for values in triangles:
            self.assertEqual(values[:3], (0.0, 0.0, 1.0))
            self.assertEqual(values[12], 0)
        self.assertEqual(
            [values[3:12] for values in triangles],
            [
                (0, 0, 0, 2, 0, 0, 2, 2, 0),
                (0, 0, 0, 2, 2, 0, 0, 2, 0),
                (0, 0, 1, 1, 0, 1, 0, 1, 1),
            ],
        )

    def test_a_collapsed_triangle_keeps_a_zero_normal(self):
        path = self.folder / "line.stl"
        vertices = np.array([0, 0, 0, 1, 0, 0, 2, 0, 0], dtype=np.float32)
        modeling.Mesh(
            vertices,
            np.array([0, 1, 2], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([3], dtype=np.int32),
        ).write(path)
        self.assertEqual(
            struct.unpack_from("<3f", path.read_bytes(), 84), (0.0, 0.0, 0.0)
        )

    def test_obj_keeps_the_faces_and_numbers_vertices_from_one(self):
        path = self.folder / "part.obj"
        square_and_triangle().write(path)
        self.assertEqual(
            path.read_bytes(),
            b"v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nv 0 0 1\nv 1 0 1\nv 0 1 1\n"
            b"f 1 2 3 4\nf 5 6 7\n",
        )

    def test_obj_coordinates_round_trip_single_precision(self):
        path = self.folder / "precise.obj"
        values = np.array([0.1, -1.0e-7, 12345.678, 1, 0, 0, 0, 1, 0], dtype=np.float32)
        modeling.Mesh(
            values,
            np.array([0, 1, 2], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([3], dtype=np.int32),
        ).write(path)
        first = path.read_text().splitlines()[0].split()[1:]
        self.assertEqual(
            np.array(first, dtype=np.float32).tobytes(), values[:3].tobytes()
        )

    def test_the_suffix_chooses_the_format_in_any_case_and_any_path_type(self):
        mesh = square_and_triangle()
        mesh.write(self.folder / "upper.STL")
        mesh.write(str(self.folder / "text.Obj"))
        self.assertEqual((self.folder / "upper.STL").read_bytes()[:5], b"Eas3l")
        self.assertTrue((self.folder / "text.Obj").read_text().startswith("v "))

    def test_an_unknown_suffix_is_refused_before_any_meshing(self):
        with mock.patch.object(
            modeling.Shape, "compile", side_effect=AssertionError("compiled")
        ):
            for name in ("part.step", "part", "part.stl.txt"):
                with (
                    self.subTest(name),
                    self.assertRaisesRegex(ValueError, "cannot write"),
                ):
                    Box(1, 1, 1).export(self.folder / name)
        with self.assertRaisesRegex(ValueError, "cannot write"):
            square_and_triangle().write(self.folder / "part.step")
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_a_shape_with_no_surface_writes_no_file(self):
        empty = modeling.Mesh(
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
        for name in ("empty.stl", "empty.obj"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "no surface"):
                empty.write(self.folder / name)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_export_passes_its_mesh_settings_to_the_compiled_shape(self):
        compiled = mock.Mock()
        compiled.mesh.return_value = square_and_triangle()
        path = self.folder / "part.stl"
        with mock.patch.object(modeling.Shape, "compile", return_value=compiled):
            Box(1, 1, 1).export(path, resolution=12, method="DUAL_CONTOURING")
        compiled.mesh.assert_called_once_with(resolution=12, method="DUAL_CONTOURING")
        self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
