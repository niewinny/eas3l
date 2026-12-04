"""The front door on the real kernel: its fields, its copies and its files.

The oracles here are written out in NumPy, independent of any field the kernel computes.
"""

import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eas3l import modeling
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


def lattice(low, high, count=13):
    """A slightly irregular grid: no point sits on a shape's symmetry planes by accident."""
    axes = [
        np.linspace(low[axis], high[axis], count) + 0.0123 * (axis + 1)
        for axis in range(3)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def box_field(points, half):
    q = np.abs(points) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def extruded(flat, heights, half_height):
    """Exact distance of an extrusion from the distance of its section."""
    w = np.stack((flat, np.abs(heights) - half_height), axis=-1)
    return np.linalg.norm(np.maximum(w, 0.0), axis=-1) + np.minimum(w.max(axis=-1), 0.0)


def polygon_field(points, corners):
    """Signed distance of 2D points to a closed polygon: nearest edge and an even-odd count."""
    corners = np.asarray(corners, dtype=np.float64)
    ends = np.roll(corners, -1, axis=0)
    best = np.full(len(points), np.inf)
    inside = np.zeros(len(points), dtype=bool)
    for start, end in zip(corners, ends):
        edge = end - start
        relative = points - start
        along = np.clip((relative @ edge) / (edge @ edge), 0.0, 1.0)
        best = np.minimum(
            best, np.linalg.norm(relative - along[:, None] * edge, axis=1)
        )
        crosses = (start[1] > points[:, 1]) != (end[1] > points[:, 1])
        reach = (
            start[0]
            + (points[:, 1] - start[1])
            / np.where(edge[1] == 0.0, 1.0, edge[1])
            * edge[0]
        )
        inside ^= crosses & (points[:, 0] < reach)
    return np.where(inside, -best, best)


def regular_corners(radius, sides):
    """A regular polygon with one flat side facing +X."""
    return [
        (
            radius * math.cos((2 * index + 1) * math.pi / sides),
            radius * math.sin((2 * index + 1) * math.pi / sides),
        )
        for index in range(sides)
    ]


def segments_field(points, path, radius):
    best = np.full(len(points), np.inf)
    for start, end in zip(path[:-1], path[1:]):
        start, end = (
            np.asarray(start, dtype=np.float64),
            np.asarray(end, dtype=np.float64),
        )
        edge = end - start
        along = np.clip(((points - start) @ edge) / (edge @ edge), 0.0, 1.0)
        best = np.minimum(
            best, np.linalg.norm(points - start - along[:, None] * edge, axis=1)
        )
    return best - radius


class FieldCase(unittest.TestCase):
    def assertSameMaterial(self, shape, oracle, low, high, margin=1e-3):
        """Inside and outside agree wherever the oracle is clear of the surface."""
        points = lattice(low, high)
        actual = shape.evaluate(points)
        expected = oracle(points)
        clear = np.abs(expected) > margin
        wrong = clear & ((actual < 0.0) != (expected < 0.0))
        self.assertGreater(
            int(np.count_nonzero(clear & (expected < 0.0))), 0, "no inside"
        )
        self.assertGreater(
            int(np.count_nonzero(clear & (expected > 0.0))), 0, "no outside"
        )
        self.assertFalse(
            wrong.any(),
            f"{int(wrong.sum())} points disagree, first {points[wrong][:3].tolist()}",
        )

    def assertBitIdentical(self, first, second, points=None):
        if points is None:
            points = lattice((-6, -6, -6), (6, 6, 6))
        self.assertEqual(
            first.evaluate(points).tobytes(), second.evaluate(points).tobytes()
        )
        self.assertEqual(first.compile().bounds, second.compile().bounds)


class FrontDoorIsTheRealFieldTests(FieldCase):
    def test_box_minus_cylinder_is_bit_identical_to_the_modeling_api(self):
        front = Box(4, 4, 2) - Cylinder(0.5, 4)
        lower = modeling.box((4.0, 4.0, 2.0)).difference(
            modeling.cylinder(radius=0.5, height=4.0)
        )
        random = np.random.default_rng(20261102).uniform(-5.0, 5.0, (2000, 3))
        for points in (lattice((-3, -3, -3), (3, 3, 3), 21), random):
            self.assertBitIdentical(front, lower, points)
        self.assertEqual(front.to_esdl(), lower.to_esdl())
        value = front.evaluate((0.0, 0.0, 0.0))
        self.assertEqual(value, lower.compile().evaluate(np.zeros((1, 3)))[0])
        self.assertAlmostEqual(value, 0.5, places=6)

    def test_union_and_intersection_are_bit_identical_too(self):
        a, b = Box(4, 4, 2), Pos(1) * Sphere(1.5)
        lower_a = modeling.box((4.0, 4.0, 2.0))
        lower_b = modeling.sphere(1.5).translated((1.0, 0.0, 0.0))
        self.assertBitIdentical(a + b, lower_a.union(lower_b))
        self.assertBitIdentical(a & b, lower_a.intersection(lower_b))

    def test_each_shape_holds_the_material_its_sizes_say(self):
        points_xy = lambda p: np.linalg.norm(p[:, :2], axis=1)  # noqa: E731
        cases = (
            (
                "box",
                Box(4, 6, 8),
                lambda p: box_field(p, (2.0, 3.0, 4.0)),
                (-5, -5, -5),
                (5, 5, 5),
            ),
            (
                "sphere",
                Sphere(2),
                lambda p: np.linalg.norm(p, axis=1) - 2.0,
                (-3, -3, -3),
                (3, 3, 3),
            ),
            (
                "cylinder",
                Cylinder(2, 6),
                lambda p: extruded(points_xy(p) - 2.0, p[:, 2], 3.0),
                (-4, -4, -4),
                (4, 4, 4),
            ),
            (
                "cone",
                Cone(4, 10),
                lambda p: polygon_field(
                    np.stack((points_xy(p), p[:, 2]), axis=1),
                    ((-1, -5), (4, -5), (0, 5), (-1, 5)),
                ),
                (-5, -5, -6),
                (5, 5, 6),
            ),
            (
                "frustum",
                Cone(4, 10, top=0.5),
                lambda p: polygon_field(
                    np.stack((points_xy(p), p[:, 2]), axis=1),
                    ((-1, -5), (4, -5), (2, 5), (-1, 5)),
                ),
                (-5, -5, -6),
                (5, 5, 6),
            ),
            (
                "torus on z",
                Torus(3, 1),
                lambda p: np.hypot(points_xy(p) - 3.0, p[:, 2]) - 1.0,
                (-5, -5, -2),
                (5, 5, 2),
            ),
            (
                "capsule",
                Capsule(1, 6),
                lambda p: np.hypot(points_xy(p), np.maximum(np.abs(p[:, 2]) - 2.0, 0.0))
                - 1.0,
                (-2, -2, -4),
                (2, 2, 4),
            ),
            (
                "hexagonal prism",
                Prism(2, 2),
                lambda p: extruded(
                    polygon_field(p[:, :2], regular_corners(2.0, 6)), p[:, 2], 1.0
                ),
                (-3, -3, -2),
                (3, 3, 2),
            ),
            (
                "octagonal prism",
                Prism(2, 2, sides=8),
                lambda p: extruded(
                    polygon_field(p[:, :2], regular_corners(2.0, 8)), p[:, 2], 1.0
                ),
                (-3, -3, -2),
                (3, 3, 2),
            ),
            (
                "triangular prism",
                Prism(2, 2, sides=3),
                lambda p: extruded(
                    polygon_field(p[:, :2], regular_corners(2.0, 3)), p[:, 2], 1.0
                ),
                (-3, -3, -2),
                (3, 3, 2),
            ),
            (
                "trapezoid",
                Trapezoid(4, 2, 2),
                lambda p: np.maximum(
                    np.abs(p[:, 2]) - 1.0,
                    np.maximum(
                        # Half-widths fall linearly from 2 and 1 to 1 and 0.5.
                        np.abs(p[:, 0]) - (2.0 - 0.5 * (p[:, 2] + 1.0)),
                        np.abs(p[:, 1]) - (1.0 - 0.25 * (p[:, 2] + 1.0)),
                    ),
                ),
                (-3, -2, -2),
                (3, 2, 2),
            ),
            (
                "oblong",
                Oblong(10, 4, 2),
                lambda p: extruded(
                    np.hypot(np.maximum(np.abs(p[:, 0]) - 3.0, 0.0), p[:, 1]) - 2.0,
                    p[:, 2],
                    1.0,
                ),
                (-6, -3, -2),
                (6, 3, 2),
            ),
            (
                "ellipsoid",
                Ellipsoid(4, 2, 1),
                lambda p: np.linalg.norm(p / (2.0, 1.0, 0.5), axis=1) - 1.0,
                (-3, -2, -1),
                (3, 2, 1),
            ),
            (
                "polygon",
                Polygon(((0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)), 1),
                lambda p: extruded(
                    polygon_field(
                        p[:, :2], ((0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3))
                    ),
                    p[:, 2],
                    0.5,
                ),
                (-1, -1, -1),
                (5, 4, 1),
            ),
            (
                "lathe",
                Lathe(((25, 0), (60, 0), (60, 12), (35, 12), (35, 40), (25, 40))),
                lambda p: polygon_field(
                    np.stack((points_xy(p), p[:, 2]), axis=1),
                    ((25, 0), (60, 0), (60, 12), (35, 12), (35, 40), (25, 40)),
                ),
                (-70, -70, -5),
                (70, 70, 45),
            ),
            (
                "lathe on its axis",
                Lathe(((0, 0), (5, 0), (5, 10), (0, 10))),
                lambda p: extruded(points_xy(p) - 5.0, p[:, 2] - 5.0, 5.0),
                (-6, -6, -1),
                (6, 6, 11),
            ),
            (
                "tube",
                Tube(((0, 0, 0), (10, 0, 0), (10, 10, 0)), 1),
                lambda p: segments_field(p, ((0, 0, 0), (10, 0, 0), (10, 10, 0)), 1.0),
                (-2, -2, -2),
                (12, 12, 2),
            ),
            (
                "closed tube",
                Tube(((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)), 1, closed=True),
                lambda p: segments_field(
                    p, ((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 0)), 1.0
                ),
                (-2, -2, -2),
                (12, 12, 2),
            ),
        )
        for name, shape, oracle, low, high in cases:
            with self.subTest(name):
                # A Tube blends its own runs into each other inside a corner.
                margin = 0.15 if "tube" in name else 0.02
                self.assertSameMaterial(shape, oracle, low, high, margin=margin)

    def test_a_smooth_tube_is_a_curve_through_its_points(self):
        points = ((0, 0, 0), (10, 0, 0), (10, 10, 0))
        smooth = Tube(points, 1, smooth=True)
        for point in points:
            self.assertLess(smooth.evaluate(point), 0.0)
        # The curve swings out past the corner; the straight runs stay within their radius.
        self.assertLess(smooth.compile().bounds[0][1], -2.0)
        self.assertGreater(Tube(points, 1).compile().bounds[0][1], -1.1)

    def test_a_spring_and_a_screw_hold_their_sizes(self):
        spring = Spring(2, 1, 4, 0.2)
        minimum, maximum = spring.compile().bounds
        self.assertAlmostEqual(maximum[0], 2.21, delta=0.02)
        self.assertAlmostEqual(maximum[2], 2.21, delta=0.02)
        self.assertLess(minimum[2], -2.19)
        self.assertLess(spring.evaluate((2.0, 0.0, 0.0)), 0.0)
        self.assertGreater(spring.evaluate((0.0, 0.0, 0.0)), 1.5)
        screw = Screw(1, 0.2, 0.5, 4)
        self.assertLess(screw.evaluate((0.0, 0.0, 0.0)), -0.9)
        self.assertLess(screw.evaluate((0.95, 0.0, 0.0)), 0.0)
        self.assertGreater(screw.evaluate((1.3, 0.0, 0.0)), 0.0)
        self.assertGreater(screw.evaluate((0.0, 0.0, 2.1)), 0.0)
        sharp, beveled = (
            Screw(1, 0.2, 0.5, 4).evaluate((1.05, 0, 1.97)),
            Screw(1, 0.2, 0.5, 4, bevel=0.5).evaluate((1.05, 0, 1.97)),
        )
        self.assertGreater(beveled, sharp)

    def test_rounding_and_profiles_change_the_edges_and_keep_the_faces(self):
        sharp = Box(2, 2, 2)
        round_edges = Box(2, 2, 2, rounding=0.5)
        corner_of_edge = (0.95, 0.95, 0.0)
        self.assertLess(sharp.evaluate(corner_of_edge), 0.0)
        self.assertGreater(round_edges.evaluate(corner_of_edge), 0.0)
        self.assertAlmostEqual(round_edges.evaluate((0.5, 0, 0)), -0.5, places=6)
        # Off the diagonal a chamfer's flat cut leaves a different field from an arc.
        off_diagonal = (0.97, 0.7, 0.0)
        chamfer = Box(2, 2, 2, rounding=0.5, profile="CHAMFER")
        self.assertNotAlmostEqual(
            round_edges.evaluate(off_diagonal), chamfer.evaluate(off_diagonal), places=4
        )
        self.assertBitIdentical(chamfer, Box(2, 2, 2, rounding=0.5, profile=1))
        for name in ("ROUND", "CHAMFER", "SHARP", "SOFT", "TIGHT", "STEP"):
            with self.subTest(name):
                shape = Box(2, 2, 2, rounding=0.25, profile=name)
                self.assertLess(shape.evaluate((0.5, 0, 0)), -0.4)
                self.assertGreater(shape.evaluate((1.5, 0, 0)), 0.4)
        # Each of these cuts a corner: the point is inside the sharp shape, outside the cut one.
        square = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        for name, sharp, cut, point in (
            ("prism bevel", Prism(2, 2), Prism(2, 2, bevel=0.5), (0.0, 1.9, 0.0)),
            ("prism caps", Prism(2, 2), Prism(2, 2, rounding=0.2), (1.7, 0.0, 0.97)),
            (
                "polygon caps",
                Polygon(square, 2),
                Polygon(square, 2, rounding=0.2),
                (0.97, 0.0, 0.97),
            ),
            (
                "polygon fillets",
                Polygon(square, 2),
                Polygon(square, 2, radii=0.5),
                (0.95, 0.95, 0.0),
            ),
            (
                "lathe fillets",
                Lathe(((1, 0), (2, 0), (2, 1), (1, 1))),
                Lathe(((1, 0), (2, 0), (2, 1), (1, 1)), radii=0.25),
                (1.97, 0.0, 0.97),
            ),
        ):
            with self.subTest(name):
                self.assertLess(sharp.evaluate(point), 0.0)
                self.assertGreater(cut.evaluate(point), 0.0)

    def test_the_kernel_refuses_with_a_code_when_a_shape_compiles(self):
        for name, shape, code in (
            ("zero box", Box(0, 1, 1), "INVALID_DIMENSIONS"),
            ("short capsule", Capsule(2, 1), "INVALID_DIMENSIONS"),
            ("wide cone top", Cone(1, 1, 2), "INVALID_DIMENSIONS"),
            (
                "hard blend",
                Box(1, 1, 1).union(Sphere(1), blend=0.1),
                "INVALID_PARAMETER",
            ),
            (
                "tapered turn",
                Rot(z=45) * Box(2, 2, 4).taper(0.5),
                "UNSUPPORTED_TRANSFORM",
            ),
        ):
            with self.subTest(name), self.assertRaises(ValueError) as caught:
                shape.compile()
            self.assertEqual(caught.exception.code, code)


class PlacementFieldTests(FieldCase):
    def test_a_move_is_the_lower_layers_translation_bit_for_bit(self):
        shape = Box(1, 2, 3) - Sphere(0.4)
        self.assertBitIdentical(Pos(1, 2, 3) * shape, shape.translated((1, 2, 3)))
        for point in ((1, 2, 3), (1.4, 2.4, 3.4)):
            self.assertAlmostEqual(
                (Pos(1, 2, 3) * shape).evaluate(point),
                shape.evaluate(np.subtract(point, (1, 2, 3))),
                places=6,
            )

    def test_turns_follow_their_degrees(self):
        points = lattice((-4, -4, -4), (4, 4, 4))
        for turn, expected in (
            (Rot(z=90), lambda p: box_field(p, (1.0, 0.5, 1.5))),
            (Rot(x=90), lambda p: box_field(p, (0.5, 1.5, 1.0))),
            (Rot(y=90), lambda p: box_field(p, (1.5, 1.0, 0.5))),
        ):
            np.testing.assert_allclose(
                (turn * Box(1, 2, 3)).evaluate(points),
                expected(points),
                atol=3e-6,
                rtol=0,
            )
        diamond = Rot(z=45) * Box(2, 2, 2)
        root = math.sqrt(2.0)
        self.assertLess(diamond.evaluate((root - 0.01, 0, 0)), 0.0)
        self.assertGreater(diamond.evaluate((root + 0.01, 0, 0)), 0.0)
        self.assertGreater(diamond.evaluate((0.9, 0.9, 0)), 0.0)

    def test_a_product_places_by_the_right_hand_first(self):
        points = lattice((-6, -6, -6), (6, 6, 6))
        moved_turned = Pos(2) * Rot(z=90) * Box(1, 2, 3)
        q = points - (2.0, 0.0, 0.0)
        np.testing.assert_allclose(
            moved_turned.evaluate(points),
            box_field(q, (1.0, 0.5, 1.5)),
            atol=3e-6,
            rtol=0,
        )
        turned_moved = Rot(z=90) * Pos(2) * Box(1, 2, 3)
        q = points - (0.0, 2.0, 0.0)
        np.testing.assert_allclose(
            turned_moved.evaluate(points),
            box_field(q, (1.0, 0.5, 1.5)),
            atol=3e-6,
            rtol=0,
        )

    def test_a_grid_is_the_same_field_as_the_same_copies_as_a_union(self):
        points = lattice((-45, -35, -12), (45, 35, 12), 25)
        plate = Box(80, 60, 10)
        for child in (Cylinder(4, 20), Box(10, 10, 4) - Sphere(3)):
            grid = GridLocations(60, 40, 2, 2) * child
            union = None
            for x in (-30.0, 30.0):
                for y in (-20.0, 20.0):
                    copy = child.translated((x, y, 0.0))
                    union = copy if union is None else union.union(copy)
            for first, second in (
                (plate - grid, plate.difference(union)),
                (plate + grid, plate.union(union)),
            ):
                # A copy's frame rounds differently through an array, in the last bits.
                np.testing.assert_allclose(
                    first.evaluate(points), second.evaluate(points), atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    first.compile().bounds, second.compile().bounds, atol=1e-5, rtol=0
                )

    def test_a_grid_is_centred_and_its_odd_counts_hold_a_copy_at_the_origin(self):
        grid = GridLocations(10, 5, 3, 1) * Sphere(1)
        for x, y, inside in (
            (-10, 0, True),
            (0, 0, True),
            (10, 0, True),
            (5, 0, False),
            (0, 5, False),
            (20, 0, False),
        ):
            with self.subTest(x=x, y=y):
                self.assertEqual(grid.evaluate((x, y, 0)) < 0.0, inside)

    def test_a_grid_moves_and_turns_as_one(self):
        grid = Pos(z=7) * Rot(z=90) * GridLocations(10, 4, 2, 1) * Sphere(1)
        self.assertLess(grid.evaluate((0, 5, 7)), 0.0)
        self.assertLess(grid.evaluate((0, -5, 7)), 0.0)
        self.assertGreater(grid.evaluate((5, 0, 7)), 0.0)
        self.assertGreater(grid.evaluate((0, 5, 0)), 0.0)
        modified = (GridLocations(10, 1, 2, 1) * Box(4, 4, 4)).solidify(0.5)
        self.assertLess(modified.evaluate((5 + 1.75, 0, 0)), 0.0)
        self.assertGreater(modified.evaluate((5, 0, 0)), 0.0)

    def test_a_large_grid_fits_where_the_same_copies_as_a_union_could_not(self):
        holes = GridLocations(3, 3, 30, 30) * Cylinder(1, 4)
        plate = Box(100, 100, 2) - holes
        self.assertLess(plate.evaluate((0, 0, 0)), 0.0)
        self.assertGreater(plate.evaluate((1.5, 1.5, 0)), 0.0)
        with self.assertRaises(ValueError) as caught:
            (GridLocations(3, 3, 64, 64) * Cylinder(1, 4)).compile()
        self.assertEqual(caught.exception.code, "CAPACITY")

    def test_copies_stop_at_the_kernels_budget_with_a_code(self):
        self.assertLess((PolarLocations(50, 255) * Sphere(1)).evaluate((50, 0, 0)), 0.0)
        with self.assertRaises(ValueError) as caught:
            (PolarLocations(50, 257) * Sphere(1)).compile()
        self.assertEqual(caught.exception.code, "CAPACITY")

    def test_a_circle_of_copies_turns_with_the_circle_unless_told_not_to(self):
        # A bar along its own X: turned copies point outward, fixed copies stay on X.
        bar = Box(2, 0.4, 0.4)
        turned = PolarLocations(5, 4) * bar
        fixed = PolarLocations(5, 4, rotate=False) * bar
        for shape, point, inside in (
            (turned, (5.9, 0, 0), True),
            (turned, (0, 5.9, 0), True),
            (turned, (0.9, 5, 0), False),
            (fixed, (5.9, 0, 0), True),
            (fixed, (0, 5.9, 0), False),
            (fixed, (0.9, 5, 0), True),
        ):
            with self.subTest(point=point, turned=shape is turned):
                self.assertEqual(shape.evaluate(point) < 0.0, inside)
        started = PolarLocations(5, 2, start=90) * Sphere(1)
        self.assertLess(started.evaluate((0, 5, 0)), 0.0)
        self.assertLess(started.evaluate((0, -5, 0)), 0.0)
        self.assertGreater(started.evaluate((5, 0, 0)), 0.0)
        odd = PolarLocations(5, 3) * Sphere(0.5)
        for index in range(3):
            angle = math.tau * index / 3
            self.assertLess(
                odd.evaluate((5 * math.cos(angle), 5 * math.sin(angle), 0)), 0.0
            )

    def test_the_readme_flange_has_its_eight_holes(self):
        flange = Lathe(((25, 0), (60, 0), (60, 12), (35, 12), (35, 40), (25, 40)))
        flange -= PolarLocations(47.5, 8) * Cylinder(5, 30)
        for index in range(8):
            angle = math.tau * index / 8
            middle = (47.5 * math.cos(angle), 47.5 * math.sin(angle), 6.0)
            self.assertAlmostEqual(flange.evaluate(middle), 5.0, places=5)
        between = math.tau / 16
        self.assertLess(
            flange.evaluate((47.5 * math.cos(between), 47.5 * math.sin(between), 6.0)),
            0.0,
        )

    def test_locations_take_plane_and_space_points(self):
        copies = Locations((0, 0), (5, 0, 1)) * Sphere(1)
        self.assertLess(copies.evaluate((0, 0, 0)), 0.0)
        self.assertLess(copies.evaluate((5, 0, 1)), 0.0)
        self.assertGreater(
            copies.evaluate((5, 0, 0)) + copies.evaluate((2.5, 0, 0)), 0.0
        )
        self.assertBitIdentical(
            Locations((0, 0), (5, 0, 1)) * Sphere(1),
            Sphere(1).translated((0, 0, 0)).union(Sphere(1).translated((5, 0, 1))),
        )


class ModifierFieldTests(FieldCase):
    def test_plain_spellings_are_bit_identical_to_the_lower_layer(self):
        box = modeling.box((4.0, 2.0, 6.0))
        front = Box(4.0, 2.0, 6.0)
        frame = Pos(z=1) * Rot(x=30)
        for front_shape, lower in (
            (front.solidify(0.2), box.solidify(0.2)),
            (front.mirror("X"), box.mirror((True, False, False))),
            (front.twist(0.3), box.twist(0.3, axis="Z")),
            (front.bend(0.1, "Z"), box.bend(0.1, axis="Z")),
            (front.taper(0.5), box.taper(0.5, axis="Z")),
            (front.bisect(), box.modifier("BISECT")),
            (front.bisect(frame), box.bisect(frame=frame.matrix)),
            (front.revolve(3), box.revolve(3, axis="Z")),
            (
                front.infill(1, 0.1),
                box.infill(cell_size=(1, 1, 1), wall=0.1),
            ),
            (front.array(3, (5, 0, 0)), box.array(3, (5, 0, 0))),
        ):
            with self.subTest(modifier=front_shape.description()["nodes"][-1]["op"]):
                self.assertBitIdentical(front_shape, lower)

    def test_mirror_reflects_across_each_named_plane(self):
        corner = Pos(2, 2) * Box(1, 1, 1)
        pair = corner.mirror("X")
        self.assertLess(pair.evaluate((2, 2, 0)), 0.0)
        self.assertLess(pair.evaluate((-2, 2, 0)), 0.0)
        self.assertGreater(pair.evaluate((2, -2, 0)), 0.0)
        four = corner.mirror("XY")
        for point in ((2, 2, 0), (-2, 2, 0), (2, -2, 0), (-2, -2, 0)):
            self.assertLess(four.evaluate(point), 0.0)

    def test_bisect_keeps_what_lies_below_its_frame(self):
        ball = Sphere(1)
        self.assertGreater(ball.bisect().evaluate((0, 0, 0.5)), 0.0)
        self.assertLess(ball.bisect().evaluate((0, 0, -0.5)), 0.0)
        raised = ball.bisect(Pos(z=0.5))
        self.assertGreater(raised.evaluate((0, 0, 0.75)), 0.0)
        self.assertLess(raised.evaluate((0, 0, 0.25)), 0.0)
        over = ball.bisect(Rot(x=180))
        self.assertLess(over.evaluate((0, 0, 0.5)), 0.0)
        self.assertGreater(over.evaluate((0, 0, -0.5)), 0.0)

    def test_order_decides_what_a_modifier_covers(self):
        block, hole = Box(4, 4, 2), Sphere(0.6)
        self.assertGreater((block.solidify(0.25) - hole).evaluate((0.7, 0, 0)), 0.5)
        self.assertLess((block - hole).solidify(0.25).evaluate((0.7, 0, 0)), 0.0)

    def test_the_documented_modifier_arguments_mean_what_the_document_says(self):
        twisted = Box(4, 1, 10).twist(math.pi / 10)
        # At the top, 5 units up, the bar has turned a quarter turn around Z.
        self.assertLess(twisted.evaluate((0.0, 1.9, 4.9)), 0.0)
        self.assertGreater(twisted.evaluate((1.9, 0.0, 4.9)), 0.0)
        self.assertLess(twisted.evaluate((1.9, 0.0, 0.0)), 0.0)
        wedge = Box(4, 1, 10).taper(0.5)
        self.assertLess(wedge.evaluate((1.9, 0.0, -4.9)), 0.0)
        self.assertGreater(wedge.evaluate((1.9, 0.0, 4.9)), 0.0)
        ring = Box(1, 1, 1).revolve(2)
        for point in ((2, 0, 0), (0, 2, 0), (-2, 0, 0)):
            self.assertAlmostEqual(ring.evaluate(point), -0.5, places=5)
        self.assertGreater(ring.evaluate((0, 0, 0)), 1.0)
        row = Sphere(1).array(3, (3, 0, 0))
        for x, inside in ((0, True), (3, True), (6, True), (9, False), (-3, False)):
            self.assertEqual(row.evaluate((x, 0, 0)) < 0.0, inside)
        wall = Box(4, 4, 4).solidify(0.5)
        for x, inside in ((1.75, True), (1.0, False), (0.0, False), (2.25, False)):
            self.assertEqual(wall.evaluate((x, 0, 0)) < 0.0, inside)
        # A curl along Z leaves the straight axis behind as it turns.
        curled = Box(1, 1, 8).bend(0.2)
        self.assertLess(curled.evaluate((0, 0, 0)), 0.0)
        self.assertGreater(curled.evaluate((0, 0, 3.9)), 0.0)
        self.assertLess(Box(1, 1, 8).evaluate((0, 0, 3.9)), 0.0)
        apart = Pos(0.6) * Sphere(0.5)
        self.assertLess(
            apart.mirror("X", blend=0.5).evaluate((0, 0, 0)),
            apart.mirror("X").evaluate((0, 0, 0)),
        )
        for pattern in ("GYROID", "DIAMOND", "SCHWARZ_P"):
            lattice_shape = Box(4, 4, 4).infill(1, 0.1, pattern=pattern)
            self.assertGreater(lattice_shape.evaluate((3, 0, 0)), 0.0)
        for profile in ("ROUND", "CHAMFER"):
            joined = Sphere(1).smooth_union(Pos(1.5) * Sphere(1), 0.5, profile=profile)
            self.assertLess(
                joined.evaluate((0.75, 0.75, 0)),
                Sphere(1).union(Pos(1.5) * Sphere(1)).evaluate((0.75, 0.75, 0)),
            )


class EvaluateTests(FieldCase):
    part = Box(4, 4, 2) - Cylinder(0.5, 4)

    def test_one_point_gives_one_float_and_many_give_an_array(self):
        for point in ((0, 0, 0), [0, 0, 0], np.zeros(3)):
            value = self.part.evaluate(point)
            self.assertIs(type(value), float)
            self.assertAlmostEqual(value, 0.5, places=6)
        values = self.part.evaluate([(0, 0, 0), (1.5, 0, 0), (3, 0, 0)])
        self.assertEqual(values.shape, (3,))
        np.testing.assert_allclose(values, (0.5, -0.5, 1.0), atol=1e-6, rtol=0)
        self.assertEqual(self.part.evaluate(np.empty((0, 3))).shape, (0,))

    def test_any_memory_layout_of_the_same_points_gives_the_same_values(self):
        points = lattice((-3, -3, -3), (3, 3, 3), 5)
        expected = self.part.evaluate(points).tobytes()
        self.assertEqual(self.part.evaluate(points.tolist()).tobytes(), expected)
        self.assertEqual(
            self.part.evaluate(np.asfortranarray(points)).tobytes(), expected
        )
        strided = np.zeros((len(points) * 2, 3))
        strided[::2] = points
        self.assertEqual(self.part.evaluate(strided[::2]).tobytes(), expected)
        narrow = points.astype(np.float32)
        self.assertEqual(
            self.part.evaluate(narrow).tobytes(),
            self.part.evaluate(narrow.astype(np.float64)).tobytes(),
        )

    def test_wrong_shapes_of_points_are_refused(self):
        for points in ((0, 0), (0, 0, 0, 0), [], np.zeros((2, 4)), np.zeros((1, 1, 3))):
            with self.subTest(points=points), self.assertRaises(ValueError):
                self.part.evaluate(points)

    def test_holding_the_compiled_shape_gives_the_same_field_and_the_bounds(self):
        field = self.part.compile()
        points = lattice((-3, -3, -3), (3, 3, 3), 7)
        self.assertEqual(
            field.evaluate(points).tobytes(), self.part.evaluate(points).tobytes()
        )
        minimum, maximum = field.bounds
        np.testing.assert_allclose(minimum, (-2, -2, -1), atol=0.02, rtol=0)
        np.testing.assert_allclose(maximum, (2, 2, 1), atol=0.02, rtol=0)


def read_stl(path):
    data = Path(path).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    assert len(data) == 84 + 50 * count, "the file's length must match its count"
    records = np.frombuffer(
        data,
        offset=84,
        count=count,
        dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")],
    )
    return records["normal"].astype(np.float64), records["corners"].astype(np.float64)


def read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        kind, *rest = line.split()
        if kind == "v":
            vertices.append([float(value) for value in rest])
        else:
            faces.append([int(value) - 1 for value in rest])
    return np.array(vertices), faces


def signed_volume(triangles):
    return float(
        np.einsum(
            "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
        ).sum()
        / 6.0
    )


def fan(vertices, faces):
    return np.array(
        [
            [vertices[face[0]], vertices[face[i]], vertices[face[i + 1]]]
            for face in faces
            for i in range(1, len(face) - 1)
        ]
    )


class WrittenMeshTests(unittest.TestCase):
    part = Box(4, 4, 2) - Cylinder(0.5, 4)
    volume = 4 * 4 * 2 - math.pi * 0.25 * 2

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def assertExpectedBounds(self, corners, cell):
        np.testing.assert_allclose(corners.min(axis=0), (-2, -2, -1), atol=cell, rtol=0)
        np.testing.assert_allclose(corners.max(axis=0), (2, 2, 1), atol=cell, rtol=0)

    def test_a_written_stl_loads_with_the_bounds_volume_and_normals_of_the_shape(self):
        path = self.folder / "part.stl"
        self.part.export(path)
        normals, triangles = read_stl(path)
        self.assertGreater(len(triangles), 1000)
        self.assertExpectedBounds(triangles.reshape(-1, 3), 0.01)
        self.assertAlmostEqual(
            signed_volume(triangles), self.volume, delta=self.volume * 0.02
        )
        # Each stored normal is its triangle's own, and leads out of the material.
        areas = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        lengths = np.linalg.norm(areas, axis=1)
        solid = lengths > 1e-6
        np.testing.assert_allclose(
            normals[solid], areas[solid] / lengths[solid, None], atol=1e-3, rtol=0
        )
        field = self.part.compile()
        centres = triangles[solid].mean(axis=1)
        outward = field.evaluate(centres + 1e-2 * normals[solid])
        inward = field.evaluate(centres - 1e-2 * normals[solid])
        self.assertGreater(float(np.mean(outward > inward)), 0.999)

    def test_a_written_obj_is_closed_and_holds_the_same_surface_as_the_stl(self):
        stl, obj = self.folder / "part.stl", self.folder / "part.obj"
        self.part.export(stl, resolution=48)
        self.part.export(obj, resolution=48)
        vertices, faces = read_obj(obj)
        _normals, triangles = read_stl(stl)
        self.assertEqual({len(face) for face in faces}, {3})
        self.assertEqual(len(faces), len(triangles))
        self.assertExpectedBounds(vertices, 0.01)
        # OBJ's nine significant digits round-trip the STL's single precision.
        self.assertEqual(
            np.float32(fan(vertices, faces)).tobytes(), np.float32(triangles).tobytes()
        )
        # Every directed edge meets its reverse exactly once: a closed oriented surface.
        directed = {}
        for face in faces:
            for a, b in zip(face, face[1:] + face[:1]):
                directed[(a, b)] = directed.get((a, b), 0) + 1
        self.assertEqual(set(directed.values()), {1})
        self.assertTrue(all((b, a) in directed for a, b in directed))

    def test_the_resolution_and_method_reach_the_mesher(self):
        coarse, fine = self.folder / "coarse.stl", self.folder / "fine.stl"
        self.part.export(coarse, resolution=16)
        self.part.export(fine, resolution=64)
        self.assertGreater(fine.stat().st_size, coarse.stat().st_size * 4)
        for method in ("DUAL_CONTOURING", "ADAPTIVE_DUAL_CONTOURING"):
            with self.subTest(method):
                obj = self.folder / f"{method}.obj"
                stl = self.folder / f"{method}.stl"
                self.part.export(obj, resolution=24, method=method)
                self.part.export(stl, resolution=24, method=method)
                vertices, faces = read_obj(obj)
                self.assertIn(4, {len(face) for face in faces})
                _normals, triangles = read_stl(stl)
                self.assertEqual(len(triangles), sum(len(face) - 2 for face in faces))
                self.assertAlmostEqual(
                    signed_volume(triangles), self.volume, delta=self.volume * 0.03
                )
        with self.assertRaisesRegex(ValueError, "unknown Eas3l meshing method"):
            self.part.export(self.folder / "bad.stl", method="SNAKES")
        self.assertFalse((self.folder / "bad.stl").exists())

    def test_a_mesh_can_be_written_from_the_compiled_shape(self):
        mesh = self.part.compile().mesh(resolution=20)
        path = self.folder / "direct.stl"
        mesh.write(path)
        _normals, triangles = read_stl(path)
        self.assertEqual(len(triangles), len(mesh.face_sizes))

    def test_a_shape_with_no_surface_refuses_and_writes_nothing(self):
        for name, shape in (
            ("cut away", Box(1, 1, 1) - Box(2, 2, 2)),
            ("apart", Box(1, 1, 1) & (Pos(5) * Box(1, 1, 1))),
        ):
            for suffix in (".stl", ".obj"):
                path = self.folder / (name + suffix)
                with (
                    self.subTest(path.name),
                    self.assertRaisesRegex(ValueError, "no surface"),
                ):
                    shape.export(path)
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
