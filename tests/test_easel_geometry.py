"""Headless analytic Eas3l geometry; no solver, arrangement or Blender claim."""

from __future__ import annotations

import math
import unittest

from eas3l_native.sketch import (
    Arc2,
    Circle2,
    Ray2,
    RectDomain,
    RigidPlaneFrame,
    Segment2,
)


class VectorAssertions(unittest.TestCase):
    def assertVectorAlmostEqual(self, first, second, places=9):
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second, strict=True):
            self.assertAlmostEqual(a, b, places=places)


class FrameTests(VectorAssertions):
    def test_rotated_frame_round_trips_and_retains_depth(self):
        s = math.sqrt(0.5)
        frame = RigidPlaneFrame((10, 20, 30), (s, s, 0), (0, 0, 1))
        self.assertVectorAlmostEqual(frame.normal, (s, -s, 0))
        world = frame.to_world((3, 4), 5)
        self.assertVectorAlmostEqual(frame.to_local(world), (3, 4, 5))

    def test_rays_are_forward_and_direction_scale_independent(self):
        frame = RigidPlaneFrame()
        self.assertVectorAlmostEqual(frame.ray_hit((3, 4, 2), (0, 0, -0.00001)), (3, 4))
        self.assertIsNone(frame.ray_hit((3, 4, 2), (0, 0, 1)))
        self.assertIsNone(frame.ray_hit((3, 4, 2), (1, 0, 1e-12)))
        self.assertIsNone(frame.ray_hit((3, 4, 2), (1, 0, 0)))
        self.assertEqual(frame.ray_hit((3, 4, 0), (0, 0, -1)), (3, 4))

    def test_invalid_frames_queries_and_mutable_input(self):
        origin = [1, 2, 3]
        frame = RigidPlaneFrame(origin)
        origin[0] = 99
        self.assertEqual(frame.origin, (1, 2, 3))
        for axes in (
            ((2, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (1, 0, 0)),
            ((0, 0, 0), (0, 1, 0)),
        ):
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                RigidPlaneFrame((0, 0, 0), *axes)
        with self.assertRaises(ValueError):
            RigidPlaneFrame((math.nan, 0, 0))
        with self.assertRaises(ValueError):
            frame.ray_hit((0, 0, 1), (0, 0, 0))
        with self.assertRaises(ValueError):
            frame.to_world((0, math.inf))


class DomainAndSpanTests(VectorAssertions):
    def test_domain_boundary_and_external_circle_center(self):
        domain = RectDomain((-50, 0), (50, 60))
        self.assertTrue(domain.contains((-50, 0)))
        self.assertFalse(domain.contains((0, -11)))
        circle = Circle2((0, -11), 29)
        self.assertAlmostEqual(circle.distance((0, 18)), 0)
        self.assertAlmostEqual(domain.diagonal, math.hypot(100, 60))

    def test_segment_distance_distinguishes_span_from_support(self):
        segment = Segment2((0, 0), (3, 0))
        self.assertEqual(segment.closest_point((5, 2)), (3, 0))
        self.assertEqual(segment.closest_point((5, 2), support=True), (5, 0))
        self.assertAlmostEqual(segment.distance((5, 2)), math.sqrt(8))
        self.assertEqual(segment.distance((5, 2), support=True), 2)
        self.assertEqual(segment.point_at(0.5), (1.5, 0))
        self.assertEqual(segment.direction, (1, 0))
        self.assertVectorAlmostEqual(
            Ray2((0, 0), (1e-320, 1e-320)).direction, (math.sqrt(0.5), math.sqrt(0.5))
        )

    def test_invalid_domain_and_primitives(self):
        factories = (
            lambda: RectDomain((0, 0), (0, 1)),
            lambda: RectDomain((1, 0), (0, 1)),
            lambda: Segment2((0, 0), (0, 0)),
            lambda: Circle2((0, 0), 0),
            lambda: Circle2((0, 0), -1),
            lambda: Circle2((0, 0), math.inf),
            lambda: Segment2((math.nan, 0), (1, 0)),
            lambda: Segment2((0, 0), (1, 0)).point_at(2),
        )
        for factory in factories:
            with self.subTest(factory=factory), self.assertRaises(ValueError):
                factory()


class ArcTests(VectorAssertions):
    def test_numeric_sagitta_fixture(self):
        arc = Arc2.from_sagitta((-20, 10), (20, 10), 8)
        self.assertEqual(arc.center, (0, -11))
        self.assertEqual(arc.radius, 29)
        self.assertTrue(arc.clockwise)
        self.assertVectorAlmostEqual(arc.point_at(0.5), (0, 18))
        self.assertAlmostEqual(math.degrees(arc.sweep), -87.2056379454, places=8)
        self.assertEqual(arc.point_at(0), arc.start)
        self.assertEqual(arc.point_at(1), arc.end)

    def test_supplied_areas_are_hand_specified_analytic_geometry(self):
        # This proves the fixture's math, not automatic cell discovery/rebinding.
        a, b, c = (0, 35), (-20, 10), (20, 10)
        def bottom_crossing(p, q):
            # Where the line through p and q meets the domain's bottom edge, y = 0.
            return (p[0] - p[1] * (q[0] - p[0]) / (q[1] - p[1]), 0)

        left = bottom_crossing(b, a)
        right = bottom_crossing(a, c)
        self.assertVectorAlmostEqual(left, (-28, 0))
        self.assertVectorAlmostEqual(right, (28, 0))
        self.assertAlmostEqual((right[0] - left[0]) * a[1] / 2, 980)
        arc = Arc2.from_sagitta(b, c, 8)
        circular_segment_area = (
            arc.radius**2 * (abs(arc.sweep) - math.sin(abs(arc.sweep))) / 2
        )
        self.assertAlmostEqual(500 - circular_segment_area, 279.988273697, places=8)

    def test_negative_sagitta_and_semicircle_keep_branch(self):
        lower = Arc2.from_sagitta((-1, 0), (1, 0), -1)
        upper = Arc2.from_sagitta((-1, 0), (1, 0), 1)
        self.assertFalse(lower.clockwise)
        self.assertAlmostEqual(lower.sweep, math.pi)
        self.assertAlmostEqual(upper.sweep, -math.pi)
        self.assertVectorAlmostEqual(lower.point_at(0.5), (0, -1))
        self.assertVectorAlmostEqual(upper.point_at(0.5), (0, 1))

    def test_finite_arc_distance_uses_endpoints_outside_interval(self):
        arc = Arc2.from_sagitta((-20, 10), (20, 10), 8)
        self.assertEqual(arc.distance(arc.center), 29)
        self.assertAlmostEqual(arc.distance((0, 20)), 2)
        point = (0, -40)  # On support circle, outside the authored arc.
        self.assertAlmostEqual(Circle2(arc.center, arc.radius).distance(point), 0)
        self.assertAlmostEqual(arc.distance(point), math.hypot(20, 50))
        self.assertFalse(arc.contains_point(point))
        self.assertTrue(arc.contains_point(arc.start))
        self.assertTrue(arc.contains_point(arc.point_at(0.5)))

    def test_wraparound_and_outward_tangent_extensions(self):
        s = math.sqrt(0.5)
        arc = Arc2((s, -s), (s, s), (0, 0), False)
        self.assertTrue(arc.contains_angle(0))
        self.assertFalse(arc.contains_angle(math.pi))
        start, end = arc.tangent_extensions()
        self.assertVectorAlmostEqual(start.direction, (-s, -s))
        self.assertVectorAlmostEqual(end.direction, (-s, s))
        self.assertEqual(start.origin, arc.start)
        self.assertEqual(end.origin, arc.end)
        with self.assertRaises(ValueError):
            start.point_at(-1)

    def test_invalid_arcs_and_sagitta(self):
        factories = (
            lambda: Arc2((1, 0), (1, 0), (0, 0), False),
            lambda: Arc2((1, 0), (0, 2), (0, 0), False),
            lambda: Arc2((1, 0), (0, 1), (0, 0), True),
            lambda: Arc2((1, 0), (0, 1), (0, 0), "clockwise"),
            lambda: Arc2.from_sagitta((-1, 0), (1, 0), 0),
            lambda: Arc2.from_sagitta((-1, 0), (1, 0), 1.01),
            lambda: Arc2.from_sagitta((-1, 0), (1, 0), math.nan),
        )
        for factory in factories:
            with self.subTest(factory=factory), self.assertRaises(ValueError):
                factory()

    def test_translation_and_uniform_scale_preserve_arc_queries(self):
        for scale in (1e-3, 1.0, 1e6):
            with self.subTest(scale=scale):
                translate = (123.0 * scale, -456.0 * scale)

                def point(p):
                    return (translate[0] + p[0] * scale, translate[1] + p[1] * scale)

                arc = Arc2.from_sagitta(point((-20, 10)), point((20, 10)), 8 * scale)
                self.assertAlmostEqual(arc.radius / scale, 29)
                self.assertAlmostEqual(
                    arc.distance(point((0, 20))) / scale, 2, places=7
                )
                self.assertVectorAlmostEqual(
                    tuple(
                        (v - shift) / scale
                        for v, shift in zip(arc.point_at(0.5), translate, strict=True)
                    ),
                    (0, 18),
                    places=7,
                )


if __name__ == "__main__":
    unittest.main()
