"""Replay native drawing and analytic source queries without a host UI or GPU."""

from __future__ import annotations

import copy
import math
import unittest

from eas3l_native.sketch import (
    DRAWING_KINDS,
    DRAWING_METHODS,
    POLYGON_SIDES,
    SKETCH_AXES,
    SKETCH_ORIGIN,
    ArcEntity,
    CircleEntity,
    DrawingIntent,
    DrawingPoint,
    DrawingSession,
    InteractionError,
    LineEntity,
    OrderedSelection,
    Point,
    Projection,
    RectDomain,
    RigidPlaneFrame,
    SelectionRef,
    SketchDocument,
    SnapCandidate,
    SnapSettings,
    apply_drawing,
    create_sketch,
    cycle_candidate,
    query_box_points,
    query_hits,
)
from eas3l_native.sketch import query_snaps as query_all_snaps


def query_snaps(*args, exclude_ids=(), **options):
    """What the drawn sources offer. These fixtures stand on the sketch's origin and along
    its axes, which are targets too and have tests of their own (`SketchDatumTests`)."""
    return query_all_snaps(
        *args, exclude_ids=(*exclude_ids, SKETCH_ORIGIN, SKETCH_AXES), **options
    )


def document(points=(), entities=(), **kwargs):
    return SketchDocument(
        "front",
        RigidPlaneFrame(),
        RectDomain((-50, -50), (50, 60)),
        tuple(points),
        tuple(entities),
        **kwargs,
    )


def fixture():
    return document(
        (Point("B", (-20, 10)), Point("A", (0, 35)), Point("C", (20, 10))),
        (LineEntity("L1", "B", "A"), LineEntity("L2", "A", "C")),
    )


identity = Projection.affine()


def settings(radius=8, *, grid=None):
    return SnapSettings(acquire_px=radius, release_px=max(12, radius), grid_step=grid)


class SnapQueryTests(unittest.TestCase):
    def test_existing_point_is_shared_and_constraints_are_only_suggestions(self):
        source = document(
            (Point("a", (0, 0)), Point("b", (20, 0))), (LineEntity("edge", "a", "b"),)
        )
        before = source.to_json()
        candidates = query_snaps(
            source, (-0.5, 0.5), identity, allowed_kinds=("POINT", "SEGMENT")
        )
        self.assertEqual(candidates[0].point_id, "a")
        self.assertTrue(candidates[0].shares_point)
        segment = next(c for c in candidates if c.kind == "SEGMENT")
        self.assertIsNone(segment.point_id)
        self.assertEqual(segment.relation, "point_on_segment")
        self.assertEqual(source.to_json(), before)

    def test_acquisition_release_hysteresis_and_revision_invalidation(self):
        # A point's own reach: acquired within 12 px, kept within 16.
        source = document((Point("a", (0, 0)), Point("b", (20, 0))))
        acquired = query_snaps(
            source, (1, 0), identity, allowed_kinds=("POINT",)
        )[0]
        candidates = query_snaps(
            source,
            (15, 0),
            identity,
            allowed_kinds=("POINT",),
            acquired=acquired,
        )
        self.assertEqual(candidates[0].point_id, "b")
        self.assertEqual(candidates[0].distance_px, 5)
        self.assertEqual([c.point_id for c in candidates], ["b", "a"])
        released = query_snaps(
            source,
            (17, 0),
            identity,
            allowed_kinds=("POINT",),
            acquired=acquired,
        )
        self.assertEqual([c.point_id for c in released], ["b"])
        changed = copy.replace(source, revision=1)
        changed_candidates = query_snaps(
            changed,
            (15, 0),
            identity,
            allowed_kinds=("POINT",),
            acquired=acquired,
        )
        self.assertEqual([c.point_id for c in changed_candidates], ["b"])

    def test_screen_pixel_threshold_is_independent_of_local_scale(self):
        source = document((Point("p", (0, 0)),))
        points = ("POINT",)
        fine = Projection.affine((100, 100))
        # 11 px and 13 px either side of a point's 12 px reach.
        self.assertEqual(len(query_snaps(source, (0.11, 0), fine, allowed_kinds=points)), 1)
        self.assertEqual(query_snaps(source, (0.13, 0), fine, allowed_kinds=points), ())
        self.assertEqual(len(query_snaps(source, (11, 0), identity, allowed_kinds=points)), 1)
        # The point's own level guide runs under the cursor, whatever the distance.
        [guide] = query_snaps(source, (0.13, 0), fine)
        self.assertEqual((guide.kind, guide.reference.subpart), ("GUIDE", "horizontal_guide"))

    def test_finite_span_support_and_extension_keep_different_domains(self):
        source = document(
            (Point("a", (0, 0)), Point("b", (3, 0))), (LineEntity("edge", "a", "b"),)
        )
        candidates = query_snaps(
            source,
            (8, 1),
            identity,
            settings=settings(20),
            allowed_kinds=("SEGMENT", "SUPPORT", "EXTENSION"),
        )
        span = next(c for c in candidates if c.kind == "SEGMENT")
        support = next(c for c in candidates if c.kind == "SUPPORT")
        extension = next(
            c for c in candidates if c.reference.subpart == "end_extension"
        )
        self.assertAlmostEqual(span.position[0], 3)
        self.assertAlmostEqual(support.position[0], 8, places=6)
        self.assertAlmostEqual(extension.position[0], 8, places=6)
        self.assertEqual(span.relation, "point_on_segment")
        self.assertEqual(support.relation, "point_on_support")
        self.assertTrue(all(c.point_id is None for c in candidates))

    def test_perspective_segment_closest_point_uses_screen_minimum(self):
        source = document(
            (Point("a", (0, 0)), Point("b", (10, 10))), (LineEntity("edge", "a", "b"),)
        )

        project = Projection(((100, 0, 0), (0, 100, 0), (1, 0, 10)))

        candidate = query_snaps(
            source,
            (2, 5),
            project,
            settings=settings(100),
            allowed_kinds=("SEGMENT",),
        )[0]
        # Screen endpoints lie on y=x. Project pointer (16 2/3,41 2/3)
        # orthogonally to (29 1/6,29 1/6), then invert x=100u/(10+u).
        expected = 70 / 17
        self.assertAlmostEqual(candidate.position[0], expected, places=6)
        self.assertAlmostEqual(candidate.position[1], expected, places=6)
        self.assertGreater(abs(candidate.position[0] - 3.5), 0.6)

    def test_circle_screen_query_stays_on_analytic_circle(self):
        source = document((Point("o", (4, 0)),), (CircleEntity("circle", "o", 2),))

        def analytic_project(p):
            return (100 * p[0] / (10 + p[0]), 100 * p[1] / (10 + p[0]))

        project = Projection(((100, 0, 0), (0, 100, 0), (1, 0, 10)))

        candidate = query_snaps(
            source,
            (4, 3),
            project,
            settings=settings(100),
            allowed_kinds=("CIRCLE",),
        )[0]
        self.assertAlmostEqual(math.dist(candidate.position, (4, 0)), 2, places=12)
        brute = min(
            math.dist(
                analytic_project(
                    (
                        4 + 2 * math.cos(i * math.tau / 10000),
                        2 * math.sin(i * math.tau / 10000),
                    )
                ),
                analytic_project((4, 3)),
            )
            for i in range(10000)
        )
        self.assertLessEqual(candidate.distance_px, brute + 1e-8)

    def test_intersection_promotes_new_point_with_two_references(self):
        source = document(
            (
                Point("a", (-5, 0)),
                Point("b", (5, 0)),
                Point("c", (0, -5)),
                Point("d", (0, 5)),
            ),
            (LineEntity("horizontal", "a", "b"), LineEntity("vertical", "c", "d")),
        )
        candidates = query_snaps(
            source, (0.2, 0.2), identity, allowed_kinds=("INTERSECTION",)
        )
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(candidate.position, (0, 0))
        self.assertEqual(
            {candidate.reference.id, candidate.secondary_reference.id},
            {"horizontal", "vertical"},
        )
        self.assertEqual(candidate.branch_hint, candidate.position)
        self.assertFalse(candidate.shares_point)
        self.assertEqual(candidate.relation, "intersection")

    def test_arc_span_does_not_snap_to_opposite_support_circle(self):
        source = document(
            (Point("b", (-20, 10)), Point("c", (20, 10)), Point("o", (0, -11))),
            (ArcEntity("cap", "b", "c", "o", True),),
        )
        self.assertEqual(
            query_snaps(source, (0, -40), identity, allowed_kinds=("ARC",)), ()
        )
        support = query_snaps(
            source, (0, -40), identity, allowed_kinds=("SUPPORT",)
        )[0]
        self.assertEqual(support.reference.subpart, "support_circle")
        self.assertAlmostEqual(support.distance_px, 0, places=6)

    def test_arc_tangent_extensions_are_forward_rays(self):
        source = document(
            (Point("a", (-1, 0)), Point("b", (1, 0)), Point("o", (0, 0))),
            (ArcEntity("cap", "a", "b", "o", True),),
        )
        candidates = query_snaps(
            source, (-1, -5), identity, allowed_kinds=("EXTENSION",)
        )
        extension = next(
            c for c in candidates if c.reference.subpart == "start_extension"
        )
        self.assertAlmostEqual(extension.position[0], -1)
        self.assertAlmostEqual(extension.position[1], -5, places=6)
        self.assertEqual(extension.relation, "point_on_extension")
        self.assertEqual(
            query_snaps(
                source, (-1, 20), identity, allowed_kinds=("EXTENSION",)
            ),
            (),
        )

    def test_tangent_solution_keeps_contact_and_branch_hint(self):
        source = document((Point("o", (0, 0)),), (CircleEntity("circle", "o", 2),))
        expected = (1, math.sqrt(3))
        candidate = query_snaps(
            source, expected, identity, anchor=(4, 0), allowed_kinds=("TANGENT",)
        )[0]
        self.assertAlmostEqual(candidate.position[0], expected[0])
        self.assertAlmostEqual(candidate.position[1], expected[1])
        radial = candidate.position
        tangent = (4 - radial[0], -radial[1])
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(radial, tangent, strict=True)), 0
        )
        self.assertEqual(candidate.relation, "tangent")

    def test_drawing_grid_and_guides_use_independent_axes(self):
        source = document(drawing_axis_angle=math.pi / 2)
        grid = query_snaps(
            source,
            (2.2, 3.8),
            identity,
            settings=settings(grid=2),
            allowed_kinds=("GRID",),
        )[0]
        self.assertAlmostEqual(grid.position[0], 2)
        self.assertAlmostEqual(grid.position[1], 4)
        guide = query_snaps(
            source, (4, 7), identity, anchor=(1, 2), allowed_kinds=("GUIDE",)
        )
        horizontal = next(c for c in guide if c.relation == "horizontal")
        self.assertAlmostEqual(horizontal.position[0], 1)
        self.assertAlmostEqual(horizontal.position[1], 7)

    def test_exclusion_filter_projection_rejection_and_deterministic_cycle(self):
        source = document((Point("a", (0, 0)), Point("b", (0, 0))))
        candidates = query_snaps(source, (0, 0), identity, allowed_kinds=("POINT",))
        self.assertEqual([c.point_id for c in candidates], ["a", "b"])
        self.assertEqual(cycle_candidate(candidates).point_id, "a")
        self.assertEqual(cycle_candidate(candidates, candidates[0]).point_id, "b")
        self.assertEqual(cycle_candidate(candidates, candidates[0], -1).point_id, "b")
        self.assertIsNone(cycle_candidate(()))
        self.assertEqual(
            [
                c.point_id
                for c in query_snaps(
                    source, (0, 0), identity, exclude_ids=("a",), allowed_kinds=("POINT",)
                )
            ],
            ["b"],
        )
        behind_camera = Projection(((1, 0, 0), (0, 1, 0), (0, 0, -1)))
        self.assertEqual(query_snaps(source, (0, 0), behind_camera), ())
        with self.assertRaises(InteractionError) as refused:
            query_snaps(source, (0, 0), lambda p: p)
        self.assertEqual(refused.exception.code, "INVALID_PROJECTION")
        self.assertEqual(query_snaps(source, (0, 0), identity, allowed_kinds=()), ())

    def test_invalid_settings_and_mutable_candidate_inputs(self):
        for args in ((0, 12), (10, 8), (True, 12), (math.inf, math.inf)):
            with self.assertRaises(InteractionError):
                SnapSettings(*args)
        with self.assertRaises(InteractionError):
            SnapSettings(grid_step=0)
        position = [1, 2]
        candidate = SnapCandidate(
            "POINT", position, SelectionRef("point", "p"), 0, "doc", 0
        )
        position[0] = 9
        self.assertEqual(candidate.position, (1, 2))
        with self.assertRaises(AttributeError):
            candidate.position = (0, 0)


class SketchDatumTests(unittest.TestCase):
    """The sketch's origin is a vertex to the snaps and its X and Y axes are lines."""

    def source(self):
        # A slanted line that crosses the X axis at (50, 0) and the Y axis nowhere near.
        return copy.replace(
            document(
                (Point("c", (30, -10)), Point("d", (110, 30))),
                (LineEntity("slant", "c", "d"),),
            ),
            domain=RectDomain((-200, -200), (200, 200)),
        )

    def test_the_origin_is_first_and_names_no_point(self):
        [first, *rest] = query_all_snaps(self.source(), (3, 2), identity)
        self.assertEqual((first.kind, first.position), ("POINT", (0.0, 0.0)))
        self.assertEqual(
            (first.reference.kind, first.reference.id, first.reference.subpart),
            ("datum", SKETCH_ORIGIN, ""),
        )
        self.assertEqual(first.relation, "origin")
        self.assertIsNone(first.point_id)
        self.assertFalse(first.shares_point)
        # Both axes run under the same spot; they come after it.
        self.assertEqual(
            sorted(c.reference.subpart for c in rest if c.reference.id == SKETCH_AXES),
            ["x_axis", "y_axis"],
        )
        without = query_all_snaps(
            self.source(), (3, 2), identity, exclude_ids=(SKETCH_ORIGIN,)
        )
        self.assertTrue(all(c.reference.id != SKETCH_ORIGIN for c in without))
        self.assertEqual(without[0].kind, "SEGMENT")

    def test_a_drawn_point_at_the_origin_is_the_one_shared(self):
        source = document((Point("p", (0, 0)),))
        [first, *_rest] = query_all_snaps(source, (3, 2), identity)
        self.assertEqual((first.point_id, first.reference.kind), ("p", "point"))
        points = query_all_snaps(source, (3, 2), identity, allowed_kinds=("POINT",))
        self.assertEqual([c.point_id for c in points], ["p"])
        # Left out, as the point a move carries is, it leaves the origin to snap to.
        [origin] = query_all_snaps(
            source, (3, 2), identity, allowed_kinds=("POINT",), exclude_ids=("p",)
        )
        self.assertEqual(origin.reference.id, SKETCH_ORIGIN)

    def test_an_axis_is_a_line_all_the_way_along(self):
        source = self.source()
        for cursor, axis, at in (
            ((150.0, 3.0), "x_axis", (150.0, 0.0)),
            ((-170.0, -4.0), "x_axis", (-170.0, 0.0)),
            ((2.0, 120.0), "y_axis", (0.0, 120.0)),
            # Past the sketch's own rectangle too: an axis has no end.
            ((5.0, -900.0), "y_axis", (0.0, -900.0)),
        ):
            with self.subTest(cursor=cursor):
                first = query_all_snaps(source, cursor, identity)[0]
                self.assertEqual(
                    (first.kind, first.reference.id, first.reference.subpart),
                    ("SEGMENT", SKETCH_AXES, axis),
                )
                self.assertEqual(first.relation, "point_on_axis")
                for actual, expected in zip(first.position, at):
                    self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(query_all_snaps(source, (150.0, 9.0), identity), ())
        edges_off = query_all_snaps(
            source, (150.0, 3.0), identity, allowed_kinds=("POINT", "GRID")
        )
        self.assertTrue(all(c.reference.id != SKETCH_AXES for c in edges_off))

    def test_a_drawn_edge_crosses_an_axis_as_it_crosses_another_edge(self):
        first = query_all_snaps(self.source(), (51.0, 2.0), identity)[0]
        self.assertEqual(first.kind, "INTERSECTION")
        for actual, expected in zip(first.position, (50.0, 0.0)):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(
            {first.reference.id, first.secondary_reference.id}, {"slant", SKETCH_AXES}
        )

    def test_from_a_point_an_axis_takes_the_foot_of_the_square_line(self):
        first = query_all_snaps(
            self.source(), (42.0, 3.0), identity, anchor=(40.0, 25.0)
        )[0]
        self.assertEqual((first.kind, first.reference.subpart), ("PERPENDICULAR", "x_axis"))
        self.assertEqual(first.position, (40.0, 0.0))

    def test_with_the_grid_an_axis_gives_the_grid_points_along_it(self):
        first = query_all_snaps(
            self.source(), (163.0, 3.0), identity, settings=settings(grid=10)
        )[0]
        self.assertEqual((first.kind, first.reference.id), ("SEGMENT", SKETCH_AXES))
        self.assertEqual(first.position, (160.0, 0.0))

    def test_the_axes_turn_with_the_drawing_axes(self):
        source = copy.replace(self.source(), drawing_axis_angle=math.pi / 2)
        # The drawing X now runs along the plane's Y.
        first = query_all_snaps(source, (2.0, 120.0), identity)[0]
        self.assertEqual(first.reference.subpart, "x_axis")
        for actual, expected in zip(first.position, (0.0, 120.0)):
            self.assertAlmostEqual(actual, expected, places=6)


class SelectionTests(unittest.TestCase):
    def test_add_toggle_remove_preserve_order_and_preferred_anchor(self):
        a, b, c = (SelectionRef("point", key) for key in ("a", "b", "c"))
        selected = OrderedSelection((a, b, a))
        self.assertEqual(selected.refs, (a, b))
        self.assertEqual(selected.first, a)
        self.assertEqual(selected.updated((c, a), "add").refs, (a, b, c))
        self.assertEqual(selected.updated((a, c), "toggle").refs, (b, c))
        self.assertEqual(selected.updated((a,), "remove").refs, (b,))
        self.assertEqual(selected.updated((c,)).refs, (c,))
        self.assertEqual(selected.refs, (a, b))

    def test_source_hits_box_and_pruning_do_not_select_derived_guides(self):
        source = document(
            (Point("a", (0, 0)), Point("b", (20, 0))), (LineEntity("edge", "a", "b"),)
        )
        hits = query_hits(source, (10, 1), identity)
        self.assertEqual(
            hits[0].reference, SelectionRef("entity", "edge", "line_segment")
        )
        self.assertEqual(
            query_box_points(source, (2, 2), (-2, -2), identity),
            (SelectionRef("point", "a"),),
        )
        selected = OrderedSelection(
            (SelectionRef("point", "a"), SelectionRef("entity", "missing"))
        )
        self.assertEqual(selected.pruned(source).refs, (SelectionRef("point", "a"),))

class DrawingReplayTests(unittest.TestCase):
    def test_tool_first_line_preview_then_confirmation_preserves_sources(self):
        source = fixture()
        before = source.to_json()
        session = DrawingSession("LINE", source)
        self.assertEqual(session.stage, "FIRST_POINT")
        self.assertIsNone(session.confirm((1, 2)))
        preview = session.update((4, 6))
        self.assertTrue(preview.valid)
        self.assertEqual(preview.intent.parameter("length"), 5)
        self.assertIsNone(session.intent)
        intent = session.confirm()
        self.assertEqual(intent.points[0].position, (1, 2))
        self.assertEqual(intent.points[1].position, (4, 6))
        self.assertEqual(intent.observed_document_id, source.id)
        self.assertEqual(intent.observed_revision, source.revision)
        self.assertEqual(session.stage, "COMPLETE")
        self.assertEqual(source.to_json(), before)
        with self.assertRaises(InteractionError):
            session.confirm((7, 8))

    def test_endpoint_snap_preserves_identity_only_at_accepted_source_point(self):
        source = fixture()
        snap = query_snaps(
            source, (-20, 10), identity, allowed_kinds=("POINT",)
        )[0]
        session = DrawingSession("LINE", source)
        session.confirm((-19.9, 10), snap)
        intent = session.confirm((-18, 13))
        self.assertEqual(intent.points[0].point_id, "B")
        self.assertEqual(intent.points[0].position, (-20, 10))
        self.assertIsNone(intent.points[1].point_id)

    def test_numeric_override_drops_incompatible_endpoint_snap(self):
        source = document((Point("a", (0, 0)), Point("b", (3, 0))))
        snap = query_snaps(source, (3, 0), identity)[0]
        session = DrawingSession("LINE", source, ("a",))
        session.update((3, 0), snap)
        session.set_numeric("length", 5)
        intent = session.confirm()
        self.assertAlmostEqual(intent.points[1].position[0], 5)
        self.assertIsNone(intent.points[1].point_id)
        self.assertIsNone(intent.points[1].snap)

    def test_numeric_line_angle_is_relative_to_drawing_axes(self):
        source = document(drawing_axis_angle=math.pi / 2)
        session = DrawingSession("LINE", source)
        session.confirm((0, 0))
        session.set_numeric("length", 4)
        session.set_numeric("angle", 0)
        intent = session.confirm()
        self.assertAlmostEqual(intent.points[1].position[0], 0)
        self.assertAlmostEqual(intent.points[1].position[1], 4)
        self.assertAlmostEqual(intent.parameter("angle"), 0)
        self.assertAlmostEqual(intent.parameter("axis_angle"), math.pi / 2)

    def test_numeric_edits_are_not_masked_by_absolute_coordinate_tolerance(self):
        source = document((Point("a", (1e12, 0)), Point("b", (1e12 + 3, 0))))
        snap = query_snaps(source, (1e12 + 3, 0), Projection.affine(offset=(-1e12, 0)))[
            0
        ]
        session = DrawingSession("LINE", source, ("a",))
        session.update(snap.position, snap)
        session.set_numeric("length", 5)
        intent = session.confirm()
        self.assertEqual(intent.points[1].position, (1e12 + 5, 0))
        self.assertIsNone(intent.points[1].point_id)
        tiny = DrawingSession("LINE", document())
        tiny.confirm((0, 0))
        tiny.set_numeric("length", 1e-20)
        self.assertEqual(tiny.confirm().parameter("length"), 1e-20)

    def test_rectangle_numeric_inputs_use_rotated_datum(self):
        source = document(drawing_axis_angle=math.pi / 2)
        session = DrawingSession("RECTANGLE", source)
        session.confirm((1, 2))
        session.set_numeric("width", 3)
        session.set_numeric("height", 4)
        intent = session.confirm()
        self.assertEqual(intent.parameter("width"), 3)
        self.assertEqual(intent.parameter("height"), 4)
        self.assertAlmostEqual(intent.points[1].position[0], -3)
        self.assertAlmostEqual(intent.points[1].position[1], 5)

    def test_circle_numeric_radius_and_diameter_use_center_input(self):
        session = DrawingSession("CIRCLE", document())
        session.confirm((2, 3))
        session.set_numeric("diameter", 10)
        intent = session.confirm()
        self.assertEqual(intent.parameter("radius"), 5)
        self.assertEqual(intent.points[0].position, (2, 3))
        self.assertAlmostEqual(
            math.dist(intent.points[0].position, intent.points[1].position), 5
        )
        with self.assertRaises(InteractionError):
            DrawingSession("CIRCLE", document()).set_numeric("length", 2)

    def test_every_tool_names_its_methods_and_starts_with_the_first(self):
        self.assertEqual(
            DRAWING_METHODS,
            {
                "LINE": ("TWO_POINTS",),
                "RECTANGLE": ("TWO_POINTS", "THREE_POINTS"),
                "CIRCLE": ("CENTER", "TWO_POINTS"),
                "ARC": ("TWO_POINTS", "THREE_POINTS"),
                "POLYGON": ("CENTER",),
            },
        )
        self.assertEqual(tuple(DRAWING_METHODS), DRAWING_KINDS)
        for kind, methods in DRAWING_METHODS.items():
            session = DrawingSession(kind, document())
            self.assertEqual(session.method, methods[0])
            self.assertEqual(session.preview.method, methods[0])
            self.assertEqual(DrawingSession(kind, document(), method=None).method, methods[0])
            for method in methods:
                self.assertEqual(DrawingSession(kind, document(), method=method).method, method)
        for kind, method in (
            ("LINE", "CENTER"),
            ("RECTANGLE", "CENTER"),
            ("CIRCLE", "THREE_POINTS"),
            ("ARC", "CENTER"),
            ("ARC", "BULGE"),
            ("ARC", 3),
            ("POLYGON", "TWO_POINTS"),
        ):
            with self.assertRaises(InteractionError) as raised:
                DrawingSession(kind, document(), method=method)
            self.assertEqual(raised.exception.code, "INVALID_METHOD")

    def test_a_polygon_has_sides_from_three_and_applies_as_one_closed_ring(self):
        self.assertEqual(POLYGON_SIDES, (3, 256))
        session = DrawingSession("POLYGON", document())
        self.assertEqual((session.sides, session.centered, session.stage), (3, True, "POLYGON_CENTER"))
        session = DrawingSession("POLYGON", document(), sides=5)
        self.assertEqual(session.sides, 5)
        session.confirm((0, 0))
        preview = session.update((0, 4))
        self.assertEqual(dict(preview.parameters), {"radius": 4.0, "sides": 5.0})
        self.assertEqual(session.set_sides(8).intent.parameter("sides"), 8.0)
        for sides in (2, 257):
            with self.assertRaises(InteractionError) as raised:
                session.set_sides(sides)
            self.assertEqual(raised.exception.code, "INVALID_SIDES")
        self.assertEqual(session.sides, 8)
        for kind in ("LINE", "RECTANGLE", "CIRCLE", "ARC"):
            with self.assertRaises(InteractionError) as raised:
                DrawingSession(kind, document(), sides=4)
            self.assertEqual(raised.exception.code, "INVALID_SIDES")
            # Unnamed, no kind is asked for sides.
            self.assertEqual(DrawingSession(kind, document(), sides=None).sides, 3)
        model = create_sketch("front")
        session = DrawingSession("POLYGON", model.document, sides=8)
        session.confirm((0, 0))
        drawn = apply_drawing(model, session.confirm((0, 4)), "octagon")
        corners = [p for p in drawn.document.points if p.id.startswith("octagon:")]
        self.assertEqual(len(corners), 8)
        self.assertEqual(corners[0].position, (0, 4))
        for point in corners:
            self.assertAlmostEqual(math.dist(point.position, (0, 0)), 4)
        self.assertEqual(len(drawn.document.entities), 8)
        self.assertTrue(all(isinstance(e, LineEntity) for e in drawn.document.entities))

    def test_two_point_circle_is_centred_between_its_clicks_and_applies_as_a_circle(self):
        source = fixture()
        before = source.to_json()
        snap = query_snaps(source, (-20, 10), identity, allowed_kinds=("POINT",))[0]
        session = DrawingSession("CIRCLE", source, method="TWO_POINTS")
        self.assertEqual(session.stage, "DIAMETER_START")
        self.assertIsNone(session.confirm((-19.9, 10), snap))
        self.assertEqual(session.stage, "DIAMETER_END")
        preview = session.update((20, 10))
        self.assertTrue(preview.valid)
        self.assertEqual(preview.method, "TWO_POINTS")
        # The first click, the centre, the cursor.
        self.assertEqual(
            [point.position for point in preview.points], [(-20, 10), (0, 10), (20, 10)]
        )
        self.assertEqual(preview.points[0].point_id, "B")
        intent = session.confirm()
        self.assertEqual(intent.kind, "CIRCLE")
        self.assertEqual(intent.points[0].position, (0, 10))
        self.assertIsNone(intent.points[0].point_id)
        self.assertEqual(intent.parameter("radius"), 20)
        self.assertEqual(source.to_json(), before)
        model = create_sketch("front")
        session = DrawingSession("CIRCLE", model.document, method="TWO_POINTS")
        session.confirm((2, 1))
        session.set_numeric("diameter", 10)
        # No cursor yet: a typed diameter runs along the drawing X.
        self.assertEqual(session.preview.intent.points[0].position, (7, 1))
        session.update((2, 9))
        drawn = apply_drawing(model, session.confirm(), "ring")
        (circle,) = drawn.document.entities
        self.assertIsInstance(circle, CircleEntity)
        self.assertEqual(circle.radius, 5)
        points = {point.id: point.position for point in drawn.document.points}
        self.assertAlmostEqual(points[circle.center][0], 2)
        self.assertAlmostEqual(points[circle.center][1], 6)
        flat = DrawingSession("CIRCLE", model.document, method="TWO_POINTS")
        flat.confirm((1, 1))
        with self.assertRaises(InteractionError):
            flat.confirm((1, 1))
        self.assertEqual(flat.stage, "DIAMETER_END")

    def test_a_centred_shape_grows_both_ways_from_its_first_click_and_applies_as_ever(self):
        model = create_sketch("front")
        session = DrawingSession("RECTANGLE", model.document)
        self.assertIs(session.centered, False)
        self.assertIs(session.preview.centered, False)
        preview = session.set_centered(True)
        self.assertIs(preview.centered, True)
        self.assertIs(session.centered, True)
        self.assertIn("centered=True", repr(preview))
        self.assertEqual(session.stage, "RECTANGLE_CENTER")
        self.assertEqual(session.hint, "Place the rectangle's centre")
        self.assertIsNone(session.confirm((1, 2)))
        self.assertEqual(session.stage, "CORNER")
        preview = session.update((5, 6))
        self.assertEqual(
            [point.position for point in preview.points], [(-3, -2), (1, 2), (5, 6)]
        )
        self.assertEqual(preview.intent.points[0].position, (-3, -2))
        self.assertEqual(preview.intent.parameter("width"), 8)
        drawn = apply_drawing(model, session.confirm(), "plate")
        positions = {point.position for point in drawn.document.points}
        self.assertEqual(
            ({x for x, _y in positions}, {y for _x, y in positions}), ({-3, 5}, {-2, 6})
        )
        # A centre circle starts centred and, not centred, reads a diameter's ends.
        circle = DrawingSession("CIRCLE", model.document)
        self.assertIs(circle.centered, True)
        self.assertEqual(circle.set_centered(False).stage, "DIAMETER_START")
        self.assertEqual(circle.method, "CENTER")
        # A three-point arc has no middle input.
        arc = DrawingSession("ARC", model.document, method="THREE_POINTS")
        with self.assertRaises(InteractionError) as raised:
            arc.set_centered(True)
        self.assertEqual(raised.exception.code, "INVALID_METHOD")
        self.assertIs(arc.centered, False)

    def test_three_point_arc_passes_through_its_middle_click_and_applies_as_an_arc(self):
        model = create_sketch("front")
        session = DrawingSession("ARC", model.document, method="THREE_POINTS")
        self.assertEqual(session.stage, "FIRST_ENDPOINT")
        self.assertIsNone(session.confirm((-10, 0)))
        self.assertEqual(session.stage, "THROUGH_POINT")
        self.assertIsNone(session.confirm((7.5, 2.5)))
        self.assertEqual(session.stage, "SECOND_ENDPOINT")
        with self.assertRaises(InteractionError) as raised:
            session.set_numeric("radius", 20)
        self.assertEqual(raised.exception.code, "INVALID_NUMERIC_FIELD")
        with self.assertRaises(InteractionError) as raised:
            session.confirm()
        self.assertEqual(raised.exception.code, "MISSING_INPUT")
        preview = session.update((10, 0))
        self.assertTrue(preview.valid)
        self.assertEqual(preview.method, "THREE_POINTS")
        self.assertEqual(
            [point.position for point in preview.points], [(-10, 0), (7.5, 2.5), (10, 0)]
        )
        intent = session.confirm()
        self.assertEqual(intent.kind, "ARC")
        self.assertEqual([point.position for point in intent.points], [(-10, 0), (10, 0)])
        self.assertAlmostEqual(intent.parameter("sagitta"), 5)
        self.assertAlmostEqual(intent.parameter("radius"), 12.5)
        drawn = apply_drawing(model, intent, "bow")
        (arc,) = drawn.document.entities
        self.assertIsInstance(arc, ArcEntity)
        points = {point.id: point.position for point in drawn.document.points}
        self.assertEqual((points[arc.start], points[arc.end]), ((-10, 0), (10, 0)))
        self.assertAlmostEqual(math.dist(points[arc.center], (7.5, 2.5)), 12.5)
        # Below the chord the arc bends the other way.
        below = DrawingSession("ARC", model.document, method="THREE_POINTS")
        below.confirm((-10, 0))
        below.confirm((7.5, -2.5))
        other = below.confirm((10, 0))
        self.assertAlmostEqual(other.parameter("sagitta"), -5)
        self.assertNotEqual(other.parameter("clockwise"), intent.parameter("clockwise"))

    def test_three_point_arc_refuses_one_line_and_more_than_half_a_circle(self):
        source = fixture()
        before = source.to_json()
        session = DrawingSession("ARC", source, ("B",), method="THREE_POINTS")
        self.assertEqual(session.stage, "THROUGH_POINT")
        session.confirm((0, 10))
        preview = session.update((20, 10))
        self.assertFalse(preview.valid)
        self.assertEqual(preview.diagnostic, "the three points lie on one line")
        with self.assertRaises(InteractionError) as raised:
            session.confirm()
        self.assertEqual(raised.exception.code, "INVALID_ARC")
        self.assertEqual(session.stage, "SECOND_ENDPOINT")
        session.back()
        self.assertEqual(session.stage, "THROUGH_POINT")
        session.confirm((0, 40))
        preview = session.update((20, 10))
        self.assertFalse(preview.valid)
        self.assertIn("at most a half circle", preview.diagnostic)
        # Past the middle click the same three points are less than half a circle.
        snap = query_snaps(source, (20, 10), identity, allowed_kinds=("POINT",))[0]
        session.back()
        session.confirm((0, 20))
        intent = session.confirm(snap.position, snap)
        self.assertEqual([point.point_id for point in intent.points], ["B", "C"])
        self.assertAlmostEqual(intent.parameter("sagitta"), 10)
        self.assertEqual(source.to_json(), before)

    def test_selection_first_arc_fixture_reuses_points_without_a_bulge_point(self):
        source = fixture()
        before = source.to_json()
        session = DrawingSession(
            "ARC",
            source,
            (SelectionRef("point", "B"), SelectionRef("point", "C")),
        )
        self.assertEqual(session.stage, "SAGITTA")
        preview = session.update((0, 18))
        self.assertTrue(preview.valid)
        intent = session.confirm()
        self.assertEqual([p.point_id for p in intent.points], ["B", "C"])
        self.assertEqual(len(intent.points), 2)
        self.assertAlmostEqual(intent.parameter("sagitta"), 8)
        self.assertAlmostEqual(intent.parameter("radius"), 29)
        self.assertEqual(intent.parameter("clockwise"), 1)
        self.assertEqual(source.to_json(), before)

    def test_tool_first_arc_and_numeric_radius_choose_same_geometry(self):
        session = DrawingSession("ARC", fixture())
        self.assertIsNone(session.confirm((-20, 10)))
        self.assertEqual(session.stage, "SECOND_ENDPOINT")
        self.assertIsNone(session.confirm((20, 10)))
        session.set_numeric("radius", 29)
        intent = session.confirm()
        self.assertAlmostEqual(intent.parameter("sagitta"), 8)
        self.assertAlmostEqual(intent.parameter("radius"), 29)

    def test_failed_arc_confirmation_keeps_previous_valid_source_and_session(self):
        source = fixture()
        before = source.to_json()
        session = DrawingSession("ARC", source, ("B", "C"))
        session.set_numeric("radius", 19)
        self.assertFalse(session.preview.valid)
        with self.assertRaises(InteractionError) as raised:
            session.confirm()
        self.assertEqual(raised.exception.code, "INVALID_RADIUS")
        self.assertIsNone(session.intent)
        self.assertEqual(session.stage, "SAGITTA")
        self.assertEqual(source.to_json(), before)
        session.set_numeric("sagitta", -8)
        self.assertAlmostEqual(session.confirm().parameter("clockwise"), 0)

    def test_back_cancel_and_degenerate_confirmation_are_nonmutating(self):
        source = fixture()
        before = source.to_json()
        session = DrawingSession("LINE", source)
        session.confirm((1, 1))
        with self.assertRaises(InteractionError):
            session.confirm((1, 1))
        self.assertEqual(session.stage, "SECOND_POINT")
        session.back()
        self.assertEqual(session.stage, "FIRST_POINT")
        session.confirm((1, 2))
        session.cancel()
        self.assertTrue(session.cancelled)
        self.assertEqual(session.stage, "CANCELLED")
        self.assertIsNone(session.intent)
        self.assertEqual(session.preview.points, ())
        self.assertEqual(source.to_json(), before)

    def test_stale_and_forged_point_snaps_are_rejected(self):
        source = fixture()
        snap = query_snaps(
            source, (-20, 10), identity, allowed_kinds=("POINT",)
        )[0]
        with self.assertRaises(InteractionError) as raised:
            DrawingSession("LINE", copy.replace(source, revision=1)).confirm(
                snap.position, snap
            )
        self.assertEqual(raised.exception.code, "STALE_SNAP")
        forged = copy.replace(snap, position=(100, 100))
        with self.assertRaises(InteractionError):
            DrawingSession("LINE", source).confirm(forged.position, forged)

    def test_intents_freeze_caller_owned_data_and_reject_bad_input(self):
        points = [DrawingPoint((0, 0)), DrawingPoint((3, 0))]
        parameters = [["length", 3]]
        intent = DrawingIntent("LINE", points, parameters, "doc", 0)
        points.clear()
        parameters[0][1] = 90
        self.assertEqual(len(intent.points), 2)
        self.assertEqual(intent.parameter("length"), 3)
        for value in (True, math.inf, "4"):
            with self.assertRaises(InteractionError):
                DrawingSession("LINE", document()).set_numeric("length", value)
        with self.assertRaises(InteractionError):
            DrawingSession("ARC", fixture(), (SelectionRef("entity", "L1"),))


if __name__ == "__main__":
    unittest.main()
