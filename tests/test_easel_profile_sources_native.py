"""Real selected Phi sources: native scripting, lifts, composition and meshes."""

import unittest

import numpy as np

import eas3l_native

from eas3l import native, sources
from eas3l.modeling import source
from eas3l_native.sketch import (
    CircleEntity,
    Point,
    RectDomain,
    RigidPlaneFrame,
    SketchDocument,
    SketchModel,
    SketchOperation,
    compile_profile,
)


def lifted(profile, *args, **kwargs):
    return source(profile.source_spec(*args, **kwargs))


def revolved(profile, **kwargs):
    return source(profile.revolved_source_spec(**kwargs))


def selected(
    kind="DIFFERENCE", inner=1.0, width=0.0, domain=5.0, plane=None
):
    document = SketchDocument(
        "profile-source-consumer",
        RigidPlaneFrame() if plane is None else plane,
        RectDomain((-domain, -domain), (domain, domain)),
        (Point("center", (0.0, 0.0)),),
        (CircleEntity("outer", "center", 2.0),)
        + (() if inner == 2.0 else (CircleEntity("inner", "center", inner),)),
        drawing_axis_angle=0.7,
    )
    model = SketchModel(
        document,
        (
            SketchOperation("outer", "CIRCLE", sources=("outer",)),
            # A-A aliases one entity; distinct coincident authored spans are
            # outside the existing sketch topology contract.
            SketchOperation(
                "inner",
                "CIRCLE",
                sources=("outer" if inner == 2.0 else "inner",),
            ),
            SketchOperation(
                "selected", kind, inputs=("outer", "inner"), blend_width=width
            ),
        ),
        "selected",
    )
    return compile_profile(model)


class NativeProfileSourceTests(unittest.TestCase):
    def test_difference_is_lifted_once_and_tiny_smooth_width_is_preserved(self):
        annulus = lifted(selected(), 2, units_to_model=1, offset=-1).compile()
        self.assertAlmostEqual(
            float(annulus.evaluate(((0, 0, 2),))[0]), np.sqrt(2), delta=1e-12
        )
        profile = selected("SMOOTH_UNION", 2.0, 1e-6)
        smooth = lifted(profile, 2, units_to_model=0.001, offset=-1).compile()
        value = float(smooth.evaluate(((0.002, 0, 0),))[0])
        self.assertAlmostEqual(value, -1e-9 / 4, delta=1e-18)
        self.assertLess(value, 0, "the existing 3D smoothing floor must not harden Phi")

    def test_contact_empty_has_no_bounds_or_mesh_and_survives_esdl(self):
        profile = selected(inner=2.0)
        self.assertEqual(profile.evaluate_fast((2, 0)), 0)
        shape = lifted(profile, 2, units_to_model=1, offset=-1)
        prepared = eas3l_native.sources_resolve(
            shape.description()["nodes"][0]["op"]["source"]
        ).prepare_cpu()
        self.assertTrue(prepared.spatial_packet()["known_empty"])
        self.assertIsNone(prepared.spatial_packet()["bbox_min"])
        self.assertIsNone(prepared.spatial_packet()["bbox_max"])
        self.assertIsNone(prepared.compiled.bounds)
        self.assertTrue(prepared.compiled.is_known_empty)
        self.assertTrue(
            np.isposinf(
                prepared.compiled.evaluator.evaluate_exact(
                    np.asarray(((0, 0, 0), (2, 0, 0), (9, 9, 9)), dtype=np.float64)
                )
            ).all()
        )
        self.assertEqual([part.size for part in prepared.compiled.mesh()], [0, 0, 0, 0])
        for compiled in (
            shape.compile(),
            shape.compile(assets=sources.SourceAssets({})),
        ):
            self.assertIsNone(compiled.bounds)
            self.assertTrue(compiled.is_known_empty)
            self.assertTrue(
                np.isposinf(compiled.evaluate(((0, 0, 0), (2, 0, 0), (9, 9, 9)))).all()
            )
            for method in (
                "MARCHING_CUBES",
                "DUAL_CONTOURING",
                "ADAPTIVE_DUAL_CONTOURING",
            ):
                mesh = compiled.mesh(resolution=20, method=method)
                self.assertEqual(len(mesh.vertices), 0)
                self.assertEqual(len(mesh.face_indices), 0)
        evaluator, minimum, maximum, _ = native.SDFEvaluator.from_esdl(shape.to_esdl())
        self.assertIsNone(minimum)
        self.assertIsNone(maximum)
        self.assertTrue(
            np.isposinf(
                evaluator.evaluate_exact(np.zeros((1, 3), dtype=np.float64))
            ).all()
        )

    def test_empty_boolean_identities_and_whole_field_array(self):
        finite = lifted(selected(), 2, units_to_model=1, offset=-1, cap_rounding=0.125)
        empty = lifted(selected(inner=2.0), 2, units_to_model=1, offset=-1)
        points = np.array(((0, 0, 0), (1.5, 0, 0), (3, 0, 2)), dtype=np.float64)
        expected = finite.compile().evaluate(points)
        for shape in (
            finite.union(empty),
            empty.union(finite),
            finite.difference(empty),
        ):
            np.testing.assert_allclose(
                shape.compile().evaluate(points), expected, atol=1e-12, rtol=0
            )
        for shape in (finite.intersection(empty), empty.difference(finite)):
            self.assertTrue(shape.compile().is_known_empty)
        array = finite.array(3, (4, 0, 0)).compile()
        samples = np.array(
            [
                (x, y, z)
                for x in np.linspace(-2.5, 10.5, 27)
                for y in (-1.5, 0, 1.5)
                for z in (-1.5, 0, 1.5)
            ]
        )
        child = finite.compile()
        expected = np.min(
            np.stack([child.evaluate(samples - (copy * 4, 0, 0)) for copy in range(3)]),
            axis=0,
        )
        np.testing.assert_allclose(
            array.evaluate(samples), expected, atol=1e-12, rtol=0
        )

    def test_a_revolved_annulus_is_a_hollow_sphere_through_every_consumer(self):
        profile = selected()
        shape = revolved(profile, units_to_model=0.5, closure="FIELD")
        compiled = shape.compile()
        points = np.asarray(
            [(0, 0, 0), (0.75, 0, 0), (0, 0.75, 0), (0, 0, 0.75), (2, 0, 0), (1, 1, 1)]
        )
        radius = np.linalg.norm(points, axis=1)
        # Radii 1 and .5 after the conversion: inside the hole, in the wall, past it.
        expected = np.maximum(radius - 1.0, 0.5 - radius)
        np.testing.assert_allclose(compiled.evaluate(points), expected, atol=1e-12)
        evaluator, minimum, maximum, _scopes = native.SDFEvaluator.from_esdl(
            shape.to_esdl()
        )
        np.testing.assert_allclose(
            evaluator.evaluate_exact(points), expected, atol=1e-12
        )
        self.assertLessEqual(max(minimum), -1.0)
        self.assertGreaterEqual(min(maximum), 1.0)
        mesh = compiled.mesh(resolution=32)
        vertices = np.asarray(mesh.vertices).reshape(-1, 3)
        radii = np.linalg.norm(vertices, axis=1)
        self.assertGreater(len(vertices), 0)
        cell = (compiled.maximum[0] - compiled.minimum[0]) / 31
        self.assertTrue(
            np.all(np.minimum(abs(radii - 1.0), abs(radii - 0.5)) <= 1.5 * cell)
        )
        with self.assertRaises(ValueError):
            revolved(profile, units_to_model=1.0, closure="ROUND")

class LiftSpecificationTests(unittest.TestCase):
    """The add-on resolves a lift's specification straight from the kernel. Before, it took the
    same specification back out of a Shape's description; both must give the same source."""

    def test_a_specification_resolves_as_its_shape_description_did(self):
        lifts = (
            lambda profile: profile.source_spec(2.0, units_to_model=0.001, cap_rounding=0.125),
            lambda profile: profile.revolved_source_spec(units_to_model=0.001, closure="FIELD"),
        )
        for index, lift in enumerate(lifts):
            with self.subTest(lift=index):
                specification = lift(selected())
                described = source(specification).description()["nodes"][0]["op"]["source"]
                direct = eas3l_native.sources_resolve(specification)
                through_shape = eas3l_native.sources_resolve(described)
                self.assertEqual(direct.packet(), through_shape.packet())
                self.assertEqual(direct.profile_content_key, through_shape.profile_content_key)
                self.assertEqual(
                    direct.prepare_cpu().spatial_packet(),
                    through_shape.prepare_cpu().spatial_packet(),
                )
