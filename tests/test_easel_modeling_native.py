"""Real scripting API: independent geometry oracles, operation order and meshes."""

import unittest

import numpy as np

from eas3l import modeling, modeling_examples, native


IDENTITY = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
)


class NativeModelingTests(unittest.TestCase):
    def test_two_cubes_boolean_then_array_uses_complete_child_fields(self):
        part = modeling_examples.boolean_array()
        compiled = part.compile()
        points = np.array(
            [
                (x, y, z)
                for x in np.linspace(-1.5, 3.5, 21)
                for y in (-0.9, -0.4, 0.0, 0.4, 0.9)
                for z in (-0.9, 0.0, 0.9)
            ],
            dtype=np.float64,
        )

        def box_distance(point, half):
            q = np.abs(point) - half
            return np.linalg.norm(np.maximum(q, 0.0)) + min(max(q), 0.0)

        expected = []
        for point in points:
            copies = []
            for copy in range(3):
                local = point - (copy, 0.0, 0.0)
                solid = box_distance(local, (1.0, 1.0, 1.0))
                cutter = box_distance(local - (1.0, 0.0, 0.0), (0.75, 0.75, 1.5))
                copies.append(max(solid, -cutter))
            expected.append(min(copies))
        np.testing.assert_allclose(
            compiled.evaluate(points), expected, atol=3e-7, rtol=0
        )
        np.testing.assert_allclose(
            compiled.evaluate(((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0))),
            (-0.25, -0.25, -0.25, 0.75),
            atol=3e-7,
            rtol=0,
        )

    def test_natural_dimensions_boolean_oracle_and_optional_serialization(self):
        part = modeling.box((4.0, 4.0, 2.0)).difference(modeling.sphere(0.6))
        compiled = part.compile()
        points = ((0, 0, 0), (0.8, 0, 0), (3, 0, 0), (0, 0, 0.75))
        np.testing.assert_allclose(
            compiled.evaluate(points), (0.6, -0.2, 1.0, -0.15), atol=2e-7, rtol=0
        )
        imported, minimum, maximum, _scopes = native.SDFEvaluator.from_esdl(
            part.to_esdl()
        )
        np.testing.assert_array_equal(
            imported.evaluate_exact(np.array(points, dtype=np.float64)),
            compiled.evaluate(points),
        )
        np.testing.assert_array_equal((minimum, maximum), compiled.bounds)

    def test_shell_order_changes_the_inner_hole_wall(self):
        block = modeling.box((4.0, 4.0, 2.0))
        hole = modeling.sphere(0.6)
        shell_before = block.solidify(0.25).difference(hole).compile()
        shell_after = block.difference(hole).solidify(0.25).compile()
        np.testing.assert_allclose(
            shell_before.evaluate(((0.7, 0, 0),)), (0.75,), atol=2e-7, rtol=0
        )
        np.testing.assert_allclose(
            shell_after.evaluate(((0.7, 0, 0),)), (-0.1,), atol=2e-7, rtol=0
        )

    def test_plane_operation_applies_to_the_accumulated_boolean_group(self):
        lower = modeling.sphere(0.5).translated((0, 0, -2))
        upper = modeling.sphere(0.5).translated((0, 0, 2))
        clipped_group = lower.union(upper).bisect(frame=IDENTITY)
        later_union = lower.bisect(frame=IDENTITY).union(upper)
        self.assertGreater(clipped_group.compile().evaluate(((0, 0, 2),))[0], 0)
        self.assertLess(later_union.compile().evaluate(((0, 0, 2),))[0], 0)
        moved = clipped_group.translated((0, 0, 10)).compile()
        self.assertGreater(moved.evaluate(((0, 0, 12),))[0], 0)
        self.assertLess(moved.evaluate(((0, 0, 8),))[0], 0)

    def test_shared_source_and_nonassociative_subtraction_keep_their_meaning(self):
        outer = modeling.sphere(3.0)
        middle = modeling.sphere(2.0)
        inner = modeling.sphere(1.0)
        nested = outer.difference(middle.difference(inner)).compile()
        sequential = outer.difference(middle).difference(inner).compile()
        self.assertLess(nested.evaluate(((0, 0, 0),))[0], 0)
        self.assertGreater(sequential.evaluate(((0, 0, 0),))[0], 0)
        np.testing.assert_allclose(
            inner.compile().evaluate(((0, 0, 0),)), (-1,), atol=1e-8
        )
        self.assertEqual(len(inner.description()["nodes"]), 1)

    def test_native_validation_rejects_bad_dimensions_and_negative_blending(self):
        for part in (
            modeling.box((0, 1, 1)),
            modeling.sphere(True),
            modeling.cylinder(1, float("nan")),
        ):
            with self.subTest(part=part), self.assertRaises(ValueError):
                part.compile()
        with self.assertRaises(ValueError):
            modeling.sphere().array(3, (2, 0, 0), blend=-0.2).compile()

    def test_array_blending_is_one_symmetric_n_way_operation(self):
        width = float(np.float32(0.4))

        def minimum_on_simplex(distances):
            # Independently solve the quadratic constrained minimum over the
            # active sorted set. No production field operation is an oracle.
            ordered = sorted(distances)
            for active in range(1, len(ordered) + 1):
                level = (sum(ordered[:active]) + width) / active
                if active == len(ordered) or ordered[active] >= level:
                    weights = [(level - d) / width for d in ordered[:active]]
                    return sum(
                        w * d for w, d in zip(weights, ordered[:active])
                    ) + width / 2 * (sum(w * w for w in weights) - 1)
            self.fail("a finite simplex minimum must exist")

        points = ((0, 0, 1.2), (63.95, 1.2, 1.1), (64.2, 0.5, 0))
        for count in (1, 2, 3, 16):
            with self.subTest(count=count):
                part = modeling.box((128, 2, 2)).array(
                    count, (0.03125, 0, 0), blend=width
                )
                expected = []
                for point in points:
                    distances = []
                    for copy in range(count):
                        q = np.abs(np.array(point) - (copy * 0.03125, 0, 0)) - (
                            64,
                            1,
                            1,
                        )
                        distances.append(
                            np.linalg.norm(np.maximum(q, 0)) + min(max(q), 0)
                        )
                    expected.append(minimum_on_simplex(distances))
                actual = part.compile().evaluate(points)
                np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
                self.assertAlmostEqual(
                    actual[0], 0.2 - width / 2 * (1 - 1 / count), places=7
                )
                self.assertEqual(len(part.description()["nodes"]), 2)
        with self.assertRaises(ValueError):
            modeling.sphere().array(17, (0.1, 0, 0), blend=1).compile()

    def test_arrays_repeat_complete_fields_at_displaced_and_tiny_coordinates(self):
        displaced = modeling.sphere(0.1).translated((100, 0, 0)).array(16, (1, 0, 0))
        np.testing.assert_allclose(
            displaced.compile().evaluate(((100, 0, 0), (115, 0, 0))),
            (-0.1, -0.1),
            atol=2e-7,
            rtol=0,
        )
        tiny = modeling.sphere(1e-5).array(3, (5e-5, 0, 0)).compile()
        self.assertLess(tiny.evaluate(((1e-4, 0, 0),))[0], 0)
        source = modeling.box((4, 4, 2)).difference(modeling.sphere(0.6))
        repeated = source.array(3, (5, 0, 0)).compile()
        np.testing.assert_allclose(
            repeated.evaluate(((0, 0, 0), (5, 0, 0), (10, 0, 0))),
            (0.6, 0.6, 0.6),
            atol=2e-7,
            rtol=0,
        )
        self.assertTrue(
            (repeated.evaluate(((0.8, 0, 0), (5.8, 0, 0), (10.8, 0, 0))) < 0).all()
        )

    def test_each_existing_mesh_service_consumes_the_same_compiled_field(self):
        parts = (
            ("sphere", modeling.sphere()),
            (
                "complete_array",
                modeling.box((2, 2, 2))
                .difference(modeling.box((0.6, 3, 3)).translated((0.7, 0, 0)))
                .array(3, (3, 0, 0)),
            ),
        )
        for name, part in parts:
            compiled = part.compile()
            for method in (
                "MARCHING_CUBES",
                "DUAL_CONTOURING",
                "ADAPTIVE_DUAL_CONTOURING",
            ):
                with self.subTest(part=name, method=method):
                    mesh = compiled.mesh(resolution=12, method=method)
                    self.assertGreater(len(mesh.vertices), 0)
                    self.assertGreater(len(mesh.face_sizes), 0)
                    self.assertTrue(np.isfinite(mesh.vertices).all())
                    self.assertGreaterEqual(np.min(mesh.face_indices), 0)
                    self.assertLess(np.max(mesh.face_indices), len(mesh.vertices) // 3)
                    if name == "complete_array":
                        vertices = np.asarray(mesh.vertices).reshape(-1, 3)
                        self.assertLess(np.min(vertices[:, 0]), 0)
                        self.assertGreater(np.max(vertices[:, 0]), 5)

    def test_complete_user_script_creates_modifies_compiles_exports_and_meshes(self):
        result = modeling_examples.run()
        self.assertGreater(result["vertices"], 0)
        self.assertGreater(result["faces"], 0)
        self.assertGreater(result["esdl_bytes"], 0)
