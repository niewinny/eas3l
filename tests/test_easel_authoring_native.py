"""Portable native edits and persistent field conversion, without Blender.

Geometry runs through the actual Rust SDK service. Independent boundary,
analytic field, grid-gradient and byte-hash oracles do not call host helpers.
"""

import copy
import hashlib
import itertools
import math
import struct
import unittest

import numpy as np

import eas3l_native

from eas3l import modeling, sources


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
POLICY = {"min_half": 0.001, "screw_min_half": 0.000001}


def grid_bound(samples, dims, spacing):
    layout = {"dims": dims, "spacing": spacing}
    return eas3l_native.authoring_grid_bound(samples, layout)


def normalize_grid(samples, dims, spacing):
    layout = {"dims": dims, "spacing": spacing}
    return eas3l_native.authoring_normalize_grid(samples, layout)


def boundary(kind="BOX", axis=0, side=1):
    return {
        "kind": kind,
        "half_extents": [2.0, 3.0, 4.0],
        "center": [7.0, -1.0, 8.0],
        "axis": axis,
        "side": side,
        "policy": POLICY,
    }


def graph():
    return {
        "version": 1,
        "output_id": "shell",
        "nodes": [
            {
                "id": "base",
                "op": {
                    "kind": "PRIMITIVE",
                    "primitive": {"kind": "BOX", "half_extents": [1, 2, 3]},
                },
            },
            {
                "id": "twist",
                "op": {
                    "kind": "MODIFIER",
                    "child": "base",
                    "modifier": {"kind": "TWIST", "strength": 0.4, "axis": "Z"},
                },
            },
            {
                "id": "shell",
                "op": {
                    "kind": "MODIFIER",
                    "child": "twist",
                    "modifier": {"kind": "SOLIDIFY", "thickness": 0.2},
                },
            },
        ],
    }


def conversion_request(*, resolution=8, maximum=1000, batch=17):
    return {
        "world_bounds": {"minimum": [-1.0] * 3, "maximum": [1.0] * 3},
        "world_matrix": IDENTITY,
        "resolution": resolution,
        "padding": 1,
        "policy": {"max_voxels": maximum, "points_per_batch": batch},
    }


class NativeAuthoringTests(unittest.TestCase):
    def test_scaled_dimensions_and_prism_edits_cross_the_public_native_bridge(self):
        input = {
            "kind": "SPHERE",
            "half_extents": [1, 2, 3],
            "scale": [-2, 3, -4],
            "policy": {
                "dimensions": POLICY,
                "minimum_size": 1e-6,
                "minimum_scale": 1e-12,
            },
        }
        self.assertEqual(
            eas3l_native.authoring_dimensions(
                {"kind": "SCALED_READ", "input": input, "measure": {"kind": "RADIUS"}}
            ),
            2,
        )
        result = eas3l_native.authoring_dimensions(
            {
                "kind": "SCALED_WRITE",
                "input": input,
                "measure": {"kind": "RADIUS"},
                "value": 4,
            }
        )
        self.assertEqual(result, {"scales": [(0, -4), (1, 6), (2, -8)]})
        triangle = eas3l_native.authoring_dimensions(
            {
                "kind": "PRISM_SIDES",
                "old_sides": 6,
                "new_sides": 3,
                "dimensions": {"half_extents": [2, 2, 3], "center": [1, 2, 3]},
                "angle_degrees": 60,
                "policy": POLICY,
            }
        )
        self.assertAlmostEqual(triangle["half_extents"][0], math.sqrt(3), places=14)
        self.assertAlmostEqual(triangle["half_extents"][1], 2, places=14)
        self.assertEqual(triangle["center"], (1, 2, 3))
        self.assertAlmostEqual(
            eas3l_native.authoring_dimensions(
                {"kind": "TRIANGLE_ANGLE", "half": triangle["half_extents"]}
            ),
            60,
            places=13,
        )
        for invalid in (True, float("nan"), "4"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                eas3l_native.authoring_dimensions(
                    {
                        "kind": "SCALED_WRITE",
                        "input": input,
                        "measure": {"kind": "RADIUS"},
                        "value": invalid,
                    }
                )

    def test_snapped_corner_batch_keeps_ties_even_and_per_corner_limits(self):
        self.assertEqual(
            eas3l_native.authoring_points(
                {
                    "kind": "SHIFT_SNAPPED",
                    "delta": 0.0,
                    "step": 0.5,
                    "values": [
                        {"id": 4, "value": 0.25},
                        {"id": 9, "value": 0.75},
                        {"id": 12, "value": 1.25},
                        {"id": 18, "value": 1.75, "maximum": 1.6},
                    ],
                }
            ),
            [(4, 0.0), (9, 1.0), (12, 1.0), (18, 1.6)],
        )

    def test_box_resize_preserves_anchored_or_symmetric_boundaries_and_clamps(self):
        for axis, side, symmetric in itertools.product(
            range(3), (-1, 1), (False, True)
        ):
            with self.subTest(axis=axis, side=side, symmetric=symmetric):
                source = boundary(axis=axis, side=side)
                original = copy.deepcopy(source)
                # Motion is displacement along the outward face normal.
                motion = 0.75
                changed = eas3l_native.authoring_dimensions(
                    {
                        "kind": "RESIZE",
                        "input": {
                            "boundary": source,
                            "motion": motion,
                            "symmetric": symmetric,
                        },
                    }
                )
                center, half = changed["center"], changed["half_extents"]
                old_moving = (
                    source["center"][axis] + side * source["half_extents"][axis]
                )
                self.assertAlmostEqual(
                    center[axis] + side * half[axis],
                    old_moving + side * motion,
                    places=12,
                )
                if symmetric:
                    self.assertEqual(center, tuple(source["center"]))
                else:
                    self.assertAlmostEqual(
                        center[axis] - side * half[axis],
                        source["center"][axis] - side * source["half_extents"][axis],
                        places=12,
                    )
                self.assertEqual(source, original)
                clamped = eas3l_native.authoring_dimensions(
                    {
                        "kind": "RESIZE",
                        "input": {
                            "boundary": source,
                            "motion": -100.0,
                            "symmetric": False,
                        },
                    }
                )
                self.assertAlmostEqual(clamped["half_extents"][axis], 0.001, places=12)
                self.assertAlmostEqual(
                    clamped["center"][axis] - side * clamped["half_extents"][axis],
                    source["center"][axis] - side * source["half_extents"][axis],
                    places=12,
                )

    def test_dimension_policies_named_writes_and_mesh_source_coordinates(self):
        self.assertEqual(
            eas3l_native.authoring_dimensions(
                {
                    "kind": "EXTENT",
                    "primitive_type": "BOX",
                    "half": [1e-7] * 3,
                    "axis": 0,
                }
            ),
            1e-7,
        )
        minimum = eas3l_native.authoring_dimensions(
            {
                "kind": "MINIMUM",
                "primitive_type": "SCREW",
                "axis": 0,
                "thread_depth": 0.02,
                "policy": POLICY,
            }
        )
        self.assertAlmostEqual(minimum, 0.020001, places=15)
        writes = eas3l_native.authoring_dimensions(
            {
                "kind": "WRITES",
                "input": {
                    "kind": "PLANE",
                    "dimensions": {"half_extents": [2, 3, 0.25], "center": [1, 2, 3]},
                    "flipped": False,
                    "policy": POLICY,
                },
            }
        )
        self.assertEqual(writes["half_extents"], (2, 3, 0.25))
        self.assertEqual(writes["shape_width"], 4)
        self.assertEqual(writes["shape_length"], 6)
        self.assertEqual(writes["shape_height"], 0.5)
        self.assertEqual(writes["shape_datum"], (1, 2, 3.25))
        mesh = {
            "source_center": [2, -3, 0.5],
            "source_half": [0.4, 2, 0.8],
            "scales": [3, 0.5, 2],
            "offset": [-8, 2, 7],
        }
        for axis, side in itertools.product(range(3), (-1, 1)):
            changed = eas3l_native.authoring_dimensions(
                {
                    "kind": "MESH_RESIZE",
                    "input": mesh,
                    "axis": axis,
                    "side": side,
                    "motion": side * 0.75,
                    "policy": POLICY,
                }
            )
            fixed = mesh["source_center"][axis] - side * mesh["source_half"][axis]
            self.assertAlmostEqual(
                fixed * mesh["scales"][axis] + mesh["offset"][axis],
                fixed * changed["mesh_input_scale"][axis]
                + changed["mesh_input_offset"][axis],
                places=12,
            )

    def test_dimension_and_bend_packets_strictly_reject_boolean_nonfinite_and_invalid_axes(
        self,
    ):
        for value in (True, float("nan"), float("inf")):
            request = {
                "kind": "RESIZE",
                "input": {"boundary": boundary(), "motion": value},
            }
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                eas3l_native.authoring_dimensions(request)
            with self.subTest(bend=value), self.assertRaises((ValueError, TypeError)):
                eas3l_native.authoring_bend(
                    {"kind": "SPINE_POINT", "bend": {"strength": value}, "rest": 1.0}
                )
        request = {"kind": "BOUNDARY", "input": boundary()}
        for axis in (True, 3, -1):
            request["input"]["axis"] = axis
            with self.subTest(axis=axis), self.assertRaises((ValueError, TypeError)):
                eas3l_native.authoring_dimensions(request)
        with self.assertRaises(ValueError):
            eas3l_native.authoring_bend(
                {
                    "kind": "SPINE_POINT",
                    "bend": {"strength": 0.5, "limits": [1, -1]},
                    "rest": 1.0,
                }
            )
        with self.assertRaises(ValueError):
            eas3l_native.authoring_bend(
                {
                    "kind": "SPINE_AXIAL",
                    "bend": {"strength": 0.5},
                    "rest": 1.0,
                    "iterations": 1025,
                }
            )

    def test_bend_spine_inverse_and_limits_preserve_the_rest_axis(self):
        for axis, strength, limits, rest in itertools.product(
            range(3),
            (-0.8, 0.0, 0.6),
            (None, [-0.2, 0.9], [1.8, 2.1]),
            (-2.0, -0.3, 0.0, 1.7),
        ):
            with self.subTest(axis=axis, strength=strength, limits=limits, rest=rest):
                bend = {"strength": strength, "limits": limits}
                axial, cross = eas3l_native.authoring_bend(
                    {"kind": "SPINE_POINT", "bend": bend, "rest": rest}
                )
                point = [0.0] * 3
                point[axis], point[(axis + 1) % 3] = axial, cross
                actual = eas3l_native.authoring_bend(
                    {"kind": "WARP", "bend": bend, "point": point, "axis": axis}
                )
                expected = [0.0] * 3
                expected[axis] = rest
                np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
        for angle, rest in itertools.product((-0.6, 0.0, 0.7), (-2.0, 1.7)):
            strength = eas3l_native.authoring_bend(
                {
                    "kind": "STRENGTH_FOR_TIP",
                    "bend": {"strength": 0.0},
                    "angle": angle,
                    "rest": rest,
                }
            )
            self.assertIsNotNone(strength)
            shown = eas3l_native.authoring_bend(
                {"kind": "TIP_ANGLE", "bend": {"strength": strength}, "rest": rest}
            )
            self.assertAlmostEqual(shown, angle, places=11)

    def test_atomic_graph_commands_preserve_ids_and_reorder_and_transfer_real_operations(
        self,
    ):
        description = graph()
        before = copy.deepcopy(description)
        renamed = eas3l_native.authoring_edit(
            description, [{"kind": "RENAME", "id": "base", "new_id": "authored-source"}]
        )
        self.assertEqual(description, before)
        self.assertEqual(
            {node["id"] for node in renamed["nodes"]},
            {"authored-source", "twist", "shell"},
        )
        self.assertEqual(
            next(n for n in renamed["nodes"] if n["id"] == "twist")["op"]["child"],
            "authored-source",
        )
        reordered = eas3l_native.authoring_edit(
            description,
            [
                {
                    "kind": "REORDER_STACK",
                    "outer_id": "shell",
                    "order": ["twist", "shell"],
                }
            ],
        )
        self.assertEqual(reordered["output_id"], "twist")
        nodes = {n["id"]: n["op"] for n in reordered["nodes"]}
        self.assertEqual(nodes["twist"]["child"], "shell")
        self.assertEqual(nodes["shell"]["child"], "base")
        transferred = eas3l_native.authoring_edit(
            description,
            [
                {
                    "kind": "TRANSFER",
                    "id": "shell",
                    "destination": {
                        "kind": "INPUT",
                        "parent_id": "twist",
                        "slot": "CHILD",
                    },
                }
            ],
        )
        self.assertEqual(transferred, reordered)
        self.assertEqual(description, before)
        points = np.array(((0.9, 0.3, 1), (0.2, 1.9, 1), (0, 0, 0)), dtype=np.float64)
        before_values = modeling.compile_description(description).evaluate(points)
        for commands in (
            [
                {"kind": "RENAME", "id": "base", "new_id": "unpublished"},
                {
                    "kind": "SET_INPUT",
                    "id": "twist",
                    "slot": "CHILD",
                    "input_id": "shell",
                },
            ],
            [{"kind": "REMOVE", "id": "base"}],
            [{"kind": "SET_OUTPUT", "id": "missing"}],
            [
                {
                    "kind": "TRANSFER",
                    "id": "shell",
                    "destination": {
                        "kind": "INPUT",
                        "parent_id": "shell",
                        "slot": "CHILD",
                    },
                }
            ],
        ):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                eas3l_native.authoring_edit(description, commands)
            self.assertEqual(description, before)
            np.testing.assert_array_equal(
                modeling.compile_description(description).evaluate(points),
                before_values,
            )
        with self.assertRaises(ValueError) as capacity:
            eas3l_native.authoring_edit(description, [{"kind": "SET_OUTPUT", "id": "shell"}] * 4097)
        self.assertEqual(getattr(capacity.exception, "code", None), "CAPACITY")

    def test_conversion_plans_price_full_grids_and_resolve_metric_and_bounds(self):
        request = conversion_request()
        plan = eas3l_native.authoring_conversion({"kind": "PLAN", "input": request})
        self.assertEqual(plan["dims"], (10, 10, 10))
        self.assertEqual(plan["sample_count"], 1000)
        self.assertEqual(plan["origin"], (-1.25,) * 3)
        self.assertEqual(plan["spacing"], 0.25)
        self.assertEqual(plan["points_per_batch"], 17)
        matrix = list(IDENTITY)
        matrix[0], matrix[5], matrix[10] = -2.0, 0.5, 1.5
        self.assertAlmostEqual(
            eas3l_native.authoring_conversion({"kind": "MINIMUM_SCALE", "world_matrix": matrix}),
            0.5,
            places=12,
        )
        vertices = np.array(((-1, 2, 3), (4, -2, 5), (0, 1, -3)), dtype=np.float64)
        bounds = eas3l_native.authoring_surface_bounds(vertices, 0.1)
        np.testing.assert_allclose(
            bounds["minimum"], (-1.1, -2.1, -3.1), atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            bounds["maximum"], (4.1, 2.1, 5.1), atol=1e-14, rtol=0
        )
        with self.assertRaises((ValueError, TypeError)):
            eas3l_native.authoring_surface_bounds(vertices, True)
        with self.assertRaises(ValueError):
            eas3l_native.authoring_surface_bounds(vertices[:, :2].copy(), 0.0)
        # Stored by columns: reading that memory as rows would be a wrong box.
        with self.assertRaisesRegex(ValueError, "C-contiguous"):
            eas3l_native.authoring_surface_bounds(np.asfortranarray(vertices), 0.1)
        for field, value in (
            ("resolution", True),
            ("resolution", 0),
            ("resolution", 2**32),
        ):
            invalid = {**request, field: value}
            with (
                self.subTest(field=field, value=value),
                self.assertRaises((ValueError, TypeError)),
            ):
                eas3l_native.authoring_conversion({"kind": "PLAN", "input": invalid})

    def test_trilinear_gradient_normalization_has_independent_affine_oracle(self):
        # Unit cell centres and f(x,y,z)=3*x+4*y have exact gradient norm5.
        samples = np.array(
            [3 * x + 4 * y for z in range(2) for y in range(2) for x in range(2)],
            dtype=np.float32,
        )
        before = samples.copy()
        self.assertEqual(grid_bound(samples, (2, 2, 2), 1.0), 5.0)
        normalized, bound = normalize_grid(samples, (2, 2, 2), 1.0)
        self.assertEqual(bound, 5.0)
        np.testing.assert_array_equal(samples, before)
        self.assertLessEqual(grid_bound(normalized, (2, 2, 2), 1.0), 1.0)
        positive = before != 0
        ratios = normalized[positive] / before[positive]
        np.testing.assert_allclose(
            ratios, np.full_like(ratios, ratios[0]), atol=3e-8, rtol=0
        )
        self.assertTrue(np.array_equal(np.sign(normalized), np.sign(before)))
        with self.assertRaises(ValueError):
            grid_bound(samples[:-1].copy(), (2, 2, 2), 1.0)
        with self.assertRaises((ValueError, TypeError)):
            grid_bound(samples, (2, 2, 2), True)
        with self.assertRaises(ValueError):
            grid_bound(np.full(8, np.nan, dtype=np.float32), (2, 2, 2), 1.0)

    def test_seed_policy_and_atomic_scalar_and_confined_point_batches(self):
        tiny = {"kind": "RECT_POINTS", "center": [0, 0, 0], "half": [1e-7, 2e-7, 3e-7]}
        self.assertEqual(
            eas3l_native.authoring_seed(tiny),
            [(-1e-7, -2e-7), (1e-7, -2e-7), (1e-7, 2e-7), (-1e-7, 2e-7)],
        )
        clamped = eas3l_native.authoring_seed({**tiny, "policy": {"dimensions": POLICY}})
        self.assertEqual(
            clamped,
            [(-0.001, -0.001), (0.001, -0.001), (0.001, 0.001), (-0.001, 0.001)],
        )
        values = [{"id": 3, "value": 0.25}, {"id": 7, "value": 0.75, "maximum": 1.0}]
        snapshot = copy.deepcopy(values)
        self.assertEqual(
            eas3l_native.authoring_points(
                {"kind": "SCALE", "grabbed": 0.5, "now": 1.0, "values": values}
            ),
            [(3, 0.5), (7, 1.0)],
        )
        self.assertEqual(
            eas3l_native.authoring_points(
                {"kind": "SHIFT", "grabbed": 0.5, "now": 0.25, "values": values}
            ),
            [(3, 0.0), (7, 0.5)],
        )
        self.assertEqual(values, snapshot)
        points = [
            {
                "id": 4,
                "position": [1, 2, 3],
                "motion": [0.25, 0.5, -4],
                "allowed": [True, False, True],
                "nonnegative": [False, False, True],
            }
        ]
        before = copy.deepcopy(points)
        self.assertEqual(
            eas3l_native.authoring_points({"kind": "MOVE", "points": points}),
            [(4, (1.25, 0.0, 0.0))],
        )
        self.assertEqual(points, before)
        for request in (
            {"kind": "MOVE", "points": points * 2},
            {
                "kind": "SCALE",
                "grabbed": 1,
                "now": 2,
                "values": [{"id": 1, "value": 1e308}],
            },
            {"kind": "SHIFT", "grabbed": True, "now": 1, "values": values},
        ):
            with (
                self.subTest(request=request),
                self.assertRaises((ValueError, TypeError)),
            ):
                eas3l_native.authoring_points(request)
            self.assertEqual(points, before)
            self.assertEqual(values, snapshot)

    def test_native_evaluator_conversion_preserves_samples_metadata_hash_and_shared_assets(
        self,
    ):
        evaluator = modeling.box((2, 2, 2)).compile().evaluator
        request = conversion_request()
        fractions = []
        asset, plan, _bound = eas3l_native.authoring_convert_field(
            evaluator, request, fractions.append
        )
        self.assertTrue(fractions)
        self.assertEqual(fractions[-1], 1.0)
        self.assertTrue(all(0 < a <= b <= 1 for a, b in zip(fractions, fractions[1:])))
        metadata = asset.metadata()
        self.assertEqual(tuple(metadata["dims"]), plan["dims"])
        self.assertEqual(tuple(metadata["origin"]), plan["origin"])
        self.assertEqual(metadata["spacing"], plan["spacing"])
        samples = asset.samples()
        self.assertEqual(samples.dtype, np.dtype("float32"))
        self.assertEqual(len(samples), 1000)
        indices = np.indices((10, 10, 10)).reshape(3, -1).T[:, ::-1]
        points = -1.25 + (indices + 0.5) * 0.25
        q = np.abs(points) - 1.0
        expected = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(
            q.max(axis=1), 0
        )
        self.assertTrue(np.array_equal(np.sign(samples), np.sign(expected)))
        nonzero = np.flatnonzero(expected)
        factor = samples[nonzero[0]] / expected[nonzero[0]]
        self.assertGreater(factor, 0)
        np.testing.assert_allclose(samples, expected * factor, atol=1.5e-7, rtol=0)
        self.assertLessEqual(grid_bound(samples, (10, 10, 10), 0.25), 1.0 + 2e-7)
        payload = (
            samples.astype("<f4", copy=False).tobytes()
            + struct.pack("<3q", *metadata["dims"])
            + struct.pack("<4d", metadata["spacing"], *metadata["origin"])
        )
        expected_hash = int.from_bytes(
            hashlib.blake2b(payload, digest_size=8).digest(), "little"
        )
        self.assertEqual(asset.hash, expected_hash)
        table = sources.SourceAssets({"converted-body": asset})
        self.assertEqual(table.grid("converted-body").identity, asset.identity)
        part = modeling.source(
            {"input": {"kind": "MESH", "asset_id": "converted-body"}}
        )
        compiled = part.compile(assets=table)
        self.assertLess(compiled.evaluate(((0, 0, 0),))[0], 0)
        bundle = part.to_bundle(assets=table)
        self.assertEqual(len(bundle.required_assets), 1)
        self.assertEqual(bundle.required_assets[0].identity, asset.identity)

    def test_conversion_capacity_refuses_before_progress_and_original_callback_exception_survives(
        self,
    ):
        evaluator = modeling.box((2, 2, 2)).compile().evaluator
        accepted, _plan, _bound = eas3l_native.authoring_convert_field(evaluator, conversion_request())
        identity, metadata = accepted.identity, accepted.metadata()
        fractions = []
        with self.assertRaises(ValueError) as capacity:
            eas3l_native.authoring_convert_field(evaluator, conversion_request(maximum=999), fractions.append)
        self.assertEqual(getattr(capacity.exception, "code", None), "CAPACITY")
        self.assertEqual(fractions, [])

        class CancelConversion(Exception):
            pass

        sentinel = CancelConversion("the original Python cancellation object")

        def cancel(fraction):
            fractions.append(fraction)
            if len(fractions) == 2:
                raise sentinel

        with self.assertRaises(CancelConversion) as caught:
            eas3l_native.authoring_convert_field(evaluator, conversion_request(), cancel)
        self.assertIs(caught.exception, sentinel)
        self.assertEqual(len(fractions), 2)
        self.assertEqual(accepted.identity, identity)
        self.assertEqual(accepted.metadata(), metadata)
        self.assertEqual(
            evaluator.evaluate_exact(np.array(((0, 0, 0),), dtype=np.float64))[0], -1.0
        )

    def test_asset_table_alias_validation_and_atomic_mesh_graph_edit_preserve_owned_payload(
        self,
    ):
        samples = np.array((-1, 1, -1, 1, -1, 1, -1, 1), dtype=np.float32)
        metadata = {
            "dims": (2, 2, 2),
            "origin": (-2, -2, -2),
            "spacing": 2.0,
            "grid_hash": 42,
            "surface": {"center": (0, 0, 0), "half_extents": (1, 1, 1)},
        }
        asset = sources.GridAsset.from_samples(samples, **metadata)
        table = sources.SourceAssets(
            {"authored-grid": asset, "same-payload-alias": asset}
        )
        self.assertEqual(table.grid("same-payload-alias").identity, asset.identity)
        conflicting = sources.GridAsset.from_samples(-samples, **metadata)
        with self.assertRaises(ValueError) as conflict:
            sources.SourceAssets({"first": asset, "second": conflicting})
        self.assertEqual(
            getattr(conflict.exception, "code", None), "ASSET_IDENTITY_CONFLICT"
        )
        part = modeling.source({"input": {"kind": "MESH", "asset_id": "authored-grid"}})
        description = part.description()
        before = copy.deepcopy(description)
        changed = eas3l_native.authoring_edit(
            description,
            [
                {
                    "kind": "RENAME",
                    "id": description["output_id"],
                    "new_id": "renamed-mesh",
                }
            ],
            table._native,
        )
        self.assertEqual(description, before)
        self.assertEqual(changed["output_id"], "renamed-mesh")
        self.assertEqual(
            changed["nodes"][0]["op"]["source"]["input"]["asset_id"], "authored-grid"
        )
        points = ((-0.25, 0, 0), (0, 0, 0), (0.25, 0, 0))
        np.testing.assert_allclose(
            modeling.compile_description(changed, assets=table).evaluate(points),
            (-0.25, 0, 0.25),
            atol=2e-7,
            rtol=0,
        )
        with self.assertRaises(ValueError):
            eas3l_native.authoring_edit(
                changed, [{"kind": "SET_OUTPUT", "id": "missing"}], table._native
            )
        self.assertEqual(table.grid("authored-grid").identity, asset.identity)
        np.testing.assert_array_equal(asset.samples(), samples)


if __name__ == "__main__":
    unittest.main()
