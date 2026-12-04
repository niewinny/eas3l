"""Run a complete native modeling script with ``python -m eas3l.modeling_examples``."""


def boolean_array():
    """Two cubes, a difference, then copies of the complete resulting field."""
    from .modeling import box

    first = box((2.0, 2.0, 2.0))
    second = box((1.5, 1.5, 3.0)).translated((1.0, 0.0, 0.0))
    return first.difference(second).array(3, (1.0, 0.0, 0.0))


def source_array():
    """A native polygon source, a box cut, then two complete copies."""
    from .modeling import box, source

    profile = source(
        {
            "input": {
                "kind": "NGON",
                "half_depth": 0.5,
                "radii": (0, 0, 0, 0),
                "points": ((-1, -1), (1, -1), (1, 1), (-1, 1)),
            }
        }
    )
    cutter = box((1.5, 1.0, 2.0)).translated((0.75, 0.0, 0.0))
    return profile.difference(cutter).array(2, (3.0, 0.0, 0.0))


def run():
    import numpy as np

    from . import native
    from .modeling import box, cylinder

    plate = box((4.0, 4.0, 2.0))
    hole = cylinder(radius=0.5, height=4.0)
    part = plate.difference(hole).solidify(0.2)
    compiled = part.compile()
    points = np.array(((0.0, 0.0, 0.0), (1.9, 0.0, 0.0), (3.0, 0.0, 0.0)))
    distances = compiled.evaluate(points)
    if not (distances[0] > 0.0 > distances[1] and distances[2] > 0.0):
        raise AssertionError(
            f"authored hole/shell/outside signs are wrong: {distances}"
        )

    payload = part.to_esdl()
    imported, minimum, maximum, _scopes = native.SDFEvaluator.from_esdl(payload)
    if not np.allclose(imported.evaluate_exact(points), distances, atol=1e-8, rtol=0):
        raise AssertionError(
            "authored direct compilation differs from ESDL compilation"
        )
    if not np.allclose((minimum, maximum), compiled.bounds, atol=1e-8, rtol=0):
        raise AssertionError("ESDL changed authored object bounds")

    mesh = compiled.mesh(resolution=28)
    vertex_count = len(mesh.vertices) // 3
    if (
        vertex_count == 0
        or len(mesh.face_sizes) == 0
        or len(mesh.loop_starts) != len(mesh.face_sizes)
        or not np.isfinite(mesh.vertices).all()
        or np.min(mesh.face_indices) < 0
        or np.max(mesh.face_indices) >= vertex_count
    ):
        raise AssertionError("authored field produced an invalid or empty native mesh")

    return {
        "distances": distances.tolist(),
        "bounds": compiled.bounds,
        "vertices": vertex_count,
        "faces": len(mesh.face_sizes),
        "esdl_bytes": len(payload),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), sort_keys=True))
    print("EAS3L_NATIVE_MODELING_EXAMPLE: PASS")
