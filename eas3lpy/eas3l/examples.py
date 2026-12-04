"""An executable standalone 3D boolean example.

Run ``python -m eas3l.examples`` with the Eas3l wheel installed.
The scene passes through the native ESDL encoder and the shared compiler.
"""

def block_boolean_scene():
    """A 4×4×2 block minus a 1×1 through-cutter, as portable scene bytes."""
    from .modeling import box

    return box((4.0, 4.0, 2.0)).difference(box((1.0, 1.0, 4.0))).to_esdl()


def run():
    """Compile, query and mesh the example using native CPU capabilities."""
    import numpy as np
    from . import native

    results = {}
    fixtures = (
        ("block_boolean", block_boolean_scene, ((0, 0, 0), (1.5, 0, 0), (3, 0, 0))),
    )
    for name, build, points in fixtures:
        evaluator, lo, hi, _scopes = native.SDFEvaluator.from_esdl(build())
        distances = evaluator.evaluate_exact(np.array(points, dtype=np.float64))
        if not (distances[0] > 0 > distances[1] and distances[2] > 0):
            raise AssertionError(f"{name}: incorrect compiled field {distances}")
        vertices, indices, starts, totals = native.MarchingCubes(
            evaluator, 28
        ).generate_mesh(np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64))
        if not all(len(values) > 0 for values in (vertices, indices, starts, totals)):
            raise AssertionError(f"{name}: empty generated mesh")
        results[name] = {
            "distances": distances.tolist(),
            "vertices": len(vertices) // 3,
            "faces": len(totals),
        }
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(run(), sort_keys=True))
    print("EAS3L_STANDALONE_EXAMPLES: PASS")
