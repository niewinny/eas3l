"""Model signed distance fields in Python with the Eas3l kernel.

    from eas3l import Box, Cylinder

    plate = Box(40, 30, 6) - Cylinder(5, 12)
    plate.export("plate.stl")

Shape descriptions are pure Python. Compilation, field queries and meshing
load the compiled kernel from the same wheel the first time they need it.
"""

# ruff: noqa: F403, F405

from ._version import VERSION as __version__  # noqa: F401

__all__ = (
    "Shape",
    "Box",
    "Sphere",
    "Cylinder",
    "Cone",
    "Torus",
    "Capsule",
    "Prism",
    "Trapezoid",
    "Oblong",
    "Ellipsoid",
    "Polygon",
    "Lathe",
    "Tube",
    "Spring",
    "Screw",
    "Pos",
    "Rot",
    "Locations",
    "GridLocations",
    "PolarLocations",
)

TYPE_CHECKING = False
if TYPE_CHECKING:
    from .shapes import *


def __getattr__(name):
    if name == "GPURenderer":
        from .native import _backend

        return _backend().GPURenderer
    if name in __all__:
        from . import shapes

        return getattr(shapes, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *__all__})
