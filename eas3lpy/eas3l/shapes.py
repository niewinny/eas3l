"""The front door: everything ``from eas3l import *`` gives a script.

Sizes are plain numbers in your own units. A shape starts centred on the origin, with
its axis on Z. Shapes are immutable values: ``-``, ``+`` and ``&`` and every method return
a new one. ``Pos(x, y, z) * shape`` places a shape, and the kernel validates all of it
when the shape is first compiled. See docs/api.md in the kernel's folder.

These names only write descriptions, so importing and calling them loads no native code.
"""

from dataclasses import dataclass, field
from functools import reduce
import math

from .modeling import Shape, _named_profile, box, cylinder, primitive, source, sphere
from .sources import lathe, screw, spring, tube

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

# A source keeps these in its controls, where a primitive takes them directly.
_CONTROLS = frozenset(
    {
        "rounding",
        "profile",
        "chamfer_smooth",
        "bevel",
        "bevel_profile",
        "bevel_chamfer_smooth",
        "taper",
        "draft_angle",
        "profile_rounding",
    }
)
# A path point's kind in the kernel's PathSpec.
_SMOOTH_POINT, _CORNER_POINT = 0, 1


def _source_settings(settings):
    """A source takes the same edge settings as a primitive."""
    controls = {
        name: _named_profile(value) if name.endswith("profile") else value
        for name, value in settings.items()
        if name in _CONTROLS
    }
    others = {name: value for name, value in settings.items() if name not in _CONTROLS}
    return {"controls": controls, **others} if controls else others


def _per_point(value, count):
    """One number for every point, or one for each."""
    return (value,) * count if isinstance(value, (int, float)) else value


def _positive(**sizes):
    """A source clamps a bad size so an editor keeps drawing; a script should hear of it."""
    for name, value in sizes.items():
        if not value > 0:
            raise ValueError(f"{name} must be positive, not {value!r}")


def Box(x, y, z, **settings):
    """A box of full side lengths. ``rounding=`` rounds its edges."""
    return box((x, y, z), **settings)


def Sphere(radius, **settings):
    """A sphere."""
    return sphere(radius, **settings)


def Cylinder(radius, height, **settings):
    """A cylinder along Z of full ``height``. ``rounding=`` rounds its rims."""
    return cylinder(radius, height, **settings)


def Cone(radius, height, top=0.0, **settings):
    """A cone along Z, ``radius`` at the bottom. ``top`` is the top's share of it, 0 to 1."""
    size = (2 * radius, 2 * radius, height)
    return primitive("CONE", size=size, shape_param=top, **settings)


def Torus(major, minor, **settings):
    """A ring around Z: ``major`` reaches the middle of the tube, ``minor`` is its radius."""
    if minor > major:
        # The kernel would quietly build a thinner tube with the same reach.
        raise ValueError("a Torus needs its minor radius no larger than its major")
    reach = major + minor
    # The kernel's torus turns about local Y; every other round shape here stands on Z.
    return primitive(
        "TORUS", half_extents=(reach, minor, reach), matrix=_turn(0, 90), **settings
    )


def Capsule(radius, height, **settings):
    """A capsule along Z, ``height`` from tip to tip: at least twice the radius."""
    return primitive("CAPSULE", size=(2 * radius, 2 * radius, height), **settings)


def Prism(radius, height, sides=6, **settings):
    """A regular polygon along Z, its corners on ``radius``, one flat side facing +X."""
    if sides != int(sides) or sides < 3:
        raise ValueError("a Prism needs a whole number of sides, 3 or more")
    if sides == 3:
        # The kernel's triangle fills its box, apex on -X. This box makes it equilateral,
        # and the move puts its centre, not its box's, on the origin.
        half = (0.75 * radius, math.sqrt(3.0) / 2.0 * radius, height / 2.0)
        triangle = primitive("PRISM", half_extents=half, shape_param=3, **settings)
        return triangle.translated((-radius / 4.0, 0.0, 0.0))
    size = (2 * radius, 2 * radius, height)
    return primitive("PRISM", size=size, shape_param=sides, **settings)


def Trapezoid(x, y, height, top=0.5, **settings):
    """A box frustum along Z, ``x`` by ``y`` at the bottom. ``top`` is the top's share, 0 to 1."""
    return primitive("TRAPEZOID", size=(x, y, height), shape_param=top, **settings)


def Oblong(x, y, height, bevel=None, **settings):
    """A slot along Z. ``bevel`` rounds its upright edges: by default its ends are round."""
    bevel = min(x, y) / 2.0 if bevel is None else bevel
    return primitive("OBLONG", size=(x, y, height), bevel=bevel, **settings)


def Ellipsoid(x, y, z, **settings):
    """An ellipsoid of full axis lengths."""
    _positive(x=x, y=y, z=z)
    half = (x / 2.0, y / 2.0, z / 2.0)
    return source(
        {
            "input": {"kind": "ELLIPSOID", "half_extents": half},
            **_source_settings(settings),
        }
    )


def Polygon(points, depth, radii=0.0, **settings):
    """``(x, y)`` corners extruded along Z, ``depth`` in all.

    ``radii`` fillets the corners: one number for all, or one per corner. ``rounding=``
    rounds the two caps.
    """
    points = tuple(points)
    if len(points) < 3:
        raise ValueError("a Polygon needs at least three corners")
    _positive(depth=depth)
    specification = {
        "kind": "NGON",
        "points": points,
        "radii": _per_point(radii, len(points)),
        "half_depth": depth / 2.0,
    }
    return source({"input": specification, **_source_settings(settings)})


def Lathe(points, radii=0.0, **settings):
    """A closed outline of ``(radius, z)`` corners turned once around Z.

    ``radii`` fillets the corners: one number for all, or one per corner.
    """
    points = tuple((radius, 0.0, z) for radius, z in points)
    if len(points) < 3:
        raise ValueError("a Lathe needs at least three corners")
    if any(point[0] < 0 for point in points):
        raise ValueError("a Lathe's outline stays on the positive side of its axis")
    path = {
        "points": points,
        "kinds": (_CORNER_POINT,) * len(points),
        "roundings": _per_point(radii, len(points)),
        "cyclic": True,
    }
    return lathe(path, **_source_settings(settings))


def Tube(points, radius, smooth=False, closed=False, **settings):
    """A round tube along ``(x, y, z)`` points: straight runs, or a curve if ``smooth``."""
    points = tuple(points)
    if len(points) < 2:
        raise ValueError("a Tube needs at least two points")
    _positive(radius=radius)
    kind = _SMOOTH_POINT if smooth else _CORNER_POINT
    path = {"points": points, "kinds": (kind,) * len(points), "cyclic": closed}
    return tube(path, radius, **_source_settings(settings))


def Spring(radius, pitch, turns, wire, **settings):
    """A coil around Z, centred: ``pitch`` rises per turn, ``wire`` is the wire's radius."""
    _positive(radius=radius, pitch=pitch, turns=turns, wire=wire)
    return spring(radius, pitch, turns, wire, **_source_settings(settings))


def Screw(radius, thread, pitch, length, bevel=0.0, **settings):
    """A threaded rod along Z: ``radius`` of its core, ``thread`` the depth outside it."""
    _positive(radius=radius, thread=thread, pitch=pitch, length=length)
    return screw(
        radius, thread, pitch, length, bevel=bevel, **_source_settings(settings)
    )


def _product(a, b):
    """Two column-major matrices, ``b`` applied first."""
    return tuple(
        sum(a[row + 4 * k] * b[k + 4 * column] for k in range(4))
        for column in range(4)
        for row in range(4)
    )


@dataclass(frozen=True, eq=False, slots=True)
class Placement:
    """Where a shape goes: ``placement * shape``, and ``a * b`` places by ``b`` and then ``a``.

    ``Pos``, ``Rot`` and their products are one rigid move, with a ``matrix`` a modifier's
    ``frame=`` can read. ``Locations``, ``GridLocations`` and ``PolarLocations`` make copies.
    """

    _place: object = field(repr=False)
    matrix: tuple | None = None

    def __mul__(self, other):
        if isinstance(other, Shape):
            return self._place(other)
        if isinstance(other, Placement):
            matrix = None
            if self.matrix is not None and other.matrix is not None:
                matrix = _product(self.matrix, other.matrix)
            return Placement(lambda shape: self._place(other._place(shape)), matrix)
        return NotImplemented


def _move(matrix):
    return Placement(lambda shape: shape.transformed(matrix), matrix)


def _translation(x, y, z):
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0)


def _cos_sin(degrees):
    """Exact at quarter turns, so ``Rot(z=90)`` brings no 6e-17 into the field."""
    if degrees % 90 == 0:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[
            int(degrees // 90) % 4
        ]
    radians = math.radians(degrees)
    return math.cos(radians), math.sin(radians)


def _turn(axis, degrees):
    """A column-major turn about one axis, 0 for X, 1 for Y, 2 for Z."""
    cosine, sine = _cos_sin(degrees)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    matrix = list(_translation(0.0, 0.0, 0.0))
    matrix[a * 5] = matrix[b * 5] = cosine
    matrix[a * 4 + b], matrix[b * 4 + a] = sine, -sine
    return tuple(matrix)


def Pos(x=0.0, y=0.0, z=0.0):
    """A move: ``Pos(1, 2, 3) * shape``."""
    return _move(_translation(float(x), float(y), float(z)))


def Rot(x=0.0, y=0.0, z=0.0):
    """A turn in degrees, about the X axis, then Y, then Z."""
    return _move(_product(_turn(2, z), _product(_turn(1, y), _turn(0, x))))


def _copies(matrices):
    """A union of the copies. Each costs one of the kernel's 256 primitive records."""
    return Placement(
        lambda shape: reduce(Shape.union, (shape.transformed(m) for m in matrices))
    )


def Locations(*points):
    """A copy at each ``(x, y)`` or ``(x, y, z)`` point."""
    if not points:
        raise ValueError("Locations needs at least one point")
    return _copies(tuple(Pos(*point).matrix for point in points))


def GridLocations(x_spacing, y_spacing, x_count, y_count):
    """A grid of copies on the XY plane, centred on the origin.

    This is the kernel's complete-field Array, so a large grid costs one set of primitive
    records and is limited only by the 4,096 instructions the expanded field may take.
    """
    if x_count < 1 or y_count < 1:
        raise ValueError("a grid needs at least one copy each way")

    def place(shape):
        if x_count > 1:
            shape = shape.array(x_count, (x_spacing, 0.0, 0.0))
        if y_count > 1:
            shape = shape.array(y_count, (0.0, y_spacing, 0.0))
        return shape.translated(
            (-x_spacing * (x_count - 1) / 2.0, -y_spacing * (y_count - 1) / 2.0, 0.0)
        )

    return Placement(place)


def PolarLocations(radius, count, start=0.0, rotate=True):
    """Copies evenly around a circle on the XY plane, the first ``start`` degrees from +X.

    Each copy turns with the circle unless ``rotate`` is false.
    """
    if count < 1:
        raise ValueError("a circle of copies needs at least one")

    def matrix(index):
        angle = start + 360.0 * index / count
        cosine, sine = _cos_sin(angle)
        offset = _translation(radius * cosine, radius * sine, 0.0)
        return _product(offset, _turn(2, angle)) if rotate else offset

    return _copies(tuple(matrix(index) for index in range(count)))
