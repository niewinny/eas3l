"""Analytic reference geometry for Easel, independent of Blender and native code.

Coordinates and lengths are float64 sketch units. Source identity belongs to the
document; these immutable values resolve geometry only. Intersection routines
operate on infinite line/support-circle geometry, not an arrangement or regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Real
import math

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]

_ANGLE_TOL = 1e-10
_LENGTH_ABS_TOL = 1e-12
_LENGTH_REL_TOL = 1e-10


def _scalar(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _vector(value, size: int, name: str) -> tuple:
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must contain {size} coordinates") from error
    if len(values) != size:
        raise ValueError(f"{name} must contain {size} coordinates")
    return tuple(_scalar(item, name) for item in values)


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _mul(a, scalar):
    return tuple(x * scalar for x in a)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(a):
    value = math.hypot(*a)
    if not math.isfinite(value):
        raise ValueError("geometry exceeds the finite numeric range")
    return value


def _unit(a):
    # Scale first so neither subnormal norms nor reciprocals lose the direction.
    scale = max(abs(x) for x in a)
    if scale == 0.0:
        raise ValueError("direction must be nonzero")
    scaled = tuple(x / scale for x in a)
    length = _length(scaled)
    return _vector(tuple(x / length for x in scaled), len(a), "unit direction")


def _length_tol(*lengths):
    """Compare local lengths, so translating geometry does not change tolerance."""
    return max(_LENGTH_ABS_TOL, _LENGTH_REL_TOL * max(abs(x) for x in lengths))


def _fraction(value):
    value = _scalar(value, "curve fraction")
    if not 0.0 <= value <= 1.0:
        raise ValueError("curve fraction must be between zero and one")
    return value


@dataclass(frozen=True)
class RigidPlaneFrame:
    """Right-handed placement; axes must already be unit and perpendicular.

    to_world consumes a 2D point plus optional depth. to_local returns all three
    coordinates (u, v, w), retaining off-plane depth for consumer validation.
    """

    origin: Vec3 = (0.0, 0.0, 0.0)
    x_axis: Vec3 = (1.0, 0.0, 0.0)
    y_axis: Vec3 = (0.0, 1.0, 0.0)

    def __post_init__(self):
        for name in ("origin", "x_axis", "y_axis"):
            object.__setattr__(self, name, _vector(getattr(self, name), 3, name))
        if (
            abs(_length(self.x_axis) - 1.0) > _ANGLE_TOL
            or abs(_length(self.y_axis) - 1.0) > _ANGLE_TOL
            or abs(_dot(self.x_axis, self.y_axis)) > _ANGLE_TOL
        ):
            raise ValueError("plane axes must be orthonormal")

    @property
    def normal(self) -> Vec3:
        return _cross3(self.x_axis, self.y_axis)

    def to_world(self, point: Vec2, depth: float = 0.0) -> Vec3:
        u, v = _vector(point, 2, "local point")
        depth = _scalar(depth, "depth")
        return _vector(
            _add(
                self.origin,
                _add(
                    _mul(self.x_axis, u),
                    _add(_mul(self.y_axis, v), _mul(self.normal, depth)),
                ),
            ),
            3,
            "world point",
        )

    def to_local(self, point: Vec3) -> Vec3:
        delta = _sub(_vector(point, 3, "world point"), self.origin)
        return _vector(
            (
                _dot(delta, self.x_axis),
                _dot(delta, self.y_axis),
                _dot(delta, self.normal),
            ),
            3,
            "local point",
        )

    def ray_hit(self, origin: Vec3, direction: Vec3) -> Vec2 | None:
        """Forward ray hit in (u,v), or None for parallel/behind-plane rays.

        A zero direction is an invalid query. The angular threshold is independent
        of direction magnitude; nearly parallel rays do not produce huge picks.
        """
        origin = _vector(origin, 3, "ray origin")
        direction = _unit(_vector(direction, 3, "ray direction"))
        denominator = _dot(direction, self.normal)
        if abs(denominator) <= _ANGLE_TOL:
            return None
        distance = _dot(_sub(self.origin, origin), self.normal) / denominator
        if distance < 0.0:
            return None
        return self.to_local(_add(origin, _mul(direction, distance)))[:2]


@dataclass(frozen=True)
class RectDomain:
    minimum: Vec2
    maximum: Vec2

    def __post_init__(self):
        object.__setattr__(self, "minimum", _vector(self.minimum, 2, "domain minimum"))
        object.__setattr__(self, "maximum", _vector(self.maximum, 2, "domain maximum"))
        if any(hi <= lo for lo, hi in zip(self.minimum, self.maximum, strict=True)):
            raise ValueError("domain must have positive width and height")
        _length(_sub(self.maximum, self.minimum))

    @property
    def diagonal(self) -> float:
        return _length(_sub(self.maximum, self.minimum))

    def contains(self, point: Vec2) -> bool:
        point = _vector(point, 2, "query point")
        return all(
            lo <= p <= hi
            for p, lo, hi in zip(point, self.minimum, self.maximum, strict=True)
        )


@dataclass(frozen=True)
class Segment2:
    start: Vec2
    end: Vec2

    def __post_init__(self):
        object.__setattr__(self, "start", _vector(self.start, 2, "segment start"))
        object.__setattr__(self, "end", _vector(self.end, 2, "segment end"))
        if self.length == 0.0:
            raise ValueError("segment endpoints must be distinct")

    @property
    def length(self) -> float:
        return _length(_sub(self.end, self.start))

    @property
    def direction(self) -> Vec2:
        return _unit(_sub(self.end, self.start))

    def point_at(self, fraction: float) -> Vec2:
        return _add(self.start, _mul(_sub(self.end, self.start), _fraction(fraction)))

    def closest_point(self, point: Vec2, *, support: bool = False) -> Vec2:
        """Project to the finite span, or its infinite support when requested."""
        point = _vector(point, 2, "query point")
        direction = self.direction
        distance = _dot(_sub(point, self.start), direction)
        if not support:
            distance = min(self.length, max(0.0, distance))
        return _vector(_add(self.start, _mul(direction, distance)), 2, "projection")

    def distance(self, point: Vec2, *, support: bool = False) -> float:
        point = _vector(point, 2, "query point")
        return _length(_sub(point, self.closest_point(point, support=support)))


@dataclass(frozen=True)
class Circle2:
    center: Vec2
    radius: float

    def __post_init__(self):
        object.__setattr__(self, "center", _vector(self.center, 2, "circle center"))
        object.__setattr__(self, "radius", _scalar(self.radius, "circle radius"))
        if self.radius <= 0.0:
            raise ValueError("circle radius must be positive")

    def point_at(self, angle: float) -> Vec2:
        angle = _scalar(angle, "circle angle")
        return _vector(
            _add(
                self.center,
                (self.radius * math.cos(angle), self.radius * math.sin(angle)),
            ),
            2,
            "circle point",
        )

    def distance(self, point: Vec2) -> float:
        """Unsigned distance to the circumference, not the filled-circle SDF."""
        point = _vector(point, 2, "query point")
        return abs(_length(_sub(point, self.center)) - self.radius)


@dataclass(frozen=True)
class Ray2:
    origin: Vec2
    direction: Vec2

    def __post_init__(self):
        object.__setattr__(self, "origin", _vector(self.origin, 2, "ray origin"))
        object.__setattr__(
            self, "direction", _unit(_vector(self.direction, 2, "ray direction"))
        )

    def point_at(self, distance: float) -> Vec2:
        distance = _scalar(distance, "ray distance")
        if distance < 0.0:
            raise ValueError("ray distance must be nonnegative")
        return _vector(
            _add(self.origin, _mul(self.direction, distance)), 2, "ray point"
        )


@dataclass(frozen=True)
class Arc2:
    """Circular minor span including semicircles, with explicit orientation."""

    start: Vec2
    end: Vec2
    center: Vec2
    clockwise: bool

    def __post_init__(self):
        for name in ("start", "end", "center"):
            object.__setattr__(
                self, name, _vector(getattr(self, name), 2, f"arc {name}")
            )
        if not isinstance(self.clockwise, bool):
            raise ValueError("arc clockwise branch must be a boolean")
        radius = self.radius
        end_radius = _length(_sub(self.end, self.center))
        if radius == 0.0 or end_radius == 0.0:
            raise ValueError("arc radius must be positive")
        if abs(radius - end_radius) > _length_tol(radius, end_radius):
            raise ValueError("arc endpoints must lie on the same circle")
        if self.start == self.end or self.sweep == 0.0:
            raise ValueError("arc endpoints must be distinct")
        if abs(self.sweep) > math.pi + _ANGLE_TOL:
            raise ValueError("arc branch must be minor or a semicircle")

    @classmethod
    def from_sagitta(cls, start: Vec2, end: Vec2, height: float) -> Arc2:
        """Signed physical height to the chord's left; positive is clockwise."""
        chord = Segment2(start, end)
        height = _scalar(height, "arc sagitta")
        if height == 0.0 or abs(height) > 0.5 * chord.length:
            raise ValueError(
                "minor-arc sagitta must be nonzero and at most half the chord"
            )
        direction = chord.direction
        left = (-direction[1], direction[0])
        offset = 0.5 * height - (chord.length / 8.0) * (chord.length / height)
        center = _add(chord.point_at(0.5), _mul(left, offset))
        return cls(chord.start, chord.end, center, height > 0.0)

    @property
    def radius(self) -> float:
        return _length(_sub(self.start, self.center))

    @property
    def start_angle(self) -> float:
        radial = _sub(self.start, self.center)
        return math.atan2(radial[1], radial[0])

    @property
    def sweep(self) -> float:
        start = _unit(_sub(self.start, self.center))
        end = _unit(_sub(self.end, self.center))
        sweep = math.atan2(_cross2(start, end), _dot(start, end))
        if self.clockwise and sweep > 0.0:
            sweep -= math.tau
        elif not self.clockwise and sweep < 0.0:
            sweep += math.tau
        return sweep

    def point_at(self, fraction: float) -> Vec2:
        fraction = _fraction(fraction)
        if fraction == 0.0:
            return self.start
        if fraction == 1.0:
            return self.end
        return Circle2(self.center, self.radius).point_at(
            self.start_angle + fraction * self.sweep
        )

    def tangent_at(self, fraction: float) -> Vec2:
        radial = _unit(_sub(self.point_at(fraction), self.center))
        sign = -1.0 if self.clockwise else 1.0
        return (-sign * radial[1], sign * radial[0])

    def contains_angle(self, angle: float) -> bool:
        angle = _scalar(angle, "query angle")
        progress = (
            (self.start_angle - angle) % math.tau
            if self.clockwise
            else (angle - self.start_angle) % math.tau
        )
        # Modulo can turn a tiny negative start error into a value near 2*pi.
        return (
            progress <= abs(self.sweep) + _ANGLE_TOL
            or math.tau - progress <= _ANGLE_TOL
        )

    def contains_point(self, point: Vec2) -> bool:
        point = _vector(point, 2, "query point")
        radial = _sub(point, self.center)
        length = _length(radial)
        return (
            abs(length - self.radius) <= _length_tol(length, self.radius)
            and length > 0.0
            and self.contains_angle(math.atan2(radial[1], radial[0]))
        )

    def distance(self, point: Vec2) -> float:
        """Unsigned distance to this finite span; it has no standalone region sign."""
        point = _vector(point, 2, "query point")
        radial = _sub(point, self.center)
        length = _length(radial)
        if length == 0.0:
            return self.radius
        if self.contains_angle(math.atan2(radial[1], radial[0])):
            return abs(length - self.radius)
        return min(_length(_sub(point, self.start)), _length(_sub(point, self.end)))

    def tangent_extensions(self) -> tuple[Ray2, Ray2]:
        return (
            Ray2(self.start, _mul(self.tangent_at(0.0), -1.0)),
            Ray2(self.end, self.tangent_at(1.0)),
        )


class IntersectionKind(str, Enum):
    NONE = "none"
    POINT = "point"
    TANGENT = "tangent"
    TWO_POINTS = "two_points"
    PARALLEL = "parallel"
    COINCIDENT = "coincident"


@dataclass(frozen=True)
class IntersectionResult:
    kind: IntersectionKind
    points: tuple[Vec2, ...] = ()


def line_line(first: Segment2, second: Segment2) -> IntersectionResult:
    """Intersect infinite supports; finite endpoint intervals are not applied."""
    a, b = first.direction, second.direction
    delta = _sub(second.start, first.start)
    determinant = _cross2(a, b)
    if abs(determinant) <= _ANGLE_TOL:
        kind = (
            IntersectionKind.COINCIDENT
            if abs(_cross2(delta, a)) <= _length_tol(first.length, second.length)
            else IntersectionKind.PARALLEL
        )
        return IntersectionResult(kind)
    distance = _cross2(delta, b) / determinant
    point = _vector(_add(first.start, _mul(a, distance)), 2, "line intersection")
    return IntersectionResult(IntersectionKind.POINT, (point,))


def line_circle(line: Segment2, circle: Circle2) -> IntersectionResult:
    """Intersect infinite line support and full circle; roots follow line direction."""
    direction = line.direction
    delta = _sub(circle.center, line.start)
    signed_perpendicular = _cross2(delta, direction)
    perpendicular = abs(signed_perpendicular)
    tolerance = _length_tol(circle.radius, perpendicular)
    if perpendicular > circle.radius + tolerance:
        return IntersectionResult(IntersectionKind.NONE)
    # Rebase at the circle rather than subtracting a large along-line offset.
    left = (-direction[1], direction[0])
    base = _add(circle.center, _mul(left, signed_perpendicular))
    if abs(perpendicular - circle.radius) <= tolerance:
        return IntersectionResult(
            IntersectionKind.TANGENT, (_vector(base, 2, "tangent intersection"),)
        )
    ratio = perpendicular / circle.radius
    offset = circle.radius * math.sqrt(max(0.0, (1.0 - ratio) * (1.0 + ratio)))
    points = tuple(
        _vector(_add(base, _mul(direction, sign * offset)), 2, "circle intersection")
        for sign in (-1.0, 1.0)
    )
    return IntersectionResult(IntersectionKind.TWO_POINTS, points)


def circle_circle(first: Circle2, second: Circle2) -> IntersectionResult:
    """Intersect full circles; contact/overlap classification uses local scale."""
    delta = _sub(second.center, first.center)
    distance = _length(delta)
    tolerance = _length_tol(first.radius, second.radius, distance)
    if distance <= tolerance and abs(first.radius - second.radius) <= tolerance:
        return IntersectionResult(IntersectionKind.COINCIDENT)
    if distance == 0.0:
        return IntersectionResult(IntersectionKind.NONE)
    if (
        distance > first.radius + second.radius + tolerance
        or distance < abs(first.radius - second.radius) - tolerance
    ):
        return IntersectionResult(IntersectionKind.NONE)
    direction = _unit(delta)
    scale = max(first.radius, second.radius, distance)
    a, b, d = first.radius / scale, second.radius / scale, distance / scale
    along = ((a - b) * (a + b) + d * d) / (2.0 * d)
    base = _add(first.center, _mul(direction, along * scale))
    if (
        abs(distance - (first.radius + second.radius)) <= tolerance
        or abs(distance - abs(first.radius - second.radius)) <= tolerance
    ):
        return IntersectionResult(
            IntersectionKind.TANGENT, (_vector(base, 2, "tangent intersection"),)
        )
    height = scale * math.sqrt(max(0.0, a * a - along * along))
    left = (-direction[1], direction[0])
    points = tuple(
        _vector(_add(base, _mul(left, sign * height)), 2, "circle intersection")
        for sign in (-1.0, 1.0)
    )
    return IntersectionResult(IntersectionKind.TWO_POINTS, tuple(sorted(points)))
