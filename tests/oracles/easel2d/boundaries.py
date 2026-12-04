"""Resolved analytic boundaries and exact distances to exposed line/arc spans.

These values are produced by topology or the validated closed-source constructor.
No display tessellation or SDF samples define containment or distance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .fields import DistanceGuarantee, FieldSample
from .geometry import Arc2, Segment2, Vec2, _scalar, _vector


def length_tolerance(scale: float) -> float:
    return max(1e-9, 1e-10 * scale)


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


@dataclass(frozen=True)
class BoundarySpan:
    source_id: str | None
    role: str
    geometry: Segment2 | Arc2
    parameter_start: float = 0.0
    parameter_end: float = 1.0

    def __post_init__(self):
        if self.source_id is not None and (
            not isinstance(self.source_id, str) or not self.source_id.strip()
        ):
            raise ValueError("boundary source ID must be nonempty or None")
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("boundary role must be nonempty")
        if not isinstance(self.geometry, (Segment2, Arc2)):
            raise ValueError("boundary geometry must be a segment or minor arc")
        for name in ("parameter_start", "parameter_end"):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        if self.parameter_start == self.parameter_end:
            raise ValueError("boundary parameter interval must be nonzero")

    @property
    def start(self) -> Vec2:
        return self.geometry.start

    @property
    def end(self) -> Vec2:
        return self.geometry.end

    @property
    def length(self) -> float:
        if isinstance(self.geometry, Segment2):
            return self.geometry.length
        return self.geometry.radius * abs(self.geometry.sweep)

    def point_at(self, fraction: float) -> Vec2:
        return self.geometry.point_at(fraction)

    def tangent_at(self, fraction: float) -> Vec2:
        if isinstance(self.geometry, Segment2):
            return self.geometry.direction
        return self.geometry.tangent_at(fraction)

    @property
    def curvature(self) -> float:
        if isinstance(self.geometry, Segment2):
            return 0.0
        return (-1.0 if self.geometry.clockwise else 1.0) / self.geometry.radius

    def reversed(self) -> BoundarySpan:
        geometry = (
            Segment2(self.end, self.start)
            if isinstance(self.geometry, Segment2)
            else Arc2(
                self.end, self.start, self.geometry.center, not self.geometry.clockwise
            )
        )
        return BoundarySpan(
            self.source_id,
            self.role,
            geometry,
            self.parameter_end,
            self.parameter_start,
        )

    def trimmed(self, start: float, end: float) -> BoundarySpan:
        geometry = (
            Segment2(self.point_at(start), self.point_at(end))
            if isinstance(self.geometry, Segment2)
            else Arc2(
                self.point_at(start),
                self.point_at(end),
                self.geometry.center,
                self.geometry.clockwise,
            )
        )
        interval = self.parameter_end - self.parameter_start
        return BoundarySpan(
            self.source_id,
            self.role,
            geometry,
            self.parameter_start + interval * start,
            self.parameter_start + interval * end,
        )

    def area_integral(self, origin: Vec2) -> float:
        a = (self.start[0] - origin[0], self.start[1] - origin[1])
        b = (self.end[0] - origin[0], self.end[1] - origin[1])
        if isinstance(self.geometry, Segment2):
            return 0.5 * _cross(a, b)
        center = (
            self.geometry.center[0] - origin[0],
            self.geometry.center[1] - origin[1],
        )
        delta = (b[0] - a[0], b[1] - a[1])
        return 0.5 * (
            _cross(center, delta) + self.geometry.radius**2 * self.geometry.sweep
        )

    def ray_crossings(self, point: Vec2) -> int:
        """Signed +X ray crossings, splitting arcs at their analytic Y extrema."""
        x, y = point
        if isinstance(self.geometry, Segment2):
            a, b = self.start, self.end
            if a[1] <= y < b[1]:
                crossing = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                return int(crossing > x)
            if b[1] <= y < a[1]:
                crossing = b[0] + (y - b[1]) * (a[0] - b[0]) / (a[1] - b[1])
                return -int(crossing > x)
            return 0
        arc = self.geometry
        breaks = [0.0, 1.0]
        for angle in (math.pi / 2, 3 * math.pi / 2):
            progress = (
                (arc.start_angle - angle) % math.tau
                if arc.clockwise
                else (angle - arc.start_angle) % math.tau
            )
            fraction = progress / abs(arc.sweep)
            if 1e-12 < fraction < 1 - 1e-12:
                breaks.append(fraction)
        breaks.sort()
        total = 0
        for start, end in zip(breaks, breaks[1:]):
            a, b = arc.point_at(start), arc.point_at(end)
            upward = a[1] <= y < b[1]
            downward = b[1] <= y < a[1]
            if not (upward or downward):
                continue
            height = (y - arc.center[1]) / arc.radius
            radial_x = arc.radius * math.sqrt(max(0.0, (1 - height) * (1 + height)))
            middle = arc.start_angle + (start + end) * 0.5 * arc.sweep
            crossing = arc.center[0] + (
                radial_x if math.cos(middle) >= 0 else -radial_x
            )
            if crossing > x:
                total += 1 if upward else -1
        return total


@dataclass(frozen=True)
class BoundaryLoop:
    spans: tuple[BoundarySpan, ...]

    def __post_init__(self):
        if not isinstance(self.spans, (tuple, list)) or not self.spans:
            raise ValueError("boundary loop needs spans")
        spans = tuple(self.spans)
        if not all(isinstance(span, BoundarySpan) for span in spans):
            raise ValueError("expected analytic boundary spans")
        tolerance = length_tolerance(max(span.length for span in spans))
        for first, second in zip(spans, (*spans[1:], spans[0]), strict=True):
            if _distance(first.end, second.start) > tolerance:
                raise ValueError("boundary loop is open")
        object.__setattr__(self, "spans", spans)

    @property
    def signed_area(self) -> float:
        # Rebase the Green integral to avoid world-offset cancellation.
        origin = self.spans[0].start
        return math.fsum(span.area_integral(origin) for span in self.spans)

    def reversed(self) -> BoundaryLoop:
        return BoundaryLoop(tuple(span.reversed() for span in reversed(self.spans)))

    def winding_number(self, point: Vec2) -> int:
        point = _vector(point, 2, "query point")
        return sum(span.ray_crossings(point) for span in self.spans)

    def distance(self, point: Vec2) -> float:
        point = _vector(point, 2, "query point")
        return min(span.geometry.distance(point) for span in self.spans)

    def contains(self, point: Vec2) -> bool:
        return self.winding_number(point) != 0


@dataclass(frozen=True)
class BoundaryRegion:
    """Material lies left of each resolved exposed boundary; holes run clockwise."""

    loops: tuple[BoundaryLoop, ...] = ()
    operation_id: str = "profile"

    def __post_init__(self):
        if not isinstance(self.loops, (tuple, list)) or not all(
            isinstance(loop, BoundaryLoop) for loop in self.loops
        ):
            raise ValueError("expected resolved analytic loops")
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("region operation ID must be nonempty")
        object.__setattr__(self, "loops", tuple(self.loops))
        if self.area < -1e-12:
            raise ValueError("region boundary orientation has negative material area")

    @property
    def boundary(self) -> tuple[BoundarySpan, ...]:
        return tuple(span for loop in self.loops for span in loop.spans)

    @property
    def is_empty(self) -> bool:
        return not self.loops

    @property
    def area(self) -> float:
        return math.fsum(loop.signed_area for loop in self.loops)

    @property
    def guarantee(self) -> DistanceGuarantee:
        return DistanceGuarantee.EXACT_DISTANCE

    def contains(self, point: Vec2) -> bool:
        point = _vector(point, 2, "query point")
        return sum(loop.winding_number(point) for loop in self.loops) != 0 or (
            bool(self.loops) and min(loop.distance(point) for loop in self.loops) == 0
        )

    def evaluate(self, point: Vec2) -> FieldSample:
        point = _vector(point, 2, "query point")
        distance = min((loop.distance(point) for loop in self.loops), default=math.inf)
        value = -distance if self.contains(point) else distance
        sources = tuple(
            sorted(
                {span.source_id for span in self.boundary if span.source_id is not None}
            )
        )
        return FieldSample(value, self.guarantee, self.operation_id, sources)

    def evaluate_many(self, points) -> tuple[FieldSample, ...]:
        return tuple(self.evaluate(point) for point in points)
