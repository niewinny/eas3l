"""Headless selection, screen-space snapping and drawing state for Easel.

Queries consume an explicit local-to-screen projector. Drawing sessions produce
immutable intents; neither pointer movement nor confirmation edits source data.
Snaps describe possible relationships, never saved constraints by themselves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from numbers import Real

from .document import ArcEntity, CircleEntity, LineEntity, SketchDocument
from .geometry import Arc2, Circle2, Segment2, circle_circle, line_circle, line_line

Vec2 = tuple[float, float]
Projector = Callable[[Vec2], Vec2 | None]


class InteractionError(ValueError):
    """Rejected input/state, with a code a host adapter can inspect."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _number(value, label="number") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InteractionError(
            "INVALID_NUMBER", f"{label} must be a finite real number"
        )
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise InteractionError("INVALID_NUMBER", f"{label} must be finite") from exc
    if not math.isfinite(value):
        raise InteractionError("INVALID_NUMBER", f"{label} must be finite")
    return value


def _point(value) -> Vec2:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise InteractionError("INVALID_POINT", "expected two finite coordinates")
    return (_number(value[0]), _number(value[1]))


def _identifier(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InteractionError("INVALID_ID", "expected a nonempty source ID")
    return value


@dataclass(frozen=True)
class SelectionRef:
    kind: str
    id: str
    subpart: str = ""

    def __post_init__(self):
        if self.kind not in (
            "point",
            "entity",
            "operation",
            "constraint",
            "dimension",
            "boundary",
            "cell",
            "datum",
        ):
            raise InteractionError(
                "INVALID_REFERENCE", "unsupported selection reference kind"
            )
        _identifier(self.id)
        if not isinstance(self.subpart, str):
            raise InteractionError("INVALID_REFERENCE", "subpart must be a string")

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.id, self.subpart)


@dataclass(frozen=True)
class OrderedSelection:
    refs: tuple[SelectionRef, ...] = ()

    def __post_init__(self):
        if not isinstance(self.refs, (tuple, list)) or not all(
            isinstance(ref, SelectionRef) for ref in self.refs
        ):
            raise InteractionError("INVALID_SELECTION", "expected selection references")
        object.__setattr__(self, "refs", tuple(dict.fromkeys(self.refs)))

    def updated(
        self, refs: Iterable[SelectionRef], mode: str = "replace"
    ) -> OrderedSelection:
        incoming = OrderedSelection(tuple(refs)).refs
        if mode == "replace":
            return OrderedSelection(incoming)
        result = list(self.refs)
        if mode not in ("add", "toggle", "remove"):
            raise InteractionError("INVALID_SELECTION_MODE", "unknown selection mode")
        for ref in incoming:
            if ref in result:
                if mode in ("toggle", "remove"):
                    result.remove(ref)
            elif mode in ("add", "toggle"):
                result.append(ref)
        return OrderedSelection(tuple(result))

    def pruned(self, document: SketchDocument) -> OrderedSelection:
        """Remove missing source refs; external operation/constraint IDs stay host-owned."""
        points = {point.id for point in document.points}
        entities = {entity.id for entity in document.entities}
        return OrderedSelection(
            tuple(
                ref
                for ref in self.refs
                if (ref.kind != "point" or ref.id in points)
                and (ref.kind != "entity" or ref.id in entities)
            )
        )

    @property
    def first(self) -> SelectionRef | None:
        return self.refs[0] if self.refs else None


@dataclass(frozen=True)
class ActionAvailability:
    id: str
    enabled: bool
    reason: str = ""


def available_actions(
    document: SketchDocument, selection: OrderedSelection
) -> tuple[ActionAvailability, ...]:
    """Structural compatibility; actual constraints are validated by command solving."""
    refs = selection.refs
    entity_map = {entity.id: entity for entity in document.entities}
    point_ids = {point.id for point in document.points}
    missing = any(
        ref.kind == "point"
        and ref.id not in point_ids
        or ref.kind == "entity"
        and ref.id not in entity_map
        for ref in refs
    )
    points = [ref for ref in refs if ref.kind == "point"]
    entities = [
        entity_map[ref.id]
        for ref in refs
        if ref.kind == "entity" and ref.id in entity_map
    ]
    lines = [entity for entity in entities if isinstance(entity, LineEntity)]
    rounds = [
        entity for entity in entities if isinstance(entity, (CircleEntity, ArcEntity))
    ]
    operations = [ref for ref in refs if ref.kind == "operation"]
    source_only = bool(refs) and len(points) + len(entities) == len(refs)
    pair_points = len(points) == len(refs) == 2
    one_line = len(lines) == len(refs) == 1
    pair_lines = len(lines) == len(refs) == 2
    one_round = len(rounds) == len(refs) == 1
    pair_rounds = len(rounds) == len(refs) == 2
    tangent = False
    if (
        len(entities) == len(refs) == 2
        and all(isinstance(entity, (LineEntity, ArcEntity)) for entity in entities)
        and any(isinstance(entity, ArcEntity) for entity in entities)
    ):
        tangent = bool(
            {entities[0].start, entities[0].end} & {entities[1].start, entities[1].end}
        )
    flags = {
        "MOVE": source_only,
        "ROTATE": source_only,
        "SCALE": source_only,
        "FIX": len(points) == len(refs) and bool(points),
        "COINCIDENT": pair_points,
        "DISTANCE": pair_points,
        "HORIZONTAL": pair_points or one_line,
        "VERTICAL": pair_points or one_line,
        "LINE": pair_points,
        "ARC": pair_points,
        "LENGTH": one_line,
        "ANGLE": one_line or pair_lines,
        "PARALLEL": pair_lines,
        "PERPENDICULAR": pair_lines,
        "COLLINEAR": pair_lines,
        "EQUAL_LENGTH": pair_lines,
        "RADIUS": one_round,
        "DIAMETER": one_round,
        "CONCENTRIC": pair_rounds,
        "EQUAL_RADIUS": pair_rounds,
        "TANGENT": tangent,
        "EDIT_OPERATION": len(operations) == len(refs) == 1,
        "UNION": len(operations) == len(refs) == 2,
        "INTERSECTION": len(operations) == len(refs) == 2,
        "DIFFERENCE": len(operations) == len(refs) == 2,
    }
    reason = (
        "Selection contains a missing source"
        if missing
        else "Choose compatible source geometry"
    )
    return tuple(
        ActionAvailability(
            name, enabled and not missing, "" if enabled and not missing else reason
        )
        for name, enabled in flags.items()
    )


class SnapKind(str, Enum):
    POINT = "POINT"
    CENTER = "CENTER"
    MIDPOINT = "MIDPOINT"
    SEGMENT = "SEGMENT"
    SUPPORT = "SUPPORT"
    ARC = "ARC"
    CIRCLE = "CIRCLE"
    EXTENSION = "EXTENSION"
    INTERSECTION = "INTERSECTION"
    GRID = "GRID"
    TANGENT = "TANGENT"
    GUIDE = "GUIDE"


@dataclass(frozen=True)
class SnapSettings:
    acquire_px: float = 8.0
    release_px: float = 12.0
    grid_step: float | None = None
    enabled_kinds: frozenset[SnapKind] = frozenset(SnapKind)
    priority_band_px: float = 2.0

    def __post_init__(self):
        for name in ("acquire_px", "release_px", "priority_band_px"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if (
            self.acquire_px <= 0
            or self.release_px < self.acquire_px
            or self.priority_band_px <= 0
        ):
            raise InteractionError(
                "INVALID_SNAP_SETTINGS", "invalid acquisition/release radii"
            )
        if self.grid_step is not None:
            object.__setattr__(self, "grid_step", _number(self.grid_step, "grid step"))
            if self.grid_step <= 0:
                raise InteractionError(
                    "INVALID_SNAP_SETTINGS", "grid step must be positive"
                )
        kinds = frozenset(self.enabled_kinds)
        if not all(isinstance(kind, SnapKind) for kind in kinds):
            raise InteractionError("INVALID_SNAP_SETTINGS", "expected SnapKind values")
        object.__setattr__(self, "enabled_kinds", kinds)


@dataclass(frozen=True)
class SnapCandidate:
    kind: SnapKind
    position: Vec2
    reference: SelectionRef
    distance_px: float
    document_id: str
    revision: int
    point_id: str | None = None
    relation: str | None = None
    secondary_reference: SelectionRef | None = None
    branch_hint: Vec2 | None = None
    solution: int = 0

    def __post_init__(self):
        if not isinstance(self.kind, SnapKind) or not isinstance(
            self.reference, SelectionRef
        ):
            raise InteractionError(
                "INVALID_SNAP", "snap needs a typed kind and source reference"
            )
        object.__setattr__(self, "position", _point(self.position))
        object.__setattr__(
            self, "distance_px", _number(self.distance_px, "screen distance")
        )
        if self.distance_px < 0:
            raise InteractionError(
                "INVALID_SNAP", "screen distance must be nonnegative"
            )
        _identifier(self.document_id)
        if type(self.revision) is not int or self.revision < 0:
            raise InteractionError("INVALID_REVISION", "invalid snap revision")
        if self.point_id is not None:
            _identifier(self.point_id)
        if self.relation is not None and not isinstance(self.relation, str):
            raise InteractionError("INVALID_SNAP", "invalid proposed relation")
        if self.secondary_reference is not None and not isinstance(
            self.secondary_reference, SelectionRef
        ):
            raise InteractionError("INVALID_SNAP", "invalid secondary reference")
        if self.branch_hint is not None:
            object.__setattr__(self, "branch_hint", _point(self.branch_hint))
        if type(self.solution) is not int or self.solution < 0:
            raise InteractionError("INVALID_SNAP", "invalid transient solution index")

    @property
    def key(self) -> tuple:
        return (
            self.kind.value,
            self.reference.key,
            self.secondary_reference.key if self.secondary_reference else (),
            self.solution,
        )

    @property
    def shares_point(self) -> bool:
        return self.point_id is not None

    @property
    def hint(self) -> str:
        return f"{self.kind.value.replace('_', ' ').title()}: {self.reference.id}"


_PRIORITY = {
    SnapKind.POINT: 0,
    SnapKind.CENTER: 1,
    SnapKind.INTERSECTION: 2,
    SnapKind.MIDPOINT: 3,
    SnapKind.TANGENT: 4,
    SnapKind.ARC: 5,
    SnapKind.CIRCLE: 5,
    SnapKind.SEGMENT: 5,
    SnapKind.EXTENSION: 6,
    SnapKind.SUPPORT: 7,
    SnapKind.GUIDE: 8,
    SnapKind.GRID: 9,
}


def _project(project: Projector, position: Vec2) -> Vec2 | None:
    result = project(position)
    return None if result is None else _point(result)


def _closest_screen(
    curve: Callable[[float], Vec2], project: Projector, pointer: Vec2, *, periodic=False
) -> tuple[Vec2, float] | None:
    """Bracket and refine an exact curve in screen space, never an SDF/polyline.

    The projector is expected to be a valid view projection. Sampling only finds
    a parameter bracket; returned positions are evaluated on the analytic curve.
    """
    steps = 64 if periodic else 24
    cache = {}

    def measure(t):
        t = t % 1.0 if periodic else min(1.0, max(0.0, t))
        if t not in cache:
            position = _point(curve(t))
            screen = _project(project, position)
            cache[t] = (
                position,
                math.dist(screen, pointer) if screen is not None else math.inf,
            )
        return cache[t]

    samples = [(index / steps, measure(index / steps)[1]) for index in range(steps + 1)]
    best, distance = min(samples, key=lambda item: (item[1], item[0]))
    if not math.isfinite(distance):
        return None
    lower, upper = best - 1.0 / steps, best + 1.0 / steps
    if not periodic:
        lower, upper = max(0.0, lower), min(1.0, upper)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = upper - ratio * (upper - lower), lower + ratio * (upper - lower)
    for _ in range(48):
        if measure(left)[1] <= measure(right)[1]:
            upper, right = right, left
            left = upper - ratio * (upper - lower)
        else:
            lower, left = left, right
            right = lower + ratio * (upper - lower)
    return min(cache.values(), key=lambda item: item[1])


def _line_interval(
    origin: Vec2, direction: Vec2, domain, lower=-math.inf, upper=math.inf
):
    for coordinate in range(2):
        p, d = origin[coordinate], direction[coordinate]
        minimum, maximum = domain.minimum[coordinate], domain.maximum[coordinate]
        if d == 0:
            if not minimum <= p <= maximum:
                return None
        else:
            a, b = (minimum - p) / d, (maximum - p) / d
            lower, upper = max(lower, min(a, b)), min(upper, max(a, b))
            if upper < lower:
                return None
    return (lower, upper)


def _line_curve(origin, direction, interval):
    lower, upper = interval
    return lambda t: (
        origin[0] + direction[0] * (lower + t * (upper - lower)),
        origin[1] + direction[1] * (lower + t * (upper - lower)),
    )


@dataclass(frozen=True)
class _IntersectionCurve:
    reference: SelectionRef
    geometry: Segment2 | Circle2 | Arc2
    line_range: tuple[float, float] | None = None

    def contains(self, point: Vec2) -> bool:
        if isinstance(self.geometry, Arc2):
            return self.geometry.contains_point(point)
        if isinstance(self.geometry, Circle2):
            return True
        direction = self.geometry.direction
        position = sum(
            (point[i] - self.geometry.start[i]) * direction[i] for i in range(2)
        )
        lower, upper = self.line_range
        tolerance = 1e-9 * max(1.0, self.geometry.length)
        return lower - tolerance <= position <= upper + tolerance


def _intersection_points(first: _IntersectionCurve, second: _IntersectionCurve):
    a, b = first.geometry, second.geometry
    if isinstance(a, Segment2) and isinstance(b, Segment2):
        result = line_line(a, b)
    elif isinstance(a, Segment2):
        result = line_circle(a, Circle2(b.center, b.radius))
    elif isinstance(b, Segment2):
        result = line_circle(b, Circle2(a.center, a.radius))
    else:
        result = circle_circle(Circle2(a.center, a.radius), Circle2(b.center, b.radius))
    return tuple(
        point
        for point in result.points
        if first.contains(point) and second.contains(point)
    )


def query_snaps(
    document: SketchDocument,
    pointer_local: Vec2,
    project: Projector,
    *,
    pointer_screen: Vec2 | None = None,
    settings: SnapSettings = SnapSettings(),
    allowed_kinds: Iterable[SnapKind] | None = None,
    exclude_ids: Iterable[str] = (),
    acquired: SnapCandidate | None = None,
    anchor: Vec2 | None = None,
) -> tuple[SnapCandidate, ...]:
    """Rank transient candidates in logical screen pixels.

    Existing endpoints/centres carry point IDs. Derived intersections carry two
    source references plus a branch witness, not a nonexistent authored point.
    Projection may return None for points behind/outside the usable view.
    """
    pointer_local = _point(pointer_local)
    pointer_screen = (
        _point(pointer_screen)
        if pointer_screen is not None
        else _project(project, pointer_local)
    )
    if pointer_screen is None:
        return ()
    allowed = (
        settings.enabled_kinds
        if allowed_kinds is None
        else settings.enabled_kinds & frozenset(allowed_kinds)
    )
    excluded = set(exclude_ids)
    entities = [entity for entity in document.entities if entity.id not in excluded]
    excluded_points = set(excluded)
    for entity in document.entities:
        if entity.id in excluded:
            for attribute in ("start", "end", "center"):
                value = getattr(entity, attribute, None)
                if value is not None:
                    excluded_points.add(value)
    centers = {
        entity.center
        for entity in document.entities
        if isinstance(entity, (CircleEntity, ArcEntity))
    }
    endpoints = {
        getattr(entity, side)
        for entity in document.entities
        if isinstance(entity, (LineEntity, ArcEntity))
        for side in ("start", "end")
    }
    candidates = []
    intersection_curves = []
    need_intersections = SnapKind.INTERSECTION in allowed

    def add(
        kind,
        position,
        reference,
        *,
        point_id=None,
        relation=None,
        secondary=None,
        branch_hint=None,
        solution=0,
        measured=None,
    ):
        if kind not in allowed:
            return
        position = _point(position)
        screen = _project(project, position)
        if screen is None:
            return
        distance = (
            measured if measured is not None else math.dist(screen, pointer_screen)
        )
        candidate = SnapCandidate(
            kind,
            position,
            reference,
            distance,
            document.id,
            document.revision,
            point_id,
            relation,
            secondary,
            branch_hint,
            solution,
        )
        retained = (
            acquired is not None
            and acquired.document_id == document.id
            and acquired.revision == document.revision
            and candidate.key == acquired.key
        )
        if distance <= (settings.release_px if retained else settings.acquire_px):
            candidates.append(candidate)

    def add_curve(kind, curve, reference, relation, *, periodic=False):
        if kind in allowed:
            closest = _closest_screen(curve, project, pointer_screen, periodic=periodic)
            if closest is not None:
                add(kind, closest[0], reference, relation=relation, measured=closest[1])

    for point in sorted(document.points, key=lambda p: p.id):
        if point.id in excluded_points:
            continue
        kind = (
            SnapKind.CENTER
            if point.id in centers and point.id not in endpoints
            else SnapKind.POINT
        )
        add(
            kind,
            point.position,
            SelectionRef(
                "point", point.id, "center" if kind == SnapKind.CENTER else ""
            ),
            point_id=point.id,
        )

    for entity in sorted(entities, key=lambda e: e.id):
        geometry = document.source_geometry(entity.id)
        if isinstance(geometry, Segment2):
            add(
                SnapKind.MIDPOINT,
                geometry.point_at(0.5),
                SelectionRef("entity", entity.id, "midpoint"),
                relation="midpoint",
            )
            add_curve(
                SnapKind.SEGMENT,
                geometry.point_at,
                SelectionRef("entity", entity.id, "line_segment"),
                "point_on_segment",
            )
            interval = (
                _line_interval(geometry.start, geometry.direction, document.domain)
                if allowed
                & {SnapKind.SUPPORT, SnapKind.EXTENSION, SnapKind.INTERSECTION}
                else None
            )
            if interval is not None:
                add_curve(
                    SnapKind.SUPPORT,
                    _line_curve(geometry.start, geometry.direction, interval),
                    SelectionRef("entity", entity.id, "support_line"),
                    "point_on_support",
                )
                if entity.extension == "infinite_support":
                    for side, span in (
                        ("start_extension", (interval[0], min(0.0, interval[1]))),
                        (
                            "end_extension",
                            (max(geometry.length, interval[0]), interval[1]),
                        ),
                    ):
                        if span[0] < span[1]:
                            add_curve(
                                SnapKind.EXTENSION,
                                _line_curve(geometry.start, geometry.direction, span),
                                SelectionRef("entity", entity.id, side),
                                "point_on_support",
                            )
                    if need_intersections:
                        intersection_curves.append(
                            _IntersectionCurve(
                                SelectionRef("entity", entity.id, "support_line"),
                                geometry,
                                interval,
                            )
                        )
                else:
                    if need_intersections:
                        intersection_curves.append(
                            _IntersectionCurve(
                                SelectionRef("entity", entity.id, "line_segment"),
                                geometry,
                                (0.0, geometry.length),
                            )
                        )
        elif isinstance(geometry, Arc2):
            add_curve(
                SnapKind.ARC,
                geometry.point_at,
                SelectionRef("entity", entity.id, "arc_span"),
                "point_on_arc",
            )
            support_circle = Circle2(geometry.center, geometry.radius)
            add_curve(
                SnapKind.SUPPORT,
                lambda t, g=support_circle: g.point_at(t * math.tau),
                SelectionRef("entity", entity.id, "support_circle"),
                "point_on_circle",
                periodic=True,
            )
            if need_intersections:
                intersection_curves.append(
                    _IntersectionCurve(
                        SelectionRef("entity", entity.id, "arc_span"), geometry
                    )
                )
            if entity.extension == "tangent_rays" and allowed & {
                SnapKind.EXTENSION,
                SnapKind.INTERSECTION,
            }:
                for side, ray in zip(
                    ("start_extension", "end_extension"),
                    geometry.tangent_extensions(),
                    strict=True,
                ):
                    interval = _line_interval(
                        ray.origin, ray.direction, document.domain, 0.0
                    )
                    if interval is None:
                        continue
                    add_curve(
                        SnapKind.EXTENSION,
                        _line_curve(ray.origin, ray.direction, interval),
                        SelectionRef("entity", entity.id, side),
                        "point_on_extension",
                    )
                    if need_intersections:
                        line = Segment2(
                            ray.origin, ray.point_at(max(1.0, document.domain.diagonal))
                        )
                        intersection_curves.append(
                            _IntersectionCurve(
                                SelectionRef("entity", entity.id, side), line, interval
                            )
                        )
        else:
            add_curve(
                SnapKind.CIRCLE,
                lambda t, g=geometry: g.point_at(t * math.tau),
                SelectionRef("entity", entity.id, "circle"),
                "point_on_circle",
                periodic=True,
            )
            if need_intersections:
                intersection_curves.append(
                    _IntersectionCurve(
                        SelectionRef("entity", entity.id, "circle"), geometry
                    )
                )
        if (
            anchor is not None
            and SnapKind.TANGENT in allowed
            and isinstance(geometry, (Arc2, Circle2))
        ):
            anchor_point = _point(anchor)
            delta = (
                anchor_point[0] - geometry.center[0],
                anchor_point[1] - geometry.center[1],
            )
            distance = math.hypot(*delta)
            if distance > geometry.radius:
                angle = math.atan2(delta[1], delta[0])
                offset = math.acos(geometry.radius / distance)
                for index, sign in enumerate((-1, 1)):
                    position = Circle2(geometry.center, geometry.radius).point_at(
                        angle + sign * offset
                    )
                    if not isinstance(geometry, Arc2) or geometry.contains_point(
                        position
                    ):
                        add(
                            SnapKind.TANGENT,
                            position,
                            SelectionRef(
                                "entity",
                                entity.id,
                                "arc_span" if isinstance(geometry, Arc2) else "circle",
                            ),
                            relation="tangent",
                            branch_hint=position,
                            solution=index,
                        )

    if SnapKind.INTERSECTION in allowed:
        for index, first in enumerate(intersection_curves):
            for second in intersection_curves[index + 1 :]:
                if first.reference.id == second.reference.id:
                    continue
                for solution, position in enumerate(
                    sorted(_intersection_points(first, second))
                ):
                    if document.domain.contains(position):
                        add(
                            SnapKind.INTERSECTION,
                            position,
                            first.reference,
                            secondary=second.reference,
                            relation="intersection",
                            branch_hint=position,
                            solution=solution,
                        )
    if SnapKind.GRID in allowed and settings.grid_step is not None:
        drawing = document.local_to_drawing(pointer_local)
        step = settings.grid_step
        position = document.drawing_to_local(
            tuple(math.floor(value / step + 0.5) * step for value in drawing)
        )
        add(SnapKind.GRID, position, SelectionRef("datum", "drawing_grid"))
    if anchor is not None and SnapKind.GUIDE in allowed:
        a, p = (
            document.local_to_drawing(_point(anchor)),
            document.local_to_drawing(pointer_local),
        )
        for axis, position in (
            ("horizontal", (p[0], a[1])),
            ("vertical", (a[0], p[1])),
        ):
            add(
                SnapKind.GUIDE,
                document.drawing_to_local(position),
                SelectionRef("datum", "drawing_axes", axis),
                relation=axis,
            )
    candidates.sort(
        key=lambda candidate: (
            int(candidate.distance_px / settings.priority_band_px),
            _PRIORITY[candidate.kind],
            candidate.distance_px,
            candidate.key,
        )
    )
    if (
        acquired is not None
        and acquired.document_id == document.id
        and acquired.revision == document.revision
    ):
        candidates.sort(key=lambda candidate: candidate.key != acquired.key)
    return tuple(candidates)


def cycle_candidate(candidates: tuple, current=None, step: int = 1):
    if type(step) is not int:
        raise InteractionError("INVALID_CYCLE", "cycle step must be an integer")
    if not candidates:
        return None
    index = next(
        (
            i
            for i, candidate in enumerate(candidates)
            if current is not None and candidate.key == current.key
        ),
        None,
    )
    return (
        candidates[(index + step) % len(candidates)]
        if index is not None
        else candidates[0 if step >= 0 else -1]
    )


@dataclass(frozen=True)
class HitResult:
    reference: SelectionRef
    position: Vec2
    distance_px: float

    @property
    def key(self):
        return self.reference.key


def query_hits(
    document: SketchDocument,
    pointer_local: Vec2,
    project: Projector,
    *,
    pointer_screen: Vec2 | None = None,
    radius_px=8.0,
    exclude_ids=(),
    allowed_kinds=("point", "entity"),
) -> tuple[HitResult, ...]:
    """Persistent source handles/spans only; operation fills are added by the host."""
    snaps = query_snaps(
        document,
        pointer_local,
        project,
        pointer_screen=pointer_screen,
        settings=SnapSettings(radius_px, radius_px),
        allowed_kinds=(
            SnapKind.POINT,
            SnapKind.CENTER,
            SnapKind.SEGMENT,
            SnapKind.ARC,
            SnapKind.CIRCLE,
        ),
        exclude_ids=exclude_ids,
    )
    return tuple(
        HitResult(snap.reference, snap.position, snap.distance_px)
        for snap in snaps
        if snap.reference.kind in allowed_kinds
    )


def query_box_points(
    document: SketchDocument, first: Vec2, second: Vec2, project: Projector
) -> tuple[SelectionRef, ...]:
    """Point-handle box selection in screen space, including either drag direction."""
    first, second = _point(first), _point(second)
    lower = tuple(min(a, b) for a, b in zip(first, second, strict=True))
    upper = tuple(max(a, b) for a, b in zip(first, second, strict=True))
    result = []
    for point in document.points:
        screen = _project(project, point.position)
        if screen is not None and all(
            lower[i] <= screen[i] <= upper[i] for i in range(2)
        ):
            result.append(SelectionRef("point", point.id))
    return tuple(result)


class DrawingKind(str, Enum):
    LINE = "LINE"
    RECTANGLE = "RECTANGLE"
    CIRCLE = "CIRCLE"
    ARC = "ARC"


@dataclass(frozen=True)
class DrawingPoint:
    position: Vec2
    point_id: str | None = None
    snap: SnapCandidate | None = None

    def __post_init__(self):
        object.__setattr__(self, "position", _point(self.position))
        if self.point_id is not None:
            _identifier(self.point_id)
        if self.snap is not None and not isinstance(self.snap, SnapCandidate):
            raise InteractionError("INVALID_SNAP", "expected a snap candidate")


@dataclass(frozen=True)
class DrawingIntent:
    kind: DrawingKind
    points: tuple[DrawingPoint, ...]
    parameters: tuple[tuple[str, float], ...]
    observed_document_id: str
    observed_revision: int

    def __post_init__(self):
        try:
            object.__setattr__(self, "kind", DrawingKind(self.kind))
        except (ValueError, TypeError) as exc:
            raise InteractionError("INVALID_TOOL", "unsupported drawing tool") from exc
        if (
            not isinstance(self.points, (tuple, list))
            or len(self.points) != 2
            or not all(isinstance(point, DrawingPoint) for point in self.points)
        ):
            raise InteractionError(
                "INVALID_INTENT", "drawing intent needs two source inputs"
            )
        object.__setattr__(self, "points", tuple(self.points))
        try:
            parameters = tuple(
                (_identifier(name), _number(value)) for name, value in self.parameters
            )
        except (ValueError, TypeError) as exc:
            raise InteractionError(
                "INVALID_INTENT", "invalid drawing parameters"
            ) from exc
        if len({name for name, value in parameters}) != len(parameters):
            raise InteractionError("INVALID_INTENT", "duplicate drawing parameter")
        object.__setattr__(self, "parameters", parameters)
        _identifier(self.observed_document_id)
        if type(self.observed_revision) is not int or self.observed_revision < 0:
            raise InteractionError(
                "INVALID_REVISION", "expected a nonnegative document revision"
            )

    def parameter(self, name: str, default=None):
        return dict(self.parameters).get(name, default)


@dataclass(frozen=True)
class DrawingPreview:
    kind: DrawingKind
    stage: str
    hint: str
    points: tuple[DrawingPoint, ...]
    parameters: tuple[tuple[str, float], ...]
    valid: bool
    diagnostic: str = ""
    intent: DrawingIntent | None = None


class DrawingSession:
    """One drawing operator's local state; confirmation returns data, not an edit.

    LINE and RECTANGLE use two clicks. CIRCLE uses centre/circumference. ARC uses
    endpoints then a physical sagitta. Ordered point preselection fills the same
    stages; Back and Cancel affect this session alone. Numeric lengths use sketch
    millimetres and angles use radians relative to the current drawing datum.
    """

    def __init__(
        self, kind: DrawingKind | str, document: SketchDocument, preselection=()
    ):
        try:
            self.kind = DrawingKind(kind)
        except (ValueError, TypeError) as exc:
            raise InteractionError("INVALID_TOOL", "unsupported drawing tool") from exc
        if not isinstance(document, SketchDocument):
            raise InteractionError("INVALID_DOCUMENT", "expected a sketch document")
        self.document = document
        point_map = {point.id: point for point in document.points}
        accepted = []
        for reference in preselection:
            reference = (
                SelectionRef("point", reference)
                if isinstance(reference, str)
                else reference
            )
            if (
                not isinstance(reference, SelectionRef)
                or reference.kind != "point"
                or reference.id not in point_map
            ):
                raise InteractionError(
                    "INVALID_PRESELECTION",
                    "drawing preselection must reference source points",
                )
            point = point_map[reference.id]
            accepted.append(DrawingPoint(point.position, point.id))
        if len(accepted) > 2:
            raise InteractionError(
                "INVALID_PRESELECTION", "drawing accepts at most two preselected points"
            )
        self._points = tuple(accepted)
        self._cursor = None
        self._numeric = {}
        self._intent = None
        self._cancelled = False

    @property
    def intent(self) -> DrawingIntent | None:
        return self._intent

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def stage(self) -> str:
        if self._cancelled:
            return "CANCELLED"
        if self._intent is not None:
            return "COMPLETE"
        count = len(self._points)
        if self.kind == DrawingKind.ARC:
            return ("FIRST_ENDPOINT", "SECOND_ENDPOINT", "SAGITTA")[count]
        if count == 2:
            return "CONFIRM"
        if self.kind == DrawingKind.CIRCLE:
            return "CENTER" if count == 0 else "RADIUS"
        return "FIRST_POINT" if count == 0 else "SECOND_POINT"

    @property
    def hint(self) -> str:
        return {
            "CANCELLED": "Drawing cancelled",
            "COMPLETE": "Drawing intent ready",
            "FIRST_POINT": "Place the first point",
            "SECOND_POINT": "Place the second point",
            "FIRST_ENDPOINT": "Place the first arc endpoint",
            "SECOND_ENDPOINT": "Place the second arc endpoint",
            "SAGITTA": "Choose arc height and side",
            "CENTER": "Place the circle centre",
            "RADIUS": "Choose the radius",
            "CONFIRM": "Confirm selected inputs",
        }[self.stage]

    def _active(self):
        if self._cancelled or self._intent is not None:
            raise InteractionError(
                "SESSION_FINISHED", "drawing session is already finished"
            )

    def _drawing_point(
        self, position: Vec2, snap: SnapCandidate | None
    ) -> DrawingPoint:
        position = _point(position)
        if snap is None:
            return DrawingPoint(position)
        if not isinstance(snap, SnapCandidate):
            raise InteractionError("INVALID_SNAP", "expected a snap candidate")
        if (
            snap.document_id != self.document.id
            or snap.revision != self.document.revision
        ):
            raise InteractionError(
                "STALE_SNAP", "snap belongs to another document or revision"
            )
        if snap.point_id is not None:
            source = next(
                (point for point in self.document.points if point.id == snap.point_id),
                None,
            )
            if source is None or source.position != snap.position:
                raise InteractionError(
                    "INVALID_SNAP", "shared point snap does not match its source"
                )
        return DrawingPoint(snap.position, snap.point_id, snap)

    def update(
        self, position: Vec2, snap: SnapCandidate | None = None
    ) -> DrawingPreview:
        self._active()
        cursor = self._drawing_point(position, snap)
        self._cursor = cursor
        return self.preview

    def set_numeric(self, name: str, value: float | None) -> DrawingPreview:
        self._active()
        names = {
            DrawingKind.LINE: ("length", "angle"),
            DrawingKind.RECTANGLE: ("width", "height"),
            DrawingKind.CIRCLE: ("radius", "diameter"),
            DrawingKind.ARC: ("sagitta", "radius"),
        }[self.kind]
        if name not in names:
            raise InteractionError(
                "INVALID_NUMERIC_FIELD", "numeric field does not belong to this tool"
            )
        if name == "diameter":
            name, value = "radius", None if value is None else _number(value) / 2.0
        if value is None:
            self._numeric.pop(name, None)
            return self.preview
        value = _number(value, name)
        if name != "angle" and (value == 0 or name != "sagitta" and value < 0):
            raise InteractionError(
                "INVALID_SIZE", "drawing size must be positive; sagitta must be nonzero"
            )
        self._numeric[name] = value
        if self.kind == DrawingKind.ARC:
            self._numeric.pop("radius" if name == "sagitta" else "sagitta", None)
        return self.preview

    @staticmethod
    def _adjusted(point: DrawingPoint, position: Vec2, scale: float) -> DrawingPoint:
        position = _point(position)
        if position == point.position:
            return point
        if point.point_id is not None or point.snap is not None:
            tolerance = max(
                1e-12 * scale,
                4 * max(math.ulp(value) for value in (*position, *point.position)),
            )
            if (
                tolerance < scale * 1e-6
                and math.dist(point.position, position) <= tolerance
            ):
                return point
        # A numerical override that moves a snapped input cannot retain its ID
        # or promise the old proposed relation at the new position.
        return DrawingPoint(position)

    def _computed(self, points=None, cursor=None) -> DrawingIntent | None:
        points = self._points if points is None else points
        cursor = self._cursor if cursor is None else cursor
        if not points:
            return None
        if self.kind == DrawingKind.ARC:
            if len(points) < 2:
                return None
            first, second = points
            chord = Segment2(first.position, second.position)
            middle = chord.point_at(0.5)
            left = (-chord.direction[1], chord.direction[0])
            height = (
                sum((cursor.position[i] - middle[i]) * left[i] for i in range(2))
                if cursor
                else 0.0
            )
            if "sagitta" in self._numeric:
                height = self._numeric["sagitta"]
            elif "radius" in self._numeric:
                radius, half = self._numeric["radius"], chord.length / 2.0
                if radius < half:
                    raise InteractionError(
                        "INVALID_RADIUS", "arc radius must be at least half the chord"
                    )
                root = math.sqrt(radius - half) * math.sqrt(radius + half)
                height = math.copysign(half * (half / (radius + root)), height or 1.0)
            elif cursor is None:
                return None
            arc = Arc2.from_sagitta(first.position, second.position, height)
            parameters = (
                ("sagitta", height),
                ("radius", arc.radius),
                ("clockwise", float(arc.clockwise)),
            )
            final_points = (first, second)
        else:
            first = points[0]
            second = points[1] if len(points) == 2 else cursor
            if second is None:
                if not self._numeric:
                    return None
                second = DrawingPoint(first.position)
            a, b = first.position, second.position
            if self.kind == DrawingKind.LINE:
                delta = (b[0] - a[0], b[1] - a[1])
                length = self._numeric.get("length", math.hypot(*delta))
                angle = self._numeric.get(
                    "angle",
                    math.atan2(delta[1], delta[0]) - self.document.drawing_axis_angle
                    if any(delta)
                    else 0.0,
                )
                if self._numeric:
                    direction = angle + self.document.drawing_axis_angle
                    second = self._adjusted(
                        second,
                        (
                            a[0] + length * math.cos(direction),
                            a[1] + length * math.sin(direction),
                        ),
                        length,
                    )
                line = Segment2(a, second.position)
                parameters = (
                    ("length", line.length),
                    (
                        "angle",
                        math.atan2(line.direction[1], line.direction[0])
                        - self.document.drawing_axis_angle,
                    ),
                    ("axis_angle", self.document.drawing_axis_angle),
                )
            elif self.kind == DrawingKind.RECTANGLE:
                da, db = (
                    self.document.local_to_drawing(a),
                    self.document.local_to_drawing(b),
                )
                width = self._numeric.get("width", abs(db[0] - da[0]))
                height = self._numeric.get("height", abs(db[1] - da[1]))
                if width <= 0 or height <= 0:
                    raise InteractionError(
                        "INVALID_SIZE", "rectangle needs positive width and height"
                    )
                if self._numeric:
                    opposite = (
                        da[0] + math.copysign(width, db[0] - da[0] or 1.0),
                        da[1] + math.copysign(height, db[1] - da[1] or 1.0),
                    )
                    second = self._adjusted(
                        second,
                        self.document.drawing_to_local(opposite),
                        max(width, height),
                    )
                parameters = (
                    ("width", width),
                    ("height", height),
                    ("axis_angle", self.document.drawing_axis_angle),
                )
            else:
                delta = (b[0] - a[0], b[1] - a[1])
                distance = math.hypot(*delta)
                radius = self._numeric.get("radius", distance)
                Circle2(a, radius)
                if "radius" in self._numeric:
                    direction = (
                        math.atan2(delta[1], delta[0])
                        if distance
                        else self.document.drawing_axis_angle
                    )
                    second = self._adjusted(
                        second,
                        (
                            a[0] + radius * math.cos(direction),
                            a[1] + radius * math.sin(direction),
                        ),
                        radius,
                    )
                parameters = (("radius", radius),)
            final_points = (first, second)
        return DrawingIntent(
            self.kind,
            final_points,
            parameters,
            self.document.id,
            self.document.revision,
        )

    def _compute_validated(self, points=None) -> DrawingIntent | None:
        try:
            return self._computed(points)
        except InteractionError:
            raise
        except (ValueError, OverflowError) as exc:
            raise InteractionError("INVALID_DRAWING", str(exc)) from exc

    @property
    def preview(self) -> DrawingPreview:
        if self._intent is not None:
            return DrawingPreview(
                self.kind,
                self.stage,
                self.hint,
                self._intent.points,
                self._intent.parameters,
                True,
                intent=self._intent,
            )
        raw = self._points + ((self._cursor,) if self._cursor is not None else ())
        if self._cancelled:
            return DrawingPreview(self.kind, self.stage, self.hint, (), (), False)
        try:
            intent = self._compute_validated()
        except InteractionError as exc:
            return DrawingPreview(
                self.kind, self.stage, self.hint, raw, (), False, str(exc)
            )
        return DrawingPreview(
            self.kind,
            self.stage,
            self.hint,
            intent.points if intent else raw,
            intent.parameters if intent else (),
            intent is not None,
            intent=intent,
        )

    def confirm(
        self, position: Vec2 | None = None, snap: SnapCandidate | None = None
    ) -> DrawingIntent | None:
        self._active()
        if position is not None or snap is not None:
            self.update(snap.position if position is None else position, snap)
        if len(self._points) < 2:
            if self._cursor is None:
                if len(self._points) == 1 and self.kind != DrawingKind.ARC:
                    intent = self._compute_validated()
                    if intent is not None:
                        self._intent = intent
                        return intent
                raise InteractionError("MISSING_INPUT", "place the next drawing input")
            points = self._points + (self._cursor,)
            if len(points) == 1:
                self._points, self._cursor = points, None
                return None
            if self.kind == DrawingKind.ARC:
                try:
                    Segment2(points[0].position, points[1].position)
                except ValueError as exc:
                    raise InteractionError("INVALID_DRAWING", str(exc)) from exc
                self._points, self._cursor = points, None
                return None
            intent = self._compute_validated(points)
        else:
            intent = self._compute_validated()
        if intent is None:
            raise InteractionError(
                "MISSING_INPUT", "choose the remaining drawing parameter"
            )
        self._intent = intent
        self._points, self._cursor = intent.points, None
        return intent

    def back(self) -> DrawingPreview:
        self._active()
        self._points, self._cursor = self._points[:-1], None
        return self.preview

    def cancel(self) -> None:
        if self._intent is not None:
            raise InteractionError(
                "SESSION_FINISHED", "drawing intent is already complete"
            )
        self._points, self._cursor, self._numeric = (), None, {}
        self._cancelled = True
