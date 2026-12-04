"""Immutable, shared-identity sketch sources for the first Easel foundation.

This source-only schema is deliberately separate from the future complete
constraint/region document. Field graphs are independent reference inputs until
that compiler exists; a saved source cannot contain stale duplicated field
parameters. No solver, region repair or host undo is implied by these records.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import TypeAlias

from .geometry import Arc2, Circle2, RectDomain, RigidPlaneFrame, Segment2

Vec2: TypeAlias = tuple[float, float]


def _id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source IDs must be nonempty strings")
    return value


def _scalar(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("expected a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError("expected a finite real number")
    return result


def _pair(value) -> Vec2:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("expected two coordinates")
    return (_scalar(value[0]), _scalar(value[1]))


def _flag(value: bool) -> None:
    if type(value) is not bool:
        raise ValueError("expected a boolean flag")


def _revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("revision must be a nonnegative integer")


@dataclass(frozen=True)
class Point:
    id: str
    position: Vec2
    role: str = "authored"

    def __post_init__(self):
        _id(self.id)
        object.__setattr__(self, "position", _pair(self.position))
        if self.role not in ("authored", "implicit_center", "auxiliary"):
            raise ValueError("unsupported point role")


@dataclass(frozen=True)
class LineEntity:
    id: str
    start: str
    end: str
    construction: bool = False
    extension: str = "infinite_support"

    def __post_init__(self):
        for value in (self.id, self.start, self.end):
            _id(value)
        _flag(self.construction)
        if self.extension not in ("infinite_support", "none"):
            raise ValueError("unsupported line extension")


@dataclass(frozen=True)
class CircleEntity:
    id: str
    center: str
    radius: float
    construction: bool = False

    def __post_init__(self):
        _id(self.id)
        _id(self.center)
        _flag(self.construction)
        object.__setattr__(self, "radius", _scalar(self.radius))
        if self.radius <= 0:
            raise ValueError("circle radius must be positive")


@dataclass(frozen=True)
class ArcEntity:
    id: str
    start: str
    end: str
    center: str
    clockwise: bool
    construction: bool = False
    extension: str = "tangent_rays"

    def __post_init__(self):
        for value in (self.id, self.start, self.end, self.center):
            _id(value)
        _flag(self.clockwise)
        _flag(self.construction)
        if self.extension not in ("tangent_rays", "none"):
            raise ValueError("unsupported arc extension")


Entity: TypeAlias = LineEntity | CircleEntity | ArcEntity
SourceGeometry: TypeAlias = Segment2 | Circle2 | Arc2


def _resolve(entity: Entity, points: dict[str, Point]) -> SourceGeometry:
    try:
        if isinstance(entity, LineEntity):
            return Segment2(points[entity.start].position, points[entity.end].position)
        if isinstance(entity, CircleEntity):
            return Circle2(points[entity.center].position, entity.radius)
        return Arc2(
            points[entity.start].position,
            points[entity.end].position,
            points[entity.center].position,
            entity.clockwise,
        )
    except KeyError as exc:
        raise ValueError(f"missing point reference: {exc.args[0]}") from exc


@dataclass(frozen=True)
class SketchDocument:
    """One plane's validated source graph; all lengths are millimetres.

    Point and entity IDs share one namespace inside this document. Sketch IDs
    belong to the collection namespace, so two different sketches can use the
    same local source ID. Immutable edits validate before returning a new value.
    """

    id: str
    plane: RigidPlaneFrame
    domain: RectDomain
    points: tuple[Point, ...] = ()
    entities: tuple[Entity, ...] = ()
    drawing_axis_angle: float = 0.0
    revision: int = 0

    def __post_init__(self):
        _id(self.id)
        _revision(self.revision)
        if not isinstance(self.plane, RigidPlaneFrame):
            raise ValueError("expected a rigid sketch plane")
        if not isinstance(self.domain, RectDomain):
            raise ValueError("expected a rectangular sketch domain")
        if not isinstance(self.points, (tuple, list)) or not isinstance(
            self.entities, (tuple, list)
        ):
            raise ValueError("expected point/entity sequences")
        object.__setattr__(self, "points", tuple(self.points))
        object.__setattr__(self, "entities", tuple(self.entities))
        object.__setattr__(self, "drawing_axis_angle", _scalar(self.drawing_axis_angle))
        if not all(isinstance(p, Point) for p in self.points):
            raise ValueError("expected Point records")
        if not all(
            isinstance(e, (LineEntity, CircleEntity, ArcEntity)) for e in self.entities
        ):
            raise ValueError("unsupported source entity")
        ids = [record.id for record in (*self.points, *self.entities)]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate point/entity ID")
        points = {point.id: point for point in self.points}
        for entity in self.entities:
            _resolve(entity, points)

    def source_geometry(self, entity_id: str) -> SourceGeometry:
        for entity in self.entities:
            if entity.id == entity_id:
                return _resolve(entity, {point.id: point for point in self.points})
        raise KeyError(entity_id)

    def moved_point(self, point_id: str, position: Vec2) -> SketchDocument:
        """Move one shared point once; reject resulting invalid source geometry.

        This unconstrained source edit is not a substitute for the future solver
        command. A rejected candidate never mutates this document.
        """
        target = _pair(position)
        if not any(point.id == point_id for point in self.points):
            raise KeyError(point_id)
        if (
            next(point.position for point in self.points if point.id == point_id)
            == target
        ):
            return self
        points = tuple(
            replace(point, position=target) if point.id == point_id else point
            for point in self.points
        )
        return replace(self, points=points, revision=self.revision + 1)

    def placed(self, plane: RigidPlaneFrame) -> SketchDocument:
        """Move the entire sketch by changing its rigid placement."""
        if not isinstance(plane, RigidPlaneFrame):
            raise ValueError("expected a rigid sketch plane")
        return (
            self
            if plane == self.plane
            else replace(self, plane=plane, revision=self.revision + 1)
        )

    def with_drawing_axes(self, angle: float) -> SketchDocument:
        """Change the in-plane input/grid datum without moving any geometry."""
        angle = _scalar(angle)
        return (
            self
            if angle == self.drawing_axis_angle
            else replace(self, drawing_axis_angle=angle, revision=self.revision + 1)
        )

    def drawing_to_local(self, position: Vec2) -> Vec2:
        x, y = _pair(position)
        c, s = math.cos(self.drawing_axis_angle), math.sin(self.drawing_axis_angle)
        return _pair((c * x - s * y, s * x + c * y))

    def local_to_drawing(self, position: Vec2) -> Vec2:
        x, y = _pair(position)
        c, s = math.cos(self.drawing_axis_angle), math.sin(self.drawing_axis_angle)
        return _pair((c * x + s * y, -s * x + c * y))

    def to_packet(self) -> dict:
        entities = []
        for entity in self.entities:
            row = {"id": entity.id, "construction": entity.construction}
            if isinstance(entity, LineEntity):
                row.update(
                    kind="line",
                    start=entity.start,
                    end=entity.end,
                    extension=entity.extension,
                )
            elif isinstance(entity, CircleEntity):
                row.update(kind="circle", center=entity.center, radius=entity.radius)
            else:
                row.update(
                    kind="arc",
                    start=entity.start,
                    end=entity.end,
                    center=entity.center,
                    clockwise=entity.clockwise,
                    extension=entity.extension,
                )
            entities.append(row)
        return {
            "format": "easel.sources",
            "version": 1,
            "units": "mm",
            "id": self.id,
            "revision": self.revision,
            "plane": {
                "origin": list(self.plane.origin),
                "x_axis": list(self.plane.x_axis),
                "y_axis": list(self.plane.y_axis),
            },
            "domain": {
                "minimum": list(self.domain.minimum),
                "maximum": list(self.domain.maximum),
            },
            "drawing_axis_angle": self.drawing_axis_angle,
            "points": [
                {"id": p.id, "position": list(p.position), "role": p.role}
                for p in self.points
            ],
            "entities": entities,
        }

    @classmethod
    def from_packet(cls, packet: dict) -> SketchDocument:
        _keys(
            packet,
            {
                "format",
                "version",
                "units",
                "id",
                "revision",
                "plane",
                "domain",
                "drawing_axis_angle",
                "points",
                "entities",
            },
        )
        _schema(packet, "easel.sources")
        _keys(packet["plane"], {"origin", "x_axis", "y_axis"})
        _keys(packet["domain"], {"minimum", "maximum"})
        if not isinstance(packet["points"], list) or not isinstance(
            packet["entities"], list
        ):
            raise ValueError("points/entities must be packet arrays")
        points = []
        for row in packet["points"]:
            _keys(row, {"id", "position", "role"})
            points.append(Point(**row))
        entities = []
        for row in packet["entities"]:
            if not isinstance(row, dict):
                raise ValueError("expected entity record")
            kind = row.get("kind")
            shapes = {
                "line": (
                    LineEntity,
                    {"id", "start", "end", "construction", "extension"},
                ),
                "circle": (CircleEntity, {"id", "center", "radius", "construction"}),
                "arc": (
                    ArcEntity,
                    {
                        "id",
                        "start",
                        "end",
                        "center",
                        "clockwise",
                        "construction",
                        "extension",
                    },
                ),
            }
            if not isinstance(kind, str) or kind not in shapes:
                raise ValueError("unsupported source entity kind")
            factory, keys = shapes[kind]
            _keys(row, keys | {"kind"})
            entities.append(factory(**{key: row[key] for key in keys}))
        return cls(
            id=packet["id"],
            revision=packet["revision"],
            plane=RigidPlaneFrame(**packet["plane"]),
            domain=RectDomain(**packet["domain"]),
            drawing_axis_angle=packet["drawing_axis_angle"],
            points=tuple(points),
            entities=tuple(entities),
        )

    def to_json(self) -> str:
        return _dump(self.to_packet())

    @classmethod
    def from_json(cls, text: str) -> SketchDocument:
        return cls.from_packet(_load(text))


@dataclass(frozen=True)
class SketchCollection:
    """Independent sketch documents plus active-sketch session selection."""

    sketches: tuple[SketchDocument, ...] = ()
    active_sketch_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.sketches, (tuple, list)):
            raise ValueError("expected a sketch sequence")
        object.__setattr__(self, "sketches", tuple(self.sketches))
        if not all(isinstance(s, SketchDocument) for s in self.sketches):
            raise ValueError("expected sketch documents")
        ids = [sketch.id for sketch in self.sketches]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sketch ID")
        if self.active_sketch_id is not None:
            _id(self.active_sketch_id)
            if self.active_sketch_id not in ids:
                raise ValueError("active sketch reference is missing")

    def activate(self, sketch_id: str | None) -> SketchCollection:
        return replace(self, active_sketch_id=sketch_id)

    def with_sketch(self, sketch: SketchDocument) -> SketchCollection:
        if not isinstance(sketch, SketchDocument):
            raise ValueError("expected sketch document")
        if any(s.id == sketch.id for s in self.sketches):
            return replace(
                self,
                sketches=tuple(
                    sketch if s.id == sketch.id else s for s in self.sketches
                ),
            )
        return replace(self, sketches=(*self.sketches, sketch))

    def to_packet(self) -> dict:
        return {
            "format": "easel.collection.sources",
            "version": 1,
            "units": "mm",
            "active_sketch_id": self.active_sketch_id,
            "sketches": [s.to_packet() for s in self.sketches],
        }

    @classmethod
    def from_packet(cls, packet: dict) -> SketchCollection:
        _keys(packet, {"format", "version", "units", "active_sketch_id", "sketches"})
        _schema(packet, "easel.collection.sources")
        if not isinstance(packet["sketches"], list):
            raise ValueError("sketches must be a packet array")
        return cls(
            tuple(SketchDocument.from_packet(s) for s in packet["sketches"]),
            packet["active_sketch_id"],
        )

    def to_json(self) -> str:
        return _dump(self.to_packet())

    @classmethod
    def from_json(cls, text: str) -> SketchCollection:
        return cls.from_packet(_load(text))


def _keys(record, expected: set[str]) -> None:
    if not isinstance(record, dict) or set(record) != expected:
        raise ValueError("unexpected or missing source packet fields")


def _schema(packet: dict, name: str) -> None:
    if (
        packet["format"] != name
        or type(packet["version"]) is not int
        or packet["version"] != 1
    ):
        raise ValueError("unsupported source packet schema")
    if packet["units"] != "mm":
        raise ValueError("source packet lengths must be millimetres")


def _dump(packet: dict) -> str:
    return json.dumps(
        packet,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _load(text: str) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)
