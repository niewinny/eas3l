"""Persistent constraint records and frontend-independent reference validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from numbers import Real

from .document import ArcEntity, CircleEntity, LineEntity, SketchDocument


class ConstraintValidationError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class ConstraintKind(str, Enum):
    FIXED_POINT = "FIXED_POINT"
    COINCIDENT = "COINCIDENT"
    HORIZONTAL = "HORIZONTAL"
    VERTICAL = "VERTICAL"
    POINT_ON_LINE = "POINT_ON_LINE"
    POINT_ON_SEGMENT = "POINT_ON_SEGMENT"
    POINT_ON_CIRCLE = "POINT_ON_CIRCLE"
    POINT_ON_ARC = "POINT_ON_ARC"
    PARALLEL = "PARALLEL"
    PERPENDICULAR = "PERPENDICULAR"
    COLLINEAR = "COLLINEAR"
    DISTANCE = "DISTANCE"
    LENGTH = "LENGTH"
    HORIZONTAL_DISTANCE = "HORIZONTAL_DISTANCE"
    VERTICAL_DISTANCE = "VERTICAL_DISTANCE"
    SIGNED_OFFSET = "SIGNED_OFFSET"
    ANGLE = "ANGLE"
    RADIUS = "RADIUS"
    DIAMETER = "DIAMETER"
    EQUAL_LENGTH = "EQUAL_LENGTH"
    EQUAL_RADIUS = "EQUAL_RADIUS"
    MIDPOINT = "MIDPOINT"
    CONCENTRIC = "CONCENTRIC"
    TANGENT = "TANGENT"


class ConstraintMode(str, Enum):
    DRIVING = "DRIVING"
    REFERENCE = "REFERENCE"


class ConstraintProvenance(str, Enum):
    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"
    INTRINSIC = "INTRINSIC"


_DIMENSIONS = frozenset(
    {
        ConstraintKind.DISTANCE,
        ConstraintKind.LENGTH,
        ConstraintKind.HORIZONTAL_DISTANCE,
        ConstraintKind.VERTICAL_DISTANCE,
        ConstraintKind.SIGNED_OFFSET,
        ConstraintKind.ANGLE,
        ConstraintKind.RADIUS,
        ConstraintKind.DIAMETER,
    }
)
_ARITIES = {kind: (2,) for kind in ConstraintKind}
_ARITIES.update(
    {
        ConstraintKind.FIXED_POINT: (1,),
        ConstraintKind.LENGTH: (1,),
        ConstraintKind.RADIUS: (1,),
        ConstraintKind.DIAMETER: (1,),
        ConstraintKind.HORIZONTAL: (1, 2),
        ConstraintKind.VERTICAL: (1, 2),
        ConstraintKind.ANGLE: (1, 2),
        ConstraintKind.MIDPOINT: (2, 3),
        ConstraintKind.TANGENT: (2, 3),
    }
)


def _id(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConstraintValidationError(
            "INVALID_ID", "constraint references require nonempty string IDs"
        )
    return value


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConstraintValidationError(
            "INVALID_NUMBER", "constraint parameters must be finite numbers"
        )
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ConstraintValidationError(
            "INVALID_NUMBER", "constraint parameter is out of range"
        ) from exc
    if not math.isfinite(result):
        raise ConstraintValidationError(
            "INVALID_NUMBER", "constraint parameters must be finite"
        )
    return result


@dataclass(frozen=True)
class Constraint:
    """A relation on persistent source IDs, not transient arrangement indices.

    Fixed points use datum=(x,y). For two arcs tangent datum=(+1,) or (-1,)
    preserves a parallel/antiparallel radius branch. datum_angle rotates axes
    for horizontal/vertical relations and one-line angles, in radians.
    """

    id: str
    kind: ConstraintKind
    references: tuple[str, ...]
    value: float | None = None
    mode: ConstraintMode = ConstraintMode.DRIVING
    provenance: ConstraintProvenance = ConstraintProvenance.EXPLICIT
    datum: tuple[float, ...] = ()
    datum_angle: float = 0.0

    def __post_init__(self):
        _id(self.id)
        if (
            not isinstance(self.kind, ConstraintKind)
            or not isinstance(self.mode, ConstraintMode)
            or not isinstance(self.provenance, ConstraintProvenance)
        ):
            raise ConstraintValidationError(
                "INVALID_KIND", "kind, mode and provenance must use their enums"
            )
        if not isinstance(self.references, (tuple, list)) or not isinstance(
            self.datum, (tuple, list)
        ):
            raise ConstraintValidationError(
                "INVALID_REFERENCES", "references and datum must be sequences"
            )
        references = tuple(_id(item) for item in self.references)
        datum = tuple(_number(item) for item in self.datum)
        value = None if self.value is None else _number(self.value)
        if len(references) not in _ARITIES[self.kind]:
            raise ConstraintValidationError(
                "INVALID_ARITY", f"wrong reference count for {self.kind.value}"
            )
        if self.mode == ConstraintMode.REFERENCE and self.kind not in _DIMENSIONS:
            raise ConstraintValidationError(
                "INVALID_MODE", "only dimensions support reference mode"
            )
        if self.kind in _DIMENSIONS:
            if self.mode == ConstraintMode.DRIVING and value is None:
                raise ConstraintValidationError(
                    "MISSING_VALUE", "driving dimensions need a value"
                )
        elif value is not None:
            raise ConstraintValidationError(
                "UNEXPECTED_VALUE", "this relation has no scalar dimension"
            )
        if value is not None:
            if (
                self.kind
                in (
                    ConstraintKind.LENGTH,
                    ConstraintKind.RADIUS,
                    ConstraintKind.DIAMETER,
                )
                and value <= 0
            ):
                raise ConstraintValidationError(
                    "INVALID_SIZE", "length, radius and diameter must be positive"
                )
            if self.kind == ConstraintKind.DISTANCE and value < 0:
                raise ConstraintValidationError(
                    "INVALID_SIZE", "point distance cannot be negative"
                )
            if self.kind == ConstraintKind.ANGLE and not -math.pi <= value <= math.pi:
                raise ConstraintValidationError(
                    "INVALID_BRANCH", "oriented angle must be between -pi and pi"
                )
        if self.kind == ConstraintKind.FIXED_POINT:
            if len(datum) != 2:
                raise ConstraintValidationError(
                    "INVALID_DATUM", "fixed point needs datum=(x,y)"
                )
        elif self.kind == ConstraintKind.TANGENT:
            if datum and (len(datum) != 1 or datum[0] not in (-1.0, 1.0)):
                raise ConstraintValidationError(
                    "INVALID_DATUM", "arc tangency branch must be +1 or -1"
                )
        elif datum:
            raise ConstraintValidationError(
                "INVALID_DATUM", "unexpected constraint datum"
            )
        object.__setattr__(self, "references", references)
        object.__setattr__(self, "datum", datum)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "datum_angle", _number(self.datum_angle))

    def to_packet(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "references": list(self.references),
            "value": self.value,
            "mode": self.mode.value,
            "provenance": self.provenance.value,
            "datum": list(self.datum),
            "datum_angle": self.datum_angle,
        }

    @classmethod
    def from_packet(cls, packet: dict) -> Constraint:
        keys = {
            "id",
            "kind",
            "references",
            "value",
            "mode",
            "provenance",
            "datum",
            "datum_angle",
        }
        if not isinstance(packet, dict) or set(packet) != keys:
            raise ConstraintValidationError(
                "INVALID_PACKET", "unexpected or missing constraint fields"
            )
        try:
            kind = ConstraintKind(packet["kind"])
            mode = ConstraintMode(packet["mode"])
            provenance = ConstraintProvenance(packet["provenance"])
        except (ValueError, TypeError) as exc:
            raise ConstraintValidationError(
                "INVALID_KIND", "unknown kind, mode or provenance"
            ) from exc
        return cls(
            packet["id"],
            kind,
            packet["references"],
            packet["value"],
            mode,
            provenance,
            packet["datum"],
            packet["datum_angle"],
        )


def _shared_tangent_point(constraint: Constraint, entities: dict) -> str:
    a, b = (entities[reference] for reference in constraint.references[:2])
    if (
        not isinstance(a, (LineEntity, ArcEntity))
        or not isinstance(b, (LineEntity, ArcEntity))
        or not any(isinstance(entity, ArcEntity) for entity in (a, b))
    ):
        raise ConstraintValidationError(
            "UNSUPPORTED_TANGENCY",
            "tangency requires line/arc or arc/arc with a shared endpoint",
        )
    shared = {a.start, a.end} & {b.start, b.end}
    if len(constraint.references) == 3:
        point = constraint.references[2]
        if point not in shared:
            raise ConstraintValidationError(
                "MISSING_SHARED_ENDPOINT",
                "tangent point must be shared by both entities",
            )
        return point
    if len(shared) != 1:
        raise ConstraintValidationError(
            "AMBIGUOUS_TANGENCY", "select exactly one shared tangent endpoint"
        )
    return next(iter(shared))


def validate_constraints(
    document: SketchDocument, constraints
) -> tuple[Constraint, ...]:
    """Validate saved references without loading NumPy or changing geometry."""
    if not isinstance(document, SketchDocument):
        raise ConstraintValidationError("INVALID_DOCUMENT", "expected a SketchDocument")
    try:
        constraints = tuple(constraints)
    except TypeError as exc:
        raise ConstraintValidationError(
            "INVALID_CONSTRAINTS", "expected constraint records"
        ) from exc
    if not all(isinstance(item, Constraint) for item in constraints):
        raise ConstraintValidationError(
            "INVALID_CONSTRAINTS", "expected Constraint records"
        )
    if len({item.id for item in constraints}) != len(constraints):
        raise ConstraintValidationError("DUPLICATE_ID", "duplicate constraint ID")
    points = {point.id: point for point in document.points}
    entities = {entity.id: entity for entity in document.entities}

    def require(reference, expected):
        record = (
            points.get(reference) if expected == "point" else entities.get(reference)
        )
        valid = record is not None
        if expected == "line":
            valid = isinstance(record, LineEntity)
        elif expected == "round":
            valid = isinstance(record, (CircleEntity, ArcEntity))
        elif expected == "arc":
            valid = isinstance(record, ArcEntity)
        if not valid:
            raise ConstraintValidationError(
                "INVALID_REFERENCE", f"{reference!r} must reference a {expected}"
            )

    for constraint in constraints:
        kind, refs = constraint.kind, constraint.references
        for reference in refs:
            if reference not in points and reference not in entities:
                raise ConstraintValidationError(
                    "MISSING_REFERENCE", f"missing source {reference!r}"
                )
        if kind == ConstraintKind.FIXED_POINT:
            require(refs[0], "point")
        elif kind in (
            ConstraintKind.COINCIDENT,
            ConstraintKind.DISTANCE,
            ConstraintKind.HORIZONTAL_DISTANCE,
            ConstraintKind.VERTICAL_DISTANCE,
        ):
            for reference in refs:
                require(reference, "point")
        elif kind in (ConstraintKind.HORIZONTAL, ConstraintKind.VERTICAL):
            for reference in refs:
                require(reference, "line" if len(refs) == 1 else "point")
        elif kind in (
            ConstraintKind.PARALLEL,
            ConstraintKind.PERPENDICULAR,
            ConstraintKind.COLLINEAR,
            ConstraintKind.EQUAL_LENGTH,
            ConstraintKind.LENGTH,
            ConstraintKind.ANGLE,
        ):
            for reference in refs:
                require(reference, "line")
        elif kind in (ConstraintKind.POINT_ON_LINE, ConstraintKind.POINT_ON_SEGMENT):
            require(refs[0], "point")
            require(refs[1], "line")
        elif kind in (ConstraintKind.POINT_ON_CIRCLE, ConstraintKind.POINT_ON_ARC):
            require(refs[0], "point")
            require(refs[1], "arc" if kind == ConstraintKind.POINT_ON_ARC else "round")
        elif kind in (
            ConstraintKind.RADIUS,
            ConstraintKind.DIAMETER,
            ConstraintKind.EQUAL_RADIUS,
            ConstraintKind.CONCENTRIC,
        ):
            for reference in refs:
                require(reference, "round")
        elif kind == ConstraintKind.MIDPOINT:
            require(refs[0], "point")
            for reference in refs[1:]:
                require(reference, "line" if len(refs) == 2 else "point")
        elif kind == ConstraintKind.SIGNED_OFFSET:
            require(refs[0], "point" if refs[0] in points else "line")
            require(refs[1], "line")
        elif kind == ConstraintKind.TANGENT:
            for reference in refs[:2]:
                require(reference, "entity")
            _shared_tangent_point(constraint, entities)
            if len(refs) == 3:
                require(refs[2], "point")
    return constraints
