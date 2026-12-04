"""Persistent picked-region recipes and validated finite source-ring regions."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .boundaries import BoundaryLoop, BoundaryRegion, BoundarySpan, length_tolerance
from .document import SketchDocument
from .geometry import Arc2, Circle2, Segment2, _scalar
from .topology import (
    Arrangement,
    ArrangementCell,
    RegionAmbiguous,
    RegionError,
    RegionMissing,
    UnsupportedOverlap as UnsupportedOverlap,
    _circle_spans,
    _distance,
    _span_intersections,
    build_arrangement,
)


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty identifier")
    return value


def _signature(region):
    loops = []
    for loop in region.loops:
        keys = [
            (
                span.source_id or "",
                span.role,
                1 if span.parameter_end > span.parameter_start else -1,
            )
            for span in loop.spans
        ]
        collapsed = []
        for key in keys:
            if not collapsed or key != collapsed[-1]:
                collapsed.append(key)
        if len(collapsed) > 1 and collapsed[0] == collapsed[-1]:
            collapsed.pop()
        rotations = [
            tuple(collapsed[i:] + collapsed[:i]) for i in range(len(collapsed))
        ]
        loops.append(min(rotations))
    return tuple(sorted(loops))


@dataclass(frozen=True)
class SpanReference:
    source_id: str | None
    role: str
    parameter_start: float
    parameter_end: float

    def __post_init__(self):
        if self.source_id is not None:
            _identifier(self.source_id, "source ID")
        _identifier(self.role, "boundary role")
        for name in ("parameter_start", "parameter_end"):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        if self.parameter_start == self.parameter_end:
            raise ValueError("saved interval must be nonzero")


@dataclass(frozen=True)
class SourceWitness:
    source_id: str | None
    role: str
    parameter: float
    normal_offset: float

    def __post_init__(self):
        if self.source_id is not None:
            _identifier(self.source_id, "source ID")
        _identifier(self.role, "witness role")
        object.__setattr__(
            self, "parameter", _scalar(self.parameter, "witness parameter")
        )
        object.__setattr__(
            self, "normal_offset", _scalar(self.normal_offset, "witness offset")
        )
        if self.normal_offset <= 0:
            raise ValueError("witness must lie to the selected boundary's left")


@dataclass(frozen=True)
class RegionRecipe:
    document_id: str
    operation_id: str
    source_ids: tuple[str, ...]
    boundary_signature: tuple
    intervals: tuple[SpanReference, ...]
    witness: SourceWitness

    def __post_init__(self):
        _identifier(self.document_id, "document ID")
        _identifier(self.operation_id, "operation ID")
        if not isinstance(self.source_ids, (list, tuple)):
            raise ValueError("recipe source scope must be a sequence")
        sources = tuple(_identifier(source, "source ID") for source in self.source_ids)
        if len(set(sources)) != len(sources):
            raise ValueError("duplicate recipe source ID")
        if (
            not isinstance(self.intervals, (list, tuple))
            or not self.intervals
            or not all(isinstance(item, SpanReference) for item in self.intervals)
        ):
            raise ValueError("recipe needs source boundary intervals")
        if not isinstance(self.witness, SourceWitness):
            raise ValueError("recipe needs a source-relative witness")
        if (
            not isinstance(self.boundary_signature, (list, tuple))
            or not self.boundary_signature
        ):
            raise ValueError("recipe needs oriented boundary signatures")
        signature = []
        for loop in self.boundary_signature:
            if not isinstance(loop, (list, tuple)) or not loop:
                raise ValueError("invalid recipe loop signature")
            keys = []
            for key in loop:
                if not isinstance(key, (list, tuple)) or len(key) != 3:
                    raise ValueError("invalid recipe boundary signature")
                source, role, direction = key
                if (
                    not isinstance(source, str)
                    or type(direction) is not int
                    or direction not in (-1, 1)
                ):
                    raise ValueError("invalid oriented source signature")
                _identifier(role, "boundary role")
                if source and source not in sources:
                    raise ValueError("boundary source is outside recipe scope")
                keys.append((source, role, direction))
            signature.append(tuple(keys))
        if any(
            item.source_id is not None and item.source_id not in sources
            for item in self.intervals
        ):
            raise ValueError("interval source is outside recipe scope")
        if self.witness.source_id is not None and self.witness.source_id not in sources:
            raise ValueError("witness source is outside recipe scope")
        object.__setattr__(self, "source_ids", tuple(sorted(sources)))
        object.__setattr__(self, "boundary_signature", tuple(signature))
        object.__setattr__(self, "intervals", tuple(self.intervals))

    def to_packet(self):
        return {
            "format": "easel.region-recipe",
            "version": 1,
            "document_id": self.document_id,
            "operation_id": self.operation_id,
            "source_ids": list(self.source_ids),
            "boundary_signature": [
                [list(key) for key in loop] for loop in self.boundary_signature
            ],
            "intervals": [
                {
                    "source_id": item.source_id,
                    "role": item.role,
                    "parameter_start": item.parameter_start,
                    "parameter_end": item.parameter_end,
                }
                for item in self.intervals
            ],
            "witness": {
                "source_id": self.witness.source_id,
                "role": self.witness.role,
                "parameter": self.witness.parameter,
                "normal_offset": self.witness.normal_offset,
            },
        }

    @classmethod
    def from_packet(cls, packet):
        expected = {
            "format",
            "version",
            "document_id",
            "operation_id",
            "source_ids",
            "boundary_signature",
            "intervals",
            "witness",
        }
        if (
            not isinstance(packet, dict)
            or set(packet) != expected
            or packet.get("format") != "easel.region-recipe"
            or type(packet.get("version")) is not int
            or packet["version"] != 1
        ):
            raise ValueError("unsupported or malformed region recipe packet")
        if not isinstance(packet["intervals"], list) or not isinstance(
            packet["witness"], dict
        ):
            raise ValueError("malformed source-relative recipe data")
        if any(
            not isinstance(item, dict)
            or set(item) != {"source_id", "role", "parameter_start", "parameter_end"}
            for item in packet["intervals"]
        ):
            raise ValueError("malformed recipe interval")
        if set(packet["witness"]) != {
            "source_id",
            "role",
            "parameter",
            "normal_offset",
        }:
            raise ValueError("malformed recipe witness")
        return cls(
            packet["document_id"],
            packet["operation_id"],
            packet["source_ids"],
            packet["boundary_signature"],
            tuple(SpanReference(**item) for item in packet["intervals"]),
            SourceWitness(**packet["witness"]),
        )


def make_recipe(
    arrangement: Arrangement, cell: ArrangementCell, operation_id: str
) -> RegionRecipe:
    if not any(cell is owned for owned in arrangement.cells):
        raise RegionError("StaleCell", "cannot save a cell from another arrangement")
    # Recover the verified witness relative to the actual source span; its
    # parameter/left offset travel with the source instead of a world-space seed.
    candidates = (
        (
            math.hypot(
                cell.witness[0] - span.point_at(fraction)[0],
                cell.witness[1] - span.point_at(fraction)[1],
            ),
            span,
            fraction,
        )
        for span in cell.region.boundary
        for fraction in (0.5, 0.37, 0.63)
    )
    _distance_to_witness, span, fraction = min(candidates, key=lambda row: row[0])
    point, tangent = span.point_at(fraction), span.tangent_at(fraction)
    offset = (
        -(cell.witness[0] - point[0]) * tangent[1]
        + (cell.witness[1] - point[1]) * tangent[0]
    ) / arrangement.domain.diagonal
    return RegionRecipe(
        arrangement.document_id,
        operation_id,
        arrangement.source_ids,
        _signature(cell.region),
        tuple(
            SpanReference(
                item.source_id, item.role, item.parameter_start, item.parameter_end
            )
            for item in cell.region.boundary
        ),
        SourceWitness(
            span.source_id,
            span.role,
            span.parameter_start
            + fraction * (span.parameter_end - span.parameter_start),
            offset,
        ),
    )


def rebind_recipe(recipe: RegionRecipe, arrangement: Arrangement) -> ArrangementCell:
    if not isinstance(recipe, RegionRecipe) or not isinstance(arrangement, Arrangement):
        raise ValueError("expected a persistent recipe and current arrangement")
    if recipe.document_id != arrangement.document_id or not set(
        recipe.source_ids
    ) <= set(arrangement.source_ids):
        raise RegionMissing("the recipe's document or source scope is missing")
    matches = [
        cell
        for cell in arrangement.cells
        if _signature(cell.region) == recipe.boundary_signature
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RegionAmbiguous()
    # Added cutters can split a once-valid face. Rebuild its original source
    # scope, then count descendants analytically; never choose one by seed/index.
    if set(recipe.source_ids) != set(arrangement.source_ids):
        original = build_arrangement(arrangement._document, recipe.source_ids)
        old_matches = [
            cell
            for cell in original.cells
            if _signature(cell.region) == recipe.boundary_signature
        ]
        if len(old_matches) == 1:
            descendants = [
                cell
                for cell in arrangement.cells
                if old_matches[0].contains(cell.witness)
            ]
            if len(descendants) > 1:
                raise RegionAmbiguous("the selected region split into several cells")
    expected = {key for loop in recipe.boundary_signature for key in loop}
    plausible = []
    for cell in arrangement.cells:
        keys = {key for loop in _signature(cell.region) for key in loop}
        common = keys & expected
        conflicts = any(
            (source, role, -direction) in expected for source, role, direction in keys
        )
        if common and not conflicts:
            plausible.append(cell)
    if len(plausible) > 1:
        raise RegionAmbiguous()
    raise RegionMissing()


def _connected_ring(document, source_ids, tolerance):
    geometries = []
    for source_id in source_ids:
        try:
            geometries.append(document.source_geometry(source_id))
        except KeyError as error:
            raise RegionMissing(f"missing closed-path source {source_id!r}") from error
    if len(geometries) == 1 and isinstance(geometries[0], Circle2):
        return BoundaryLoop(tuple(_circle_spans(source_ids[0], geometries[0])))
    if not geometries or any(
        not isinstance(geometry, (Segment2, Arc2)) for geometry in geometries
    ):
        raise RegionError("InvalidBoundary", "a circle must be a singleton ring")
    spans = [
        BoundarySpan(source_id, "source", geometry)
        for source_id, geometry in zip(source_ids, geometries, strict=True)
    ]
    for reverse_first in (False, True):
        ordered = [spans[0].reversed() if reverse_first else spans[0]]
        for candidate in spans[1:]:
            if _distance(ordered[-1].end, candidate.start) <= tolerance:
                ordered.append(candidate)
            elif _distance(ordered[-1].end, candidate.end) <= tolerance:
                ordered.append(candidate.reversed())
            else:
                break
        if (
            len(ordered) == len(spans)
            and _distance(ordered[-1].end, ordered[0].start) <= tolerance
        ):
            return BoundaryLoop(tuple(ordered))
    raise RegionError("OpenBoundary", "ordered source spans do not form a closed ring")


def _validate_rings(loops, tolerance):
    for i, first in enumerate(loops):
        for j in range(i, len(loops)):
            second = loops[j]
            for a, first_span in enumerate(first.spans):
                for b, second_span in enumerate(second.spans):
                    if i == j and b <= a:
                        continue
                    points, _kind = _span_intersections(
                        first_span, second_span, tolerance
                    )
                    if not points:
                        continue
                    adjacent = i == j and (
                        b == a + 1 or (a == 0 and b == len(first.spans) - 1)
                    )
                    shared = [
                        point
                        for point in (first_span.start, first_span.end)
                        if any(
                            _distance(point, other) <= tolerance
                            for other in (second_span.start, second_span.end)
                        )
                    ]
                    if not adjacent or any(
                        not any(
                            _distance(point, endpoint) <= tolerance
                            for endpoint in shared
                        )
                        for point in points
                    ):
                        raise RegionError(
                            "SelfCrossingBoundary",
                            "source rings must be simple and disjoint",
                        )


def closed_source_region(
    document: SketchDocument, rings, operation_id="profile"
) -> BoundaryRegion:
    """Validate finite analytic rings before the final arrangement/domain clip."""
    if not isinstance(document, SketchDocument) or not isinstance(rings, (tuple, list)):
        raise ValueError("expected a source document and ordered rings")
    if not rings:
        return BoundaryRegion((), operation_id)
    for ring in rings:
        if (
            not isinstance(ring, (tuple, list))
            or not ring
            or not all(isinstance(item, str) for item in ring)
        ):
            raise ValueError("each source ring must be a nonempty identifier sequence")
        if len(set(ring)) != len(ring):
            raise RegionError(
                "InvalidBoundary", "a source may occur only once in a ring"
            )
    tolerance = length_tolerance(document.domain.diagonal)
    loops = tuple(_connected_ring(document, ring, tolerance) for ring in rings)
    _validate_rings(loops, tolerance)
    oriented = []
    for i, loop in enumerate(loops):
        if abs(loop.signed_area) <= tolerance**2:
            raise RegionError(
                "DegenerateBoundary", "a closed source ring has no material area"
            )
        depth = sum(
            other.contains(loop.spans[0].start)
            for j, other in enumerate(loops)
            if i != j
        )
        should_be_positive = depth % 2 == 0
        oriented.append(
            loop if (loop.signed_area > 0) == should_be_positive else loop.reversed()
        )
    return BoundaryRegion(tuple(oriented), operation_id)
