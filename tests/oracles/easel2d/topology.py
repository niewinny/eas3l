"""Analytic clipped line/arc arrangements with directed half-edge face traversal.

The deterministic reference implementation rebuilds modest sketches in full.
Tangencies use oriented curvature to order equal-tangent half-edges. Overlapping
supports are rejected explicitly instead of inventing arbitrary tiny faces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .boundaries import BoundaryLoop, BoundaryRegion, BoundarySpan, length_tolerance
from .document import ArcEntity, CircleEntity, LineEntity, SketchDocument
from .geometry import (
    Arc2,
    Circle2,
    IntersectionKind,
    RectDomain,
    Segment2,
    Vec2,
    circle_circle,
    line_circle,
    line_line,
    _vector,
)


class RegionError(ValueError):
    def __init__(self, code: str, message: str, source_ids=()):
        self.code = code
        self.source_ids = tuple(source_ids)
        super().__init__(message)


class UnsupportedOverlap(RegionError):
    def __init__(self, source_ids=()):
        super().__init__(
            "UnsupportedOverlap",
            "overlapping analytic spans require explicit resolution",
            source_ids,
        )


class RegionMissing(RegionError):
    def __init__(
        self, message="the selected region no longer has a proven continuation"
    ):
        super().__init__("RegionMissing", message)


class RegionAmbiguous(RegionError):
    def __init__(
        self, message="the query has more than one possible region continuation"
    ):
        super().__init__("RegionAmbiguous", message)


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _domain_edges(domain):
    x0, y0 = domain.minimum
    x1, y1 = domain.maximum
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return tuple(
        BoundarySpan(None, f"domain:{role}", Segment2(corners[i], corners[(i + 1) % 4]))
        for i, role in enumerate(("bottom", "right", "top", "left"))
    )


def _clip_line(origin, direction, domain, low, high):
    for axis in (0, 1):
        if direction[axis] == 0.0:
            if not domain.minimum[axis] <= origin[axis] <= domain.maximum[axis]:
                return None
            continue
        first = (domain.minimum[axis] - origin[axis]) / direction[axis]
        second = (domain.maximum[axis] - origin[axis]) / direction[axis]
        low, high = max(low, min(first, second)), min(high, max(first, second))
        if high <= low:
            return None
    a = tuple(origin[i] + low * direction[i] for i in (0, 1))
    b = tuple(origin[i] + high * direction[i] for i in (0, 1))
    return (a, b, low, high)


def _parameter(span, point, tolerance):
    geometry = span.geometry
    if isinstance(geometry, Segment2):
        delta = (point[0] - geometry.start[0], point[1] - geometry.start[1])
        direction = geometry.direction
        fraction = (delta[0] * direction[0] + delta[1] * direction[1]) / geometry.length
        margin = tolerance / geometry.length
        if not -margin <= fraction <= 1 + margin:
            return None
        fraction = min(1.0, max(0.0, fraction))
        return (
            fraction
            if _distance(geometry.point_at(fraction), point) <= tolerance
            else None
        )
    radial = (point[0] - geometry.center[0], point[1] - geometry.center[1])
    if abs(math.hypot(*radial) - geometry.radius) > tolerance:
        return None
    angle = math.atan2(radial[1], radial[0])
    progress = (
        (geometry.start_angle - angle) % math.tau
        if geometry.clockwise
        else (angle - geometry.start_angle) % math.tau
    )
    margin = tolerance / geometry.radius
    if math.tau - progress <= margin:
        progress = 0.0
    if progress > abs(geometry.sweep) + margin:
        return None
    return min(1.0, max(0.0, progress / abs(geometry.sweep)))


def _span_intersections(first, second, tolerance):
    a, b = first.geometry, second.geometry
    source_ids = tuple(x for x in (first.source_id, second.source_id) if x is not None)
    if isinstance(a, Segment2) and isinstance(b, Segment2):
        result = line_line(a, b)
        if result.kind == IntersectionKind.COINCIDENT:
            direction = a.direction
            positions = [
                (p[0] - a.start[0]) * direction[0] + (p[1] - a.start[1]) * direction[1]
                for p in (b.start, b.end)
            ]
            low, high = max(0.0, min(positions)), min(a.length, max(positions))
            if high - low > tolerance:
                raise UnsupportedOverlap(source_ids)
            points = (
                ()
                if low - high > tolerance
                else (
                    tuple(
                        a.start[i]
                        + min(a.length, max(0.0, (low + high) / 2)) * direction[i]
                        for i in (0, 1)
                    ),
                )
            )
            return points, IntersectionKind.POINT
    elif isinstance(a, Segment2):
        result = line_circle(a, Circle2(b.center, b.radius))
    elif isinstance(b, Segment2):
        result = line_circle(b, Circle2(a.center, a.radius))
    else:
        result = circle_circle(Circle2(a.center, a.radius), Circle2(b.center, b.radius))
        if result.kind == IntersectionKind.COINCIDENT:
            # Same support circle is allowed only for disjoint/adjacent finite spans.
            for own, other in ((first, second), (second, first)):
                for fraction in (0.0, 0.5, 1.0):
                    parameter = _parameter(other, own.point_at(fraction), tolerance)
                    if (
                        parameter is not None
                        and tolerance / other.length
                        < parameter
                        < 1 - tolerance / other.length
                    ):
                        raise UnsupportedOverlap(source_ids)
            points = tuple(
                point
                for point in (a.start, a.end, b.start, b.end)
                if _parameter(first, point, tolerance) is not None
                and _parameter(second, point, tolerance) is not None
            )
            return points, IntersectionKind.POINT
    points = tuple(
        point
        for point in result.points
        if _parameter(first, point, tolerance) is not None
        and _parameter(second, point, tolerance) is not None
    )
    return points, result.kind


def _clipped_arc(span, domain, tolerance):
    cuts = [0.0, 1.0]
    for edge in _domain_edges(domain):
        points, _kind = _span_intersections(span, edge, tolerance)
        cuts.extend(_parameter(span, point, tolerance) for point in points)
    cuts = _unique_cuts(cuts, tolerance / span.length)
    for start, end in zip(cuts, cuts[1:]):
        if end - start <= tolerance / span.length:
            continue
        if domain.contains(span.point_at((start + end) * 0.5)):
            yield span.trimmed(start, end)


def _circle_spans(source_id, circle):
    for i in range(4):
        start, end = i * math.pi / 2, (i + 1) * math.pi / 2
        yield BoundarySpan(
            source_id,
            "source",
            Arc2(circle.point_at(start), circle.point_at(end), circle.center, False),
            i / 4,
            (i + 1) / 4,
        )


def _source_spans(document, source_ids, tolerance):
    selected = set(source_ids)
    for entity in sorted(document.entities, key=lambda row: row.id):
        if entity.id not in selected:
            continue
        geometry = document.source_geometry(entity.id)
        extent = (
            geometry.length
            if isinstance(geometry, Segment2)
            else geometry.radius
            * (abs(geometry.sweep) if isinstance(geometry, Arc2) else math.tau)
        )
        if extent <= tolerance:
            raise RegionError(
                "BelowTolerance",
                "an authored source is below the supported geometric tolerance",
                (entity.id,),
            )
        if isinstance(entity, LineEntity):
            delta = (
                geometry.end[0] - geometry.start[0],
                geometry.end[1] - geometry.start[1],
            )
            low, high = (
                (-math.inf, math.inf)
                if entity.extension == "infinite_support"
                else (0.0, 1.0)
            )
            clipped = _clip_line(geometry.start, delta, document.domain, low, high)
            if clipped:
                a, b, low, high = clipped
                yield BoundarySpan(
                    entity.id,
                    "support" if entity.extension == "infinite_support" else "source",
                    Segment2(a, b),
                    low,
                    high,
                )
        elif isinstance(entity, CircleEntity):
            for span in _circle_spans(entity.id, geometry):
                yield from _clipped_arc(span, document.domain, tolerance)
        elif isinstance(entity, ArcEntity):
            yield from _clipped_arc(
                BoundarySpan(entity.id, "source", geometry), document.domain, tolerance
            )
            if entity.extension == "tangent_rays":
                for role, ray in zip(
                    ("start_extension", "end_extension"),
                    geometry.tangent_extensions(),
                    strict=True,
                ):
                    clipped = _clip_line(
                        ray.origin, ray.direction, document.domain, 0.0, math.inf
                    )
                    if clipped:
                        a, b, low, high = clipped
                        yield BoundarySpan(
                            entity.id,
                            role,
                            Segment2(a, b),
                            low / geometry.radius,
                            high / geometry.radius,
                        )


def _unique_cuts(cuts, margin):
    ordered = sorted(cuts)
    result = []
    for cut in ordered:
        if not result or cut - result[-1] > margin:
            result.append(cut)
        elif cut == 1.0:
            result[-1] = 1.0
    return result


def _left_witness(loop, all_spans, tolerance, scale, predicate=lambda point: True):
    for span in sorted(loop.spans, key=lambda item: -item.length):
        for fraction in (0.5, 0.37, 0.63):
            point = span.point_at(fraction)
            other_distances = [
                other.geometry.distance(point)
                for other in all_spans
                if other.geometry.distance(point) > tolerance
            ]
            clearance = min(other_distances, default=scale) / 4
            clearance = min(clearance, span.length / 8, scale * 1e-4)
            if isinstance(span.geometry, Arc2):
                clearance = min(clearance, span.geometry.radius / 8)
            if clearance <= 4 * tolerance:
                continue
            offset = min(clearance, max(8 * tolerance, scale * 1e-6))
            tangent = span.tangent_at(fraction)
            witness = (point[0] - tangent[1] * offset, point[1] + tangent[0] * offset)
            if all(
                other.geometry.distance(witness) > tolerance for other in all_spans
            ) and predicate(witness):
                return witness
    raise RegionError(
        "UnresolvedInterior",
        "could not establish a strict face interior within geometric tolerance",
    )


@dataclass(frozen=True)
class ArrangementCell:
    id: str
    region: BoundaryRegion
    witness: Vec2

    @property
    def area(self):
        return self.region.area

    def contains(self, point):
        return self.region.contains(point)


@dataclass(frozen=True)
class Contact:
    kind: IntersectionKind
    source_ids: tuple[str, ...]
    position: Vec2


@dataclass(frozen=True)
class Arrangement:
    document_id: str
    revision: int
    domain: RectDomain
    source_ids: tuple[str, ...]
    cells: tuple[ArrangementCell, ...]
    contacts: tuple[Contact, ...]
    tolerance: float
    _spans: tuple[BoundarySpan, ...] = field(repr=False)
    _edge_nodes: tuple[tuple[int, int], ...] = field(repr=False)
    _outgoing: tuple[tuple[int, ...], ...] = field(repr=False)
    _cell_halfedges: tuple[tuple[int, ...], ...] = field(repr=False)
    _document: SketchDocument = field(repr=False)

    def pick(self, point: Vec2) -> ArrangementCell | None:
        point = _vector(point, 2, "region pick")
        if not self.domain.contains(point):
            return None
        interior, boundary = [], []
        for cell in self.cells:
            value = cell.region.evaluate(point).value
            if abs(value) <= self.tolerance:
                boundary.append(cell)
            elif value < 0:
                interior.append(cell)
        if boundary or len(interior) > 1:
            raise RegionAmbiguous(
                "pick is on an analytic boundary; choose a strict cell interior"
            )
        return interior[0] if interior else None


def _oriented(spans, edge):
    return spans[edge // 2] if edge % 2 == 0 else spans[edge // 2].reversed()


def _origin(edge_nodes, edge):
    return edge_nodes[edge // 2][edge % 2]


def _destination(edge_nodes, edge):
    return edge_nodes[edge // 2][1 - edge % 2]


def _split_walk(walk, edge_nodes):
    if not walk:
        return []
    groups = [[walk[0]]]
    for edge in walk[1:]:
        if _destination(edge_nodes, groups[-1][-1]) == _origin(edge_nodes, edge):
            groups[-1].append(edge)
        else:
            groups.append([edge])
    if len(groups) > 1 and _destination(edge_nodes, groups[-1][-1]) == _origin(
        edge_nodes, groups[0][0]
    ):
        groups[0] = groups.pop() + groups[0]
    return groups


def _walk_boundaries(spans, edge_nodes, outgoing, allowed):
    remaining = set(allowed)
    walks = []
    while remaining:
        start = min(remaining)
        walk, edge = [], start
        while True:
            if edge not in remaining:
                if edge == start:
                    break
                raise RegionError(
                    "InvalidHalfEdge", "boundary traversal did not form a cycle"
                )
            remaining.remove(edge)
            walk.append(edge)
            destination = _destination(edge_nodes, edge)
            around = outgoing[destination]
            twin_index = around.index(edge ^ 1)
            next_edge = None
            for step in range(1, len(around) + 1):
                candidate = around[(twin_index - step) % len(around)]
                if candidate in allowed:
                    next_edge = candidate
                    break
            if next_edge is None:
                raise RegionError(
                    "InvalidHalfEdge", "exposed boundary terminates unexpectedly"
                )
            edge = next_edge
        # A finite dangling cut is traversed in both directions by the same face.
        # Its two copies are not material boundaries and must not affect distance.
        members = set(walk)
        non_bridges = [item for item in walk if item ^ 1 not in members]
        walks.extend(_split_walk(non_bridges, edge_nodes))
    return walks


def build_arrangement(document: SketchDocument, source_ids=None) -> Arrangement:
    if not isinstance(document, SketchDocument):
        raise ValueError("build_arrangement requires a SketchDocument")
    table = {entity.id: entity for entity in document.entities}
    if source_ids is None:
        source_ids = tuple(
            sorted(entity.id for entity in document.entities if not entity.construction)
        )
    else:
        if not isinstance(source_ids, (tuple, list)) or not all(
            isinstance(item, str) for item in source_ids
        ):
            raise ValueError("source IDs must be a sequence of identifiers")
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("duplicate arrangement source ID")
        if any(source_id not in table for source_id in source_ids):
            raise RegionMissing("arrangement references a missing source entity")
        source_ids = tuple(sorted(source_ids))
    tolerance = length_tolerance(document.domain.diagonal)
    raw = (
        *_domain_edges(document.domain),
        *_source_spans(document, source_ids, tolerance),
    )
    if any(span.length <= tolerance for span in raw):
        raise RegionError(
            "BelowTolerance",
            "a clipped span is below the supported geometric tolerance",
        )
    cuts = [[0.0, 1.0] for _span in raw]
    contacts = []
    for i, first in enumerate(raw):
        for j in range(i + 1, len(raw)):
            second = raw[j]
            points, kind = _span_intersections(first, second, tolerance)
            for point in points:
                cuts[i].append(_parameter(first, point, tolerance))
                cuts[j].append(_parameter(second, point, tolerance))
                if kind == IntersectionKind.TANGENT:
                    contacts.append(
                        Contact(
                            kind,
                            tuple(
                                x
                                for x in (first.source_id, second.source_id)
                                if x is not None
                            ),
                            point,
                        )
                    )
    spans = []
    for span, span_cuts in zip(raw, cuts, strict=True):
        ordered = _unique_cuts(span_cuts, tolerance / span.length)
        spans.extend(
            span.trimmed(a, b)
            for a, b in zip(ordered, ordered[1:])
            if (b - a) * span.length > tolerance
        )
    spans = tuple(spans)
    vertices, edge_nodes = [], []
    for span in spans:
        pair = []
        for point in (span.start, span.end):
            matches = [
                index
                for index, vertex in enumerate(vertices)
                if _distance(point, vertex) <= tolerance
            ]
            if len(matches) > 1:
                raise RegionError(
                    "UnresolvedVertex",
                    "distinct topology events are closer than geometric tolerance",
                )
            if matches:
                pair.append(matches[0])
            else:
                pair.append(len(vertices))
                vertices.append(point)
        if pair[0] == pair[1]:
            raise RegionError(
                "UnresolvedVertex", "a nonzero span collapsed to one topology vertex"
            )
        edge_nodes.append(tuple(pair))
    edge_nodes = tuple(edge_nodes)
    outgoing = [[] for _vertex in vertices]
    for edge in range(2 * len(spans)):
        outgoing[_origin(edge_nodes, edge)].append(edge)

    def angular_key(edge):
        span = _oriented(spans, edge)
        tangent = span.tangent_at(0.0)
        angle = math.atan2(tangent[1], tangent[0]) % math.tau
        if min(angle, math.tau - angle) < 1e-9:
            angle = 0.0
        # Curvature orders paths whose tangent directions coincide at a contact.
        return (round(angle, 9), span.curvature, edge)

    outgoing = tuple(tuple(sorted(edges, key=angular_key)) for edges in outgoing)
    walks = _walk_boundaries(spans, edge_nodes, outgoing, set(range(2 * len(spans))))
    area_tolerance = max(tolerance**2, 64 * math.ulp(document.domain.diagonal**2))
    loops = []
    for walk in walks:
        loop = BoundaryLoop(tuple(_oriented(spans, edge) for edge in walk))
        if abs(loop.signed_area) <= area_tolerance:
            raise RegionError(
                "BelowTolerance",
                "a non-bridge face has unresolved area at this sketch scale",
            )
        loops.append((loop, tuple(walk)))
    positives = [(loop, walk) for loop, walk in loops if loop.signed_area > 0]
    negatives = [(loop, walk) for loop, walk in loops if loop.signed_area < 0]
    holes = [[] for _ in positives]
    for loop, walk in negatives:
        witness = _left_witness(loop, spans, tolerance, document.domain.diagonal)
        containers = [
            i for i, (outer, _edges) in enumerate(positives) if outer.contains(witness)
        ]
        if containers:
            owner = min(containers, key=lambda index: positives[index][0].signed_area)
            holes[owner].append((loop, walk))
    cells, cell_edges = [], []
    for i, ((outer, walk), inner) in enumerate(zip(positives, holes, strict=True)):
        region = BoundaryRegion((outer, *(loop for loop, _edges in inner)), f"cell:{i}")
        witness = _left_witness(
            outer,
            spans,
            tolerance,
            document.domain.diagonal,
            lambda point: region.evaluate(point).value < -tolerance,
        )
        cells.append(
            ArrangementCell(
                f"{document.id}:{document.revision}:cell:{i}", region, witness
            )
        )
        cell_edges.append((*walk, *(edge for _loop, edges in inner for edge in edges)))
    domain_area = (document.domain.maximum[0] - document.domain.minimum[0]) * (
        document.domain.maximum[1] - document.domain.minimum[1]
    )
    if not math.isclose(
        math.fsum(cell.area for cell in cells),
        domain_area,
        rel_tol=1e-9,
        abs_tol=area_tolerance,
    ):
        raise RegionError(
            "InvalidPartition", "analytic faces do not partition the sketch domain"
        )
    return Arrangement(
        document.id,
        document.revision,
        document.domain,
        source_ids,
        tuple(cells),
        tuple(contacts),
        tolerance,
        spans,
        edge_nodes,
        outgoing,
        tuple(tuple(edges) for edges in cell_edges),
        document,
    )


def region_from_cells(
    arrangement: Arrangement, cells, operation_id="profile"
) -> BoundaryRegion:
    selected = tuple(cells)
    if any(not any(cell is owned for owned in arrangement.cells) for cell in selected):
        raise RegionError("StaleCell", "region cells belong to another arrangement")
    allowed = set()
    for index, cell in enumerate(arrangement.cells):
        if any(cell is candidate for candidate in selected):
            allowed.update(arrangement._cell_halfedges[index])
    exposed = {edge for edge in allowed if edge ^ 1 not in allowed}
    walks = _walk_boundaries(
        arrangement._spans, arrangement._edge_nodes, arrangement._outgoing, exposed
    )
    loops = tuple(
        BoundaryLoop(tuple(_oriented(arrangement._spans, edge) for edge in walk))
        for walk in walks
    )
    return BoundaryRegion(loops, operation_id)
