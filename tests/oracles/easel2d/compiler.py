"""Compile saved source operations to a portable 2D field and exposed region.

Hard outputs use analytic arrangement cells to remove internal/contact edges.
The fast ordered tape remains available with an explicit distance bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .fields import DistanceGuarantee, FieldSample
from .geometry import Arc2, Segment2
from .model import (
    SMOOTH_KINDS,
    ModelError,
    OperationKind,
    SketchModel,
    operation_order,
)


def _smooth_min(a, b, width):
    if width == 0:
        return min(a, b)
    if math.isinf(a) or math.isinf(b):
        return min(a, b)
    h = max(width - abs(a - b), 0.0) / width
    return min(a, b) - 0.25 * width * h * h


def _combine(kind, a, b, width):
    if kind == OperationKind.UNION:
        return min(a, b)
    if kind == OperationKind.INTERSECTION:
        return max(a, b)
    if kind == OperationKind.DIFFERENCE:
        return max(a, -b)
    if kind == OperationKind.SMOOTH_UNION:
        return _smooth_min(a, b, width)
    if kind == OperationKind.SMOOTH_INTERSECTION:
        return -_smooth_min(-a, -b, width)
    return -_smooth_min(-a, b, width)


@dataclass(frozen=True)
class ProfileInstruction:
    operation: object
    input_slots: tuple[int, ...]
    region: object | None = None


@dataclass(frozen=True)
class CompiledProfile:
    model: SketchModel
    output_id: str
    instructions: tuple[ProfileInstruction, ...]
    region: object | None

    @property
    def guarantee(self):
        return (
            DistanceGuarantee.EXACT_DISTANCE
            if self.region is not None
            else DistanceGuarantee.DISTANCE_BOUND
        )

    @property
    def source_ids(self):
        return tuple(
            dict.fromkeys(
                source
                for instruction in self.instructions
                for source in instruction.operation.source_ids
            )
        )

    @property
    def is_empty(self):
        return self.region is not None and self.region.is_empty

    def _raw_value(self, point):
        values = []
        for instruction in self.instructions:
            op = instruction.operation
            if instruction.region is not None:
                value = instruction.region.evaluate(point).value
            else:
                a, b = (values[i] for i in instruction.input_slots)
                value = _combine(op.kind, a, b, op.blend_width)
            values.append(value)
        return values[-1]

    def evaluate_fast(self, point):
        """Ordered CSG preview with final domain clip; not exposed distance."""
        from .document import _pair

        point = _pair(point)
        value = self._raw_value(point)
        lo, hi = self.model.document.domain.minimum, self.model.document.domain.maximum
        dx = abs(point[0] - (lo[0] / 2 + hi[0] / 2)) - (hi[0] - lo[0]) / 2
        dy = abs(point[1] - (lo[1] / 2 + hi[1] / 2)) - (hi[1] - lo[1]) / 2
        domain = math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0)
        return FieldSample(
            max(value, domain),
            DistanceGuarantee.DISTANCE_BOUND,
            self.output_id,
            self.source_ids,
        )

    def evaluate(self, point):
        if self.region is None:
            return self.evaluate_fast(point)
        sample = self.region.evaluate(point)
        return FieldSample(
            sample.value,
            DistanceGuarantee.EXACT_DISTANCE,
            self.output_id,
            self.source_ids,
        )

    def evaluate_many(self, points):
        return tuple(self.evaluate(point) for point in points)

    @property
    def bounds(self):
        if self.region is None:
            domain = self.model.document.domain
            return domain.minimum, domain.maximum
        positions = []
        for span in self.region.boundary:
            shape = span.geometry
            positions.extend((shape.start, shape.end))
            if isinstance(shape, Arc2):
                for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
                    if shape.contains_angle(angle):
                        positions.append(
                            (
                                shape.center[0] + shape.radius * math.cos(angle),
                                shape.center[1] + shape.radius * math.sin(angle),
                            )
                        )
        if not positions:
            return None
        return (
            (min(p[0] for p in positions), min(p[1] for p in positions)),
            (max(p[0] for p in positions), max(p[1] for p in positions)),
        )

    def to_packet(self):
        return {
            "format": "easel.profile",
            "version": 1,
            "units": "mm",
            "sketch_id": self.model.id,
            "revision": self.model.revision,
            "output_id": self.output_id,
            "guarantee": self.guarantee.value,
            "bounds": self.bounds,
            "source_ids": list(self.source_ids),
            "domain": self.model.document.to_packet()["domain"],
            "instructions": [
                {
                    "id": i.operation.id,
                    "kind": i.operation.kind.value,
                    "inputs": list(i.input_slots),
                    "blend_width": i.operation.blend_width,
                    "region": None if i.region is None else region_packet(i.region),
                }
                for i in self.instructions
            ],
            "exposed_region": None
            if self.region is None
            else region_packet(self.region),
        }


def region_packet(region):
    loops = []
    for loop in region.loops:
        spans = []
        for span in loop.spans:
            shape = span.geometry
            geometry = {
                "kind": "LINE" if isinstance(shape, Segment2) else "ARC",
                "start": list(shape.start),
                "end": list(shape.end),
            }
            if isinstance(shape, Arc2):
                geometry.update(center=list(shape.center), clockwise=shape.clockwise)
            spans.append(
                {
                    "geometry": geometry,
                    "source_id": span.source_id,
                    "role": span.role,
                    "parameter_start": span.parameter_start,
                    "parameter_end": span.parameter_end,
                }
            )
        loops.append(spans)
    return {"loops": loops, "fill_rule": "even_odd"}


def compile_profile(model, output_id=None):
    if not isinstance(model, SketchModel):
        raise ModelError("INVALID_MODEL", "expected a saved sketch model")
    output_id = model.output_id if output_id is None else output_id
    if output_id is None:
        raise ModelError("MISSING_OUTPUT", "sketch has no material output")
    from .regions import closed_source_region, rebind_recipe
    from .topology import build_arrangement, region_from_cells

    table = {op.id: op for op in model.operations}
    ordered = operation_order(model.operations, output_id)
    slots = {key: i for i, key in enumerate(ordered)}
    instructions = []
    has_smooth = False
    sources = set()
    for key in ordered:
        op = table[key]
        region = None
        sources.update(op.source_ids)
        if op.kind == OperationKind.CIRCLE:
            region = closed_source_region(
                model.document, (op.sources,), operation_id=op.id
            )
        elif op.kind == OperationKind.PATH:
            region = closed_source_region(model.document, op.rings, operation_id=op.id)
        elif op.kind == OperationKind.PICK:
            local_arrangement = build_arrangement(model.document, op.sources)
            region = rebind_recipe(op.recipe, local_arrangement).region
        elif op.kind in SMOOTH_KINDS and op.blend_width > 0:
            has_smooth = True
        instructions.append(
            ProfileInstruction(op, tuple(slots[i] for i in op.inputs), region)
        )
    compiled = CompiledProfile(model, output_id, tuple(instructions), None)
    if has_smooth:
        return compiled
    arrangement = build_arrangement(model.document, tuple(sorted(sources)))
    kept = tuple(
        cell for cell in arrangement.cells if compiled._raw_value(cell.witness) < 0
    )
    region = region_from_cells(arrangement, kept, operation_id=output_id)
    return CompiledProfile(model, output_id, tuple(instructions), region)
