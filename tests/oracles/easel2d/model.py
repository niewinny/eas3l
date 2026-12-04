"""Persistent source operations, constraints and independently placed sketches.

The model keeps source references, not copies of evaluated field parameters.
Derived arrangements, field samples, selections and history are disposable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from .document import (
    CircleEntity,
    SketchDocument,
    _dump,
    _id,
    _keys,
    _load,
    _scalar,
)


class ModelError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class OperationKind(str, Enum):
    CIRCLE = "CIRCLE"
    PATH = "PATH"
    PICK = "PICK"
    UNION = "UNION"
    INTERSECTION = "INTERSECTION"
    DIFFERENCE = "DIFFERENCE"
    SMOOTH_UNION = "SMOOTH_UNION"
    SMOOTH_INTERSECTION = "SMOOTH_INTERSECTION"
    SMOOTH_DIFFERENCE = "SMOOTH_DIFFERENCE"


LEAF_KINDS = frozenset((OperationKind.CIRCLE, OperationKind.PATH, OperationKind.PICK))
SMOOTH_KINDS = frozenset(
    (
        OperationKind.SMOOTH_UNION,
        OperationKind.SMOOTH_INTERSECTION,
        OperationKind.SMOOTH_DIFFERENCE,
    )
)


def _sequence(value, label):
    if not isinstance(value, (list, tuple)):
        raise ModelError("INVALID_SEQUENCE", f"{label} must be an array")
    return tuple(value)


@dataclass(frozen=True)
class SketchOperation:
    id: str
    kind: OperationKind
    inputs: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    rings: tuple[tuple[str, ...], ...] = ()
    recipe: object | None = None
    blend_width: float = 0.0

    def __post_init__(self):
        _id(self.id)
        if not isinstance(self.kind, OperationKind):
            raise ModelError("INVALID_OPERATION", "expected an OperationKind")
        inputs = tuple(_id(x) for x in _sequence(self.inputs, "inputs"))
        sources = tuple(_id(x) for x in _sequence(self.sources, "sources"))
        rings = tuple(
            tuple(_id(x) for x in _sequence(ring, "ring"))
            for ring in _sequence(self.rings, "rings")
        )
        width = _scalar(self.blend_width)
        if width < 0 or (self.kind not in SMOOTH_KINDS and width != 0):
            raise ModelError(
                "INVALID_BLEND",
                "blend width must be nonnegative and belong to a smooth operation",
            )
        if self.kind == OperationKind.CIRCLE:
            valid = (
                len(sources) == 1 and not inputs and not rings and self.recipe is None
            )
        elif self.kind == OperationKind.PATH:
            valid = (
                bool(rings)
                and all(rings)
                and not sources
                and not inputs
                and self.recipe is None
            )
        elif self.kind == OperationKind.PICK:
            from .regions import RegionRecipe

            valid = (
                isinstance(self.recipe, RegionRecipe)
                and bool(sources)
                and not inputs
                and not rings
            )
        else:
            valid = (
                len(inputs) == 2 and not sources and not rings and self.recipe is None
            )
        if not valid:
            raise ModelError(
                "INVALID_OPERATION", "operation inputs do not match its kind"
            )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "rings", rings)
        object.__setattr__(self, "blend_width", width)

    @property
    def source_ids(self):
        return tuple(
            dict.fromkeys((*self.sources, *(x for ring in self.rings for x in ring)))
        )

    def to_packet(self):
        return {
            "id": self.id,
            "kind": self.kind.value,
            "inputs": list(self.inputs),
            "sources": list(self.sources),
            "rings": [list(r) for r in self.rings],
            "recipe": None if self.recipe is None else self.recipe.to_packet(),
            "blend_width": self.blend_width,
        }

    @classmethod
    def from_packet(cls, packet):
        _keys(
            packet,
            {"id", "kind", "inputs", "sources", "rings", "recipe", "blend_width"},
        )
        try:
            kind = OperationKind(packet["kind"])
        except (ValueError, TypeError) as exc:
            raise ModelError("INVALID_OPERATION", "unknown saved operation") from exc
        recipe = packet["recipe"]
        if recipe is not None:
            from .regions import RegionRecipe

            recipe = RegionRecipe.from_packet(recipe)
        return cls(
            packet["id"],
            kind,
            packet["inputs"],
            packet["sources"],
            packet["rings"],
            recipe,
            packet["blend_width"],
        )


def operation_order(operations, output_id=None):
    """Validate the complete DAG; return deterministic input-first identities."""
    table = {}
    for operation in operations:
        if not isinstance(operation, SketchOperation):
            raise ModelError("INVALID_OPERATION", "expected SketchOperation values")
        if operation.id in table:
            raise ModelError("DUPLICATE_ID", "duplicate operation ID")
        table[operation.id] = operation
    for operation in operations:
        if any(key not in table for key in operation.inputs):
            raise ModelError("MISSING_INPUT", f"missing input of {operation.id}")
    if output_id is not None and output_id not in table:
        raise ModelError("MISSING_OUTPUT", "output operation is missing")
    roots = (output_id,) if output_id is not None else tuple(sorted(table))
    state, ordered = {}, []
    for root in roots:
        stack = [(root, False)]
        while stack:
            key, exiting = stack.pop()
            if exiting:
                state[key] = 2
                ordered.append(key)
            elif state.get(key) == 1:
                raise ModelError("CYCLE", "operation links contain a cycle")
            elif state.get(key) != 2:
                state[key] = 1
                stack.append((key, True))
                stack.extend((child, False) for child in reversed(table[key].inputs))
    return tuple(ordered)


@dataclass(frozen=True)
class SketchModel:
    document: SketchDocument
    operations: tuple[SketchOperation, ...] = ()
    output_id: str | None = None
    constraints: tuple = ()
    name: str = "Sketch"

    def __post_init__(self):
        if not isinstance(self.document, SketchDocument):
            raise ModelError("INVALID_DOCUMENT", "expected a sketch source document")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelError("INVALID_NAME", "sketch name must be nonempty")
        operations = _sequence(self.operations, "operations")
        constraints = _sequence(self.constraints, "constraints")
        operation_order(operations)
        if self.output_id is not None:
            _id(self.output_id)
            operation_order(operations, self.output_id)
        entities = {e.id: e for e in self.document.entities}
        for op in operations:
            if any(key not in entities for key in op.source_ids):
                raise ModelError("MISSING_SOURCE", f"missing source of {op.id}")
            if op.kind == OperationKind.CIRCLE and not isinstance(
                entities[op.sources[0]], CircleEntity
            ):
                raise ModelError(
                    "INVALID_SOURCE", "circle operation needs a circle entity"
                )
            if (
                op.kind == OperationKind.PICK
                and op.recipe.document_id != self.document.id
            ):
                raise ModelError(
                    "INVALID_RECIPE", "region belongs to a different sketch"
                )
        if constraints:
            from .constraints import Constraint, validate_constraints

            if not all(isinstance(c, Constraint) for c in constraints):
                raise ModelError("INVALID_CONSTRAINT", "expected Constraint values")
            ids = [c.id for c in constraints]
            if len(ids) != len(set(ids)):
                raise ModelError("DUPLICATE_ID", "duplicate constraint ID")
            sources = set(entities) | {p.id for p in self.document.points}
            if any(ref not in sources for c in constraints for ref in c.references):
                raise ModelError(
                    "MISSING_SOURCE", "constraint references a missing source"
                )
            validate_constraints(self.document, constraints)
        object.__setattr__(self, "operations", operations)
        object.__setattr__(self, "constraints", constraints)

    @property
    def id(self):
        return self.document.id

    @property
    def revision(self):
        return self.document.revision

    def operation(self, operation_id):
        return next((op for op in self.operations if op.id == operation_id), None)

    def revised(self, **changes):
        """Produce one command candidate; caller must solve/rebuild before commit."""
        document = changes.pop("document", self.document)
        candidate = replace(
            self, document=replace(document, revision=self.revision), **changes
        )
        if candidate == self:
            return self
        return replace(
            candidate, document=replace(candidate.document, revision=self.revision + 1)
        )

    def replace_operation(self, operation):
        if self.operation(operation.id) is None:
            raise ModelError("MISSING_INPUT", "operation to replace is missing")
        return self.revised(
            operations=tuple(
                operation if op.id == operation.id else op for op in self.operations
            )
        )

    def to_packet(self):
        return {
            "format": "easel.model",
            "version": 1,
            "name": self.name,
            "document": self.document.to_packet(),
            "output_id": self.output_id,
            "operations": [op.to_packet() for op in self.operations],
            "constraints": [c.to_packet() for c in self.constraints],
        }

    @classmethod
    def from_packet(cls, packet):
        _keys(
            packet,
            {
                "format",
                "version",
                "name",
                "document",
                "output_id",
                "operations",
                "constraints",
            },
        )
        _format(packet, "easel.model")
        from .constraints import Constraint

        return cls(
            SketchDocument.from_packet(packet["document"]),
            tuple(
                SketchOperation.from_packet(p)
                for p in _sequence(packet["operations"], "operations")
            ),
            packet["output_id"],
            tuple(
                Constraint.from_packet(p)
                for p in _sequence(packet["constraints"], "constraints")
            ),
            packet["name"],
        )

    def to_json(self):
        return _dump(self.to_packet())

    @classmethod
    def from_json(cls, text):
        return cls.from_packet(_load(text))


@dataclass(frozen=True)
class Workspace:
    sketches: tuple[SketchModel, ...] = ()
    active_sketch_id: str | None = None

    def __post_init__(self):
        sketches = _sequence(self.sketches, "sketches")
        if not all(isinstance(model, SketchModel) for model in sketches):
            raise ModelError("INVALID_MODEL", "expected sketch models")
        ids = [model.id for model in sketches]
        if len(ids) != len(set(ids)):
            raise ModelError("DUPLICATE_ID", "duplicate sketch ID")
        if self.active_sketch_id is not None and self.active_sketch_id not in ids:
            raise ModelError("MISSING_SKETCH", "active sketch is missing")
        object.__setattr__(self, "sketches", sketches)

    def sketch(self, sketch_id=None):
        key = self.active_sketch_id if sketch_id is None else sketch_id
        return next((s for s in self.sketches if s.id == key), None)

    def with_sketch(self, model, *, activate=False):
        if not isinstance(model, SketchModel):
            raise ModelError("INVALID_MODEL", "expected sketch model")
        sketches = tuple(model if s.id == model.id else s for s in self.sketches)
        if self.sketch(model.id) is None:
            sketches += (model,)
        return Workspace(sketches, model.id if activate else self.active_sketch_id)

    def to_packet(self):
        return {
            "format": "easel.workspace",
            "version": 1,
            "active_sketch_id": self.active_sketch_id,
            "sketches": [s.to_packet() for s in self.sketches],
        }

    @classmethod
    def from_packet(cls, packet):
        _keys(packet, {"format", "version", "active_sketch_id", "sketches"})
        _format(packet, "easel.workspace")
        return cls(
            tuple(
                SketchModel.from_packet(p)
                for p in _sequence(packet["sketches"], "sketches")
            ),
            packet["active_sketch_id"],
        )

    def to_json(self):
        return _dump(self.to_packet())

    @classmethod
    def from_json(cls, text):
        return cls.from_packet(_load(text))


def _format(packet, name):
    if (
        packet["format"] != name
        or type(packet["version"]) is not int
        or packet["version"] != 1
    ):
        raise ModelError("UNSUPPORTED_SCHEMA", "unsupported Easel schema")
