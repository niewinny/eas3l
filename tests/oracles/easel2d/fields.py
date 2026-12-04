"""Headless reference fields and an immutable, typed 2D evaluation tape.

Coordinates and field values use millimetres. Hard min/max compositions are
certified 1-Lipschitz fields, not exact exposed-boundary distances. In particular,
A minus itself retains zero contacts. Contributor IDs describe reachable source
dependencies; they are not weighted boundary witnesses.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from numbers import Real


PACKET_VERSION = 1


class FieldValidationError(ValueError):
    """A rejected field value or graph, with a stable diagnostic code."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class FieldKind(str, Enum):
    CIRCLE = "CIRCLE"
    BOX = "BOX"
    HALF_PLANE = "HALF_PLANE"
    UNION = "UNION"
    INTERSECTION = "INTERSECTION"
    DIFFERENCE = "DIFFERENCE"


class DistanceGuarantee(str, Enum):
    EXACT_DISTANCE = "EXACT_DISTANCE"
    DISTANCE_BOUND = "DISTANCE_BOUND"
    IMPLICIT_ONLY = "IMPLICIT_ONLY"


_PRIMITIVE_PARAMETERS = {
    FieldKind.CIRCLE: 3,
    FieldKind.BOX: 4,
    FieldKind.HALF_PLANE: 4,
}


def _identifier(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FieldValidationError("INVALID_ID", f"{label} must be a nonempty string")
    return value


def _sequence(value, label: str) -> tuple:
    if not isinstance(value, (tuple, list)):
        raise FieldValidationError(
            "INVALID_SEQUENCE", f"{label} must be a list or tuple"
        )
    return tuple(value)


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise FieldValidationError("INVALID_NUMBER", f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise FieldValidationError(
            "INVALID_NUMBER", f"{label} is out of range"
        ) from exc
    if not math.isfinite(result):
        raise FieldValidationError("NONFINITE_NUMBER", f"{label} must be finite")
    return result


@dataclass(frozen=True)
class FieldNode:
    """An operation identity with ordered inputs and resolved primitive data."""

    id: str
    kind: FieldKind
    inputs: tuple[str, ...] = ()
    parameters: tuple[float, ...] = ()
    source_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _identifier(self.id, "node ID")
        if not isinstance(self.kind, FieldKind):
            raise FieldValidationError("INVALID_KIND", "kind must be a FieldKind")
        inputs = tuple(
            _identifier(x, "input ID") for x in _sequence(self.inputs, "inputs")
        )
        parameters = tuple(
            _number(x, "parameter") for x in _sequence(self.parameters, "parameters")
        )
        sources = tuple(
            _identifier(x, "source ID")
            for x in _sequence(self.source_ids, "source_ids")
        )
        if len(set(sources)) != len(sources):
            raise FieldValidationError(
                "DUPLICATE_SOURCE", "source IDs must be unique per node"
            )
        arity = 0 if self.kind in _PRIMITIVE_PARAMETERS else 2
        count = _PRIMITIVE_PARAMETERS.get(self.kind, 0)
        if len(inputs) != arity or len(parameters) != count:
            raise FieldValidationError(
                "INVALID_ARITY",
                f"{self.kind.value} needs {arity} inputs and {count} parameters",
            )
        if self.kind == FieldKind.CIRCLE and parameters[2] <= 0:
            raise FieldValidationError("INVALID_SIZE", "circle radius must be positive")
        if self.kind == FieldKind.BOX and min(parameters[2:]) <= 0:
            raise FieldValidationError(
                "INVALID_SIZE", "box half extents must be positive"
            )
        if self.kind == FieldKind.HALF_PLANE:
            length = math.hypot(*parameters[2:])
            if not math.isclose(length, 1.0, rel_tol=0.0, abs_tol=1e-12):
                raise FieldValidationError(
                    "INVALID_NORMAL", "half-plane normal must be unit length"
                )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "source_ids", sources)


def _postorder(table: Mapping[str, FieldNode], roots: Iterable[str]) -> tuple[str, ...]:
    """Input-first traversal with explicit frames, including deep boolean chains."""
    state: dict[str, int] = {}
    ordered = []
    for root in roots:
        stack = [(root, False)]
        while stack:
            node_id, exiting = stack.pop()
            if exiting:
                state[node_id] = 2
                ordered.append(node_id)
                continue
            if state.get(node_id) == 2:
                continue
            if state.get(node_id) == 1:
                raise FieldValidationError("CYCLE", f"field cycle reaches {node_id!r}")
            state[node_id] = 1
            stack.append((node_id, True))
            stack.extend((child, False) for child in reversed(table[node_id].inputs))
    return tuple(ordered)


def _validate_graph(
    nodes: tuple[FieldNode, ...], output_id: str
) -> dict[str, FieldNode]:
    table = {}
    for node in nodes:
        if not isinstance(node, FieldNode):
            raise FieldValidationError(
                "INVALID_NODE", "graph nodes must be FieldNode values"
            )
        if node.id in table:
            raise FieldValidationError(
                "DUPLICATE_ID", f"duplicate field ID {node.id!r}"
            )
        table[node.id] = node
    if output_id not in table:
        raise FieldValidationError("MISSING_OUTPUT", f"missing output {output_id!r}")
    for node in nodes:
        for reference in node.inputs:
            if reference not in table:
                raise FieldValidationError(
                    "MISSING_INPUT",
                    f"{node.id!r} references missing input {reference!r}",
                )
    _postorder(table, sorted(table))
    return table


def _record(value, expected: set[str], label: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise FieldValidationError("INVALID_PACKET", f"invalid {label} fields")
    return value


@dataclass(frozen=True)
class FieldGraph:
    """Resolved reference graph; source documents remain authoritative."""

    nodes: tuple[FieldNode, ...]
    output_id: str

    def __post_init__(self):
        nodes = _sequence(self.nodes, "nodes")
        _identifier(self.output_id, "output ID")
        _validate_graph(nodes, self.output_id)
        object.__setattr__(
            self, "nodes", tuple(sorted(nodes, key=lambda node: node.id))
        )

    def replaced(self, node: FieldNode) -> FieldGraph:
        """Replace one existing identity, validating without changing this graph."""
        if not isinstance(node, FieldNode):
            raise FieldValidationError(
                "INVALID_NODE", "replacement must be a FieldNode"
            )
        if node.id not in {existing.id for existing in self.nodes}:
            raise FieldValidationError(
                "MISSING_INPUT", f"cannot replace absent node {node.id!r}"
            )
        return FieldGraph(
            tuple(
                node if existing.id == node.id else existing for existing in self.nodes
            ),
            self.output_id,
        )

    def to_packet(self) -> dict:
        return {
            "version": PACKET_VERSION,
            "units": "mm",
            "output_id": self.output_id,
            "nodes": [
                {
                    "id": node.id,
                    "kind": node.kind.value,
                    "inputs": list(node.inputs),
                    "parameters": list(node.parameters),
                    "source_ids": list(node.source_ids),
                }
                for node in self.nodes
            ],
        }

    @classmethod
    def from_packet(cls, packet: Mapping) -> FieldGraph:
        packet = _record(
            packet, {"version", "units", "output_id", "nodes"}, "graph packet"
        )
        if type(packet["version"]) is not int or packet["version"] != PACKET_VERSION:
            raise FieldValidationError(
                "UNSUPPORTED_VERSION", "unsupported field packet version"
            )
        if packet["units"] != "mm":
            raise FieldValidationError(
                "UNSUPPORTED_UNITS", "field packet units must be mm"
            )
        nodes = []
        for raw in _sequence(packet["nodes"], "packet nodes"):
            raw = _record(
                raw, {"id", "kind", "inputs", "parameters", "source_ids"}, "node packet"
            )
            try:
                kind = FieldKind(raw["kind"])
            except (ValueError, TypeError) as exc:
                raise FieldValidationError(
                    "INVALID_KIND", "unknown field packet kind"
                ) from exc
            nodes.append(
                FieldNode(
                    raw["id"], kind, raw["inputs"], raw["parameters"], raw["source_ids"]
                )
            )
        return cls(tuple(nodes), packet["output_id"])


@dataclass(frozen=True)
class FieldInstruction:
    """One typed instruction; inputs address earlier result slots."""

    node: FieldNode
    input_slots: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.node, FieldNode):
            raise FieldValidationError(
                "INVALID_NODE", "instruction requires a FieldNode"
            )
        slots = _sequence(self.input_slots, "input slots")
        if any(type(slot) is not int for slot in slots):
            raise FieldValidationError("INVALID_SLOT", "input slots must be integers")
        object.__setattr__(self, "input_slots", slots)


@dataclass(frozen=True)
class FieldSample:
    value: float
    guarantee: DistanceGuarantee
    operation_id: str
    contributors: tuple[str, ...]


@dataclass(frozen=True)
class FieldTape:
    instructions: tuple[FieldInstruction, ...]
    output_slot: int
    guarantee: DistanceGuarantee = field(init=False)
    contributors: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        instructions = _sequence(self.instructions, "instructions")
        if type(self.output_slot) is not int or not 0 <= self.output_slot < len(
            instructions
        ):
            raise FieldValidationError("INVALID_SLOT", "output slot is out of range")
        nodes = []
        for index, instruction in enumerate(instructions):
            if not isinstance(instruction, FieldInstruction):
                raise FieldValidationError(
                    "INVALID_INSTRUCTION", "expected a FieldInstruction"
                )
            if any(not 0 <= slot < index for slot in instruction.input_slots):
                raise FieldValidationError(
                    "INVALID_SLOT", "inputs must address earlier results"
                )
            references = tuple(nodes[slot].id for slot in instruction.input_slots)
            if references != instruction.node.inputs:
                raise FieldValidationError(
                    "INVALID_SLOT", "input slots must match node references"
                )
            nodes.append(instruction.node)
        output_id = nodes[self.output_slot].id
        table = _validate_graph(tuple(nodes), output_id)
        reachable = _postorder(table, (output_id,))
        if len(reachable) != len(nodes):
            raise FieldValidationError(
                "UNREACHABLE_INSTRUCTION", "tape contains unreachable instructions"
            )
        guarantee = (
            DistanceGuarantee.EXACT_DISTANCE
            if nodes[self.output_slot].kind in _PRIMITIVE_PARAMETERS
            else DistanceGuarantee.DISTANCE_BOUND
        )
        sources = tuple(
            dict.fromkeys(source for node in nodes for source in node.source_ids)
        )
        object.__setattr__(self, "instructions", instructions)
        object.__setattr__(self, "guarantee", guarantee)
        object.__setattr__(self, "contributors", sources)

    def evaluate(self, point: tuple[float, float]) -> FieldSample:
        """Evaluate one local point; no world placement or Blender state is read."""
        try:
            coordinates = tuple(point)
        except TypeError as exc:
            raise FieldValidationError(
                "INVALID_POINT", "point needs two coordinates"
            ) from exc
        if len(coordinates) != 2:
            raise FieldValidationError("INVALID_POINT", "point needs two coordinates")
        x, y = (_number(value, "query coordinate") for value in coordinates)
        values = []
        for instruction in self.instructions:
            node = instruction.node
            p = node.parameters
            if node.kind == FieldKind.CIRCLE:
                value = math.hypot(x - p[0], y - p[1]) - p[2]
            elif node.kind == FieldKind.BOX:
                dx, dy = abs(x - p[0]) - p[2], abs(y - p[1]) - p[3]
                value = math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0)
            elif node.kind == FieldKind.HALF_PLANE:
                # Divide out tolerated unit-vector roundoff as well.
                value = ((x - p[0]) * p[2] + (y - p[1]) * p[3]) / math.hypot(p[2], p[3])
            else:
                a, b = (values[slot] for slot in instruction.input_slots)
                if node.kind == FieldKind.UNION:
                    value = min(a, b)
                elif node.kind == FieldKind.INTERSECTION:
                    value = max(a, b)
                else:
                    value = max(a, -b)
            if not math.isfinite(value):
                raise FieldValidationError(
                    "NONFINITE_RESULT", f"evaluation overflow at {node.id!r}"
                )
            values.append(value)
        output = self.instructions[self.output_slot].node.id
        return FieldSample(
            values[self.output_slot], self.guarantee, output, self.contributors
        )

    def evaluate_many(
        self, points: Iterable[tuple[float, float]]
    ) -> tuple[FieldSample, ...]:
        """Scalar-reference batch evaluation; no vectorization claim is made."""
        return tuple(self.evaluate(point) for point in points)

    def to_packet(self) -> dict:
        return {
            "version": PACKET_VERSION,
            "units": "mm",
            "output_slot": self.output_slot,
            "guarantee": self.guarantee.value,
            "contributors": list(self.contributors),
            "instructions": [
                {
                    "id": item.node.id,
                    "kind": item.node.kind.value,
                    "input_slots": list(item.input_slots),
                    "parameters": list(item.node.parameters),
                    "source_ids": list(item.node.source_ids),
                }
                for item in self.instructions
            ],
        }


def compile_field(graph: FieldGraph) -> FieldTape:
    """Validate all nodes and compile the reachable DAG without recursion."""
    if not isinstance(graph, FieldGraph):
        raise FieldValidationError(
            "INVALID_GRAPH", "compile_field requires a FieldGraph"
        )
    table = _validate_graph(graph.nodes, graph.output_id)
    ordered = _postorder(table, (graph.output_id,))
    slots = {node_id: index for index, node_id in enumerate(ordered)}
    instructions = tuple(
        FieldInstruction(
            table[node_id], tuple(slots[child] for child in table[node_id].inputs)
        )
        for node_id in ordered
    )
    return FieldTape(instructions, slots[graph.output_id])
