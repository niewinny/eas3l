"""Atomic Easel edits, revision-checked previews and headless undo/redo.

Blender owns host undo. This session is the reference command boundary and is
also useful to frontends that do not have an undo system of their own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .document import (
    ArcEntity,
    CircleEntity,
    LineEntity,
    Point,
    SketchDocument,
    _id,
    _pair,
    _scalar,
)
from .geometry import Arc2, RectDomain, RigidPlaneFrame
from .model import ModelError, OperationKind, SketchModel, SketchOperation, Workspace


class CommandError(ModelError):
    def __init__(self, code, message, report=None):
        self.report = report
        super().__init__(code, message)


def create_sketch(sketch_id, *, name="Sketch", plane=None, domain=None):
    return SketchModel(
        SketchDocument(
            sketch_id,
            plane or RigidPlaneFrame(),
            domain or RectDomain((-100, -100), (100, 100)),
        ),
        name=name,
    )


def _solve(document, constraints, targets=None, *, exact=False):
    from .solver import solve_constraints

    result = solve_constraints(document, constraints, targets, exact_targets=exact)
    if not result.report.success:
        status = getattr(result.report.status, "value", result.report.status)
        raise CommandError(
            str(status), "the edit cannot satisfy the sketch constraints", result.report
        )
    return result.document


def _finish(
    model,
    document=None,
    *,
    constraints=None,
    operations=None,
    output_id=None,
    change_output=False,
    solve=True,
):
    document = model.document if document is None else document
    constraints = model.constraints if constraints is None else tuple(constraints)
    if solve and (
        constraints or any(isinstance(e, ArcEntity) for e in document.entities)
    ):
        document = _solve(document, constraints)
    changes = {"document": document, "constraints": constraints}
    if operations is not None:
        changes["operations"] = tuple(operations)
    if change_output:
        changes["output_id"] = output_id
    return model.revised(**changes)


def apply_drawing(model, intent, id_base, *, boolean="UNION", target_id=None):
    """Commit an already accepted intent as source geometry and relationships.

    A LINE/ARC creates a cutter only; choosing its region is a separate command.
    SEPARATE creates an independent output and makes it the active output.
    """
    from .constraints import Constraint, ConstraintKind
    from .interaction import DrawingIntent, DrawingKind

    _id(id_base)
    if not isinstance(intent, DrawingIntent):
        raise CommandError("INVALID_INTENT", "expected a completed drawing intent")

    if (
        intent.observed_document_id != model.id
        or intent.observed_revision != model.revision
    ):
        raise CommandError(
            "STALE_PREVIEW", "drawing was started from another sketch revision"
        )
    points = list(model.document.points)
    entities = list(model.document.entities)
    constraints = list(model.constraints)
    used = (
        {p.id for p in points}
        | {e.id for e in entities}
        | {op.id for op in model.operations}
    )

    def fresh(suffix):
        key = f"{id_base}:{suffix}"
        if key in used:
            raise CommandError("DUPLICATE_ID", "drawing IDs already exist")
        used.add(key)
        return key

    def point(position, suffix, reference=None, role="authored"):
        if reference is not None:
            existing = next((p for p in points if p.id == reference), None)
            if existing is None:
                raise CommandError("MISSING_SOURCE", "snapped point no longer exists")
            if math.dist(existing.position, _pair(position)) > max(
                1e-7, 1e-10 * model.document.domain.diagonal
            ):
                raise CommandError(
                    "INVALID_SNAP", "point reference does not match its source position"
                )
            return reference
        key = fresh(suffix)
        points.append(Point(key, position, role))
        return key

    positions = [p.position for p in intent.points]
    refs = [p.point_id for p in intent.points]
    material = None
    kind = intent.kind
    if kind == DrawingKind.LINE:
        ids = tuple(
            point(p, f"p{i}", ref)
            for i, (p, ref) in enumerate(zip(positions, refs, strict=True))
        )
        entities.append(LineEntity(fresh("line"), *ids))
    elif kind == DrawingKind.CIRCLE:
        center = point(positions[0], "center", refs[0])
        entity_id = fresh("circle")
        entities.append(CircleEntity(entity_id, center, intent.parameter("radius")))
        material = SketchOperation(
            fresh("profile"), OperationKind.CIRCLE, sources=(entity_id,)
        )
    elif kind == DrawingKind.ARC:
        arc = Arc2.from_sagitta(positions[0], positions[1], intent.parameter("sagitta"))
        start = point(arc.start, "p0", refs[0])
        end = point(arc.end, "p1", refs[1])
        center = point(arc.center, "center", role="implicit_center")
        entities.append(ArcEntity(fresh("arc"), start, end, center, arc.clockwise))
    elif kind == DrawingKind.RECTANGLE:
        angle = intent.parameter("axis_angle", model.document.drawing_axis_angle)
        c, s = math.cos(angle), math.sin(angle)
        a, opposite = positions
        delta = (opposite[0] - a[0], opposite[1] - a[1])
        width, height = c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]
        if width == 0 or height == 0:
            raise CommandError(
                "INVALID_GEOMETRY", "rectangle needs nonzero width and height"
            )
        corners = (
            a,
            (a[0] + c * width, a[1] + s * width),
            opposite,
            (a[0] - s * height, a[1] + c * height),
        )
        ids = tuple(
            point(p, f"p{i}", refs[0] if i == 0 else refs[1] if i == 2 else None)
            for i, p in enumerate(corners)
        )
        lines = []
        for i in range(4):
            key = fresh(f"edge{i}")
            lines.append(key)
            entities.append(LineEntity(key, ids[i], ids[(i + 1) % 4]))
            relation = (
                ConstraintKind.HORIZONTAL if i % 2 == 0 else ConstraintKind.VERTICAL
            )
            constraints.append(
                Constraint(fresh(f"rectangle{i}"), relation, (key,), datum_angle=angle)
            )
        material = SketchOperation(
            fresh("profile"), OperationKind.PATH, rings=(tuple(lines),)
        )
    else:
        raise CommandError("UNSUPPORTED_TOOL", "drawing intent is not supported")
    document = replace(model.document, points=tuple(points), entities=tuple(entities))
    operations = list(model.operations)
    output = model.output_id
    if material is not None:
        operations.append(material)
        target = model.output_id if target_id is None else target_id
        if boolean == "SEPARATE" or target is None:
            output = material.id
        else:
            try:
                operation_kind = OperationKind(boolean)
            except (TypeError, ValueError) as exc:
                raise CommandError("INVALID_OPERATION", "unknown boolean kind") from exc
            if operation_kind not in (
                OperationKind.UNION,
                OperationKind.INTERSECTION,
                OperationKind.DIFFERENCE,
            ):
                raise CommandError(
                    "INVALID_OPERATION", "choose a hard drawing operation"
                )
            output = fresh("join")
            operations.append(
                SketchOperation(output, operation_kind, inputs=(target, material.id))
            )
    return _finish(
        model,
        document,
        constraints=constraints,
        operations=operations,
        output_id=output,
        change_output=True,
    )


def add_constraint(model, constraint):
    return _finish(model, constraints=(*model.constraints, constraint))


def remove_constraint(model, constraint_id):
    if not any(c.id == constraint_id for c in model.constraints):
        raise CommandError("MISSING_CONSTRAINT", "constraint does not exist")
    return _finish(
        model, constraints=tuple(c for c in model.constraints if c.id != constraint_id)
    )


def change_operation(model, operation_id, *, kind=None, inputs=None, blend_width=None):
    operation = model.operation(operation_id)
    if operation is None:
        raise CommandError("MISSING_INPUT", "operation does not exist")
    changes = {}
    if kind is not None:
        changes["kind"] = OperationKind(kind)
    if inputs is not None:
        changes["inputs"] = tuple(inputs)
    if blend_width is not None:
        changes["blend_width"] = blend_width
    return model.replace_operation(replace(operation, **changes))


def set_output(model, operation_id):
    return model.revised(output_id=operation_id)


def choose_region(model, point, id_base, *, sources=None, restrict_to_output=True):
    from .compiler import compile_profile
    from .regions import make_recipe
    from .topology import build_arrangement

    arrangement = build_arrangement(model.document, sources)
    cell = arrangement.pick(point)
    if cell is None:
        raise CommandError("REGION_MISSING", "no region at that point")
    target = model.output_id if restrict_to_output else None
    if target is not None and compile_profile(model, target).evaluate(point).value >= 0:
        raise CommandError(
            "OUTSIDE_TARGET", "choose a region inside the current target"
        )
    picked_id = id_base if target is None else id_base + ":cell"
    recipe = make_recipe(arrangement, cell, picked_id)
    operation = SketchOperation(
        picked_id, OperationKind.PICK, sources=arrangement.source_ids, recipe=recipe
    )
    operations = (*model.operations, operation)
    output = operation.id
    if target is not None:
        keep = SketchOperation(
            id_base, OperationKind.INTERSECTION, (target, operation.id)
        )
        operations += (keep,)
        output = keep.id
    return model.revised(operations=operations, output_id=output)


def transform_sources(
    model,
    references,
    *,
    translation=(0, 0),
    angle=0.0,
    scale=1.0,
    pivot=(0, 0),
    exact=False,
):
    """Move each shared variable once, respecting existing hard dimensions."""
    translation, pivot = _pair(translation), _pair(pivot)
    angle, scale = _scalar(angle), _scalar(scale)
    if scale <= 0:
        raise CommandError("INVALID_SCALE", "scale must be positive and uniform")
    point_ids = {p.id for p in model.document.points}
    entities = {e.id: e for e in model.document.entities}
    selected, circles = set(), set()
    for reference in references:
        if not isinstance(reference, str) and reference.kind not in ("point", "entity"):
            raise CommandError(
                "INVALID_SELECTION", "this transform edits source points and entities"
            )
        key = reference if isinstance(reference, str) else reference.id
        if key in point_ids:
            selected.add(key)
        elif key in entities:
            entity = entities[key]
            if isinstance(entity, CircleEntity):
                selected.add(entity.center)
                circles.add(entity.id)
            elif isinstance(entity, ArcEntity):
                selected.update((entity.start, entity.end, entity.center))
            else:
                selected.update((entity.start, entity.end))
        else:
            raise CommandError("MISSING_SOURCE", "selected source no longer exists")
    c, s = math.cos(angle), math.sin(angle)
    targets = {}
    for point in model.document.points:
        if point.id in selected:
            x, y = point.position[0] - pivot[0], point.position[1] - pivot[1]
            targets[point.id] = _pair(
                (
                    pivot[0] + translation[0] + scale * (c * x - s * y),
                    pivot[1] + translation[1] + scale * (s * x + c * y),
                )
            )
    replacements = tuple(
        replace(e, radius=e.radius * scale)
        if isinstance(e, CircleEntity) and e.id in circles
        else e
        for e in model.document.entities
    )
    document = replace(model.document, entities=replacements)
    if model.constraints or any(isinstance(e, ArcEntity) for e in document.entities):
        document = _solve(document, model.constraints, targets, exact=exact)
    else:
        document = replace(
            document,
            points=tuple(
                replace(p, position=targets[p.id]) if p.id in targets else p
                for p in document.points
            ),
        )
    if exact:
        for entity in replacements:
            if isinstance(entity, CircleEntity) and entity.id in circles:
                actual = next(e.radius for e in document.entities if e.id == entity.id)
                if not math.isclose(actual, entity.radius, rel_tol=1e-8, abs_tol=1e-6):
                    raise CommandError(
                        "BLOCKED_BY_CONSTRAINTS", "a driving radius blocks the scale"
                    )
    return _finish(model, document, solve=False)


def validate_model(model):
    """Reject invalid source/constraint/region states before saving or committing."""
    from .compiler import compile_profile

    if model.constraints:
        targets = {p.id: p.position for p in model.document.points}
        solved = _solve(model.document, model.constraints, targets, exact=True)
        for before, after in zip(model.document.entities, solved.entities, strict=True):
            if isinstance(before, CircleEntity) and not math.isclose(
                before.radius, after.radius, rel_tol=1e-8, abs_tol=1e-6
            ):
                raise CommandError(
                    "INVALID_SAVED_CONSTRAINTS",
                    "saved geometry violates a driving radius",
                )
    for operation in model.operations:
        compile_profile(model, operation.id)
    return model


@dataclass(frozen=True)
class CommandPreview:
    generation: int
    workspace: Workspace | None
    code: str = "OK"
    message: str = ""
    report: object | None = None
    owner: object | None = None

    @property
    def valid(self):
        return self.workspace is not None and self.code == "OK"


class EaselSession:
    def __init__(self, workspace=None):
        self.workspace = Workspace() if workspace is None else workspace
        if not isinstance(self.workspace, Workspace):
            raise CommandError("INVALID_WORKSPACE", "expected an Easel workspace")
        self.generation = 0
        self._owner = object()
        self._pending = None
        self._history = [self.workspace]
        self._cursor = 0

    def preview(self, edit):
        self.generation += 1
        generation = self.generation
        try:
            candidate = edit(self.workspace)
            if not isinstance(candidate, Workspace):
                raise CommandError(
                    "INVALID_WORKSPACE", "command must return a workspace"
                )
            for model in candidate.sketches:
                if model != self.workspace.sketch(model.id):
                    validate_model(model)
            result = CommandPreview(generation, candidate, owner=self._owner)
        except (ValueError, KeyError) as exc:
            result = CommandPreview(
                generation,
                None,
                getattr(exc, "code", "INVALID_EDIT"),
                str(exc),
                getattr(exc, "report", None),
                self._owner,
            )
        if generation == self.generation:
            self._pending = result
        return result

    def preview_model(self, edit, sketch_id=None):
        def apply(workspace):
            model = workspace.sketch(sketch_id)
            if model is None:
                raise CommandError("MISSING_SKETCH", "choose a sketch first")
            return workspace.with_sketch(edit(model))

        return self.preview(apply)

    def commit(self, preview):
        if (
            not isinstance(preview, CommandPreview)
            or preview is not self._pending
            or preview.owner is not self._owner
            or preview.generation != self.generation
        ):
            raise CommandError(
                "STALE_PREVIEW", "preview was superseded, undone or cancelled"
            )
        if not preview.valid:
            raise CommandError(preview.code, preview.message, preview.report)
        if preview.workspace != self.workspace:
            self._history = self._history[: self._cursor + 1]
            self._history.append(preview.workspace)
            self._cursor += 1
            self.workspace = preview.workspace
        self.generation += 1
        self._pending = None
        return self.workspace

    def cancel(self):
        self.generation += 1
        self._pending = None

    def activate(self, sketch_id):
        self.workspace = replace(self.workspace, active_sketch_id=sketch_id)
        self._history[self._cursor] = self.workspace
        self.generation += 1
        self._pending = None

    def undo(self):
        if self._cursor:
            self._cursor -= 1
            self.workspace = self._history[self._cursor]
        self.generation += 1
        self._pending = None
        return self.workspace

    def redo(self):
        if self._cursor + 1 < len(self._history):
            self._cursor += 1
            self.workspace = self._history[self._cursor]
        self.generation += 1
        self._pending = None
        return self.workspace

    @classmethod
    def from_json(cls, text):
        workspace = Workspace.from_json(text)
        for model in workspace.sketches:
            validate_model(model)
        return cls(workspace)
