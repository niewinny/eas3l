"""Local NumPy constraints with independently verified hard feasibility.

Residuals use forward analytic differentiation, not finite differences. Cursor
targets use the hard Jacobian's nullspace and feasibility reprojection. Rank and
redundancy are local diagnostics, not global uniqueness or minimum conflict sets.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Protocol, runtime_checkable

from .constraints import (
    ConstraintKind as K,
    ConstraintMode,
    ConstraintValidationError,
    _DIMENSIONS,
    _number,
    _shared_tangent_point,
    validate_constraints,
)
from .document import ArcEntity, CircleEntity, LineEntity, SketchDocument


class SolveStatus(str, Enum):
    UNDERCONSTRAINED = "UNDERCONSTRAINED"
    FULLY_CONSTRAINED = "FULLY_CONSTRAINED"
    REDUNDANT = "REDUNDANT"
    INCONSISTENT = "INCONSISTENT"
    NO_CONVERGENCE = "NO_CONVERGENCE"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    BRANCH_VIOLATION = "BRANCH_VIOLATION"
    BLOCKED_BY_CONSTRAINTS = "BLOCKED_BY_CONSTRAINTS"


@dataclass(frozen=True)
class SolveDiagnostic:
    code: str
    message: str
    references: tuple[str, ...] = ()


@dataclass(frozen=True)
class SolveReport:
    status: SolveStatus
    remaining_dof: int = 0
    rank: int = 0
    iterations: int = 0
    max_residual: float = 0.0
    conflicting_ids: tuple[str, ...] = ()
    redundant_ids: tuple[str, ...] = ()
    measurements: tuple[tuple[str, float], ...] = ()
    diagnostics: tuple[SolveDiagnostic, ...] = ()
    target_error: float = 0.0
    variable_count: int = 0

    @property
    def success(self) -> bool:
        return self.status in (
            SolveStatus.UNDERCONSTRAINED,
            SolveStatus.FULLY_CONSTRAINED,
            SolveStatus.REDUNDANT,
        )


@dataclass(frozen=True)
class SolveResult:
    document: SketchDocument
    report: SolveReport

    @property
    def success(self) -> bool:
        return self.report.success


@dataclass(frozen=True)
class SolverOptions:
    length_tolerance: float = 1e-7
    angle_tolerance: float = 1e-8
    rank_tolerance: float = 1e-11
    max_iterations: int = 100
    target_iterations: int = 32

    def __post_init__(self):
        for name in ("length_tolerance", "angle_tolerance", "rank_tolerance"):
            value = _number(getattr(self, name))
            if value <= 0:
                raise ValueError("solver tolerances must be positive")
            object.__setattr__(self, name, value)
        if self.rank_tolerance >= 1:
            raise ValueError("rank tolerance must be below one")
        for name in ("max_iterations", "target_iterations"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("iteration limits must be positive integers")


@runtime_checkable
class ConstraintSolverBackend(Protocol):
    def solve(
        self,
        document: SketchDocument,
        constraints,
        point_targets: Mapping[str, tuple[float, float]] | None = None,
        *,
        exact_targets: bool = False,
    ) -> SolveResult: ...


class _Jet:
    """Scalar plus exact chain-rule derivatives in the current variable basis."""

    __slots__ = ("value", "gradient")

    def __init__(self, value, gradient):
        self.value, self.gradient = float(value), gradient

    def _other(self, value):
        return value if isinstance(value, _Jet) else _Jet(value, self.gradient * 0.0)

    def __add__(self, other):
        other = self._other(other)
        return _Jet(self.value + other.value, self.gradient + other.gradient)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.value, -self.gradient)

    def __sub__(self, other):
        return self + -self._other(other)

    def __rsub__(self, other):
        return self._other(other) - self

    def __mul__(self, other):
        other = self._other(other)
        return _Jet(
            self.value * other.value,
            self.gradient * other.value + other.gradient * self.value,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other.value == 0:
            raise ValueError("singular constraint denominator")
        return _Jet(
            self.value / other.value,
            (self.gradient - (self.value / other.value) * other.gradient) / other.value,
        )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _norm(a):
    length = math.hypot(a[0].value, a[1].value)
    if length == 0:
        return _Jet(0.0, a[0].gradient * 0.0)
    return _Jet(
        length, (a[0].value * a[0].gradient + a[1].value * a[1].gradient) / length
    )


def _unit(a):
    length = _norm(a)
    if length.value < 1e-15:
        raise ValueError("degenerate source direction")
    return (a[0] / length, a[1] / length)


def _atan2(y, x):
    denominator = x.value * x.value + y.value * y.value
    if denominator == 0:
        raise ValueError("undefined source angle")
    return _Jet(
        math.atan2(y.value, x.value),
        (x.value * y.gradient - y.value * x.gradient) / denominator,
    )


def _wrap(angle):
    return _Jet(
        math.atan2(math.sin(angle.value), math.cos(angle.value)), angle.gradient
    )


class _Problem:
    def __init__(self, np, document, constraints, targets, options):
        self.np, self.document, self.constraints, self.options = (
            np,
            document,
            constraints,
            options,
        )
        self.points = {point.id: point for point in document.points}
        self.entities = {entity.id: entity for entity in document.entities}
        self.point_ids = tuple(sorted(self.points))
        self.circle_ids = tuple(
            sorted(
                entity.id
                for entity in document.entities
                if isinstance(entity, CircleEntity)
            )
        )
        self.indices = {
            point_id: 2 * index for index, point_id in enumerate(self.point_ids)
        }
        self.radius_indices = {
            entity_id: 2 * len(self.point_ids) + index
            for index, entity_id in enumerate(self.circle_ids)
        }
        self.count = 2 * len(self.point_ids) + len(self.circle_ids)
        self.scale = max(document.domain.diagonal, 1.0)
        self.origin = (
            self.points[self.point_ids[0]].position
            if self.point_ids
            else document.domain.minimum
        )
        coordinates = [
            coordinate
            for point_id in self.point_ids
            for coordinate in (
                (self.points[point_id].position[0] - self.origin[0]) / self.scale,
                (self.points[point_id].position[1] - self.origin[1]) / self.scale,
            )
        ]
        coordinates.extend(
            self.entities[entity_id].radius / self.scale
            for entity_id in self.circle_ids
        )
        self.initial = np.array(coordinates, dtype=float)
        self.identity = np.eye(self.count)
        self.linear_tol = options.length_tolerance / self.scale
        self.targets = targets
        self.target_indices = tuple(
            self.indices[point_id] + axis
            for point_id in sorted(targets)
            for axis in (0, 1)
        )
        self.target_values = np.array(
            [
                (targets[point_id][axis] - self.origin[axis]) / self.scale
                for point_id in sorted(targets)
                for axis in (0, 1)
            ],
            dtype=float,
        )
        self.arc_tolerances = {
            entity.id: max(
                1e-13,
                math.dist(
                    self.points[entity.start].position,
                    self.points[entity.center].position,
                )
                * 1e-11,
            )
            / self.scale
            for entity in self.entities.values()
            if isinstance(entity, ArcEntity)
        }
        self.tangent_points = {
            c.id: _shared_tangent_point(c, self.entities)
            for c in constraints
            if c.kind == K.TANGENT
        }
        self.tangent_branches = {}
        for constraint in constraints:
            if constraint.kind != K.TANGENT:
                continue
            a, b = (self.entities[ref] for ref in constraint.references[:2])
            if isinstance(a, ArcEntity) and isinstance(b, ArcEntity):
                p = self.points[self.tangent_points[constraint.id]].position
                u = tuple(p[i] - self.points[a.center].position[i] for i in (0, 1))
                v = tuple(p[i] - self.points[b.center].position[i] for i in (0, 1))
                self.tangent_branches[constraint.id] = (
                    constraint.datum[0]
                    if constraint.datum
                    else (1.0 if sum(u[i] * v[i] for i in (0, 1)) >= 0 else -1.0)
                )

    def _variables(self, coordinates):
        return [
            _Jet(value, self.identity[index]) for index, value in enumerate(coordinates)
        ]

    def _point(self, variables, point_id):
        index = self.indices[point_id]
        return (variables[index], variables[index + 1])

    def _line(self, variables, entity_id):
        entity = self.entities[entity_id]
        a, b = self._point(variables, entity.start), self._point(variables, entity.end)
        return a, _sub(b, a)

    def _round(self, variables, entity_id):
        entity = self.entities[entity_id]
        center = self._point(variables, entity.center)
        radius = (
            variables[self.radius_indices[entity_id]]
            if isinstance(entity, CircleEntity)
            else _norm(_sub(self._point(variables, entity.start), center))
        )
        return center, radius

    def _measure(self, variables, constraint):
        refs, kind = constraint.references, constraint.kind
        axis = (math.cos(constraint.datum_angle), math.sin(constraint.datum_angle))
        if kind == K.DISTANCE:
            return _norm(
                _sub(self._point(variables, refs[1]), self._point(variables, refs[0]))
            )
        if kind == K.LENGTH:
            return _norm(self._line(variables, refs[0])[1])
        if kind in (K.HORIZONTAL_DISTANCE, K.VERTICAL_DISTANCE):
            delta = _sub(
                self._point(variables, refs[1]), self._point(variables, refs[0])
            )
            return _dot(
                delta, axis if kind == K.HORIZONTAL_DISTANCE else (-axis[1], axis[0])
            )
        if kind in (K.RADIUS, K.DIAMETER):
            return self._round(variables, refs[0])[1] * (
                2.0 if kind == K.DIAMETER else 1.0
            )
        if kind == K.SIGNED_OFFSET:
            a = (
                self._point(variables, refs[0])
                if refs[0] in self.points
                else self._line(variables, refs[0])[0]
            )
            b, direction = self._line(variables, refs[1])
            return _cross(_unit(direction), _sub(a, b))
        if kind == K.ANGLE:
            u = _unit(self._line(variables, refs[0])[1])
            if len(refs) == 1:
                return _wrap(_atan2(u[1], u[0]) - constraint.datum_angle)
            v = _unit(self._line(variables, refs[1])[1])
            return _atan2(_cross(u, v), _dot(u, v))
        raise ValueError("relation is not a scalar dimension")

    def equations(self, coordinates):
        np, variables = self.np, self._variables(coordinates)
        rows, owners, tolerances = [], [], []

        def add(owner, residual, tolerance):
            rows.append(residual)
            owners.append(owner)
            tolerances.append(tolerance)

        def point_rows(owner, delta):
            for component in delta:
                add(owner, component, self.linear_tol)

        for entity in self.entities.values():
            if isinstance(entity, ArcEntity):
                center = self._point(variables, entity.center)
                r1 = _norm(_sub(self._point(variables, entity.start), center))
                r2 = _norm(_sub(self._point(variables, entity.end), center))
                add(f"@arc:{entity.id}", r1 - r2, self.arc_tolerances[entity.id])
        for constraint in self.constraints:
            if constraint.mode == ConstraintMode.REFERENCE:
                continue
            kind, refs, owner = constraint.kind, constraint.references, constraint.id
            axis = (math.cos(constraint.datum_angle), math.sin(constraint.datum_angle))
            if kind == K.FIXED_POINT:
                datum = tuple(
                    (constraint.datum[index] - self.origin[index]) / self.scale
                    for index in (0, 1)
                )
                point_rows(owner, _sub(self._point(variables, refs[0]), datum))
            elif kind == K.COINCIDENT:
                point_rows(
                    owner,
                    _sub(
                        self._point(variables, refs[0]), self._point(variables, refs[1])
                    ),
                )
            elif kind in (K.HORIZONTAL, K.VERTICAL):
                delta = (
                    self._line(variables, refs[0])[1]
                    if len(refs) == 1
                    else _sub(
                        self._point(variables, refs[1]), self._point(variables, refs[0])
                    )
                )
                add(
                    owner,
                    _dot(delta, (-axis[1], axis[0]) if kind == K.HORIZONTAL else axis),
                    self.linear_tol,
                )
            elif kind in (K.POINT_ON_LINE, K.POINT_ON_SEGMENT):
                anchor, direction = self._line(variables, refs[1])
                add(
                    owner,
                    _cross(
                        _unit(direction), _sub(self._point(variables, refs[0]), anchor)
                    ),
                    self.linear_tol,
                )
            elif kind in (K.POINT_ON_CIRCLE, K.POINT_ON_ARC):
                center, radius = self._round(variables, refs[1])
                add(
                    owner,
                    _norm(_sub(self._point(variables, refs[0]), center)) - radius,
                    self.linear_tol,
                )
            elif kind in (K.PARALLEL, K.PERPENDICULAR, K.COLLINEAR):
                a, u = self._line(variables, refs[0])
                b, v = self._line(variables, refs[1])
                add(
                    owner,
                    _dot(_unit(u), _unit(v))
                    if kind == K.PERPENDICULAR
                    else _cross(_unit(u), _unit(v)),
                    self.options.angle_tolerance,
                )
                if kind == K.COLLINEAR:
                    add(owner, _cross(_unit(v), _sub(a, b)), self.linear_tol)
            elif kind in _DIMENSIONS:
                measured = self._measure(variables, constraint)
                target = (
                    constraint.value
                    if kind == K.ANGLE
                    else constraint.value / self.scale
                )
                add(
                    owner,
                    _wrap(measured - target) if kind == K.ANGLE else measured - target,
                    self.options.angle_tolerance
                    if kind == K.ANGLE
                    else self.linear_tol,
                )
                if kind == K.SIGNED_OFFSET and refs[0] in self.entities:
                    u, v = (
                        self._line(variables, refs[0])[1],
                        self._line(variables, refs[1])[1],
                    )
                    add(owner, _cross(_unit(u), _unit(v)), self.options.angle_tolerance)
            elif kind == K.MIDPOINT:
                if len(refs) == 2:
                    entity = self.entities[refs[1]]
                    a, b = (
                        self._point(variables, entity.start),
                        self._point(variables, entity.end),
                    )
                else:
                    a, b = (
                        self._point(variables, refs[1]),
                        self._point(variables, refs[2]),
                    )
                midpoint = tuple((a[index] + b[index]) * 0.5 for index in (0, 1))
                point_rows(owner, _sub(self._point(variables, refs[0]), midpoint))
            elif kind == K.CONCENTRIC:
                point_rows(
                    owner,
                    _sub(
                        self._round(variables, refs[0])[0],
                        self._round(variables, refs[1])[0],
                    ),
                )
            elif kind == K.EQUAL_LENGTH:
                add(
                    owner,
                    _norm(self._line(variables, refs[0])[1])
                    - _norm(self._line(variables, refs[1])[1]),
                    self.linear_tol,
                )
            elif kind == K.EQUAL_RADIUS:
                add(
                    owner,
                    self._round(variables, refs[0])[1]
                    - self._round(variables, refs[1])[1],
                    self.linear_tol,
                )
            elif kind == K.TANGENT:
                a, b = (self.entities[reference] for reference in refs[:2])
                point = self._point(variables, self.tangent_points[owner])
                if isinstance(a, LineEntity) or isinstance(b, LineEntity):
                    line = a if isinstance(a, LineEntity) else b
                    arc = b if isinstance(a, LineEntity) else a
                    direction = self._line(variables, line.id)[1]
                    radial = _sub(point, self._point(variables, arc.center))
                    add(
                        owner,
                        _dot(_unit(direction), _unit(radial)),
                        self.options.angle_tolerance,
                    )
                else:
                    u = _sub(point, self._point(variables, a.center))
                    v = _sub(point, self._point(variables, b.center))
                    add(owner, _cross(_unit(u), _unit(v)), self.options.angle_tolerance)
            else:
                raise ValueError(f"unsupported constraint {kind.value}")
        residuals = np.array(
            [row.value / tol for row, tol in zip(rows, tolerances)], dtype=float
        )
        jacobian = np.array(
            [row.gradient / tol for row, tol in zip(rows, tolerances)], dtype=float
        ).reshape((len(rows), self.count))
        if not np.all(np.isfinite(residuals)) or not np.all(np.isfinite(jacobian)):
            raise ValueError("nonfinite constraint equation")
        return residuals, jacobian, tuple(owners)

    def geometry_issue(self, coordinates):
        if not self.np.all(self.np.isfinite(coordinates)):
            return SolveDiagnostic(
                "INVALID_GEOMETRY", "nonfinite candidate coordinates"
            )

        def point(point_id):
            index = self.indices[point_id]
            return coordinates[index : index + 2]

        for entity in self.entities.values():
            if isinstance(entity, CircleEntity):
                if coordinates[self.radius_indices[entity.id]] <= 0:
                    return SolveDiagnostic(
                        "INVALID_GEOMETRY",
                        "circle radius must stay positive",
                        (entity.id,),
                    )
            elif isinstance(entity, LineEntity):
                if self.np.linalg.norm(point(entity.end) - point(entity.start)) < 1e-15:
                    return SolveDiagnostic(
                        "INVALID_GEOMETRY", "line collapsed", (entity.id,)
                    )
            else:
                u, v = (
                    point(entity.start) - point(entity.center),
                    point(entity.end) - point(entity.center),
                )
                if (
                    min(
                        self.np.linalg.norm(u),
                        self.np.linalg.norm(v),
                        self.np.linalg.norm(point(entity.end) - point(entity.start)),
                    )
                    < 1e-15
                ):
                    return SolveDiagnostic(
                        "INVALID_GEOMETRY", "arc collapsed", (entity.id,)
                    )
                sweep = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
                if entity.clockwise and sweep > 0:
                    sweep -= math.tau
                elif not entity.clockwise and sweep < 0:
                    sweep += math.tau
                if abs(sweep) > math.pi + 1e-10:
                    return SolveDiagnostic(
                        "BRANCH_VIOLATION",
                        "arc would leave its stored minor branch",
                        (entity.id,),
                    )
        for constraint in self.constraints:
            if constraint.id in self.tangent_branches:
                a, b = (self.entities[ref] for ref in constraint.references[:2])
                p = point(self.tangent_points[constraint.id])
                u, v = p - point(a.center), p - point(b.center)
                if float(u @ v) * self.tangent_branches[constraint.id] < -1e-14:
                    return SolveDiagnostic(
                        "BRANCH_VIOLATION",
                        "arc tangency would change radius branch",
                        constraint.references,
                    )
        return None

    def domain_issue(self, coordinates):
        variables = self._variables(coordinates)
        for constraint in self.constraints:
            if constraint.mode == ConstraintMode.REFERENCE:
                continue
            if constraint.kind == K.POINT_ON_SEGMENT:
                a, u = self._line(variables, constraint.references[1])
                delta = _sub(self._point(variables, constraint.references[0]), a)
                parameter = _dot(delta, u).value / _dot(u, u).value
                tolerance = self.linear_tol / max(_norm(u).value, 1e-15)
                if not -tolerance <= parameter <= 1 + tolerance:
                    return SolveDiagnostic(
                        "BRANCH_VIOLATION",
                        "point lies outside the finite source segment",
                        constraint.references,
                    )
            elif constraint.kind == K.POINT_ON_ARC:
                entity = self.entities[constraint.references[1]]
                center = self._point(variables, entity.center)
                start, end = (
                    _sub(self._point(variables, entity.start), center),
                    _sub(self._point(variables, entity.end), center),
                )
                delta = _sub(self._point(variables, constraint.references[0]), center)
                start_angle, end_angle, angle = (
                    math.atan2(vector[1].value, vector[0].value)
                    for vector in (start, end, delta)
                )
                sign = -1 if entity.clockwise else 1
                sweep = (sign * (end_angle - start_angle)) % math.tau
                progress = (sign * (angle - start_angle)) % math.tau
                tolerance = self.options.angle_tolerance
                if progress > sweep + tolerance and math.tau - progress > tolerance:
                    return SolveDiagnostic(
                        "BRANCH_VIOLATION",
                        "point lies outside the stored arc interval",
                        constraint.references,
                    )
        return None

    def target_error(self, coordinates):
        if not self.target_indices:
            return 0.0
        residual = coordinates[list(self.target_indices)] - self.target_values
        return max(
            (
                math.hypot(*residual[index : index + 2]) * self.scale
                for index in range(0, len(residual), 2)
            ),
            default=0.0,
        )

    def measurements(self, coordinates):
        variables = self._variables(coordinates)
        return tuple(
            (
                constraint.id,
                self._measure(variables, constraint).value
                * (1.0 if constraint.kind == K.ANGLE else self.scale),
            )
            for constraint in self.constraints
            if constraint.kind in _DIMENSIONS
        )

    def document_at(self, coordinates):
        points = []
        for point in self.document.points:
            index = self.indices[point.id]
            position = tuple(
                point.position[axis]
                if abs(coordinates[index + axis] - self.initial[index + axis]) < 1e-15
                else self.origin[axis] + coordinates[index + axis] * self.scale
                for axis in (0, 1)
            )
            points.append(replace(point, position=position))
        entities = []
        for entity in self.document.entities:
            if isinstance(entity, CircleEntity):
                index = self.radius_indices[entity.id]
                radius = (
                    entity.radius
                    if abs(coordinates[index] - self.initial[index]) < 1e-15
                    else coordinates[index] * self.scale
                )
                entity = replace(entity, radius=float(radius))
            entities.append(entity)
        return replace(self.document, points=tuple(points), entities=tuple(entities))


def _svd(problem, jacobian, *, full=False):
    np = problem.np
    if not jacobian.shape[0]:
        return np.empty((0, 0)), np.empty(0), np.eye(problem.count), 0
    u, singular, vt = np.linalg.svd(jacobian, full_matrices=full)
    cutoff = (
        problem.options.rank_tolerance
        * max(jacobian.shape)
        * (singular[0] if len(singular) else 0.0)
    )
    rank = int(np.count_nonzero(singular > cutoff))
    return u, singular, vt, rank


def _limit(problem, step, coordinates):
    length = float(problem.np.linalg.norm(step))
    maximum = max(1.0, float(problem.np.linalg.norm(coordinates)) * 4)
    return step if length <= maximum else step * (maximum / length)


def _restore(problem, coordinates, limit):
    candidate, issue = coordinates.copy(), None
    for iteration in range(limit + 1):
        issue_now = problem.geometry_issue(candidate)
        if issue_now:
            return candidate, False, iteration, issue_now
        residual, jacobian, _ = problem.equations(candidate)
        if max(abs(residual), default=0.0) <= 0.25:
            return candidate, True, iteration, None
        if iteration == limit:
            break
        u, singular, vt, rank = _svd(problem, jacobian)
        if rank == 0:
            break
        step = -(vt[:rank].T @ ((u[:, :rank].T @ residual) / singular[:rank]))
        step = _limit(problem, step, candidate)
        baseline = float(residual @ residual)
        accepted = False
        for halving in range(24):
            trial = candidate + step * (0.5**halving)
            invalid = problem.geometry_issue(trial)
            if invalid:
                issue = invalid
                continue
            trial_residual, _, _ = problem.equations(trial)
            cost = float(trial_residual @ trial_residual)
            if (
                cost < baseline * (1 - 1e-5 * (0.5**halving))
                or max(abs(trial_residual), default=0.0) <= 0.25
            ):
                candidate = trial
                accepted = True
                break
        if not accepted:
            break
    return candidate, False, iteration, issue


def _optimize_targets(problem, coordinates):
    np, candidate, iterations = problem.np, coordinates.copy(), 0
    if not problem.target_indices:
        return candidate, iterations
    target_indices = list(problem.target_indices)
    for _ in range(problem.options.target_iterations):
        _, jacobian, _ = problem.equations(candidate)
        _, _, vt, rank = _svd(problem, jacobian, full=True)
        nullspace = vt[rank:].T
        if not nullspace.shape[1]:
            break
        target_delta = problem.target_values - candidate[target_indices]
        baseline = float(target_delta @ target_delta)
        projected = nullspace[target_indices, :]
        coefficients, _, _, _ = np.linalg.lstsq(
            projected, target_delta, rcond=problem.options.rank_tolerance
        )
        step = _limit(problem, nullspace @ coefficients, candidate)
        if float(np.linalg.norm(step)) <= 1e-13:
            break
        accepted = False
        for halving in range(20):
            trial, feasible, used, _ = _restore(
                problem,
                candidate + step * (0.5**halving),
                min(25, problem.options.max_iterations),
            )
            iterations += used + 1
            if not feasible:
                continue
            delta = problem.target_values - trial[target_indices]
            cost = float(delta @ delta)
            if cost < baseline - max(1e-25, baseline * 1e-12):
                candidate, accepted = trial, True
                break
        if (
            not accepted
            or problem.target_error(candidate) <= problem.options.length_tolerance
        ):
            break
    return candidate, iterations


def _redundant_ids(problem, jacobian, owners):
    indices, redundant, prior = [], [], 0
    for owner in dict.fromkeys(owners):
        indices.extend(
            index for index, candidate in enumerate(owners) if candidate == owner
        )
        rank = _svd(problem, jacobian[indices])[3]
        if rank == prior and not owner.startswith("@arc:"):
            redundant.append(owner)
        prior = rank
    return tuple(redundant)


def _linear_problem(problem):
    if any(isinstance(entity, ArcEntity) for entity in problem.entities.values()):
        return False
    linear = {
        K.FIXED_POINT,
        K.COINCIDENT,
        K.HORIZONTAL,
        K.VERTICAL,
        K.HORIZONTAL_DISTANCE,
        K.VERTICAL_DISTANCE,
        K.MIDPOINT,
        K.CONCENTRIC,
        K.RADIUS,
        K.DIAMETER,
        K.EQUAL_RADIUS,
    }
    return all(
        constraint.mode == ConstraintMode.REFERENCE or constraint.kind in linear
        for constraint in problem.constraints
    )


def _targets(document, targets):
    if targets is None:
        return {}
    if not isinstance(targets, Mapping):
        raise ConstraintValidationError(
            "INVALID_TARGET", "point targets must be a mapping"
        )
    points = {point.id for point in document.points}
    result = {}
    for point_id, position in targets.items():
        if point_id not in points:
            raise ConstraintValidationError(
                "INVALID_TARGET", f"missing target point {point_id!r}"
            )
        if not isinstance(position, (tuple, list)) or len(position) != 2:
            raise ConstraintValidationError(
                "INVALID_TARGET", "target needs two coordinates"
            )
        result[point_id] = tuple(_number(value) for value in position)
    return result


@dataclass(frozen=True)
class NumPyConstraintSolver:
    options: SolverOptions = SolverOptions()

    def solve(self, document, constraints, point_targets=None, *, exact_targets=False):
        if not isinstance(document, SketchDocument):
            raise TypeError("expected a SketchDocument")
        if type(exact_targets) is not bool:
            raise TypeError("exact_targets must be boolean")
        try:
            constraints = validate_constraints(document, constraints)
            targets = _targets(document, point_targets)
        except ConstraintValidationError as exc:
            return SolveResult(
                document,
                SolveReport(
                    SolveStatus.INVALID_GEOMETRY,
                    diagnostics=(SolveDiagnostic(exc.code, str(exc)),),
                ),
            )
        import numpy as np

        problem = _Problem(np, document, constraints, targets, self.options)
        try:
            candidate, feasible, iterations, issue = _restore(
                problem, problem.initial, self.options.max_iterations
            )
            if feasible:
                candidate, used = _optimize_targets(problem, candidate)
                iterations += used
            residual, jacobian, owners = problem.equations(candidate)
            rank = _svd(problem, jacobian)[3]
            maximum = float(max(abs(residual), default=0.0))
            diagnostics = []
            status = (
                SolveStatus.UNDERCONSTRAINED
                if rank < problem.count
                else SolveStatus.FULLY_CONSTRAINED
            )
            if not feasible or maximum > 1.0:
                status = (
                    SolveStatus.INCONSISTENT
                    if _linear_problem(problem) or rank == problem.count
                    else SolveStatus.NO_CONVERGENCE
                )
                diagnostics.append(
                    SolveDiagnostic(
                        status.value,
                        "hard equations could not be satisfied; reported conflicts are local, not a minimum conflict set",
                    )
                )
                if issue:
                    status = SolveStatus(issue.code)
                    diagnostics.append(issue)
            else:
                issue = problem.geometry_issue(candidate) or problem.domain_issue(
                    candidate
                )
                if issue:
                    status = SolveStatus(issue.code)
                    diagnostics.append(issue)
            target_error = problem.target_error(candidate)
            if (
                status in (SolveStatus.UNDERCONSTRAINED, SolveStatus.FULLY_CONSTRAINED)
                and target_error > self.options.length_tolerance
            ):
                diagnostics.append(
                    SolveDiagnostic(
                        "TARGET_LIMITED",
                        "cursor target is limited by driving constraints or the stored geometry branch",
                        tuple(sorted(targets)),
                    )
                )
                if exact_targets:
                    status = SolveStatus.BLOCKED_BY_CONSTRAINTS
            redundant = _redundant_ids(problem, jacobian, owners) if feasible else ()
            if redundant and status in (
                SolveStatus.UNDERCONSTRAINED,
                SolveStatus.FULLY_CONSTRAINED,
            ):
                status = SolveStatus.REDUNDANT
            conflicts = tuple(
                dict.fromkeys(
                    owner for owner, error in zip(owners, residual) if abs(error) > 1.0
                )
            )
            report = SolveReport(
                status,
                problem.count - rank,
                rank,
                iterations,
                maximum,
                conflicts,
                redundant,
                problem.measurements(candidate),
                tuple(diagnostics),
                target_error,
                problem.count,
            )
            if not report.success:
                return SolveResult(document, report)
            solved = problem.document_at(candidate)
            return SolveResult(document if solved == document else solved, report)
        except (
            ValueError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            diagnostic = SolveDiagnostic("INVALID_GEOMETRY", str(exc))
            return SolveResult(
                document,
                SolveReport(
                    SolveStatus.INVALID_GEOMETRY,
                    diagnostics=(diagnostic,),
                    variable_count=problem.count,
                ),
            )


def solve_constraints(
    document,
    constraints=(),
    point_targets=None,
    *,
    exact_targets=False,
    backend: ConstraintSolverBackend | None = None,
    options: SolverOptions | None = None,
) -> SolveResult:
    """Return a candidate at the same revision, or the original on failure.

    max_residual is the largest residual/tolerance ratio; success requires <=1
    independently of cursor error. Caller commands own revision and host undo.
    """
    solver = (
        backend
        if backend is not None
        else NumPyConstraintSolver(options or SolverOptions())
    )
    return solver.solve(
        document, constraints, point_targets, exact_targets=exact_targets
    )
