//! Sketch entities and equations over the generic numerical core.
//!
//! This module maps points and circles onto normalized coordinates and owns the
//! forward-AD jet, the relation kinds and their tolerance-scaled rows, the branch
//! and domain guards, units, saved-data validation and document reconstruction.
//! `eas3l-constraints` owns the rank solve, restoration, drag targets and the
//! redundancy and conflict analysis.
//!
//! Rank, redundancy and conflicts are local diagnostics. A successful result
//! independently meets every hard residual tolerance; cursor error is separate.
use crate::constraints::shared_tangent_point;
pub use crate::constraints::validate_constraints;
use crate::{Result, SketchError};
pub use eas3l_constraints::SolveBudget;
use eas3l_constraints::{
    CapacityError, EquationSystem, HardFailure, Linearization, NumericStatus, SolveError,
    SolveOptions, SystemLayout, Targets,
};
use eas3l_model::sketch::{Constraint, ConstraintKind as K, ConstraintMode, Document, Entity};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::ops::{Add, Div, Mul, Neg, Sub};
pub type Coordinates = DVector<f64>;

/// The most coordinates one sketch may hand the solver: two per point, one per
/// circle radius. Every linearization carries one gradient of this length per
/// coordinate, so the dense cost grows with its square.
pub const MAX_SOLVER_VARIABLES: usize = 4096;
/// The most hard equation rows one sketch may hand the solver.
pub const MAX_SOLVER_ROWS: usize = 8192;
/// The budget every sketch solve and linearization is admitted against.
pub const SOLVER_BUDGET: SolveBudget = SolveBudget {
    max_variables: MAX_SOLVER_VARIABLES,
    max_rows: MAX_SOLVER_ROWS,
};
/// The stable error and diagnostic code of a refused sketch size.
pub const CAPACITY_EXCEEDED: &str = "CAPACITY_EXCEEDED";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SolveStatus {
    Underconstrained,
    FullyConstrained,
    Redundant,
    Inconsistent,
    NoConvergence,
    InvalidGeometry,
    BranchViolation,
    BlockedByConstraints,
    /// The sketch exceeds [`SOLVER_BUDGET`]; nothing was evaluated.
    CapacityExceeded,
}
impl SolveStatus {
    pub fn success(self) -> bool {
        matches!(
            self,
            Self::Underconstrained | Self::FullyConstrained | Self::Redundant
        )
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveDiagnostic {
    pub code: String,
    pub message: String,
    pub references: Vec<String>,
}
impl SolveDiagnostic {
    fn new(code: &str, message: &str, references: Vec<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            references,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveReport {
    pub status: SolveStatus,
    pub remaining_dof: usize,
    pub rank: usize,
    pub iterations: usize,
    pub max_residual: f64,
    pub conflicting_ids: Vec<String>,
    pub redundant_ids: Vec<String>,
    pub measurements: Vec<(String, f64)>,
    pub diagnostics: Vec<SolveDiagnostic>,
    pub target_error: f64,
    pub variable_count: usize,
}
impl SolveReport {
    pub fn success(&self) -> bool {
        self.status.success()
    }
    /// The typed error to raise when this report refused a sketch's size.
    pub fn capacity_error(&self) -> Option<SketchError> {
        if self.status != SolveStatus::CapacityExceeded {
            return None;
        }
        self.diagnostics
            .first()
            .map(|d| SketchError::new(d.code.clone(), d.message.clone()))
    }
    fn invalid(error: SketchError, count: usize) -> Self {
        Self {
            status: if error.code == CAPACITY_EXCEEDED {
                SolveStatus::CapacityExceeded
            } else {
                SolveStatus::InvalidGeometry
            },
            remaining_dof: 0,
            rank: 0,
            iterations: 0,
            max_residual: 0.0,
            conflicting_ids: vec![],
            redundant_ids: vec![],
            measurements: vec![],
            diagnostics: vec![SolveDiagnostic {
                code: error.code,
                message: error.message,
                references: error.source_ids,
            }],
            target_error: 0.0,
            variable_count: count,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct SolveResult {
    pub document: Document,
    pub report: SolveReport,
}
impl SolveResult {
    pub fn success(&self) -> bool {
        self.report.success()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolverOptions {
    pub length_tolerance: f64,
    pub angle_tolerance: f64,
    pub rank_tolerance: f64,
    pub max_iterations: usize,
    pub target_iterations: usize,
}
impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            length_tolerance: 1e-7,
            angle_tolerance: 1e-8,
            rank_tolerance: 1e-11,
            max_iterations: 100,
            target_iterations: 32,
        }
    }
}
impl SolverOptions {
    pub fn validate(&self) -> Result<()> {
        if [
            self.length_tolerance,
            self.angle_tolerance,
            self.rank_tolerance,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
            || self.rank_tolerance >= 1.0
        {
            return Err(SketchError::new(
                "INVALID_OPTIONS",
                "solver tolerances must be positive and rank tolerance below one",
            ));
        }
        if self.max_iterations == 0 || self.target_iterations == 0 {
            return Err(SketchError::new(
                "INVALID_OPTIONS",
                "iteration limits must be positive integers",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Jet {
    value: f64,
    gradient: DVector<f64>,
}
impl Jet {
    fn constant(value: f64, count: usize) -> Self {
        Self {
            value,
            gradient: DVector::zeros(count),
        }
    }
    fn norm(a: &[Self; 2]) -> Self {
        let length = a[0].value.hypot(a[1].value);
        if length == 0.0 {
            return Self::constant(0.0, a[0].gradient.len());
        }
        Self {
            value: length,
            gradient: (&a[0].gradient * a[0].value + &a[1].gradient * a[1].value) / length,
        }
    }
    fn atan2(y: Self, x: Self) -> Result<Self> {
        let den = x.value * x.value + y.value * y.value;
        if den == 0.0 {
            return Err(SketchError::new(
                "INVALID_GEOMETRY",
                "undefined source angle",
            ));
        }
        Ok(Self {
            value: y.value.atan2(x.value),
            gradient: (y.gradient * x.value - x.gradient * y.value) / den,
        })
    }
    fn wrapped(self) -> Self {
        Self {
            value: self.value.sin().atan2(self.value.cos()),
            gradient: self.gradient,
        }
    }
}
impl Add for Jet {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            value: self.value + b.value,
            gradient: self.gradient + b.gradient,
        }
    }
}
impl Neg for Jet {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            gradient: -self.gradient,
        }
    }
}
impl Sub for Jet {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}
impl Mul for Jet {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            value: self.value * b.value,
            gradient: self.gradient * b.value + b.gradient * self.value,
        }
    }
}
impl Div for Jet {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        Self {
            value: self.value / b.value,
            gradient: (self.gradient - b.gradient * (self.value / b.value)) / b.value,
        }
    }
}
impl Add<f64> for Jet {
    type Output = Self;
    fn add(mut self, b: f64) -> Self {
        self.value += b;
        self
    }
}
impl Sub<f64> for Jet {
    type Output = Self;
    fn sub(mut self, b: f64) -> Self {
        self.value -= b;
        self
    }
}
impl Mul<f64> for Jet {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self {
            value: self.value * b,
            gradient: self.gradient * b,
        }
    }
}
fn sub(a: &[Jet; 2], b: &[Jet; 2]) -> [Jet; 2] {
    std::array::from_fn(|i| a[i].clone() - b[i].clone())
}
fn dot(a: &[Jet; 2], b: &[Jet; 2]) -> Jet {
    a[0].clone() * b[0].clone() + a[1].clone() * b[1].clone()
}
fn cross(a: &[Jet; 2], b: &[Jet; 2]) -> Jet {
    a[0].clone() * b[1].clone() - a[1].clone() * b[0].clone()
}
fn unit(a: &[Jet; 2]) -> Result<[Jet; 2]> {
    let n = Jet::norm(a);
    if n.value < 1e-15 {
        return Err(SketchError::new(
            "INVALID_GEOMETRY",
            "degenerate source direction",
        ));
    }
    Ok(std::array::from_fn(|i| a[i].clone() / n.clone()))
}
fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn capacity_error(error: CapacityError) -> SketchError {
    SketchError::new(
        CAPACITY_EXCEEDED,
        format!("this sketch is too large for the constraint solver: {error}"),
    )
}
fn nonfinite_equation() -> SketchError {
    SketchError::new("INVALID_GEOMETRY", "nonfinite constraint equation")
}
fn numeric_error(error: SolveError<SketchError>) -> SketchError {
    match error {
        SolveError::System(error) => error,
        SolveError::NonFinite(_) => nonfinite_equation(),
        SolveError::Capacity(error) => capacity_error(error),
        // Problem::new validated the options and targets, and row_count is exact.
        other => SketchError::new("INVALID_GEOMETRY", other.to_string()),
    }
}
/// The hard rows `Problem::linearization` emits for these validated sources.
fn row_count(document: &Document, constraints: &[Constraint]) -> usize {
    let arcs = document
        .entities
        .iter()
        .filter(|e| matches!(e, Entity::Arc { .. }))
        .count();
    let relations: usize = constraints
        .iter()
        .filter(|c| c.mode != ConstraintMode::Reference)
        .map(|c| match c.kind {
            K::FixedPoint | K::Coincident | K::Collinear | K::Midpoint | K::Concentric => 2,
            K::SignedOffset if document.entity(&c.references[0]).is_some() => 2,
            K::Horizontal
            | K::Vertical
            | K::PointOnLine
            | K::PointOnSegment
            | K::PointOnCircle
            | K::PointOnArc
            | K::Parallel
            | K::Perpendicular
            | K::Distance
            | K::Length
            | K::HorizontalDistance
            | K::VerticalDistance
            | K::SignedOffset
            | K::Angle
            | K::Radius
            | K::Diameter
            | K::EqualLength
            | K::EqualRadius
            | K::Tangent => 1,
        })
        .sum();
    arcs + relations
}

/// Who owns a hard row. Intrinsic arc rows and caller-authored relations stay
/// distinct even when a relation's ID happens to spell an arc's report label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowGroup {
    /// The equal-radius row of the arc at this index of `Document::entities`.
    IntrinsicArc(usize),
    /// The rows of the relation at this index of the constraint slice.
    Constraint(usize),
}

/// Public for independent Jacobian/geometry contract tests and diagnostic tooling.
pub struct Problem<'a> {
    document: &'a Document,
    constraints: &'a [Constraint],
    pub options: SolverOptions,
    indices: BTreeMap<String, usize>,
    radius_indices: BTreeMap<String, usize>,
    pub initial: DVector<f64>,
    pub scale: f64,
    pub origin: [f64; 2],
    pub linear_tol: f64,
    rows: usize,
    targets: Targets,
    arc_tolerances: BTreeMap<String, f64>,
    tangent_points: BTreeMap<String, String>,
    tangent_branches: BTreeMap<String, f64>,
}
impl<'a> Problem<'a> {
    pub fn point_indices(&self) -> &BTreeMap<String, usize> {
        &self.indices
    }
    pub fn circle_indices(&self) -> &BTreeMap<String, usize> {
        &self.radius_indices
    }
    pub fn intrinsic_arc_tolerances(&self) -> &BTreeMap<String, f64> {
        &self.arc_tolerances
    }
    pub fn new(
        document: &'a Document,
        constraints: &'a [Constraint],
        targets: &BTreeMap<String, [f64; 2]>,
        options: SolverOptions,
    ) -> Result<Self> {
        options.validate()?;
        crate::document::validate_document(document)?;
        validate_constraints(document, constraints)?;
        let circle_count = document
            .entities
            .iter()
            .filter(|e| matches!(e, Entity::Circle { .. }))
            .count();
        let rows = row_count(document, constraints);
        SystemLayout {
            variables: document.points.len() * 2 + circle_count,
            rows,
        }
        .admit(Some(&SOLVER_BUDGET))
        .map_err(capacity_error)?;
        let point_ids: BTreeMap<_, _> = document
            .points
            .iter()
            .map(|p| (p.id.clone(), p.position))
            .collect();
        let indices: BTreeMap<_, _> = point_ids
            .keys()
            .enumerate()
            .map(|(i, id)| (id.clone(), 2 * i))
            .collect();
        let circles: BTreeMap<_, _> = document
            .entities
            .iter()
            .filter_map(|e| {
                if let Entity::Circle { id, radius, .. } = e {
                    Some((id.clone(), *radius))
                } else {
                    None
                }
            })
            .collect();
        let radius_indices: BTreeMap<_, _> = circles
            .keys()
            .enumerate()
            .map(|(i, id)| (id.clone(), indices.len() * 2 + i))
            .collect();
        let origin = point_ids
            .first_key_value()
            .map_or(document.domain.minimum, |(_, p)| *p);
        let scale = dist(document.domain.maximum, document.domain.minimum).max(1.0);
        if !scale.is_finite() {
            return Err(SketchError::new(
                "INVALID_GEOMETRY",
                "nonfinite document scale",
            ));
        }
        let mut coordinates = Vec::new();
        for p in point_ids.values() {
            coordinates.extend([(p[0] - origin[0]) / scale, (p[1] - origin[1]) / scale]);
        }
        coordinates.extend(circles.values().map(|r| r / scale));
        let mut point_targets = Targets::new(scale, options.length_tolerance);
        for (id, p) in targets {
            let Some(index) = indices.get(id) else {
                return Err(SketchError::new(
                    "INVALID_TARGET",
                    format!("missing target point {id:?}"),
                ));
            };
            if p.iter().any(|x| !x.is_finite()) {
                return Err(SketchError::new(
                    "INVALID_TARGET",
                    "target parameters must be finite",
                ));
            }
            point_targets.push_group(&[
                (*index, (p[0] - origin[0]) / scale),
                (index + 1, (p[1] - origin[1]) / scale),
            ]);
        }
        let mut arc_tolerances = BTreeMap::new();
        for e in &document.entities {
            if let Entity::Arc {
                id, start, center, ..
            } = e
            {
                arc_tolerances.insert(
                    id.clone(),
                    dist(point_ids[start], point_ids[center])
                        .mul_add(1e-11, 0.0)
                        .max(1e-13)
                        / scale,
                );
            }
        }
        let mut tangent_points = BTreeMap::new();
        let mut tangent_branches = BTreeMap::new();
        for c in constraints {
            if c.kind == K::Tangent {
                let point = shared_tangent_point(document, c)?.to_string();
                if let (Some(Entity::Arc { center: a, .. }), Some(Entity::Arc { center: b, .. })) = (
                    document.entity(&c.references[0]),
                    document.entity(&c.references[1]),
                ) {
                    let p = point_ids[&point];
                    let a = point_ids[a];
                    let b = point_ids[b];
                    let sign =
                        if (p[0] - a[0]) * (p[0] - b[0]) + (p[1] - a[1]) * (p[1] - b[1]) >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        };
                    tangent_branches.insert(c.id.clone(), c.datum.first().copied().unwrap_or(sign));
                }
                tangent_points.insert(c.id.clone(), point);
            }
        }
        Ok(Self {
            document,
            constraints,
            options,
            indices,
            radius_indices,
            initial: DVector::from_vec(coordinates),
            scale,
            origin,
            linear_tol: options.length_tolerance / scale,
            rows,
            targets: point_targets,
            arc_tolerances,
            tangent_points,
            tangent_branches,
        })
    }
    pub fn count(&self) -> usize {
        self.initial.len()
    }
    fn variables(&self, coordinates: &DVector<f64>) -> Vec<Jet> {
        coordinates
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut g = DVector::zeros(self.count());
                g[i] = 1.0;
                Jet {
                    value: *v,
                    gradient: g,
                }
            })
            .collect()
    }
    fn point(&self, v: &[Jet], id: &str) -> [Jet; 2] {
        let i = self.indices[id];
        [v[i].clone(), v[i + 1].clone()]
    }
    fn line(&self, v: &[Jet], id: &str) -> ([Jet; 2], [Jet; 2]) {
        let Entity::Line { start, end, .. } = self.document.entity(id).expect("validated line")
        else {
            unreachable!("validated line")
        };
        let a = self.point(v, start);
        let b = self.point(v, end);
        let d = sub(&b, &a);
        (a, d)
    }
    fn round(&self, v: &[Jet], id: &str) -> ([Jet; 2], Jet) {
        match self.document.entity(id).expect("validated round") {
            Entity::Circle { center, .. } => {
                (self.point(v, center), v[self.radius_indices[id]].clone())
            }
            Entity::Arc { center, start, .. } => {
                let c = self.point(v, center);
                let r = Jet::norm(&sub(&self.point(v, start), &c));
                (c, r)
            }
            _ => unreachable!("validated round"),
        }
    }
    fn measure(&self, v: &[Jet], c: &Constraint) -> Result<Jet> {
        let r = &c.references;
        let axis = [c.datum_angle.cos(), c.datum_angle.sin()];
        Ok(match c.kind {
            K::Distance => Jet::norm(&sub(&self.point(v, &r[1]), &self.point(v, &r[0]))),
            K::Length => Jet::norm(&self.line(v, &r[0]).1),
            K::HorizontalDistance | K::VerticalDistance => {
                let d = sub(&self.point(v, &r[1]), &self.point(v, &r[0]));
                let a = if c.kind == K::HorizontalDistance {
                    axis
                } else {
                    [-axis[1], axis[0]]
                };
                d[0].clone() * a[0] + d[1].clone() * a[1]
            }
            K::Radius | K::Diameter => {
                self.round(v, &r[0]).1 * if c.kind == K::Diameter { 2.0 } else { 1.0 }
            }
            K::SignedOffset => {
                let a = if self.indices.contains_key(&r[0]) {
                    self.point(v, &r[0])
                } else {
                    self.line(v, &r[0]).0
                };
                let (b, d) = self.line(v, &r[1]);
                cross(&unit(&d)?, &sub(&a, &b))
            }
            K::Angle => {
                let u = unit(&self.line(v, &r[0]).1)?;
                if r.len() == 1 {
                    (Jet::atan2(u[1].clone(), u[0].clone())? - c.datum_angle).wrapped()
                } else {
                    let w = unit(&self.line(v, &r[1]).1)?;
                    Jet::atan2(cross(&u, &w), dot(&u, &w))?
                }
            }
            _ => {
                return Err(SketchError::new(
                    "INVALID_CONSTRAINT",
                    "relation is not a scalar dimension",
                ))
            }
        })
    }
    /// The report label of a row group: a relation's ID, or `@arc:` and the arc's ID.
    pub fn group_label(&self, group: RowGroup) -> String {
        match group {
            RowGroup::IntrinsicArc(index) => {
                format!("@arc:{}", self.document.entities[index].id())
            }
            RowGroup::Constraint(index) => self.constraints[index].id.clone(),
        }
    }
    pub fn equations(
        &self,
        coordinates: &DVector<f64>,
    ) -> Result<(DVector<f64>, DMatrix<f64>, Vec<String>)> {
        let linear = self.linearization(coordinates)?;
        if linear
            .residual
            .iter()
            .chain(linear.jacobian.iter())
            .any(|x| !x.is_finite())
        {
            return Err(nonfinite_equation());
        }
        let owners = linear
            .groups
            .iter()
            .map(|group| self.group_label(*group))
            .collect();
        Ok((linear.residual, linear.jacobian, owners))
    }
    fn linearization(&self, coordinates: &DVector<f64>) -> Result<Linearization<RowGroup>> {
        if coordinates.len() != self.count() {
            return Err(SketchError::new("INVALID_TARGET", "wrong variable count"));
        }
        let v = self.variables(coordinates);
        let mut rows: Vec<(RowGroup, Jet, f64)> = vec![];
        let mut add = |owner: RowGroup, row: Jet, tolerance: f64| {
            rows.push((owner, row, tolerance));
        };
        for (index, e) in self.document.entities.iter().enumerate() {
            if let Entity::Arc {
                id,
                start,
                end,
                center,
                ..
            } = e
            {
                let c = self.point(&v, center);
                let a = Jet::norm(&sub(&self.point(&v, start), &c));
                let b = Jet::norm(&sub(&self.point(&v, end), &c));
                add(
                    RowGroup::IntrinsicArc(index),
                    a - b,
                    self.arc_tolerances[id],
                );
            }
        }
        for (index, c) in self.constraints.iter().enumerate() {
            if c.mode == ConstraintMode::Reference {
                continue;
            }
            let owner = RowGroup::Constraint(index);
            let r = &c.references;
            let k = c.kind;
            let axis = [c.datum_angle.cos(), c.datum_angle.sin()];
            match k {
                K::FixedPoint => {
                    let p = self.point(&v, &r[0]);
                    for i in 0..2 {
                        add(
                            owner,
                            p[i].clone() - (c.datum[i] - self.origin[i]) / self.scale,
                            self.linear_tol,
                        );
                    }
                }
                K::Coincident => {
                    for d in sub(&self.point(&v, &r[0]), &self.point(&v, &r[1])) {
                        add(owner, d, self.linear_tol);
                    }
                }
                K::Horizontal | K::Vertical => {
                    let d = if r.len() == 1 {
                        self.line(&v, &r[0]).1
                    } else {
                        sub(&self.point(&v, &r[1]), &self.point(&v, &r[0]))
                    };
                    let a = if k == K::Horizontal {
                        [-axis[1], axis[0]]
                    } else {
                        axis
                    };
                    add(
                        owner,
                        d[0].clone() * a[0] + d[1].clone() * a[1],
                        self.linear_tol,
                    );
                }
                K::PointOnLine | K::PointOnSegment => {
                    let (a, d) = self.line(&v, &r[1]);
                    add(
                        owner,
                        cross(&unit(&d)?, &sub(&self.point(&v, &r[0]), &a)),
                        self.linear_tol,
                    );
                }
                K::PointOnCircle | K::PointOnArc => {
                    let (center, radius) = self.round(&v, &r[1]);
                    add(
                        owner,
                        Jet::norm(&sub(&self.point(&v, &r[0]), &center)) - radius,
                        self.linear_tol,
                    );
                }
                K::Parallel | K::Perpendicular | K::Collinear => {
                    let (a, u) = self.line(&v, &r[0]);
                    let (b, w) = self.line(&v, &r[1]);
                    let u = unit(&u)?;
                    let w = unit(&w)?;
                    add(
                        owner,
                        if k == K::Perpendicular {
                            dot(&u, &w)
                        } else {
                            cross(&u, &w)
                        },
                        self.options.angle_tolerance,
                    );
                    if k == K::Collinear {
                        add(owner, cross(&w, &sub(&a, &b)), self.linear_tol);
                    }
                }
                K::Distance
                | K::Length
                | K::HorizontalDistance
                | K::VerticalDistance
                | K::SignedOffset
                | K::Angle
                | K::Radius
                | K::Diameter => {
                    let measured = self.measure(&v, c)?;
                    let target = c.value.expect("validated driving dimension")
                        / if k == K::Angle { 1.0 } else { self.scale };
                    let delta = measured - target;
                    add(
                        owner,
                        if k == K::Angle {
                            delta.wrapped()
                        } else {
                            delta
                        },
                        if k == K::Angle {
                            self.options.angle_tolerance
                        } else {
                            self.linear_tol
                        },
                    );
                    if k == K::SignedOffset && self.document.entity(&r[0]).is_some() {
                        add(
                            owner,
                            cross(
                                &unit(&self.line(&v, &r[0]).1)?,
                                &unit(&self.line(&v, &r[1]).1)?,
                            ),
                            self.options.angle_tolerance,
                        );
                    }
                }
                K::Midpoint => {
                    let (a, b) = if r.len() == 2 {
                        let Entity::Line { start, end, .. } =
                            self.document.entity(&r[1]).expect("validated midpoint")
                        else {
                            unreachable!()
                        };
                        (self.point(&v, start), self.point(&v, end))
                    } else {
                        (self.point(&v, &r[1]), self.point(&v, &r[2]))
                    };
                    let midpoint = std::array::from_fn(|i| (a[i].clone() + b[i].clone()) * 0.5);
                    for d in sub(&self.point(&v, &r[0]), &midpoint) {
                        add(owner, d, self.linear_tol);
                    }
                }
                K::Concentric => {
                    for d in sub(&self.round(&v, &r[0]).0, &self.round(&v, &r[1]).0) {
                        add(owner, d, self.linear_tol);
                    }
                }
                K::EqualLength => add(
                    owner,
                    Jet::norm(&self.line(&v, &r[0]).1) - Jet::norm(&self.line(&v, &r[1]).1),
                    self.linear_tol,
                ),
                K::EqualRadius => add(
                    owner,
                    self.round(&v, &r[0]).1 - self.round(&v, &r[1]).1,
                    self.linear_tol,
                ),
                K::Tangent => {
                    let a = self.document.entity(&r[0]).expect("validated tangent");
                    let b = self.document.entity(&r[1]).expect("validated tangent");
                    let p = self.point(&v, &self.tangent_points[&c.id]);
                    let row = if matches!(a, Entity::Line { .. })
                        || matches!(b, Entity::Line { .. })
                    {
                        let (line, arc) = if matches!(a, Entity::Line { .. }) {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let Entity::Arc { center, .. } = arc else {
                            unreachable!()
                        };
                        dot(
                            &unit(&self.line(&v, line.id()).1)?,
                            &unit(&sub(&p, &self.point(&v, center)))?,
                        )
                    } else {
                        let (Entity::Arc { center: a, .. }, Entity::Arc { center: b, .. }) = (a, b)
                        else {
                            unreachable!()
                        };
                        cross(
                            &unit(&sub(&p, &self.point(&v, a)))?,
                            &unit(&sub(&p, &self.point(&v, b)))?,
                        )
                    };
                    add(owner, row, self.options.angle_tolerance);
                }
            }
        }
        let residual = DVector::from_iterator(rows.len(), rows.iter().map(|(_, r, t)| r.value / t));
        let jacobian = DMatrix::from_fn(rows.len(), self.count(), |i, j| {
            rows[i].1.gradient[j] / rows[i].2
        });
        Ok(Linearization {
            residual,
            jacobian,
            groups: rows.into_iter().map(|(group, _, _)| group).collect(),
        })
    }
    pub fn geometry_issue(&self, x: &DVector<f64>) -> Option<SolveDiagnostic> {
        if x.iter().any(|v| !v.is_finite()) {
            return Some(SolveDiagnostic::new(
                "INVALID_GEOMETRY",
                "nonfinite candidate coordinates",
                vec![],
            ));
        }
        let point = |id: &str| {
            let i = self.indices[id];
            [x[i], x[i + 1]]
        };
        let delta = |a: [f64; 2], b: [f64; 2]| [a[0] - b[0], a[1] - b[1]];
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        for entity in &self.document.entities {
            let issue = match entity {
                Entity::Circle { id, .. } if x[self.radius_indices[id]] <= 0.0 => {
                    Some(("INVALID_GEOMETRY", "circle radius must stay positive"))
                }
                Entity::Line { start, end, .. } if dist(point(start), point(end)) < 1e-15 => {
                    Some(("INVALID_GEOMETRY", "line collapsed"))
                }
                Entity::Arc {
                    start,
                    end,
                    center,
                    clockwise,
                    ..
                } => {
                    let u = delta(point(start), point(center));
                    let v = delta(point(end), point(center));
                    if dist(point(start), point(center))
                        .min(dist(point(end), point(center)))
                        .min(dist(point(start), point(end)))
                        < 1e-15
                    {
                        Some(("INVALID_GEOMETRY", "arc collapsed"))
                    } else {
                        let mut sweep = (u[0] * v[1] - u[1] * v[0]).atan2(dot(u, v));
                        if *clockwise && sweep > 0.0 {
                            sweep -= TAU;
                        } else if !*clockwise && sweep < 0.0 {
                            sweep += TAU;
                        }
                        if sweep.abs() > PI + 1e-10 {
                            Some((
                                "BRANCH_VIOLATION",
                                "arc would leave its stored minor branch",
                            ))
                        } else {
                            None
                        }
                    }
                }
                _ => None,
            };
            if let Some((code, message)) = issue {
                return Some(SolveDiagnostic::new(
                    code,
                    message,
                    vec![entity.id().into()],
                ));
            }
        }
        for c in self.constraints {
            if let Some(branch) = self.tangent_branches.get(&c.id) {
                let (Some(Entity::Arc { center: a, .. }), Some(Entity::Arc { center: b, .. })) = (
                    self.document.entity(&c.references[0]),
                    self.document.entity(&c.references[1]),
                ) else {
                    unreachable!()
                };
                let p = point(&self.tangent_points[&c.id]);
                if dot(delta(p, point(a)), delta(p, point(b))) * branch < -1e-14 {
                    return Some(SolveDiagnostic::new(
                        "BRANCH_VIOLATION",
                        "arc tangency would change radius branch",
                        c.references.clone(),
                    ));
                }
            }
        }
        None
    }
    pub fn domain_issue(&self, x: &DVector<f64>) -> Result<Option<SolveDiagnostic>> {
        let v = self.variables(x);
        for c in self.constraints {
            if c.mode == ConstraintMode::Reference {
                continue;
            }
            let r = &c.references;
            let message = if c.kind == K::PointOnSegment {
                let (a, u) = self.line(&v, &r[1]);
                let d = sub(&self.point(&v, &r[0]), &a);
                let t = dot(&d, &u).value / dot(&u, &u).value;
                let tolerance = self.linear_tol / Jet::norm(&u).value.max(1e-15);
                if t < -tolerance || t > 1.0 + tolerance {
                    Some("point lies outside the finite source segment")
                } else {
                    None
                }
            } else if c.kind == K::PointOnArc {
                let Entity::Arc {
                    start,
                    end,
                    center,
                    clockwise,
                    ..
                } = self.document.entity(&r[1]).expect("validated arc")
                else {
                    unreachable!()
                };
                let center = self.point(&v, center);
                let start = sub(&self.point(&v, start), &center);
                let end = sub(&self.point(&v, end), &center);
                let d = sub(&self.point(&v, &r[0]), &center);
                let sign = if *clockwise { -1.0 } else { 1.0 };
                let start = start[1].value.atan2(start[0].value);
                let sweep = (sign * (end[1].value.atan2(end[0].value) - start)).rem_euclid(TAU);
                let progress = (sign * (d[1].value.atan2(d[0].value) - start)).rem_euclid(TAU);
                if progress > sweep + self.options.angle_tolerance
                    && TAU - progress > self.options.angle_tolerance
                {
                    Some("point lies outside the stored arc interval")
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(message) = message {
                return Ok(Some(SolveDiagnostic::new(
                    "BRANCH_VIOLATION",
                    message,
                    r.clone(),
                )));
            }
        }
        Ok(None)
    }
    pub fn target_error(&self, x: &DVector<f64>) -> f64 {
        self.targets.error(x)
    }
    pub fn measurements(&self, x: &DVector<f64>) -> Result<Vec<(String, f64)>> {
        let v = self.variables(x);
        self.constraints
            .iter()
            .filter(|c| c.kind.is_dimension())
            .map(|c| {
                Ok((
                    c.id.clone(),
                    self.measure(&v, c)?.value * if c.kind == K::Angle { 1.0 } else { self.scale },
                ))
            })
            .collect()
    }
    pub fn document_at(&self, x: &DVector<f64>) -> Document {
        let mut next = self.document.clone();
        for p in &mut next.points {
            let i = self.indices[&p.id];
            for a in 0..2 {
                if (x[i + a] - self.initial[i + a]).abs() >= 1e-15 {
                    p.position[a] = self.origin[a] + x[i + a] * self.scale;
                }
            }
        }
        for e in &mut next.entities {
            if let Entity::Circle { id, radius, .. } = e {
                let i = self.radius_indices[id];
                if (x[i] - self.initial[i]).abs() >= 1e-15 {
                    *radius = x[i] * self.scale;
                }
            }
        }
        next
    }
}

fn linear_problem(p: &Problem<'_>) -> bool {
    !p.document
        .entities
        .iter()
        .any(|e| matches!(e, Entity::Arc { .. }))
        && p.constraints.iter().all(|c| {
            c.mode == ConstraintMode::Reference
                || matches!(
                    c.kind,
                    K::FixedPoint
                        | K::Coincident
                        | K::Horizontal
                        | K::Vertical
                        | K::HorizontalDistance
                        | K::VerticalDistance
                        | K::Midpoint
                        | K::Concentric
                        | K::Radius
                        | K::Diameter
                        | K::EqualRadius
                )
        })
}

impl EquationSystem for Problem<'_> {
    type Group = RowGroup;
    type Violation = SolveDiagnostic;
    type Error = SketchError;
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: self.count(),
            rows: self.rows,
        }
    }
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<RowGroup>> {
        self.linearization(x)
    }
    fn reports_redundancy(&self, group: &RowGroup) -> bool {
        matches!(group, RowGroup::Constraint(_))
    }
    fn trial_check(&self, x: &DVector<f64>) -> Result<Option<SolveDiagnostic>> {
        Ok(self.geometry_issue(x))
    }
    fn final_check(&self, x: &DVector<f64>) -> Result<Option<SolveDiagnostic>> {
        Ok(self.geometry_issue(x).or(self.domain_issue(x)?))
    }
    fn affine_hard_equations(&self) -> bool {
        linear_problem(self)
    }
}

pub fn solve_constraints(
    document: &Document,
    constraints: &[Constraint],
    targets: Option<&BTreeMap<String, [f64; 2]>>,
    options: SolverOptions,
    exact_targets: bool,
) -> SolveResult {
    // Keep the usual borrowed path. Only a sketch with disabled relations needs
    // a temporary active set; their saved modes, values and datums stay intact.
    let active;
    let constraints = if constraints.iter().any(|constraint| !constraint.enabled) {
        if let Err(error) = validate_constraints(document, constraints) {
            return SolveResult {
                document: document.clone(),
                report: SolveReport::invalid(error, 0),
            };
        }
        active = constraints
            .iter()
            .filter(|c| c.enabled)
            .cloned()
            .collect::<Vec<_>>();
        active.as_slice()
    } else {
        constraints
    };
    let empty = BTreeMap::new();
    let problem = match Problem::new(document, constraints, targets.unwrap_or(&empty), options) {
        Ok(p) => p,
        Err(e) => {
            return SolveResult {
                document: document.clone(),
                report: SolveReport::invalid(e, 0),
            }
        }
    };
    let solve = || -> Result<SolveResult> {
        let outcome = eas3l_constraints::solve(
            &problem,
            &problem.initial,
            &problem.targets,
            &SolveOptions {
                rank_tolerance: options.rank_tolerance,
                max_iterations: options.max_iterations,
                target_iterations: options.target_iterations,
                exact_targets,
                budget: Some(SOLVER_BUDGET),
            },
        )
        .map_err(numeric_error)?;
        let mut diagnostics = vec![];
        if let Some(failure) = outcome.hard_failure {
            diagnostics.push(SolveDiagnostic::new(
                match failure {
                    HardFailure::Inconsistent => "INCONSISTENT",
                    HardFailure::NoConvergence => "NO_CONVERGENCE",
                },
                "hard equations could not be satisfied; reported conflicts are local, not a minimum conflict set",
                vec![],
            ));
        }
        let status = match outcome.status {
            NumericStatus::Underconstrained => SolveStatus::Underconstrained,
            NumericStatus::FullyConstrained => SolveStatus::FullyConstrained,
            NumericStatus::Redundant => SolveStatus::Redundant,
            NumericStatus::Inconsistent => SolveStatus::Inconsistent,
            NumericStatus::NoConvergence => SolveStatus::NoConvergence,
            NumericStatus::BlockedByTargets => SolveStatus::BlockedByConstraints,
            NumericStatus::GuardViolation => {
                if outcome.violation.as_ref().map(|issue| issue.code.as_str())
                    == Some("BRANCH_VIOLATION")
                {
                    SolveStatus::BranchViolation
                } else {
                    SolveStatus::InvalidGeometry
                }
            }
        };
        diagnostics.extend(outcome.violation);
        if outcome.target_limited {
            diagnostics.push(SolveDiagnostic::new(
                "TARGET_LIMITED",
                "cursor target is limited by driving constraints or the stored geometry branch",
                targets.unwrap_or(&empty).keys().cloned().collect(),
            ));
        }
        // A relation may spell an arc's label, and a report names each ID once.
        let labels = |groups: Vec<RowGroup>| -> Vec<String> {
            let mut ids: Vec<String> = vec![];
            for group in groups {
                let id = problem.group_label(group);
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            ids
        };
        let report = SolveReport {
            status,
            remaining_dof: outcome.remaining_dof,
            rank: outcome.rank,
            iterations: outcome.iterations,
            max_residual: outcome.max_residual,
            conflicting_ids: labels(outcome.conflicting_groups),
            redundant_ids: labels(outcome.redundant_groups),
            measurements: problem.measurements(outcome.candidate.values())?,
            diagnostics,
            target_error: outcome.target_error,
            variable_count: problem.count(),
        };
        Ok(SolveResult {
            document: match outcome.candidate.admitted() {
                Some(x) => problem.document_at(x),
                None => document.clone(),
            },
            report,
        })
    };
    solve().unwrap_or_else(|e| SolveResult {
        document: document.clone(),
        report: SolveReport::invalid(e, problem.count()),
    })
}

pub fn validate_saved_constraints(
    document: &Document,
    constraints: &[Constraint],
) -> Result<SolveReport> {
    let targets = document
        .points
        .iter()
        .map(|p| (p.id.clone(), p.position))
        .collect();
    let result = solve_constraints(
        document,
        constraints,
        Some(&targets),
        SolverOptions::default(),
        true,
    );
    if !result.success() {
        if let Some(error) = result.report.capacity_error() {
            return Err(error);
        }
        return Err(SketchError::new(
            "INVALID_SAVED_CONSTRAINTS",
            "saved geometry does not satisfy its hard constraints",
        ));
    }
    for (before, after) in document.entities.iter().zip(&result.document.entities) {
        if let (Entity::Circle { radius: a, .. }, Entity::Circle { radius: b, .. }) =
            (before, after)
        {
            if (a - b).abs() > 1e-6_f64.max(1e-8 * a.abs().max(b.abs())) {
                return Err(SketchError::new(
                    "INVALID_SAVED_CONSTRAINTS",
                    "saved geometry violates a driving radius",
                ));
            }
        }
    }
    Ok(result.report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eas3l_model::sketch::Point;
    fn line_document() -> Document {
        let mut d = Document::new("solver");
        d.revision = 7;
        d.points = vec![
            Point {
                id: "a".into(),
                position: [0.0, 0.0],
                role: "authored".into(),
            },
            Point {
                id: "b".into(),
                position: [4.0, 3.0],
                role: "authored".into(),
            },
        ];
        d.entities = vec![Entity::Line {
            id: "line".into(),
            start: "a".into(),
            end: "b".into(),
            construction: false,
            extension: "infinite_support".into(),
        }];
        d
    }
    fn constraint(id: &str, kind: K, refs: &[&str], value: Option<f64>) -> Constraint {
        let mut c = Constraint::new(id, kind, refs.iter().map(|x| (*x).into()).collect());
        c.value = value;
        c
    }
    fn fixed(id: &str, p: [f64; 2]) -> Constraint {
        let mut c = constraint(&format!("fix-{id}"), K::FixedPoint, &[id], None);
        c.datum = p.to_vec();
        c
    }
    #[test]
    fn fixed_horizontal_length_has_independently_correct_solution() {
        let d = line_document();
        let constraints = vec![
            fixed("a", [0.0, 0.0]),
            constraint("h", K::Horizontal, &["line"], None),
            constraint("length", K::Length, &["line"], Some(5.0)),
        ];
        let result = solve_constraints(&d, &constraints, None, SolverOptions::default(), false);
        assert!(result.success(), "{:?}", result.report);
        assert_eq!(result.report.status, SolveStatus::FullyConstrained);
        assert_eq!(result.report.remaining_dof, 0);
        assert_eq!(result.document.revision, 7);
        assert!(dist(result.document.point("a").unwrap().position, [0.0, 0.0]) < 1e-7);
        assert!(dist(result.document.point("b").unwrap().position, [5.0, 0.0]) < 1e-7);
        assert!(result.report.max_residual <= 1.0);
    }
    #[test]
    fn nullspace_drag_preserves_hard_length_and_exact_refusal_rolls_back() {
        let d = line_document();
        let constraints = vec![
            fixed("a", [0.0, 0.0]),
            constraint("length", K::Length, &["line"], Some(5.0)),
        ];
        let targets = BTreeMap::from([("b".into(), [8.0, 8.0])]);
        let result = solve_constraints(
            &d,
            &constraints,
            Some(&targets),
            SolverOptions::default(),
            false,
        );
        assert!(result.success(), "{:?}", result.report);
        let a = result.document.point("a").unwrap().position;
        let b = result.document.point("b").unwrap().position;
        assert!((dist(a, b) - 5.0).abs() < 1e-7);
        assert!(result.report.target_error > 1.0);
        assert!(result
            .report
            .diagnostics
            .iter()
            .any(|d| d.code == "TARGET_LIMITED"));
        let blocked = solve_constraints(
            &d,
            &constraints,
            Some(&targets),
            SolverOptions::default(),
            true,
        );
        assert_eq!(blocked.report.status, SolveStatus::BlockedByConstraints);
        assert_eq!(blocked.document, d);
    }
    #[test]
    fn inconsistent_redundant_reference_and_saved_feasibility_are_distinct() {
        let d = line_document();
        let reference = Constraint {
            mode: ConstraintMode::Reference,
            ..constraint("measure", K::Length, &["line"], None)
        };
        let result = solve_constraints(&d, &[reference], None, SolverOptions::default(), false);
        assert_eq!(result.document, d);
        assert_eq!(result.report.measurements, vec![("measure".into(), 5.0)]);
        assert_eq!(result.report.remaining_dof, 4);
        let duplicate = vec![
            fixed("a", [0.0, 0.0]),
            Constraint {
                id: "another".into(),
                ..fixed("a", [0.0, 0.0])
            },
        ];
        let result = solve_constraints(&d, &duplicate, None, SolverOptions::default(), false);
        assert_eq!(result.report.status, SolveStatus::Redundant);
        assert_eq!(result.report.redundant_ids, vec!["another"]);
        let conflict = vec![
            fixed("a", [0.0, 0.0]),
            Constraint {
                id: "other".into(),
                ..fixed("a", [1.0, 0.0])
            },
        ];
        let result = solve_constraints(&d, &conflict, None, SolverOptions::default(), false);
        assert_eq!(result.report.status, SolveStatus::Inconsistent);
        assert_eq!(result.document, d);
        assert!(
            validate_saved_constraints(&d, &[constraint("h", K::Horizontal, &["line"], None)])
                .is_err()
        );
    }

    #[test]
    fn disabled_fixed_point_releases_targets_without_losing_its_datum() {
        let d = line_document();
        let mut pin = fixed("a", [0.0, 0.0]);
        pin.enabled = false;
        let targets = BTreeMap::from([("a".to_string(), [7.0, 8.0])]);
        let result = solve_constraints(
            &d,
            std::slice::from_ref(&pin),
            Some(&targets),
            SolverOptions::default(),
            true,
        );
        assert!(result.success(), "{:?}", result.report);
        assert_eq!(result.report.remaining_dof, 4);
        assert!(dist(result.document.point("a").unwrap().position, [7.0, 8.0]) < 1e-8);
        assert_eq!(pin.datum, vec![0.0, 0.0]);
        pin.enabled = true;
        let restored = solve_constraints(
            &result.document,
            &[pin],
            None,
            SolverOptions::default(),
            false,
        );
        assert!(restored.success(), "{:?}", restored.report);
        assert!(dist(restored.document.point("a").unwrap().position, [0.0, 0.0]) < 1e-8);
    }
    #[test]
    fn finite_segment_and_stored_arc_branches_are_enforced() {
        let mut d = line_document();
        d.points.push(Point {
            id: "p".into(),
            position: [8.0, 6.0],
            role: "authored".into(),
        });
        let on = constraint("on", K::PointOnSegment, &["p", "line"], None);
        let result = solve_constraints(&d, &[on], None, SolverOptions::default(), false);
        assert_eq!(result.report.status, SolveStatus::BranchViolation);
        assert_eq!(result.document, d);
        d.points = vec![
            Point {
                id: "s".into(),
                position: [1.0, 0.0],
                role: "authored".into(),
            },
            Point {
                id: "e".into(),
                position: [0.0, 1.0],
                role: "authored".into(),
            },
            Point {
                id: "o".into(),
                position: [0.0, 0.0],
                role: "implicit_center".into(),
            },
            Point {
                id: "p".into(),
                position: [-1.0, 0.0],
                role: "authored".into(),
            },
        ];
        d.entities = vec![Entity::Arc {
            id: "arc".into(),
            start: "s".into(),
            end: "e".into(),
            center: "o".into(),
            clockwise: false,
            construction: false,
            extension: "tangent_rays".into(),
        }];
        let on = constraint("on", K::PointOnArc, &["p", "arc"], None);
        let result = solve_constraints(&d, &[on], None, SolverOptions::default(), false);
        assert_eq!(result.report.status, SolveStatus::BranchViolation);
        assert_eq!(result.document, d);
    }
    #[test]
    fn every_constraint_analytic_jacobian_matches_finite_differences() {
        let mut d = Document::new("jacobian");
        d.points = [
            ("a", [1., 2.]),
            ("b", [5., 3.]),
            ("c", [-2., 4.]),
            ("d", [1., 8.]),
            ("p", [2., 5.]),
            ("o", [0., 0.]),
            ("s", [3., 0.]),
            ("e", [0., 3.]),
            ("o2", [6., 0.]),
            ("e2", [6., -3.]),
            ("t", [3., -4.]),
            ("ca", [-3., -2.]),
            ("cb", [4., -2.]),
        ]
        .into_iter()
        .map(|(id, position)| Point {
            id: id.into(),
            position,
            role: "authored".into(),
        })
        .collect();
        let line = |id: &str, a: &str, b: &str| Entity::Line {
            id: id.into(),
            start: a.into(),
            end: b.into(),
            construction: false,
            extension: "infinite_support".into(),
        };
        let arc = |id: &str, s: &str, e: &str, o: &str| Entity::Arc {
            id: id.into(),
            start: s.into(),
            end: e.into(),
            center: o.into(),
            clockwise: false,
            construction: false,
            extension: "tangent_rays".into(),
        };
        d.entities = vec![
            line("lineA", "a", "b"),
            line("lineB", "c", "d"),
            line("tangent", "t", "s"),
            Entity::Circle {
                id: "circleA".into(),
                center: "ca".into(),
                radius: 2.7,
                construction: false,
            },
            Entity::Circle {
                id: "circleB".into(),
                center: "cb".into(),
                radius: 1.6,
                construction: false,
            },
            arc("arcA", "s", "e", "o"),
            arc("arcB", "s", "e2", "o2"),
        ];
        let cases = vec![
            fixed("a", [0.5, 1.0]),
            constraint("coincident", K::Coincident, &["a", "c"], None),
            constraint("horizontal", K::Horizontal, &["lineA"], None),
            constraint("horizontal-points", K::Horizontal, &["a", "b"], None),
            constraint("vertical", K::Vertical, &["lineA"], None),
            constraint("vertical-points", K::Vertical, &["a", "b"], None),
            constraint("on-line", K::PointOnLine, &["p", "lineA"], None),
            constraint("on-segment", K::PointOnSegment, &["p", "lineA"], None),
            constraint("on-circle", K::PointOnCircle, &["p", "circleA"], None),
            constraint("on-arc", K::PointOnArc, &["p", "arcA"], None),
            constraint("parallel", K::Parallel, &["lineA", "lineB"], None),
            constraint("perpendicular", K::Perpendicular, &["lineA", "lineB"], None),
            constraint("collinear", K::Collinear, &["lineA", "lineB"], None),
            constraint("distance", K::Distance, &["a", "c"], Some(3.4)),
            constraint("length", K::Length, &["lineA"], Some(4.5)),
            constraint(
                "horizontal-distance",
                K::HorizontalDistance,
                &["a", "c"],
                Some(-2.3),
            ),
            constraint(
                "vertical-distance",
                K::VerticalDistance,
                &["a", "c"],
                Some(1.7),
            ),
            constraint("point-offset", K::SignedOffset, &["p", "lineB"], Some(-1.2)),
            constraint(
                "line-offset",
                K::SignedOffset,
                &["lineA", "lineB"],
                Some(-1.2),
            ),
            constraint("axis-angle", K::Angle, &["lineA"], Some(-0.2)),
            constraint("pair-angle", K::Angle, &["lineA", "lineB"], Some(0.8)),
            constraint("circle-radius", K::Radius, &["circleA"], Some(2.0)),
            constraint("arc-radius", K::Radius, &["arcA"], Some(2.5)),
            constraint("diameter", K::Diameter, &["circleA"], Some(5.5)),
            constraint("equal-length", K::EqualLength, &["lineA", "lineB"], None),
            constraint("equal-radius", K::EqualRadius, &["circleA", "arcA"], None),
            constraint("midpoint-line", K::Midpoint, &["p", "lineA"], None),
            constraint("midpoint-points", K::Midpoint, &["p", "a", "b"], None),
            constraint("concentric", K::Concentric, &["circleA", "arcA"], None),
            constraint(
                "line-arc-tangent",
                K::Tangent,
                &["tangent", "arcA", "s"],
                None,
            ),
            constraint("arc-arc-tangent", K::Tangent, &["arcA", "arcB", "s"], None),
        ];
        for mut c in cases {
            c.datum_angle = 0.37;
            let name = c.id.clone();
            let constraints = [c];
            let p =
                Problem::new(&d, &constraints, &BTreeMap::new(), SolverOptions::default()).unwrap();
            let (_, j, _) = p.equations(&p.initial).unwrap();
            let epsilon = 1e-7;
            for col in 0..p.count() {
                let mut lo = p.initial.clone();
                let mut hi = lo.clone();
                lo[col] -= epsilon;
                hi[col] += epsilon;
                let (a, _, _) = p.equations(&lo).unwrap();
                let (b, _, _) = p.equations(&hi).unwrap();
                for row in 0..j.nrows() {
                    let oracle = (b[row] - a[row]) / (2.0 * epsilon);
                    assert!(
                        (oracle - j[(row, col)]).abs() < 0.02_f64.max(oracle.abs() * 2e-7),
                        "{name} row{row} col{col}: analytic={} finite={oracle}",
                        j[(row, col)]
                    );
                }
            }
        }
    }
}
