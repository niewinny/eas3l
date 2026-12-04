//! The solve driver: restoration, target optimisation and final admission.
use crate::diagnostics::{conflicting_groups, redundant_groups};
use crate::linear::{limited, maximum, rank_only, rank_solve_unchecked};
use crate::problem::{CapacityError, EquationSystem, Linearization, SystemLayout};
use crate::{SolveBudget, TargetError, Targets};
use nalgebra::{DMatrix, DVector};
use std::fmt;

/// Restoration stops once every normalized row is at or below this.
pub const RESTORATION_RESIDUAL: f64 = 0.25;
/// The final candidate is admitted with every normalized row at or below this.
/// Rows beyond it are the reported conflicts.
pub const ADMISSION_RESIDUAL: f64 = 1.0;

const RESTORATION_HALVINGS: i32 = 24;
const RESTORATION_DECREASE: f64 = 1e-5;
const TARGET_HALVINGS: i32 = 20;
const TARGET_RESTORATION_ITERATIONS: usize = 25;
const TARGET_STEP_FLOOR: f64 = 1e-13;
const TARGET_RELATIVE_DECREASE: f64 = 1e-12;
const TARGET_ABSOLUTE_DECREASE: f64 = 1e-25;

/// Numerical settings of one solve. Normalization and units are the caller's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveOptions {
    /// Relative singular-value cutoff of the hard rows, in the open interval (0, 1).
    pub rank_tolerance: f64,
    pub max_iterations: usize,
    pub target_iterations: usize,
    /// Refuse a candidate that leaves any target beyond its tolerance, rather than
    /// admitting it as limited.
    pub exact_targets: bool,
    /// The largest system to accept. `None` bounds only what can be addressed.
    pub budget: Option<SolveBudget>,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            rank_tolerance: 1e-11,
            max_iterations: 100,
            target_iterations: 32,
            exact_targets: false,
            budget: None,
        }
    }
}
impl SolveOptions {
    fn validate(&self) -> Result<(), OptionsError> {
        if !self.rank_tolerance.is_finite()
            || self.rank_tolerance <= 0.0
            || self.rank_tolerance >= 1.0
        {
            return Err(OptionsError::RankTolerance(self.rank_tolerance));
        }
        if self.max_iterations == 0 || self.target_iterations == 0 {
            return Err(OptionsError::IterationLimit);
        }
        Ok(())
    }
}

/// How a solve ended. Only the first three admit their candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericStatus {
    Underconstrained,
    FullyConstrained,
    /// Admitted, with at least one reported group adding no rank.
    Redundant,
    /// The hard rows failed where the failure proves local inconsistency: the
    /// system is affine, or it has full rank.
    Inconsistent,
    NoConvergence,
    /// A guard refused the candidate. See [`NumericOutcome::violation`].
    GuardViolation,
    /// Exact targets were requested and could not be met.
    BlockedByTargets,
}
impl NumericStatus {
    pub fn admitted(self) -> bool {
        matches!(
            self,
            Self::Underconstrained | Self::FullyConstrained | Self::Redundant
        )
    }
    /// Admitted so far, with no later finding recorded against the candidate.
    fn settled(self) -> bool {
        matches!(self, Self::Underconstrained | Self::FullyConstrained)
    }
}

/// Why the hard rows were not satisfied, kept apart from any guard's refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardFailure {
    Inconsistent,
    NoConvergence,
}

/// The final coordinates, marked with what they may be used for.
#[derive(Clone, Debug, PartialEq)]
pub enum Candidate {
    /// Every hard row and guard admits these coordinates.
    Admitted(DVector<f64>),
    /// The last coordinates of a failed solve, for measurements and reports only.
    Diagnostic(DVector<f64>),
}
impl Candidate {
    /// The solution, only when it was admitted.
    pub fn admitted(&self) -> Option<&DVector<f64>> {
        match self {
            Self::Admitted(x) => Some(x),
            Self::Diagnostic(_) => None,
        }
    }
    /// The coordinates whatever their standing. Never publish these unchecked.
    pub fn values(&self) -> &DVector<f64> {
        match self {
            Self::Admitted(x) | Self::Diagnostic(x) => x,
        }
    }
}

/// The result of a solve that ran to its end.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericOutcome<G, V> {
    pub status: NumericStatus,
    pub candidate: Candidate,
    pub rank: usize,
    pub remaining_dof: usize,
    pub iterations: usize,
    pub max_residual: f64,
    pub target_error: f64,
    /// A target stayed beyond its tolerance while the hard rows and guards held.
    pub target_limited: bool,
    pub hard_failure: Option<HardFailure>,
    /// The guard's refusal, from restoration or from the final check.
    pub violation: Option<V>,
    pub redundant_groups: Vec<G>,
    pub conflicting_groups: Vec<G>,
}

/// A solve that could not run to its end. No candidate exists.
#[derive(Clone, Debug, PartialEq)]
pub enum SolveError<E> {
    Options(OptionsError),
    Capacity(CapacityError),
    Targets(TargetError),
    Shape(ShapeError),
    NonFinite(NonFiniteData),
    /// A callback's own failure.
    System(E),
}
impl<E: fmt::Display> fmt::Display for SolveError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Options(error) => error.fmt(f),
            Self::Capacity(error) => error.fmt(f),
            Self::Targets(error) => error.fmt(f),
            Self::Shape(error) => error.fmt(f),
            Self::NonFinite(error) => error.fmt(f),
            Self::System(error) => error.fmt(f),
        }
    }
}
impl<E: fmt::Debug + fmt::Display> std::error::Error for SolveError<E> {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptionsError {
    RankTolerance(f64),
    IterationLimit,
}
impl fmt::Display for OptionsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankTolerance(value) => {
                write!(
                    f,
                    "the rank tolerance {value} must lie between zero and one"
                )
            }
            Self::IterationLimit => write!(f, "iteration limits must be positive"),
        }
    }
}
impl std::error::Error for OptionsError {}

/// A length that disagrees with the declared [`SystemLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeError {
    Initial {
        expected: usize,
        actual: usize,
    },
    Residual {
        expected: usize,
        actual: usize,
    },
    Jacobian {
        expected: (usize, usize),
        actual: (usize, usize),
    },
    Groups {
        expected: usize,
        actual: usize,
    },
}
impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial { expected, actual } => {
                write!(
                    f,
                    "initial coordinates have {actual} values, expected {expected}"
                )
            }
            Self::Residual { expected, actual } => {
                write!(f, "the residual has {actual} rows, expected {expected}")
            }
            Self::Jacobian { expected, actual } => write!(
                f,
                "the Jacobian is {}x{}, expected {}x{}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::Groups { expected, actual } => {
                write!(f, "{actual} group tokens were supplied for {expected} rows")
            }
        }
    }
}
impl std::error::Error for ShapeError {}

/// Which callback buffer held a nonfinite value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonFiniteData {
    Residual,
    Jacobian,
}
impl fmt::Display for NonFiniteData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Residual => write!(f, "the residual holds a nonfinite value"),
            Self::Jacobian => write!(f, "the Jacobian holds a nonfinite value"),
        }
    }
}
impl std::error::Error for NonFiniteData {}

enum Guard<V> {
    Pass,
    /// The candidate may not be linearized. A guard may have said why.
    Refuse(Option<V>),
}

struct Restored<V> {
    candidate: DVector<f64>,
    feasible: bool,
    iterations: usize,
    violation: Option<V>,
}

/// One solve's fixed inputs.
struct Driver<'a, S> {
    system: &'a S,
    layout: SystemLayout,
    targets: &'a Targets,
    options: &'a SolveOptions,
}
impl<S: EquationSystem> Driver<'_, S> {
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<S::Group>, SolveError<S::Error>> {
        let linear = self.system.linearize(x).map_err(SolveError::System)?;
        let SystemLayout { variables, rows } = self.layout;
        if linear.residual.len() != rows {
            return Err(SolveError::Shape(ShapeError::Residual {
                expected: rows,
                actual: linear.residual.len(),
            }));
        }
        if linear.jacobian.shape() != (rows, variables) {
            return Err(SolveError::Shape(ShapeError::Jacobian {
                expected: (rows, variables),
                actual: linear.jacobian.shape(),
            }));
        }
        if linear.groups.len() != rows {
            return Err(SolveError::Shape(ShapeError::Groups {
                expected: rows,
                actual: linear.groups.len(),
            }));
        }
        if linear.residual.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite(NonFiniteData::Residual));
        }
        if linear.jacobian.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite(NonFiniteData::Jacobian));
        }
        Ok(linear)
    }

    /// Run the caller's guard, then refuse what it let through unless finite.
    fn guard(&self, x: &DVector<f64>) -> Result<Guard<S::Violation>, SolveError<S::Error>> {
        if let Some(violation) = self.system.trial_check(x).map_err(SolveError::System)? {
            return Ok(Guard::Refuse(Some(violation)));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(Guard::Refuse(None));
        }
        Ok(Guard::Pass)
    }

    fn restore(
        &self,
        x: &DVector<f64>,
        limit: usize,
    ) -> Result<Restored<S::Violation>, SolveError<S::Error>> {
        let mut candidate = x.clone();
        let mut issue = None;
        let mut used = 0;
        for iteration in 0..=limit {
            used = iteration;
            if let Guard::Refuse(violation) = self.guard(&candidate)? {
                return Ok(Restored {
                    candidate,
                    feasible: false,
                    iterations: iteration,
                    violation,
                });
            }
            let linear = self.linearize(&candidate)?;
            if maximum(&linear.residual) <= RESTORATION_RESIDUAL {
                return Ok(Restored {
                    candidate,
                    feasible: true,
                    iterations: iteration,
                    violation: None,
                });
            }
            if iteration == limit {
                break;
            }
            let solved = rank_solve_unchecked(
                &linear.jacobian,
                Some(&linear.residual),
                self.options.rank_tolerance,
            );
            if solved.rank == 0 {
                break;
            }
            let step = limited(-solved.solution, &candidate);
            let baseline = linear.residual.norm_squared();
            let mut accepted = false;
            for halving in 0..RESTORATION_HALVINGS {
                let factor = 0.5_f64.powi(halving);
                let trial = &candidate + &step * factor;
                if let Guard::Refuse(invalid) = self.guard(&trial)? {
                    if invalid.is_some() {
                        issue = invalid;
                    }
                    continue;
                }
                let residual = self.linearize(&trial)?.residual;
                if residual.norm_squared() < baseline * (1.0 - RESTORATION_DECREASE * factor)
                    || maximum(&residual) <= RESTORATION_RESIDUAL
                {
                    candidate = trial;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
        Ok(Restored {
            candidate,
            feasible: false,
            iterations: used,
            violation: issue,
        })
    }

    fn optimize_targets(
        &self,
        mut x: DVector<f64>,
    ) -> Result<(DVector<f64>, usize), SolveError<S::Error>> {
        let targets = self.targets;
        let count = self.layout.variables;
        let mut iterations = 0;
        if targets.is_empty() {
            return Ok((x, iterations));
        }
        for _ in 0..self.options.target_iterations {
            // Every target met exactly: the step would be zero and end the loop below.
            if targets
                .indices
                .iter()
                .enumerate()
                .all(|(i, k)| targets.values[i] == x[*k])
            {
                break;
            }
            let linear = self.linearize(&x)?;
            let solved = rank_solve_unchecked(&linear.jacobian, None, self.options.rank_tolerance);
            if solved.rank == count {
                break;
            }
            let projection = solved.projection;
            let delta = DVector::from_iterator(
                targets.len(),
                targets
                    .indices
                    .iter()
                    .enumerate()
                    .map(|(i, k)| targets.values[i] - x[*k]),
            );
            let baseline = delta.norm_squared();
            let projected = DMatrix::from_fn(targets.len(), count, |i, k| {
                projection[(targets.indices[i], k)]
            });
            // I - V_r V_r^T is the orthogonal nullspace projector. Solving its
            // selected rows avoids assuming the SVD implementation supplies full V.
            // Target least squares uses a relative singular cutoff, unlike hard
            // feasibility rank which also scales by the matrix dimensions.
            let target_cutoff =
                self.options.rank_tolerance / projected.nrows().max(projected.ncols()) as f64;
            let coeffs = rank_solve_unchecked(&projected, Some(&delta), target_cutoff).solution;
            let step = limited(&projection * coeffs, &x);
            if step.norm() <= TARGET_STEP_FLOOR {
                break;
            }
            let mut accepted = false;
            for halving in 0..TARGET_HALVINGS {
                let trial = &x + &step * 0.5_f64.powi(halving);
                let restored = self.restore(
                    &trial,
                    TARGET_RESTORATION_ITERATIONS.min(self.options.max_iterations),
                )?;
                iterations += restored.iterations + 1;
                if !restored.feasible {
                    continue;
                }
                let trial = restored.candidate;
                let cost = targets
                    .indices
                    .iter()
                    .enumerate()
                    .map(|(i, k)| (targets.values[i] - trial[*k]).powi(2))
                    .sum::<f64>();
                if cost
                    < baseline - (baseline * TARGET_RELATIVE_DECREASE).max(TARGET_ABSOLUTE_DECREASE)
                {
                    x = trial;
                    accepted = true;
                    break;
                }
            }
            if !accepted || targets.error(&x) <= targets.tolerance() {
                break;
            }
        }
        Ok((x, iterations))
    }
}

/// Restore the hard rows from `initial`, optimise `targets` inside their nullspace
/// and report the result.
///
/// The layout is admitted against the budget, and options and targets validated,
/// before any buffer is allocated and before any equation or guard callback runs.
pub fn solve<S: EquationSystem>(
    system: &S,
    initial: &DVector<f64>,
    targets: &Targets,
    options: &SolveOptions,
) -> Result<NumericOutcome<S::Group, S::Violation>, SolveError<S::Error>> {
    options.validate().map_err(SolveError::Options)?;
    let layout = system.layout();
    layout
        .admit(options.budget.as_ref())
        .map_err(SolveError::Capacity)?;
    if initial.len() != layout.variables {
        return Err(SolveError::Shape(ShapeError::Initial {
            expected: layout.variables,
            actual: initial.len(),
        }));
    }
    targets
        .validate(layout.variables)
        .map_err(SolveError::Targets)?;
    let driver = Driver {
        system,
        layout,
        targets,
        options,
    };

    let restored = driver.restore(initial, options.max_iterations)?;
    let Restored {
        mut candidate,
        feasible,
        mut iterations,
        violation: restoration_issue,
    } = restored;
    if feasible {
        let (next, used) = driver.optimize_targets(candidate)?;
        candidate = next;
        iterations += used;
    }

    let linear = driver.linearize(&candidate)?;
    let count = layout.variables;
    let rank = rank_only(&linear.jacobian, options.rank_tolerance);
    let max_residual = maximum(&linear.residual);
    let mut status = if rank < count {
        NumericStatus::Underconstrained
    } else {
        NumericStatus::FullyConstrained
    };
    let mut hard_failure = None;
    let mut violation = None;
    if !feasible || max_residual > ADMISSION_RESIDUAL {
        let (failure, failed) = if system.affine_hard_equations() || rank == count {
            (HardFailure::Inconsistent, NumericStatus::Inconsistent)
        } else {
            (HardFailure::NoConvergence, NumericStatus::NoConvergence)
        };
        hard_failure = Some(failure);
        status = failed;
        if restoration_issue.is_some() {
            status = NumericStatus::GuardViolation;
            violation = restoration_issue;
        }
    } else if let Some(issue) = system.final_check(&candidate).map_err(SolveError::System)? {
        status = NumericStatus::GuardViolation;
        violation = Some(issue);
    }

    let target_error = targets.error(&candidate);
    let target_limited = status.settled() && target_error > targets.tolerance();
    if target_limited && options.exact_targets {
        status = NumericStatus::BlockedByTargets;
    }
    let redundant = if feasible {
        redundant_groups(
            system,
            &linear.jacobian,
            &linear.groups,
            options.rank_tolerance,
        )
    } else {
        vec![]
    };
    if !redundant.is_empty() && status.settled() {
        status = NumericStatus::Redundant;
    }
    let conflicts = conflicting_groups(&linear.groups, &linear.residual);

    Ok(NumericOutcome {
        status,
        candidate: if status.admitted() {
            Candidate::Admitted(candidate)
        } else {
            Candidate::Diagnostic(candidate)
        },
        rank,
        remaining_dof: count - rank,
        iterations,
        max_residual,
        target_error,
        target_limited,
        hard_failure,
        violation,
        redundant_groups: redundant,
        conflicting_groups: conflicts,
    })
}
