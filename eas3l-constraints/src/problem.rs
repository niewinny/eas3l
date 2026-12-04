//! What a caller supplies: the system, its targets and its resource budget.
use nalgebra::{DMatrix, DVector};
use std::fmt;

/// Dimensions a system declares before anything is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemLayout {
    pub variables: usize,
    /// The exact row count of every linearization.
    pub rows: usize,
}
impl SystemLayout {
    /// Scalars in one residual, Jacobian and nullspace projector together, or
    /// `None` when that exceeds what one allocation can address.
    pub fn dense_scalars(&self) -> Option<usize> {
        let jacobian = self.rows.checked_mul(self.variables)?;
        let projector = self.variables.checked_mul(self.variables)?;
        let scalars = jacobian.checked_add(projector)?.checked_add(self.rows)?;
        (scalars <= isize::MAX as usize / size_of::<f64>()).then_some(scalars)
    }
    /// Check this layout against an optional budget. Dense sizes that cannot be
    /// addressed are refused even without one.
    pub fn admit(&self, budget: Option<&SolveBudget>) -> Result<(), CapacityError> {
        if let Some(budget) = budget {
            if self.variables > budget.max_variables {
                return Err(CapacityError::Variables {
                    requested: self.variables,
                    limit: budget.max_variables,
                });
            }
            if self.rows > budget.max_rows {
                return Err(CapacityError::Rows {
                    requested: self.rows,
                    limit: budget.max_rows,
                });
            }
        }
        if self.dense_scalars().is_none() {
            return Err(CapacityError::DenseOverflow {
                variables: self.variables,
                rows: self.rows,
            });
        }
        Ok(())
    }
}

/// A caller's limit on the dense system [`crate::solve()`] may build.
///
/// This bounds the size of the system, not its running time: iteration limits
/// stay in [`crate::SolveOptions`] and redundancy diagnostics run one SVD per
/// row group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolveBudget {
    pub max_variables: usize,
    pub max_rows: usize,
}

/// A recoverable refusal, returned before any dense buffer exists and before any
/// equation or guard callback runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityError {
    Variables { requested: usize, limit: usize },
    Rows { requested: usize, limit: usize },
    DenseOverflow { variables: usize, rows: usize },
}
impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Variables { requested, limit } => {
                write!(f, "{requested} variables exceed the limit of {limit}")
            }
            Self::Rows { requested, limit } => {
                write!(f, "{requested} rows exceed the limit of {limit}")
            }
            Self::DenseOverflow { variables, rows } => {
                write!(
                    f,
                    "{rows} rows by {variables} variables cannot be allocated"
                )
            }
        }
    }
}
impl std::error::Error for CapacityError {}

/// One evaluation of a system at a candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Linearization<G> {
    /// Each row divided by its own tolerance: magnitude one is exactly in tolerance.
    pub residual: DVector<f64>,
    /// The analytic Jacobian of `residual`, one row per residual row.
    pub jacobian: DMatrix<f64>,
    /// The group token owning each row.
    pub groups: Vec<G>,
}

/// A numerical system the driver solves through callbacks.
///
/// `layout` is read before anything else and must not evaluate equations. The
/// driver holds no entity, unit or saved-model knowledge: it only compares group
/// tokens and hands violations back unopened.
pub trait EquationSystem {
    /// Opaque identity of a group of rows. Rows of one group need not be adjacent.
    type Group: Clone + PartialEq;
    /// A guard's refusal, returned to the caller as supplied.
    type Violation;
    /// A failure raised by a callback, returned as [`crate::SolveError::System`].
    type Error;

    fn layout(&self) -> SystemLayout;

    /// Evaluate the rows at `x`.
    ///
    /// During restoration and target optimisation `x` is finite. A nonfinite
    /// `initial` supplied by the caller is still linearized once for diagnostics.
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<Self::Group>, Self::Error>;

    /// Whether a group that adds no rank is worth reporting. Intrinsic groups that
    /// a user never authored return `false`; they still contribute rank.
    fn reports_redundancy(&self, _group: &Self::Group) -> bool {
        true
    }

    /// A guard run on every candidate during restoration, before it is linearized.
    fn trial_check(&self, _x: &DVector<f64>) -> Result<Option<Self::Violation>, Self::Error> {
        Ok(None)
    }

    /// A guard run once on the final candidate, after its residual is admitted.
    /// Domain limits that must not act as restoration penalties belong here.
    fn final_check(&self, _x: &DVector<f64>) -> Result<Option<Self::Violation>, Self::Error> {
        Ok(None)
    }

    /// Whether the hard equations are affine. Failing to satisfy them then proves
    /// local inconsistency rather than an unconverged solve.
    fn affine_hard_equations(&self) -> bool {
        false
    }
}

/// Scalar parameters to pull toward requested values inside the hard nullspace.
///
/// Members form groups whose Euclidean norm is one point's error, so a sketch can
/// group `(x, y)` while another client uses one-dimensional or three-dimensional
/// parameters. [`Targets::error`] is the largest group norm times `metric_scale`.
/// An infinite value is allowed and simply stays unreachable; NaN is refused.
#[derive(Clone, Debug, PartialEq)]
pub struct Targets {
    pub(crate) indices: Vec<usize>,
    pub(crate) values: Vec<f64>,
    group_ends: Vec<usize>,
    metric_scale: f64,
    tolerance: f64,
}
impl Targets {
    /// No target at all: the error is always zero.
    pub fn none() -> Self {
        Self::new(1.0, 0.0)
    }
    /// An empty set whose error is measured as `norm * metric_scale` and is met
    /// at `tolerance` or below.
    pub fn new(metric_scale: f64, tolerance: f64) -> Self {
        Self {
            indices: vec![],
            values: vec![],
            group_ends: vec![],
            metric_scale,
            tolerance,
        }
    }
    /// Add one norm group of `(variable index, requested value)` members.
    pub fn push_group(&mut self, members: &[(usize, f64)]) {
        for (index, value) in members {
            self.indices.push(*index);
            self.values.push(*value);
        }
        self.group_ends.push(self.indices.len());
    }
    pub fn with_group(mut self, members: &[(usize, f64)]) -> Self {
        self.push_group(members);
        self
    }
    /// The number of scalar members.
    pub fn len(&self) -> usize {
        self.indices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }
    /// The largest group norm at `x`, in caller units. `x` must hold every index.
    pub fn error(&self, x: &DVector<f64>) -> f64 {
        let mut start = 0;
        let mut result = 0.0_f64;
        for end in &self.group_ends {
            let group = start..*end;
            let norm = match group.len() {
                1 => (x[self.indices[start]] - self.values[start]).abs(),
                // The two-member form is `hypot` itself, not a fold around it.
                2 => (x[self.indices[start]] - self.values[start])
                    .hypot(x[self.indices[start + 1]] - self.values[start + 1]),
                _ => group.fold(0.0_f64, |norm, i| {
                    norm.hypot(x[self.indices[i]] - self.values[i])
                }),
            };
            result = result.max(norm * self.metric_scale);
            start = *end;
        }
        result
    }
    pub(crate) fn validate(&self, variables: usize) -> Result<(), TargetError> {
        if !self.metric_scale.is_finite() || self.metric_scale <= 0.0 {
            return Err(TargetError::MetricScale(self.metric_scale));
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(TargetError::Tolerance(self.tolerance));
        }
        let mut start = 0;
        for (group, end) in self.group_ends.iter().enumerate() {
            if *end == start {
                return Err(TargetError::EmptyGroup { group });
            }
            start = *end;
        }
        for (index, value) in self.indices.iter().zip(&self.values) {
            if *index >= variables {
                return Err(TargetError::IndexOutOfRange {
                    index: *index,
                    variables,
                });
            }
            if value.is_nan() {
                return Err(TargetError::NotANumber { index: *index });
            }
        }
        Ok(())
    }
}

/// Target data [`crate::solve()`] refuses before any callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetError {
    MetricScale(f64),
    Tolerance(f64),
    EmptyGroup { group: usize },
    IndexOutOfRange { index: usize, variables: usize },
    NotANumber { index: usize },
}
impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MetricScale(value) => {
                write!(
                    f,
                    "the target metric scale {value} must be finite and positive"
                )
            }
            Self::Tolerance(value) => {
                write!(
                    f,
                    "the target tolerance {value} must be finite and not negative"
                )
            }
            Self::EmptyGroup { group } => write!(f, "target group {group} has no members"),
            Self::IndexOutOfRange { index, variables } => {
                write!(f, "target index {index} is outside {variables} variables")
            }
            Self::NotANumber { index } => write!(f, "the target of variable {index} is NaN"),
        }
    }
}
impl std::error::Error for TargetError {}
