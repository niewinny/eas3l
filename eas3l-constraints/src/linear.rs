//! The SVD rank solve, nullspace projector and step limit.
use nalgebra::{DMatrix, DVector};
use std::fmt;

/// A step never exceeds `max(STEP_CAP_FACTOR * |x|, STEP_CAP_FLOOR)`.
const STEP_CAP_FACTOR: f64 = 4.0;
const STEP_CAP_FLOOR: f64 = 1.0;

/// One rank-revealing least-squares result.
#[derive(Clone, Debug, PartialEq)]
pub struct RankSolution {
    /// Singular values above the dimension-scaled cutoff.
    pub rank: usize,
    /// Minimum-norm solution of `J s = rhs`; zero when no right side was given.
    pub solution: DVector<f64>,
    /// The orthogonal projector `I - V_r V_r^T` onto the local nullspace.
    pub projection: DMatrix<f64>,
}

/// Data [`rank_solve`] refuses before reaching the decomposition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearDataError {
    NonFiniteMatrix,
    NonFiniteRightSide,
    RightSideLength { expected: usize, actual: usize },
    Tolerance(f64),
}
impl fmt::Display for LinearDataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteMatrix => write!(f, "the matrix holds a nonfinite value"),
            Self::NonFiniteRightSide => write!(f, "the right side holds a nonfinite value"),
            Self::RightSideLength { expected, actual } => {
                write!(f, "the right side has {actual} rows, expected {expected}")
            }
            Self::Tolerance(value) => {
                write!(
                    f,
                    "the rank tolerance {value} must be finite and not negative"
                )
            }
        }
    }
}
impl std::error::Error for LinearDataError {}

/// Rank, minimum-norm solution and nullspace projector of `j`.
///
/// A singular value counts toward the rank when it exceeds
/// `tolerance * max(rows, columns) * largest_singular_value`.
pub fn rank_solve(
    j: &DMatrix<f64>,
    rhs: Option<&DVector<f64>>,
    tolerance: f64,
) -> Result<RankSolution, LinearDataError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(LinearDataError::Tolerance(tolerance));
    }
    if j.iter().any(|x| !x.is_finite()) {
        return Err(LinearDataError::NonFiniteMatrix);
    }
    if let Some(rhs) = rhs {
        if rhs.len() != j.nrows() {
            return Err(LinearDataError::RightSideLength {
                expected: j.nrows(),
                actual: rhs.len(),
            });
        }
        if rhs.iter().any(|x| !x.is_finite()) {
            return Err(LinearDataError::NonFiniteRightSide);
        }
    }
    Ok(rank_solve_unchecked(j, rhs, tolerance))
}

/// The driver's rank solve. `j` must be finite and `rhs` must match its rows.
///
/// The right side may hold infinities: an unreachable target stays unreachable.
pub(crate) fn rank_solve_unchecked(
    j: &DMatrix<f64>,
    rhs: Option<&DVector<f64>>,
    tolerance: f64,
) -> RankSolution {
    let count = j.ncols();
    let mut solution = DVector::zeros(count);
    let mut projection = DMatrix::identity(count, count);
    if j.nrows() == 0 || count == 0 {
        return RankSolution {
            rank: 0,
            solution,
            projection,
        };
    }
    let svd = j.clone().svd(true, true);
    let u = svd.u.expect("requested U");
    let vt = svd.v_t.expect("requested V");
    let cutoff = tolerance * j.nrows().max(count) as f64 * svd.singular_values[0];
    let rank = svd.singular_values.iter().filter(|s| **s > cutoff).count();
    for k in 0..rank {
        let coeff = rhs.map_or(0.0, |r| u.column(k).dot(r) / svd.singular_values[k]);
        for i in 0..count {
            solution[i] += vt[(k, i)] * coeff;
            for a in 0..count {
                projection[(i, a)] -= vt[(k, i)] * vt[(k, a)];
            }
        }
    }
    RankSolution {
        rank,
        solution,
        projection,
    }
}

/// The rows and columns of a matrix that share no nonzero entry with any other block.
pub(crate) struct Blocks {
    /// Each block's rows, in ascending order.
    pub rows: Vec<Vec<usize>>,
    /// Each block's columns, in ascending order.
    pub columns: Vec<Vec<usize>>,
    /// The block a row belongs to; `None` for a row with no nonzero entry.
    pub row_block: Vec<Option<usize>>,
}

fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Splits `j` into blocks joined by nonzero entries. A block-diagonal matrix's singular values
/// are its blocks' singular values together.
pub(crate) fn blocks(j: &DMatrix<f64>) -> Blocks {
    let (rows, columns) = j.shape();
    let mut parent: Vec<usize> = (0..columns).collect();
    let mut first = vec![None; rows];
    for (r, slot) in first.iter_mut().enumerate() {
        for c in 0..columns {
            if j[(r, c)] != 0.0 {
                match *slot {
                    None => *slot = Some(c),
                    Some(lead) => {
                        let (a, b) = (root(&mut parent, lead), root(&mut parent, c));
                        if a != b {
                            parent[a.max(b)] = a.min(b);
                        }
                    }
                }
            }
        }
    }
    let mut index: Vec<Option<usize>> = vec![None; columns];
    let mut result = Blocks {
        rows: vec![],
        columns: vec![],
        row_block: vec![None; rows],
    };
    for (r, lead) in first.iter().enumerate() {
        let Some(lead) = *lead else {
            continue;
        };
        let key = root(&mut parent, lead);
        let block = match index[key] {
            Some(block) => block,
            None => {
                result.rows.push(vec![]);
                result.columns.push(vec![]);
                index[key] = Some(result.rows.len() - 1);
                result.rows.len() - 1
            }
        };
        result.rows[block].push(r);
        result.row_block[r] = Some(block);
    }
    for c in 0..columns {
        if let Some(block) = index[root(&mut parent, c)] {
            result.columns[block].push(c);
        }
    }
    result
}

/// The singular values of the rows and columns given, in no particular order.
pub(crate) fn block_singular_values(
    j: &DMatrix<f64>,
    rows: &[usize],
    columns: &[usize],
) -> Vec<f64> {
    if rows.is_empty() || columns.is_empty() {
        return vec![];
    }
    DMatrix::from_fn(rows.len(), columns.len(), |r, c| j[(rows[r], columns[c])])
        .singular_values_unordered()
        .iter()
        .copied()
        .collect()
}

/// How many singular values pass [`rank_solve`]'s cutoff, given every block's values.
pub(crate) fn rank_of(singular: &[Vec<f64>], rows: usize, columns: usize, tolerance: f64) -> usize {
    let largest = singular.iter().flatten().copied().fold(0.0_f64, f64::max);
    let cutoff = tolerance * rows.max(columns) as f64 * largest;
    singular.iter().flatten().filter(|s| **s > cutoff).count()
}

/// The rank [`rank_solve`] reports, with no solution or projector built.
pub(crate) fn rank_only(j: &DMatrix<f64>, tolerance: f64) -> usize {
    if j.nrows() == 0 || j.ncols() == 0 {
        return 0;
    }
    let found = blocks(j);
    let singular: Vec<Vec<f64>> = found
        .rows
        .iter()
        .zip(&found.columns)
        .map(|(rows, columns)| block_singular_values(j, rows, columns))
        .collect();
    rank_of(&singular, j.nrows(), j.ncols(), tolerance)
}

pub(crate) fn limited(mut step: DVector<f64>, x: &DVector<f64>) -> DVector<f64> {
    let length = step.norm();
    let max = (x.norm() * STEP_CAP_FACTOR).max(STEP_CAP_FLOOR);
    if length > max {
        step *= max / length;
    }
    step
}

pub(crate) fn maximum(v: &DVector<f64>) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0, f64::max)
}
