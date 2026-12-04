//! Local redundancy and conflict diagnostics over opaque row groups.
use crate::linear::{block_singular_values, blocks, rank_of};
use crate::solve::ADMISSION_RESIDUAL;
use crate::EquationSystem;
use nalgebra::{DMatrix, DVector};

/// Groups that add no rank to the groups before them, in first-row order.
///
/// Each group is judged against the prefix of earlier groups. The prefix is block-diagonal in
/// the Jacobian's connected blocks, so its singular values are its blocks' together: a group
/// recomputes only the blocks it touches, and the rank is counted against the cutoff of the
/// whole prefix, as one SVD of all of it would count it.
pub(crate) fn redundant_groups<S: EquationSystem>(
    system: &S,
    jacobian: &DMatrix<f64>,
    groups: &[S::Group],
    tolerance: f64,
) -> Vec<S::Group> {
    let mut order: Vec<&S::Group> = vec![];
    for group in groups {
        if !order.contains(&group) {
            order.push(group);
        }
    }
    let found = blocks(jacobian);
    let mut prefix_rows: Vec<Vec<usize>> = vec![vec![]; found.rows.len()];
    let mut singular: Vec<Vec<f64>> = vec![vec![]; found.rows.len()];
    let mut row_count = 0;
    let mut result = vec![];
    let mut prior = 0;
    for group in order {
        let mut touched = vec![];
        for (i, row) in groups.iter().enumerate() {
            if row == group {
                row_count += 1;
                if let Some(block) = found.row_block[i] {
                    prefix_rows[block].push(i);
                    if !touched.contains(&block) {
                        touched.push(block);
                    }
                }
            }
        }
        for block in touched {
            // A block's rows stay in row order, as the prefix holds them.
            prefix_rows[block].sort_unstable();
            singular[block] =
                block_singular_values(jacobian, &prefix_rows[block], &found.columns[block]);
        }
        let rank = rank_of(&singular, row_count, jacobian.ncols(), tolerance);
        if rank == prior && system.reports_redundancy(group) {
            result.push(group.clone());
        }
        prior = rank;
    }
    result
}

/// Groups holding a row beyond its tolerance, in first-row order.
pub(crate) fn conflicting_groups<G: Clone + PartialEq>(
    groups: &[G],
    residual: &DVector<f64>,
) -> Vec<G> {
    let mut conflicts = vec![];
    for (group, error) in groups.iter().zip(residual.iter()) {
        if error.abs() > ADMISSION_RESIDUAL && !conflicts.contains(group) {
            conflicts.push(group.clone());
        }
    }
    conflicts
}
