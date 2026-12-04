//! The block-wise rank work must decide exactly as one SVD of everything decides.
use crate::diagnostics::redundant_groups;
use crate::linear::{rank_only, rank_solve_unchecked};
use crate::problem::{EquationSystem, Linearization, SystemLayout};
use nalgebra::{DMatrix, DVector};

/// Groups by number; reports every group, as a sketch's authored relations are reported.
struct Rows(usize, usize);
impl EquationSystem for Rows {
    type Group = usize;
    type Violation = ();
    type Error = ();
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: self.1,
            rows: self.0,
        }
    }
    fn linearize(&self, _x: &DVector<f64>) -> Result<Linearization<usize>, ()> {
        unreachable!("the report reads the Jacobian it is given")
    }
}

/// The report as it was: one SVD of the whole prefix per group.
fn redundant_groups_by_whole_prefix(jacobian: &DMatrix<f64>, groups: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = vec![];
    for group in groups {
        if !order.contains(group) {
            order.push(*group);
        }
    }
    let mut indices = vec![];
    let mut result = vec![];
    let mut prior = 0;
    for group in order {
        indices.extend(
            groups
                .iter()
                .enumerate()
                .filter_map(|(i, row)| (*row == group).then_some(i)),
        );
        let rows = DMatrix::from_fn(indices.len(), jacobian.ncols(), |i, k| {
            jacobian[(indices[i], k)]
        });
        let rank = rank_solve_unchecked(&rows, None, 1e-11).rank;
        if rank == prior {
            result.push(group);
        }
        prior = rank;
    }
    result
}

/// A small generator: the crate takes no random dependency.
struct Numbers(u64);
impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f64) / ((1_u64 << 31) as f64)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

/// A Jacobian like a sketch's: parts that share no variable, rows that repeat or combine rows of
/// their own part, groups of one to three rows, and rows in any order.
fn sketch_like(seed: u64) -> (DMatrix<f64>, Vec<usize>) {
    let mut numbers = Numbers(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let parts = 1 + numbers.below(6);
    let mut variables = 0;
    let mut rows: Vec<(Vec<f64>, usize)> = vec![];
    let mut layout = vec![];
    for _ in 0..parts {
        let width = 2 + numbers.below(8);
        layout.push((variables, width));
        variables += width;
    }
    let mut group = 0;
    for &(start, width) in &layout {
        let mut part_rows: Vec<Vec<f64>> = vec![];
        for _ in 0..(1 + numbers.below(2 * width)) {
            let mut row = vec![0.0; variables];
            match numbers.below(4) {
                // A repeat of an earlier row of this part: adds no rank.
                0 if !part_rows.is_empty() => {
                    let earlier = &part_rows[numbers.below(part_rows.len())];
                    row.clone_from(earlier);
                }
                // A sum of two earlier rows: adds no rank either.
                1 if part_rows.len() > 1 => {
                    let (a, b) = (
                        numbers.below(part_rows.len()),
                        numbers.below(part_rows.len()),
                    );
                    for k in 0..variables {
                        row[k] = part_rows[a][k] + 0.5 * part_rows[b][k];
                    }
                }
                _ => {
                    for k in 0..width {
                        if numbers.next() < 0.6 {
                            row[start + k] = numbers.next() * 4.0 - 2.0;
                        }
                    }
                }
            }
            part_rows.push(row.clone());
            if numbers.next() < 0.6 {
                group += 1;
            }
            rows.push((row, group));
        }
        group += 1;
    }
    // Interleave the parts' rows, as relations are added in any order.
    for i in (1..rows.len()).rev() {
        let j = numbers.below(i + 1);
        rows.swap(i, j);
    }
    let jacobian = DMatrix::from_fn(rows.len(), variables, |r, c| rows[r].0[c]);
    (jacobian, rows.into_iter().map(|(_, group)| group).collect())
}

#[test]
fn the_rank_is_the_one_a_whole_svd_counts() {
    for seed in 0..1_000 {
        let (jacobian, _groups) = sketch_like(seed);
        assert_eq!(
            rank_only(&jacobian, 1e-11),
            rank_solve_unchecked(&jacobian, None, 1e-11).rank,
            "seed {seed}"
        );
    }
}

#[test]
fn the_redundant_groups_are_the_ones_a_whole_prefix_finds() {
    let mut found = 0;
    for seed in 0..400 {
        let (jacobian, groups) = sketch_like(seed);
        let rows = Rows(jacobian.nrows(), jacobian.ncols());
        let old = redundant_groups_by_whole_prefix(&jacobian, &groups);
        assert_eq!(
            redundant_groups(&rows, &jacobian, &groups, 1e-11),
            old,
            "seed {seed}"
        );
        found += old.len();
    }
    // The corpus has redundancy to find, or it proves nothing.
    assert!(found > 100, "{found}");
}

#[test]
fn rows_with_no_entry_count_toward_the_cutoff_and_add_no_rank() {
    let mut jacobian = DMatrix::zeros(4, 3);
    jacobian[(0, 0)] = 1.0;
    jacobian[(2, 2)] = 3.0;
    let groups = vec![0, 1, 2, 2];
    let rows = Rows(4, 3);
    assert_eq!(
        redundant_groups(&rows, &jacobian, &groups, 1e-11),
        redundant_groups_by_whole_prefix(&jacobian, &groups)
    );
    assert_eq!(rank_only(&jacobian, 1e-11), 2);
    assert_eq!(rank_only(&DMatrix::zeros(3, 2), 1e-11), 0);
    assert_eq!(rank_only(&DMatrix::zeros(0, 2), 1e-11), 0);
}
