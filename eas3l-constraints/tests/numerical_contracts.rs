//! The preserved numerical path: rank cutoffs, thresholds, iteration and search order.
mod support;

use eas3l_constraints::nalgebra::{DMatrix, DVector};
use eas3l_constraints::{
    rank_solve, solve, Candidate, EquationSystem, HardFailure, Linearization, NumericStatus,
    SolveOptions, SystemLayout, Targets, ADMISSION_RESIDUAL, RESTORATION_RESIDUAL,
};
use std::cell::{Cell, RefCell};
use support::{assert_close, intrinsic, row, vector, Affine, Token, TOLERANCE};

const RANK_TOLERANCE: f64 = 1e-11;

#[test]
fn the_rank_cutoff_scales_with_the_largest_singular_value_and_the_dimensions() {
    for (rows, scale) in [(2, 1.0), (2, 1e6), (5, 1.0), (5, 1e-6)] {
        // The largest singular value is `scale`; the cutoff also grows with `rows`.
        let cutoff = RANK_TOLERANCE * rows as f64 * scale;
        for (small, expected_rank) in [(cutoff * 1.001, 2), (cutoff * 0.999, 1)] {
            let j = DMatrix::from_fn(rows, 2, |i, k| match (i, k) {
                (0, 0) => scale,
                (1, 1) => small,
                _ => 0.0,
            });
            let solved = rank_solve(&j, None, RANK_TOLERANCE).unwrap();
            assert_eq!(solved.rank, expected_rank, "rows={rows} scale={scale}");
        }
    }
}

#[test]
fn a_cut_singular_value_leaves_the_minimum_norm_solution_and_stays_in_the_projector() {
    let small = RANK_TOLERANCE * 2.0 * 0.5;
    let j = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, small]);
    let solved = rank_solve(&j, Some(&vector(&[3.0, 1.0])), RANK_TOLERANCE).unwrap();
    assert_eq!(solved.rank, 1);
    assert_close(&solved.solution, &[3.0, 0.0], 1e-12);
    assert!(solved.projection[(0, 0)].abs() < 1e-12);
    assert!((solved.projection[(1, 1)] - 1.0).abs() < 1e-12);
}

#[test]
fn the_projector_is_the_orthogonal_nullspace_of_the_rows() {
    let j = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
    let solved = rank_solve(&j, Some(&vector(&[10.0])), RANK_TOLERANCE).unwrap();
    assert_eq!(solved.rank, 1);
    assert_close(&solved.solution, &[5.0, 5.0], 1e-12);
    for (index, expected) in [((0, 0), 0.5), ((0, 1), -0.5), ((1, 0), -0.5), ((1, 1), 0.5)] {
        assert!((solved.projection[index] - expected).abs() < 1e-12);
    }
}

#[test]
fn a_solve_reports_rank_from_the_same_cutoff() {
    let rank_with = |small: f64| {
        let system = Affine::new(
            2,
            vec![
                row(&[1.0, 0.0], 0.0, "large"),
                row(&[0.0, small], 0.0, "small"),
            ],
        );
        let outcome = solve(
            &system,
            &vector(&[0.0, 0.0]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap();
        (outcome.rank, outcome.remaining_dof, outcome.status)
    };
    let cutoff = RANK_TOLERANCE * 2.0;
    assert_eq!(
        rank_with(cutoff * 1.001),
        (2, 0, NumericStatus::FullyConstrained)
    );
    // The neighbour below the cutoff adds no rank, so its group is redundant.
    assert_eq!(rank_with(cutoff * 0.999), (1, 1, NumericStatus::Redundant));
}

#[test]
fn zero_rows_leave_every_variable_free() {
    let system = Affine::new(3, vec![]);
    let initial = vector(&[1.5, -2.5, 3.5]);
    let outcome = solve(
        &system,
        &initial,
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert_eq!(outcome.rank, 0);
    assert_eq!(outcome.remaining_dof, 3);
    assert_eq!(outcome.iterations, 0);
    assert_eq!(outcome.max_residual, 0.0);
    assert_eq!(outcome.candidate.admitted(), Some(&initial));
}

#[test]
fn zero_variables_are_fully_constrained_or_refused_by_their_constant_rows() {
    let empty = solve(
        &Affine::new(0, vec![]),
        &vector(&[]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(empty.status, NumericStatus::FullyConstrained);
    assert_eq!(empty.remaining_dof, 0);
    assert!(empty.candidate.admitted().is_some());

    // A constant row within tolerance adds no rank to nothing.
    let met = solve(
        &Affine::new(0, vec![row(&[], 0.0, "constant")]),
        &vector(&[]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(met.status, NumericStatus::Redundant);
    assert_eq!(met.redundant_groups, vec![Token::Explicit("constant")]);

    let refused = solve(
        &Affine::new(0, vec![row(&[], 1.0, "constant")]),
        &vector(&[]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(refused.status, NumericStatus::Inconsistent);
    assert_eq!(
        refused.conflicting_groups,
        vec![Token::Explicit("constant")]
    );
    assert!(refused.candidate.admitted().is_none());
}

/// One scalar whose residual follows a script, then repeats its last entry.
struct Scripted {
    residuals: Vec<f64>,
    gradient: f64,
    calls: Cell<usize>,
}
impl EquationSystem for Scripted {
    type Group = &'static str;
    type Violation = ();
    type Error = ();
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: 1,
            rows: 1,
        }
    }
    fn linearize(&self, _x: &DVector<f64>) -> Result<Linearization<&'static str>, ()> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        let value = self.residuals[call.min(self.residuals.len() - 1)];
        Ok(Linearization {
            residual: vector(&[value]),
            jacobian: DMatrix::from_element(1, 1, self.gradient),
            groups: vec!["row"],
        })
    }
}

#[test]
fn restoration_and_final_admission_keep_their_separate_thresholds() {
    assert_eq!(RESTORATION_RESIDUAL, 0.25);
    assert_eq!(ADMISSION_RESIDUAL, 1.0);
    let run = |residuals: &[f64], gradient: f64| {
        let system = Scripted {
            residuals: residuals.to_vec(),
            gradient,
            calls: Cell::new(0),
        };
        let outcome = solve(
            &system,
            &vector(&[0.0]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap();
        (
            outcome.status,
            outcome.hard_failure,
            outcome.conflicting_groups,
        )
    };

    // Restoration accepts its own threshold exactly; final admission accepts one.
    assert_eq!(
        run(&[RESTORATION_RESIDUAL, ADMISSION_RESIDUAL], 1.0),
        (NumericStatus::FullyConstrained, None, vec![])
    );
    // Just past the final threshold the same feasible path is refused and named.
    assert_eq!(
        run(&[RESTORATION_RESIDUAL, 1.0 + 1e-12], 1.0),
        (
            NumericStatus::Inconsistent,
            Some(HardFailure::Inconsistent),
            vec!["row"]
        )
    );
    // A residual within final tolerance that restoration cannot reach is refused:
    // the row has no gradient to follow, and nothing beyond tolerance conflicts.
    assert_eq!(
        run(&[RESTORATION_RESIDUAL * 2.0], 0.0),
        (
            NumericStatus::NoConvergence,
            Some(HardFailure::NoConvergence),
            vec![]
        )
    );
}

#[test]
fn a_long_correction_is_capped_by_the_length_of_the_candidate() {
    // Each step is at most max(4|x|, 1): x runs 1, 5, 25, 125, 625, then the rest.
    let system = Affine::new(1, vec![row(&[1.0], 1000.0, "far")]);
    let outcome = solve(
        &system,
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.iterations, 6);
    assert_close(outcome.candidate.admitted().unwrap(), &[1000.0], 1e-9);

    // One iteration fewer than the capped path needs refuses.
    let short = solve(
        &Affine::new(1, vec![row(&[1.0], 1000.0, "far")]),
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions {
            max_iterations: 5,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(short.status, NumericStatus::Inconsistent);
    assert_eq!(short.iterations, 5);
    assert!(short.candidate.admitted().is_none());
}

#[test]
fn a_capped_step_too_short_to_make_the_required_progress_is_refused() {
    // A step of length one toward a million lowers the squared residual by 2e-6 of
    // itself, below the 1e-5 the line search requires, at every halving.
    let system = Affine::new(1, vec![row(&[1.0], 1e6, "very far")]);
    let outcome = solve(
        &system,
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Inconsistent);
    assert_eq!(outcome.iterations, 0);
    assert_eq!(outcome.candidate, Candidate::Diagnostic(vector(&[0.0])));
    assert_eq!(system.linearizations.get(), 1 + 24 + 1);
}

#[test]
fn target_iterations_count_each_restored_trial() {
    // Free scalar: one target step lands exactly; one trial with no restoration.
    let system = Affine::new(1, vec![]);
    let outcome = solve(
        &system,
        &vector(&[1.0]),
        &Targets::new(1.0, TOLERANCE).with_group(&[(0, 2.0)]),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.iterations, 1);
    assert_close(outcome.candidate.admitted().unwrap(), &[2.0], 0.0);

    // Target steps share the length cap: from zero the first step is only one long.
    let outcome = solve(
        &Affine::new(1, vec![]),
        &vector(&[0.0]),
        &Targets::new(1.0, TOLERANCE).with_group(&[(0, 2.0)]),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.iterations, 2);
    assert_close(outcome.candidate.admitted().unwrap(), &[2.0], 0.0);

    // The capped path stops at the iteration limit: 0 to 1 to 5.
    let outcome = solve(
        &Affine::new(1, vec![]),
        &vector(&[0.0]),
        &Targets::new(1.0, TOLERANCE).with_group(&[(0, 1e6)]),
        &SolveOptions {
            target_iterations: 2,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(outcome.iterations, 2);
    assert_close(outcome.candidate.admitted().unwrap(), &[5.0], 0.0);
    assert!(outcome.target_limited);
}

/// Records guard and linearization calls in order for `x = 0`, refusing below two.
struct Recorded {
    calls: RefCell<Vec<(&'static str, f64)>>,
}
impl EquationSystem for Recorded {
    type Group = &'static str;
    type Violation = f64;
    type Error = ();
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: 1,
            rows: 1,
        }
    }
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<&'static str>, ()> {
        self.calls.borrow_mut().push(("linearize", x[0]));
        Ok(Linearization {
            residual: x.clone(),
            jacobian: DMatrix::identity(1, 1),
            groups: vec!["row"],
        })
    }
    fn trial_check(&self, x: &DVector<f64>) -> Result<Option<f64>, ()> {
        self.calls.borrow_mut().push(("guard", x[0]));
        Ok((x[0] < 2.0).then_some(x[0]))
    }
    fn final_check(&self, x: &DVector<f64>) -> Result<Option<f64>, ()> {
        self.calls.borrow_mut().push(("final", x[0]));
        Ok(None)
    }
}

#[test]
fn the_line_search_halves_from_a_full_step_and_guards_before_linearizing() {
    let system = Recorded {
        calls: RefCell::new(vec![]),
    };
    let outcome = solve(
        &system,
        &vector(&[8.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    let calls = system.calls.into_inner();

    // From 8 the full step to 0 is refused and half of it reaches 4; 2 follows.
    assert_eq!(
        calls[..9],
        [
            ("guard", 8.0),
            ("linearize", 8.0),
            ("guard", 0.0),
            ("guard", 4.0),
            ("linearize", 4.0),
            ("guard", 4.0),
            ("linearize", 4.0),
            ("guard", 0.0),
            ("guard", 2.0),
        ]
    );
    // At 2 every halving is below the guard: 24 refusals, in shrinking steps.
    let tail: Vec<f64> = calls
        .iter()
        .skip_while(|call| *call != &("linearize", 2.0))
        .skip(3)
        .take_while(|call| call.0 == "guard")
        .map(|call| call.1)
        .collect();
    assert_eq!(tail.len(), 24);
    for (halving, x) in tail.iter().enumerate() {
        assert_eq!(*x, 2.0 - 2.0 * 0.5_f64.powi(halving as i32));
    }
    // A candidate that failed restoration is never offered to the final check.
    assert!(!calls.iter().any(|call| call.0 == "final"));

    assert_eq!(outcome.status, NumericStatus::GuardViolation);
    assert_eq!(outcome.iterations, 2);
    assert_eq!(outcome.violation, Some(2.0 - 2.0 * 0.5_f64.powi(23)));
    assert_eq!(outcome.hard_failure, Some(HardFailure::Inconsistent));
    assert_eq!(outcome.candidate, Candidate::Diagnostic(vector(&[2.0])));
}

#[test]
fn trial_and_final_guards_stay_distinct() {
    // A domain limit checked only at admission must not steer restoration.
    let mut outside = Affine::new(1, vec![row(&[1.0], 3.0, "at three")]);
    outside.final_guard = Some(|x| (x[0] > 2.0).then_some("outside its domain"));
    let outcome = solve(
        &outside,
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::GuardViolation);
    assert_eq!(outcome.violation, Some("outside its domain"));
    assert_eq!(outcome.hard_failure, None);
    assert_eq!(outside.final_checks.get(), 1);
    // Restoration still finished the row; only admission refused the result.
    assert!(outcome.max_residual <= 1.0);
    assert!(matches!(outcome.candidate, Candidate::Diagnostic(_)));

    let mut branch = Affine::new(1, vec![row(&[1.0], 3.0, "at three")]);
    branch.trial_guard = Some(|x| (x[0] > 2.0).then_some("left its branch"));
    let outcome = solve(
        &branch,
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::GuardViolation);
    assert_eq!(outcome.violation, Some("left its branch"));
    assert_eq!(outcome.hard_failure, Some(HardFailure::Inconsistent));
    assert_eq!(branch.final_checks.get(), 0);
    assert!(outcome.candidate.admitted().is_none());
}

#[test]
fn a_guard_limits_a_target_without_breaking_the_hard_rows() {
    let mut system = Affine::new(2, vec![row(&[1.0, 1.0], 10.0, "sum")]);
    system.trial_guard = Some(|x| (x[0] > 6.0).then_some("past six"));
    let outcome = solve(
        &system,
        &vector(&[5.0, 5.0]),
        &Targets::new(1.0, TOLERANCE).with_group(&[(0, 8.0)]),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert!(outcome.target_limited);
    assert_eq!(outcome.violation, None);
    let x = outcome.candidate.admitted().unwrap();
    assert!(x[0] <= 6.0 && x[0] > 5.0, "{x}");
    assert!((x[0] + x[1] - 10.0).abs() <= TOLERANCE);
}

#[test]
fn group_tokens_are_compared_only_and_intrinsic_groups_are_never_reported() {
    // An intrinsic row adds rank, and a later copy of it is the caller's redundancy.
    let outcome = solve(
        &Affine::new(
            2,
            vec![
                intrinsic(&[1.0, 1.0], 10.0, "sum"),
                row(&[1.0, 1.0], 10.0, "sum"),
            ],
        ),
        &vector(&[5.0, 5.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Redundant);
    assert_eq!(outcome.redundant_groups, vec![Token::Explicit("sum")]);

    // In the other order the same pair is rank-deficient and reports nothing.
    let outcome = solve(
        &Affine::new(
            2,
            vec![
                row(&[1.0, 1.0], 10.0, "sum"),
                intrinsic(&[1.0, 1.0], 10.0, "sum"),
            ],
        ),
        &vector(&[5.0, 5.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert!(outcome.redundant_groups.is_empty());
    assert_eq!(outcome.rank, 1);
}

#[test]
fn rows_of_one_group_count_together_even_when_they_are_not_adjacent() {
    let outcome = solve(
        &Affine::new(
            3,
            vec![
                row(&[1.0, 0.0, 0.0], 1.0, "pair"),
                row(&[0.0, 1.0, 0.0], 2.0, "single"),
                row(&[0.0, 0.0, 1.0], 3.0, "pair"),
                row(&[1.0, 0.0, 1.0], 4.0, "sum"),
            ],
        ),
        &vector(&[1.0, 2.0, 3.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    // "pair" brings rank 2 at once, "single" rank 3, "sum" nothing more.
    assert_eq!(outcome.rank, 3);
    assert_eq!(outcome.redundant_groups, vec![Token::Explicit("sum")]);
}

#[test]
fn conflicts_are_each_group_once_in_first_row_order() {
    let outcome = solve(
        &Affine::new(
            2,
            vec![
                // The least-squares x is 3, so only the last row is met.
                row(&[1.0, 0.0], 1.0, "b"),
                row(&[1.0, 0.0], 2.0, "a"),
                row(&[1.0, 0.0], 6.0, "b"),
                row(&[0.0, 1.0], 0.0, "met"),
            ],
        ),
        &vector(&[0.0, 0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Inconsistent);
    assert_eq!(
        outcome.conflicting_groups,
        vec![Token::Explicit("b"), Token::Explicit("a")]
    );
}
