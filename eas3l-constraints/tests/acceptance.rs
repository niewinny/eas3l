//! The independent acceptance example: scalar parameters and plain linear equations.
//!
//! Three parameters `(x, y, z)` with `x + y = 10` and `z = 2`, each row scaled by its
//! own tolerance. No sketch, saved model or field exists anywhere in this test.
mod support;

use eas3l_constraints::{solve, Candidate, HardFailure, NumericStatus, SolveOptions, Targets};
use support::{assert_close, row, vector, Affine, Token, TOLERANCE};

fn hard_rows() -> Vec<support::Row> {
    vec![
        row(&[1.0, 1.0, 0.0], 10.0, "sum"),
        row(&[0.0, 0.0, 1.0], 2.0, "z"),
    ]
}

#[test]
fn a_scalar_target_moves_inside_the_hard_nullspace() {
    let system = Affine::new(3, hard_rows());
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(0, 7.0)]);
    let outcome = solve(
        &system,
        &vector(&[4.0, 6.0, 2.0]),
        &targets,
        &SolveOptions::default(),
    )
    .unwrap();

    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert_eq!(outcome.rank, 2);
    assert_eq!(outcome.remaining_dof, 1);
    assert!(!outcome.target_limited);
    assert!(outcome.redundant_groups.is_empty());
    assert!(outcome.conflicting_groups.is_empty());
    let x = outcome.candidate.admitted().expect("admitted");
    assert_close(x, &[7.0, 3.0, 2.0], 1e-9);
    // Every hard residual is admitted, recomputed here rather than taken from the core.
    assert!((x[0] + x[1] - 10.0).abs() <= TOLERANCE);
    assert!((x[2] - 2.0).abs() <= TOLERANCE);
    assert!(outcome.max_residual <= 1.0);
    assert!(outcome.target_error <= TOLERANCE);
}

#[test]
fn an_equivalent_second_sum_is_redundant_without_reducing_freedom() {
    let mut rows = hard_rows();
    rows.push(row(&[2.0, 2.0, 0.0], 20.0, "sum twice"));
    let system = Affine::new(3, rows);
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(0, 7.0)]);
    let outcome = solve(
        &system,
        &vector(&[4.0, 6.0, 2.0]),
        &targets,
        &SolveOptions::default(),
    )
    .unwrap();

    assert_eq!(outcome.status, NumericStatus::Redundant);
    assert_eq!(outcome.rank, 2);
    assert_eq!(outcome.remaining_dof, 1);
    assert_eq!(outcome.redundant_groups, vec![Token::Explicit("sum twice")]);
    assert_close(
        outcome.candidate.admitted().unwrap(),
        &[7.0, 3.0, 2.0],
        1e-9,
    );
}

#[test]
fn an_inconsistent_sum_refuses_and_admits_no_partial_result() {
    let mut rows = hard_rows();
    rows.push(row(&[1.0, 1.0, 0.0], 11.0, "other sum"));
    let system = Affine::new(3, rows);
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(0, 7.0)]);
    let outcome = solve(
        &system,
        &vector(&[4.0, 6.0, 2.0]),
        &targets,
        &SolveOptions::default(),
    )
    .unwrap();

    assert_eq!(outcome.status, NumericStatus::Inconsistent);
    assert!(!outcome.status.admitted());
    assert_eq!(outcome.hard_failure, Some(HardFailure::Inconsistent));
    assert!(matches!(outcome.candidate, Candidate::Diagnostic(_)));
    assert!(outcome.candidate.admitted().is_none());
    assert_eq!(
        outcome.conflicting_groups,
        vec![Token::Explicit("sum"), Token::Explicit("other sum")]
    );
    assert!(outcome.max_residual > 1.0);
    // Rank stays a local statement about the rows, not a repair of them.
    assert_eq!(outcome.rank, 2);
    assert!(outcome.redundant_groups.is_empty());
}

#[test]
fn without_the_affine_hint_the_same_failure_is_only_unconverged() {
    let mut rows = hard_rows();
    rows.push(row(&[1.0, 1.0, 0.0], 11.0, "other sum"));
    let system = Affine::new(3, rows).not_declared_affine();
    let outcome = solve(
        &system,
        &vector(&[4.0, 6.0, 2.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::NoConvergence);
    assert_eq!(outcome.hard_failure, Some(HardFailure::NoConvergence));
    assert!(outcome.candidate.admitted().is_none());
}

#[test]
fn a_full_rank_failure_is_inconsistent_with_or_without_the_hint() {
    let system = Affine::new(1, vec![row(&[1.0], 1.0, "one"), row(&[1.0], 2.0, "two")])
        .not_declared_affine();
    let outcome = solve(
        &system,
        &vector(&[0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Inconsistent);
    assert_eq!(outcome.rank, 1);
    assert_eq!(outcome.remaining_dof, 0);
}

#[test]
fn an_unreachable_target_is_limited_softly_and_refused_when_exact() {
    let exact = SolveOptions {
        exact_targets: true,
        ..SolveOptions::default()
    };
    // z is fixed at 2, so a target of 5 cannot be met.
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(2, 5.0)]);
    let initial = vector(&[4.0, 6.0, 2.0]);

    let soft = solve(
        &Affine::new(3, hard_rows()),
        &initial,
        &targets,
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(soft.status, NumericStatus::Underconstrained);
    assert!(soft.target_limited);
    assert!((soft.target_error - 3.0).abs() < 1e-6);
    // The hard rows stay met: the target never relaxes them.
    assert_close(soft.candidate.admitted().unwrap(), &[4.0, 6.0, 2.0], 1e-9);

    let blocked = solve(&Affine::new(3, hard_rows()), &initial, &targets, &exact).unwrap();
    assert_eq!(blocked.status, NumericStatus::BlockedByTargets);
    assert!(blocked.target_limited);
    assert!(matches!(blocked.candidate, Candidate::Diagnostic(_)));

    // A reachable target passes the same exact request.
    let reachable = Targets::new(1.0, TOLERANCE).with_group(&[(0, 7.0)]);
    let met = solve(&Affine::new(3, hard_rows()), &initial, &reachable, &exact).unwrap();
    assert_eq!(met.status, NumericStatus::Underconstrained);
    assert_close(met.candidate.admitted().unwrap(), &[7.0, 3.0, 2.0], 1e-9);
}

#[test]
fn grouped_targets_measure_the_largest_group_norm_in_caller_units() {
    let targets = Targets::new(10.0, 1e-6)
        .with_group(&[(0, 1.0)])
        .with_group(&[(1, 1.0), (2, 1.0)])
        .with_group(&[(3, 1.0), (4, 1.0), (5, 1.0)]);
    assert_eq!(targets.len(), 6);

    // One-dimensional group decides.
    let x = vector(&[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    assert_eq!(targets.error(&x), 20.0);

    // The two-member group is exactly `hypot`, as the sketch's point error is.
    let (a, b) = (0.1_f64, 0.3_f64);
    let x = vector(&[1.0, 1.0 + a, 1.0 - b, 1.0, 1.0, 1.0]);
    assert_eq!(
        targets.error(&x),
        ((1.0 + a) - 1.0).hypot((1.0 - b) - 1.0) * 10.0
    );

    // The three-member group is one norm, not the largest member.
    let x = vector(&[1.0, 1.0, 1.0, 3.0, 3.0, 2.0]);
    assert!((targets.error(&x) - 30.0).abs() < 1e-12);

    assert_eq!(Targets::none().error(&vector(&[9.0])), 0.0);
}

#[test]
fn grouped_targets_all_arrive_when_nothing_holds_them() {
    let system = Affine::new(6, vec![]);
    let targets = Targets::new(1.0, TOLERANCE)
        .with_group(&[(0, 1.0)])
        .with_group(&[(1, 2.0), (2, 3.0)])
        .with_group(&[(3, 4.0), (4, 5.0), (5, 6.0)]);
    let outcome = solve(
        &system,
        &vector(&[0.0; 6]),
        &targets,
        &SolveOptions {
            exact_targets: true,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert_eq!(outcome.remaining_dof, 6);
    assert!(outcome.target_error <= TOLERANCE);
    assert_close(
        outcome.candidate.admitted().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        1e-9,
    );
}

#[test]
fn a_grouped_point_settles_on_the_nearest_feasible_position() {
    // x + y = 10 with a two-member target at (8, 8): the nullspace leaves (9, 1) on
    // the way to its closest reachable point (5, 5), still three off along each axis.
    let system = Affine::new(2, vec![row(&[1.0, 1.0], 10.0, "sum")]);
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(0, 8.0), (1, 8.0)]);
    let outcome = solve(
        &system,
        &vector(&[9.0, 1.0]),
        &targets,
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert!(outcome.target_limited);
    assert_close(outcome.candidate.admitted().unwrap(), &[5.0, 5.0], 1e-6);
    assert!((outcome.target_error - 3.0_f64.hypot(3.0)).abs() < 1e-6);
}
