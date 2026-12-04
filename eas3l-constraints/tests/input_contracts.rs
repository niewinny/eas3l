//! What the core refuses, and that refusals happen before anything is evaluated.
mod support;

use eas3l_constraints::nalgebra::{DMatrix, DVector};
use eas3l_constraints::{
    rank_solve, solve, Candidate, CapacityError, EquationSystem, LinearDataError, Linearization,
    NonFiniteData, NumericStatus, OptionsError, ShapeError, SolveBudget, SolveError, SolveOptions,
    SystemLayout, TargetError, Targets,
};
use std::cell::Cell;
use support::{assert_close, row, vector, Affine, TOLERANCE};

fn budgeted(max_variables: usize, max_rows: usize) -> SolveOptions {
    SolveOptions {
        budget: Some(SolveBudget {
            max_variables,
            max_rows,
        }),
        ..SolveOptions::default()
    }
}
fn sum_system() -> Affine {
    Affine::new(
        3,
        vec![
            row(&[1.0, 1.0, 0.0], 10.0, "sum"),
            row(&[0.0, 0.0, 1.0], 2.0, "z"),
        ],
    )
}
fn start() -> DVector<f64> {
    vector(&[4.0, 6.0, 2.0])
}

#[test]
fn an_insufficient_budget_refuses_before_any_callback() {
    for (options, expected) in [
        (
            budgeted(2, 2),
            CapacityError::Variables {
                requested: 3,
                limit: 2,
            },
        ),
        (
            budgeted(3, 1),
            CapacityError::Rows {
                requested: 2,
                limit: 1,
            },
        ),
        (
            budgeted(0, 0),
            CapacityError::Variables {
                requested: 3,
                limit: 0,
            },
        ),
    ] {
        let system = sum_system();
        let error = solve(&system, &start(), &Targets::none(), &options).unwrap_err();
        assert_eq!(error, SolveError::Capacity(expected));
        assert_eq!(system.callbacks(), 0);
    }
}

#[test]
fn a_budget_exactly_at_the_layout_admits_it() {
    let system = sum_system();
    let outcome = solve(&system, &start(), &Targets::none(), &budgeted(3, 2)).unwrap();
    assert_eq!(outcome.status, NumericStatus::Underconstrained);
    assert!(system.callbacks() > 0);
}

#[test]
fn a_missing_budget_still_refuses_what_cannot_be_addressed() {
    /// Declares a layout no machine could hold. Any evaluation is a test failure.
    struct Huge(SystemLayout);
    impl EquationSystem for Huge {
        type Group = ();
        type Violation = ();
        type Error = ();
        fn layout(&self) -> SystemLayout {
            self.0
        }
        fn linearize(&self, _x: &DVector<f64>) -> Result<Linearization<()>, ()> {
            panic!("a refused layout must not be evaluated");
        }
        fn trial_check(&self, _x: &DVector<f64>) -> Result<Option<()>, ()> {
            panic!("a refused layout must not be guarded");
        }
    }
    for layout in [
        SystemLayout {
            variables: usize::MAX,
            rows: 0,
        },
        SystemLayout {
            variables: 1 << 32,
            rows: 1 << 32,
        },
        SystemLayout {
            variables: 1 << 31,
            rows: 0,
        },
    ] {
        assert_eq!(layout.dense_scalars(), None, "{layout:?}");
        let error = solve(
            &Huge(layout),
            &vector(&[]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap_err();
        assert_eq!(
            error,
            SolveError::Capacity(CapacityError::DenseOverflow {
                variables: layout.variables,
                rows: layout.rows,
            })
        );
    }
}

#[test]
fn dense_sizes_are_priced_with_checked_arithmetic() {
    let layout = SystemLayout {
        variables: 4096,
        rows: 8192,
    };
    assert_eq!(
        layout.dense_scalars(),
        Some(8192 * 4096 + 4096 * 4096 + 8192)
    );
    assert_eq!(
        SystemLayout {
            variables: 0,
            rows: 0
        }
        .dense_scalars(),
        Some(0)
    );
    // The last residual-only size one allocation can hold, then the next.
    let last = isize::MAX as usize / 8;
    assert_eq!(
        SystemLayout {
            variables: 0,
            rows: last
        }
        .dense_scalars(),
        Some(last)
    );
    assert_eq!(
        SystemLayout {
            variables: 0,
            rows: last + 1
        }
        .dense_scalars(),
        None
    );
}

#[test]
fn capacity_errors_read_as_numbers_a_person_can_act_on() {
    let error = CapacityError::Variables {
        requested: 4097,
        limit: 4096,
    };
    assert_eq!(error.to_string(), "4097 variables exceed the limit of 4096");
    let error = CapacityError::Rows {
        requested: 8193,
        limit: 8192,
    };
    assert_eq!(error.to_string(), "8193 rows exceed the limit of 8192");
}

#[test]
fn wrong_initial_length_refuses_before_any_callback() {
    let system = sum_system();
    let error = solve(
        &system,
        &vector(&[4.0, 6.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        SolveError::Shape(ShapeError::Initial {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(system.callbacks(), 0);
}

#[test]
fn invalid_options_refuse_before_any_callback() {
    for (options, expected) in [
        (
            SolveOptions {
                rank_tolerance: 0.0,
                ..SolveOptions::default()
            },
            OptionsError::RankTolerance(0.0),
        ),
        (
            SolveOptions {
                rank_tolerance: 1.0,
                ..SolveOptions::default()
            },
            OptionsError::RankTolerance(1.0),
        ),
        (
            SolveOptions {
                rank_tolerance: f64::INFINITY,
                ..SolveOptions::default()
            },
            OptionsError::RankTolerance(f64::INFINITY),
        ),
        (
            SolveOptions {
                max_iterations: 0,
                ..SolveOptions::default()
            },
            OptionsError::IterationLimit,
        ),
        (
            SolveOptions {
                target_iterations: 0,
                ..SolveOptions::default()
            },
            OptionsError::IterationLimit,
        ),
    ] {
        let system = sum_system();
        let error = solve(&system, &start(), &Targets::none(), &options).unwrap_err();
        assert_eq!(error, SolveError::Options(expected));
        assert_eq!(system.callbacks(), 0);
    }
}

#[test]
fn malformed_targets_refuse_before_any_callback() {
    let cases = [
        (
            Targets::new(1.0, TOLERANCE).with_group(&[(3, 1.0)]),
            TargetError::IndexOutOfRange {
                index: 3,
                variables: 3,
            },
        ),
        (
            Targets::new(1.0, TOLERANCE).with_group(&[(1, f64::NAN)]),
            TargetError::NotANumber { index: 1 },
        ),
        (
            Targets::new(1.0, TOLERANCE)
                .with_group(&[(0, 1.0)])
                .with_group(&[]),
            TargetError::EmptyGroup { group: 1 },
        ),
        (
            Targets::new(0.0, TOLERANCE).with_group(&[(0, 1.0)]),
            TargetError::MetricScale(0.0),
        ),
        (
            Targets::new(1.0, -1.0).with_group(&[(0, 1.0)]),
            TargetError::Tolerance(-1.0),
        ),
    ];
    for (targets, expected) in cases {
        let system = sum_system();
        let error = solve(&system, &start(), &targets, &SolveOptions::default()).unwrap_err();
        assert_eq!(error, SolveError::Targets(expected));
        assert_eq!(system.callbacks(), 0);
    }
}

#[test]
fn an_infinite_target_stays_unreachable_and_is_never_counted_as_met() {
    let targets = Targets::new(1.0, TOLERANCE).with_group(&[(0, f64::INFINITY)]);
    let soft = solve(&sum_system(), &start(), &targets, &SolveOptions::default()).unwrap();
    assert_eq!(soft.status, NumericStatus::Underconstrained);
    assert!(soft.target_limited);
    assert_eq!(soft.target_error, f64::INFINITY);
    assert_close(soft.candidate.admitted().unwrap(), &[4.0, 6.0, 2.0], 0.0);

    let exact = solve(
        &sum_system(),
        &start(),
        &targets,
        &SolveOptions {
            exact_targets: true,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(exact.status, NumericStatus::BlockedByTargets);
    assert!(exact.candidate.admitted().is_none());
}

/// A system that breaks its own contract in one chosen way.
#[derive(Clone, Copy)]
enum Fault {
    ShortResidual,
    NarrowJacobian,
    ShortJacobian,
    MissingGroup,
    NanResidual,
    InfiniteResidual,
    NanJacobian,
    InfiniteJacobian,
    FailingLinearize,
    FailingTrial,
    FailingFinal,
}
struct Faulty {
    fault: Fault,
    linearizations: Cell<usize>,
}
impl Faulty {
    fn new(fault: Fault) -> Self {
        Self {
            fault,
            linearizations: Cell::new(0),
        }
    }
}
impl EquationSystem for Faulty {
    type Group = u8;
    type Violation = ();
    type Error = &'static str;
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: 2,
            rows: 1,
        }
    }
    fn linearize(&self, _x: &DVector<f64>) -> Result<Linearization<u8>, &'static str> {
        self.linearizations.set(self.linearizations.get() + 1);
        let mut residual = vector(&[0.0]);
        let mut jacobian = DMatrix::from_row_slice(1, 2, &[1.0, 0.0]);
        let mut groups = vec![0];
        match self.fault {
            Fault::ShortResidual => residual = vector(&[]),
            Fault::NarrowJacobian => jacobian = DMatrix::zeros(1, 1),
            Fault::ShortJacobian => jacobian = DMatrix::zeros(0, 2),
            Fault::MissingGroup => groups.clear(),
            Fault::NanResidual => residual[0] = f64::NAN,
            Fault::InfiniteResidual => residual[0] = f64::INFINITY,
            Fault::NanJacobian => jacobian[(0, 1)] = f64::NAN,
            Fault::InfiniteJacobian => jacobian[(0, 1)] = f64::NEG_INFINITY,
            Fault::FailingLinearize => return Err("linearize failed"),
            Fault::FailingTrial | Fault::FailingFinal => {}
        }
        Ok(Linearization {
            residual,
            jacobian,
            groups,
        })
    }
    fn trial_check(&self, _x: &DVector<f64>) -> Result<Option<()>, &'static str> {
        match self.fault {
            Fault::FailingTrial => Err("trial failed"),
            _ => Ok(None),
        }
    }
    fn final_check(&self, _x: &DVector<f64>) -> Result<Option<()>, &'static str> {
        match self.fault {
            Fault::FailingFinal => Err("final failed"),
            _ => Ok(None),
        }
    }
}

#[test]
fn callback_data_that_breaks_its_layout_or_is_nonfinite_ends_the_solve() {
    let shape_cases = [
        (
            Fault::ShortResidual,
            ShapeError::Residual {
                expected: 1,
                actual: 0,
            },
        ),
        (
            Fault::NarrowJacobian,
            ShapeError::Jacobian {
                expected: (1, 2),
                actual: (1, 1),
            },
        ),
        (
            Fault::ShortJacobian,
            ShapeError::Jacobian {
                expected: (1, 2),
                actual: (0, 2),
            },
        ),
        (
            Fault::MissingGroup,
            ShapeError::Groups {
                expected: 1,
                actual: 0,
            },
        ),
    ];
    for (fault, expected) in shape_cases {
        let error = solve(
            &Faulty::new(fault),
            &vector(&[0.0, 0.0]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error, SolveError::Shape(expected));
    }
    let finite_cases = [
        (Fault::NanResidual, NonFiniteData::Residual),
        (Fault::InfiniteResidual, NonFiniteData::Residual),
        (Fault::NanJacobian, NonFiniteData::Jacobian),
        (Fault::InfiniteJacobian, NonFiniteData::Jacobian),
    ];
    for (fault, expected) in finite_cases {
        let system = Faulty::new(fault);
        let error = solve(
            &system,
            &vector(&[0.0, 0.0]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error, SolveError::NonFinite(expected));
        // The first evaluation already refuses; nothing is decomposed afterward.
        assert_eq!(system.linearizations.get(), 1);
    }
}

#[test]
fn callback_failures_pass_through_unchanged() {
    for (fault, message) in [
        (Fault::FailingLinearize, "linearize failed"),
        (Fault::FailingTrial, "trial failed"),
        (Fault::FailingFinal, "final failed"),
    ] {
        let error = solve(
            &Faulty::new(fault),
            &vector(&[0.0, 0.0]),
            &Targets::none(),
            &SolveOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error, SolveError::System(message));
    }
}

#[test]
fn a_nonfinite_start_is_never_admitted() {
    // Its row sees the bad value, so its evaluation refuses outright.
    let error = solve(
        &sum_system(),
        &vector(&[f64::NAN, 6.0, 2.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error, SolveError::NonFinite(NonFiniteData::Residual));

    // No row sees it: the row is met, yet the candidate must still be refused.
    let system = Affine::new(2, vec![row(&[1.0, 0.0], 1.0, "x")]);
    let outcome = solve(
        &system,
        &vector(&[1.0, f64::INFINITY]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert!(!outcome.status.admitted());
    assert!(outcome.candidate.admitted().is_none());

    // Nor does having no row at all admit it.
    let outcome = solve(
        &Affine::new(1, vec![]),
        &vector(&[f64::NAN]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert!(!outcome.status.admitted());
    assert!(outcome.candidate.admitted().is_none());
}

#[test]
fn a_trial_that_leaves_the_finite_numbers_is_refused_without_a_guard() {
    // The correction overflows, so every trial of the line search is nonfinite. With
    // no guard to catch them the core still refuses to evaluate or accept any.
    let system = Affine::new(2, vec![row(&[1e-300, 0.0], 1e300, "huge")]);
    let outcome = solve(
        &system,
        &vector(&[1.0, 0.0]),
        &Targets::none(),
        &SolveOptions::default(),
    )
    .unwrap();
    assert_eq!(outcome.status, NumericStatus::Inconsistent);
    assert_eq!(
        outcome.candidate,
        Candidate::Diagnostic(vector(&[1.0, 0.0]))
    );
    // The start, then the final diagnostic evaluation at the unchanged candidate.
    assert_eq!(system.linearizations.get(), 2);
    assert_eq!(system.trial_checks.get(), 1 + 24);
}

#[test]
fn the_public_rank_solve_refuses_what_it_cannot_decompose() {
    let finite = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
    let bad = DMatrix::from_row_slice(1, 2, &[1.0, f64::NAN]);
    assert_eq!(
        rank_solve(&bad, None, 1e-11),
        Err(LinearDataError::NonFiniteMatrix)
    );
    assert_eq!(
        rank_solve(&finite, Some(&vector(&[1.0, 2.0])), 1e-11),
        Err(LinearDataError::RightSideLength {
            expected: 1,
            actual: 2,
        })
    );
    assert_eq!(
        rank_solve(&finite, Some(&vector(&[f64::INFINITY])), 1e-11),
        Err(LinearDataError::NonFiniteRightSide)
    );
    assert_eq!(
        rank_solve(&finite, None, -1.0),
        Err(LinearDataError::Tolerance(-1.0))
    );
    let empty = rank_solve(&DMatrix::zeros(0, 2), None, 1e-11).unwrap();
    assert_eq!(empty.rank, 0);
    assert_eq!(empty.projection, DMatrix::identity(2, 2));
}
