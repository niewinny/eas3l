//! A client of `eas3l-constraints` alone: three scalars, two linear equations.
//!
//! `x + y = 10` and `z = 2`, each row scaled by its tolerance, starting at
//! `(4, 6, 2)` and asking for `x = 7`. The answer is `(7, 3, 2)`, rank two, one local
//! degree of freedom. The isolated consumer probe builds this file as its own crate.
use eas3l_constraints::nalgebra::{DMatrix, DVector};
use eas3l_constraints::{
    solve, CapacityError, EquationSystem, Linearization, NumericStatus, SolveBudget, SolveError,
    SolveOptions, SystemLayout, Targets,
};

const TOLERANCE: f64 = 1e-7;

struct Sums {
    equations: Vec<([f64; 3], f64, &'static str)>,
}
impl EquationSystem for Sums {
    type Group = &'static str;
    type Violation = ();
    type Error = ();
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: 3,
            rows: self.equations.len(),
        }
    }
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<&'static str>, ()> {
        let rows = self.equations.len();
        Ok(Linearization {
            residual: DVector::from_fn(rows, |i, _| {
                let (a, value, _) = &self.equations[i];
                (a[0] * x[0] + a[1] * x[1] + a[2] * x[2] - value) / TOLERANCE
            }),
            jacobian: DMatrix::from_fn(rows, 3, |i, j| self.equations[i].0[j] / TOLERANCE),
            groups: self.equations.iter().map(|equation| equation.2).collect(),
        })
    }
    fn affine_hard_equations(&self) -> bool {
        true
    }
}

fn main() {
    let start = DVector::from_vec(vec![4.0, 6.0, 2.0]);
    let move_x = Targets::new(1.0, TOLERANCE).with_group(&[(0, 7.0)]);
    let sum = ([1.0, 1.0, 0.0], 10.0, "sum");
    let z = ([0.0, 0.0, 1.0], 2.0, "z");

    let system = Sums {
        equations: vec![sum, z],
    };
    let solved = solve(&system, &start, &move_x, &SolveOptions::default()).expect("a solve");
    assert_eq!(solved.status, NumericStatus::Underconstrained);
    assert_eq!((solved.rank, solved.remaining_dof), (2, 1));
    let x = solved.candidate.admitted().expect("an admitted solution");
    for (actual, expected) in x.iter().zip([7.0, 3.0, 2.0]) {
        assert!((actual - expected).abs() < 1e-9, "{x}");
    }
    println!("solution: {:?}", x.as_slice());

    let twice = Sums {
        equations: vec![sum, z, ([2.0, 2.0, 0.0], 20.0, "sum twice")],
    };
    let redundant = solve(&twice, &start, &move_x, &SolveOptions::default()).expect("a solve");
    assert_eq!(redundant.status, NumericStatus::Redundant);
    assert_eq!(redundant.redundant_groups, ["sum twice"]);
    assert_eq!(redundant.remaining_dof, 1);

    let other = Sums {
        equations: vec![sum, z, ([1.0, 1.0, 0.0], 11.0, "other sum")],
    };
    let refused = solve(&other, &start, &move_x, &SolveOptions::default()).expect("a solve");
    assert_eq!(refused.status, NumericStatus::Inconsistent);
    assert!(refused.candidate.admitted().is_none());

    let small = SolveOptions {
        budget: Some(SolveBudget {
            max_variables: 2,
            max_rows: 8,
        }),
        ..SolveOptions::default()
    };
    match solve(&system, &start, &move_x, &small) {
        Err(SolveError::Capacity(CapacityError::Variables {
            requested: 3,
            limit: 2,
        })) => {}
        _ => panic!("the budget must refuse"),
    }
    println!("EASEL_RUST_CONSTRAINTS: PASS");
}
