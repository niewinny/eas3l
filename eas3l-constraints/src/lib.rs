//! Generic dense numerical constraint solving.
//!
//! A caller describes a nonlinear system through [`EquationSystem`]: normalized
//! residual rows, their analytic Jacobian, opaque row-group tokens and optional
//! guards. [`solve()`] restores the hard rows with a rank-revealing SVD step, moves
//! scalar [`Targets`] inside the Jacobian nullspace, then reports rank, local
//! degrees of freedom, redundant and conflicting groups.
//!
//! The crate knows no units, entities, saved models, geometry, compilation,
//! rendering or host language. It depends on `nalgebra` and `std` only.
//!
//! Rank, redundancy and conflicts are local to the returned candidate. They do
//! not establish global nonlinear inconsistency, global uniqueness or a minimum
//! conflict set. A failed solve never presents its candidate as admitted: see
//! [`Candidate`].
#![forbid(unsafe_code)]

pub use nalgebra;

mod diagnostics;
mod linear;
mod problem;
#[cfg(test)]
mod rank_tests;
mod solve;

pub use linear::{rank_solve, LinearDataError, RankSolution};
pub use problem::{
    CapacityError, EquationSystem, Linearization, SolveBudget, SystemLayout, TargetError, Targets,
};
pub use solve::{
    solve, Candidate, HardFailure, NonFiniteData, NumericOutcome, NumericStatus, OptionsError,
    ShapeError, SolveError, SolveOptions, ADMISSION_RESIDUAL, RESTORATION_RESIDUAL,
};
