//! An affine system built from plain rows, with no sketch, model or field behind it.
#![allow(dead_code)]
use eas3l_constraints::nalgebra::{DMatrix, DVector};
use eas3l_constraints::{EquationSystem, Linearization, SystemLayout};
use std::cell::Cell;

pub const TOLERANCE: f64 = 1e-7;

/// Distinct variants keep equal names apart, as the sketch's arc and relation rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    Explicit(&'static str),
    Intrinsic(&'static str),
}

#[derive(Clone, Debug)]
pub struct Row {
    pub coefficients: Vec<f64>,
    pub value: f64,
    pub tolerance: f64,
    pub group: Token,
}
pub fn row(coefficients: &[f64], value: f64, group: &'static str) -> Row {
    Row {
        coefficients: coefficients.to_vec(),
        value,
        tolerance: TOLERANCE,
        group: Token::Explicit(group),
    }
}
pub fn intrinsic(coefficients: &[f64], value: f64, group: &'static str) -> Row {
    Row {
        group: Token::Intrinsic(group),
        ..row(coefficients, value, group)
    }
}

pub type Guard = fn(&DVector<f64>) -> Option<&'static str>;

pub struct Affine {
    pub variables: usize,
    pub rows: Vec<Row>,
    pub affine: bool,
    pub trial_guard: Option<Guard>,
    pub final_guard: Option<Guard>,
    pub linearizations: Cell<usize>,
    pub trial_checks: Cell<usize>,
    pub final_checks: Cell<usize>,
}
impl Affine {
    pub fn new(variables: usize, rows: Vec<Row>) -> Self {
        Self {
            variables,
            rows,
            affine: true,
            trial_guard: None,
            final_guard: None,
            linearizations: Cell::new(0),
            trial_checks: Cell::new(0),
            final_checks: Cell::new(0),
        }
    }
    /// Report the rows as nonlinear, so failing them no longer proves inconsistency.
    pub fn not_declared_affine(mut self) -> Self {
        self.affine = false;
        self
    }
    pub fn callbacks(&self) -> usize {
        self.linearizations.get() + self.trial_checks.get() + self.final_checks.get()
    }
}
impl EquationSystem for Affine {
    type Group = Token;
    type Violation = &'static str;
    type Error = String;
    fn layout(&self) -> SystemLayout {
        SystemLayout {
            variables: self.variables,
            rows: self.rows.len(),
        }
    }
    fn linearize(&self, x: &DVector<f64>) -> Result<Linearization<Token>, String> {
        self.linearizations.set(self.linearizations.get() + 1);
        let residual = DVector::from_iterator(
            self.rows.len(),
            self.rows.iter().map(|row| {
                // A zero coefficient means the row does not see that variable at all.
                let sum: f64 = row
                    .coefficients
                    .iter()
                    .zip(x.iter())
                    .filter(|(a, _)| **a != 0.0)
                    .map(|(a, v)| a * v)
                    .sum();
                (sum - row.value) / row.tolerance
            }),
        );
        let jacobian = DMatrix::from_fn(self.rows.len(), self.variables, |i, j| {
            self.rows[i].coefficients[j] / self.rows[i].tolerance
        });
        Ok(Linearization {
            residual,
            jacobian,
            groups: self.rows.iter().map(|row| row.group).collect(),
        })
    }
    fn reports_redundancy(&self, group: &Token) -> bool {
        matches!(group, Token::Explicit(_))
    }
    fn trial_check(&self, x: &DVector<f64>) -> Result<Option<&'static str>, String> {
        self.trial_checks.set(self.trial_checks.get() + 1);
        Ok(self.trial_guard.and_then(|guard| guard(x)))
    }
    fn final_check(&self, x: &DVector<f64>) -> Result<Option<&'static str>, String> {
        self.final_checks.set(self.final_checks.get() + 1);
        Ok(self.final_guard.and_then(|guard| guard(x)))
    }
    fn affine_hard_equations(&self) -> bool {
        self.affine
    }
}

pub fn vector(values: &[f64]) -> DVector<f64> {
    DVector::from_column_slice(values)
}

#[track_caller]
pub fn assert_close(actual: &DVector<f64>, expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= tolerance,
            "{actual} is not close to {expected:?}"
        );
    }
}
