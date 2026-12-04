//! Float64 analytic sketch geometry and immutable 2D fields.
//! No model, compiler, binding or renderer dependency is permitted here.
mod boundaries;
mod display;
mod extrusion;
mod geometry;
mod profile_payload;
mod program;
pub use boundaries::*;
pub use display::*;
pub use extrusion::*;
pub use geometry::*;
pub use profile_payload::*;
pub use program::*;
#[cfg(test)]
mod extrusion_tests;
#[cfg(test)]
mod numeric_tests;
#[cfg(test)]
mod profile_payload_tests;

pub type Result2<T> = Result<T, Error2>;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error2 {
    pub code: String,
    pub message: String,
}
impl Error2 {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Error2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error2 {}
pub(crate) fn invalid(message: impl Into<String>) -> Error2 {
    Error2::new("INVALID_GEOMETRY", message)
}
pub fn scalar(value: f64, name: &str) -> Result2<f64> {
    if !value.is_finite() {
        return Err(invalid(format!("{name} must be finite")));
    }
    Ok(value)
}
pub fn vector<const N: usize>(value: [f64; N], name: &str) -> Result2<[f64; N]> {
    for x in value {
        scalar(x, name)?;
    }
    Ok(value)
}
