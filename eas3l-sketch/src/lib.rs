//! Native float64 sketch authoring and profile services, with no host runtime.
pub use eas3l_model::sketch as model;
pub mod errors;
pub use errors::{Result, SketchError};
pub mod blends;
pub mod commands;
pub mod compiler;
pub mod constraints;
pub mod display;
pub mod document;
pub mod edits;
pub mod faces;
pub mod interaction;
pub mod json;
pub mod offsets;
#[cfg(test)]
mod profile_tests;
pub mod program_export;
pub mod regions;
pub mod solver;
#[cfg(test)]
mod solver_adapter_tests;
pub mod tape;
pub mod topology;
