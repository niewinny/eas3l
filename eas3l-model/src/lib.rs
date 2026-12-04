//! Portable Eas3l authoring records, model edits and shared numeric values.
pub use eas3l_schema as schema;
pub mod bounds;
pub mod ir;
pub mod layout;
pub mod modifier;
pub mod profile;
pub mod sketch;
pub use ir::*;
pub use layout::{CurveSample, ScopeSlot};
pub use modifier::{ModifierRange, RawModifier};
