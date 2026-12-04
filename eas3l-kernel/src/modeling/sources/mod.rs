//! Reusable source construction shared by authoring graphs and host adapters.
//! Hosts extract data; all portable geometry and source packing lives here.
mod assets;
pub mod curve_input;
pub mod curve_points;
mod display;
pub mod helical;
pub mod lathe;
pub mod math;
pub mod ngon;
#[cfg(test)]
mod ngon_tests;
mod path;
mod path_queries;
mod prepared;
mod profile;
mod profile_pose;
mod queries;
mod query_types;
mod resolve;
pub mod section;
#[cfg(test)]
mod source_tests;
pub mod text;
#[cfg(test)]
mod text_tests;
pub mod turned;
mod types;
pub use super::Matrix4;
use super::{ModelingError, Result};
pub use assets::*;
pub use path::*;
pub use path_queries::{hermite_radius, radius_tangents, segment_length, segment_turn};
pub use prepared::{PreparedSource, SourceSpatialPacket};
pub use profile_pose::*;
pub use queries::{normalize_path, query};
pub use query_types::*;
pub use resolve::{
    generated_spring_path, generated_storage, generated_turned_path, resolve_source,
    resolve_source_with_assets, ResolvedSource,
};
pub use types::*;
pub const SOURCE_API_VERSION: u32 = 1;
pub fn invalid(message: impl Into<String>) -> ModelingError {
    ModelingError::new("INVALID_SOURCE", message)
}
pub fn capacity(message: impl Into<String>) -> ModelingError {
    ModelingError::new("CAPACITY", message)
}
pub fn finite(values: impl IntoIterator<Item = f64>) -> Result<()> {
    if values.into_iter().any(|v| !v.is_finite()) {
        Err(ModelingError::new(
            "NONFINITE_NUMBER",
            "source numbers must be finite",
        ))
    } else {
        Ok(())
    }
}
