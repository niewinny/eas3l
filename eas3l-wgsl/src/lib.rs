//! Device-independent WGSL field mathematics and the explicit host query ABI.
//!
//! No graphics API, device, binding indices, frame, raymarcher or presentation
//! policy lives here. A host chooses resources and entry points and instantiates
//! the two source templates. See the crate README for the query contract.

pub mod abi;
pub mod source;

#[cfg(feature = "scene-lowering")]
pub mod encode;

#[cfg(feature = "scene-lowering")]
pub mod admission;

/// Immutable profile-row preparation only. GPU query admission and shader
/// activation remain separate consumers of these representation facts.
#[cfg(feature = "scene-lowering")]
pub mod profile;

/// Trusted WGSL expressions supplied by the application composing a query.
///
/// This is shader source, not a numeric expression parser or untrusted input.
/// The owner crease tolerance uses the query's local distance units. Selecting
/// it in the host preserves its hit policy without coupling the VM to a frame.
#[derive(Clone, Copy, Debug)]
pub struct QueryHost<'a> {
    pub owner_crease_tolerance_expression: &'a str,
}

/// Shared field constants and wire discriminants, without a GPU runtime.
pub use eas3l_schema as schema;
