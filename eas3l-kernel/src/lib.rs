//! Standalone Eas3l native geometry API.
//!
//! The default API constructs immutable authoring graphs and native sources,
//! applies geometric edits, compiles ordinary [`model::RawChainDelta`] inputs
//! and queries exact/bounded CPU fields. It links no mesher, transport codec, GPU source,
//! Python binding or renderer.
//!
//! Optional services are explicit: `meshing` exposes field/grid meshers, `esdl`
//! exposes portable codecs and CPU adapters, `sketch` exposes native 2D authoring,
//! constraints and profile compilation, and `gpu-source` exposes device-free
//! WGSL/ABI. None enables the Chisel renderer or creates a GPU context.
//!
//! Run `cargo run -p eas3l-kernel --example compile_sample` for the analytic
//! consumer, or add `--features meshing` for the `compile_mesh` example.
//! `modeling_sample` demonstrates direct source construction, an atomic edit,
//! Boolean operations and a complete hard Array without transport or a host.

pub use eas3l_compile as compile;
#[cfg(feature = "esdl")]
pub use eas3l_esdl as esdl;
#[cfg(feature = "meshing")]
pub use eas3l_meshing as meshing;
pub use eas3l_model as model;
pub use eas3l_schema as schema;
pub use eas3l_sdf as field;
#[cfg(feature = "sketch")]
pub use eas3l_sketch as sketch;
#[cfg(feature = "gpu-source")]
pub use eas3l_wgsl as gpu;

pub mod cpu;
pub mod modeling;

pub use cpu::{
    compile_chain, compile_scene_delta, prepare_chain, prepare_scene_delta, CompiledCpuChain,
    CpuCompileError, CpuCompileOptions, CpuErrorKind, CpuEvaluator, CpuInputs, CurveInputs,
    MeshGridRequest, PreparedCpuChain,
};
#[cfg(feature = "esdl")]
pub use cpu::{compile_esdl, prepare_esdl, CpuEsdlError};
