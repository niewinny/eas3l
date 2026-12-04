//! Analytic CPU compilation and evaluation, with explicit transport adapters.

pub use eas3l_compile::cpu::{
    compile_chain, compile_scene_delta, prepare_chain, prepare_chain_with_checked_curves,
    prepare_scene_delta, CompiledCpuChain, CpuCompileError, CpuCompileOptions, CpuErrorKind,
    CpuEvaluator, CpuInputs, CurveInputs, MeshGridRequest, PreparedCpuChain,
};

#[cfg(feature = "esdl")]
pub use eas3l_esdl::cpu::{compile_esdl, prepare_esdl, CpuEsdlError};
