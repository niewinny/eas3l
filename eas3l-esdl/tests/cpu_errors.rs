//! IO errors retain the core categories and diagnostics without entering the compiler.

use eas3l_compile::cpu::{CpuCompileError, CpuCompileOptions, CpuErrorKind, CpuInputs};
use eas3l_esdl::{
    cpu::{compile_esdl, prepare_esdl, CpuEsdlError},
    encode_scene_delta, DecodeError,
};
use eas3l_model::SceneDelta;
use std::error::Error;

#[test]
fn decoding_error_has_input_category_and_original_source() {
    let error = prepare_esdl(&[], None, CpuCompileOptions::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), CpuErrorKind::InvalidInput);
    assert_eq!(
        error.to_string(),
        "from_esdl: decode failed: SceneDelta blob too short for header"
    );
    assert!(matches!(error, CpuEsdlError::Decode(DecodeError::TooShort)));
    assert_eq!(
        error.source().unwrap().to_string(),
        "SceneDelta blob too short for header"
    );
}

#[test]
fn geometry_error_retains_core_diagnostics_and_is_not_a_decode_error() {
    let bytes = encode_scene_delta(&SceneDelta::default());
    let error = compile_esdl(
        &bytes,
        None,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind(), CpuErrorKind::InvalidInput);
    assert_eq!(error.to_string(), "from_esdl: empty SceneDelta");
    assert!(matches!(
        error,
        CpuEsdlError::Compile(CpuCompileError::EmptyDelta)
    ));
    assert_eq!(
        error.source().unwrap().to_string(),
        "from_esdl: empty SceneDelta"
    );
}

#[test]
fn capacity_and_missing_payload_categories_survive_the_transport_wrapper() {
    for core in [
        CpuCompileError::Truncated(eas3l_model::ObjectId(12)),
        CpuCompileError::MissingGrid {
            prim_index: 2,
            hash: 17,
        },
        CpuCompileError::UnsupportedGeometry("unsupported profile".to_owned()),
    ] {
        let kind = core.kind();
        let message = core.to_string();
        let error = CpuEsdlError::from(core);
        assert_eq!(error.kind(), kind);
        assert_eq!(error.to_string(), message);
        assert_eq!(error.source().unwrap().to_string(), message);
    }
}
