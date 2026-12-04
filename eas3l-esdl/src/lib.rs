//! Language-independent ESDL21 scene transport.
//!
//! Writers and readers use the single ESDL21 identity and payload codec.

mod codec;
pub use codec::{
    decode_scene_delta, decode_scene_delta_envelope, encode_chain_prefix, encode_mix,
    encode_profile_sources, encode_raw_modifier, encode_raw_prim, encode_scene_delta,
    encode_scene_delta_envelope, encode_scene_delta_envelope_with_world_transforms, encode_scope,
    encode_spline, encode_spline_with_section_joints, DecodeError, EsdlEncode,
    PrimitivePatchHeader, SceneDeltaEnvelope, SceneDeltaWriter, UpsertHeader, ESDL_MAGIC,
};
pub use eas3l_model as model;

#[cfg(feature = "cpu")]
pub mod cpu;
