//! Canonical ESDL bytes and raw models compile through the same CPU preparation.
use eas3l_compile::cpu::compile_scene_delta;
use eas3l_esdl::{
    cpu::{compile_esdl, prepare_esdl, CpuEsdlError},
    decode_scene_delta, encode_scene_delta, DecodeError,
};
use eas3l_model::{ChainKind, SceneDelta};

const ESDL21: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tests/golden/esdl21/scene_delta_fixture.bin"
));

#[test]
fn esdl_and_raw_model_produce_identical_fields_bounds_and_scopes() {
    let fixture = decode_scene_delta(ESDL21).unwrap();
    let mut source = fixture
        .dirty
        .iter()
        .find(|chain| {
            chain
                .prims
                .first()
                .is_some_and(|prim| prim.prim_type == eas3l_model::schema::primitives::PRIM_BOX)
        })
        .expect("the frozen fixture includes a box")
        .clone();
    source.prims.truncate(1);
    source.base = source.prims[0].obj;
    source.kind = ChainKind::Standalone;
    source.modifiers.clear();
    source.modifier_ranges.clear();
    source.scopes.clear();
    source.curve_splines.clear();
    source.object_names = vec![source.base];
    source.mix = None;
    let model = SceneDelta {
        dirty: vec![source],
        removed: Vec::new(),
        full_resync: true,
    };
    let bytes = encode_scene_delta(&model);
    let reference =
        compile_scene_delta(&model, None, Default::default(), Default::default()).unwrap();
    let points = [
        [0.0; 3],
        [-2.0, 0.25, 0.75],
        [1.0, 2.0, 3.0],
        [20.0, -5.0, 1.0],
    ];
    let expected = reference.evaluator.evaluate_exact(&points);
    assert!(expected.iter().all(|distance| distance.is_finite()));
    let prepared = prepare_esdl(&bytes, None, Default::default())
        .unwrap()
        .compile(Default::default())
        .unwrap();
    let direct = compile_esdl(&bytes, None, Default::default(), Default::default()).unwrap();
    for compiled in [prepared, direct] {
        assert_eq!(compiled.bounds, reference.bounds);
        assert_eq!(compiled.world_scopes, reference.world_scopes);
        assert_eq!(compiled.evaluator.evaluate_exact(&points), expected);
    }
}

#[test]
fn esdl_error_reports_decode_without_a_legacy_alias() {
    let error = prepare_esdl(&[], None, Default::default()).err().unwrap();
    assert_eq!(error, CpuEsdlError::Decode(DecodeError::TooShort));
    assert_eq!(
        error.to_string(),
        "from_esdl: decode failed: SceneDelta blob too short for header"
    );
}
