//! Public CPU compilation contracts, independent of Python and the renderer.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::cpu::{
    compile_chain, compile_scene_delta, CpuCompileError, CpuCompileOptions, CpuErrorKind,
    CpuInputs, CurveInputs,
};
use eas3l_compile::ir::{
    ChainKind, CurveKind, MeshGridRef, ObjectId, RawChainDelta, RawCurveSpline, RawPrim,
    SceneDelta, ScopeKind,
};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_esdl::{
    cpu::{compile_esdl, prepare_esdl},
    EsdlEncode,
};
use eas3l_schema::modifiers::{MOD_ARRAY, MOD_BOOLEAN};
use eas3l_schema::primitives::*;
use std::sync::Arc;

fn primitive(kind: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(1),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: kind,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0; 3],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.2, 0.4, 0.8],
        material_blend: 1.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn chain(kind: u32) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![primitive(kind)],
        modifiers: Vec::new(),
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1)],
        mix: None,
    }
}

fn delta(dirty: Vec<RawChainDelta>) -> SceneDelta {
    SceneDelta {
        dirty,
        removed: Vec::new(),
        full_resync: true,
    }
}

fn array() -> RawModifier {
    RawModifier {
        modifier_type: MOD_ARRAY as i32,
        source_idx: 0,
        target_idx: -1,
        slot_entry: Some(PrimMirrorEntry {
            origin: [0.0; 4],
            axis_x: [3.0, 0.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0, 0.0],
            axis_z: [0.0, 0.0, 1.0, 0.0],
            flags: 3,
            flip_flags: 0,
            blend_radius: 0.0,
            _pad5: 0,
        }),
        ..Default::default()
    }
}

fn polygon(half: f64) -> RawCurveSpline {
    RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        poly_radii: vec![0.0; 4],
        poly_verts: vec![[-half, -half], [half, -half], [half, half], [-half, half]],
        ..Default::default()
    }
}

fn segments(points: &[[f64; 2]]) -> Vec<[[f64; 2]; 4]> {
    (0..points.len())
        .map(|index| {
            let start = points[index];
            let end = points[(index + 1) % points.len()];
            [
                start,
                [
                    start[0] + (end[0] - start[0]) / 3.0,
                    start[1] + (end[1] - start[1]) / 3.0,
                ],
                [
                    start[0] + 2.0 * (end[0] - start[0]) / 3.0,
                    start[1] + 2.0 * (end[1] - start[1]) / 3.0,
                ],
                end,
            ]
        })
        .collect()
}

#[test]
fn raw_scene_and_esdl_compilation_match_an_independent_boolean_oracle() {
    let mut raw = chain(PRIM_BOX);
    raw.kind = ChainKind::Chain;
    let mut tool = primitive(PRIM_SPHERE);
    tool.obj = ObjectId(2);
    tool.half_extents = [0.5; 3];
    raw.prims.push(tool);
    raw.object_names.push(ObjectId(2));
    raw.modifiers.push(RawModifier {
        modifier_type: MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: 1,
        operation: 1,
        ..Default::default()
    });
    let encoded = delta(vec![raw.clone()]).encode_esdl();
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    let from_wire = compile_esdl(
        &encoded,
        None,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .unwrap();
    assert_eq!(compiled.base, ObjectId(1));
    assert_eq!(compiled.bounds, from_wire.bounds);
    for point in [[0.0; 3], [0.8, 0.2, 0.0], [1.5, 0.1, 0.0], [20.0, 0.0, 0.0]] {
        let box_distance = eas3l_sdf::primitives::sd_box(point, [1.0; 3], 0.0, 0.0, 0.0);
        let sphere_distance = eas3l_sdf::primitives::sd_sphere(point, 0.5);
        let expected = box_distance.max(-sphere_distance);
        let actual = compiled.evaluator.evaluate_single_exact(point);
        assert!(
            (actual - expected).abs() < 1e-12,
            "{point:?}: {actual} != {expected}"
        );
        assert_eq!(actual, from_wire.evaluator.evaluate_single_exact(point));
    }
}

#[test]
fn duplicate_target_last_wins_for_compile_strip_and_curve_fallback() {
    let mut first = chain(PRIM_NGON);
    first.curve_splines = vec![polygon(0.25)];
    let mut last = chain(PRIM_NGON);
    last.curve_splines = vec![polygon(1.0)];
    last.kind = ChainKind::Chain;
    last.modifiers.push(array());
    let sources = delta(vec![first, last.clone()]);
    for strip_arrays in [false, true] {
        let options = CpuCompileOptions {
            strip_arrays,
            ..Default::default()
        };
        let expected = compile_chain(&last, options, CpuInputs::default()).unwrap();
        let actual = compile_scene_delta(&sources, None, options, CpuInputs::default()).unwrap();
        let wire = compile_esdl(
            &sources.encode_esdl(),
            Some(ObjectId(1)),
            options,
            CpuInputs::default(),
        )
        .unwrap();
        assert_eq!(
            actual.evaluator.primitives[0].curve_faces,
            expected.evaluator.primitives[0].curve_faces
        );
        assert_eq!(
            wire.evaluator.primitives[0].curve_faces,
            expected.evaluator.primitives[0].curve_faces
        );
        assert_eq!(actual.world_scopes, expected.world_scopes);
        assert_eq!(actual.bounds, expected.bounds);
        assert!(actual.evaluator.evaluate_single_exact([0.75, 0.0, 0.0]) < 0.0);
        assert_eq!(
            actual
                .world_scopes
                .iter()
                .any(|scope| scope.kind == ScopeKind::Array),
            !strip_arrays,
        );
    }
}

#[test]
fn explicit_curve_overrides_disable_fallback_including_none_and_short_lists() {
    let mut raw = chain(PRIM_NGON);
    raw.curve_splines.push(polygon(1.0));
    assert!(
        compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default())
            .unwrap()
            .evaluator
            .primitives[0]
            .curve_faces
            .is_some()
    );
    for overrides in [Vec::new(), vec![None]] {
        let inputs = CpuInputs {
            curves: CurveInputs::Overrides(overrides),
            ..Default::default()
        };
        let compiled = compile_chain(&raw, CpuCompileOptions::default(), inputs).unwrap();
        assert!(compiled.evaluator.primitives[0].curve_faces.is_none());
    }
    let rows = eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &polygon(0.5).poly_verts,
        &[0.0; 4],
        &[],
        &[],
        128,
        0.0,
    )
    .map(widen)
    .unwrap();
    let inputs = CpuInputs {
        curves: CurveInputs::Overrides(vec![Some(rows.clone())]),
        ..Default::default()
    };
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), inputs).unwrap();
    assert_eq!(compiled.evaluator.primitives[0].curve_faces, Some(rows));
}

#[test]
fn every_curve_input_kind_reaches_the_headless_cpu_field() {
    let square = segments(&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]);
    let path = vec![[
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0 / 3.0],
        [0.0, 0.0, 1.0 / 3.0],
        [0.0, 0.0, 1.0],
    ]];
    let fixtures = [
        (PRIM_CURVE, RawCurveSpline::faces(true, square.clone())),
        (PRIM_NGON, polygon(1.0)),
        (
            PRIM_TEXT,
            RawCurveSpline {
                kind: CurveKind::Text,
                contours: vec![eas3l_compile::ir::RawTextContour {
                    is_cyclic: true,
                    segments: square.clone(),
                }],
                ..Default::default()
            },
        ),
        (
            PRIM_CURVE_TUBE,
            RawCurveSpline {
                kind: CurveKind::Tube,
                segments_3d: path.clone(),
                seg_radii: vec![[1.0; 2]],
                ..Default::default()
            },
        ),
        (
            PRIM_CURVE_RAIL,
            RawCurveSpline {
                kind: CurveKind::Rail,
                segments_3d: path,
                seg_radii: vec![[1.0; 2]],
                seg_twists: vec![[0.0; 2]],
                section_sides: 4,
                ..Default::default()
            },
        ),
        (
            PRIM_CURVE_REVOLVE,
            RawCurveSpline {
                kind: CurveKind::Revolve,
                is_cyclic: true,
                segments: segments(&[[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]]),
                ..Default::default()
            },
        ),
        (
            PRIM_SCREW,
            RawCurveSpline {
                kind: CurveKind::Screw,
                poly_verts: vec![[0.8, 0.2], [0.5, 2.0], [0.0, 0.0]],
                ..Default::default()
            },
        ),
    ];
    for (kind, spline) in fixtures {
        let mut raw = chain(kind);
        raw.prims[0].shape_param = if kind == PRIM_CURVE_REVOLVE {
            360.0
        } else {
            0.25
        };
        raw.prims[0].curve_cyclic = spline.is_cyclic;
        raw.curve_splines.push(spline);
        let compiled =
            compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
        let wire = compile_esdl(
            &delta(vec![raw]).encode_esdl(),
            None,
            CpuCompileOptions::default(),
            CpuInputs::default(),
        )
        .unwrap();
        let rows = compiled.evaluator.primitives[0]
            .curve_faces
            .as_ref()
            .unwrap_or_else(|| panic!("kind {kind} lost its CPU curve payload"));
        assert!(!rows.is_empty() && rows.iter().flatten().all(|value| value.is_finite()));
        assert_eq!(
            rows,
            wire.evaluator.primitives[0].curve_faces.as_ref().unwrap()
        );
        let samples = [[0.0; 3], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert_eq!(
            compiled.evaluator.evaluate_exact(&samples),
            wire.evaluator.evaluate_exact(&samples)
        );
    }
}

fn mesh_chain() -> RawChainDelta {
    mesh_chain_named(0xA11CE)
}

// The process keeps one grid per descriptor, and tests run side by side: a test that
// compiles other samples than another's needs a descriptor of its own, or it can take
// that test's grid out of the registry between its two compiles.
fn mesh_chain_named(hash: u64) -> RawChainDelta {
    let mut raw = chain(PRIM_MESH);
    raw.prims[0].grid = MeshGridRef {
        hash,
        dims: [2; 3],
        origin: [-1.0; 3],
        spacing: 2.0,
    };
    raw
}

#[test]
fn mesh_payloads_are_validated_and_bit_identical_grids_are_shared() {
    let raw = mesh_chain();
    let missing = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default())
        .err()
        .expect("missing grid rejected");
    assert_eq!(missing.kind(), CpuErrorKind::MissingPayload);
    let short = [0.0f32; 7];
    let mut inputs = CpuInputs::default();
    inputs.mesh_grids.insert(0xA11CE, &short);
    let error = compile_chain(&raw, CpuCompileOptions::default(), inputs)
        .err()
        .unwrap();
    assert!(matches!(
        error,
        CpuCompileError::GridLength {
            expected: 8,
            actual: 7,
            ..
        }
    ));
    let samples = [-1.0f32, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let compile = || {
        let mut inputs = CpuInputs::default();
        inputs.mesh_grids.insert(0xA11CE, samples.as_slice());
        compile_chain(&raw, CpuCompileOptions::default(), inputs).unwrap()
    };
    let a = compile();
    let b = compile();
    assert!(Arc::ptr_eq(
        a.evaluator.primitives[0].grid.as_ref().unwrap(),
        b.evaluator.primitives[0].grid.as_ref().unwrap()
    ));
    // Grid coordinates are cell-centered: the first tap is at [0,0,0]
    // and [1,1,1] is halfway between all eight taps.
    assert_eq!(a.evaluator.evaluate_single_exact([0.0; 3]), -1.0);
    assert_eq!(a.evaluator.evaluate_single_exact([1.0; 3]), 0.75);
}

#[test]
fn input_and_capacity_errors_are_typed_and_never_publish_partial_fields() {
    assert!(matches!(
        compile_esdl(
            &[],
            None,
            CpuCompileOptions::default(),
            CpuInputs::default()
        ),
        Err(eas3l_esdl::cpu::CpuEsdlError::Decode(_))
    ));
    assert!(matches!(
        compile_scene_delta(
            &SceneDelta::default(),
            None,
            CpuCompileOptions::default(),
            CpuInputs::default()
        ),
        Err(CpuCompileError::EmptyDelta)
    ));
    assert!(matches!(
        compile_scene_delta(
            &delta(vec![chain(PRIM_BOX)]),
            Some(ObjectId(9)),
            CpuCompileOptions::default(),
            CpuInputs::default()
        ),
        Err(CpuCompileError::MissingChain(ObjectId(9)))
    ));
    let mut missing_metadata = mesh_chain();
    missing_metadata.prims[0].grid.hash = 0;
    assert!(matches!(
        compile_chain(
            &missing_metadata,
            CpuCompileOptions::default(),
            CpuInputs::default()
        ),
        Err(CpuCompileError::InvalidGridMetadata { prim_index: 0 })
    ));
    let mut too_many = chain(PRIM_BOX);
    too_many.prims.resize(
        eas3l_schema::limits::MAX_PRIMITIVES + 1,
        primitive(PRIM_BOX),
    );
    let error = compile_chain(
        &too_many,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind(), CpuErrorKind::Capacity);
}

#[test]
fn prepared_wire_path_reports_payloads_then_compiles_without_rebuilding() {
    let bytes = delta(vec![mesh_chain_named(0xB0B)]).encode_esdl();
    let prepared = prepare_esdl(&bytes, None, CpuCompileOptions::default()).unwrap();
    assert_eq!(prepared.primitive_count(), 1);
    let request = &prepared.mesh_grid_requests()[0];
    assert_eq!((request.hash, request.expected_len), (0xB0B, 8));
    let values = [1.0f32; 8];
    let mut inputs = CpuInputs::default();
    inputs.mesh_grids.insert(request.hash, &values);
    let compiled = prepared.compile(inputs).unwrap();
    assert_eq!(compiled.evaluator.evaluate_single_exact([0.0; 3]), 1.0);
}

#[test]
fn compiled_mix_overlay_is_available_without_python() {
    let mut raw = chain(PRIM_BOX);
    raw.prims[0].world_matrix[12] = 10.0;
    raw.mix = Some(eas3l_compile::ir::MixField {
        color: [0.9, 0.1, 0.2],
        smoothness: 0.2,
        field_type: PRIM_SPHERE,
        rounding: 0.0,
        min_scale: 1.0,
        shape_param: 0.0,
        half_extents: [0.5; 3],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -10.0, 0.0, 0.0, 1.0,
        ],
    });
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    let points = [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]];
    let mut expected =
        compiled
            .evaluator
            .core()
            .evaluate_colors(&points, &[[0.2, 0.4, 0.8]], &[1.0]);
    eas3l_compile::mix::apply_mix_overlay(&mut expected, &points, raw.mix.as_ref().unwrap());
    let actual = compiled
        .evaluator
        .evaluate_colors(&points, &[[0.2, 0.4, 0.8]], &[1.0]);
    assert_eq!(actual, expected);
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
