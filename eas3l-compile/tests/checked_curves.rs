//! Independent complete-source admission, cache identity and field contracts.

use std::sync::Arc;

use eas3l_compile::cpu::{
    compile_chain, prepare_chain, prepare_chain_with_checked_curves, CpuCompileOptions,
    CpuErrorKind, CpuInputs, CurveInputs,
};
use eas3l_compile::curve::{
    self, build_chain_with_checked_curves, check_chain_curves, check_curve, CurveCheckError,
};
use eas3l_compile::ir::{
    ChainKind, CurveKind, ObjectId, RawChainDelta, RawCurveSpline, RawPrim, SceneDelta,
};
use eas3l_esdl::{cpu::compile_esdl, EsdlEncode};
use eas3l_schema::limits::{MAX_CURVE_VERTS, MAX_TEXT_ROWS};
use eas3l_schema::primitives::*;

fn primitive(id: u32, kind: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(id),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: kind,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 1.0,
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

fn chain(prims: Vec<RawPrim>, curve_splines: Vec<RawCurveSpline>) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: prims[0].obj,
        kind: if prims.len() == 1 {
            ChainKind::Standalone
        } else {
            ChainKind::Chain
        },
        content_hash: 1,
        object_names: prims.iter().map(|p| p.obj).collect(),
        prims,
        modifiers: Vec::new(),
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines,
        mix: None,
    }
}

fn polygon(n: usize) -> RawCurveSpline {
    RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        poly_verts: (0..n)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / n as f64;
                [angle.cos(), angle.sin()]
            })
            .collect(),
        poly_radii: vec![0.0; n],
        ..Default::default()
    }
}

fn square() -> RawCurveSpline {
    RawCurveSpline {
        poly_verts: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        ..polygon(4)
    }
}

fn outline() -> RawCurveSpline {
    let points = square().poly_verts;
    RawCurveSpline {
        kind: CurveKind::Faces,
        is_cyclic: true,
        segments: (0..points.len())
            .map(|index| {
                let a = points[index];
                let b = points[(index + 1) % points.len()];
                [
                    a,
                    [a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0],
                    [
                        a[0] + 2.0 * (b[0] - a[0]) / 3.0,
                        a[1] + 2.0 * (b[1] - a[1]) / 3.0,
                    ],
                    b,
                ]
            })
            .collect(),
        ..Default::default()
    }
}

fn rail() -> RawCurveSpline {
    RawCurveSpline {
        kind: CurveKind::Rail,
        segments_3d: vec![[
            [0.0, 0.0, -2.0],
            [0.0, 0.0, -2.0 / 3.0],
            [0.0, 0.0, 2.0 / 3.0],
            [0.0, 0.0, 2.0],
        ]],
        seg_radii: vec![[1.0; 2]],
        section_line: vec![[0.0, 0.0], [1.0, 1.0]],
        section_sides: 5,
        section_inner: 0.55,
        section_mirror: true,
        ..Default::default()
    }
}

fn words(rows: &[[f32; 4]]) -> Vec<u32> {
    rows.iter().flatten().map(|value| value.to_bits()).collect()
}

fn chain_words(chain: &eas3l_compile::ChainIR) -> Vec<u32> {
    chain
        .curve_verts
        .iter()
        .flat_map(|row| row.data.map(f32::to_bits))
        .collect()
}

#[test]
fn analytic_only_preparation_has_no_curve_sidecar() {
    let raw = chain(vec![primitive(1, PRIM_BOX)], vec![]);
    assert!(check_chain_curves(&raw, &[]).unwrap().is_empty());
    let prepared = prepare_chain(&raw, CpuCompileOptions::default()).unwrap();
    assert!(prepared.checked_curves().is_empty());
    assert!(prepared.canonical_curve_rows().is_empty());
}

#[test]
fn cached_and_raw_occurrences_have_identical_rows_and_compiler_owned_offsets() {
    let source = check_curve(&primitive(1, PRIM_NGON), &square()).unwrap();
    let raw = chain(
        vec![
            primitive(1, PRIM_NGON),
            primitive(2, PRIM_BOX),
            primitive(3, PRIM_NGON),
        ],
        vec![square(), square()],
    );
    let cached = vec![Some(source.clone()), None, Some(source.clone())];
    let admitted = check_chain_curves(&raw, &cached).unwrap();
    assert!(Arc::ptr_eq(admitted[0].as_ref().unwrap(), &source));
    assert!(Arc::ptr_eq(
        admitted[2].as_ref().unwrap().gpu_rows(),
        source.gpu_rows()
    ));
    let mut actual = build_chain_with_checked_curves(&raw, &cached).unwrap();
    let expected = eas3l_compile::build_chain(&raw);
    assert_eq!(chain_words(&actual), chain_words(&expected));
    assert_eq!(actual.prims[0].curve_vert_start, 0);
    assert_eq!(actual.prims[0].curve_vert_count, 13);
    assert_eq!(actual.prims[2].curve_vert_start, 13);
    assert_eq!(actual.prims[2].curve_vert_count, 13);
    assert_eq!(actual.curve_verts.len(), 26);
    eas3l_compile::local::activate_local_geometry(&mut actual).unwrap();
    assert_eq!(actual.prims[2].curve_vert_start, 13);
    assert_eq!(actual.prims[2].curve_vert_count, 13);
    assert_eq!(chain_words(&actual), chain_words(&expected));
}

#[test]
fn pose_object_and_material_aliases_share_intrinsic_rows() {
    let source = check_curve(&primitive(1, PRIM_CURVE), &outline()).unwrap();
    let mut moved = primitive(99, PRIM_CURVE);
    moved.world_matrix[0] = 2.0;
    moved.world_matrix[12] = 7.0;
    moved.material_color = [0.8, 0.1, 0.2];
    moved.material_blend = 0.3;
    moved.curve_plane_matrix = Some(moved.world_matrix);
    source.validate_context(&moved, &outline()).unwrap();
    let raw = chain(vec![moved], vec![outline()]);
    let admitted = check_chain_curves(&raw, &[Some(source.clone())]).unwrap();
    assert!(Arc::ptr_eq(admitted[0].as_ref().unwrap(), &source));
}

#[test]
fn stale_contexts_and_signed_zero_are_refused_instead_of_repacked() {
    let source = check_curve(&primitive(1, PRIM_CURVE), &outline()).unwrap();
    let mut changed = primitive(1, PRIM_CURVE);
    changed.bbox_center[0] = -0.0;
    assert!(matches!(
        source.validate_context(&changed, &outline()),
        Err(CurveCheckError::CacheMismatch(_))
    ));
    changed.bbox_center[0] = 0.1;
    let raw = chain(vec![changed], vec![outline()]);
    assert!(matches!(
        build_chain_with_checked_curves(&raw, &[Some(source.clone())]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
    let mut changed_spline = outline();
    changed_spline.segments[0][1][0] += 0.125;
    let raw = chain(vec![primitive(1, PRIM_CURVE)], vec![changed_spline]);
    assert!(matches!(
        check_chain_curves(&raw, &[Some(source)]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
}

#[test]
fn wrong_kind_missing_extra_and_misplaced_records_are_explicit_errors() {
    let source = check_curve(&primitive(1, PRIM_NGON), &square()).unwrap();
    let missing = chain(vec![primitive(1, PRIM_NGON)], vec![]);
    assert!(matches!(
        check_chain_curves(&missing, &[]),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let wrong = chain(vec![primitive(1, PRIM_CURVE)], vec![square()]);
    assert!(matches!(
        check_chain_curves(&wrong, &[]),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let extra = chain(vec![primitive(1, PRIM_BOX)], vec![square()]);
    assert!(matches!(
        check_chain_curves(&extra, &[]),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let analytic = chain(vec![primitive(1, PRIM_BOX)], vec![]);
    assert!(matches!(
        check_chain_curves(&analytic, &[Some(source)]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
    assert!(matches!(
        check_chain_curves(&analytic, &[None, None]),
        Err(CurveCheckError::CacheMismatch(_))
    ));
    let mut hostile = primitive(1, PRIM_SCREW);
    hostile.curve_vert_start = u32::MAX;
    hostile.curve_vert_count = 13;
    let refused = eas3l_compile::build_chain(&chain(
        vec![hostile],
        vec![RawCurveSpline {
            kind: CurveKind::Screw,
            ..Default::default()
        }],
    ));
    assert!(refused.curve_error.is_some());
    assert_eq!(refused.prims[0].curve_vert_start, 0);
    assert_eq!(refused.prims[0].curve_vert_count, 0);
}

#[test]
fn explicit_empty_geometry_remains_valid() {
    for (kind, spline_kind) in [
        (PRIM_CURVE, CurveKind::Faces),
        (PRIM_NGON, CurveKind::Ngon),
        (PRIM_TEXT, CurveKind::Text),
        (PRIM_CURVE_REVOLVE, CurveKind::Revolve),
        (PRIM_CURVE_TUBE, CurveKind::Tube),
        (PRIM_CURVE_RAIL, CurveKind::Rail),
    ] {
        let raw = chain(
            vec![primitive(1, kind)],
            vec![RawCurveSpline {
                kind: spline_kind,
                ..Default::default()
            }],
        );
        let built = build_chain_with_checked_curves(&raw, &[]).unwrap();
        assert!(built.curve_verts.is_empty());
        assert_eq!(built.prims[0].curve_vert_count, 0);
        assert!(built.cap_violation().is_none());
    }
}

#[test]
fn complete_individual_and_mixed_aggregate_budgets_refuse_without_partial_rows() {
    let p = primitive(1, PRIM_NGON);
    assert!(matches!(
        check_curve(&p, &polygon(6000)),
        Err(CurveCheckError::Capacity(_))
    ));
    let spline = polygon(3000);
    let first = check_curve(&p, &spline).unwrap();
    assert_eq!(first.gpu_rows().len(), 9001);
    let raw = chain(
        vec![p, primitive(2, PRIM_NGON)],
        vec![spline.clone(), spline],
    );
    for cached in [
        vec![],
        vec![Some(first.clone())],
        vec![Some(first.clone()), Some(first.clone())],
    ] {
        assert!(matches!(
            build_chain_with_checked_curves(&raw, &cached),
            Err(CurveCheckError::Capacity(_))
        ));
        let error = prepare_chain_with_checked_curves(&raw, CpuCompileOptions::default(), &cached)
            .err()
            .unwrap();
        assert_eq!(error.kind(), CpuErrorKind::Capacity);
    }
    let rejected = eas3l_compile::build_chain(&raw);
    assert!(rejected.curve_verts.is_empty());
    assert!(rejected
        .cap_violation()
        .unwrap()
        .contains("complete connected expression"));
    assert_eq!(MAX_CURVE_VERTS, 16_384);
    assert_eq!(MAX_TEXT_ROWS, 12_288);
}

#[test]
fn source_work_guards_and_nonfinite_inputs_do_not_silently_drop_segments() {
    let mut tube = rail();
    tube.kind = CurveKind::Tube;
    tube.segments_3d = vec![tube.segments_3d[0]; 257];
    tube.seg_radii = vec![[1.0; 2]; 257];
    assert!(matches!(
        check_curve(&primitive(1, PRIM_CURVE_TUBE), &tube),
        Err(CurveCheckError::Capacity(_))
    ));
    tube.segments_3d.truncate(2);
    tube.seg_radii.truncate(1);
    assert!(matches!(
        check_curve(&primitive(1, PRIM_CURVE_TUBE), &tube),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let mut bad = square();
    bad.poly_verts[1][0] = f64::NAN;
    assert!(matches!(
        check_curve(&primitive(1, PRIM_NGON), &bad),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let mut short_polygon = square();
    short_polygon.poly_radii.pop();
    assert!(matches!(
        check_curve(&primitive(1, PRIM_NGON), &short_polygon),
        Err(CurveCheckError::InvalidInput(_))
    ));
    let mut bad_control = primitive(1, PRIM_CURVE_RAIL);
    bad_control.profile = f32::INFINITY;
    assert!(matches!(
        check_curve(&bad_control, &rail()),
        Err(CurveCheckError::InvalidInput(_))
    ));
}

#[test]
fn chamfers_are_refused_instead_of_degrading_to_round_corners() {
    let mut spline = polygon(4000);
    spline.poly_radii = vec![0.1; 4000];
    spline.poly_profiles = vec![1; 4000];
    // The former budgeted emitter could fit only by discarding chamfer cuts.
    let old_budgeted = curve::build_rounded_polygon_buffer_profiled(
        &spline.poly_verts,
        &spline.poly_radii,
        &spline.poly_profiles,
        &[],
        MAX_CURVE_VERTS,
        0.0,
    )
    .unwrap();
    assert_eq!(old_budgeted.len(), 12_001);
    assert!(matches!(
        check_curve(&primitive(1, PRIM_NGON), &spline),
        Err(CurveCheckError::Capacity(_))
    ));
}

#[test]
fn complete_text_refuses_its_own_cap_even_below_the_chain_cap() {
    let shape = outline();
    let contours = (0..1000)
        .map(|index| eas3l_compile::RawTextContour {
            is_cyclic: true,
            segments: shape
                .segments
                .iter()
                .map(|segment| segment.map(|point| [point[0] + index as f64 * 3.0, point[1]]))
                .collect(),
        })
        .collect();
    let spline = RawCurveSpline {
        kind: CurveKind::Text,
        contours,
        ..Default::default()
    };
    let error = check_curve(&primitive(1, PRIM_TEXT), &spline).unwrap_err();
    assert!(matches!(error, CurveCheckError::Capacity(_)));
    assert!(error.to_string().contains("13000"));
    assert!(error.to_string().contains(&MAX_TEXT_ROWS.to_string()));
}

#[test]
fn ngon_cap_rounding_never_enters_its_full_height_side_profile() {
    let mut p = primitive(1, PRIM_NGON);
    p.rounding = 0.35;
    let spline = square();
    let checked = check_curve(&p, &spline).unwrap();
    let expected = curve::build_rounded_polygon_buffer_profiled(
        &spline.poly_verts,
        &spline.poly_radii,
        &[],
        &[],
        MAX_CURVE_VERTS,
        0.0,
    )
    .unwrap();
    assert_eq!(words(checked.gpu_rows()), words(&expected));
    let raw = chain(vec![p], vec![spline]);
    let prepared =
        prepare_chain_with_checked_curves(&raw, CpuCompileOptions::default(), &[Some(checked)])
            .unwrap();
    let evaluator = prepared.compile(CpuInputs::default()).unwrap().evaluator;
    assert!(evaluator.evaluate_single_exact([1.0, 1.0, 0.0]).abs() < 1e-9);
    assert!(evaluator.evaluate_single_exact([1.0, 1.0, 1.0]) > 0.05);
}

#[test]
fn rail_fractional_profile_and_tiny_radius_use_canonical_packing_controls() {
    for radius in [1.0f32, 1e-12] {
        let mut p = primitive(1, PRIM_CURVE_RAIL);
        p.shape_param = radius;
        p.rounding = radius * 0.15;
        p.chamfer_smooth = radius * 0.1;
        p.profile = 1.75;
        let spline = rail();
        let checked = check_curve(&p, &spline).unwrap();
        let expected = curve::rail_buffer(
            &spline.segments_3d,
            &spline.seg_radii,
            &[],
            false,
            [0.0; 3],
            f64::from(radius),
            &curve::RailSection {
                keep_height: false,
                line: &spline.section_line,
                sides: 5,
                inner: 0.55,
                mirror: true,
                round: curve::rail_section_round(f64::from(p.rounding), f64::from(radius)),
                profile: 1,
                smooth: curve::rail_section_round(f64::from(p.chamfer_smooth), f64::from(radius)),
                joints: &[],
            },
            1_000_000,
        )
        .unwrap();
        assert_eq!(words(checked.gpu_rows()), words(&expected));
        let mut explicit_twists = spline.clone();
        explicit_twists.seg_twists = vec![[0.0; 2]];
        checked.validate_context(&p, &explicit_twists).unwrap();
    }
}

#[test]
fn screw_retains_distinct_f64_cpu_descriptor_through_preparation_and_esdl() {
    let p = primitive(1, PRIM_SCREW);
    let spline = RawCurveSpline {
        kind: CurveKind::Screw,
        poly_verts: vec![
            [0.812345678901, 0.23456789012],
            [-0.5123456789, 2.123456789],
            [0.123456789, 2.0],
        ],
        ..Default::default()
    };
    let checked = check_curve(&p, &spline).unwrap();
    let cpu = checked.screw_cpu_rows().unwrap();
    assert_eq!(cpu[0][0].to_bits(), spline.poly_verts[0][0].to_bits());
    assert_ne!(
        cpu[0][0].to_bits(),
        f64::from(checked.gpu_rows()[0][0]).to_bits()
    );
    let raw = chain(vec![p], vec![spline]);
    let prepared = prepare_chain_with_checked_curves(
        &raw,
        CpuCompileOptions::default(),
        &[Some(checked.clone())],
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        prepared.checked_curves()[0].as_ref().unwrap(),
        &checked
    ));
    assert_eq!(
        prepared.canonical_curve_rows()[0].as_ref().unwrap(),
        cpu.as_ref()
    );
    let direct = prepared.compile(CpuInputs::default()).unwrap();
    assert_eq!(
        direct.evaluator.primitives[0].curve_faces.as_ref().unwrap(),
        cpu.as_ref()
    );
    let bytes = SceneDelta {
        dirty: vec![raw],
        removed: vec![],
        full_resync: true,
    }
    .encode_esdl();
    let wire = compile_esdl(
        &bytes,
        None,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .unwrap();
    let points = [[0.9, 0.1, 0.13], [0.8, -0.4, -0.51], [0.0; 3]];
    assert_eq!(
        direct.evaluator.evaluate_exact(&points),
        wire.evaluator.evaluate_exact(&points)
    );
}

#[test]
fn explicit_cpu_overrides_keep_none_short_and_custom_row_semantics() {
    let raw = chain(vec![primitive(1, PRIM_NGON)], vec![square()]);
    for overrides in [vec![], vec![None]] {
        let prepared = prepare_chain(&raw, CpuCompileOptions::default()).unwrap();
        let compiled = prepared
            .compile(CpuInputs {
                curves: CurveInputs::Overrides(overrides),
                ..Default::default()
            })
            .unwrap();
        assert!(compiled.evaluator.primitives[0].curve_faces.is_none());
    }
    let custom = vec![[7.0; 4], [3.0; 4]];
    let compiled = compile_chain(
        &raw,
        CpuCompileOptions::default(),
        CpuInputs {
            curves: CurveInputs::Overrides(vec![Some(custom.clone())]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        compiled.evaluator.primitives[0].curve_faces.as_ref(),
        Some(&custom)
    );
}

#[test]
fn raw_cpu_scalar_finalizers_and_explicit_gpu_scalar_contract_remain_distinct() {
    let mut rail_p = primitive(1, PRIM_CURVE_RAIL);
    rail_p.rounding = 2.1234567;
    let mut lathe_p = primitive(1, PRIM_CURVE_REVOLVE);
    lathe_p.half_extents = [2.0, 2.0, 1.0];
    lathe_p.rounding = 1.2345678;
    lathe_p.shape_param = 4.1;
    let mut lathe = square();
    for point in &mut lathe.poly_verts {
        point[0] += 1.0;
    }
    let mut wire_rail = rail();
    // ESDL carries exactly one twist pair per segment. The direct compiler's
    // zero-tail default is tested separately above.
    wire_rail.seg_twists = vec![[0.0; 2]];
    for (p, spline) in [(rail_p, wire_rail), (lathe_p, lathe)] {
        let raw = chain(vec![p], vec![spline]);
        let built = build_chain_with_checked_curves(&raw, &[]).unwrap();
        let prepared = prepare_chain(&raw, CpuCompileOptions::default()).unwrap();
        let canonical_rows = prepared.canonical_curve_rows();
        let direct = prepared.compile(CpuInputs::default()).unwrap();
        let explicit = prepare_chain(&raw, CpuCompileOptions::default())
            .unwrap()
            .compile(CpuInputs {
                curves: CurveInputs::Overrides(canonical_rows.clone()),
                ..Default::default()
            })
            .unwrap();
        let wide = canonical_rows[0].as_ref().unwrap();
        let gpu_primitive = &built.prims[0];
        let cpu_primitive = &direct.evaluator.primitives[0];
        let expected_rounding = if gpu_primitive.prim_type == PRIM_CURVE_RAIL {
            curve::rail_end_rounding(
                f64::from(gpu_primitive.rounding),
                f64::from(gpu_primitive.shape_param),
                wide,
            )
        } else {
            curve::revolve_side_rounding(
                f64::from(gpu_primitive.rounding),
                f64::from(gpu_primitive.shape_param),
                wide,
            )
        };
        assert_eq!(
            cpu_primitive.rounding.to_bits(),
            expected_rounding.to_bits()
        );
        assert_eq!(
            explicit.evaluator.primitives[0].rounding.to_bits(),
            f64::from(gpu_primitive.rounding).to_bits()
        );
        let bytes = SceneDelta {
            dirty: vec![raw],
            removed: vec![],
            full_resync: true,
        }
        .encode_esdl();
        let wire = compile_esdl(
            &bytes,
            None,
            CpuCompileOptions::default(),
            CpuInputs::default(),
        )
        .unwrap();
        let points = [[0.13, 0.27, 0.19], [0.61, -0.31, 0.53], [0.0; 3]];
        assert_eq!(
            direct.evaluator.evaluate_exact(&points),
            wire.evaluator.evaluate_exact(&points)
        );
        for point in points {
            let gpu_oracle = if gpu_primitive.prim_type == PRIM_CURVE_RAIL {
                eas3l_sdf::primitives::sd_curve_rail(
                    point,
                    f64::from(gpu_primitive.shape_param),
                    f64::from(gpu_primitive.rounding),
                    f64::from(gpu_primitive.profile),
                    f64::from(gpu_primitive.chamfer_smooth),
                    wide,
                )
            } else {
                eas3l_sdf::primitives::sd_curve_revolve(
                    point,
                    f64::from(gpu_primitive.shape_param),
                    f64::from(gpu_primitive.rounding),
                    f64::from(gpu_primitive.chamfer_smooth),
                    wide,
                )
            };
            assert!((explicit.evaluator.evaluate_single_exact(point) - gpu_oracle).abs() < 1e-12);
        }
        println!(
            "raw-vs-explicit type={} rounding_f64_ulp={} field_max_abs={:.17e}",
            gpu_primitive.prim_type,
            cpu_primitive
                .rounding
                .to_bits()
                .abs_diff(explicit.evaluator.primitives[0].rounding.to_bits()),
            direct
                .evaluator
                .evaluate_exact(&points)
                .iter()
                .zip(explicit.evaluator.evaluate_exact(&points))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        );
    }
}
