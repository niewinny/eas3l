use super::*;
use serde_json::json;

fn mesh_identity_assets() -> (SourceAssets, std::sync::Arc<GridAsset>) {
    let samples = (0..27).map(|i| (i % 3) as f32 - 1.0).collect::<Vec<_>>();
    let asset = std::sync::Arc::new(
        GridAsset::new(
            0x4d45_5348_5f49_4445,
            [3; 3],
            [-1.25, -2.0, -0.75],
            1.0,
            samples.into(),
            SourceBounds {
                center: [0.25, -0.5, 0.75],
                half_extents: [1.0; 3],
            },
        )
        .unwrap(),
    );
    (
        SourceAssets::new([("mesh-identity".into(), asset.clone())]).unwrap(),
        asset,
    )
}

fn mesh_identity_field(source: &ResolvedSource) -> eas3l_compile::cpu::CompiledCpuChain {
    use eas3l_model::{ChainKind, ObjectId, RawChainDelta};
    let mut primitive = source.primitive.clone();
    primitive.obj = ObjectId(1);
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![primitive],
        modifiers: vec![],
        modifier_ranges: vec![],
        scopes: vec![],
        curve_splines: vec![],
        object_names: vec![ObjectId(1)],
        mix: None,
    };
    let inputs = eas3l_compile::cpu::CpuInputs {
        mesh_grids: [(source.assets[0].hash, source.assets[0].samples.as_ref())]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    eas3l_compile::cpu::compile_chain(&raw, Default::default(), inputs).unwrap()
}

fn assert_mesh_identity_pose(scale: Vec3, offset: Vec3) {
    let (assets, asset) = mesh_identity_assets();
    let spec = SourceSpec::new(SourceInput::Mesh {
        asset_id: "mesh-identity".into(),
        scale,
        offset,
    });
    let unchanged = spec.clone();
    let source = resolve_source_with_assets(&spec, &assets).unwrap();
    let snapshot = source.packet();
    // Reflected, nonuniform and sheared owner frame; all authored lanes are
    // dyadic. Intrinsic offset stays in the source center, never in this M.
    let pose = [
        0.0, 0.5, 0.0, 0.0, -2.0, 0.25, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 3.0, -5.0, 7.0, 1.0,
    ];
    let mut posed_spec = spec.clone();
    posed_spec.matrix = pose;
    let fresh = resolve_source_with_assets(&posed_spec, &assets).unwrap();
    let moved = source.with_matrix(pose).unwrap();
    let parented = source.with_parent_transform(pose).unwrap();
    assert_eq!(moved.primitive, fresh.primitive);
    assert_eq!(parented.primitive, fresh.primitive);
    assert_eq!(
        moved.legacy_packet().unwrap(),
        fresh.legacy_packet().unwrap()
    );
    assert_eq!(moved.bounds, fresh.bounds);
    for derived in [&moved, &parented] {
        assert!(std::sync::Arc::ptr_eq(&derived.assets[0], &asset));
        assert!(std::sync::Arc::ptr_eq(&derived.rows, &source.rows));
        assert_eq!(
            derived.primitive.bbox_center,
            std::array::from_fn::<_, 3, _>(|i| asset.surface.center[i] + offset[i] / scale[i])
        );
    }
    let mut parent = super::super::identity_matrix();
    let mut shifted_spec = posed_spec.clone();
    for (i, shift) in [2.0, -1.0, 0.5].into_iter().enumerate() {
        parent[12 + i] = shift;
        shifted_spec.matrix[12 + i] += shift;
    }
    let shifted = moved.with_parent_transform(parent).unwrap();
    let fresh_shifted = resolve_source_with_assets(&shifted_spec, &assets).unwrap();
    assert_eq!(shifted.primitive, fresh_shifted.primitive);
    assert_eq!(
        shifted.legacy_packet().unwrap(),
        fresh_shifted.legacy_packet().unwrap()
    );
    let controls = SourceControls {
        rounding: 0.125,
        ..Default::default()
    };
    posed_spec.controls = controls.clone();
    let recapped = moved.with_controls(controls).unwrap();
    let fresh_controls = resolve_source_with_assets(&posed_spec, &assets).unwrap();
    assert_eq!(recapped.primitive, fresh_controls.primitive);
    assert_eq!(
        recapped.primitive_packet(),
        fresh_controls.primitive_packet()
    );
    assert!(std::sync::Arc::ptr_eq(&recapped.assets[0], &asset));

    let field = mesh_identity_field(&moved);
    let reference = mesh_identity_field(&fresh);
    let points = [-0.5, 0.0, 0.5].map(|x| {
        let q = [0.25 + x, -0.5, 0.75];
        let local: Vec3 = std::array::from_fn(|i| scale[i] * q[i] + offset[i]);
        std::array::from_fn(|r| {
            pose[r] * local[0] + pose[4 + r] * local[1] + pose[8 + r] * local[2] + pose[12 + r]
        })
    });
    let actual = field.evaluator.evaluate_exact(&points);
    assert_eq!(actual, reference.evaluator.evaluate_exact(&points));
    assert!(
        actual[0] < 0.0 && actual[1].abs() < 2e-7 && actual[2] > 0.0,
        "independent planar mesh field: {actual:?}"
    );
    // The legacy support must contain every transformed corner of the
    // declared source box. This also tests offset-only support after reposing.
    let packet = moved.legacy_packet().unwrap();
    for corner in 0..8 {
        let q: Vec3 = std::array::from_fn(|i| {
            asset.surface.center[i] + if corner & (1 << i) == 0 { -1.0 } else { 1.0 }
        });
        let local: Vec3 = std::array::from_fn(|i| scale[i] * q[i] + offset[i]);
        for r in 0..3 {
            let world =
                pose[r] * local[0] + pose[4 + r] * local[1] + pose[8 + r] * local[2] + pose[12 + r];
            assert!(world >= packet["bbox_min"][r].as_f64().unwrap());
            assert!(world <= packet["bbox_max"][r].as_f64().unwrap());
        }
    }
    assert_eq!(
        source.packet(),
        snapshot,
        "derivation must not mutate its source"
    );
    assert_eq!(spec, unchanged, "authored scale/offset remain intact");
}

#[test]
fn mesh_identity_metadata_is_absent_for_identity_scale_with_or_without_offset() {
    let (assets, _asset) = mesh_identity_assets();
    for offset in [[0.0; 3], [-0.0, 0.0, -0.0], [0.5, -0.25, 0.75]] {
        let spec = SourceSpec::new(SourceInput::Mesh {
            asset_id: "mesh-identity".into(),
            scale: [1.0; 3],
            offset,
        });
        let source = resolve_source_with_assets(&spec, &assets).unwrap();
        for packet in [source.primitive_packet(), source.legacy_packet().unwrap()] {
            assert!(packet.get("_intrinsic_frame_scale").is_none());
            assert!(packet.get("_intrinsic_frame_offset").is_none());
        }
        assert!(source.effective["primitive_extra"]
            .get("_intrinsic_frame_scale")
            .is_none());
        assert_mesh_identity_pose([1.0; 3], offset);
    }
}

#[test]
fn mesh_identity_metadata_omission_does_not_erase_authored_nonidentity_scale() {
    let (assets, _asset) = mesh_identity_assets();
    for scale in [[0.5, 2.0, 1.5], [1.0 + f64::EPSILON, 1.0, 1.0]] {
        let spec = SourceSpec::new(SourceInput::Mesh {
            asset_id: "mesh-identity".into(),
            scale,
            offset: [0.5, -0.25, 0.75],
        });
        let source = resolve_source_with_assets(&spec, &assets).unwrap();
        assert_eq!(
            source.primitive_packet()["_intrinsic_frame_scale"],
            json!(scale)
        );
        assert_eq!(
            source.legacy_packet().unwrap()["_intrinsic_frame_scale"],
            json!(scale)
        );
        assert_mesh_identity_pose(scale, [0.5, -0.25, 0.75]);
    }
}

#[test]
fn derived_pose_refuses_f32_bound_overflow_without_rebuilding_source_rows() {
    let source = resolve_source(&SourceSpec::new(SourceInput::Analytic {
        primitive_kind: super::super::AnalyticKind::Box,
        half_extents: [1e38; 3],
        shape_param: 0.0,
    }))
    .expect("the initial bounds fit f32");
    let mut pose = super::super::identity_matrix();
    for i in 0..3 {
        pose[i * 5] = 4.0;
    }
    assert_eq!(source.with_matrix(pose).unwrap_err().code, "NUMBER_RANGE");
    pose = super::super::identity_matrix();
    pose[12] = 1.0;
    let moved = source.with_matrix(pose).expect("finite translated bounds");
    assert!(std::sync::Arc::ptr_eq(&source.rows, &moved.rows));
}

#[test]
fn lathe_helpers_preserve_independent_axis_and_bore_decisions() {
    assert_eq!(
        query(SourceQuery::LatheDefaultBore {
            radii: vec![0.0, 1.0, 3.0, 0.0]
        })
        .unwrap(),
        json!(0.5)
    );
    assert_eq!(
        query(SourceQuery::LatheDefaultBore {
            radii: vec![0.0, 0.0]
        })
        .unwrap(),
        json!(0.1)
    );
    assert_eq!(
        query(SourceQuery::LatheOpeningSpan {
            radii: vec![1.0; 4]
        })
        .unwrap(),
        json!(3)
    );
    assert_eq!(
        lathe::right_half(&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]).unwrap(),
        [[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]]
    );
    for (angle, expected) in [
        (1.0, "all"),
        (4.0, "rims"),
        (6.0, "fading"),
        (std::f64::consts::TAU, "none"),
    ] {
        assert_eq!(
            query(SourceQuery::LatheSideRoundingState { angle }).unwrap(),
            json!(expected)
        );
    }
}

#[test]
fn native_curve_halving_preserves_two_dimensional_coordinates() {
    let (segments, dimension) = curve_points::dynamic_segments(vec![[
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![2.0, 0.0],
        vec![3.0, 0.0],
    ]])
    .unwrap();
    assert_eq!(dimension, 2);
    let (halves, radii) = curve_points::halved(&segments, None, false).unwrap();
    assert_eq!(halves.len(), 2);
    assert_eq!(halves[0][0], [0.0, 0.0, 0.0]);
    assert_eq!(halves[0][3], [1.5, 0.0, 0.0]);
    assert_eq!(halves[1][0], [1.5, 0.0, 0.0]);
    assert_eq!(halves[1][3], [3.0, 0.0, 0.0]);
    assert!(radii.is_none());
}

#[test]
fn infill_host_view_preserves_cleared_shape_edge_controls() {
    let input = serde_json::from_value(json!({
        "kind":"INFILL","half_extents":[1.0,1.0,1.0],"cell_size":[1.0,1.0,1.0],"wall":0.1
    }))
    .unwrap();
    let mut spec = SourceSpec::new(input);
    spec.controls.rounding = 0.2;
    spec.controls.bevel = 0.3;
    spec.controls.chamfer_smooth = 0.4;
    spec.controls.bevel_chamfer_smooth = 0.5;
    let source = resolve_source(&spec).unwrap();
    let host = source.legacy_packet().unwrap();
    for key in [
        "rounding",
        "bevel",
        "chamfer_smooth",
        "bevel_chamfer_smooth",
    ] {
        assert_eq!(host[key], json!(0.0), "{key}");
    }
}

#[test]
fn radial_profile_frame_roundtrip_keeps_the_height_axis() {
    let flat = query(SourceQuery::PlaneFrameToFlat {
        frame: Some([
            [1.0, 2.0, 3.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ]),
        revolve: true,
    })
    .unwrap();
    let matrix = serde_json::from_value(flat).unwrap();
    assert_eq!(
        query(SourceQuery::PlaneFrameFromFlat {
            matrix: Some(matrix),
            revolve: true
        })
        .unwrap(),
        json!([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    );
    assert!(query(SourceQuery::PlaneFrameFromFlat {
        matrix: Some(super::super::identity_matrix()),
        revolve: true
    })
    .unwrap()
    .is_null());
}

#[test]
fn extracted_curves_project_directly_into_the_supplied_three_row_frame() {
    let a = [10.0, 20.0, 30.0];
    let b = [10.0, 20.0, 34.0];
    let spline = ExtractedSpline::Bezier {
        points: vec![a, b],
        handles_in: vec![a, b],
        handles_out: vec![a, b],
        radii: vec![],
        cyclic: false,
    };
    let answer = query(SourceQuery::ExtractCurve {
        splines: vec![spline],
        three_dimensional: false,
        profile_xz: false,
        plane: None,
        projection: Some([a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    })
    .unwrap();
    assert_eq!(
        answer[0]["segments"],
        json!([[[0.0, 0.0], [0.0, 0.0], [4.0, 0.0], [4.0, 0.0]]])
    );
}

#[test]
fn one_active_curve_ignores_empty_splines_but_refuses_disconnected_parts() {
    let empty = ExtractedSpline::Poly {
        points: vec![],
        radii: vec![],
        cyclic: false,
    };
    let active = ExtractedSpline::Poly {
        points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        radii: vec![],
        cyclic: false,
    };
    let make = |splines| {
        SourceSpec::new(SourceInput::Curve {
            splines,
            body: CurveBody::Tube,
            depth: 1.0,
            radius: 0.1,
            angle: std::f64::consts::TAU,
        })
    };
    let source = resolve_source(&make(vec![empty.clone(), active.clone(), empty])).unwrap();
    assert_eq!(source.path.as_ref().unwrap().segments.len(), 1);
    assert!(!source.rows.is_empty());
    assert_eq!(
        resolve_source(&make(vec![active.clone(), active]))
            .unwrap_err()
            .code,
        "UNSUPPORTED_MULTIPART_SOURCE"
    );
}

#[test]
fn mix_field_dimensions_and_frame_are_resolved_without_geometry_assets() {
    let mut matrix = super::super::identity_matrix();
    matrix[12] = 3.0;
    let answer = query(SourceQuery::MixField {
        primitive_kind: "TORUS".into(),
        matrix,
        half_extents: [9.0; 3],
        rounding: 0.1,
        shape_param: 0.0,
        major_radius: 1.2,
        minor_radius: 0.3,
    })
    .unwrap();
    assert_eq!(
        answer["field_type"],
        json!(eas3l_schema::primitives::PRIM_TORUS)
    );
    assert_eq!(answer["field_half_extents"], json!([1.5, 0.3, 1.5]));
    assert_eq!(answer["field_inv_matrix"][12], json!(-3.0));
    assert_eq!(answer["field_min_scale"], json!(1.0));
}

#[test]
fn checked_curve_owner_is_shared_by_pose_and_irrelevant_ngon_controls() {
    let source = resolve_source(&SourceSpec::new(SourceInput::Ngon {
        points: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        radii: vec![0.1; 4],
        profiles: vec![],
        smooths: vec![],
        half_depth: 1.0,
    }))
    .unwrap();
    let checked = source.checked_curve().unwrap();
    assert!(std::sync::Arc::ptr_eq(&source.rows, checked.gpu_rows()));
    let mut matrix = super::super::identity_matrix();
    matrix[12] = 3.0;
    let moved = source.with_matrix(matrix).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &checked,
        &moved.checked_curve().unwrap()
    ));
    assert!(std::sync::Arc::ptr_eq(&source.rows, &moved.rows));
    checked
        .validate_context(&moved.primitive, moved.spline.as_ref().unwrap())
        .unwrap();
    let controls = SourceControls {
        rounding: 0.2,
        profile: 6.0,
        ..Default::default()
    };
    let recapped = source.with_controls(controls).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &checked,
        &recapped.checked_curve().unwrap()
    ));
    assert_eq!(recapped.primitive.rounding, 0.2f32);
}

#[test]
fn row_affecting_controls_replace_the_checked_owner_and_keep_the_built_path() {
    let source = resolve_source(&SourceSpec::new(SourceInput::Outline {
        path: PathSpec {
            points: vec![
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ],
            kinds: vec![1; 4],
            cyclic: true,
            ..Default::default()
        },
        depth: 1.0,
    }))
    .unwrap();
    let old = source.checked_curve().unwrap();
    let controls = SourceControls {
        rounding: 0.2,
        ..Default::default()
    };
    let rounded = source.with_controls(controls.clone()).unwrap();
    let checked = rounded.checked_curve().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&old, &checked));
    assert!(std::sync::Arc::ptr_eq(
        source.path.as_ref().unwrap(),
        rounded.path.as_ref().unwrap()
    ));
    assert_ne!(source.rows.as_ref(), rounded.rows.as_ref());
    assert!(matches!(
        old.validate_context(&rounded.primitive, rounded.spline.as_ref().unwrap()),
        Err(eas3l_compile::curve::CurveCheckError::CacheMismatch(_))
    ));
    let unchanged = rounded.with_controls(controls).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &checked,
        &unchanged.checked_curve().unwrap()
    ));
    assert!(std::sync::Arc::ptr_eq(&rounded.rows, &unchanged.rows));
}

#[test]
fn screw_source_shares_admitted_gpu_and_original_cpu_descriptor_owners() {
    let source = resolve_source(&SourceSpec::new(SourceInput::Screw {
        core_radius: 1.0,
        thread_depth: 0.1,
        pitch: 0.3,
        length: 1.0,
        bevel: 0.05,
        thread_profile: ThreadProfile::Triangle,
        left_handed: false,
        centered: true,
    }))
    .unwrap();
    let checked = source.checked_curve().unwrap();
    let cpu = source.cpu_rows.as_ref().unwrap();
    assert!(std::sync::Arc::ptr_eq(&source.rows, checked.gpu_rows()));
    assert!(std::sync::Arc::ptr_eq(
        cpu,
        checked.screw_cpu_rows().unwrap()
    ));
    assert!(cpu.iter().zip(source.rows.iter()).any(|(cpu, gpu)| cpu
        .iter()
        .zip(gpu)
        .any(|(a, b)| a.to_bits() != f64::from(*b).to_bits())));
}

#[test]
fn empty_curve_sources_keep_kind_correct_empty_splines_and_checked_owners() {
    let empty = PathSpec::default();
    let inputs = vec![
        SourceInput::Tube {
            path: empty.clone(),
            radius: 0.2,
        },
        SourceInput::Outline {
            path: empty.clone(),
            depth: 1.0,
        },
        SourceInput::Lathe {
            path: empty.clone(),
            source: LatheSource::Points,
            section: SectionSpec::default(),
            radius: 0.2,
            major_radius: 0.7,
            angle: std::f64::consts::TAU,
            legacy_hollow: None,
        },
        SourceInput::Rail {
            path: empty,
            section: SectionSpec::default(),
            radius: 0.2,
            twists: [0.0; 2],
        },
        SourceInput::Text {
            contours: vec![],
            half_depth: 1.0,
        },
        SourceInput::Ngon {
            points: vec![],
            radii: vec![],
            profiles: vec![],
            smooths: vec![],
            half_depth: 1.0,
        },
        SourceInput::Curve {
            splines: vec![],
            body: CurveBody::Tube,
            depth: 1.0,
            radius: 0.2,
            angle: std::f64::consts::TAU,
        },
    ];
    for input in inputs {
        let source = resolve_source(&SourceSpec::new(input)).unwrap();
        assert!(eas3l_compile::curve::is_curve_primitive(
            source.primitive.prim_type
        ));
        let spline = source.spline.as_ref().expect("explicit empty spline");
        let checked = source
            .checked_curve()
            .expect("admitted explicit empty source");
        checked.validate_context(&source.primitive, spline).unwrap();
        assert!(source.rows.is_empty());
        assert!(std::sync::Arc::ptr_eq(&source.rows, checked.gpu_rows()));
    }
}

#[test]
fn lathe_open_bore_returns_only_signed_endpoint_writes_with_whole_path_sizing() {
    for (radii, expected) in [
        (vec![], json!([])),
        (vec![0.0], json!([])),
        (vec![0.0, 0.0], json!([[0, 0.1], [1, 0.1]])),
        (vec![0.0, 2.0, 0.0], json!([[0, 0.7], [2, 0.7]])),
        (vec![0.0, -10.0, -2.0, -0.0], json!([[0, 1.0], [3, 1.0]])),
        (vec![1.0, 10.0, 2.0, 0.0], json!([[3, 1.0]])),
        (vec![0.0, 10.0, 0.0, 2.0, 0.0], json!([[0, 1.0], [4, 1.0]])),
        (vec![2.0, 0.0, -3.0], json!([])),
    ] {
        let original = radii.clone();
        assert_eq!(
            query(SourceQuery::LatheOpenBore {
                radii: radii.clone()
            })
            .unwrap(),
            expected
        );
        assert_eq!(radii, original, "native query never mutates source points");
    }
    // Distances passed to the pre-existing default query retain their clamp-
    // at-zero contract. The new edit query first takes signed coordinates' abs.
    assert_eq!(lathe::default_bore(&[0.0, -2.0, 10.0, 0.0]).unwrap(), 3.5);
    assert_eq!(lathe::default_bore(&[-3.0, -2.0]).unwrap(), 0.1);
    assert_eq!(lathe::default_bore(&[0.0, 10.0, 2.0, 0.0]).unwrap(), 1.0);
}

#[test]
fn lathe_open_bore_uses_inclusive_native_axis_threshold() {
    let axis = 1e-6f64;
    assert_eq!(
        lathe::open_bore(&[-axis, 2.0, axis]).unwrap(),
        vec![(0, 0.7), (2, 0.7)]
    );
    assert!(lathe::open_bore(&[-axis.next_up(), 2.0, axis.next_up()])
        .unwrap()
        .is_empty());
    assert_eq!(
        lathe::open_bore(&[-axis.next_down(), 2.0, axis.next_up()]).unwrap(),
        vec![(0, 0.7)]
    );
    assert_eq!(lathe::default_bore(&[axis, 0.0]).unwrap(), 0.1);
    assert_eq!(
        lathe::default_bore(&[axis.next_up(), 0.0]).unwrap(),
        0.35 * axis.next_up()
    );
}

#[test]
fn lathe_bore_queries_validate_all_values_and_budget_before_reply() {
    for radii in [
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![0.0, f64::NEG_INFINITY, 0.0],
    ] {
        assert_eq!(
            lathe::open_bore(&radii).unwrap_err().code,
            "NONFINITE_NUMBER"
        );
        assert_eq!(
            lathe::default_bore(&radii).unwrap_err().code,
            "NONFINITE_NUMBER"
        );
    }
    let at_limit = vec![0.0; 65536];
    assert_eq!(
        lathe::open_bore(&at_limit).unwrap(),
        vec![(0, 0.1), (65535, 0.1)]
    );
    let over_limit = vec![0.0; 65537];
    assert_eq!(lathe::open_bore(&over_limit).unwrap_err().code, "CAPACITY");
    assert_eq!(
        lathe::default_bore(&over_limit).unwrap_err().code,
        "CAPACITY"
    );
}
