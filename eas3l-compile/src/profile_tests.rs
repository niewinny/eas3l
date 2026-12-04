use super::*;
use eas3l_model::profile::{ProfileBoundaryLoop, ProfileBoundarySpan, ProfileOrigin};

fn node(id: &str, op: ProfileOp) -> ProfileInstruction {
    ProfileInstruction {
        id: id.into(),
        source_ids: vec![format!("source:{id}")],
        op,
    }
}

fn circle(id: &str, center: [f64; 2], radius: f64) -> ProfileInstruction {
    node(id, ProfileOp::Circle { center, radius })
}

fn join(id: &str, boolean: ProfileBoolean, a: u32, b: u32, width: f64) -> ProfileInstruction {
    node(
        id,
        ProfileOp::Combine {
            boolean,
            a,
            b,
            width,
        },
    )
}

fn program(instructions: Vec<ProfileInstruction>) -> ProfileProgramV1 {
    let slot = instructions.len() - 1;
    let id = instructions[slot].id.clone();
    ProfileProgramV1::new("mm", instructions, slot as u32, id)
}

fn extrusion() -> ProfileExtrusion {
    ProfileExtrusion {
        units_to_model: 1.0,
        depth: 2.0,
        offset: 0.0,
        cap_rounding: 0.0,
        cap_profile: 0,
        cap_smooth: 0.0,
    }
}

fn plan(source: &ProfileProgramV1) -> Arc<ProfilePlan> {
    ProfilePlan::extrude(&CheckedProfileProgram::import(source).unwrap(), extrusion()).unwrap()
}

#[test]
fn profile_content_keys_keep_original_bits_lift_and_provenance() {
    let source = program(vec![circle("A", [0.0; 2], 1.0)]);
    let key = plan(&source).content_key();
    assert_eq!(key, plan(&source.clone()).content_key());

    let mut signed_zero = source.clone();
    let ProfileOp::Circle { center, .. } = &mut signed_zero.instructions[0].op else {
        unreachable!()
    };
    center[0] = -0.0;
    assert_eq!(source, signed_zero); // Ordinary float equality hides this edit.
    assert_ne!(key, plan(&signed_zero).content_key());

    let mut provenance = source.clone();
    provenance.origin = Some(ProfileOrigin {
        document_id: "saved-document".into(),
        revision: 3,
        authoring_output_id: "authored-output".into(),
    });
    assert_ne!(key, plan(&provenance).content_key());
    let mut names = source.clone();
    names.instructions[0].source_ids = vec!["a".into(), "bc".into()];
    let mut other_names = names.clone();
    other_names.instructions[0].source_ids = vec!["ab".into(), "c".into()];
    assert_ne!(plan(&names).content_key(), plan(&other_names).content_key());

    let checked = CheckedProfileProgram::import(&source).unwrap();
    for changed in [
        ProfileExtrusion {
            units_to_model: 2.0,
            ..extrusion()
        },
        ProfileExtrusion {
            depth: 3.0,
            ..extrusion()
        },
        ProfileExtrusion {
            offset: -0.0,
            ..extrusion()
        },
        ProfileExtrusion {
            cap_rounding: 0.1,
            ..extrusion()
        },
    ] {
        assert_ne!(
            key,
            ProfilePlan::extrude(&checked, changed)
                .unwrap()
                .content_key()
        );
    }
}

/// A shaped rim (a sketch solid's Cap Rounding Shape) has its own key, its
/// Smooth reaches the payload in model units, and a Round one keeps the key it had.
#[test]
fn shaped_rims_key_scale_and_leave_round_ones_as_they_were() {
    let source = program(vec![circle("A", [0.0; 2], 1.0)]);
    let checked = CheckedProfileProgram::import(&source).unwrap();
    let rounded = ProfileExtrusion {
        units_to_model: 0.5,
        cap_rounding: 0.4,
        ..extrusion()
    };
    let round = ProfilePlan::extrude(&checked, rounded).unwrap();
    let chamfer = ProfilePlan::extrude(
        &checked,
        ProfileExtrusion {
            cap_profile: 1,
            cap_smooth: 0.1,
            ..rounded
        },
    )
    .unwrap();
    let steps = ProfilePlan::extrude(
        &checked,
        ProfileExtrusion {
            cap_profile: 37,
            cap_smooth: 0.1,
            ..rounded
        },
    )
    .unwrap();
    let keys = [
        round.content_key(),
        chamfer.content_key(),
        steps.content_key(),
    ];
    assert_ne!(keys[0], keys[1]);
    assert_ne!(keys[1], keys[2]);
    let slab = chamfer.payload().extrusion().unwrap();
    assert_eq!(slab.cap_profile(), 1.0);
    assert_eq!(
        slab.cap_smooth(),
        0.05,
        "the Smooth scales as the rounding does"
    );
    assert_eq!(slab.cap_rounding(), 0.2);
    assert_eq!(round.payload().extrusion().unwrap().cap_profile(), 0.0);
    assert!(ProfilePlan::extrude(
        &checked,
        ProfileExtrusion {
            cap_profile: 20,
            ..rounded
        }
    )
    .is_err());
}

#[test]
fn equal_scene_hints_and_equal_f32_widths_keep_distinct_profile_content_keys() {
    let circle_source = program(vec![circle("A", [0.0; 2], 1.0)]);
    let box_source = program(vec![node(
        "A",
        ProfileOp::Box {
            center: [0.0; 2],
            half_extents: [1.0; 2],
        },
    )]);
    let circle_plan = plan(&circle_source);
    let box_plan = plan(&box_source);
    assert_eq!(circle_plan.center(), box_plan.center());
    assert_eq!(circle_plan.support(), box_plan.support());
    assert_ne!(circle_plan.content_key(), box_plan.content_key());

    let smooth = |width| {
        program(vec![
            circle("A", [0.0; 2], 1.0),
            circle("B", [0.0; 2], 1.0),
            join("C", ProfileBoolean::SmoothUnion, 0, 1, width),
        ])
    };
    let a = 0.5;
    let b = 0.5 + 2.0_f64.powi(-26);
    assert_eq!((a as f32).to_bits(), (b as f32).to_bits());
    assert_ne!(
        plan(&smooth(a)).content_key(),
        plan(&smooth(b)).content_key()
    );
}

fn empty(id: &str) -> ProfileInstruction {
    node(
        id,
        ProfileOp::Boundary {
            loops: vec![],
            operation_id: id.into(),
        },
    )
}

fn profile_chain(source: ProfileProgramV1) -> crate::ir::RawChainDelta {
    use crate::ir::*;
    RawChainDelta {
        base: ObjectId(11),
        kind: ChainKind::Standalone,
        content_hash: 0,
        prims: vec![RawPrim {
            obj: ObjectId(11),
            prim_type: eas3l_schema::primitives::PRIM_PROFILE,
            world_matrix: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            bbox_center: [123.; 3],
            half_extents: [77.; 3],
            rounding: 0.,
            profile: 0.,
            chamfer_smooth: 0.,
            shape_param: 0.,
            bevel: 0.,
            bevel_profile: 0.,
            bevel_chamfer_smooth: 0.,
            min_scale_unused: 0.,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.,
            material_color: [0.2, 0.4, 0.8],
            material_blend: 1.,
            material_mix: 0.,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }],
        modifiers: vec![],
        modifier_ranges: vec![],
        scopes: vec![],
        curve_splines: vec![],
        profile_sources: vec![eas3l_model::profile::RawProfileSource {
            prim_index: 0,
            program: source,
            units_to_model: 1.,
            lift: eas3l_model::profile::ProfileLift::Extrusion {
                depth: 2.,
                offset: -1.,
                cap_rounding: 0.,
                cap_profile: 0,
                cap_smooth: 0.0,
            },
        }],
        object_names: vec![ObjectId(11)],
        mix: None,
    }
}

fn cpu_profile(raw: &crate::ir::RawChainDelta) -> crate::cpu::CompiledCpuChain {
    crate::cpu::compile_chain(
        raw,
        crate::cpu::CpuCompileOptions::default(),
        crate::cpu::CpuInputs::default(),
    )
    .unwrap()
}

fn source_join(source: i32, target: i32, operation: i32) -> eas3l_model::RawModifier {
    eas3l_model::RawModifier {
        source_idx: source,
        target_idx: target,
        operation,
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        ..Default::default()
    }
}

fn append_profile(raw: &mut crate::ir::RawChainDelta, program: ProfileProgramV1) {
    let index = raw.prims.len();
    let mut primitive = raw.prims[0].clone();
    primitive.obj = crate::ir::ObjectId(11 + index as u32);
    raw.prims.push(primitive);
    let mut source = raw.profile_sources[0].clone();
    source.prim_index = index as u32;
    source.program = program;
    raw.profile_sources.push(source);
}

fn full_array(count: i32, blend: f32, offset: [f32; 3]) -> eas3l_model::RawModifier {
    eas3l_model::RawModifier {
        source_idx: 0,
        target_idx: -1,
        modifier_type: eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32,
        blend,
        slot_entry: Some(crate::ir::PrimMirrorEntry {
            flags: count,
            axis_x: [offset[0], offset[1], offset[2], 0.],
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn flat_compilation_lifts_the_selected_phi_once_and_retains_one_owner() {
    let source = program(vec![
        circle("outer", [0.; 2], 2.),
        circle("inner", [0.; 2], 1.),
        join("ring", ProfileBoolean::Difference, 0, 1, 0.),
    ]);
    let raw = profile_chain(source);
    let chain = crate::build_chain(&raw);
    assert!(
        chain.cap_violation().is_none(),
        "{:?}",
        chain.cap_violation()
    );
    assert_eq!(chain.prims.len(), 1);
    assert_eq!(chain.reg_peak, 2);
    assert_eq!(chain.pt_peak, 1);
    assert_eq!(
        chain
            .instructions
            .iter()
            .map(|e| e.op_type)
            .collect::<Vec<_>>(),
        [27, 27, 28, 29]
    );
    assert!(chain.curve_verts.is_empty());
    assert_eq!(chain.bounds.occurrences.len(), 1);
    assert_eq!(chain.bounds.occurrences[0].instruction_index, 3);
    assert!(!chain.influence_culling_enabled());
    crate::cpu::validate_compiled_tape(&chain).unwrap();
    let compiled = cpu_profile(&raw);
    // Capping each circle before Difference would return1 here. The final
    // uncapped Phi is+1 and the slab distance is+1: the correct result is√2.
    assert_eq!(
        compiled
            .evaluator
            .try_evaluate_single_exact([0., 0., 2.])
            .unwrap(),
        2_f64.sqrt()
    );
    assert_eq!(
        compiled
            .evaluator
            .try_evaluate_single_exact([1.5, 0., 0.])
            .unwrap(),
        -0.5
    );
    let colors = compiled
        .evaluator
        .try_evaluate_colors(&[[1.5, 0., 0.]], &[[0.2, 0.4, 0.8]], &[1.])
        .unwrap();
    assert_eq!(&colors[0][..3], &[0.2, 0.4, 0.8]);
}

#[test]
fn semantic_tiny_width_and_nondyadic_geometry_survive_cpu_conversion() {
    let mut raw = profile_chain(program(vec![
        circle("A", [0.; 2], 1.),
        circle("B", [0.; 2], 1.),
        join("soft", ProfileBoolean::SmoothUnion, 0, 1, 1e-300),
    ]));
    let chain = crate::build_chain(&raw);
    assert_eq!(chain.instructions[2].blend, 0.0);
    assert_eq!(
        cpu_profile(&raw)
            .evaluator
            .try_evaluate_single_exact([1., 0., 0.])
            .unwrap(),
        -2.5e-301
    );
    raw.profile_sources[0].program = program(vec![circle("C", [0.1, -0.3], 1. + 2_f64.powi(-40))]);
    raw.prims[0].world_matrix[12] = 10.1;
    let cpu = cpu_profile(&raw);
    let point: [f64; 3] = [10.1 + 0.1 + 1., -0.3, 0.];
    // A narrowed owner center would produce errors near1e-8 rather than this
    // actual f64 point/inverse arithmetic. Compare to its independent source.
    let expected = ((point[0] - 10.1) - 0.1).hypot(point[1] + 0.3) - (1. + 2_f64.powi(-40));
    let actual = cpu.evaluator.try_evaluate_single_exact(point).unwrap();
    // Inverse composition/recentering changes f64 association (two rounded
    // subtractions versus one translation). Two unit-radius ulps cover that
    // explicit arithmetic; f32 center/radius narrowing is orders larger.
    assert!((actual - expected).abs() <= 2. * f64::EPSILON);
    raw.base = crate::ir::ObjectId(999); // No main-object LOCAL presentation.
    let world = cpu_profile(&raw)
        .evaluator
        .try_evaluate_single_exact(point)
        .unwrap();
    assert!((world - expected).abs() <= 2. * f64::EPSILON);
}

#[test]
fn units_pose_local_authority_and_conservative_support_are_coherent() {
    let mut raw = profile_chain(program(vec![circle("A", [2., -3.], 4.)]));
    raw.profile_sources[0].units_to_model = 0.001;
    raw.profile_sources[0].lift = eas3l_model::profile::ProfileLift::Extrusion {
        depth: 6.,
        offset: 10.,
        cap_rounding: 1.,
        cap_profile: 0,
        cap_smooth: 0.0,
    };
    raw.prims[0].world_matrix = [
        0., 1., 0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 10., 20., 30., 1.,
    ];
    let chain = crate::build_chain(&raw);
    assert!(matches!(
        chain.local_shadow,
        Some(crate::local::LocalShadow::Built(_))
    ));
    let cpu = cpu_profile(&raw);
    let expected = eas3l_sdf::field2::extrusion_distance(-0.004, 0.013, 0.006, 0.01, 0.001);
    let actual = cpu
        .evaluator
        .try_evaluate_single_exact([10.013, 20.002, 29.997])
        .unwrap();
    assert!((actual - expected).abs() < 2e-15, "{actual} vs{expected}");
    let bounds = cpu.bounds.unwrap();
    for point in [
        [10.01, 20.002, 29.997],
        [10.016, 20.002, 29.997],
        [10.013, 20.006, 29.997],
    ] {
        assert!((0..3).all(|i| point[i] >= bounds[0][i] && point[i] <= bounds[1][i]));
    }
    let mut activated = chain.clone();
    crate::local::activate_local_geometry(&mut activated).unwrap();
    assert!(!activated.influence_culling_enabled());
}

#[test]
fn true_profile_dag_liveness_is_shared_with_nested_complete_arrays() {
    let source = program(vec![
        circle("A", [0.; 2], 0.5),
        circle("B", [0.25, 0.], 0.5),
        join("C", ProfileBoolean::Union, 0, 1, 0.),
        join("D", ProfileBoolean::Intersection, 0, 2, 0.),
        join("E", ProfileBoolean::Union, 1, 3, 0.),
    ]);
    let mut raw = profile_chain(source);
    raw.modifiers = vec![
        full_array(2, 0., [2., 0., 0.]),
        full_array(3, 0., [0., 2., 0.]),
    ];
    let chain = crate::build_chain(&raw);
    assert_eq!(chain.prims.len(), 1);
    assert_eq!(
        chain.profile_plans[0].as_ref().unwrap().demand().registers,
        3
    );
    assert!(chain.reg_peak >= 4);
    assert_eq!(chain.bounds.occurrences.len(), 6);
    assert_eq!(chain.bounds.occurrences[0].copy_path, [(1, 0), (0, 0)]);
    crate::cpu::validate_compiled_tape(&chain).unwrap();
    let repeated = cpu_profile(&raw);
    let mut one = raw.clone();
    one.modifiers.clear();
    let child = cpu_profile(&one);
    for point in [[0.; 3], [2.25, 4., 0.], [1.1, 3.1, 0.3], [8., -2., 2.]] {
        let mut expected = f64::INFINITY;
        for y in 0..3 {
            for x in 0..2 {
                expected = expected.min(
                    child
                        .evaluator
                        .try_evaluate_single_exact([
                            point[0] - 2. * x as f64,
                            point[1] - 2. * y as f64,
                            point[2],
                        ])
                        .unwrap(),
                );
            }
        }
        assert_eq!(
            repeated.evaluator.try_evaluate_single_exact(point).unwrap(),
            expected
        );
    }
}

#[test]
fn symmetric_arrays_refuse_when_retained_results_plus_phi_demand_exceed_registers() {
    let source = program(vec![
        circle("A", [0.; 2], 0.5),
        circle("B", [0.2, 0.], 0.5),
        join("C", ProfileBoolean::Union, 0, 1, 0.),
        join("D", ProfileBoolean::Intersection, 0, 2, 0.),
        join("E", ProfileBoolean::Union, 1, 3, 0.),
    ]);
    let mut raw = profile_chain(source);
    raw.modifiers = vec![full_array(14, 0.2, [1., 0., 0.])];
    assert_eq!(crate::build_chain(&raw).reg_peak, 16);
    cpu_profile(&raw);
    raw.modifiers[0].slot_entry.as_mut().unwrap().flags = 15;
    let refused = crate::build_chain(&raw);
    assert!(refused.truncated);
    assert!(
        refused.instructions.is_empty()
            && refused.mirror_slots.is_empty()
            && refused.scopes.is_empty()
    );
    assert!(crate::cpu::prepare_chain(&raw, Default::default()).is_err());
}

#[test]
fn known_empty_is_reduced_through_the_entire_3d_expression_after_validation() {
    for operation in 0..6 {
        let mut raw = profile_chain(program(vec![empty("void")]));
        append_profile(&mut raw, program(vec![circle("finite", [0.; 2], 1.)]));
        raw.modifiers.push(source_join(0, 1, operation));
        raw.modifiers[0].blend = 0.2;
        let cpu = cpu_profile(&raw);
        if matches!(operation, 0 | 3) {
            assert!(cpu.bounds.is_some());
            assert_eq!(
                cpu.evaluator.try_evaluate_single_exact([0.; 3]).unwrap(),
                -1.
            );
        } else {
            crate::cpu::validate_compiled_tape(&crate::build_chain(&raw)).unwrap();
            assert!(cpu.bounds.is_none());
            assert!(cpu.evaluator.is_known_empty());
            assert_eq!(
                cpu.evaluator
                    .try_evaluate_single_exact([f64::MAX; 3])
                    .unwrap(),
                f64::INFINITY
            );
            assert_eq!(
                cpu.evaluator
                    .try_gradient(&[[0.; 3]], 1e-4)
                    .unwrap_err()
                    .code(),
                "NO_SURFACE"
            );
            assert!(cpu
                .evaluator
                .try_evaluate_single_exact([f64::NAN, 0., 0.])
                .is_err());
        }
    }
    let mut raw = profile_chain(program(vec![empty("void")]));
    append_profile(&mut raw, program(vec![circle("finite", [0.; 2], 1.)]));
    raw.modifiers = vec![source_join(0, 1, 0), source_join(1, 0, 0)];
    let refused = crate::build_chain(&raw);
    assert_eq!(refused.profile_error.unwrap().code, "PROFILE_SOURCE_GRAPH");
    raw.modifiers.clear();
    raw.profile_sources[1].program.version = 999;
    let refused = crate::build_chain(&raw);
    assert_eq!(refused.profile_error.unwrap().code, "PROFILE_FORMAT");
}

#[test]
fn source_attachments_cached_authority_and_owner_geometry_are_strict() {
    let raw = profile_chain(program(vec![circle("A", [0.; 2], 1.)]));
    let prepared = crate::cpu::prepare_chain(&raw, Default::default()).unwrap();
    let plans = prepared.checked_profiles().to_vec();
    let cached =
        crate::cpu::prepare_chain_with_checked_sources(&raw, Default::default(), &[], &plans)
            .unwrap();
    assert!(Arc::ptr_eq(
        plans[0].as_ref().unwrap(),
        cached.checked_profiles()[0].as_ref().unwrap()
    ));
    for mutate in [
        |r: &mut crate::ir::RawChainDelta| {
            r.profile_sources.clear();
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.profile_sources.push(r.profile_sources[0].clone());
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.prims[0].rounding = 0.1;
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.prims[0].curve_plane_matrix = Some(r.prims[0].world_matrix);
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.prims[0].world_matrix[0] = 0.;
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.profile_sources[0].units_to_model = 2.;
        },
        |r: &mut crate::ir::RawChainDelta| {
            r.profile_sources[0].program.instructions[0].id = "other".into();
        },
    ] {
        let mut bad = raw.clone();
        mutate(&mut bad);
        assert!(matches!(
            crate::cpu::prepare_chain_with_checked_sources(&bad, Default::default(), &[], &plans),
            Err(crate::cpu::CpuCompileError::ProfileSource(_))
        ));
    }
    let mut unbounded = raw;
    unbounded.profile_sources[0].program = program(vec![node(
        "half",
        ProfileOp::HalfPlane {
            origin: [0.; 2],
            normal: [1., 0.],
        },
    )]);
    let Err(crate::cpu::CpuCompileError::ProfileSource(error)) =
        crate::cpu::prepare_chain(&unbounded, Default::default())
    else {
        panic!("unbounded input must refuse")
    };
    assert_eq!(error.code, "PROFILE_UNBOUNDED");
}

#[test]
fn semantic_width_bindings_cannot_authorize_a_different_encoded_operation() {
    let raw = profile_chain(program(vec![
        circle("A", [0.; 2], 1.),
        circle("B", [0.; 2], 1.),
        join("soft", ProfileBoolean::SmoothUnion, 0, 1, 1e-300),
    ]));
    let valid = crate::build_chain(&raw);
    for mutate in [
        |r: &mut crate::ir::ChainIR| {
            r.instructions[2].blend = 1.;
        },
        |r: &mut crate::ir::ChainIR| {
            r.instructions[2].idx = 4;
        },
        |r: &mut crate::ir::ChainIR| {
            r.profile_combine_bindings.clear();
        },
        |r: &mut crate::ir::ChainIR| {
            r.profile_combine_bindings
                .push(r.profile_combine_bindings[0]);
        },
        |r: &mut crate::ir::ChainIR| {
            r.profile_owner_inverses[0] = None;
        },
    ] {
        let mut bad = valid.clone();
        mutate(&mut bad);
        assert!(crate::cpu::validate_compiled_tape(&bad).is_err());
    }
}

#[test]
fn equal_f32_widths_cannot_alias_a_different_semantic_plan_step() {
    let delta = 2_f64.powi(-26);
    let width = 0.5 + delta;
    assert_eq!((width as f32).to_bits(), 0.5_f32.to_bits());
    let raw = profile_chain(program(vec![
        circle("A", [0.; 2], 1.),
        circle("B", [0.; 2], 1.),
        circle("C", [0.; 2], 1.),
        join("AB", ProfileBoolean::SmoothUnion, 0, 1, 0.5),
        join("ABC", ProfileBoolean::SmoothUnion, 3, 2, width),
    ]));
    let valid = crate::build_chain(&raw);
    assert_eq!(
        crate::cpu::validate_compiled_tape_with_profile_owners(&valid).unwrap(),
        std::collections::BTreeSet::from([0])
    );
    let mut reordered = valid.clone();
    reordered.profile_combine_bindings.reverse();
    crate::cpu::validate_compiled_tape(&reordered).unwrap();
    let cpu = cpu_profile(&raw);
    let a = -0.5 / 4.;
    let reach = (width - f64::abs(a)) / width;
    let expected = a - width * reach * reach / 4.;
    assert_eq!(
        cpu.evaluator
            .try_evaluate_single_exact([1., 0., 0.])
            .unwrap(),
        expected
    );

    let mut forged = valid;
    forged.profile_combine_bindings[0].plan_step = forged.profile_combine_bindings[1].plan_step;
    assert!(crate::cpu::validate_compiled_tape_with_profile_owners(&forged).is_err());
    // The former alias restored both widths to `width`. At Phi inputs0 its
    // field was-25*width/64 while decoded rows with0.5 give-25/128. This
    // exceeds the source plan's one-width quantization envelope delta/4.
    assert!(f64::abs(-25. * width / 64. + 25. / 128.) > delta / 4.);

    let tiny = profile_chain(program(vec![
        circle("tinyA", [0.; 2], 1.),
        circle("tinyB", [0.; 2], 1.),
        join("soft", ProfileBoolean::SmoothUnion, 0, 1, 1e-300),
    ]));
    assert_eq!(
        cpu_profile(&tiny)
            .evaluator
            .try_evaluate_single_exact([1., 0., 0.])
            .unwrap(),
        -2.5e-301
    );
}

#[test]
fn profile_plan_reads_cannot_reuse_an_overwritten_live_phi_value() {
    let raw = profile_chain(program(vec![
        circle("A", [-1., 0.], 1.),
        circle("B", [1., 0.], 1.),
        join("C", ProfileBoolean::Union, 0, 1, 0.),
        join("D", ProfileBoolean::Difference, 0, 2, 0.),
    ]));
    let valid = crate::build_chain(&raw);
    crate::cpu::validate_compiled_tape_with_profile_owners(&valid).unwrap();
    let a = valid.instructions[0].dst;
    assert_ne!(valid.instructions[2].dst, a); // A remains live through C.
    let mut forged = valid;
    forged.instructions[2].dst = a;
    forged.instructions[3].src_b = a;
    let error = crate::cpu::validate_compiled_tape_with_profile_owners(&forged).unwrap_err();
    assert!(error.to_string().contains("overwritten"), "{error}");
    let cpu = cpu_profile(&raw);
    assert_eq!(
        cpu.evaluator
            .try_evaluate_single_exact([2., 0., 0.])
            .unwrap(),
        2.
    );
    // A register-number-only verifier would instead evaluate |min(A,B)|=0
    // at this point, inventing a B zero outside the original A support.
}

#[test]
fn profile_validation_uses_the_selected_local_semantic_inverse() {
    let mut raw = profile_chain(program(vec![circle("A", [0.; 2], 1.)]));
    raw.prims[0].world_matrix[12] = 10.;
    let mut chain = crate::build_chain(&raw);
    crate::local::activate_local_geometry(&mut chain).unwrap();
    crate::cpu::validate_compiled_tape_with_profile_owners(&chain).unwrap();
    let Some(crate::local::LocalShadow::Built(local)) = chain.local_shadow.as_mut() else {
        panic!("LOCAL owner")
    };
    local.profile_owner_inverses[0].as_mut().unwrap()[0] = f64::NAN;
    assert!(chain.profile_owner_inverses[0]
        .as_ref()
        .unwrap()
        .iter()
        .all(|x| x.is_finite()));
    assert!(crate::cpu::validate_compiled_tape_with_profile_owners(&chain).is_err());
}

#[test]
fn cached_profile_source_identity_distinguishes_signed_zero() {
    let mut raw = profile_chain(program(vec![circle("A", [-0.0, 0.0], 1.)]));
    raw.profile_sources[0].lift = eas3l_model::profile::ProfileLift::Extrusion {
        depth: 2.,
        offset: -0.0,
        cap_rounding: 0.,
        cap_profile: 0,
        cap_smooth: 0.0,
    };
    let prepared = crate::cpu::prepare_chain(&raw, Default::default()).unwrap();
    let plans = prepared.checked_profiles().to_vec();
    let cached =
        crate::cpu::prepare_chain_with_checked_sources(&raw, Default::default(), &[], &plans)
            .unwrap();
    assert!(Arc::ptr_eq(
        plans[0].as_ref().unwrap(),
        cached.checked_profiles()[0].as_ref().unwrap()
    ));
    let mut changed = raw.clone();
    let ProfileOp::Circle { ref mut center, .. } =
        changed.profile_sources[0].program.instructions[0].op
    else {
        unreachable!()
    };
    center[0] = 0.;
    assert_eq!(
        changed.profile_sources[0].program,
        raw.profile_sources[0].program
    );
    assert!(crate::cpu::prepare_chain_with_checked_sources(
        &changed,
        Default::default(),
        &[],
        &plans
    )
    .is_err());
    let mut changed = raw.clone();
    let eas3l_model::profile::ProfileLift::Extrusion { ref mut offset, .. } =
        changed.profile_sources[0].lift
    else {
        unreachable!()
    };
    *offset = 0.;
    assert!(crate::cpu::prepare_chain_with_checked_sources(
        &changed,
        Default::default(),
        &[],
        &plans
    )
    .is_err());
    let ProfileOp::Circle { center, .. } =
        &plans[0].as_ref().unwrap().program().source().instructions[0].op
    else {
        unreachable!()
    };
    assert_eq!(center[0].to_bits(), (-0.0_f64).to_bits());
    let ProfilePlanLift::Extrusion(lift) = plans[0].as_ref().unwrap().lift() else {
        unreachable!()
    };
    assert_eq!(lift.offset.to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn complete_profile_instruction_and_point_budgets_include_each_replay() {
    let mut nodes = vec![circle("base", [0.; 2], 0.5)];
    let mut previous = 0;
    for i in 1..10 {
        nodes.push(circle(&format!("leaf{i}"), [i as f64 * 0.1, 0.], 0.5));
        let leaf = nodes.len() as u32 - 1;
        nodes.push(join(
            &format!("join{i}"),
            ProfileBoolean::Union,
            previous,
            leaf,
            0.,
        ));
        previous = nodes.len() as u32 - 1;
    }
    let mut raw = profile_chain(program(nodes));
    raw.modifiers = vec![full_array(178, 0., [2., 0., 0.])];
    let fits = crate::build_chain(&raw);
    assert_eq!(fits.instructions.len(), 4093);
    assert!(!fits.truncated);
    crate::cpu::validate_compiled_tape(&fits).unwrap();
    raw.modifiers[0].slot_entry.as_mut().unwrap().flags = 179;
    let refused = crate::build_chain(&raw);
    assert!(
        refused.truncated && refused.instructions.is_empty() && refused.mirror_slots.is_empty()
    );
    assert!(refused.profile_combine_bindings.is_empty());
    raw.modifiers = vec![full_array(1, 0., [1., 0., 0.]); 15];
    let fits = crate::build_chain(&raw);
    assert_eq!(fits.pt_peak, 16);
    assert!(!fits.truncated);
    raw.modifiers.push(full_array(1, 0., [1., 0., 0.]));
    let refused = crate::build_chain(&raw);
    assert!(refused.truncated && refused.instructions.is_empty() && refused.scopes.is_empty());
}

#[test]
fn finite_loft_under_array_retains_source_edges_after_slot_allocation() {
    let mut raw = profile_chain(program(vec![circle("A", [0.; 2], 1.)]));
    append_profile(&mut raw, program(vec![circle("B", [0.; 2], 0.3)]));
    let frame = |z| crate::ir::PrimMirrorEntry {
        origin: [0., 0., z, 0.],
        axis_x: [1., 0., 0., 0.],
        axis_y: [0., 1., 0., 0.],
        axis_z: [0., 0., 1., 0.],
        flags: 2,
        ..Default::default()
    };
    raw.modifiers.push(eas3l_model::RawModifier {
        source_idx: 0,
        target_idx: 1,
        modifier_type: eas3l_schema::modifiers::MOD_SWEEP as i32,
        slot_entry: Some(frame(-1.)),
        fence_entries: vec![frame(1.)],
        ..Default::default()
    });
    let child = cpu_profile(&raw);
    raw.modifiers.push(full_array(2, 0., [3., 0., 0.]));
    let repeated = cpu_profile(&raw);
    for point in [[0.7, 0., -0.7], [3.5, 0., 0.8], [2., 1., 0.], [6., 0., 0.]] {
        let expected = child
            .evaluator
            .try_evaluate_single_exact(point)
            .unwrap()
            .min(
                child
                    .evaluator
                    .try_evaluate_single_exact([point[0] - 3., point[1], point[2]])
                    .unwrap(),
            );
        assert_eq!(
            repeated.evaluator.try_evaluate_single_exact(point).unwrap(),
            expected
        );
    }
    raw.profile_sources[1].program = program(vec![empty("no-loft")]);
    let refused = crate::build_chain(&raw);
    assert_eq!(
        refused.profile_error.unwrap().code,
        "PROFILE_EMPTY_OPERATION"
    );
}

#[test]
fn raw_self_difference_and_disjoint_intersection_remain_ordinary_fields() {
    for source in [
        program(vec![
            circle("A", [0.; 2], 1.),
            join("A-A", ProfileBoolean::Difference, 0, 0, 0.),
        ]),
        program(vec![
            circle("A", [-2., 0.], 1.),
            circle("B", [2., 0.], 1.),
            join("disjoint", ProfileBoolean::Intersection, 0, 1, 0.),
        ]),
    ] {
        let cpu = cpu_profile(&profile_chain(source));
        assert!(!cpu.evaluator.is_known_empty());
        assert!(cpu.bounds.is_some());
        assert_eq!(
            cpu.evaluator.try_evaluate_single_exact([0.; 3]).unwrap(),
            1.
        );
    }
}

#[test]
fn all_six_flat_phi_combines_match_the_independent_uncentered_program_before_caps() {
    for boolean in [
        ProfileBoolean::Union,
        ProfileBoolean::Difference,
        ProfileBoolean::Intersection,
        ProfileBoolean::SmoothUnion,
        ProfileBoolean::SmoothDifference,
        ProfileBoolean::SmoothIntersection,
    ] {
        let soft = matches!(
            boolean,
            ProfileBoolean::SmoothUnion
                | ProfileBoolean::SmoothDifference
                | ProfileBoolean::SmoothIntersection
        );
        let source = program(vec![
            circle("A", [-0.5, 0.], 1.),
            circle("B", [0.5, 0.], 0.75),
            join("result", boolean, 0, 1, if soft { 0.25 } else { 0. }),
        ]);
        let checked = CheckedProfileProgram::import(&source).unwrap();
        let oracle = Program2::new(
            checked
                .numeric
                .iter()
                .enumerate()
                .map(|(i, op)| Instruction2 {
                    id: format!("oracle{i}"),
                    source_ids: vec![],
                    op: op.clone(),
                })
                .collect(),
            source.output_slot as usize,
        )
        .unwrap();
        let mut raw = profile_chain(source);
        raw.profile_sources[0].lift = eas3l_model::profile::ProfileLift::Extrusion {
            depth: 2.,
            offset: -1.,
            cap_rounding: 0.125,
            cap_profile: 0,
            cap_smooth: 0.0,
        };
        let cpu = cpu_profile(&raw);
        for point in [
            [0.; 3],
            [-0.75, 0.25, 0.5],
            [0.5, 0.1, 1.25],
            [2., -2., -2.],
            [-2., 0., 0.],
        ] {
            let phi = oracle.evaluate([point[0], point[1]]).unwrap();
            let expected = eas3l_sdf::field2::extrusion_distance(phi, point[2], 2., -1., 0.125);
            let actual = cpu.evaluator.try_evaluate_single_exact(point).unwrap();
            assert!(
                (actual - expected).abs() <= 3e-15,
                "{boolean:?} {point:?}: {actual} vs{expected}"
            );
        }
    }
}

#[test]
fn finite_scene_metadata_range_does_not_invalidate_a_known_empty_f64_program() {
    let source = program(vec![empty("empty")]);
    let checked = CheckedProfileProgram::import(&source).unwrap();
    let lift = ProfileExtrusion {
        depth: 2.,
        offset: 1e200,
        ..extrusion()
    };
    let plan = ProfilePlan::extrude(&checked, lift).unwrap();
    assert_eq!(plan.support(), ProfileSupport::KnownEmpty);
    assert_eq!(plan.demand().instructions, 0);
    let core = eas3l_sdf::evaluator::SDFEvaluator::new_known_empty();
    assert_eq!(
        core.try_evaluate_single_exact([f64::MAX; 3]).unwrap(),
        f64::INFINITY
    );

    let mut raw = profile_chain(source);
    raw.profile_sources[0].lift = eas3l_model::profile::ProfileLift::Extrusion {
        depth: 2.,
        offset: 1e200,
        cap_rounding: 0.,
        cap_profile: 0,
        cap_smooth: 0.0,
    };
    for with_finite_sibling in [false, true] {
        let mut candidate = raw.clone();
        if with_finite_sibling {
            append_profile(&mut candidate, program(vec![circle("finite", [0.; 2], 1.)]));
            candidate.profile_sources[1].lift = eas3l_model::profile::ProfileLift::Extrusion {
                depth: 2.,
                offset: -1.,
                cap_rounding: 0.,
                cap_profile: 0,
                cap_smooth: 0.0,
            };
            candidate.modifiers.push(source_join(0, 1, 0));
        }
        let chain = crate::build_chain(&candidate);
        assert_eq!(
            chain.profile_error.as_ref().unwrap().code,
            "PROFILE_SCENE_RANGE"
        );
        assert!(chain.instructions.is_empty() && chain.mirror_slots.is_empty());
        assert!(chain.prims[0].bbox_max[2].is_infinite());
        let error = crate::cpu::prepare_chain(&candidate, Default::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), crate::cpu::CpuErrorKind::UnsupportedGeometry);
        let crate::cpu::CpuCompileError::ProfileSource(error) = error else {
            panic!("typed source error")
        };
        assert_eq!(error.code, "PROFILE_SCENE_RANGE");
    }
}

#[test]
fn nested_symmetric_arrays_include_external_live_results_in_real_r4_phi_demand() {
    // Independent constrained-simplex minimum of Σw_i*d_i + k/2*(Σw_i²-1),
    // w_i>=0, Σw_i=1. This is an objective/active-set oracle, not the VM's
    // implementation or a pairwise smooth fold.
    fn simplex_min(mut distances: Vec<f64>, width: f64) -> f64 {
        distances.sort_by(f64::total_cmp);
        let mut sum = 0.;
        for active in 1..=distances.len() {
            sum += distances[active - 1];
            let lambda = (width + sum) / active as f64;
            if active == distances.len() || lambda <= distances[active] {
                let mut linear = 0.;
                let mut squared = 0.;
                for &distance in &distances[..active] {
                    let weight = (lambda - distance) / width;
                    linear += weight * distance;
                    squared += weight * weight;
                }
                return linear + width * 0.5 * (squared - 1.);
            }
        }
        unreachable!()
    }
    let centers = [
        [-0.25, -0.125],
        [0.25, -0.125],
        [-0.25, 0.125],
        [0.25, 0.125],
    ];
    let source_distance = |point: [f64; 3]| {
        let phi = centers
            .iter()
            .map(|center| (point[0] - center[0]).hypot(point[1] - center[1]) - 0.5)
            .fold(f64::INFINITY, f64::min);
        let slab = point[2].abs() - 1.;
        phi.max(0.).hypot(slab.max(0.)) + phi.max(slab).min(0.)
    };
    let inner_oracle = |point: [f64; 3]| {
        simplex_min(
            (0..12)
                .map(|copy| source_distance([point[0] - copy as f64 * 0.25, point[1], point[2]]))
                .collect(),
            0.5,
        )
    };
    let source = program(vec![
        circle("A", centers[0], 0.5),
        circle("B", centers[1], 0.5),
        circle("C", centers[2], 0.5),
        circle("D", centers[3], 0.5),
        join("AB", ProfileBoolean::Union, 0, 1, 0.),
        join("CD", ProfileBoolean::Union, 2, 3, 0.),
        join("all", ProfileBoolean::Union, 4, 5, 0.),
    ]);
    let mut raw = profile_chain(source);
    raw.modifiers = vec![full_array(12, 0.5, [0.25, 0., 0.])];
    let inner = crate::build_chain(&raw);
    assert_eq!(
        inner.profile_plans[0].as_ref().unwrap().demand().registers,
        4
    );
    assert_eq!(inner.reg_peak, 15);
    assert!(!inner.truncated);
    let inner_cpu = cpu_profile(&raw);

    raw.modifiers.push(full_array(2, 0.25, [0., 0.375, 0.]));
    let nested = crate::build_chain(&raw);
    assert_eq!(nested.reg_peak, 16);
    assert_eq!(nested.pt_peak, 3);
    assert_eq!(nested.instructions.len(), 247);
    assert_eq!(nested.prims.len(), 1);
    assert_eq!(nested.bounds.occurrences.len(), 24);
    assert!(!nested.truncated);
    crate::cpu::validate_compiled_tape(&nested).unwrap();
    let nested_cpu = cpu_profile(&raw);
    for point in [
        [0.; 3],
        [1.375, 0.1875, 0.],
        [-0.75, 0.25, 0.5],
        [0.5, 0.1, 1.25],
        [2., -2., -2.],
        [3., 0.5, -0.75],
        [8., 4., 2.],
    ] {
        let expected_inner = inner_oracle(point);
        let actual_inner = inner_cpu
            .evaluator
            .try_evaluate_single_exact(point)
            .unwrap();
        assert!((actual_inner - expected_inner).abs() <= 2e-13 * (1. + expected_inner.abs()));
        let expected = simplex_min(
            vec![
                expected_inner,
                inner_oracle([point[0], point[1] - 0.375, point[2]]),
            ],
            0.25,
        );
        let actual = nested_cpu
            .evaluator
            .try_evaluate_single_exact(point)
            .unwrap();
        assert!(
            (actual - expected).abs() <= 2e-13 * (1. + expected.abs()),
            "{point:?}: {actual} vs{expected}"
        );
    }
    // At the symmetric midpoint both outer children are active, so this also
    // detects accidentally discarding the enclosing N-way operation.
    let midpoint = [1.375, 0.1875, 0.];
    let expected = inner_oracle(midpoint) - 0.25 / 4.;
    assert!(
        (nested_cpu
            .evaluator
            .try_evaluate_single_exact(midpoint)
            .unwrap()
            - expected)
            .abs()
            < 2e-13
    );

    raw.modifiers[1].slot_entry.as_mut().unwrap().flags = 3;
    let refused = crate::build_chain(&raw);
    assert!(refused.truncated); // R4 + eleven inner values + two outer values =17.
    assert!(
        refused.instructions.is_empty()
            && refused.mirror_slots.is_empty()
            && refused.scopes.is_empty()
            && refused.profile_combine_bindings.is_empty()
    );
    let error = crate::cpu::prepare_chain(&raw, Default::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), crate::cpu::CpuErrorKind::Capacity);
}

#[test]
fn header_output_and_all_nodes_are_checked_before_reduction() {
    let valid = program(vec![circle("A", [0.0; 2], 1.0)]);
    for mutate in [
        |p: &mut ProfileProgramV1| p.version = 2,
        |p: &mut ProfileProgramV1| p.format = "other".into(),
        |p: &mut ProfileProgramV1| p.units = " ".into(),
        |p: &mut ProfileProgramV1| p.output_id = "other".into(),
        |p: &mut ProfileProgramV1| p.output_slot = u32::MAX,
    ] {
        let mut source = valid.clone();
        mutate(&mut source);
        assert!(CheckedProfileProgram::import(&source).is_err());
    }
    let mut source = program(vec![empty("E"), circle("bad", [0.0; 2], f64::NAN)]);
    source.output_slot = 0;
    source.output_id = "E".into();
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "NONFINITE_NUMBER"
    );
    source.instructions[1] = circle("unused", [0.0; 2], 1.0);
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "UNREACHABLE_INSTRUCTION"
    );
    let source = program(vec![
        empty("E"),
        circle("E", [0.0; 2], 1.0),
        join("both", ProfileBoolean::Union, 0, 1, 0.0),
    ]);
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "DUPLICATE_ID"
    );
}

#[test]
fn references_widths_and_source_provenance_are_strict() {
    let mut source = program(vec![
        circle("A", [0.0; 2], 1.0),
        join("B", ProfileBoolean::Union, 0, 0, 0.0),
    ]);
    source.instructions[1].op = ProfileOp::Combine {
        boolean: ProfileBoolean::Union,
        a: 0,
        b: 2,
        width: 0.0,
    };
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "INVALID_SLOT"
    );
    source.instructions[1].op = ProfileOp::Combine {
        boolean: ProfileBoolean::Union,
        a: 0,
        b: 0,
        width: 1.0,
    };
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "INVALID_BLEND"
    );
    source.instructions[1].op = ProfileOp::Combine {
        boolean: ProfileBoolean::SmoothUnion,
        a: 0,
        b: 0,
        width: -1.0,
    };
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "INVALID_BLEND"
    );
    source.instructions[1].op = ProfileOp::Combine {
        boolean: ProfileBoolean::Union,
        a: 0,
        b: 0,
        width: 0.0,
    };
    source.instructions[0].source_ids.push("source:A".into());
    assert_eq!(
        CheckedProfileProgram::import(&source).unwrap_err().code,
        "DUPLICATE_SOURCE"
    );
}

#[test]
fn real_dag_last_use_keeps_shared_values_and_handles_duplicate_operands_once() {
    let source = program(vec![
        circle("A", [0.0; 2], 1.0),
        circle("B", [1.0, 0.0], 1.0),
        join("shared", ProfileBoolean::Union, 0, 1, 0.0),
        join("reuse", ProfileBoolean::Difference, 0, 1, 0.0),
        join("result", ProfileBoolean::Union, 2, 3, 0.0),
    ]);
    let prepared = plan(&source);
    assert_eq!(
        prepared.demand(),
        LeafDemand {
            instructions: 6,
            registers: 3,
            point_extra: 0
        }
    );
    assert_eq!(prepared.steps()[2].destination, DestinationReuse::New);
    assert!(!prepared.steps()[2].release_a && !prepared.steps()[2].release_b);
    assert_eq!(prepared.steps()[3].destination, DestinationReuse::Left);
    assert!(prepared.steps()[3].release_a && prepared.steps()[3].release_b);
    let repeated = plan(&program(vec![
        circle("A", [0.0; 2], 1.0),
        join("A-A", ProfileBoolean::Difference, 0, 0, 0.0),
    ]));
    assert_eq!(repeated.demand().registers, 1);
    assert!(repeated.steps()[1].release_a);
    assert!(!repeated.steps()[1].release_b);
    assert!(matches!(repeated.support(), ProfileSupport::Finite(_)));
    assert_eq!(repeated.demand().instructions, 3);
}

#[test]
fn only_validated_extended_empty_identities_remove_values() {
    for (boolean, empty_left, is_empty) in [
        (ProfileBoolean::Union, true, false),
        (ProfileBoolean::Union, false, false),
        (ProfileBoolean::Intersection, true, true),
        (ProfileBoolean::Intersection, false, true),
        (ProfileBoolean::Difference, true, true),
        (ProfileBoolean::Difference, false, false),
        (ProfileBoolean::SmoothUnion, true, false),
        (ProfileBoolean::SmoothUnion, false, false),
        (ProfileBoolean::SmoothIntersection, true, true),
        (ProfileBoolean::SmoothIntersection, false, true),
        (ProfileBoolean::SmoothDifference, true, true),
        (ProfileBoolean::SmoothDifference, false, false),
    ] {
        let mut first = vec![empty("E"), circle("A", [0.0; 2], 1.0)];
        if !empty_left {
            first.swap(0, 1);
        }
        let width = if matches!(
            boolean,
            ProfileBoolean::SmoothUnion
                | ProfileBoolean::SmoothIntersection
                | ProfileBoolean::SmoothDifference
        ) {
            0.25
        } else {
            0.0
        };
        first.push(join("out", boolean, 0, 1, width));
        let p = plan(&program(first));
        assert_eq!(
            p.support() == ProfileSupport::KnownEmpty,
            is_empty,
            "{boolean:?}, left={empty_left}"
        );
        assert_eq!(p.demand().instructions, if is_empty { 0 } else { 2 });
        assert_eq!(p.demand().registers, usize::from(!is_empty));
        assert_eq!(p.payload().leaves().len(), usize::from(!is_empty));
        assert_eq!(p.program().source().output_id, "out");
    }
    let disjoint = plan(&program(vec![
        circle("A", [-5.0, 0.0], 1.0),
        circle("B", [5.0, 0.0], 1.0),
        join("A&B", ProfileBoolean::Intersection, 0, 1, 0.0),
    ]));
    assert!(matches!(disjoint.support(), ProfileSupport::Finite(_)));
    assert_eq!(disjoint.demand().instructions, 4);
}

#[test]
fn one_units_conversion_recenter_and_slab_offset_match_the_numeric_contract() {
    let mut source = program(vec![circle("circle", [10.0, -4.0], 2.0)]);
    source.origin = Some(ProfileOrigin {
        document_id: "doc".into(),
        revision: 7,
        authoring_output_id: "source-output".into(),
    });
    let checked = CheckedProfileProgram::import(&source).unwrap();
    let p = ProfilePlan::extrude(
        &checked,
        ProfileExtrusion {
            units_to_model: 0.5,
            depth: 6.0,
            offset: 2.0,
            cap_rounding: 0.5,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    )
    .unwrap();
    assert_eq!(p.center(), [5.0, -2.0, 2.5]);
    let slab = p.payload().extrusion().unwrap();
    assert_eq!(slab.depth(), 3.0);
    assert_eq!(slab.offset(), -1.5);
    assert_eq!(slab.cap_rounding(), 0.25);
    let leaf = p.payload().leaf(0).unwrap();
    assert_eq!(
        leaf.spec(),
        &PlanarLeafSpec::Circle {
            center: [0.0; 2],
            radius: 1.0
        }
    );
    assert_eq!(leaf.evaluate([0.0; 2]).unwrap(), -1.0);
    assert_eq!(slab.evaluate(-1.0, 0.0), -1.0);
    assert_eq!(p.program().source(), &source);
    assert_eq!(p.program().contributors(), &["source:circle"]);
    assert_eq!(
        p.program()
            .source()
            .origin
            .as_ref()
            .unwrap()
            .authoring_output_id,
        "source-output"
    );
    assert_eq!(Arc::strong_count(p.payload()), 1);
    let clone = Arc::clone(&p);
    assert!(Arc::ptr_eq(p.payload(), clone.payload()));
}

#[test]
fn unbounded_half_plane_requires_explicit_finite_clipping() {
    let half_plane = node(
        "H",
        ProfileOp::HalfPlane {
            origin: [0.0; 2],
            normal: [1.0, 0.0],
        },
    );
    let p = plan(&program(vec![half_plane.clone()]));
    assert_eq!(p.support(), ProfileSupport::Unbounded);
    let clipped = plan(&program(vec![
        half_plane,
        node(
            "clip",
            ProfileOp::Box {
                center: [0.0; 2],
                half_extents: [3.0, 2.0],
            },
        ),
        join("selected clip", ProfileBoolean::Intersection, 0, 1, 0.0),
    ]));
    let ProfileSupport::Finite(bounds) = clipped.support() else {
        panic!("explicit clip must provide finite support")
    };
    assert!(bounds.minimum[0] <= -3.0 && bounds.maximum[0] >= 3.0);
    assert!(bounds.minimum[1] <= -2.0 && bounds.maximum[1] >= 2.0);
}

#[test]
fn intersection_support_does_not_claim_a_tight_box_distance_certificate() {
    let p = plan(&program(vec![
        node(
            "horizontal",
            ProfileOp::Box {
                center: [0.0; 2],
                half_extents: [100.0, 1.0],
            },
        ),
        node(
            "vertical",
            ProfileOp::Box {
                center: [0.0; 2],
                half_extents: [1.0, 100.0],
            },
        ),
        join("both", ProfileBoolean::Intersection, 0, 1, 0.0),
    ]));
    let ProfileSupport::Finite(bounds) = p.support() else {
        panic!("bounded strips")
    };
    assert!(bounds.maximum[0] >= 100.0);
    assert!(bounds.maximum[1] >= 1.0);
    // Independent counterexample to using the geometric intersection box:
    // max(distance to each strip)=1 but distance to [-1,1]^2 is sqrt(2).
    let phi = p
        .payload()
        .leaf(0)
        .unwrap()
        .evaluate([2.0, 2.0])
        .unwrap()
        .max(p.payload().leaf(1).unwrap().evaluate([2.0, 2.0]).unwrap());
    assert_eq!(phi, 1.0);
    assert!(phi < 2.0_f64.sqrt());
}

#[test]
fn semantic_payload_retains_f64_before_any_gpu_encoding() {
    let radius = 1.0 + 2.0_f64.powi(-40);
    assert_ne!(radius, radius as f32 as f64);
    let prepared = plan(&program(vec![circle("precise", [0.0; 2], radius)]));
    let PlanarLeafSpec::Circle { radius: stored, .. } = prepared.payload().leaf(0).unwrap().spec()
    else {
        panic!("circle")
    };
    assert_eq!(stored.to_bits(), radius.to_bits());
    assert_eq!(
        prepared
            .payload()
            .leaf(0)
            .unwrap()
            .evaluate([0.0; 2])
            .unwrap()
            .to_bits(),
        (-radius).to_bits()
    );
}

#[test]
fn positive_phi_width_is_never_hardened_and_smooth_union_expansion_accumulates() {
    let tiny = 1e-7;
    let p = plan(&program(vec![
        circle("A", [0.0; 2], 1.0),
        circle("B", [0.0; 2], 1.0),
        join("soft", ProfileBoolean::SmoothUnion, 0, 1, tiny),
    ]));
    assert!(matches!(p.steps()[2].op, ProfileStepOp::Combine { width, .. } if width == tiny));
    assert_eq!(
        eas3l_sdf::field2::combine(Boolean2::SmoothUnion, 0.0, 0.0, tiny),
        -tiny / 4.0
    );
    let ProfileSupport::Finite(bounds) = p.support() else {
        panic!("finite smooth union")
    };
    assert!(bounds.maximum[0] >= 1.0 + tiny / 4.0);
    let zero = plan(&program(vec![
        circle("A", [0.0; 2], 1.0),
        circle("B", [0.0; 2], 1.0),
        join("soft0", ProfileBoolean::SmoothUnion, 0, 1, 0.0),
    ]));
    let hard = plan(&program(vec![
        circle("A", [0.0; 2], 1.0),
        circle("B", [0.0; 2], 1.0),
        join("hard", ProfileBoolean::Union, 0, 1, 0.0),
    ]));
    assert_eq!(zero.support(), hard.support());
}

#[test]
fn register_and_instruction_limits_refuse_the_whole_plan() {
    let mut nodes = (0..17)
        .map(|i| circle(&format!("c{i}"), [i as f64, 0.0], 1.0))
        .collect::<Vec<_>>();
    let mut acc = 0;
    for i in 1..17 {
        let next = nodes.len() as u32;
        nodes.push(join(&format!("u{i}"), ProfileBoolean::Union, acc, i, 0.0));
        acc = next;
    }
    let checked = CheckedProfileProgram::import(&program(nodes)).unwrap();
    assert_eq!(
        ProfilePlan::extrude(&checked, extrusion())
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    let mut nodes = vec![circle("base", [0.0; 2], 1.0)];
    for i in 1..MAX_INSTRUCTIONS {
        nodes.push(join(
            &format!("u{i}"),
            ProfileBoolean::Union,
            (i - 1) as u32,
            0,
            0.0,
        ));
    }
    let checked = CheckedProfileProgram::import(&program(nodes)).unwrap();
    assert_eq!(
        ProfilePlan::extrude(&checked, extrusion())
            .unwrap_err()
            .code,
        "CAPACITY"
    );
}

#[test]
fn bad_units_lift_and_derived_overflow_refuse_even_known_empty() {
    let checked = CheckedProfileProgram::import(&program(vec![empty("E")])).unwrap();
    for settings in [
        ProfileExtrusion {
            units_to_model: 0.0,
            ..extrusion()
        },
        ProfileExtrusion {
            depth: -1.0,
            ..extrusion()
        },
        ProfileExtrusion {
            cap_rounding: -f64::MIN_POSITIVE,
            units_to_model: f64::from_bits(1),
            ..extrusion()
        },
        ProfileExtrusion {
            offset: f64::MAX,
            depth: f64::MAX,
            ..extrusion()
        },
    ] {
        assert!(ProfilePlan::extrude(&checked, settings).is_err());
    }
    let source = program(vec![circle("huge", [f64::MAX; 2], f64::MAX)]);
    let checked = CheckedProfileProgram::import(&source).unwrap();
    assert_eq!(
        ProfilePlan::extrude(&checked, extrusion())
            .unwrap_err()
            .code,
        "PROFILE_BOUNDS"
    );
}

#[test]
fn all_six_boolean_codes_use_the_canonical_wire_mapping() {
    for (kind, expected) in [
        (Boolean2::Union, 0),
        (Boolean2::Difference, 1),
        (Boolean2::Intersection, 2),
        (Boolean2::SmoothUnion, 3),
        (Boolean2::SmoothDifference, 4),
        (Boolean2::SmoothIntersection, 5),
    ] {
        assert_eq!(encoded_boolean(kind) as u32, expected);
    }
}

#[test]
fn analytic_boundary_preserves_branch_roles_and_parameters_without_exactness_upgrade() {
    let source = program(vec![node(
        "boundary",
        ProfileOp::Boundary {
            operation_id: "selected-operation".into(),
            loops: vec![ProfileBoundaryLoop {
                spans: vec![
                    ProfileBoundarySpan {
                        source_id: Some("circle source".into()),
                        role: "authored role".into(),
                        geometry: ProfileSpanGeometry::Arc {
                            start: [3.0, 0.0],
                            end: [1.0, 0.0],
                            center: [2.0, 0.0],
                            clockwise: false,
                        },
                        parameter_start: 0.2,
                        parameter_end: 0.7,
                    },
                    ProfileBoundarySpan {
                        source_id: Some("base".into()),
                        role: "closing".into(),
                        geometry: ProfileSpanGeometry::Line {
                            start: [1.0, 0.0],
                            end: [3.0, 0.0],
                        },
                        parameter_start: 1.0,
                        parameter_end: 0.0,
                    },
                ],
            }],
        },
    )]);
    let p = plan(&source);
    assert_eq!(p.program().guarantee(), DistanceGuarantee::DistanceBound);
    assert_eq!(p.program().source(), &source);
    let PlanarLeafSpec::Boundary(region) = p.payload().leaf(0).unwrap().spec() else {
        panic!("boundary")
    };
    let span = &region.loops[0].spans[0];
    assert_eq!(span.role, "authored role");
    assert_eq!(span.source_id.as_deref(), Some("circle source"));
    assert_eq!((span.parameter_start, span.parameter_end), (0.2, 0.7));
    let Span2::Arc(arc) = span.geometry else {
        panic!("arc")
    };
    assert!(!arc.clockwise);
    assert!(arc.center[0].abs() < 1e-15);
}

fn blank_compiled_chain() -> crate::ir::ChainIR {
    crate::ir::ChainIR {
        base: crate::ObjectId(7),
        kind: crate::ChainKind::Standalone,
        prims: vec![],
        modifiers: vec![],
        modifier_ranges: vec![],
        instructions: vec![],
        output_kind: crate::ir::CompiledOutputKind::Field,
        profile_plans: vec![],
        profile_owner_inverses: vec![],
        profile_combine_bindings: vec![],
        profile_error: None,
        mirror_slots: vec![],
        scopes: vec![],
        bbox_min: [0.0; 3],
        bbox_max: [0.0; 3],
        bounds: Default::default(),
        curve_verts: vec![],
        object_names: vec![],
        content_hash: 0,
        mix: None,
        truncated: false,
        curve_error: None,
        reg_peak: 0,
        pt_peak: 1,
        local_shadow: None,
    }
}

#[test]
fn typed_empty_exposes_no_surface_box_and_preserves_semantic_refusal() {
    let mut chain = blank_compiled_chain();
    assert_eq!(chain.output_kind, crate::ir::CompiledOutputKind::Field);
    chain.output_kind = crate::ir::CompiledOutputKind::KnownEmpty;
    assert_eq!(chain.surface_bbox(), None);
    assert_eq!(chain.cap_violation(), None);
    assert!(std::panic::catch_unwind(|| chain.output_bbox()).is_err());
    chain.profile_error = Some(ProfileError::new("PROFILE_FORMAT", "bad version"));
    assert!(chain.cap_violation().unwrap().contains("PROFILE_FORMAT"));
    chain.profile_error = None;
    chain.instructions.push(Default::default());
    assert!(chain.cap_violation().unwrap().contains("KnownEmpty"));
}
