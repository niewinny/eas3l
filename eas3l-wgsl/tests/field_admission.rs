use eas3l_compile::ir::{ChainIR, ChainKind, MeshGridRef, ObjectId, PrimIR};
use eas3l_model::{bounds::ChainBounds, layout::ScopeSlot};
use eas3l_schema::{opcodes::*, tape::InstructionEntry};
use eas3l_wgsl::admission::{
    admit_field_tape_with_resources, admit_owned_field_tape_with_resources, FieldTapeAdmission,
    GpuTapeError, GpuTapeErrorKind, RenderDomain,
};

/// No sampled-grid resources: most of these tapes have none, and the rest are
/// meant to refuse for it.
fn admit_field_tape(
    chain: &ChainIR,
    domain: RenderDomain,
) -> Result<FieldTapeAdmission<'_>, GpuTapeError> {
    admit_field_tape_with_resources(chain, domain, &[])
}

fn slot() -> ScopeSlot {
    ScopeSlot {
        origin: [0.0; 4],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 1.0, 0.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        _pad5: 0,
    }
}

fn chain(instructions: Vec<InstructionEntry>, mirror_slots: Vec<ScopeSlot>) -> ChainIR {
    let identity = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    ChainIR {
        output_kind: eas3l_compile::ir::CompiledOutputKind::Field,
        profile_plans: Vec::new(),
        profile_owner_inverses: Vec::new(),
        profile_combine_bindings: Vec::new(),
        profile_error: None,
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        prims: vec![PrimIR {
            obj: ObjectId(1),
            inv_matrix: identity,
            prim_type: eas3l_schema::primitives::PRIM_SPHERE,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [1.0; 3],
            bbox_min: [-1.0; 3],
            bbox_max: [1.0; 3],
            min_scale: 1.0,
            dist_fidelity: 1.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.2, 0.3, 0.4],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }],
        modifiers: vec![],
        modifier_ranges: vec![],
        instructions,
        mirror_slots,
        scopes: vec![],
        bbox_min: [-4.0; 3],
        bbox_max: [4.0; 3],
        bounds: ChainBounds::default(),
        curve_verts: vec![],
        object_names: vec![ObjectId(1)],
        content_hash: 1,
        mix: None,
        truncated: false,
        curve_error: None,
        reg_peak: 16,
        pt_peak: 16,
        local_shadow: None,
    }
}

fn eval(dst: i32) -> InstructionEntry {
    InstructionEntry {
        op_type: OP_EVAL_PRIM as i32,
        idx: 0,
        dst,
        ..Default::default()
    }
}

fn framed(body: Vec<InstructionEntry>, slots: Vec<ScopeSlot>) -> ChainIR {
    let offset = body.len() as i32 + 1;
    let mut tape = vec![InstructionEntry {
        op_type: OP_FRAME_ENTER as i32,
        idx: 0,
        pad0: offset,
        ..Default::default()
    }];
    tape.extend(body);
    tape.push(InstructionEntry {
        op_type: OP_FRAME_EXIT as i32,
        idx: 0,
        pad0: offset,
        dst: 0,
        src_a: 0,
        ..Default::default()
    });
    chain(tape, slots)
}

fn domain() -> RenderDomain {
    RenderDomain {
        min: [-4.0; 3],
        max: [4.0; 3],
    }
}

#[test]
fn rigid_frames_admit_only_the_actual_shared_encoded_contract() {
    let mut frame = slot();
    frame.origin[..3].copy_from_slice(&[2.0, -1.0, 3.0]);
    let mut value = framed(vec![eval(0)], vec![frame]);
    let admitted = admit_field_tape(&value, domain()).unwrap();
    assert!(admitted.axes().frames && !admitted.axes().union_n);
    assert!(std::ptr::eq(admitted.chain(), &value));
    assert_eq!(admitted.domain(), domain());
    assert!(admitted.minimum_factor() > 0.9999);
    value.mirror_slots[0].axis_x[0] = 1.01;
    assert_eq!(
        admit_field_tape(&value, domain()).err().unwrap().kind,
        GpuTapeErrorKind::InvalidTape
    );
}

#[test]
fn explicit_query_domain_refuses_nonfinite_unordered_and_length_overflow() {
    let value = framed(vec![eval(0)], vec![slot()]);
    for bad in [
        RenderDomain {
            min: [f64::NAN; 3],
            max: [1.0; 3],
        },
        RenderDomain {
            min: [2.0; 3],
            max: [1.0; 3],
        },
        RenderDomain {
            min: [-1e30; 3],
            max: [1e30; 3],
        },
    ] {
        assert_eq!(
            admit_field_tape(&value, bad).err().unwrap().code(),
            "UNREPRESENTABLE_GPU_DOMAIN"
        );
    }
    let point = RenderDomain {
        min: [0.0; 3],
        max: [0.0; 3],
    };
    assert!(admit_field_tape(&value, point).is_ok());
}

#[test]
fn moderate_twist_bend_remain_supported_but_factor_underflow_is_refused() {
    let mut twist = slot();
    twist.flags = 2;
    twist.blend_radius = 0.5;
    for opcode in [OP_TWIST, OP_BEND] {
        let value = framed(
            vec![
                InstructionEntry {
                    op_type: opcode as i32,
                    idx: 1,
                    ..Default::default()
                },
                eval(0),
            ],
            vec![slot(), twist],
        );
        let proof = admit_field_tape(&value, domain()).unwrap();
        assert!(proof.minimum_factor() > 0.66 && proof.minimum_factor() < 0.67);
    }
    twist.blend_radius = 10.0;
    let mut body = vec![
        InstructionEntry {
            op_type: OP_TWIST as i32,
            idx: 1,
            ..Default::default()
        };
        100
    ];
    body.push(eval(0));
    let value = framed(body, vec![slot(), twist]);
    let error = admit_field_tape(&value, domain()).err().unwrap();
    assert_eq!(error.kind, GpuTapeErrorKind::NumericDomain);
    assert!(error.message.contains("factor"), "{error}");
}

#[test]
fn sixteen_unsigned_selectors_and_aliases_share_structural_admission() {
    let mut tape = (0..16).map(eval).collect::<Vec<_>>();
    tape.push(InstructionEntry {
        op_type: OP_SMOOTH_UNION_N as i32,
        idx: 16,
        dst: 15,
        blend: 0.1,
        pad0: 0x7654_3210,
        _pad1: 0xfedc_ba98_u32 as i32,
        ..Default::default()
    });
    let mut value = chain(tape, vec![]);
    let admitted = admit_field_tape(&value, domain()).unwrap();
    assert!(admitted.axes().union_n && !admitted.axes().frames);
    assert_eq!(admitted.minimum_factor(), 1.0);
    value.instructions.last_mut().unwrap().dst = -1;
    assert_eq!(
        admit_field_tape(&value, domain()).err().unwrap().kind,
        GpuTapeErrorKind::InvalidTape
    );
}

#[test]
fn unused_selector_nibbles_and_oversized_projection_arithmetic_refuse() {
    let mut value = chain(
        vec![
            eval(0),
            InstructionEntry {
                op_type: OP_SMOOTH_UNION_N as i32,
                idx: 1,
                dst: 0,
                pad0: 16,
                ..Default::default()
            },
        ],
        vec![],
    );
    assert_eq!(
        admit_field_tape(&value, domain()).err().unwrap().kind,
        GpuTapeErrorKind::InvalidTape
    );
    value.instructions[1].pad0 = 0;
    value.instructions[1].idx = 2;
    value.instructions[1].blend = f32::MAX / 4.0;
    assert_eq!(
        admit_field_tape(&value, domain()).err().unwrap().kind,
        GpuTapeErrorKind::NumericDomain
    );
}

fn lattice_source(band: f32, displacement: f32) -> ChainIR {
    let mut head = slot();
    head.flags = 0x02_02_02;
    head.blend_radius = band;
    let mut payload = slot();
    payload.origin = [displacement, 0.0, 0.0, 0.0];
    payload.axis_x = [0.0, displacement, 0.0, 0.0];
    payload.axis_y = [0.0, 0.0, displacement, 0.0];
    payload.axis_z = [-displacement, 0.0, 0.0, 0.0];
    framed(
        vec![
            InstructionEntry {
                op_type: OP_LATTICE as i32,
                idx: 1,
                pad0: 2,
                aux1: 8.0,
                ..Default::default()
            },
            eval(0),
        ],
        vec![slot(), head, payload, payload],
    )
}

#[test]
fn ordinary_lattice_has_a_positive_finite_domain_proof() {
    let value = lattice_source(0.4, 0.08);
    let proof = admit_field_tape(&value, domain()).unwrap();
    assert!(proof.axes().framed_lattice);
    assert!(proof.minimum_factor() > 0.049 && proof.minimum_factor() < 0.05);
    assert!(proof.maximum_residual() > 0.0 && proof.maximum_residual().is_finite());
    for value in [lattice_source(1e-40, 0.01), lattice_source(2e12, 1e12)] {
        assert_eq!(
            admit_field_tape(&value, domain()).err().unwrap().kind,
            GpuTapeErrorKind::NumericDomain
        );
    }
}

#[test]
fn legacy_neighbor_and_boolean_scope_state_cannot_enter_new_gpu_tapes() {
    for opcode in [OP_ARRAY, OP_BOOL_SCOPE] {
        let value = framed(
            vec![
                InstructionEntry {
                    op_type: opcode as i32,
                    idx: 1,
                    ..Default::default()
                },
                eval(0),
            ],
            vec![slot(), slot()],
        );
        assert_eq!(
            admit_field_tape(&value, domain()).err().unwrap().kind,
            GpuTapeErrorKind::InvalidTape
        );
    }
}

#[test]
fn rung_requirements_are_derived_including_unsigned_selectors_and_base_point() {
    let mut value = chain(
        vec![
            eval(15),
            InstructionEntry {
                op_type: OP_SMOOTH_UNION_N as i32,
                idx: 1,
                dst: 0,
                pad0: 15,
                ..Default::default()
            },
        ],
        vec![],
    );
    let proof = admit_field_tape(&value, domain()).unwrap();
    assert_eq!(proof.required_registers(), 16);
    assert_eq!(proof.required_points(), 1);
    value.reg_peak = 4;
    assert!(admit_field_tape(&value, domain())
        .unwrap_err()
        .message
        .contains("requirements"));
    let mut value = framed(vec![eval(0)], vec![slot()]);
    value.pt_peak = 1;
    assert!(admit_field_tape(&value, domain())
        .unwrap_err()
        .message
        .contains("requirements"));
    value.pt_peak = 17;
    assert_eq!(
        admit_field_tape(&value, domain()).unwrap_err().kind,
        GpuTapeErrorKind::InvalidTape
    );
}

#[test]
fn owned_receipt_pins_the_exact_immutable_snapshot_and_finite_domain() {
    let mut current = std::sync::Arc::new(framed(vec![eval(0)], vec![slot()]));
    let proof =
        admit_owned_field_tape_with_resources(current.clone(), domain(), std::sync::Arc::from([]))
            .unwrap();
    assert!(std::sync::Arc::ptr_eq(&current, proof.chain_arc()));
    let inner = RenderDomain {
        min: [-1.0; 3],
        max: [1.0; 3],
    };
    assert!(proof.view().domain().contains(inner));
    assert!(!proof.view().domain().contains(RenderDomain {
        max: [10.0; 3],
        ..inner
    }));
    assert!(!proof.view().domain().contains(RenderDomain {
        min: [f64::NAN; 3],
        ..inner
    }));
    std::sync::Arc::make_mut(&mut current).instructions[1].idx = -1;
    assert!(!std::sync::Arc::ptr_eq(&current, proof.chain_arc()));
    assert!(admit_field_tape(proof.view().chain(), domain()).is_ok());
    assert!(admit_field_tape(&current, domain()).is_err());
}

#[test]
fn unused_n1_width_is_literal_but_nonfinite_field_payloads_refuse() {
    let mut value = chain(
        vec![
            eval(0),
            InstructionEntry {
                op_type: OP_SMOOTH_UNION_N as i32,
                idx: 1,
                blend: f32::MAX,
                ..Default::default()
            },
        ],
        vec![],
    );
    assert!(admit_field_tape(&value, domain()).is_ok());
    value.prims[0].material_color[1] = f32::NAN;
    assert_eq!(
        admit_field_tape(&value, domain()).unwrap_err().kind,
        GpuTapeErrorKind::InvalidTape
    );
    value.prims[0].material_color[1] = 0.0;
    value.prims[0].half_extents = [1e30; 3];
    assert_eq!(
        admit_field_tape(&value, domain()).unwrap_err().kind,
        GpuTapeErrorKind::NumericDomain
    );
}

#[test]
fn limited_bend_angle_includes_far_limits_not_only_the_query_point() {
    let mut bend = slot();
    bend.flags = 0;
    bend.flip_flags = 1;
    bend.origin[3] = 1e30;
    bend._pad5 = (2e30_f32).to_bits() as i32;
    bend.blend_radius = 1e10;
    let value = framed(
        vec![
            InstructionEntry {
                op_type: OP_BEND as i32,
                idx: 1,
                ..Default::default()
            },
            eval(0),
        ],
        vec![slot(), bend],
    );
    let point = RenderDomain {
        min: [0.0; 3],
        max: [0.0; 3],
    };
    assert!((bend.blend_radius * bend.origin[3]).is_infinite());
    let error = admit_field_tape(&value, point).unwrap_err();
    assert_eq!(error.kind, GpuTapeErrorKind::NumericDomain);
    assert!(error.message.contains("angle"), "{error}");
}

#[test]
fn discarded_lattice_second_seed_must_also_have_finite_newton_arithmetic() {
    let mut value = lattice_source(1.0, 0.0);
    value.mirror_slots[1].axis_x[0] = 2e-12;
    for payload in &mut value.mirror_slots[2..] {
        payload.origin = [0.3, 0.0, 0.0, 0.0];
        payload.axis_x = payload.origin;
        payload.axis_y = payload.origin;
        payload.axis_z = payload.origin;
    }
    let point = RenderDomain {
        min: [0.0; 3],
        max: [0.0; 3],
    };
    // The rest-cage seed lies about2.5e11 away, even though p and the
    // eventually returned plain-seed solution are close to the origin.
    assert!(0.5 / value.mirror_slots[1].axis_x[0] > 2e11);
    assert_eq!(
        admit_field_tape(&value, point).unwrap_err().kind,
        GpuTapeErrorKind::NumericDomain
    );
}

#[test]
fn finite_plane_fields_do_not_imply_a_finite_shader_dot_product() {
    let mut cut = slot();
    cut.origin[0] = -1e30;
    cut.axis_z = [1e30, 0.0, 0.0, 0.0];
    for opcode in [OP_BISECT, OP_POLYLINE_BISECT] {
        let value = framed(
            vec![
                eval(0),
                InstructionEntry {
                    op_type: opcode as i32,
                    idx: 1,
                    pad0: 1,
                    ..Default::default()
                },
            ],
            vec![slot(), cut],
        );
        let point = RenderDomain {
            min: [0.0; 3],
            max: [0.0; 3],
        };
        assert_eq!(
            admit_field_tape(&value, point).unwrap_err().kind,
            GpuTapeErrorKind::NumericDomain
        );
    }
}

#[test]
fn infill_admission_checks_nominal_offset_and_wall_products() {
    let mut infill = slot();
    infill.axis_x[0] = 1e10;
    infill.axis_y[1] = 1e10;
    infill.axis_z[2] = 1e10;
    infill.flip_flags = 1;
    for (wall, offset) in [(0.0, 1e30), (1e30, 0.0)] {
        let value = framed(
            vec![
                eval(0),
                InstructionEntry {
                    op_type: OP_INFILL as i32,
                    idx: 1,
                    blend: wall,
                    smooth: offset,
                    ..Default::default()
                },
            ],
            vec![slot(), infill],
        );
        let point = RenderDomain {
            min: [0.0; 3],
            max: [0.0; 3],
        };
        assert_eq!(
            admit_field_tape(&value, point).unwrap_err().kind,
            GpuTapeErrorKind::NumericDomain
        );
    }
}

#[test]
fn inverse_normal_transform_requires_finite_squared_length_too() {
    let mut value = framed(vec![eval(0)], vec![slot()]);
    for i in [0, 5, 10] {
        value.prims[0].inv_matrix[i] = 1e30;
    }
    value.prims[0].min_scale = 1e-30;
    let tiny = RenderDomain {
        min: [-2e-30; 3],
        max: [2e-30; 3],
    };
    assert_eq!(
        admit_field_tape(&value, tiny).unwrap_err().kind,
        GpuTapeErrorKind::NumericDomain
    );
}

#[test]
fn every_fixed_analytic_family_and_current_profile_gets_a_finite_domain_proof() {
    use eas3l_schema::primitives::*;
    for kind in [
        PRIM_BOX,
        PRIM_SPHERE,
        PRIM_CYLINDER,
        PRIM_CAPSULE,
        PRIM_TORUS,
        PRIM_CONE,
        PRIM_PRISM,
        PRIM_TRAPEZOID,
        PRIM_OBLONG,
    ] {
        for profile in (0..=13).chain(32..=63) {
            let mut value = framed(vec![eval(0)], vec![slot()]);
            let p = &mut value.prims[0];
            p.prim_type = kind;
            p.rounding = 0.1;
            p.bevel = 0.05;
            p.profile = profile as f32;
            p.bevel_profile = profile as f32;
            p.chamfer_smooth = 0.01;
            p.bevel_chamfer_smooth = 0.01;
            p.shape_param = if kind == PRIM_PRISM { 6.0 } else { 0.5 };
            p.taper = if kind == PRIM_PRISM { 0.2 } else { 0.0 };
            admit_field_tape(&value, domain())
                .unwrap_or_else(|e| panic!("kind{kind}/profile{profile}: {e}"));
        }
    }
}

#[test]
fn independent_material_fields_are_proved_in_original_chain_coordinates() {
    let mut value = framed(vec![eval(0)], vec![slot()]);
    let p = &value.prims[0];
    value.mix = Some(eas3l_compile::ir::MixField {
        color: [0.1, 0.5, 0.9],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        min_scale: 1.0,
        shape_param: 0.0,
        half_extents: [1.0; 3],
        inv_matrix: p.inv_matrix,
    });
    admit_field_tape(&value, domain()).unwrap();
    value.mix.as_mut().unwrap().inv_matrix[0] = 1e30;
    assert_eq!(
        admit_field_tape(&value, domain()).unwrap_err().kind,
        GpuTapeErrorKind::NumericDomain
    );
    value.mix.as_mut().unwrap().inv_matrix[0] = 1.0;
    value.mix.as_mut().unwrap().color[0] = f32::NAN;
    assert!(admit_field_tape(&value, domain()).is_err());
}

#[test]
fn material_width_products_and_shader_integer_conversion_cannot_overflow() {
    let mut value = framed(
        vec![
            eval(0),
            eval(1),
            InstructionEntry {
                op_type: OP_BOOLEAN as i32,
                idx: eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32,
                blend: 0.5,
                src_a: 0,
                src_b: 1,
                dst: 0,
                aux1: 1.0,
                ..Default::default()
            },
        ],
        vec![slot()],
    );
    admit_field_tape(&value, domain()).unwrap();
    value.instructions[3].profile = 1e30;
    assert!(admit_field_tape(&value, domain())
        .unwrap_err()
        .message
        .contains("profile index"));
    value.instructions[3].profile = 0.0;
    value.instructions[3].blend = 1e30;
    value.instructions[3].aux1 = 1e30;
    assert!(admit_field_tape(&value, domain())
        .unwrap_err()
        .message
        .contains("material width"));
}
