use super::*;
use eas3l_compile::ir::{ChainKind, MeshGridRef, ObjectId};
use eas3l_model::bounds::ChainBounds;

fn chain(kind: u32, data: &[[f32; 4]]) -> ChainIR {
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
            inv_matrix: std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 }),
            prim_type: kind,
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
            curve_vert_count: data.len() as u32,
            taper: 0.0,
            material_color: [0.2, 0.3, 0.4],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }],
        modifiers: vec![],
        modifier_ranges: vec![],
        instructions: vec![],
        mirror_slots: vec![],
        scopes: vec![],
        bbox_min: [-4.0; 3],
        bbox_max: [4.0; 3],
        bounds: ChainBounds::default(),
        curve_verts: data.iter().map(|&data| CurveSample { data }).collect(),
        object_names: vec![ObjectId(1)],
        content_hash: 1,
        mix: None,
        truncated: false,
        curve_error: None,
        reg_peak: 1,
        pt_peak: 1,
        local_shadow: None,
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn old_fingerprint(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for chunk in data.as_chunks::<8>().0 {
        hash ^= u64::from_le_bytes(*chunk);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &data[data.len() / 8 * 8..] {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[test]
fn finite_grid_proof_preserves_exact_original_fingerprint_and_descriptor() {
    for count in [1, 2, 3, 8, 9, 31] {
        let samples = (0..count).map(|i| i as f32 * -0.25).collect::<Vec<_>>();
        let data = bytes(&samples);
        let proof =
            QuantizedGridProof::inspect(13, [count, 1, 1], [-0.0, 2.0, -3.0], 0.5, &data).unwrap();
        assert_eq!(proof.hash(), 13);
        assert_eq!(proof.sample_count(), u64::from(count));
        assert_eq!(proof.fingerprint(), old_fingerprint(&data));
        assert!(proof.descriptor_matches(13, [count, 1, 1], [-0.0, 2.0, -3.0], 0.5));
        assert!(!proof.descriptor_matches(13, [count, 1, 1], [0.0, 2.0, -3.0], 0.5));
        assert!(!proof.descriptor_matches(14, [count, 1, 1], [-0.0, 2.0, -3.0], 0.5));
    }
}

#[test]
fn both_word_halves_and_odd_tail_refuse_nan_before_publication() {
    for nan in [0x7fc0_0001, 0xffc0_0001, 0x7f80_0001] {
        for at in 0..3 {
            let mut samples = [0.0; 3];
            samples[at] = f32::from_bits(nan);
            let err = QuantizedGridProof::inspect(1, [3, 1, 1], [0.0; 3], 1.0, &bytes(&samples))
                .unwrap_err();
            assert!(err.message.contains("NaN"));
        }
    }
}

#[test]
fn infinity_keeps_the_existing_finite_half_clamp_and_signed_zero() {
    let samples = [f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -f32::MAX, -0.0];
    QuantizedGridProof::inspect(1, [5, 1, 1], [0.0; 3], 1.0, &bytes(&samples)).unwrap();
    for sample in samples {
        let packed = eas3l_schema::grid_f16::from_f16_bits(eas3l_schema::grid_f16::bits(sample));
        assert!(packed.is_finite());
        assert!(packed.abs() <= 65504.0);
    }
    assert_eq!(
        eas3l_schema::grid_f16::round(-0.0).to_bits(),
        (-0.0f32).to_bits()
    );
}

#[test]
fn invalid_grid_descriptors_do_not_get_receipts() {
    let data = bytes(&[0.0; 8]);
    for (hash, dims, origin, spacing, payload) in [
        (0, [2; 3], [0.0; 3], 1.0, data.as_slice()),
        (1, [0, 2, 2], [0.0; 3], 1.0, data.as_slice()),
        (1, [2; 3], [f32::INFINITY, 0.0, 0.0], 1.0, data.as_slice()),
        (1, [2; 3], [0.0; 3], 0.0, data.as_slice()),
        (1, [2; 3], [0.0; 3], f32::NAN, data.as_slice()),
        (1, [2; 3], [0.0; 3], 1.0, &data[..data.len() - 1]),
    ] {
        assert!(QuantizedGridProof::inspect(hash, dims, origin, spacing, payload).is_err());
    }
}

#[test]
fn pool_allocation_proof_is_separate_from_trilinear_and_address_proofs() {
    let flat = QuantizedGridProof::inspect(1, [8, 1, 1], [0.0; 3], 1.0, &bytes(&[0.0; 8])).unwrap();
    assert!(flat.validate_sampler_descriptor(7).is_err());
    let proof = QuantizedGridProof::inspect(1, [2; 3], [-1.0; 3], 2.0, &bytes(&[0.0; 8])).unwrap();
    proof.validate_sampler_descriptor(7).unwrap();
    proof
        .validate_addressing(u64::from(u32::MAX) - 7, 7)
        .unwrap();
    assert!(proof
        .validate_addressing(u64::from(u32::MAX) - 6, 7)
        .is_err());
    assert!(proof.validate_addressing(u64::MAX, 7).is_err());
}

#[test]
fn mesh_uses_finite_half_range_and_actual_outside_continuation() {
    let mut value = chain(PRIM_MESH, &[]);
    value.prims[0].grid = MeshGridRef {
        hash: 1,
        dims: [2; 3],
        origin: [-1.0; 3],
        spacing: 2.0,
    };
    // At p=(3,1,1), q=(2,1,1), with a constant maximum-half grid,
    // sampleMeshGrid is sqrt(65504^2+1). This oracle does not use an AABB.
    let expected = (65504.0_f64.powi(2) + 1.0).sqrt();
    let range = magnitude(&value, &value.prims[0], [3.0, 1.0, 1.0], 0).unwrap();
    assert!(range >= expected && range < 70000.0);
    value.prims[0].min_scale = 3.0;
    assert!(magnitude(&value, &value.prims[0], [3.0, 1.0, 1.0], 0).unwrap() >= 3.0 * expected);
}

#[test]
fn mesh_refuses_overflowing_safe_box_spacing_and_integer_conversion() {
    let mut value = chain(PRIM_MESH, &[]);
    for grid in [
        MeshGridRef {
            hash: 1,
            dims: [2; 3],
            origin: [f32::MAX; 3],
            spacing: f32::MAX,
        },
        MeshGridRef {
            hash: 1,
            dims: [2; 3],
            origin: [1.0; 3],
            spacing: f32::from_bits(1),
        },
        MeshGridRef {
            hash: 1,
            dims: [2; 3],
            origin: [1e12; 3],
            spacing: 1e-12,
        },
        MeshGridRef {
            hash: 1,
            dims: [2, 2, i32::MAX as u32],
            origin: [0.0; 3],
            spacing: 1.0,
        },
    ] {
        value.prims[0].grid = grid;
        assert!(magnitude(&value, &value.prims[0], [1.0; 3], 3).is_err());
    }
}

#[test]
fn screw_bounds_phase_profile_end_planes_and_scaled_output() {
    let value = chain(
        PRIM_SCREW,
        &[[0.5, 0.25, 2.0, 0.125], [1.0, 1.25, 0.5, 2.0]],
    );
    let range = magnitude(&value, &value.prims[0], [2.0, 2.0, 2.0], 0).unwrap();
    // The radial lengths are at most sqrt(8), the axial max is at most3,
    // the diagonal at most (sqrt(8)+2+1.25)/sqrt(2), box at most sqrt(3).
    assert!(range >= (8.0_f64.sqrt() + 3.25) / 2.0_f64.sqrt());
    assert!(range < 12.0);
    assert!(
        magnitude(
            &chain(PRIM_SCREW, &[]),
            &chain(PRIM_SCREW, &[]).prims[0],
            [1.0; 3],
            0
        )
        .unwrap()
            >= 1e10
    );
}

#[test]
fn screw_refuses_encoded_phase_overflow_and_malformed_rows() {
    for data in [
        vec![[0.5, 0.25, 1e38, 0.0], [1.0, 1.0, 1.0, 0.0]],
        vec![[0.5, 0.25, f32::NAN, 0.0], [1.0, 1.0, 1.0, 0.0]],
        vec![[0.5, 0.25, 1.0, 0.0]],
        vec![[0.5, 0.25, 1.0, 0.0], [1.0, 1.0, 1.0, 1.5]],
    ] {
        let value = chain(PRIM_SCREW, &data);
        assert!(magnitude(&value, &value.prims[0], [10.0; 3], 4).is_err());
    }
}

fn square(profile: u32, radius: f64) -> Vec<[f32; 4]> {
    eas3l_compile::curve::build_rounded_polygon_buffer_profiled(
        &[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        &[radius; 4],
        &[profile; 4],
        &[0.025; 4],
        1000,
        0.0,
    )
    .unwrap()
}

#[test]
fn actual_packed_contours_and_every_cap_profile_get_finite_proofs() {
    for vertex_profile in [0, 1, 2, 3, 4, 5, 6, 10, 12, 32, 33, 62, 63] {
        let rows = square(vertex_profile, 0.2);
        for kind in [PRIM_CURVE, PRIM_NGON, PRIM_TEXT] {
            let mut value = chain(kind, &rows);
            for cap_profile in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 32.0, 33.0] {
                value.prims[0].profile = cap_profile;
                value.prims[0].rounding = 0.1;
                value.prims[0].chamfer_smooth = 0.02;
                let range = magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap_or_else(|e| {
                    panic!("vertex{vertex_profile} cap{cap_profile} kind{kind}: {e}")
                });
                assert!(range.is_finite() && range > 2.0 && range < 1000.0);
            }
        }
    }
}

#[test]
fn sharp_square_and_hole_rows_are_bounded_without_source_bbox_assumptions() {
    let mut data = square(0, 0.0);
    let hole = eas3l_compile::curve::build_rounded_polygon_buffer_oriented(
        &[[-0.25, -0.25], [-0.25, 0.25], [0.25, 0.25], [0.25, -0.25]],
        &[0.0; 4],
        &[],
        &[],
        1000,
        0.0,
        true,
    )
    .unwrap();
    data.extend(hole);
    let mut value = chain(PRIM_TEXT, &data);
    // Deliberately unrelated source AABB: the proof reads rows only.
    value.prims[0].bbox_min = [123.0; 3];
    value.prims[0].bbox_max = [124.0; 3];
    let range = magnitude(&value, &value.prims[0], [3.0, 2.0, 1.0], 0).unwrap();
    // The square's farthest test point (3,2) has distance sqrt(5).
    assert!(range >= 5.0_f64.sqrt() && range < 100.0);
}

#[test]
fn face_profile_power_overflow_refuses_even_with_finite_rows_and_queries() {
    let mut value = chain(PRIM_NGON, &square(0, 0.0));
    value.prims[0].profile = 4.0;
    let error = magnitude(&value, &value.prims[0], [1e10, 0.0, 0.0], 8).unwrap_err();
    assert_eq!(error.kind, GpuTapeErrorKind::NumericDomain);
    assert!(error.message.contains("power"));
}

#[test]
fn malformed_and_unrepresentable_face_payloads_are_not_empty_success() {
    for corrupt in [0, 1, 2, 3] {
        let mut data = square(0, 0.2);
        match corrupt {
            0 => data[0][0] = 3.5,
            1 => {
                data.pop();
            }
            2 => data[2][2] = -0.2,
            3 => data[2][3] = 0.0,
            _ => unreachable!(),
        }
        let value = chain(PRIM_TEXT, &data);
        assert!(magnitude(&value, &value.prims[0], [1.0; 3], 0).is_err());
    }
    let mut data = square(0, 0.2);
    data[1][0] = 1e30;
    let value = chain(PRIM_CURVE, &data);
    assert!(magnitude(&value, &value.prims[0], [1.0; 3], 0).is_err());
}

#[test]
fn tapered_and_partial_revolved_faces_prove_the_selected_encoded_branches() {
    let data = square(0, 0.2);
    let mut value = chain(PRIM_CURVE, &data);
    for taper in [-0.4, 0.25, 1.0] {
        value.prims[0].taper = taper;
        assert!(magnitude(&value, &value.prims[0], [2.0; 3], 0).is_ok());
    }
    value.prims[0].taper = 1e30;
    assert!(magnitude(&value, &value.prims[0], [2.0; 3], 0).is_err());
    value.prims[0].prim_type = PRIM_CURVE_REVOLVE;
    value.prims[0].taper = 0.0;
    value.prims[0].rounding = 0.2;
    value.prims[0].chamfer_smooth = 0.1;
    for angle in [
        0.0,
        0.001,
        0.5,
        std::f32::consts::PI,
        5.5,
        std::f32::consts::TAU,
    ] {
        value.prims[0].shape_param = angle;
        assert!(magnitude(&value, &value.prims[0], [2.0; 3], 0).is_ok());
    }
    value.prims[0].shape_param = 0.5;
    value.prims[0].rounding = 1e30;
    assert!(magnitude(&value, &value.prims[0], [2.0; 3], 0).is_err());
}

fn path(curved: bool) -> [[[f64; 3]; 4]; 1] {
    if curved {
        [[
            [-1.0, 0.0, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [1.0, 0.0, 0.5],
        ]]
    } else {
        [[
            [-1.0, 0.0, 0.0],
            [-1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]]
    }
}

#[test]
fn actual_packed_tubes_cover_constant_and_varying_radius_newton_branches() {
    for curved in [false, true] {
        for radii in [[1.0, 1.0], [0.75, 1.25]] {
            let data = eas3l_compile::curve::tube_buffer(
                &path(curved),
                &[radii],
                false,
                [0.0; 3],
                0.2,
                16384,
            )
            .unwrap();
            let mut value = chain(PRIM_CURVE_TUBE, &data);
            value.prims[0].shape_param = 0.2;
            let range = magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap();
            // At(0,1,0), a straight constant-radius path gives distance.8.
            assert!((0.8..100.0).contains(&range));
        }
    }
}

#[test]
fn tube_refuses_missing_blend_guard_stationary_velocity_and_huge_newton_inputs() {
    let data =
        eas3l_compile::curve::tube_buffer(&path(false), &[[1.0, 1.0]], false, [0.0; 3], 0.2, 16384)
            .unwrap();
    for corrupt in 0..4 {
        let mut value = chain(PRIM_CURVE_TUBE, &data);
        value.prims[0].shape_param = 0.2;
        match corrupt {
            0 => value.curve_verts[1].data[3] = 0.2,
            1 => value.curve_verts[5].data[..3].fill(0.0),
            2 => value.curve_verts[5].data[0] = 1e30,
            3 => value.curve_verts[0].data[1] = 2.0,
            _ => unreachable!(),
        }
        assert!(magnitude(&value, &value.prims[0], [2.0; 3], 3).is_err());
    }
}

fn framed(mut value: ChainIR) -> ChainIR {
    use eas3l_schema::{opcodes::*, tape::InstructionEntry};
    value.instructions = vec![
        InstructionEntry {
            op_type: OP_FRAME_ENTER as i32,
            idx: 0,
            pad0: 2,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_EVAL_PRIM as i32,
            idx: 0,
            dst: 0,
            ..Default::default()
        },
        InstructionEntry {
            op_type: OP_FRAME_EXIT as i32,
            idx: 0,
            pad0: 2,
            src_a: 0,
            dst: 0,
            ..Default::default()
        },
    ];
    value.mirror_slots = vec![eas3l_model::layout::ScopeSlot {
        origin: [0.0; 4],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0, 0.0],
        axis_z: [0.0, 0.0, 1.0, 0.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        _pad5: 0,
    }];
    value.pt_peak = 2;
    value
}

#[test]
fn tube_squared_gate_preserves_the_independent_signed_node_counterexample() {
    let rad = f32::from_bits(0x41f6_bef6);
    let k = f32::from_bits(0x40c5_6592);
    let best = f32::from_bits(0x41d4_ce5a);
    let limit = best + rad + 8.0 * k;
    let dd = f32::from_bits(0x4632_3324);
    assert!(dd <= limit * limit && best < 5.0 * k);
    let x = ((dd.sqrt() - rad) - best) / k;
    assert_eq!(x.to_bits(), 0x4100_0001);
    assert!((-x).exp() - (-8.0_f32).exp() < 0.0);
}

#[test]
fn active_tube_blend_proves_signed_sums_under_the_new_tape_guard() {
    for radius in [0.1, 0.2, 2.0] {
        let data = eas3l_compile::curve::tube_buffer(
            &path(false),
            &[[1.0, 1.0]],
            false,
            [0.0; 3],
            radius,
            16384,
        )
        .unwrap();
        for strength in [-0.3, 0.3] {
            for nodes in [0, 1, 32] {
                let mut value = framed(chain(PRIM_CURVE_TUBE, &data));
                value.prims[0].shape_param = radius as f32;
                value.curve_verts[1].data[3] = strength;
                let piece = 1 + 2 * data[0][1] as usize;
                value.curve_verts[piece + 4].data[2] = (2 * nodes) as f32;
                let range =
                    magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap_or_else(|error| {
                        panic!("radius{radius} strength{strength} nodes{nodes}: {error}")
                    });
                assert!(range.is_finite() && range < 100.0);
            }
        }
    }
}

#[test]
fn active_tube_blend_refuses_underflowing_node_widths_and_curvature() {
    let data =
        eas3l_compile::curve::tube_buffer(&path(false), &[[1.0, 1.0]], false, [0.0; 3], 0.2, 16384)
            .unwrap();
    let mut value = framed(chain(PRIM_CURVE_TUBE, &data));
    value.curve_verts[1].data[3] = 0.3;
    let piece = 1 + 2 * data[0][1] as usize;
    value.curve_verts[piece + 4].data[2] = 2.0;
    value.prims[0].shape_param = 1e-30;
    let error = magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap_err();
    assert_eq!(error.kind, GpuTapeErrorKind::NumericDomain);
    assert!(error.message.contains("underflow") || error.message.contains("normal"));
}

#[test]
fn active_tube_blend_keeps_used_node_radii_when_the_endpoint_radius_is_zero() {
    let data =
        eas3l_compile::curve::tube_buffer(&path(false), &[[0.0, 1.0]], false, [0.0; 3], 0.2, 16384)
            .unwrap();
    let mut value = framed(chain(PRIM_CURVE_TUBE, &data));
    value.prims[0].shape_param = 0.2;
    value.curve_verts[1].data[3] = 0.3;
    let piece = 1 + 2 * data[0][1] as usize;
    value.curve_verts[piece + 4].data[2] = 65.0;
    magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap();
}

#[test]
fn naturally_marked_self_crossing_tube_uses_the_same_payload_proof() {
    let points = [
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
    ];
    let segments: Vec<[[f64; 3]; 4]> = points
        .windows(2)
        .map(|p| {
            [
                p[0],
                std::array::from_fn(|i| (2.0 * p[0][i] + p[1][i]) / 3.0),
                std::array::from_fn(|i| (p[0][i] + 2.0 * p[1][i]) / 3.0),
                p[1],
            ]
        })
        .collect();
    let data =
        eas3l_compile::curve::tube_buffer(&segments, &[[1.0, 1.0]; 3], false, [0.0; 3], 0.2, 16384)
            .unwrap();
    assert!(data[1][3] > 0.0, "actual producer must activate self-blend");
    let mut value = framed(chain(PRIM_CURVE_TUBE, &data));
    value.prims[0].shape_param = 0.2;
    magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap();
}

#[test]
fn actual_packed_rails_cover_sections_caps_twists_and_off_path() {
    for curved in [false, true] {
        for profile in [0, 1, 2, 3, 4] {
            let section = eas3l_compile::curve::RailSection {
                keep_height: false,
                round: 0.1,
                profile,
                ..eas3l_compile::curve::RailSection::STAR
            };
            let data = eas3l_compile::curve::rail_buffer(
                &path(curved),
                &[[0.8, 1.2]],
                &[[0.0, 0.5]],
                false,
                [0.0; 3],
                0.2,
                &section,
                16384,
            )
            .unwrap();
            let mut value = chain(PRIM_CURVE_RAIL, &data);
            value.prims[0].shape_param = 0.2;
            value.prims[0].rounding = 0.05;
            value.prims[0].profile = profile as f32;
            let range = magnitude(&value, &value.prims[0], [2.0; 3], 0)
                .unwrap_or_else(|e| panic!("curved{curved} profile{profile}: {e}"));
            assert!(range.is_finite() && range > 0.8 && range < 1e12);
        }
    }
    // A free square section wholly on one side of its path exercises the
    // separate ceiling/soft quotient branch, using real packed rows.
    let line = [[0.5, -0.5], [1.0, -0.5], [1.0, 0.5], [0.5, 0.5]];
    let section = eas3l_compile::curve::RailSection {
        keep_height: false,
        line: &line,
        sides: 1,
        mirror: false,
        ..eas3l_compile::curve::RailSection::STAR
    };
    let data = eas3l_compile::curve::rail_buffer(
        &path(false),
        &[[1.0, 1.0]],
        &[[0.0, 0.0]],
        false,
        [0.0; 3],
        0.2,
        &section,
        16384,
    )
    .unwrap();
    assert!(data[1][3] > 0.0);
    let mut value = chain(PRIM_CURVE_RAIL, &data);
    value.prims[0].shape_param = 0.2;
    magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap();
}

#[test]
fn extended_rail_section_requires_the_expanded_composition_capacity() {
    let section = eas3l_compile::curve::RailSection {
        keep_height: false,
        round: 0.1,
        profile: 5,
        ..eas3l_compile::curve::RailSection::STAR
    };
    let data = eas3l_compile::curve::rail_buffer(
        &path(false),
        &[[0.8, 1.2]],
        &[[0.0, 0.5]],
        false,
        [0.0; 3],
        0.2,
        &section,
        16384,
    )
    .unwrap();
    assert_eq!(data[1][0], 247.0);
    let mut value = chain(PRIM_CURVE_RAIL, &data);
    value.prims[0].shape_param = 0.2;
    assert_eq!(required_rail_capacity(&value).unwrap(), 247);
    magnitude(&value, &value.prims[0], [2.0; 3], 0).unwrap();
    assert_eq!(
        required_rail_capacity(&chain(PRIM_CURVE_RAIL, &[])).unwrap(),
        160
    );
    assert_eq!(required_rail_capacity(&chain(PRIM_SPHERE, &[])).unwrap(), 0);
}

#[test]
fn rail_refuses_zero_scale_bad_frame_headers_and_overflowing_parameters() {
    let data = eas3l_compile::curve::rail_buffer(
        &path(false),
        &[[1.0, 1.0]],
        &[[0.0, 0.0]],
        false,
        [0.0; 3],
        0.2,
        &eas3l_compile::curve::RailSection::STAR,
        16384,
    )
    .unwrap();
    for corrupt in 0..5 {
        let mut value = chain(PRIM_CURVE_RAIL, &data);
        value.prims[0].shape_param = 0.2;
        let piece_base = 2 + data[1][0] as usize + 2 * data[0][1] as usize;
        match corrupt {
            0 => value.prims[0].shape_param = 0.0,
            1 => value.curve_verts[piece_base + 6].data[0] = 2.0,
            2 => value.curve_verts[1].data[1] = 0.0,
            3 => value.curve_verts[piece_base + 4].data[2] = 1e38,
            4 => value.curve_verts[0].data[1] = 2.0,
            _ => unreachable!(),
        }
        assert!(magnitude(&value, &value.prims[0], [2.0; 3], 7).is_err());
    }
}
