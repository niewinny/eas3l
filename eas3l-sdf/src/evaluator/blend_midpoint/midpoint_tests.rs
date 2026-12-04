use super::*;
use eas3l_schema::booleans::{BOOL_OP_SMOOTH_INTERSECT, BOOL_OP_SMOOTH_UNION};

fn sphere(x: f64) -> Primitive {
    Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, -x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: crate::primitives::PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [1.0; 3],
        bbox_min: [x - 1.0, -1.0, -1.0],
        bbox_max: [x + 1.0, 1.0, 1.0],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    }
}

fn join(op: u32, kind: u32) -> Instruction {
    Instruction {
        op,
        idx: kind as usize,
        blend: 0.4,
        dst: 5,
        src_a: 3,
        src_b: 7,
        ..Default::default()
    }
}

fn fixture(root: Instruction) -> SDFEvaluator {
    SDFEvaluator::new_with_instructions(
        vec![sphere(0.0), sphere(1.2)],
        vec![
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 0,
                dst: 3,
                ..Default::default()
            },
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 1,
                dst: 7,
                ..Default::default()
            },
            root,
        ],
        vec![],
    )
}

fn distances(point: [f64; 3]) -> (f64, f64) {
    let norm = |x: f64| (x * x + point[1] * point[1] + point[2] * point[2]).sqrt() - 1.0;
    (norm(point[0]), norm(point[0] - 1.2))
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn blend_midpoint_boolean_profiles_read_actual_registers_without_culling() {
    let points = [[0.6, 0.8, 0.0], [0.8, 0.9, 0.3], [100.0, 2.0, 3.0]];
    for kind in [
        BOOL_OP_SMOOTH_UNION,
        BOOL_OP_SMOOTH_SUBTRACT,
        BOOL_OP_SMOOTH_INTERSECT,
    ] {
        for profile in 0..5 {
            let mut root = join(OP_BOOLEAN, kind);
            root.profile = profile as f64;
            root.smooth = 0.07;
            let evaluator = fixture(root);
            let values = evaluator.try_evaluate_blend_midpoint(&points).unwrap();
            for (point, row) in points.into_iter().zip(values) {
                let (a, b) = distances(point);
                close(row[0], evaluator.evaluate_single_exact(point));
                close(
                    row[1],
                    if kind == BOOL_OP_SMOOTH_SUBTRACT {
                        a + b
                    } else {
                        a - b
                    },
                );
            }
        }
    }
    let evaluator = fixture(join(OP_HARD_BOOLEAN, BOOL_OP_UNION));
    close(
        evaluator.try_evaluate_blend_midpoint(&points).unwrap()[0][1],
        0.0,
    );
}

#[test]
fn blend_midpoint_carve_reads_the_compiled_hull_operand_and_signed_offset() {
    let mut root = join(OP_CARVE, BOOL_OP_SMOOTH_SUBTRACT);
    root.aux2 = 0.35;
    let evaluator = fixture(root);
    let point = [0.8, 0.9, 0.3];
    let row = evaluator.try_evaluate_blend_midpoint(&[point]).unwrap()[0];
    let (a, b) = distances(point);
    close(row[0], evaluator.evaluate_single_exact(point));
    close(row[1], a + b - 0.35);
}

#[test]
fn blend_midpoint_emboss_uses_the_native_inner_profile_before_balancing() {
    let point = [0.7, 0.8, 0.2];
    let (a, b) = distances(point);
    for strength in [-0.2, 0.2] {
        let mut root = join(OP_EMBOSS, 1);
        root.blend = strength;
        root.profile = 0.3;
        root.aux1 = 0.8;
        root.pad0 = 1;
        root.aux2 = 0.12;
        let evaluator = fixture(root);
        let row = evaluator.try_evaluate_blend_midpoint(&[point]).unwrap()[0];
        let inner = if strength > 0.0 {
            apply_boolean_with_profile(a - strength, b, BOOL_OP_SMOOTH_INTERSECT, 0.8, 1.0, 0.12)
        } else {
            apply_boolean_with_profile(
                b,
                -(a + strength.abs()),
                BOOL_OP_SMOOTH_INTERSECT,
                0.8,
                1.0,
                0.12,
            )
        };
        close(row[0], evaluator.evaluate_single_exact(point));
        close(row[1], if strength > 0.0 { a - inner } else { a + inner });
        assert!((row[1] - if strength > 0.0 { a - b } else { a + b }).abs() > 0.01);
    }
}

#[test]
fn blend_midpoint_unconditionally_reads_a_bool_scope_target_and_keeps_original_tape() {
    let mut evaluator = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_SUBTRACT));
    evaluator.instructions.insert(
        1,
        Instruction {
            op: OP_BOOL_SCOPE,
            idx: 3,
            pad0: 1,
            src_a: 3,
            blend: 0.4,
            ..Default::default()
        },
    );
    evaluator.instructions.push(Instruction {
        op: OP_POP_POINT,
        ..Default::default()
    });
    let point = [100.0, 0.0, 0.0];
    let row = evaluator.try_evaluate_blend_midpoint(&[point]).unwrap()[0];
    let (a, b) = distances(point);
    close(
        row[0],
        apply_boolean_with_profile(a, b, BOOL_OP_SMOOTH_SUBTRACT, 0.4, 0.0, 0.0),
    );
    close(row[1], a + b);
    assert_eq!(evaluator.instructions[1].op, OP_BOOL_SCOPE);
}

#[test]
fn blend_midpoint_world_query_frame_matches_the_local_join() {
    let local = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION));
    let framed = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION))
        .try_with_query_frame(
            RigidQueryFrame::try_new([
                0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, -4.0, 2.0, 1.0,
            ])
            .unwrap(),
        )
        .unwrap();
    let point = [0.6, 0.85, 0.1];
    let world = [10.0 - point[1], -4.0 + point[0], 2.0 + point[2]];
    let expected = local.try_evaluate_blend_midpoint(&[point]).unwrap()[0];
    let actual = framed.try_evaluate_blend_midpoint(&[world]).unwrap()[0];
    close(actual[0], expected[0]);
    close(actual[1], expected[1]);
}

#[test]
fn blend_midpoint_preserves_a_checked_child_rigid_frame() {
    let root = join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION);
    let evaluator = SDFEvaluator::try_new_with_instructions(
        vec![sphere(0.0), sphere(1.2)],
        vec![
            Instruction {
                op: OP_FRAME_ENTER,
                idx: 0,
                pad0: 2,
                ..Default::default()
            },
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 0,
                dst: 0,
                ..Default::default()
            },
            Instruction {
                op: OP_FRAME_EXIT,
                idx: 0,
                pad0: 2,
                src_a: 0,
                dst: 3,
                ..Default::default()
            },
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 1,
                dst: 7,
                ..Default::default()
            },
            root,
        ],
        vec![PrimitiveMirror {
            origin: [0.2, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        }],
    )
    .unwrap();
    let point = [0.7, 0.85, 0.0];
    let row = evaluator.try_evaluate_blend_midpoint(&[point]).unwrap()[0];
    let a = ((point[0] - 0.2).powi(2) + point[1].powi(2)).sqrt() - 1.0;
    let (_, b) = distances(point);
    close(row[0], evaluator.try_evaluate_single_exact(point).unwrap());
    close(row[1], a - b);
}

#[test]
fn blend_midpoint_rejects_unsupported_roots_arrays_and_lattice_residuals() {
    for opcode in [OP_SOLIDIFY, OP_SMOOTH_UNION_N] {
        let mut evaluator = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION));
        evaluator.instructions.push(Instruction {
            op: opcode,
            ..Default::default()
        });
        assert_eq!(
            evaluator.try_evaluate_blend_midpoint(&[]).unwrap_err().kind,
            TapeErrorKind::UnsupportedTape
        );
    }
    let mut zero = join(OP_EMBOSS, 0);
    zero.blend = 0.0;
    assert_eq!(
        fixture(zero)
            .try_evaluate_blend_midpoint(&[])
            .unwrap_err()
            .kind,
        TapeErrorKind::UnsupportedTape
    );
    for opcode in [OP_LATTICE, OP_ARRAY] {
        let mut evaluator = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION));
        evaluator.instructions.insert(
            0,
            Instruction {
                op: opcode,
                ..Default::default()
            },
        );
        assert_eq!(
            evaluator.try_evaluate_blend_midpoint(&[]).unwrap_err().kind,
            TapeErrorKind::UnsupportedTape
        );
    }
}

#[test]
fn blend_midpoint_checked_queries_reject_nonfinite_inputs_and_changed_tables() {
    let mut evaluator = fixture(join(OP_BOOLEAN, BOOL_OP_SMOOTH_UNION));
    assert_eq!(
        evaluator
            .try_evaluate_blend_midpoint(&[[f64::NAN, 0.0, 0.0]])
            .unwrap_err()
            .kind,
        TapeErrorKind::Numeric
    );
    evaluator.primitives.push(sphere(2.4));
    assert_eq!(
        evaluator
            .try_evaluate_blend_midpoint(&[[0.0; 3]])
            .unwrap_err()
            .kind,
        TapeErrorKind::InvalidTape
    );
}
