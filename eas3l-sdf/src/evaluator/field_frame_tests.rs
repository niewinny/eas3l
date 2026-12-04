//! Independent direct-tape checks. These fixtures do not invoke the compiler.
use super::*;
use crate::booleans::{
    op_smooth_union_n, op_smooth_union_n_encoded, op_smooth_union_n_encoded_weights,
    ENCODED_UNION_N_FLOOR,
};
use crate::primitives::{PRIM_BOX, PRIM_SPHERE};

fn sphere(radius: f64) -> Primitive {
    Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [radius; 3],
        bbox_min: [-radius; 3],
        bbox_max: [radius; 3],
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

fn frame(origin: [f64; 3]) -> PrimitiveMirror {
    PrimitiveMirror {
        origin,
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    }
}

fn eval(idx: usize, dst: usize) -> Instruction {
    Instruction {
        op: OP_EVAL_PRIM,
        idx,
        dst,
        ..Default::default()
    }
}

fn enter(idx: usize, offset: usize) -> Instruction {
    Instruction {
        op: OP_FRAME_ENTER,
        idx,
        pad0: offset,
        ..Default::default()
    }
}

fn exit(idx: usize, offset: usize, src: usize, dst: usize) -> Instruction {
    Instruction {
        op: OP_FRAME_EXIT,
        idx,
        pad0: offset,
        src_a: src,
        dst,
        ..Default::default()
    }
}

fn merge(selectors: &[usize], dst: usize, blend: f64) -> Instruction {
    let mut ins = Instruction {
        op: OP_SMOOTH_UNION_N,
        idx: selectors.len(),
        dst,
        blend,
        ..Default::default()
    };
    for (n, &source) in selectors.iter().enumerate() {
        if n < 8 {
            ins.pad0 |= source << (4 * n);
        } else {
            ins.pad1 |= source << (4 * (n - 8));
        }
    }
    ins
}

fn admitted(
    prims: Vec<Primitive>,
    tape: Vec<Instruction>,
    slots: Vec<PrimitiveMirror>,
) -> SDFEvaluator {
    SDFEvaluator::try_new_with_instructions(prims, tape, slots).unwrap()
}

fn norm(p: [f64; 3]) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

#[test]
fn proper_frame_uses_inverse_query_and_produces_an_explicit_root_register() {
    let mut shape = sphere(1.0);
    shape.prim_type = PRIM_BOX;
    shape.half_extents = [0.25, 1.0, 0.5];
    let mut placement = frame([3.0, -2.0, 0.0]);
    placement.axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let e = admitted(
        vec![shape],
        vec![enter(0, 2), eval(0, 4), exit(0, 2, 4, 7)],
        vec![placement],
    );
    assert!(e.has_checked_tape_ops());
    assert_eq!(
        e.try_evaluate_single_exact([3.75, -2.0, 0.0]).unwrap(),
        -0.25
    );
    assert_eq!(e.try_evaluate_single_exact([3.0, -1.25, 0.0]).unwrap(), 0.5);
    // The source bbox is around zero. No old per-EVAL envelope may cull the
    // framed box or restrict exact script queries to a declared support box.
    let far = e.try_evaluate_single_exact([3.0, 100.0, 0.0]).unwrap();
    assert_eq!(far, 101.75);
    assert_eq!(e.evaluate_single_exact([3.0, -1.25, 0.0]), 0.5);
    let g = e.try_gradient(&[[3.0, -1.25, 0.0]], 0.125).unwrap();
    assert_eq!(g, vec![[0.0, 1.0, 0.0]]);
}

#[test]
fn n_way_reads_all_sixteen_unsigned_selectors_before_any_aliased_write() {
    let prims = vec![sphere(0.5); 16];
    let colors: Vec<_> = (0..16).map(|n| [n as f32, (15 - n) as f32, 0.25]).collect();
    for dst in 0..16 {
        let mut tape: Vec<_> = (0..16).map(|n| eval(n, n)).collect();
        let n = merge(&(0..16).collect::<Vec<_>>(), dst, 0.25);
        assert_eq!(n.pad1 as u32, 0xfedc_ba98);
        tape.push(n);
        let e = admitted(prims.clone(), tape, Vec::new());
        assert_eq!(e.try_evaluate_single_exact([0.0; 3]).unwrap(), -0.6171875);
        assert_eq!(
            e.try_evaluate_colors(&[[0.0; 3]], &colors, &[0.5; 16])
                .unwrap(),
            vec![[7.5, 7.5, 0.25, 1.0]]
        );
    }
}

#[test]
fn n_way_duplicate_selectors_and_one_input_have_literal_value_semantics() {
    let e = admitted(
        vec![sphere(1.0)],
        vec![eval(0, 15), merge(&[15, 15, 15], 15, 0.75)],
        Vec::new(),
    );
    assert_eq!(e.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.25);
    for width in [0.0, 0.1, 4.0] {
        let e = admitted(
            vec![sphere(1.0)],
            vec![eval(0, 6), merge(&[6], 3, width)],
            Vec::new(),
        );
        assert_eq!(
            e.try_evaluate_single_exact([0.0; 3]).unwrap().to_bits(),
            (-1.0f64).to_bits()
        );
    }
}

#[test]
fn encoded_width_floor_is_strict_and_old_f64_threshold_is_unchanged() {
    let floor = ENCODED_UNION_N_FLOOR;
    let below = f32::from_bits(floor.to_bits() - 1);
    let above = f32::from_bits(floor.to_bits() + 1);
    assert!(f64::from(floor) < 0.0001);
    assert_eq!(op_smooth_union_n_encoded(&[0.0, 0.0], below).to_bits(), 0);
    for width in [floor, above] {
        assert_eq!(
            op_smooth_union_n_encoded(&[0.0, 0.0], width),
            -f64::from(width) / 4.0
        );
        let e = admitted(
            vec![sphere(1.0); 2],
            vec![eval(0, 0), eval(1, 1), merge(&[0, 1], 0, f64::from(width))],
            Vec::new(),
        );
        assert_eq!(
            e.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap(),
            -f64::from(width) / 4.0
        );
    }
    // The legacy helper still hardens the widened encoded floor, and blends
    // at its own literal f64 floor. Neither existing helper is redefined.
    assert_eq!(
        op_smooth_union_n(&[0.0, 0.0], f64::from(floor)).to_bits(),
        0
    );
    assert_eq!(
        op_smooth_union_n(&[0.0, 0.0], 0.0001).to_bits(),
        0xbefa_36e2_eb1c_432c
    );
}

#[test]
fn original_union_helper_keeps_frozen_base_bit_patterns() {
    // Captured by compiling the unmodified helper as `booleans.rs` held it
    // before the change. No algebraic oracle rewrites.
    for (values, width, bits) in [
        (vec![0.0, 0.0], 0.0001, 0xbefa_36e2_eb1c_432c),
        (vec![0.0, 0.25, 4.0], 1.0, 0xbfc2_0000_0000_0000),
        (vec![3.0, -1.0, 0.25, -0.5], 2.0, 0xbff4_8000_0000_0000),
        (vec![-0.0, 0.0], 0.0, 0x0000_0000_0000_0000),
        (vec![0.0, -0.0], 0.0, 0x8000_0000_0000_0000),
        (
            vec![1.0e10, 1.0e10 + 0.5, 1.0e10 + 0.75],
            1.0,
            0x4202_a05f_1fff_8000,
        ),
        (vec![-0.5; 16], 0.25, 0xbfe3_c000_0000_0000),
    ] {
        assert_eq!(op_smooth_union_n(&values, width).to_bits(), bits);
    }
}

#[test]
fn zero_bias_identity_frame_preserves_old_vm_value_and_color_bits() {
    let mut b = sphere(0.75);
    b.inv_matrix[0][3] = -0.5;
    b.bbox_min[0] -= 0.5;
    b.bbox_max[0] += 0.5;
    let prims = vec![sphere(1.0), b];
    let tape = vec![
        eval(0, 0),
        eval(1, 1),
        Instruction {
            op: OP_BOOLEAN,
            idx: 3,
            src_a: 0,
            src_b: 1,
            dst: 1,
            blend: 0.25,
            ..Default::default()
        },
        Instruction {
            op: OP_SOLIDIFY,
            src_a: 1,
            dst: 0,
            blend: 0.125,
            ..Default::default()
        },
    ];
    let legacy = SDFEvaluator::new_with_instructions(prims.clone(), tape.clone(), Vec::new());
    assert!(!legacy.has_checked_tape_ops());
    let mut framed = vec![enter(0, tape.len() + 1)];
    framed.extend(tape);
    framed.push(exit(0, framed.len(), 0, 7));
    let checked = admitted(prims, framed, vec![frame([0.0; 3])]);
    let points: Vec<_> = (-8..=8)
        .flat_map(|x| (-4..=4).map(move |y| [x as f64 / 4.0, y as f64 / 4.0, 0.125]))
        .collect();
    let a = legacy.evaluate_exact(&points);
    let b = checked.try_evaluate_exact(&points).unwrap();
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let colors = [[0.125, 0.75, 0.25], [0.5, 0.25, 1.0]];
    assert_eq!(
        legacy.evaluate_colors(&points, &colors, &[0.25, 0.75]),
        checked
            .try_evaluate_colors(&points, &colors, &[0.25, 0.75])
            .unwrap()
    );
}

#[test]
fn simplex_weights_match_independent_active_set_and_distance_derivatives() {
    let values = [0.0, 0.25, 4.0];
    let p = op_smooth_union_n_encoded_weights(&values, 1.0);
    assert_eq!(p.active, 2);
    assert_eq!(&p.weights[..3], &[0.625, 0.375, 0.0]);
    assert_eq!(p.value, -0.140625);
    for n in 0..3 {
        let mut a = values;
        let mut b = values;
        let h = 1.0 / 65536.0;
        a[n] += h;
        b[n] -= h;
        let derivative =
            (op_smooth_union_n_encoded(&a, 1.0) - op_smooth_union_n_encoded(&b, 1.0)) / (2.0 * h);
        assert_eq!(derivative, p.weights[n]);
    }
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        assert_eq!(
            op_smooth_union_n_encoded(&order.map(|i| values[i]), 1.0),
            p.value
        );
    }
}

#[test]
fn inactive_color_and_equal_minimum_ties_do_not_contaminate_hard_selection() {
    let colors = [[0.25, 0.5, 0.75], [f32::NAN; 3]];
    let e = admitted(
        vec![sphere(1.0), sphere(0.25)],
        vec![eval(0, 0), eval(1, 1), merge(&[0, 1], 1, 0.1)],
        Vec::new(),
    );
    assert_eq!(
        e.try_evaluate_colors(&[[0.0; 3]], &colors, &[0.0; 2])
            .unwrap(),
        vec![[0.25, 0.5, 0.75, 1.0]]
    );
    let ties = admitted(
        vec![sphere(1.0); 2],
        vec![eval(0, 0), eval(1, 1), merge(&[1, 0], 0, 0.0)],
        Vec::new(),
    );
    assert_eq!(
        ties.try_evaluate_colors(&[[0.0; 3]], &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0.0; 2])
            .unwrap(),
        vec![[0.0, 1.0, 0.0, 1.0]]
    );
    for values in [[-0.0, 0.0], [0.0, -0.0]] {
        assert_eq!(
            op_smooth_union_n_encoded(&values, 0.0).to_bits(),
            op_smooth_union_n(&values, 0.0).to_bits()
        );
    }
}

#[test]
fn n_way_propagates_material_reach_for_a_subsequent_join() {
    let mut tape = vec![eval(0, 0), eval(1, 1), merge(&[0, 1], 0, 0.0), eval(2, 1)];
    tape.push(Instruction {
        op: OP_HARD_BOOLEAN,
        idx: 0,
        dst: 0,
        src_a: 0,
        src_b: 1,
        ..Default::default()
    });
    let e = admitted(
        vec![sphere(1.0), sphere(0.75), sphere(0.5)],
        tape,
        Vec::new(),
    );
    let colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // The selected first leaf has zero reach, but N retains the second leaf's
    // reach 2. The next hard join therefore blends at min(2,2), not zero.
    let got = e
        .try_evaluate_colors(&[[0.0; 3]], &colors, &[0.0, 2.0, 2.0])
        .unwrap();
    assert_eq!(got, vec![[0.625, 0.0, 0.375, 1.0]]);
}

#[test]
fn checked_frames_keep_placement_and_only_the_checked_vm_has_frame_state() {
    let tape = vec![enter(0, 2), eval(0, 0), exit(0, 2, 0, 0)];
    let e = admitted(vec![sphere(1.0)], tape, vec![frame([10.0, 0.0, 0.0])]);
    assert_eq!(e.try_evaluate_single_exact([10.0, 0.0, 0.0]).unwrap(), -1.0);
    assert_eq!(
        std::mem::size_of::<<super::checked_vm::LegacyVm as super::checked_vm::VmPolicy>::State>(),
        0
    );
    assert!(
        std::mem::size_of::<<super::checked_vm::CheckedVm as super::checked_vm::VmPolicy>::State>()
            > 0
    );
}

#[test]
fn frame_admission_refuses_improper_and_nonfinite_encoded_frames() {
    let tape = vec![enter(0, 2), eval(0, 0), exit(0, 2, 0, 0)];
    let mut bad = Vec::new();
    let mut reflected = frame([0.0; 3]);
    reflected.axes[0][0] = -1.0;
    bad.push(reflected);
    let mut scaled = frame([0.0; 3]);
    scaled.axes[0][0] = 2.0;
    bad.push(scaled);
    let mut shear = frame([0.0; 3]);
    shear.axes[0][1] = 0.1;
    bad.push(shear);
    let mut overflow = frame([0.0; 3]);
    overflow.origin[0] = f64::MAX;
    bad.push(overflow);
    let mut reserved = frame([0.0; 3]);
    reserved.flags = 1;
    bad.push(reserved);
    for slot in bad {
        let issue =
            SDFEvaluator::try_new_with_instructions(vec![sphere(1.0)], tape.clone(), vec![slot])
                .err()
                .unwrap();
        assert_eq!(issue.kind, TapeErrorKind::InvalidTape);
    }
}

#[test]
fn structural_and_dataflow_failures_are_refusals_without_register_backfill() {
    let good = vec![enter(0, 2), eval(0, 0), exit(0, 2, 0, 0)];
    let mut failures = Vec::new();
    let mut t = good.clone();
    t[0].pad0 = 1;
    failures.push(t);
    let mut t = good.clone();
    t[2].src_a = 1;
    failures.push(t);
    let mut t = good.clone();
    t[1].dst = 16;
    failures.push(t);
    let mut t = good.clone();
    t[2].idx = 1;
    failures.push(t);
    let mut t = good.clone();
    t.insert(
        2,
        Instruction {
            op: OP_POP_POINT,
            ..Default::default()
        },
    );
    failures.push(t);
    failures.push(vec![eval(0, 0), merge(&[0, 1], 0, 0.0)]);
    let mut t = vec![eval(0, 0), merge(&[0], 0, 0.0)];
    t[1].idx = 17;
    failures.push(t);
    let mut t = vec![eval(0, 0), merge(&[0], 0, 0.0)];
    t[1].idx = 0;
    failures.push(t);
    let mut t = vec![eval(0, 0), merge(&[0], 0, 0.0)];
    t[1].pad1 = 0x1000;
    failures.push(t);
    let mut t = vec![eval(0, 0), merge(&[0], 0, 0.0)];
    t[1].blend = -1.0;
    failures.push(t);
    // A new tape with default dst slots is explicit, never reinterpreted as a
    // stack-order tape to repair a missing input register.
    failures.push(vec![eval(0, 0), eval(0, 0), merge(&[0, 1], 0, 0.1)]);
    // A child cannot read a parent register or overwrite one held for later.
    failures.push(vec![
        eval(0, 0),
        enter(0, 2),
        merge(&[0], 1, 0.0),
        exit(0, 2, 1, 1),
    ]);
    failures.push(vec![
        eval(0, 0),
        enter(0, 2),
        eval(0, 0),
        exit(0, 2, 0, 1),
        merge(&[0, 1], 1, 0.1),
    ]);
    failures.push(vec![
        enter(0, 2),
        eval(0, 0),
        exit(0, 2, 0, 1),
        merge(&[0, 1], 1, 0.1),
    ]);
    for (n, tape) in failures.into_iter().enumerate() {
        assert!(
            SDFEvaluator::try_new_with_instructions(vec![sphere(1.0)], tape, vec![frame([0.0; 3])])
                .is_err(),
            "case {n}"
        );
    }
}

#[test]
fn checked_tapes_refuse_legacy_array_and_boolean_short_circuit_state() {
    for op in [OP_ARRAY, OP_BOOL_SCOPE] {
        let mut tape = vec![eval(0, 0), merge(&[0], 0, 0.0)];
        tape.insert(
            0,
            Instruction {
                op,
                ..Default::default()
            },
        );
        let issue = SDFEvaluator::try_new_with_instructions(vec![sphere(1.0)], tape, Vec::new())
            .err()
            .unwrap();
        assert_eq!(issue.kind, TapeErrorKind::UnsupportedTape);
    }
}

#[test]
fn frame_protects_parent_liveness_at_the_matching_exit_boundary() {
    let tape = vec![
        eval(0, 0),
        enter(0, 2),
        eval(0, 0),
        exit(0, 2, 0, 1),
        merge(&[0, 1], 1, 0.25),
    ];
    let issue =
        SDFEvaluator::try_new_with_instructions(vec![sphere(1.0)], tape, vec![frame([0.0; 3])])
            .err()
            .unwrap();
    assert_eq!(issue.instruction, Some(2));
    assert!(issue.message.contains("overwrites a parent register"));
}

#[test]
fn public_primitive_length_mutation_is_a_checked_error() {
    let mut e = admitted(
        vec![sphere(1.0)],
        vec![eval(0, 0), merge(&[0], 0, 0.0)],
        Vec::new(),
    );
    e.primitives.clear();
    let issue = e.try_evaluate_single_exact([0.0; 3]).unwrap_err();
    assert_eq!(issue.kind, TapeErrorKind::InvalidTape);
}

#[test]
fn checked_program_budgets_and_complete_point_depth_refuse_before_execution() {
    let nested = |depth: usize| {
        let mut tape = Vec::new();
        for i in 0..depth {
            tape.push(enter(0, 2 * (depth - i)));
        }
        tape.push(eval(0, 0));
        for i in 0..depth {
            tape.push(exit(0, 2 * (i + 1), 0, 0));
        }
        tape
    };
    let good = admitted(
        vec![sphere(1.0)],
        nested(MAX_POINT_STACK - 1),
        vec![frame([0.0; 3])],
    );
    assert_eq!(good.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.0);
    assert!(SDFEvaluator::try_new_with_instructions(
        vec![sphere(1.0)],
        nested(MAX_POINT_STACK),
        vec![frame([0.0; 3])]
    )
    .is_err());
    let base = vec![eval(0, 0), merge(&[0], 0, 0.0)];
    assert!(SDFEvaluator::try_new_with_instructions(
        vec![sphere(1.0); eas3l_schema::limits::MAX_PRIMITIVES + 1],
        base.clone(),
        Vec::new()
    )
    .is_err());
    let mut oversized = vec![eval(0, 0); eas3l_schema::limits::MAX_INSTRUCTIONS];
    oversized.push(merge(&[0], 0, 0.0));
    assert!(
        SDFEvaluator::try_new_with_instructions(vec![sphere(1.0)], oversized, Vec::new()).is_err()
    );
    assert!(SDFEvaluator::try_new_with_instructions(
        vec![sphere(1.0)],
        base,
        vec![frame([0.0; 3]); eas3l_schema::limits::MAX_MIRRORS + 1]
    )
    .is_err());
}

#[test]
fn numeric_failure_is_query_local_and_does_not_bound_twist_to_the_bbox() {
    let mut warp = frame([0.0; 3]);
    warp.blend_radius = 0.125;
    warp.flags = 2;
    let tape = vec![
        enter(0, 3),
        Instruction {
            op: OP_TWIST,
            idx: 1,
            ..Default::default()
        },
        eval(0, 0),
        exit(0, 3, 0, 0),
    ];
    let e = admitted(vec![sphere(1.0)], tape, vec![frame([0.0; 3]), warp.clone()]);
    let point = [1.0e6, 0.0, 0.0];
    assert_eq!(e.try_evaluate_single_exact(point).unwrap(), 999999.0);
    assert!(e
        .try_evaluate_single_exact([f64::INFINITY, 0.0, 0.0])
        .is_err());
    assert_eq!(e.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.0);
    warp.blend_radius = 1.0e300;
    let t = Instruction {
        op: OP_TWIST,
        idx: 1,
        ..Default::default()
    };
    let tape = vec![enter(0, 4), t.clone(), t, eval(0, 0), exit(0, 4, 0, 0)];
    let e = admitted(vec![sphere(1.0)], tape, vec![frame([0.0; 3]), warp]);
    let issue = e.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap_err();
    assert_eq!(issue.kind, TapeErrorKind::Numeric);
    assert_eq!(issue.code(), "UNREPRESENTABLE_TAPE_QUERY");
}

// An authored ninety-degree fan cage. Its nonzero Newton residual provides a
// real correction state: no injected VM bias or duplicated inverse algorithm.
pub(super) fn fan_lattice() -> (PrimitiveMirror, Vec<PrimitiveMirror>, usize) {
    let mut controls = Vec::new();
    let mut max_norm = 0.0f64;
    for k in 0..5 {
        let theta = std::f64::consts::FRAC_PI_2 * k as f64 / 4.0;
        for j in 0..3 {
            for _i in 0..3 {
                let y = -1.0 + j as f64;
                let z = 0.5 * k as f64;
                let d = [
                    0.0,
                    y * theta.cos() - z * theta.sin() - y,
                    y * theta.sin() + z * theta.cos() - z,
                ];
                max_norm = max_norm.max(norm(d));
                controls.push(d);
            }
        }
    }
    let mut head = frame([0.0; 3]);
    head.axes = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
    head.flags = 3 | (3 << 8) | (5 << 16);
    head.blend_radius = 2.0 * max_norm;
    let payload = controls
        .chunks(4)
        .map(|chunk| {
            let at = |i| chunk.get(i).copied().unwrap_or([0.0; 3]);
            PrimitiveMirror {
                origin: at(0),
                axes: [at(1), at(2), at(3)],
                ..frame([0.0; 3])
            }
        })
        .collect();
    (head, payload, controls.len())
}

pub(super) fn lattice_op(head: usize, payload: usize, count: usize) -> Instruction {
    Instruction {
        op: OP_LATTICE,
        idx: head,
        pad0: payload,
        aux1: count as f64,
        ..Default::default()
    }
}

fn corrected_sphere(
    point: [f64; 3],
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
) -> (f64, f64, f64, [f64; 3]) {
    let (q, w, b) = domain_ops::op_ffd_warp(point, head, payload, count);
    let raw = norm(q) - 0.5;
    (if b == 0.0 { raw } else { raw - b / w }, w, b, q)
}

#[test]
fn sibling_lattice_bias_is_materialized_once_before_n_way_union() {
    let (head, payload, count) = fan_lattice();
    let mut slots = vec![frame([0.0; 3]), frame([0.0, 0.25, 0.0]), head.clone()];
    slots.extend(payload.clone());
    let e = admitted(
        vec![sphere(0.5)],
        vec![
            enter(0, 3),
            lattice_op(2, 3, count),
            eval(0, 0),
            exit(0, 3, 0, 0),
            enter(1, 3),
            lattice_op(2, 3, count),
            eval(0, 1),
            exit(1, 3, 1, 1),
            merge(&[0, 1], 0, 2.0),
        ],
        slots,
    );
    let mut residual_cases = 0;
    for y in -7..=7 {
        for z in -7..=7 {
            let p = [0.0, y as f64 * 0.2, z as f64 * 0.2];
            let a = corrected_sphere(p, &head, &payload, count);
            let b = corrected_sphere([p[0], p[1] - 0.25, p[2]], &head, &payload, count);
            let want = op_smooth_union_n_encoded(&[a.0, b.0], 2.0);
            let got = e.try_evaluate_single_exact(p).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "p={p:?}, a={a:?}, b={b:?}");
            if a.2 > 1e-6 && b.2 > 1e-6 && (a.0 - b.0).abs() < 2.0 {
                residual_cases += 1;
            }
        }
    }
    assert!(
        residual_cases > 0,
        "fixture must exercise active sibling residuals"
    );
}

#[test]
fn nested_lattice_frames_restore_the_parent_residual_and_factor_once() {
    let (head, payload, count) = fan_lattice();
    let mut slots = vec![frame([0.0; 3]), head.clone()];
    slots.extend(payload.clone());
    let inner = vec![
        lattice_op(1, 2, count),
        enter(0, 3),
        lattice_op(1, 2, count),
        eval(0, 0),
        exit(0, 3, 0, 0),
    ];
    let e = admitted(vec![sphere(0.5)], inner.clone(), slots.clone());
    let mut nested = vec![enter(0, inner.len() + 1)];
    nested.extend(inner);
    nested.push(exit(0, nested.len(), 0, 0));
    let nested = admitted(vec![sphere(0.5)], nested, slots);
    let mut active = 0;
    for y in -5..=5 {
        for z in -5..=5 {
            let p = [0.0, y as f64 * 0.25, z as f64 * 0.25];
            let (q, parent_w, parent_b) = domain_ops::op_ffd_warp(p, &head, &payload, count);
            let child = corrected_sphere(q, &head, &payload, count);
            let want = if parent_b == 0.0 {
                child.0
            } else {
                child.0 - parent_b / (parent_w * child.1)
            };
            assert_eq!(
                e.try_evaluate_single_exact(p).unwrap().to_bits(),
                want.to_bits(),
                "p={p:?}"
            );
            assert_eq!(
                nested.try_evaluate_single_exact(p).unwrap().to_bits(),
                want.to_bits(),
                "nested p={p:?}"
            );
            if parent_b > 1e-6 && child.2 > 1e-6 {
                active += 1;
            }
        }
    }
    assert!(
        active > 0,
        "fixture must have live parent and child corrections"
    );
}

#[test]
fn parent_bias_is_restored_once_after_sibling_correction_and_factor_merge() {
    let (head, payload, count) = fan_lattice();
    let offset = 1.0 / 64.0;
    let mut slots = vec![frame([0.0; 3]), frame([0.0, offset, 0.0]), head.clone()];
    slots.extend(payload.clone());
    let e = admitted(
        vec![sphere(0.5)],
        vec![
            lattice_op(2, 3, count),
            enter(0, 3),
            lattice_op(2, 3, count),
            eval(0, 0),
            exit(0, 3, 0, 0),
            enter(1, 3),
            lattice_op(2, 3, count),
            eval(0, 1),
            exit(1, 3, 1, 1),
            merge(&[0, 1], 0, 2.0),
        ],
        slots,
    );
    let mut active = 0;
    for y in -5..=5 {
        for z in -5..=5 {
            let p = [0.0, y as f64 * 0.25, z as f64 * 0.25];
            let (q, w, b) = domain_ops::op_ffd_warp(p, &head, &payload, count);
            let a = corrected_sphere(q, &head, &payload, count);
            let c = corrected_sphere([q[0], q[1] - offset, q[2]], &head, &payload, count);
            let merged = op_smooth_union_n_encoded(&[a.0, c.0], 2.0);
            let want = if b == 0.0 {
                merged
            } else {
                merged - b / (w * a.1.min(c.1))
            };
            assert_eq!(
                e.try_evaluate_single_exact(p).unwrap().to_bits(),
                want.to_bits(),
                "p={p:?}"
            );
            if b > 1e-6 && a.2 > 1e-6 && c.2 > 1e-6 {
                active += 1;
            }
        }
    }
    assert!(
        active > 0,
        "fixture must exercise all three nonzero residuals"
    );
}
