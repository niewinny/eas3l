//! Direct register tapes and closed-form oracles, independent of the compiler.
use super::*;
use crate::field2::{
    BoundaryRegion, ExtrusionParameters, PlanarLeaf, PlanarLeafSpec, ProfilePayload,
};
use std::sync::Arc;

fn payload(specs: Vec<PlanarLeafSpec>, offset: f64) -> Arc<ProfilePayload> {
    Arc::new(
        ProfilePayload::new(
            specs
                .into_iter()
                .map(|spec| PlanarLeaf::new(spec).unwrap())
                .collect(),
            ExtrusionParameters::new(2.0, offset, 0.0).unwrap(),
        )
        .unwrap(),
    )
}
fn circle(radius: f64) -> PlanarLeafSpec {
    PlanarLeafSpec::Circle {
        center: [0.0; 2],
        radius,
    }
}
fn owner(data: Arc<ProfilePayload>) -> Primitive {
    Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_PROFILE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [2.0; 3],
        bbox_min: [-2.0; 3],
        bbox_max: [2.0; 3],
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
        profile_payload: Some(data),
    }
}
fn leaf(owner: usize, index: usize, dst: usize) -> Instruction {
    Instruction {
        op: OP_PROFILE_LEAF,
        idx: owner,
        pad0: index,
        dst,
        ..Default::default()
    }
}
fn combine(kind: usize, owner: usize, a: usize, b: usize, dst: usize, width: f64) -> Instruction {
    Instruction {
        op: OP_PROFILE_COMBINE,
        idx: kind,
        pad0: owner,
        src_a: a,
        src_b: b,
        dst,
        blend: width,
        ..Default::default()
    }
}
fn lift(owner: usize, src: usize, dst: usize) -> Instruction {
    Instruction {
        op: OP_PROFILE_LIFT,
        idx: owner,
        src_a: src,
        dst,
        ..Default::default()
    }
}
fn evaluator(
    owners: Vec<Primitive>,
    tape: Vec<Instruction>,
    slots: Vec<PrimitiveMirror>,
) -> SDFEvaluator {
    SDFEvaluator::try_new_with_instructions(owners, tape, slots).unwrap()
}
fn simple(data: Arc<ProfilePayload>) -> SDFEvaluator {
    evaluator(
        vec![owner(data)],
        vec![leaf(0, 0, 13), lift(0, 13, 7)],
        vec![],
    )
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
fn enter(slot: usize, skip: usize) -> Instruction {
    Instruction {
        op: OP_FRAME_ENTER,
        idx: slot,
        pad0: skip,
        ..Default::default()
    }
}
fn exit(slot: usize, skip: usize, src: usize, dst: usize) -> Instruction {
    Instruction {
        op: OP_FRAME_EXIT,
        idx: slot,
        pad0: skip,
        src_a: src,
        dst,
        ..Default::default()
    }
}

#[test]
fn annulus_is_combined_in_phi_before_one_lift_scale_and_material_assignment() {
    let mut primitive = owner(payload(vec![circle(2.0), circle(1.0)], 0.0));
    for axis in 0..3 {
        primitive.inv_matrix[axis][axis] = 0.5;
    }
    primitive.min_scale = 2.0;
    let tape = vec![
        leaf(0, 0, 9),
        leaf(0, 1, 14),
        combine(1, 0, 9, 14, 14, 0.0),
        lift(0, 14, 3),
    ];
    assert!(SDFEvaluator::try_new_with_instructions(
        vec![primitive.clone()],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            idx: 0,
            ..Default::default()
        }],
        vec![],
    )
    .is_err());
    let e = evaluator(vec![primitive], tape, vec![]);
    let point = [0.0, 0.0, 6.0];
    assert_eq!(
        e.try_evaluate_single_exact(point).unwrap(),
        2.0 * 2.0f64.sqrt()
    );
    assert_eq!(
        e.evaluate_single(point).to_bits(),
        e.evaluate_single_exact(point).to_bits()
    );
    assert_eq!(
        e.try_evaluate_colors(&[point], &[[0.25, 0.5, 0.75]], &[0.1])
            .unwrap(),
        [[0.25, 0.5, 0.75, 1.0]]
    );
    let gradient = e.try_gradient(&[point], 1e-5).unwrap()[0];
    assert_eq!(gradient[0], 0.0);
    assert_eq!(gradient[1], 0.0);
    assert!((gradient[2] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
}

#[test]
fn owning_inverse_is_used_for_each_leaf_and_lift_with_no_extra_point_frame() {
    let mut primitive = owner(payload(vec![circle(2.0)], 0.0));
    primitive.inv_matrix = [
        [0.0, 1.0, 0.0, -20.0],
        [0.0, 0.0, 1.0, -30.0],
        [1.0, 0.0, 0.0, -10.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let e = evaluator(
        vec![primitive],
        vec![leaf(0, 0, 15), lift(0, 15, 0)],
        vec![],
    );
    assert_eq!(
        e.try_evaluate_single_exact([13.0, 20.0, 30.0]).unwrap(),
        1.0
    );
    assert_eq!(
        e.try_evaluate_single_exact([11.0, 25.0, 30.0]).unwrap(),
        3.0
    );
    let placed = evaluator(
        vec![owner(payload(vec![circle(2.0)], 0.0))],
        vec![
            enter(0, 3),
            leaf(0, 0, 15),
            lift(0, 15, 0),
            exit(0, 3, 0, 0),
        ],
        vec![frame([10.0, 20.0, 30.0])],
    );
    assert_eq!(
        placed
            .try_evaluate_single_exact([15.0, 20.0, 31.0])
            .unwrap(),
        3.0
    );
}

#[test]
fn all_six_boolean_codes_keep_direction_and_tiny_positive_phi_widths() {
    let data = payload(
        vec![
            PlanarLeafSpec::Circle {
                center: [3.0, 0.0],
                radius: 1.0,
            },
            circle(3.0),
        ],
        -1.0,
    );
    for (kind, expected) in [(0, -3.0), (1, 3.0), (2, 2.0), (3, -3.0), (4, 3.0), (5, 2.0)] {
        let width = if kind < 3 { 0.0 } else { 1.0 };
        let e = evaluator(
            vec![owner(data.clone())],
            vec![
                leaf(0, 0, 5),
                leaf(0, 1, 12),
                combine(kind, 0, 5, 12, 5, width),
                lift(0, 5, 1),
            ],
            vec![],
        );
        // The slab dominates the negative interior value at -1.
        assert_eq!(
            e.try_evaluate_single_exact([0.0; 3]).unwrap(),
            f64::max(expected, -1.0)
        );
    }
    for width in [0.0, 1e-8, 1e-20, 1e-300] {
        for kind in [3, 4, 5] {
            let e = evaluator(
                vec![owner(payload(vec![circle(1.0)], -1.0))],
                vec![
                    leaf(0, 0, 13),
                    combine(kind, 0, 13, 13, 13, width),
                    lift(0, 13, 13),
                ],
                vec![],
            );
            let value = e.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap();
            let expected = if kind == 3 { -width / 4.0 } else { width / 4.0 };
            if width == 0.0 {
                assert_eq!(value, 0.0);
            } else {
                assert_eq!(value, expected);
            }
        }
    }
}

#[test]
fn profile_admission_requires_real_payloads_and_owner_typed_registers() {
    let data = payload(vec![circle(1.0)], -1.0);
    let primitives = vec![owner(data.clone()), owner(data.clone())];
    let owners = checked::profile_owners(&primitives);
    let good = vec![leaf(0, 0, 0), lift(0, 0, 0)];
    assert!(validate_instruction_tape(&good, &[], 2).is_err());
    validate_instruction_tape_with_profiles(&good, &[], &owners).unwrap();
    for bad in [
        vec![leaf(0, 1, 0), lift(0, 0, 0)],
        vec![leaf(0, 0, 0)],
        vec![leaf(0, 0, 0), lift(1, 0, 0)],
        vec![
            leaf(0, 0, 0),
            leaf(1, 0, 1),
            combine(0, 0, 0, 1, 0, 0.0),
            lift(0, 0, 0),
        ],
        vec![
            leaf(0, 0, 0),
            Instruction {
                op: OP_SOLIDIFY,
                src_a: 0,
                dst: 0,
                blend: 0.1,
                ..Default::default()
            },
        ],
        vec![leaf(0, 0, 0), combine(0, 0, 0, 0, 0, 0.1), lift(0, 0, 0)],
        vec![leaf(0, 0, 0), combine(6, 0, 0, 0, 0, 0.0), lift(0, 0, 0)],
    ] {
        assert_eq!(
            validate_instruction_tape_with_profiles(&bad, &[], &owners)
                .unwrap_err()
                .kind,
            TapeErrorKind::InvalidTape
        );
    }
    let mut ordinary = primitives[0].clone();
    ordinary.prim_type = crate::primitives::PRIM_SPHERE;
    let missing = [ProfileOwnerRef {
        prim_type: PRIM_PROFILE,
        payload: None,
    }];
    let wrong = [ProfileOwnerRef {
        prim_type: ordinary.prim_type,
        payload: Some(&data),
    }];
    assert!(validate_instruction_tape_with_profiles(&good, &[], &missing).is_err());
    assert!(validate_instruction_tape_with_profiles(&good, &[], &wrong).is_err());
    let empty = payload(
        vec![PlanarLeafSpec::Boundary(Arc::new(
            BoundaryRegion::new(vec![], "empty".into()).unwrap(),
        ))],
        -1.0,
    );
    assert!(
        SDFEvaluator::try_new_with_instructions(vec![owner(empty)], good.clone(), vec![]).is_err()
    );
    let mut reserved = good.clone();
    reserved[0].aux2 = 1.0;
    assert!(validate_instruction_tape_with_profiles(&reserved, &[], &owners).is_err());
    let mut bad_destination = good;
    bad_destination[0].dst = MAX_EVAL_REGISTERS;
    assert!(validate_instruction_tape_with_profiles(&bad_destination, &[], &owners).is_err());
}

#[test]
fn unlifted_phi_cannot_cross_point_mutation_or_escape_a_frame() {
    let primitives = vec![owner(payload(vec![circle(1.0)], -1.0))];
    let owners = checked::profile_owners(&primitives);
    let changed = vec![
        leaf(0, 0, 0),
        Instruction {
            op: OP_TWIST,
            idx: 0,
            ..Default::default()
        },
        lift(0, 0, 0),
    ];
    let mut twist = frame([0.0; 3]);
    twist.blend_radius = 0.5;
    assert!(validate_instruction_tape_with_profiles(&changed, &[twist], &owners).is_err());
    let unfinished = vec![enter(0, 2), leaf(0, 0, 0), exit(0, 2, 0, 0)];
    assert!(
        validate_instruction_tape_with_profiles(&unfinished, &[frame([0.0; 3])], &owners).is_err()
    );
}

#[test]
fn public_owner_and_payload_mutations_fail_closed_without_stale_borrows() {
    let data = payload(vec![circle(1.0)], -1.0);
    let mut e = simple(data.clone());
    assert_eq!(e.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.0);
    e.primitives[0].profile_payload = None;
    assert_eq!(
        e.try_evaluate_single_exact([0.0; 3]).unwrap_err().kind,
        TapeErrorKind::InvalidTape
    );
    e.primitives[0].profile_payload = Some(payload(vec![], -1.0));
    assert!(e.try_evaluate_single_exact([0.0; 3]).is_err());
    e.primitives[0].profile_payload = Some(data);
    e.primitives[0].prim_type = crate::primitives::PRIM_SPHERE;
    assert!(e.try_evaluate_single_exact([0.0; 3]).is_err());
    e.primitives[0].prim_type = PRIM_PROFILE;
    e.primitives[0].profile_payload = Some(payload(vec![circle(2.0)], -1.0));
    assert_eq!(e.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap(), -1.0);
    e.primitives[0].min_scale = 0.0;
    assert_eq!(
        e.try_evaluate_single_exact([0.0; 3]).unwrap_err().kind,
        TapeErrorKind::Numeric
    );
    e.primitives[0].min_scale = 1.0;
    e.primitives[0].inv_matrix[0][0] = f64::NAN;
    assert!(e.try_evaluate_single_exact([0.0; 3]).is_err());
    e.primitives.clear();
    assert!(e.try_evaluate_single_exact([0.0; 3]).is_err());
}

#[test]
fn ordinary_eval_cannot_bypass_profile_lifting_but_unused_owners_stay_valid() {
    let data = payload(vec![circle(1.0)], -1.0);
    let profile = owner(data.clone());
    let eval = Instruction {
        op: OP_EVAL_PRIM,
        idx: 0,
        ..Default::default()
    };
    assert!(SDFEvaluator::try_new_with_instructions(
        vec![profile.clone()],
        vec![eval.clone()],
        vec![]
    )
    .is_err());
    assert!(
        std::panic::catch_unwind(|| SDFEvaluator::new_with_instructions(
            vec![profile.clone()],
            vec![eval.clone()],
            vec![]
        ))
        .is_err()
    );

    let mut sphere = profile.clone();
    sphere.prim_type = crate::primitives::PRIM_SPHERE;
    sphere.half_extents = [1.0; 3];
    sphere.profile_payload = None;
    let unused = SDFEvaluator::try_new_with_instructions(
        vec![sphere.clone(), profile.clone()],
        vec![eval.clone()],
        vec![],
    )
    .unwrap();
    assert_eq!(unused.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.0);

    let mut checked = evaluator(
        vec![sphere],
        vec![enter(0, 2), eval, exit(0, 2, 0, 0)],
        vec![frame([0.0; 3])],
    );
    assert_eq!(checked.try_evaluate_single_exact([0.0; 3]).unwrap(), -1.0);
    checked.primitives[0] = profile;
    assert_eq!(
        checked
            .try_evaluate_single_exact([0.0; 3])
            .unwrap_err()
            .kind,
        TapeErrorKind::InvalidTape
    );
}

#[test]
fn finite_query_overflow_is_an_error_and_not_a_known_empty_field() {
    let e = simple(payload(vec![circle(1.0)], -f64::MAX));
    assert!(!e.is_known_empty());
    assert_eq!(
        e.try_evaluate_single_exact([0.0, 0.0, f64::MAX])
            .unwrap_err()
            .kind,
        TapeErrorKind::Numeric
    );
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(e.try_evaluate_single_exact([value, 0.0, 0.0]).is_err());
    }
}

#[test]
fn parent_and_child_lattice_residuals_survive_phi_and_are_consumed_once() {
    let (head, nodes, count) = field_frame_tests::fan_lattice();
    let mut slots = vec![frame([0.0; 3]), head.clone()];
    slots.extend(nodes.clone());
    let tape = vec![
        field_frame_tests::lattice_op(1, 2, count),
        enter(0, 4),
        field_frame_tests::lattice_op(1, 2, count),
        leaf(0, 0, 0),
        lift(0, 0, 0),
        exit(0, 4, 0, 0),
    ];
    let e = evaluator(vec![owner(payload(vec![circle(0.5)], -1.0))], tape, slots);
    let mut active = 0;
    for y in -5..=5 {
        for z in -5..=5 {
            let point = [0.0, y as f64 * 0.25, z as f64 * 0.25];
            let (parent_point, parent_w, parent_bias) =
                domain_ops::op_ffd_warp(point, &head, &nodes, count);
            let (q, w, bias) = domain_ops::op_ffd_warp(parent_point, &head, &nodes, count);
            let phi = q[0].hypot(q[1]) - 0.5;
            let raw = crate::field2::extrusion_distance(phi, q[2], 2.0, -1.0, 0.0);
            let child = if bias == 0.0 { raw } else { raw - bias / w };
            let expected = if parent_bias == 0.0 {
                child
            } else {
                child - parent_bias / (parent_w * w)
            };
            assert_eq!(
                e.try_evaluate_single_exact(point).unwrap().to_bits(),
                expected.to_bits(),
                "point={point:?}"
            );
            assert_eq!(
                e.try_evaluate_colors(&[point], &[[0.25, 0.5, 0.75]], &[0.0])
                    .unwrap(),
                [[0.25, 0.5, 0.75, 1.0]]
            );
            if parent_bias > 1e-6 && bias > 1e-6 {
                active += 1;
            }
        }
    }
    assert!(
        active > 0,
        "fixture must exercise both actual nonzero Newton residuals"
    );
}

#[test]
fn known_empty_is_distinct_validates_world_queries_and_has_no_surface_channels() {
    let e = SDFEvaluator::new_known_empty();
    assert!(e.is_known_empty());
    assert!(e.has_checked_tape_ops());
    let points = [[0.0; 3], [f64::MAX, -f64::MAX, f64::MAX]];
    assert_eq!(e.try_evaluate(&points).unwrap(), vec![f64::INFINITY; 2]);
    assert_eq!(e.evaluate_exact(&points), vec![f64::INFINITY; 2]);
    assert_eq!(e.evaluate_single(points[1]), f64::INFINITY);
    assert_eq!(
        e.try_gradient(&[points[0]], 1e-4).unwrap_err().code(),
        "NO_SURFACE"
    );
    assert_eq!(
        e.try_evaluate_colors(&[points[0]], &[], &[])
            .unwrap_err()
            .code(),
        "NO_SURFACE"
    );
    assert!(e.try_gradient(&[], 1e-4).unwrap().is_empty());
    assert!(e.try_evaluate_colors(&[], &[], &[]).unwrap().is_empty());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let point = [value, 0.0, 0.0];
        assert_eq!(
            e.try_evaluate_single(point).unwrap_err().kind,
            TapeErrorKind::Numeric
        );
        assert_eq!(
            e.try_gradient(&[point], 1e-4).unwrap_err().kind,
            TapeErrorKind::Numeric
        );
        assert_eq!(
            e.try_evaluate_colors(&[point], &[], &[]).unwrap_err().kind,
            TapeErrorKind::Numeric
        );
    }
    let no_tape = SDFEvaluator::new_with_instructions(vec![], vec![], vec![]);
    assert!(!no_tape.is_known_empty());
    assert_eq!(no_tape.evaluate_single([0.0; 3]), 1e10);
    let mut forward = IDENTITY_QUERY_MATRIX_F64;
    forward[12] = 1e308;
    let framed = SDFEvaluator::new_known_empty()
        .try_with_query_frame(RigidQueryFrame::try_new(forward).unwrap())
        .unwrap();
    assert_eq!(
        framed
            .try_evaluate_single_exact([-f64::MAX, 0.0, 0.0])
            .unwrap(),
        f64::INFINITY
    );
    assert!(std::panic::catch_unwind(|| e.gradient_single([0.0; 3], 1e-4)).is_err());
    assert!(std::panic::catch_unwind(|| e.evaluate_colors(&[[0.0; 3]], &[], &[])).is_err());
}

#[test]
fn other_leaf_kinds_and_analytic_arc_holes_follow_the_same_flat_lift() {
    for (spec, point, expected) in [
        (
            PlanarLeafSpec::Box {
                center: [1.0, 2.0],
                half_extents: [2.0, 3.0],
            },
            [6.0, 9.0, 0.0],
            5.0,
        ),
        (
            PlanarLeafSpec::HalfPlane {
                origin: [0.0; 2],
                normal: [0.6, 0.8],
            },
            [3.0, 4.0, 0.0],
            5.0,
        ),
    ] {
        assert_eq!(
            simple(payload(vec![spec], -1.0))
                .try_evaluate_single_exact(point)
                .unwrap(),
            expected
        );
    }
    let loop_for = |radius: f64, reverse: bool| {
        let points = [[radius, 0.0], [0.0, radius], [-radius, 0.0], [0.0, -radius]];
        let spans = (0..4)
            .map(|i| {
                crate::field2::BoundarySpan::new(
                    Some(format!("source-{radius}-{i}")),
                    "arc".into(),
                    crate::field2::Span2::Arc(
                        crate::field2::Arc2::new(points[i], points[(i + 1) % 4], [0.0; 2], false)
                            .unwrap(),
                    ),
                    0.0,
                    1.0,
                )
                .unwrap()
            })
            .collect();
        let loop_ = crate::field2::BoundaryLoop::new(spans).unwrap();
        if reverse {
            loop_.reversed()
        } else {
            loop_
        }
    };
    let region = BoundaryRegion::new(
        vec![loop_for(2.0, false), loop_for(1.0, true)],
        "annulus".into(),
    )
    .unwrap();
    let e = simple(payload(
        vec![PlanarLeafSpec::Boundary(Arc::new(region))],
        -1.0,
    ));
    assert_eq!(e.try_evaluate_single_exact([0.0, 0.0, 0.0]).unwrap(), 1.0);
    assert_eq!(e.try_evaluate_single_exact([1.5, 0.0, 0.0]).unwrap(), -0.5);
    assert_eq!(
        e.try_evaluate_single_exact([0.0, 0.0, 2.0]).unwrap(),
        2.0f64.sqrt()
    );
}
