//! World-facing evaluator parity for LOCAL SDF storage.

use eas3l_sdf::bvh::Aabb;
use eas3l_sdf::evaluator::{
    Instruction, Primitive, RigidQueryFrame, RigidQueryFrameError, RigidQueryMatrix, SDFEvaluator,
    OP_EVAL_PRIM, OP_HARD_BOOLEAN,
};
use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE};
use nalgebra::Matrix4;

const IDENTITY_COL: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, // column 0
    0.0, 1.0, 0.0, 0.0, // column 1
    0.0, 0.0, 1.0, 0.0, // column 2
    0.0, 0.0, 0.0, 1.0, // column 3
];

fn rigid_z(angle: f64, translation: [f64; 3]) -> [f64; 16] {
    let (sin, cos) = angle.sin_cos();
    [
        cos,
        sin,
        0.0,
        0.0,
        -sin,
        cos,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        translation[0],
        translation[1],
        translation[2],
        1.0,
    ]
}

fn transform_point(matrix: &[f64; 16], point: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    ]
}

fn transform_vector(matrix: &[f64; 16], vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * vector[0] + matrix[4] * vector[1] + matrix[8] * vector[2],
        matrix[1] * vector[0] + matrix[5] * vector[1] + matrix[9] * vector[2],
        matrix[2] * vector[0] + matrix[6] * vector[1] + matrix[10] * vector[2],
    ]
}

fn transform_aabb(matrix: &[f64; 16], bounds: Aabb) -> Aabb {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let point = [
            if corner & 1 == 0 {
                bounds.min[0]
            } else {
                bounds.max[0]
            },
            if corner & 2 == 0 {
                bounds.min[1]
            } else {
                bounds.max[1]
            },
            if corner & 4 == 0 {
                bounds.min[2]
            } else {
                bounds.max[2]
            },
        ];
        let world_point = transform_point(matrix, point);
        for axis in 0..3 {
            min[axis] = min[axis].min(world_point[axis]);
            max[axis] = max[axis].max(world_point[axis]);
        }
    }
    Aabb::new(min, max)
}

fn inverse_row_major(forward_column_major: &[f64; 16]) -> [[f64; 4]; 4] {
    let inverse = Matrix4::from_column_slice(forward_column_major)
        .try_inverse()
        .expect("test residual must be invertible");
    std::array::from_fn(|row| std::array::from_fn(|column| inverse[(row, column)]))
}

fn primitive(
    prim_type: u32,
    half_extents: [f64; 3],
    inverse: [[f64; 4]; 4],
    bounds: Aabb,
    min_scale: f64,
) -> Primitive {
    Primitive {
        inv_matrix: inverse,
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents,
        bbox_min: bounds.min,
        bbox_max: bounds.max,
        min_scale,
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

fn sphere(center: [f64; 3], radius: f64) -> Primitive {
    let inverse = [
        [1.0, 0.0, 0.0, -center[0]],
        [0.0, 1.0, 0.0, -center[1]],
        [0.0, 0.0, 1.0, -center[2]],
        [0.0, 0.0, 0.0, 1.0],
    ];
    primitive(
        PRIM_SPHERE,
        [radius; 3],
        inverse,
        Aabb::new(
            [center[0] - radius, center[1] - radius, center[2] - radius],
            [center[0] + radius, center[1] + radius, center[2] + radius],
        ),
        1.0,
    )
}

fn instruction(op: u32, idx: usize) -> Instruction {
    Instruction {
        op,
        idx,
        ..Default::default()
    }
}

fn union_eval(primitives: Vec<Primitive>) -> SDFEvaluator {
    let mut tape = Vec::with_capacity(primitives.len().saturating_mul(2).saturating_sub(1));
    for index in 0..primitives.len() {
        tape.push(instruction(OP_EVAL_PRIM, index));
        if index > 0 {
            tape.push(instruction(OP_HARD_BOOLEAN, 0));
        }
    }
    SDFEvaluator::new_with_instructions(primitives, tape, Vec::new())
}

fn two_sphere_eval() -> SDFEvaluator {
    union_eval(vec![
        sphere([-1.25, 0.0, 0.0], 0.8),
        sphere([1.0, 0.2, 0.0], 1.0),
    ])
}

fn framed(eval: SDFEvaluator, local_to_world: [f64; 16]) -> SDFEvaluator {
    let frame = RigidQueryFrame::try_new(local_to_world).expect("valid test frame");
    eval.try_with_query_frame(frame)
        .expect("install test frame")
}

fn assert_close(actual: f64, expected: f64, epsilon: f64) {
    assert!(
        (actual - expected).abs() <= epsilon,
        "actual={actual}, expected={expected}, epsilon={epsilon}"
    );
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], epsilon: f64) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis], epsilon);
    }
}

fn assert_values_close(actual: &[f64], expected: &[f64], epsilon: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_close(actual, expected, epsilon);
    }
}

#[test]
fn identity_frame_is_bit_exact_across_public_evaluation_paths() {
    let plain = two_sphere_eval();
    let identity = framed(two_sphere_eval(), IDENTITY_COL);
    let points = [
        [-2.0, 0.0, 0.0],
        [-1.25, 0.3, 0.1],
        [0.0, 0.0, 0.0],
        [1.0, 0.2, 0.0],
        [2.3, -0.4, 0.25],
    ];

    for point in points {
        assert_eq!(
            identity.evaluate_single(point),
            plain.evaluate_single(point)
        );
        assert_eq!(
            identity.evaluate_single_exact(point),
            plain.evaluate_single_exact(point)
        );
        assert_eq!(
            identity.gradient_single(point, 1.0e-5),
            plain.gradient_single(point, 1.0e-5)
        );
    }
    assert_eq!(identity.evaluate(&points), plain.evaluate(&points));
    assert_eq!(
        identity.evaluate_exact(&points),
        plain.evaluate_exact(&points)
    );
    assert_eq!(
        identity.gradient(&points, 1.0e-5),
        plain.gradient(&points, 1.0e-5)
    );
    assert_eq!(
        identity.evaluate_colors(&points, &[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], &[0.0, 0.0]),
        plain.evaluate_colors(&points, &[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], &[0.0, 0.0])
    );
}

#[test]
fn rigid_world_transform_is_equivariant_for_single_batch_exact_color_and_gradient() {
    // An axis-permuting rotation makes central-difference gradient parity
    // exact up to floating point noise while still exercising translation.
    let world_transform = rigid_z(std::f64::consts::FRAC_PI_2, [12.0, -7.0, 3.5]);
    let plain = two_sphere_eval();
    let world_eval = framed(two_sphere_eval(), world_transform);
    let local_points = [
        [-1.8, 0.1, 0.2],
        [-0.5, 0.4, -0.1],
        [0.3, -0.2, 0.5],
        [1.4, 0.6, 0.1],
        [2.5, -0.5, -0.3],
    ];
    let world_points = local_points.map(|point| transform_point(&world_transform, point));

    for (local, world) in local_points.into_iter().zip(world_points) {
        assert_close(
            world_eval.evaluate_single(world),
            plain.evaluate_single(local),
            1.0e-12,
        );
        assert_close(
            world_eval.evaluate_single_exact(world),
            plain.evaluate_single_exact(local),
            1.0e-12,
        );
    }
    let expected = plain.evaluate(&local_points);
    assert_values_close(&world_eval.evaluate(&world_points), &expected, 2.0e-12);
    assert_values_close(
        &world_eval.evaluate_exact(&world_points),
        &plain.evaluate_exact(&local_points),
        2.0e-12,
    );

    let colors = [[0.9, 0.1, 0.2], [0.1, 0.3, 0.95]];
    let blends = [0.0, 0.0];
    assert_eq!(
        world_eval.evaluate_colors(&world_points, &colors, &blends),
        plain.evaluate_colors(&local_points, &colors, &blends)
    );

    for (actual, local_gradient) in world_eval
        .gradient(&world_points, 1.0e-5)
        .into_iter()
        .zip(plain.gradient(&local_points, 1.0e-5))
    {
        assert_vec_close(
            actual,
            transform_vector(&world_transform, local_gradient),
            2.0e-9,
        );
    }
}

#[test]
fn nonuniform_shear_and_reflection_stay_in_member_matrix() {
    // This member transform is intentionally not rigid: anisotropic scale,
    // upper-triangular shear, reflection on Z, and a local translation.
    let residual = [
        2.0, 0.0, 0.0, 0.0, // column 0
        0.5, 1.5, 0.0, 0.0, // column 1
        0.0, 0.25, -0.75, 0.0, // column 2
        0.4, -0.2, 0.3, 1.0, // column 3
    ];
    let local_primitive_bounds =
        transform_aabb(&residual, Aabb::new([-1.0, -0.75, -0.5], [1.0, 0.75, 0.5]));
    let make = || {
        union_eval(vec![primitive(
            PRIM_BOX,
            [1.0, 0.75, 0.5],
            inverse_row_major(&residual),
            local_primitive_bounds,
            0.5,
        )])
    };
    let world_transform = rigid_z(-0.63, [-31.0, 14.0, 7.0]);
    let plain = make();
    let world_eval = framed(make(), world_transform);
    let local_points = [
        [0.4, -0.2, 0.3],
        [2.0, 0.1, 0.2],
        [-1.2, -0.8, 0.55],
        [3.4, 1.0, -0.3],
    ];
    let world_points = local_points.map(|point| transform_point(&world_transform, point));

    for (local, world) in local_points.into_iter().zip(world_points) {
        assert_close(
            world_eval.evaluate_single_exact(world),
            plain.evaluate_single_exact(local),
            2.0e-14,
        );
    }
}

#[test]
fn frame_derives_inverse_and_rejects_nonfinite_projective_scaled_sheared_and_reflected_inputs() {
    let world_transform = rigid_z(0.41, [1.0e12, -2.0e12, 3.0e12]);
    let frame =
        RigidQueryFrame::try_new(world_transform).expect("huge finite rigid WORLD transform");
    let local = [2.0, -3.0, 5.0];
    assert_vec_close(
        transform_point(
            &frame.world_to_local,
            transform_point(&frame.local_to_world, local),
        ),
        local,
        5.0e-4,
    );

    let mut nonfinite = IDENTITY_COL;
    nonfinite[12] = f64::NAN;
    assert_eq!(
        RigidQueryFrame::try_new(nonfinite),
        Err(RigidQueryFrameError::NonFiniteMatrix(
            RigidQueryMatrix::LocalToWorld
        ))
    );

    let mut projective = IDENTITY_COL;
    projective[3] = 0.1;
    assert_eq!(
        RigidQueryFrame::try_new(projective),
        Err(RigidQueryFrameError::NonAffineMatrix(
            RigidQueryMatrix::LocalToWorld
        ))
    );

    for invalid in [
        [
            2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        [
            1.0, 0.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        [
            -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    ] {
        assert_eq!(
            RigidQueryFrame::try_new(invalid),
            Err(RigidQueryFrameError::NotProperRigid(
                RigidQueryMatrix::LocalToWorld
            ))
        );
    }

    // Installation never trusts a separately-authored inverse from a public
    // struct literal; it re-derives from the forward matrix.
    let forged = RigidQueryFrame {
        local_to_world: IDENTITY_COL,
        world_to_local: [0.0; 16],
    };
    let eval = two_sphere_eval()
        .try_with_query_frame(forged)
        .expect("forward authority re-derives inverse");
    assert_eq!(
        eval.evaluate_single([0.0, 0.0, 0.0]),
        two_sphere_eval().evaluate_single([0.0, 0.0, 0.0])
    );
}
