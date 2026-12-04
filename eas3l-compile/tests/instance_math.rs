use eas3l_compile::instance::{
    relative_rigid_instance, InstanceError, InstanceMatrix, RigidInstance, IDENTITY_MATRIX_F32,
    IDENTITY_MATRIX_F64,
};
use nalgebra::Matrix4;

fn matrix(columns: [[f64; 4]; 4]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for column in 0..4 {
        out[column * 4..column * 4 + 4].copy_from_slice(&columns[column]);
    }
    out
}

fn multiply(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let product = Matrix4::from_column_slice(a) * Matrix4::from_column_slice(b);
    let mut out = [0.0; 16];
    out.copy_from_slice(product.as_slice());
    out
}

fn translation(x: f64, y: f64, z: f64) -> [f64; 16] {
    let mut out = IDENTITY_MATRIX_F64;
    out[12] = x;
    out[13] = y;
    out[14] = z;
    out
}

fn rotation_z(angle: f64) -> [f64; 16] {
    let (sin, cos) = angle.sin_cos();
    matrix([
        [cos, sin, 0.0, 0.0],
        [-sin, cos, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// A stored column-major matrix applied in f64 and read back at f32.
fn apply(matrix: &[f32; 16], point: [f32; 3]) -> [f32; 3] {
    let m = matrix.map(f64::from);
    let p = point.map(f64::from);
    [
        (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) as f32,
        (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) as f32,
        (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) as f32,
    ]
}

fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "axis {axis}: actual={actual:?}, expected={expected:?}",
        );
    }
}

#[test]
fn identity_constants_and_derivation_match() {
    assert_eq!(RigidInstance::IDENTITY.local_to_world, IDENTITY_MATRIX_F32);
    assert_eq!(RigidInstance::IDENTITY.world_to_local, IDENTITY_MATRIX_F32);

    let derived = relative_rigid_instance(&IDENTITY_MATRIX_F64, &IDENTITY_MATRIX_F64).unwrap();
    assert_eq!(derived, RigidInstance::IDENTITY);
    assert_eq!(
        apply(&derived.local_to_world, [2.0, -3.0, 4.0]),
        [2.0, -3.0, 4.0],
    );
}

#[test]
fn translation_has_reciprocal_point_transforms() {
    let instance =
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &translation(12.5, -7.25, 0.125)).unwrap();
    let world = apply(&instance.local_to_world, [1.0, 2.0, 3.0]);
    assert_eq!(world, [13.5, -5.25, 3.125]);
    assert_eq!(apply(&instance.world_to_local, world), [1.0, 2.0, 3.0]);
}

#[test]
fn rotations_compose_in_column_major_order() {
    let rotate = rotation_z(std::f64::consts::FRAC_PI_2);
    let global = multiply(&translation(4.0, -2.0, 7.0), &rotate);
    let instance = relative_rigid_instance(&IDENTITY_MATRIX_F64, &global).unwrap();

    assert_point_close(
        apply(&instance.local_to_world, [2.0, 1.0, -3.0]),
        [3.0, 0.0, 4.0],
        1.0e-6,
    );
    let point = [-5.5, 8.25, 2.0];
    let round_trip = apply(
        &instance.world_to_local,
        apply(&instance.local_to_world, point),
    );
    assert_point_close(round_trip, point, 1.0e-5);
}

#[test]
fn scaled_sheared_anchor_is_allowed_when_relative_transform_is_rigid() {
    // The anchor's linear columns include non-uniform scale and two shears.
    // Those authored components are part of the frozen LOCAL field, not its later
    // presentation transform.
    let anchor = matrix([
        [2.0, 0.0, 0.0, 0.0],
        [0.5, 3.0, 0.0, 0.0],
        [0.0, 0.25, 4.0, 0.0],
        [100.0, -20.0, 5.0, 1.0],
    ]);
    let global = multiply(
        &translation(-8.0, 3.0, 11.0),
        &rotation_z(std::f64::consts::FRAC_PI_4),
    );
    let current = multiply(&global, &anchor);
    let instance = relative_rigid_instance(&anchor, &current).unwrap();

    let expected = apply(&global.map(|value| value as f32), [2.0, -1.0, 0.5]);
    assert_point_close(
        apply(&instance.local_to_world, [2.0, -1.0, 0.5]),
        expected,
        2.0e-6,
    );
}

#[test]
fn unchanged_nonuniform_scale_anchor_has_identity_instance() {
    let anchor = matrix([
        [0.25, 0.0, 0.0, 0.0],
        [0.0, 3.5, 0.0, 0.0],
        [0.0, 0.0, 12.0, 0.0],
        [-50.0, 25.0, 100.0, 1.0],
    ]);
    assert_eq!(
        relative_rigid_instance(&anchor, &anchor).unwrap(),
        RigidInstance::IDENTITY,
    );
}

#[test]
fn large_coordinates_remain_finite_and_inverse_consistent() {
    let anchor = translation(1.0e12, -2.0e12, 3.0e12);
    let global = multiply(
        &translation(100_000_003.0, -200_000_005.0, 30_000_007.0),
        &rotation_z(std::f64::consts::FRAC_PI_2),
    );
    let current = multiply(&global, &anchor);
    let instance = relative_rigid_instance(&anchor, &current).unwrap();
    assert!(instance
        .local_to_world
        .iter()
        .chain(instance.world_to_local.iter())
        .all(|value| value.is_finite()));

    // At this magnitude f32 quantization is several world units. The point
    // must still round-trip within that representable precision.
    let point = [32.0, -64.0, 4.0];
    let round_trip = apply(
        &instance.world_to_local,
        apply(&instance.local_to_world, point),
    );
    assert_point_close(round_trip, point, 16.0);
}

#[test]
fn rejects_nonfinite_nonaffine_and_singular_inputs_without_panicking() {
    let mut nan_anchor = IDENTITY_MATRIX_F64;
    nan_anchor[0] = f64::NAN;
    assert_eq!(
        relative_rigid_instance(&nan_anchor, &IDENTITY_MATRIX_F64),
        Err(InstanceError::NonFiniteMatrix(InstanceMatrix::AnchorRoot)),
    );

    let mut infinite_current = IDENTITY_MATRIX_F64;
    infinite_current[12] = f64::INFINITY;
    assert_eq!(
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &infinite_current),
        Err(InstanceError::NonFiniteMatrix(InstanceMatrix::CurrentRoot)),
    );

    let mut projective = IDENTITY_MATRIX_F64;
    projective[3] = 0.01;
    assert_eq!(
        relative_rigid_instance(&projective, &IDENTITY_MATRIX_F64),
        Err(InstanceError::NonAffineMatrix(InstanceMatrix::AnchorRoot)),
    );

    let mut singular = IDENTITY_MATRIX_F64;
    singular[0] = 0.0;
    assert_eq!(
        relative_rigid_instance(&singular, &IDENTITY_MATRIX_F64),
        Err(InstanceError::SingularAnchor),
    );
}

#[test]
fn rejects_relative_scale_shear_reflection_and_f32_overflow() {
    let mut scale = IDENTITY_MATRIX_F64;
    scale[0] = 1.01;
    assert_eq!(
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &scale),
        Err(InstanceError::RelativeNotRigid),
    );

    let mut shear = IDENTITY_MATRIX_F64;
    shear[4] = 0.01;
    assert_eq!(
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &shear),
        Err(InstanceError::RelativeNotRigid),
    );

    let mut reflection = IDENTITY_MATRIX_F64;
    reflection[0] = -1.0;
    assert_eq!(
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &reflection),
        Err(InstanceError::RelativeReflection),
    );

    let huge_translation = translation(f64::MAX, 0.0, 0.0);
    assert_eq!(
        relative_rigid_instance(&IDENTITY_MATRIX_F64, &huge_translation),
        Err(InstanceError::F32OutOfRange(InstanceMatrix::LocalToWorld)),
    );
}

#[test]
fn blender_bottom_row_drift_is_canonicalized_on_both_roots() {
    // Parented Blender objects carry `matrix_world[3][3]` a few f32 ulps off
    // 1.0 (cofactor-inverse drift through `matrix_parent_inverse`), and the
    // drift can differ between the frozen source and the moved current root.
    let anchor = matrix([
        [2.0, 0.0, 0.0, 0.0],
        [0.5, 3.0, 0.0, 0.0],
        [0.25, -0.75, -4.0, 0.0],
        [12.0, -7.0, 3.5, 1.0],
    ]);
    let current = multiply(
        &rotation_z(0.4),
        &multiply(&translation(1.0, 2.0, 3.0), &anchor),
    );
    let expected = relative_rigid_instance(&anchor, &current).unwrap();

    let mut drifted_anchor = anchor;
    drifted_anchor[3] = -0.0;
    drifted_anchor[15] = f64::from(1.0_f32 - 2.0 * f32::EPSILON);
    let mut drifted_current = current;
    drifted_current[11] = -0.0;
    drifted_current[15] = f64::from(1.0_f32 - f32::EPSILON);

    assert_eq!(
        relative_rigid_instance(&drifted_anchor, &drifted_current).unwrap(),
        expected,
    );
    assert_eq!(
        relative_rigid_instance(&drifted_anchor, &drifted_anchor).unwrap(),
        RigidInstance::IDENTITY,
    );
    assert!(relative_rigid_instance(&drifted_anchor, &anchor).is_ok());
}
