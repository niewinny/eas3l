use eas3l_compile::bounds::Aabb32;
use eas3l_compile::frame::{FrameError, FrameMatrix, RootFrame, IDENTITY_MATRIX_F64};
use nalgebra::Matrix4;

fn matrix(columns: [[f64; 4]; 4]) -> [f64; 16] {
    let mut result = [0.0; 16];
    for (column, values) in columns.iter().enumerate() {
        result[column * 4..column * 4 + 4].copy_from_slice(values);
    }
    result
}

fn multiply(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let result = Matrix4::from_column_slice(a) * Matrix4::from_column_slice(b);
    let mut values = [0.0; 16];
    values.copy_from_slice(result.as_slice());
    values
}

fn rigid(angle: f64, translation: [f64; 3]) -> [f64; 16] {
    let (sin, cos) = angle.sin_cos();
    matrix([
        [cos, sin, 0.0, 0.0],
        [-sin, cos, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [translation[0], translation[1], translation[2], 1.0],
    ])
}

fn apply(matrix: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2] + matrix[12],
        matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2] + matrix[13],
        matrix[2] * p[0] + matrix[6] * p[1] + matrix[10] * p[2] + matrix[14],
    ]
}

fn assert_matrix_close(actual: &[f64; 16], expected: &[f64; 16], tolerance: f64) {
    for lane in 0..16 {
        let scale = actual[lane].abs().max(expected[lane].abs()).max(1.0);
        assert!(
            (actual[lane] - expected[lane]).abs() <= tolerance * scale,
            "lane {lane}: actual={} expected={}",
            actual[lane],
            expected[lane],
        );
    }
}

#[test]
fn identity_factor_is_exact() {
    let (frame, local) = RootFrame::resolve(&IDENTITY_MATRIX_F64).unwrap();
    assert_eq!(frame, RootFrame::IDENTITY);
    assert_eq!(local, IDENTITY_MATRIX_F64);
}

#[test]
fn scale_shear_and_reflection_stay_in_local_matrix() {
    let source = matrix([
        [2.0, 0.0, 0.0, 0.0],
        [0.5, 3.0, 0.0, 0.0],
        [0.25, -0.75, -4.0, 0.0],
        [12.0, -7.0, 3.5, 1.0],
    ]);
    let (frame, local) = RootFrame::resolve(&source).unwrap();
    assert!(
        Matrix4::from_column_slice(&frame.world_matrix)
            .fixed_view::<3, 3>(0, 0)
            .determinant()
            > 0.0
    );
    assert!(
        Matrix4::from_column_slice(&local)
            .fixed_view::<3, 3>(0, 0)
            .determinant()
            < 0.0
    );
    assert_eq!(&local[12..16], &[0.0, 0.0, 0.0, 1.0]);
    assert_matrix_close(&multiply(&frame.world_matrix, &local), &source, 1.0e-13);
}

#[test]
fn member_local_matrix_reconstructs_at_huge_coordinates() {
    let mut root = rigid(0.37, [1.0e12, -2.0e12, 3.0e12]);
    root[0] *= 2.0;
    root[1] *= 2.0;
    root[4] += 0.35;
    let member = matrix([
        [0.5, 0.25, 0.0, 0.0],
        [0.0, 3.0, 0.1, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [1.0e12 + 32.0, -2.0e12 - 64.0, 3.0e12 + 8.0, 1.0],
    ]);
    let (frame, main_local_matrix) = RootFrame::resolve(&root).unwrap();
    assert_eq!(&main_local_matrix[12..16], &[0.0, 0.0, 0.0, 1.0]);
    let member_local = frame.derive_local_matrix(&member).unwrap();
    assert_matrix_close(
        &multiply(&frame.world_matrix, &member_local),
        &member,
        2.0e-13,
    );
}

#[test]
fn common_rigid_world_move_preserves_every_local_matrix() {
    let root = matrix([
        [2.0, 0.0, 0.0, 0.0],
        [0.4, 3.0, 0.0, 0.0],
        [0.0, 0.2, 4.0, 0.0],
        [20.0, -8.0, 5.0, 1.0],
    ]);
    let member = matrix([
        [0.75, 0.0, 0.0, 0.0],
        [0.1, 1.25, 0.0, 0.0],
        [0.0, 0.0, -2.0, 0.0],
        [24.0, -3.0, 11.0, 1.0],
    ]);
    let global = rigid(-1.1, [-100.0, 250.0, 9.0]);
    let moved_root = multiply(&global, &root);
    let moved_member = multiply(&global, &member);

    let (before_frame, before_main_local_matrix) = RootFrame::resolve(&root).unwrap();
    let before_member_local = before_frame.derive_local_matrix(&member).unwrap();
    let (after_frame, after_main_local_matrix) = RootFrame::resolve(&moved_root).unwrap();
    let after_member_local = after_frame.derive_local_matrix(&moved_member).unwrap();

    assert_matrix_close(
        &after_frame.world_matrix,
        &multiply(&global, &before_frame.world_matrix),
        1.0e-13,
    );
    assert_matrix_close(&after_main_local_matrix, &before_main_local_matrix, 1.0e-13);
    assert_matrix_close(&after_member_local, &before_member_local, 1.0e-13);
}

#[test]
fn point_vector_aabb_and_renderer_precision_are_reciprocal() {
    let (frame, _) = RootFrame::resolve(&rigid(
        std::f64::consts::FRAC_PI_4,
        [1_000_000.25, -4.0, 9.0],
    ))
    .unwrap();
    let local = [2.0, -3.0, 4.0];
    let world = apply(&frame.world_matrix, local);
    let restored = frame.world_point_to_local(world).unwrap();
    for axis in 0..3 {
        assert!((restored[axis] - local[axis]).abs() < 1.0e-8);
    }
    let vector = frame.world_vector_to_local([1.0, 0.0, 0.0]).unwrap();
    assert!((vector[0].hypot(vector[1]) - 1.0).abs() < 1.0e-13);

    let gpu = frame.narrow().unwrap();
    let bounds = Aabb32 {
        min: [-2.0, -1.0, -0.5],
        max: [4.0, 3.0, 2.0],
    };
    assert!(gpu.local_aabb_to_world(bounds).unwrap().is_valid());
    let gpu_world = apply(&gpu.world_matrix.map(f64::from), local);
    let gpu_restored = apply(&gpu.world_inverse.map(f64::from), gpu_world);
    for axis in 0..3 {
        assert!((gpu_restored[axis] - local[axis]).abs() <= 0.125);
    }
}

#[test]
fn invalid_source_matrices_fail_closed() {
    let mut nonfinite = IDENTITY_MATRIX_F64;
    nonfinite[0] = f64::NAN;
    assert_eq!(
        RootFrame::resolve(&nonfinite),
        Err(FrameError::NonFiniteMatrix(FrameMatrix::SourceWorld)),
    );

    let mut projective = IDENTITY_MATRIX_F64;
    projective[3] = 0.25;
    assert_eq!(
        RootFrame::resolve(&projective),
        Err(FrameError::NonAffineMatrix(FrameMatrix::SourceWorld)),
    );

    let mut singular = IDENTITY_MATRIX_F64;
    singular[4] = 2.0;
    singular[5] = 0.0;
    assert_eq!(
        RootFrame::resolve(&singular),
        Err(FrameError::DegenerateBasis),
    );
}

/// Blender composes `matrix_world` from f32 matrices whose
/// `matrix_parent_inverse[3][3]` is a few ulps off 1.0, so every parented
/// member arrives with a bottom row like `(-0, 0, -0, 0.99999976)`.
fn blender_drifted(source: &[f64; 16]) -> [f64; 16] {
    let mut drifted = *source;
    drifted[3] = -0.0;
    drifted[7] = 0.0;
    drifted[11] = -0.0;
    drifted[15] = f64::from(1.0_f32 - 2.0 * f32::EPSILON);
    drifted
}

#[test]
fn blender_parent_chain_bottom_row_drift_is_canonicalized() {
    let source = matrix([
        [2.0, 0.0, 0.0, 0.0],
        [0.5, 3.0, 0.0, 0.0],
        [0.25, -0.75, -4.0, 0.0],
        [12.0, -7.0, 3.5, 1.0],
    ]);
    let drifted = blender_drifted(&source);
    assert!(
        1.0 - drifted[15] > 1.0e-7,
        "drift is f32 noise, not f64 noise"
    );

    let (expected_frame, expected_local) = RootFrame::resolve(&source).unwrap();
    let (frame, local) = RootFrame::resolve(&drifted).expect("f32 bottom-row drift resolves");
    assert_eq!(frame, expected_frame);
    assert_eq!(local, expected_local);

    let member = multiply(&source, &rigid(0.3, [1.0, -2.0, 0.5]));
    assert_eq!(
        frame
            .derive_local_matrix(&blender_drifted(&member))
            .unwrap(),
        frame.derive_local_matrix(&member).unwrap(),
    );
}
