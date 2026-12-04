use super::*;
use crate::frame::IDENTITY_MATRIX_F64;

fn root(translation: [f64; 3]) -> RootFrame {
    let mut matrix = IDENTITY_MATRIX_F64;
    matrix[0] = 0.0;
    matrix[1] = 1.0;
    matrix[4] = -1.0;
    matrix[5] = 0.0;
    matrix[12..15].copy_from_slice(&translation);
    RootFrame::resolve(&matrix).unwrap().0
}

fn world_point(root: RootFrame, p: [f64; 3]) -> [f64; 3] {
    let m = root.world_matrix;
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn query(origin: [f64; 3], axes: [[f64; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    axes.map(|axis| (0..3).map(|i| axis[i] * (p[i] - origin[i])).sum())
}

#[test]
fn field_frame_localization_conjugates_the_whole_query_map() {
    let root = root([10.0, 20.0, 30.0]);
    let axes = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    let origin = [3.0, -2.0, 1.0];
    let (local_origin, local_axes) = localize_field_frame(root, origin, axes).unwrap();
    for p in [[0.0; 3], [1.0, 2.0, 3.0], [-4.0, 8.0, -2.0]] {
        let world = world_point(root, p);
        let expected = root
            .world_point_to_local(query(origin, axes, world))
            .unwrap();
        assert_eq!(query(local_origin, local_axes, p), expected);
    }
    // A frame translation is a displacement under a change of root, rather
    // than the position of the displaced origin in the original world.
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (translated, _) = localize_field_frame(root, origin, identity).unwrap();
    assert_eq!(translated, root.world_vector_to_local(origin).unwrap());
    assert_ne!(translated, root.world_point_to_local(origin).unwrap());
}

#[test]
fn local_scope_and_gpu_slot_keep_the_same_encoded_frame_and_identity() {
    let root = root([10.0, 20.0, 30.0]);
    let kind = ScopeKind::FieldFrame {
        modifier_index: 7,
        copy_index: 3,
    };
    let slot = PrimMirrorEntry {
        origin: [3.0, -2.0, 1.0, 0.0],
        axis_x: [1.0, 0.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0, 0.0],
        axis_z: [0.0, -1.0, 0.0, 0.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        _pad5: 0,
    };
    let scope = ScopeEntry {
        kind,
        origin: [3.0, -2.0, 1.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        axis_z: [0.0, -1.0, 0.0],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        array_smooth: 0.0,
        pad5: 0,
    };
    let slot_local = localize_slot(root, kind, slot).unwrap();
    let scope_local = localize_scope(root, &scope).unwrap();
    assert_eq!(scope_local.kind, kind);
    for (a, b) in [
        slot_local.origin,
        slot_local.axis_x,
        slot_local.axis_y,
        slot_local.axis_z,
    ]
    .into_iter()
    .zip([
        scope_local.origin,
        scope_local.axis_x,
        scope_local.axis_y,
        scope_local.axis_z,
    ]) {
        assert_eq!([f64::from(a[0]), f64::from(a[1]), f64::from(a[2])], b);
        assert_eq!(a[3], 0.0);
    }
}

#[test]
fn quantized_rotation_does_not_turn_world_origin_into_a_spurious_offset() {
    let (sin, cos) = 0.7_f64.sin_cos();
    let (sin, cos) = (f64::from(sin as f32), f64::from(cos as f32));
    let axes = [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]];
    let origin = [65_536.0, 131_072.0, 0.0];
    // Choose a fixed point of the actual encoded XY query map. Its local
    // image must stay zero even though quantized R^T R is not exactly I.
    let linear = nalgebra::Matrix2::new(cos, sin, -sin, cos);
    let t = nalgebra::Vector2::new(origin[0], origin[1]);
    let center = (linear - nalgebra::Matrix2::identity())
        .lu()
        .solve(&(linear * t))
        .unwrap();
    let root = root([center[0], center[1], 0.0]);
    let (local_origin, local_axes) = localize_field_frame(root, origin, axes).unwrap();
    let at_origin = query(local_origin, local_axes, [0.0; 3]);
    assert!(
        at_origin.into_iter().all(|v| v.abs() < 1e-8),
        "{at_origin:?}"
    );
    let at = [0.25, -0.5, 1.0];
    let expected = root
        .world_point_to_local(query(origin, axes, world_point(root, at)))
        .unwrap();
    let actual = query(local_origin, local_axes, at);
    for (a, b) in actual.into_iter().zip(expected) {
        assert!((a - b).abs() < 1e-7, "{a} != {b}");
    }
}

#[test]
fn unrepresentable_or_singular_conjugated_frames_refuse() {
    let axes = [[0.0; 3]; 3];
    assert_eq!(
        localize_field_frame(root([0.0; 3]), [0.0; 3], axes),
        Err(LocalBuildError::Frame(FrameError::DegenerateBasis)),
    );
    let axes = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(
        localize_field_frame(root([1e39, 0.0, 0.0]), [0.0; 3], axes),
        Err(LocalBuildError::F32OutOfRange),
    );
}
