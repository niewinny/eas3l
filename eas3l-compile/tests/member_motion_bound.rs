//! W5's per-member field-delta bound (`eas3l_compile::local::member_motion_field_bound`).

use eas3l_compile::bounds::Aabb32;
use eas3l_compile::local::member_motion_field_bound;

/// LOCAL→member map of a member at `t`, turned by `angle` about X, scaled by
/// `s` (column-major; the inverse of `T(t)·Rx(angle)·S(s)`).
fn local_to_member(t: [f32; 3], angle: f32, s: f32) -> [f32; 16] {
    let (sn, c) = angle.sin_cos();
    // Inverse rotation rows = forward columns; inverse translation = -R^T t.
    let rt = [[1.0, 0.0, 0.0], [0.0, c, sn], [0.0, -sn, c]];
    let mut m = [0.0f32; 16];
    for col in 0..3 {
        for row in 0..3 {
            m[col * 4 + row] = rt[row][col] / s;
        }
    }
    for row in 0..3 {
        m[12 + row] = -(rt[row][0] * t[0] + rt[row][1] * t[1] + rt[row][2] * t[2]) / s;
    }
    m[15] = 1.0;
    m
}

fn cube(c: [f32; 3], h: f32) -> Aabb32 {
    Aabb32 {
        min: [c[0] - h, c[1] - h, c[2] - h],
        max: [c[0] + h, c[1] + h, c[2] + h],
    }
}

#[test]
fn an_unmoved_member_bounds_to_zero() {
    let m = local_to_member([3.5, 0.0, 0.0], 0.0, 1.0);
    let b = member_motion_field_bound(&m, 1.0, &m, 1.0, [0.8; 3], cube([3.5, 0.0, 0.0], 0.9))
        .expect("finite");
    assert_eq!(b, 0.0);
}

#[test]
fn a_translation_bounds_to_its_length() {
    let old = local_to_member([3.5, 0.0, 0.0], 0.0, 1.0);
    let new = local_to_member([3.5, 0.3, -0.4], 0.0, 1.0);
    let b = member_motion_field_bound(&old, 1.0, &new, 1.0, [0.8; 3], cube([3.5, 0.0, 0.0], 0.9))
        .expect("finite");
    assert!((b - 0.5).abs() < 1e-5, "{b}");
}

#[test]
fn a_turn_that_keeps_the_box_is_not_zero() {
    // A half turn about X through the member's centre maps its
    // cubic box onto itself, yet points at the region's corners move by twice
    // their distance from the axis.
    let old = local_to_member([3.5, 0.0, 0.0], 0.0, 1.0);
    let new = local_to_member([3.5, 0.0, 0.0], std::f32::consts::PI, 1.0);
    let b = member_motion_field_bound(&old, 1.0, &new, 1.0, [0.8; 3], cube([3.5, 0.0, 0.0], 0.9))
        .expect("finite");
    let expect = 2.0 * (0.9f64 * 0.9 * 2.0).sqrt();
    assert!((b - expect).abs() < 1e-4, "{b} vs {expect}");
}

#[test]
fn a_scale_change_adds_the_far_field_term() {
    let old = local_to_member([0.0, 0.0, 0.0], 0.0, 1.0);
    let new = local_to_member([0.0, 0.0, 0.0], 0.0, 1.1);
    let region = cube([0.0, 0.0, 0.0], 2.0);
    let b = member_motion_field_bound(&old, 1.0, &new, 1.1, [0.5; 3], region).expect("finite");
    // Pose motion alone reaches 0.1 * |corner|; the scale term adds more.
    let pose_only = 0.1 * (3.0f64 * 4.0).sqrt() / 1.1;
    assert!(b > pose_only, "{b} vs {pose_only}");
}

#[test]
fn a_singular_baked_pose_has_no_bound() {
    let old = [0.0f32; 16];
    let new = local_to_member([0.0, 0.0, 0.0], 0.0, 1.0);
    assert!(
        member_motion_field_bound(&old, 1.0, &new, 1.0, [0.5; 3], cube([0.0; 3], 1.0)).is_none()
    );
}
