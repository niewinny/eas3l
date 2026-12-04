use eas3l_kernel::modeling::{identity_matrix, sources::*, Matrix4};
use nalgebra::Matrix4 as Mat4;

fn product(a: Matrix4, b: Matrix4) -> Matrix4 {
    let result = Mat4::from_column_slice(&a) * Mat4::from_column_slice(&b);
    let mut out = [0.0; 16];
    out.copy_from_slice(result.as_slice());
    out
}
fn scale_basis(mut matrix: Matrix4, scale: f64) -> Matrix4 {
    for col in 0..3 {
        for row in 0..3 {
            matrix[col * 4 + row] *= scale;
        }
    }
    matrix
}
fn translated(mut matrix: Matrix4, translation: [f64; 3]) -> Matrix4 {
    matrix[12..15].copy_from_slice(&translation);
    matrix
}
fn near(actual: Matrix4, expected: Matrix4) {
    for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "element{i}: {actual} != {expected}"
        );
    }
}
fn new_plane() -> Matrix4 {
    [
        0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -3.0, 5.0, 7.0, 1.0,
    ]
}
fn user_affine(translation: [f64; 3]) -> Matrix4 {
    // Reflection, nonuniform scale and shear are intentional user edits.
    [
        -2.0,
        0.0,
        0.0,
        0.0,
        0.5,
        3.0,
        0.0,
        0.0,
        0.0,
        0.25,
        0.75,
        0.0,
        translation[0],
        translation[1],
        translation[2],
        1.0,
    ]
}

#[test]
fn fresh_explicit_bind_uses_the_proper_native_plane_once() {
    let request = ProfilePoseRequest {
        target_plane: new_plane(),
        units_to_model: 0.001,
        previous: ProfilePosePrevious::Fresh,
    };
    let result = prepare_profile_consumer_pose(&request).unwrap();
    assert_eq!(result.representation, 2);
    assert_eq!(result.owner_matrix, request.target_plane);
    assert_eq!(result.plane_matrix, request.target_plane);
    assert_eq!(result.units_to_model.to_bits(), 0.001_f64.to_bits());
}

#[test]
fn canonical_unit_change_scales_only_relative_translation_then_moves_plane() {
    let old_plane = translated(identity_matrix(), [1.0, -2.0, 3.0]);
    let owner = product(old_plane, user_affine([0.5, -1.0, 2.0]));
    let result = prepare_profile_consumer_pose(&ProfilePoseRequest {
        target_plane: new_plane(),
        units_to_model: 0.25,
        previous: ProfilePosePrevious::Canonical {
            owner_matrix: owner,
            plane_matrix: old_plane,
            units_to_model: 0.125,
        },
    })
    .unwrap();
    near(
        result.owner_matrix,
        product(new_plane(), user_affine([1.0, -2.0, 4.0])),
    );
}

#[test]
fn persisted_double_canonical_state_is_exactly_idempotent_after_reload() {
    let result = prepare_profile_consumer_pose(&ProfilePoseRequest {
        target_plane: new_plane(),
        units_to_model: 0.25,
        previous: ProfilePosePrevious::Canonical {
            owner_matrix: product(identity_matrix(), user_affine([0.5, -1.0, 2.0])),
            plane_matrix: identity_matrix(),
            units_to_model: 0.125,
        },
    })
    .unwrap();
    // This represents binary double IDProperty persistence, not text JSON.
    let plane: Matrix4 = result.plane_matrix.to_vec().try_into().unwrap();
    let owner: Matrix4 = result.owner_matrix.to_vec().try_into().unwrap();
    let reloaded = prepare_profile_consumer_pose(&ProfilePoseRequest {
        target_plane: plane,
        units_to_model: result.units_to_model,
        previous: ProfilePosePrevious::Canonical {
            owner_matrix: owner,
            plane_matrix: plane,
            units_to_model: result.units_to_model,
        },
    })
    .unwrap();
    assert_eq!(
        reloaded.owner_matrix.map(f64::to_bits),
        owner.map(f64::to_bits)
    );
    assert_eq!(
        reloaded.plane_matrix.map(f64::to_bits),
        plane.map(f64::to_bits)
    );
}

#[test]
fn invalid_units_singular_owner_and_scaled_target_refuse() {
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(prepare_profile_consumer_pose(&ProfilePoseRequest {
            target_plane: identity_matrix(),
            units_to_model: scale,
            previous: ProfilePosePrevious::Fresh
        })
        .is_err());
    }
    let mut singular = identity_matrix();
    singular[0] = 0.0;
    assert!(prepare_profile_consumer_pose(&ProfilePoseRequest {
        target_plane: identity_matrix(),
        units_to_model: 0.001,
        previous: ProfilePosePrevious::Canonical {
            owner_matrix: singular,
            plane_matrix: identity_matrix(),
            units_to_model: 0.001
        }
    })
    .is_err());
    assert!(prepare_profile_consumer_pose(&ProfilePoseRequest {
        target_plane: scale_basis(identity_matrix(), 2.0),
        units_to_model: 0.001,
        previous: ProfilePosePrevious::Fresh
    })
    .is_err());
}

#[test]
fn profile_content_key_is_the_cached_compiler_authority_and_ignores_pose() {
    use eas3l_kernel::model::profile::*;
    let spec = |radius| {
        SourceSpec::new(SourceInput::Profile {
            program: ProfileProgramV1::new(
                "mm",
                vec![ProfileInstruction {
                    id: "circle".into(),
                    source_ids: vec!["source".into()],
                    op: ProfileOp::Circle {
                        center: [0.0; 2],
                        radius,
                    },
                }],
                0,
                "circle",
            ),
            units_to_model: 1.0,
            lift: ProfileLift::Extrusion {
                depth: 2.0,
                offset: -1.0,
                cap_rounding: 0.0,
                cap_profile: 0,
                cap_smooth: 0.0,
            },
        })
    };
    let a = resolve_source(&spec(1.0000000001)).unwrap();
    let b = resolve_source(&spec(1.0000000002)).unwrap();
    assert_eq!(a.primitive.half_extents, b.primitive.half_extents);
    assert_ne!(a.profile_content_key(), b.profile_content_key());
    assert_eq!(
        a.profile_content_key(),
        Some(a.checked_profile().unwrap().content_key())
    );
    assert_eq!(
        a.profile_content_key(),
        a.with_matrix(new_plane()).unwrap().profile_content_key()
    );
}
