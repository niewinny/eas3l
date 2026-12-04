//! Portable profile-consumer placement. Matrices are column-major.
use super::Matrix4;
use crate::modeling::{validate, ModelingError, Result};
use nalgebra::Matrix4 as Mat4;
use serde::{Deserialize, Serialize};

pub const PROFILE_CONSUMER_REPRESENTATION: u32 = 2;

// One short-lived value per request: boxing would save nothing that matters.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ProfilePosePrevious {
    Fresh,
    Canonical {
        owner_matrix: Matrix4,
        plane_matrix: Matrix4,
        units_to_model: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfilePoseRequest {
    pub target_plane: Matrix4,
    pub units_to_model: f64,
    pub previous: ProfilePosePrevious,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileConsumerPose {
    pub representation: u32,
    pub owner_matrix: Matrix4,
    pub plane_matrix: Matrix4,
    pub units_to_model: f64,
}

fn units(value: f64) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ModelingError::new(
            "PROFILE_POSE_UNITS",
            "profile pose units must be finite and positive",
        ));
    }
    Ok(value)
}

fn bits_equal(a: &Matrix4, b: &Matrix4) -> bool {
    a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Resolve a complete candidate without changing caller state. GPU admission
/// and host publication remain separate from this CPU pose/source contract.
pub fn prepare_profile_consumer_pose(request: &ProfilePoseRequest) -> Result<ProfileConsumerPose> {
    let new_scale = units(request.units_to_model)?;
    validate::matrix(&request.target_plane, true)?;
    let (owner, old_plane, old_scale) = match &request.previous {
        ProfilePosePrevious::Fresh => {
            return Ok(ProfileConsumerPose {
                representation: PROFILE_CONSUMER_REPRESENTATION,
                owner_matrix: request.target_plane,
                plane_matrix: request.target_plane,
                units_to_model: new_scale,
            });
        }
        ProfilePosePrevious::Canonical {
            owner_matrix,
            plane_matrix,
            units_to_model,
        } => {
            let old_scale = units(*units_to_model)?;
            validate::matrix(owner_matrix, false)?;
            validate::matrix(plane_matrix, true)?;
            if old_scale.to_bits() == new_scale.to_bits()
                && bits_equal(plane_matrix, &request.target_plane)
            {
                return Ok(ProfileConsumerPose {
                    representation: PROFILE_CONSUMER_REPRESENTATION,
                    owner_matrix: *owner_matrix,
                    plane_matrix: *plane_matrix,
                    units_to_model: new_scale,
                });
            }
            (*owner_matrix, *plane_matrix, old_scale)
        }
    };
    let ratio = new_scale / old_scale;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(ModelingError::new(
            "NUMBER_RANGE",
            "profile pose unit ratio is not representable",
        ));
    }
    let plane = Mat4::from_column_slice(&old_plane);
    let inverse = plane
        .try_inverse()
        .ok_or_else(|| ModelingError::new("PROFILE_POSE", "saved plane must be invertible"))?;
    let mut relative = inverse * Mat4::from_column_slice(&owner);
    for i in 0..3 {
        relative[(i, 3)] *= ratio;
    }
    let placed = Mat4::from_column_slice(&request.target_plane) * relative;
    let mut owner = [0.0; 16];
    owner.copy_from_slice(placed.as_slice());
    validate::matrix(&owner, false)?;
    Ok(ProfileConsumerPose {
        representation: PROFILE_CONSUMER_REPRESENTATION,
        owner_matrix: owner,
        plane_matrix: request.target_plane,
        units_to_model: new_scale,
    })
}
