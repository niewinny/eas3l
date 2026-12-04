//! Rigid scene-instance transforms shared by scene producers and consumers.
//!
//! A full main-object upsert freezes geometry in its LOCAL frame. Later WORLD
//! updates derive one relative transform
//!
//! `local_to_world = current_main * inverse(source_main)`
//!
//! and its inverse `world_to_local`. The source matrix may contain scale or
//! shear: those authored components are already baked into the frozen LOCAL
//! field. Only the relative transform must be a finite,
//! proper rigid affine transform, because SDF distances and absolute-unit parameters
//! cannot be presented correctly through scale, shear, or reflection.

use std::error::Error;
use std::fmt;

use nalgebra::Matrix4;

use crate::frame::{inverse_pair_within, AFFINE_TOLERANCE_F64};
use crate::ir::ObjectId;

// Compatibility re-export while existing renderer instance call sites migrate
// to the LOCAL/world vocabulary in `frame`.
pub use crate::frame::{IDENTITY_MATRIX_F32, IDENTITY_MATRIX_F64};

/// The matrix involved in an [`InstanceError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstanceMatrix {
    AnchorRoot,
    CurrentRoot,
    Relative,
    RelativeInverse,
    LocalToWorld,
    WorldToLocal,
}

/// A validation failure while deriving a rigid instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstanceError {
    /// A source or derived matrix contains NaN or infinity.
    NonFiniteMatrix(InstanceMatrix),
    /// A matrix contains a perspective/projective bottom row.
    NonAffineMatrix(InstanceMatrix),
    /// The anchor matrix has no numerically usable inverse.
    SingularAnchor,
    /// The relative linear transform contains scale or shear.
    RelativeNotRigid,
    /// The relative linear transform reverses orientation.
    RelativeReflection,
    /// A finite f64 value overflowed while narrowing to the f32 GPU ABI.
    F32OutOfRange(InstanceMatrix),
    /// The derived inverse pair does not compose back to identity reliably.
    InverseResidual,
}

impl fmt::Display for InstanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteMatrix(matrix) => write!(f, "{matrix:?} matrix is not finite"),
            Self::NonAffineMatrix(matrix) => write!(f, "{matrix:?} matrix is not affine"),
            Self::SingularAnchor => f.write_str("anchor-root matrix is singular or unstable"),
            Self::RelativeNotRigid => f.write_str("relative instance contains scale or shear"),
            Self::RelativeReflection => f.write_str("relative instance reverses orientation"),
            Self::F32OutOfRange(matrix) => {
                write!(f, "{matrix:?} matrix is outside the finite f32 range")
            }
            Self::InverseResidual => {
                f.write_str("instance matrices do not compose reliably to identity")
            }
        }
    }
}

impl Error for InstanceError {}

/// A validated proper-rigid instance and its inverse, in column-major order.
///
/// `local_to_world` presents the frozen LOCAL field at its current WORLD
/// transform. `world_to_local` maps queries back into that frozen frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidInstance {
    pub local_to_world: [f32; 16],
    pub world_to_local: [f32; 16],
}

impl RigidInstance {
    /// Identity presentation, suitable as a renderer ABI default.
    pub const IDENTITY: Self = Self {
        local_to_world: IDENTITY_MATRIX_F32,
        world_to_local: IDENTITY_MATRIX_F32,
    };
}

// The inputs are f64 copies of f32 Blender matrices whose bottom row drifts a
// few ulps per parent level; `crate::frame::AFFINE_TOLERANCE_F64` documents
// that contract. A composed `Relative` matrix is held to the same bound.
// The relative rotation comes from one f64 inverse and multiply. The tolerance
// admits Blender re-evaluation noise through scaled/sheared anchor matrices,
// while remaining well below a meaningful authored scale or shear delta.
const RIGID_DOT_TOLERANCE_F64: f64 = 1.0e-5;
const RIGID_DETERMINANT_TOLERANCE_F64: f64 = 2.0e-5;
// Residual checks are scaled per output element by its absolute dot-product
// sum. This remains meaningful for translations far from the origin.
const INVERSE_RESIDUAL_ULPS: f64 = 64.0;

/// FNV-1a/64 over each little-endian object id, in the given (primitive)
/// order. Primitive order is semantically significant to the SDF tape, so it
/// is deliberately neither sorted nor deduplicated; the primitive count is a
/// separate precondition field. This is the member-digest recipe the Python
/// WORLD-transform producer mirrors (`engine/scene_delta/frames.py`
/// `_ordered_member_digest`), pinned against it by the native drift guard.
#[must_use]
pub fn ordered_object_digest(objects: impl IntoIterator<Item = ObjectId>) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut digest = FNV_OFFSET;
    for object in objects {
        for byte in object.0.to_le_bytes() {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(FNV_PRIME);
        }
    }
    digest
}

/// Derive a validated rigid presentation from two column-major root matrices.
///
/// The anchor may contain any finite affine scale/shear combination with a
/// stable inverse. `current_root` normally contains the same authored affine
/// part after a global rigid move. Only their relative transform is required
/// to be orthonormal with determinant +1.
pub fn relative_rigid_instance(
    anchor_root: &[f64; 16],
    current_root: &[f64; 16],
) -> Result<RigidInstance, InstanceError> {
    let anchor = checked_affine_f64(anchor_root, InstanceMatrix::AnchorRoot)?;
    let current = checked_affine_f64(current_root, InstanceMatrix::CurrentRoot)?;

    let anchor_inverse = anchor.try_inverse().ok_or(InstanceError::SingularAnchor)?;
    if !matrix_f64_is_finite(&anchor_inverse)
        || !inverse_pair_within(
            &anchor,
            &anchor_inverse,
            INVERSE_RESIDUAL_ULPS * f64::EPSILON,
        )
    {
        return Err(InstanceError::SingularAnchor);
    }
    // Preserve the exact identity ABI for an unchanged root, including when
    // the authored anchor contains non-uniform scale or shear. Multiplying an
    // arbitrary affine matrix by its computed inverse can otherwise leave a
    // few 1e-14 translation bits that needlessly create a WORLD generation.
    if anchor_root == current_root {
        return Ok(RigidInstance::IDENTITY);
    }

    let mut relative = current * anchor_inverse;
    check_affine_f64_matrix(&relative, InstanceMatrix::Relative)?;
    canonicalize_affine_bottom_row(&mut relative);
    validate_proper_rigid(&relative)?;

    let mut inverse = relative
        .try_inverse()
        .ok_or(InstanceError::RelativeNotRigid)?;
    if !matrix_f64_is_finite(&inverse) {
        return Err(InstanceError::NonFiniteMatrix(
            InstanceMatrix::RelativeInverse,
        ));
    }
    canonicalize_affine_bottom_row(&mut inverse);
    if !inverse_pair_within(&relative, &inverse, INVERSE_RESIDUAL_ULPS * f64::EPSILON) {
        return Err(InstanceError::InverseResidual);
    }

    let local_to_world = narrow_matrix(&relative, InstanceMatrix::LocalToWorld)?;
    let world_to_local = narrow_matrix(&inverse, InstanceMatrix::WorldToLocal)?;
    let local_to_world_check = matrix_f64_from_f32(&local_to_world);
    let world_to_local_check = matrix_f64_from_f32(&world_to_local);
    if !inverse_pair_within(
        &local_to_world_check,
        &world_to_local_check,
        INVERSE_RESIDUAL_ULPS * f64::from(f32::EPSILON),
    ) {
        return Err(InstanceError::InverseResidual);
    }

    Ok(RigidInstance {
        local_to_world,
        world_to_local,
    })
}

fn checked_affine_f64(
    values: &[f64; 16],
    role: InstanceMatrix,
) -> Result<Matrix4<f64>, InstanceError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstanceError::NonFiniteMatrix(role));
    }
    let mut matrix = Matrix4::from_column_slice(values);
    check_affine_f64_matrix(&matrix, role)?;
    canonicalize_affine_bottom_row(&mut matrix);
    Ok(matrix)
}

fn check_affine_f64_matrix(
    matrix: &Matrix4<f64>,
    role: InstanceMatrix,
) -> Result<(), InstanceError> {
    if !matrix_f64_is_finite(matrix) {
        return Err(InstanceError::NonFiniteMatrix(role));
    }
    if matrix[(3, 0)].abs() > AFFINE_TOLERANCE_F64
        || matrix[(3, 1)].abs() > AFFINE_TOLERANCE_F64
        || matrix[(3, 2)].abs() > AFFINE_TOLERANCE_F64
        || (matrix[(3, 3)] - 1.0).abs() > AFFINE_TOLERANCE_F64
    {
        return Err(InstanceError::NonAffineMatrix(role));
    }
    Ok(())
}

fn validate_proper_rigid(matrix: &Matrix4<f64>) -> Result<(), InstanceError> {
    let columns = [
        [matrix[(0, 0)], matrix[(1, 0)], matrix[(2, 0)]],
        [matrix[(0, 1)], matrix[(1, 1)], matrix[(2, 1)]],
        [matrix[(0, 2)], matrix[(1, 2)], matrix[(2, 2)]],
    ];
    let determinant = matrix.fixed_view::<3, 3>(0, 0).determinant();
    if !determinant.is_finite() {
        return Err(InstanceError::NonFiniteMatrix(InstanceMatrix::Relative));
    }
    if determinant < 0.0 {
        return Err(InstanceError::RelativeReflection);
    }
    if (determinant - 1.0).abs() > RIGID_DETERMINANT_TOLERANCE_F64
        || (dot3(columns[0], columns[0]) - 1.0).abs() > RIGID_DOT_TOLERANCE_F64
        || (dot3(columns[1], columns[1]) - 1.0).abs() > RIGID_DOT_TOLERANCE_F64
        || (dot3(columns[2], columns[2]) - 1.0).abs() > RIGID_DOT_TOLERANCE_F64
        || dot3(columns[0], columns[1]).abs() > RIGID_DOT_TOLERANCE_F64
        || dot3(columns[0], columns[2]).abs() > RIGID_DOT_TOLERANCE_F64
        || dot3(columns[1], columns[2]).abs() > RIGID_DOT_TOLERANCE_F64
    {
        return Err(InstanceError::RelativeNotRigid);
    }
    Ok(())
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn narrow_matrix(matrix: &Matrix4<f64>, role: InstanceMatrix) -> Result<[f32; 16], InstanceError> {
    let mut out = [0.0; 16];
    for (target, source) in out.iter_mut().zip(matrix.as_slice()) {
        *target = *source as f32;
        if !target.is_finite() {
            return Err(InstanceError::F32OutOfRange(role));
        }
    }
    // Preserve exact affine ABI lanes after a checked f64 derivation.
    out[3] = 0.0;
    out[7] = 0.0;
    out[11] = 0.0;
    out[15] = 1.0;
    Ok(out)
}

fn matrix_f64_from_f32(matrix: &[f32; 16]) -> Matrix4<f64> {
    Matrix4::from_column_slice(&matrix.map(f64::from))
}

fn matrix_f64_is_finite(matrix: &Matrix4<f64>) -> bool {
    matrix.as_slice().iter().all(|value| value.is_finite())
}

fn canonicalize_affine_bottom_row(matrix: &mut Matrix4<f64>) {
    matrix[(3, 0)] = 0.0;
    matrix[(3, 1)] = 0.0;
    matrix[(3, 2)] = 0.0;
    matrix[(3, 3)] = 1.0;
}
