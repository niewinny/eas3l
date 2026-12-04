//! LOCAL/world transform algebra.
//!
//! A chain owns one proper-rigid [`RootFrame`]. Geometry keeps every authored
//! scale, shear, and reflection in member [`local_matrix`] values. The split is
//! deterministic and left-equivariant under a common proper-rigid world move:
//!
//! `source_matrix_world = root.world_matrix * local_matrix`
//!
//! Matrices are column-major, matching ESDL, Blender's marshalled matrices,
//! nalgebra, and the renderer storage ABI.

use std::error::Error;
use std::fmt;

use nalgebra::{Matrix3, Matrix4, Vector3};

use crate::bounds::Aabb32;
use crate::rounding::{ceil_to_f32, floor_to_f32};

/// Column-major 4x4 identity matrix in source-scene f64 precision.
pub const IDENTITY_MATRIX_F64: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, // column 0
    0.0, 1.0, 0.0, 0.0, // column 1
    0.0, 0.0, 1.0, 0.0, // column 2
    0.0, 0.0, 0.0, 1.0, // column 3
];

/// Column-major 4x4 identity matrix in renderer f32 precision.
pub const IDENTITY_MATRIX_F32: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, // column 0
    0.0, 1.0, 0.0, 0.0, // column 1
    0.0, 0.0, 1.0, 0.0, // column 2
    0.0, 0.0, 0.0, 1.0, // column 3
];

/// Matrix role attached to a [`FrameError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameMatrix {
    SourceWorld,
    WorldMatrix,
    WorldInverse,
    LocalMatrix,
}

/// Failure while validating, factoring, or applying a local/world transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    NonFiniteMatrix(FrameMatrix),
    NonAffineMatrix(FrameMatrix),
    DegenerateBasis,
    NotProperRigid(FrameMatrix),
    F32OutOfRange(FrameMatrix),
    InverseResidual,
    FactorResidual,
    NonFinitePoint,
    InvalidAabb,
    TransformedValueOutOfRange,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteMatrix(matrix) => write!(f, "{matrix:?} matrix is not finite"),
            Self::NonAffineMatrix(matrix) => write!(f, "{matrix:?} matrix is not affine"),
            Self::DegenerateBasis => f.write_str("source-world basis is degenerate or unstable"),
            Self::NotProperRigid(matrix) => {
                write!(f, "{matrix:?} matrix contains scale, shear, or reflection")
            }
            Self::F32OutOfRange(matrix) => {
                write!(f, "{matrix:?} matrix is outside the finite f32 range")
            }
            Self::InverseResidual => {
                f.write_str("world matrix and inverse do not compose reliably to identity")
            }
            Self::FactorResidual => {
                f.write_str("world and local matrices do not reconstruct the source matrix")
            }
            Self::NonFinitePoint => f.write_str("point or vector is not finite"),
            Self::InvalidAabb => f.write_str("AABB is non-finite or inverted"),
            Self::TransformedValueOutOfRange => {
                f.write_str("transformed value is outside the finite f32 range")
            }
        }
    }
}

impl Error for FrameError {}

/// A main object's proper-rigid WORLD matrix and derived inverse.
///
/// `world_matrix` is the only authored presentation value. `world_inverse` is
/// derived from it and maps world queries into LOCAL coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootFrame {
    pub world_matrix: [f64; 16],
    pub world_inverse: [f64; 16],
}

impl RootFrame {
    pub const IDENTITY: Self = Self {
        world_matrix: IDENTITY_MATRIX_F64,
        world_inverse: IDENTITY_MATRIX_F64,
    };

    /// Deterministically split a finite invertible affine root matrix.
    ///
    /// The first two source axes are orthonormalized in their fixed order and
    /// the third is their right-handed cross product. Consequently the frame
    /// is always proper rigid; scale, shear, and reflection stay in the root
    /// member's returned LOCAL matrix.
    pub fn resolve(source_matrix_world: &[f64; 16]) -> Result<(Self, [f64; 16]), FrameError> {
        let source = checked_affine(source_matrix_world, FrameMatrix::SourceWorld)?;
        let linear = source.fixed_view::<3, 3>(0, 0).into_owned();
        let maximum_column_norm = (0..3)
            .map(|column| linear.column(column).norm())
            .fold(0.0_f64, f64::max);
        if !maximum_column_norm.is_finite() || maximum_column_norm == 0.0 {
            return Err(FrameError::DegenerateBasis);
        }
        let minimum_usable_norm = maximum_column_norm * 256.0 * f64::EPSILON;

        let first = linear.column(0).into_owned();
        let first_norm = first.norm();
        if !first_norm.is_finite() || first_norm <= minimum_usable_norm {
            return Err(FrameError::DegenerateBasis);
        }
        let axis_x = first / first_norm;

        let second = linear.column(1).into_owned();
        let second_orthogonal = second - axis_x * axis_x.dot(&second);
        let second_norm = second_orthogonal.norm();
        if !second_norm.is_finite() || second_norm <= minimum_usable_norm {
            return Err(FrameError::DegenerateBasis);
        }
        let axis_y = second_orthogonal / second_norm;
        let axis_z = axis_x.cross(&axis_y);
        if !axis_z.iter().all(|value| value.is_finite()) {
            return Err(FrameError::DegenerateBasis);
        }

        let rotation = Matrix3::from_columns(&[axis_x, axis_y, axis_z]);
        let translation = Vector3::new(source[(0, 3)], source[(1, 3)], source[(2, 3)]);
        let world = affine_from_parts(&rotation, &translation);
        validate_proper_rigid(&world, FrameMatrix::WorldMatrix, RIGID_TOLERANCE_F64)?;

        // A rigid inverse is exact by construction and avoids a generic affine
        // inverse. Its bottom row is canonicalized explicitly for ABI use.
        let inverse_rotation = rotation.transpose();
        let inverse_translation = -(inverse_rotation * translation);
        let inverse = affine_from_parts(&inverse_rotation, &inverse_translation);
        if !inverse_pair_within(&world, &inverse, 64.0 * f64::EPSILON) {
            return Err(FrameError::InverseResidual);
        }

        let frame = Self {
            world_matrix: matrix_to_array(&world),
            world_inverse: matrix_to_array(&inverse),
        };
        let local = local_matrix_from_checked(&frame, &source);
        verify_factor(&world, &local, &source)?;
        Ok((frame, matrix_to_array(&local)))
    }

    /// Derive a member's authored-to-LOCAL matrix.
    pub fn derive_local_matrix(
        &self,
        source_matrix_world: &[f64; 16],
    ) -> Result<[f64; 16], FrameError> {
        let source = checked_affine(source_matrix_world, FrameMatrix::SourceWorld)?;
        let world = checked_affine(&self.world_matrix, FrameMatrix::WorldMatrix)?;
        let inverse = checked_affine(&self.world_inverse, FrameMatrix::WorldInverse)?;
        validate_proper_rigid(&world, FrameMatrix::WorldMatrix, RIGID_TOLERANCE_F64)?;
        validate_proper_rigid(&inverse, FrameMatrix::WorldInverse, RIGID_TOLERANCE_F64)?;
        if !inverse_pair_within(&world, &inverse, 64.0 * f64::EPSILON) {
            return Err(FrameError::InverseResidual);
        }
        let local = local_matrix_from_checked(self, &source);
        verify_factor(&world, &local, &source)?;
        Ok(matrix_to_array(&local))
    }

    pub fn world_point_to_local(self, point: [f64; 3]) -> Result<[f64; 3], FrameError> {
        transform_point_f64(&self.world_inverse, point)
    }

    pub fn world_vector_to_local(self, vector: [f64; 3]) -> Result<[f64; 3], FrameError> {
        transform_vector_f64(&self.world_inverse, vector)
    }

    /// Narrow the frame for renderer storage. The inverse is recomputed from
    /// the narrowed forward matrix so shader sampling and WORLD bounds share
    /// one authoritative f32 transform.
    pub fn narrow(self) -> Result<WorldTransform, FrameError> {
        WorldTransform::from_world_matrix(&self.world_matrix)
    }
}

/// Renderer-precision proper-rigid world transform and its derived inverse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldTransform {
    pub world_matrix: [f32; 16],
    pub world_inverse: [f32; 16],
}

impl WorldTransform {
    pub const IDENTITY: Self = Self {
        world_matrix: IDENTITY_MATRIX_F32,
        world_inverse: IDENTITY_MATRIX_F32,
    };

    pub fn from_world_matrix(world_matrix: &[f64; 16]) -> Result<Self, FrameError> {
        let world = checked_affine(world_matrix, FrameMatrix::WorldMatrix)?;
        validate_proper_rigid(&world, FrameMatrix::WorldMatrix, RIGID_TOLERANCE_F64)?;
        let world_matrix = narrow_matrix(&world, FrameMatrix::WorldMatrix)?;
        let narrowed = Matrix4::from_column_slice(&world_matrix.map(f64::from));
        validate_proper_rigid(&narrowed, FrameMatrix::WorldMatrix, RIGID_TOLERANCE_F32)?;
        let inverse = narrowed.try_inverse().ok_or(FrameError::InverseResidual)?;
        let world_inverse = narrow_matrix(&inverse, FrameMatrix::WorldInverse)?;
        let inverse_check = Matrix4::from_column_slice(&world_inverse.map(f64::from));
        if !inverse_pair_within(&narrowed, &inverse_check, 64.0 * f64::from(f32::EPSILON)) {
            return Err(FrameError::InverseResidual);
        }
        Ok(Self {
            world_matrix,
            world_inverse,
        })
    }

    pub fn local_aabb_to_world(self, bounds: Aabb32) -> Result<Aabb32, FrameError> {
        transform_aabb_f64(&self.world_matrix.map(f64::from), bounds)
    }
}

/// Bottom-row tolerance for source matrices. See the doc on the schema
/// constant — it is shared with `eas3l_compile::instance`, `eas3l_sdf::evaluator::types`
/// and the Python gates in `engine/scene_delta.py` so the four cannot drift
/// apart again (a9d99f47 widened two of them and left the rest at 1e-9).
pub(crate) const AFFINE_TOLERANCE_F64: f64 = eas3l_schema::limits::AFFINE_BOTTOM_ROW_TOLERANCE;
const RIGID_TOLERANCE_F64: f64 = 2.0e-12;
const RIGID_TOLERANCE_F32: f64 = 2.0e-5;

fn checked_affine(values: &[f64; 16], role: FrameMatrix) -> Result<Matrix4<f64>, FrameError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(FrameError::NonFiniteMatrix(role));
    }
    let mut matrix = Matrix4::from_column_slice(values);
    if matrix[(3, 0)].abs() > AFFINE_TOLERANCE_F64
        || matrix[(3, 1)].abs() > AFFINE_TOLERANCE_F64
        || matrix[(3, 2)].abs() > AFFINE_TOLERANCE_F64
        || (matrix[(3, 3)] - 1.0).abs() > AFFINE_TOLERANCE_F64
    {
        return Err(FrameError::NonAffineMatrix(role));
    }
    matrix[(3, 0)] = 0.0;
    matrix[(3, 1)] = 0.0;
    matrix[(3, 2)] = 0.0;
    matrix[(3, 3)] = 1.0;
    Ok(matrix)
}

fn validate_proper_rigid(
    matrix: &Matrix4<f64>,
    role: FrameMatrix,
    tolerance: f64,
) -> Result<(), FrameError> {
    if !matrix.as_slice().iter().all(|value| value.is_finite()) {
        return Err(FrameError::NonFiniteMatrix(role));
    }
    let linear = matrix.fixed_view::<3, 3>(0, 0);
    let gram = linear.transpose() * linear;
    let determinant = linear.determinant();
    if determinant <= 0.0
        || (determinant - 1.0).abs() > tolerance * 2.0
        || (gram - Matrix3::identity())
            .iter()
            .any(|value| value.abs() > tolerance)
    {
        return Err(FrameError::NotProperRigid(role));
    }
    Ok(())
}

fn affine_from_parts(rotation: &Matrix3<f64>, translation: &Vector3<f64>) -> Matrix4<f64> {
    let mut matrix = Matrix4::identity();
    matrix.fixed_view_mut::<3, 3>(0, 0).copy_from(rotation);
    matrix[(0, 3)] = translation[0];
    matrix[(1, 3)] = translation[1];
    matrix[(2, 3)] = translation[2];
    matrix
}

fn local_matrix_from_checked(frame: &RootFrame, source: &Matrix4<f64>) -> Matrix4<f64> {
    let inverse = Matrix4::from_column_slice(&frame.world_inverse);
    let inverse_rotation = inverse.fixed_view::<3, 3>(0, 0);
    let source_rotation = source.fixed_view::<3, 3>(0, 0);
    let root_translation = Vector3::new(
        frame.world_matrix[12],
        frame.world_matrix[13],
        frame.world_matrix[14],
    );
    let source_translation = Vector3::new(source[(0, 3)], source[(1, 3)], source[(2, 3)]);
    let local_rotation = inverse_rotation * source_rotation;
    // Subtract before rotating: unlike a generic inverse*source product, this
    // makes the root residual translation exactly zero at huge coordinates.
    let local_translation = inverse_rotation * (source_translation - root_translation);
    affine_from_parts(&local_rotation, &local_translation)
}

fn verify_factor(
    world: &Matrix4<f64>,
    local: &Matrix4<f64>,
    source: &Matrix4<f64>,
) -> Result<(), FrameError> {
    let reconstructed = world * local;
    for row in 0..4 {
        for column in 0..4 {
            let actual = reconstructed[(row, column)];
            let expected = source[(row, column)];
            let scale = actual.abs().max(expected.abs()).max(1.0);
            if !actual.is_finite() || (actual - expected).abs() > 256.0 * f64::EPSILON * scale {
                return Err(FrameError::FactorResidual);
            }
        }
    }
    Ok(())
}

fn matrix_to_array(matrix: &Matrix4<f64>) -> [f64; 16] {
    let mut result = [0.0; 16];
    result.copy_from_slice(matrix.as_slice());
    result
}

fn narrow_matrix(matrix: &Matrix4<f64>, role: FrameMatrix) -> Result<[f32; 16], FrameError> {
    let mut result = [0.0; 16];
    for (target, source) in result.iter_mut().zip(matrix.as_slice()) {
        *target = *source as f32;
        if !target.is_finite() {
            return Err(FrameError::F32OutOfRange(role));
        }
    }
    result[3] = 0.0;
    result[7] = 0.0;
    result[11] = 0.0;
    result[15] = 1.0;
    Ok(result)
}

fn transform_point_f64(matrix: &[f64; 16], point: [f64; 3]) -> Result<[f64; 3], FrameError> {
    if point.iter().any(|value| !value.is_finite()) {
        return Err(FrameError::NonFinitePoint);
    }
    let result = [
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    ];
    if result.iter().any(|value| !value.is_finite()) {
        return Err(FrameError::TransformedValueOutOfRange);
    }
    Ok(result)
}

fn transform_vector_f64(matrix: &[f64; 16], vector: [f64; 3]) -> Result<[f64; 3], FrameError> {
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(FrameError::NonFinitePoint);
    }
    let result = [
        matrix[0] * vector[0] + matrix[4] * vector[1] + matrix[8] * vector[2],
        matrix[1] * vector[0] + matrix[5] * vector[1] + matrix[9] * vector[2],
        matrix[2] * vector[0] + matrix[6] * vector[1] + matrix[10] * vector[2],
    ];
    if result.iter().any(|value| !value.is_finite()) {
        return Err(FrameError::TransformedValueOutOfRange);
    }
    Ok(result)
}

fn transform_aabb_f64(matrix: &[f64; 16], bounds: Aabb32) -> Result<Aabb32, FrameError> {
    if !bounds.is_valid() {
        return Err(FrameError::InvalidAabb);
    }
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let point = [
            f64::from(if corner & 1 == 0 {
                bounds.min[0]
            } else {
                bounds.max[0]
            }),
            f64::from(if corner & 2 == 0 {
                bounds.min[1]
            } else {
                bounds.max[1]
            }),
            f64::from(if corner & 4 == 0 {
                bounds.min[2]
            } else {
                bounds.max[2]
            }),
        ];
        let transformed = transform_point_f64(matrix, point)?;
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(transformed[axis]);
            maximum[axis] = maximum[axis].max(transformed[axis]);
        }
    }
    let min = minimum.map(floor_to_f32);
    let max = maximum.map(ceil_to_f32);
    if min.iter().chain(max.iter()).any(|value| !value.is_finite()) {
        return Err(FrameError::TransformedValueOutOfRange);
    }
    Ok(Aabb32 { min, max })
}

/// Both products of a claimed inverse pair are the identity within
/// `epsilon`, scaled by the summed magnitude of each dot product so a large
/// coordinate does not fail on its own rounding.
///
/// Shared with `crate::instance`, which re-implemented this pair verbatim
/// before: two copies of a numeric tolerance rule are
/// two chances to widen one and not the other.
pub(crate) fn inverse_pair_within(a: &Matrix4<f64>, b: &Matrix4<f64>, epsilon: f64) -> bool {
    inverse_product_within(a, b, epsilon) && inverse_product_within(b, a, epsilon)
}

fn inverse_product_within(a: &Matrix4<f64>, b: &Matrix4<f64>, epsilon: f64) -> bool {
    for row in 0..4 {
        for column in 0..4 {
            let mut value = 0.0;
            let mut absolute_sum = 0.0;
            for inner in 0..4 {
                let term = a[(row, inner)] * b[(inner, column)];
                value += term;
                absolute_sum += term.abs();
            }
            let expected = if row == column { 1.0 } else { 0.0 };
            let tolerance = epsilon * absolute_sum.max(1.0);
            if !value.is_finite() || (value - expected).abs() > tolerance {
                return false;
            }
        }
    }
    true
}
