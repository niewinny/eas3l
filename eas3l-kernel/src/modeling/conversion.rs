//! Explicit conversion of a complete field into a persistent local distance
//! grid. This service owns no viewport bricks, renderer caches or GPU state.
use super::{
    sources::{GridAsset, SourceBounds},
    Matrix4, ModelingError, Result,
};
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use eas3l_sdf::{evaluator::SDFEvaluator, progress::ProgressCallback};
use nalgebra::Matrix4 as Mat4;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    pub minimum: [f64; 3],
    pub maximum: [f64; 3],
}
fn finite(values: impl IntoIterator<Item = f64>) -> Result<()> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_CONVERSION",
            "conversion inputs and results must be finite",
        ))
    }
}
impl Bounds {
    fn validate(self) -> Result<()> {
        finite(self.minimum)?;
        finite(self.maximum)?;
        if (0..3).any(|i| self.minimum[i] > self.maximum[i]) {
            return Err(ModelingError::new(
                "INVALID_BOUNDS",
                "bounds minimum exceeds maximum",
            ));
        }
        Ok(())
    }
    pub fn extent(self) -> [f64; 3] {
        std::array::from_fn(|i| self.maximum[i] - self.minimum[i])
    }
}
fn matrix(world: Matrix4) -> Result<Mat4<f64>> {
    super::validate::matrix(&world, false)?;
    Ok(Mat4::from_column_slice(&world))
}
/// Always use singular values, including under a shear. This is the metric
/// used when converting world-space field values to a local persistent grid.
pub fn minimum_scale(world: Matrix4) -> Result<f64> {
    let linear = matrix(world)?.fixed_view::<3, 3>(0, 0).into_owned();
    let scale = linear.svd(false, false).singular_values.min();
    finite([scale])?;
    if scale <= 0.0 {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "conversion matrix is singular",
        ));
    }
    Ok(scale)
}
pub fn surface_bounds(vertices: &[[f64; 3]], margin: f64) -> Result<Bounds> {
    finite([margin])?;
    if margin < 0.0 || vertices.is_empty() {
        return Err(ModelingError::new(
            "INVALID_BOUNDS",
            "surface bounds need vertices and a nonnegative margin",
        ));
    }
    let mut result = Bounds {
        minimum: [f64::INFINITY; 3],
        maximum: [f64::NEG_INFINITY; 3],
    };
    for vertex in vertices {
        finite(*vertex)?;
        for axis in 0..3 {
            result.minimum[axis] = result.minimum[axis].min(vertex[axis]);
            result.maximum[axis] = result.maximum[axis].max(vertex[axis]);
        }
    }
    for axis in 0..3 {
        result.minimum[axis] -= margin;
        result.maximum[axis] += margin;
    }
    result.validate()?;
    Ok(result)
}
pub fn grid_domain(
    world_bounds: Bounds,
    world: Matrix4,
    surface: Option<Bounds>,
) -> Result<Bounds> {
    world_bounds.validate()?;
    let inverse = matrix(world)?
        .try_inverse()
        .ok_or_else(|| ModelingError::new("INVALID_TRANSFORM", "conversion matrix is singular"))?;
    let mut result = Bounds {
        minimum: [f64::INFINITY; 3],
        maximum: [f64::NEG_INFINITY; 3],
    };
    for corner in 0..8 {
        let p = std::array::from_fn::<_, 3, _>(|i| {
            if corner & (1 << i) != 0 {
                world_bounds.minimum[i]
            } else {
                world_bounds.maximum[i]
            }
        });
        for axis in 0..3 {
            let value = inverse[(axis, 0)] * p[0]
                + inverse[(axis, 1)] * p[1]
                + inverse[(axis, 2)] * p[2]
                + inverse[(axis, 3)];
            result.minimum[axis] = result.minimum[axis].min(value);
            result.maximum[axis] = result.maximum[axis].max(value);
        }
    }
    result.validate()?;
    if let Some(surface) = surface {
        finite(surface.minimum)?;
        finite(surface.maximum)?;
        let tight = Bounds {
            minimum: std::array::from_fn(|i| {
                result.minimum[i].max(surface.minimum[i].min(surface.maximum[i]))
            }),
            maximum: std::array::from_fn(|i| {
                result.maximum[i].min(surface.minimum[i].max(surface.maximum[i]))
            }),
        };
        if tight.extent().into_iter().all(|v| v > 0.0) {
            result = tight;
        }
    }
    Ok(result)
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConversionPolicy {
    pub max_voxels: usize,
    pub points_per_batch: usize,
    pub minimum_world_scale: f64,
}
impl Default for ConversionPolicy {
    fn default() -> Self {
        Self {
            max_voxels: 268_435_456,
            points_per_batch: 2_000_000,
            minimum_world_scale: 0.0,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldGridRequest {
    pub world_bounds: Bounds,
    pub world_matrix: Matrix4,
    pub resolution: u32,
    pub padding: u32,
    #[serde(default)]
    pub surface_local: Option<Bounds>,
    #[serde(default)]
    pub policy: ConversionPolicy,
}
/// Constructed only by preflight. Sampling never accepts unchecked lattice
/// dimensions or a caller-modified metric after memory admission.
#[derive(Clone, Debug, Serialize)]
pub struct FieldGridPlan {
    local_bounds: Bounds,
    extent: [f64; 3],
    dims: [u32; 3],
    origin: [f64; 3],
    spacing: f64,
    minimum_scale: f64,
    sample_count: usize,
    points_per_batch: usize,
    world_matrix: Matrix4,
}
impl FieldGridPlan {
    pub fn new(request: &FieldGridRequest) -> Result<Self> {
        let policy = request.policy;
        finite([policy.minimum_world_scale])?;
        if policy.max_voxels == 0
            || policy.points_per_batch == 0
            || policy.minimum_world_scale < 0.0
            || request.resolution == 0
        {
            return Err(ModelingError::new(
                "INVALID_CONVERSION_POLICY",
                "conversion budgets and resolution must be positive",
            ));
        }
        let minimum_scale = minimum_scale(request.world_matrix)?;
        if minimum_scale < policy.minimum_world_scale {
            return Err(ModelingError::new(
                "INVALID_TRANSFORM",
                "object scale is ~zero on an axis",
            ));
        }
        let local_bounds = grid_domain(
            request.world_bounds,
            request.world_matrix,
            request.surface_local,
        )?;
        let extent = local_bounds.extent();
        finite(extent)?;
        let longest = extent.into_iter().fold(0.0, f64::max);
        let spacing = longest / f64::from(request.resolution);
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(ModelingError::new(
                "INVALID_BOUNDS",
                "chain bounds are degenerate",
            ));
        }
        let mut dims = [0u32; 3];
        let mut sample_count = 1usize;
        for axis in 0..3 {
            let size = (extent[axis] / spacing).ceil() + 2.0 * f64::from(request.padding);
            if !size.is_finite() || size < 2.0 || size > f64::from(u32::MAX) {
                return Err(ModelingError::new(
                    "CAPACITY",
                    "grid dimensions must be 2..u32::MAX",
                ));
            }
            dims[axis] = size as u32;
            sample_count = sample_count
                .checked_mul(dims[axis] as usize)
                .ok_or_else(|| ModelingError::new("CAPACITY", "grid sample count overflows"))?;
        }
        if sample_count > policy.max_voxels {
            return Err(ModelingError::new(
                "CAPACITY",
                format!(
                    "grid {}x{}x{} exceeds the bake cap — lower the resolution",
                    dims[0], dims[1], dims[2]
                ),
            ));
        }
        let origin =
            std::array::from_fn(|i| local_bounds.minimum[i] - f64::from(request.padding) * spacing);
        finite(origin)?;
        Ok(Self {
            local_bounds,
            extent,
            dims,
            origin,
            spacing,
            minimum_scale,
            sample_count,
            points_per_batch: policy.points_per_batch.min(sample_count),
            world_matrix: request.world_matrix,
        })
    }
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }
    pub fn spacing(&self) -> f64 {
        self.spacing
    }
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }
    pub fn bounds(&self) -> Bounds {
        self.local_bounds
    }
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }
    pub fn convert(
        &self,
        evaluator: &SDFEvaluator,
        progress: &dyn ProgressCallback,
    ) -> Result<ConvertedGrid> {
        if evaluator.has_checked_tape_ops() {
            self.try_sample(
                |points| {
                    evaluator
                        .try_evaluate_exact(points)
                        .map_err(|issue| ModelingError::new(issue.code(), issue.to_string()))
                },
                progress,
            )
        } else {
            self.sample(|points| evaluator.evaluate_exact(points), progress)
        }
    }
    /// Sampling is deliberately exact/full-domain, including the padded shell.
    /// Batches may split a z-plane so the point budget is a true memory bound.
    pub fn sample(
        &self,
        evaluate: impl Fn(&[[f64; 3]]) -> Vec<f64>,
        progress: &dyn ProgressCallback,
    ) -> Result<ConvertedGrid> {
        self.try_sample(|points| Ok(evaluate(points)), progress)
    }

    /// A failed batch refuses the conversion before a partial asset exists.
    pub fn try_sample(
        &self,
        evaluate: impl Fn(&[[f64; 3]]) -> Result<Vec<f64>>,
        progress: &dyn ProgressCallback,
    ) -> Result<ConvertedGrid> {
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(self.sample_count)
            .map_err(|e| ModelingError::new("CAPACITY", e.to_string()))?;
        let mut points = Vec::new();
        points
            .try_reserve_exact(self.points_per_batch)
            .map_err(|e| ModelingError::new("CAPACITY", e.to_string()))?;
        let nx = self.dims[0] as usize;
        let plane = nx * self.dims[1] as usize;
        let inverse_scale = 1.0 / self.minimum_scale;
        finite([inverse_scale])?;
        for start in (0..self.sample_count).step_by(self.points_per_batch) {
            cancelled(progress)?;
            points.clear();
            let end = start
                .saturating_add(self.points_per_batch)
                .min(self.sample_count);
            for index in start..end {
                let lattice = [
                    index % nx,
                    (index / nx) % self.dims[1] as usize,
                    index / plane,
                ];
                let local: [f64; 3] = std::array::from_fn(|i| {
                    self.origin[i] + (lattice[i] as f64 + 0.5) * self.spacing
                });
                let m = &self.world_matrix;
                let point = std::array::from_fn(|i| {
                    m[i] * local[0] + m[4 + i] * local[1] + m[8 + i] * local[2] + m[12 + i]
                });
                finite(point)?;
                points.push(point);
            }
            let values = evaluate(&points)?;
            if values.len() != points.len() {
                return Err(ModelingError::new(
                    "INVALID_FIELD",
                    "field query returned an incorrect sample count",
                ));
            }
            for value in values {
                let sample = (value * inverse_scale) as f32;
                if !sample.is_finite() {
                    return Err(ModelingError::new(
                        "INVALID_FIELD",
                        "field conversion produced a nonfinite sample",
                    ));
                }
                samples.push(sample);
            }
            progress.report(
                end as f64 / self.sample_count as f64,
                "Sampling field asset",
            );
        }
        cancelled(progress)?;
        let bound = normalize_grid(&mut samples, self.dims, self.spacing)?;
        cancelled(progress)?;
        let hash = grid_hash(&samples, self.dims, self.spacing, self.origin)?;
        let surface = SourceBounds {
            center: std::array::from_fn(|i| {
                (self.local_bounds.minimum[i] + self.local_bounds.maximum[i]) * 0.5
            }),
            half_extents: self.extent.map(|v| v * 0.5),
        };
        let asset = Arc::new(GridAsset::new(
            hash,
            self.dims,
            self.origin,
            self.spacing,
            samples.into(),
            surface,
        )?);
        Ok(ConvertedGrid {
            asset,
            plan: self.clone(),
            lipschitz_before: bound,
        })
    }
}
pub struct ConvertedGrid {
    pub asset: Arc<GridAsset>,
    pub plan: FieldGridPlan,
    pub lipschitz_before: f64,
}
fn cancelled(progress: &dyn ProgressCallback) -> Result<()> {
    if progress.is_cancelled() {
        Err(ModelingError::new(
            "CANCELLED",
            "field asset conversion cancelled",
        ))
    } else {
        Ok(())
    }
}
fn grid_length(dims: [u32; 3]) -> Option<usize> {
    dims.into_iter()
        .try_fold(1usize, |n, v| n.checked_mul(v as usize))
}
pub fn trilinear_bound(samples: &[f32], dims: [u32; 3], spacing: f64) -> Result<f64> {
    if dims.iter().any(|v| *v < 2)
        || grid_length(dims) != Some(samples.len())
        || !spacing.is_finite()
        || spacing <= 0.0
        || samples.iter().any(|v| !v.is_finite())
    {
        return Err(ModelingError::new(
            "INVALID_GRID",
            "grid needs finite samples, positive spacing and matching dimensions >=2",
        ));
    }
    let [nx, ny, nz] = dims.map(|v| v as usize);
    let plane = nx * ny;
    let mut maximum: f64 = 0.0;
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let base = z * plane + y * nx + x;
                let value = |dx, dy, dz| f64::from(samples[base + dx + dy * nx + dz * plane]);
                let dx = (value(1, 0, 0) - value(0, 0, 0))
                    .abs()
                    .max((value(1, 1, 0) - value(0, 1, 0)).abs())
                    .max((value(1, 0, 1) - value(0, 0, 1)).abs())
                    .max((value(1, 1, 1) - value(0, 1, 1)).abs());
                let dy = (value(0, 1, 0) - value(0, 0, 0))
                    .abs()
                    .max((value(1, 1, 0) - value(1, 0, 0)).abs())
                    .max((value(0, 1, 1) - value(0, 0, 1)).abs())
                    .max((value(1, 1, 1) - value(1, 0, 1)).abs());
                let dz = (value(0, 0, 1) - value(0, 0, 0))
                    .abs()
                    .max((value(1, 0, 1) - value(1, 0, 0)).abs())
                    .max((value(0, 1, 1) - value(0, 1, 0)).abs())
                    .max((value(1, 1, 1) - value(1, 1, 0)).abs());
                maximum = maximum.max(dx * dx + dy * dy + dz * dz);
            }
        }
    }
    let bound = maximum.sqrt() / spacing;
    finite([bound])?;
    Ok(bound)
}
pub fn normalize_grid(samples: &mut [f32], dims: [u32; 3], spacing: f64) -> Result<f64> {
    let bound = trilinear_bound(samples, dims, spacing)?;
    if bound > 1.0 {
        let factor = (1.0 / (bound * (1.0 + 1e-6))) as f32;
        if factor <= 0.0 {
            return Err(ModelingError::new(
                "NUMBER_RANGE",
                "grid normalization cannot preserve the surface in f32",
            ));
        }
        if samples
            .iter()
            .any(|value| *value != 0.0 && *value * factor == 0.0)
        {
            return Err(ModelingError::new(
                "NUMBER_RANGE",
                "grid normalization would erase a nonzero sample",
            ));
        }
        for value in samples {
            *value *= factor;
        }
    }
    Ok(bound)
}
pub fn grid_hash(samples: &[f32], dims: [u32; 3], spacing: f64, origin: [f64; 3]) -> Result<u64> {
    if grid_length(dims) != Some(samples.len()) {
        return Err(ModelingError::new(
            "INVALID_GRID",
            "grid sample count mismatch",
        ));
    }
    finite([spacing])?;
    finite(origin)?;
    let mut hash = Blake2bVar::new(8).expect("fixed Blake2b digest size");
    for value in samples {
        hash.update(&value.to_le_bytes());
    }
    for value in dims {
        hash.update(&i64::from(value).to_le_bytes());
    }
    for value in [spacing, origin[0], origin[1], origin[2]] {
        hash.update(&value.to_le_bytes());
    }
    let mut bytes = [0u8; 8];
    hash.finalize_variable(&mut bytes)
        .expect("fixed Blake2b digest buffer");
    Ok(u64::from_le_bytes(bytes))
}
#[derive(Clone, Debug, Serialize)]
pub struct DisplayMeshPlan {
    pub inverse_matrix: Matrix4,
    pub cell: f64,
}
pub fn display_mesh_plan(
    bounds: Bounds,
    world: Matrix4,
    resolution: u32,
) -> Result<DisplayMeshPlan> {
    bounds.validate()?;
    if resolution == 0 {
        return Err(ModelingError::new(
            "INVALID_RESOLUTION",
            "display mesh resolution must be positive",
        ));
    }
    let inverse = matrix(world)?
        .try_inverse()
        .ok_or_else(|| ModelingError::new("INVALID_TRANSFORM", "object matrix is singular"))?;
    let mut inverse_matrix = [0.0; 16];
    inverse_matrix.copy_from_slice(inverse.as_slice());
    let cell = bounds.extent().into_iter().fold(0.0, f64::max) / f64::from(resolution);
    finite([cell])?;
    Ok(DisplayMeshPlan {
        inverse_matrix,
        cell,
    })
}
