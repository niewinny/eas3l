//! Measurements and edits of a source after caller-supplied local scaling.
use super::*;

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScaledDimensionPolicy {
    pub dimensions: DimensionPolicy,
    pub minimum_size: f64,
    pub minimum_scale: f64,
}
impl Default for ScaledDimensionPolicy {
    fn default() -> Self {
        Self {
            dimensions: DimensionPolicy::default(),
            minimum_size: f64::from(f32::MIN_POSITIVE),
            minimum_scale: 0.0,
        }
    }
}
impl ScaledDimensionPolicy {
    fn validate(self) -> Result<()> {
        self.dimensions.validate()?;
        finite(&[self.minimum_size, self.minimum_scale])?;
        if self.minimum_size <= 0.0 || self.minimum_scale < 0.0 {
            return Err(ModelingError::new(
                "INVALID_DIMENSION_POLICY",
                "minimum size must be positive and scale tolerance nonnegative",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaledDimensionsInput {
    pub kind: String,
    pub half_extents: Vec3,
    pub scale: Vec3,
    #[serde(default = "three")]
    pub prism_sides: u32,
    #[serde(default)]
    pub policy: ScaledDimensionPolicy,
}
fn three() -> u32 {
    3
}
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum ScaledMeasure {
    Axis { axis: usize },
    Radius,
    Height,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScaledDimensionWrites {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub half_extents: Option<Vec3>,
    pub scales: Vec<(usize, f64)>,
}
impl ScaledDimensionsInput {
    fn validate(&self) -> Result<()> {
        self.policy.validate()?;
        finite(&self.half_extents)?;
        finite(&self.scale)
    }
    fn radius_axes(&self) -> Option<usize> {
        match self.kind.as_str() {
            "SPHERE" => Some(3),
            "CYLINDER" | "CONE" | "CAPSULE" => Some(2),
            "PRISM" if self.prism_sides >= 4 => Some(2),
            _ => None,
        }
    }
    fn half(&self, axis: usize) -> f64 {
        self.half_extents[axis].max(self.policy.dimensions.min_half)
    }
    fn height_half(&self) -> f64 {
        if self.kind == "SPHERE" {
            self.half(0).min(self.half(1)).min(self.half(2))
        } else if self.kind == "CAPSULE" {
            self.half(2).max(self.half(0).min(self.half(1)))
        } else {
            self.half(2)
        }
    }
}

pub fn read_scaled(input: &ScaledDimensionsInput, measure: ScaledMeasure) -> Result<f64> {
    input.validate()?;
    let result = match measure {
        ScaledMeasure::Axis { axis } => {
            axes(axis, 1)?;
            2.0 * input.half(axis) * input.scale[axis].abs()
        }
        ScaledMeasure::Height => 2.0 * input.height_half() * input.scale[2].abs(),
        ScaledMeasure::Radius => {
            let Some(count) = input.radius_axes() else {
                return Ok(0.0);
            };
            let radius = (0..count)
                .map(|axis| input.half(axis))
                .fold(f64::INFINITY, f64::min);
            let scale = input.scale[..count]
                .iter()
                .map(|s| s.abs())
                .fold(f64::INFINITY, f64::min);
            radius * scale
        }
    };
    finite(&[result])?;
    Ok(result)
}

pub fn write_scaled(
    input: &ScaledDimensionsInput,
    measure: ScaledMeasure,
    value: f64,
) -> Result<ScaledDimensionWrites> {
    input.validate()?;
    finite(&[value])?;
    let mut result = ScaledDimensionWrites::default();
    match measure {
        ScaledMeasure::Radius => {
            let Some(count) = input.radius_axes() else {
                return Ok(result);
            };
            let current = read_scaled(input, measure)?;
            if current == 0.0 {
                return Ok(result);
            }
            let ratio = value.max(input.policy.minimum_size) / current;
            result.scales = (0..count)
                .map(|axis| (axis, input.scale[axis] * ratio))
                .collect();
        }
        _ => {
            let axis = match measure {
                ScaledMeasure::Axis { axis } => axis,
                _ => 2,
            };
            axes(axis, 1)?;
            if matches!(
                input.kind.as_str(),
                "INFILL" | "GYROID" | "DIAMOND" | "SCHWARZ_P"
            ) {
                let scale = input.scale[axis].abs();
                if scale <= input.policy.minimum_scale {
                    return Ok(result);
                }
                let mut half = input.half_extents;
                half[axis] = (value / (2.0 * scale)).max(input.policy.dimensions.min_half);
                finite(&half)?;
                result.half_extents = Some(half);
            } else {
                let half = if matches!(measure, ScaledMeasure::Height) {
                    input.height_half()
                } else {
                    input.half(axis)
                };
                let scale = (value.max(input.policy.minimum_size) / (2.0 * half))
                    .copysign(input.scale[axis]);
                result.scales.push((axis, scale));
            }
        }
    }
    for (_, value) in &result.scales {
        finite(&[*value])?;
    }
    Ok(result)
}

pub fn triangle_angle(half: Vec3) -> Result<f64> {
    finite(&half)?;
    let diameter = 2.0 * half[0];
    finite(&[diameter])?;
    let angle = (2.0 * half[1].atan2(diameter)).to_degrees();
    finite(&[angle])?;
    Ok(angle)
}

/// Intrinsic parameters, excluding any owner transform or rendering envelope.
pub fn read_intrinsic(
    kind: &str,
    half: Vec3,
    measure: ScaledMeasure,
    policy: DimensionPolicy,
) -> Result<f64> {
    policy.validate()?;
    finite(&half)?;
    let result = match measure {
        ScaledMeasure::Axis { axis } => 2.0 * extent("BOX", half, axis, policy)?,
        ScaledMeasure::Height => 2.0 * extent(kind, half, 2, policy)?,
        ScaledMeasure::Radius if radial(kind) => extent(kind, half, 0, policy)?,
        ScaledMeasure::Radius => {
            return Err(ModelingError::new(
                "INVALID_DIMENSIONS",
                "source has no intrinsic radius",
            ))
        }
    };
    finite(&[result])?;
    Ok(result)
}

pub fn write_intrinsic(
    kind: &str,
    half: Vec3,
    measure: ScaledMeasure,
    value: f64,
    policy: DimensionPolicy,
) -> Result<Vec3> {
    policy.validate()?;
    finite(&half)?;
    finite(&[value])?;
    let mut result = half;
    match measure {
        ScaledMeasure::Radius if radial(kind) => {
            let radius = value.max(half_floor(kind, policy));
            for component in result.iter_mut().take(if kind == "SPHERE" { 3 } else { 2 }) {
                *component = radius;
            }
        }
        ScaledMeasure::Radius => {
            return Err(ModelingError::new(
                "INVALID_DIMENSIONS",
                "source has no intrinsic radius",
            ))
        }
        _ => {
            let axis = match measure {
                ScaledMeasure::Axis { axis } => axis,
                _ => 2,
            };
            axes(axis, 1)?;
            result[axis] = (0.5 * value).max(half_floor(kind, policy));
        }
    }
    finite(&result)?;
    Ok(result)
}

pub fn triangle_half_width(
    apex: f64,
    angle_degrees: f64,
    fallback_apex: Option<f64>,
    policy: DimensionPolicy,
) -> Result<f64> {
    policy.validate()?;
    finite(&[apex, angle_degrees])?;
    if let Some(fallback) = fallback_apex {
        finite(&[fallback])?;
        if fallback <= 0.0 {
            return Err(ModelingError::new(
                "INVALID_DIMENSIONS",
                "fallback apex must be positive",
            ));
        }
    }
    if !(0.0..180.0).contains(&angle_degrees) {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "triangle angle must be in [0,180) degrees",
        ));
    }
    let apex = if apex <= policy.min_half {
        fallback_apex.unwrap_or(apex)
    } else {
        apex
    };
    let half = (2.0 * apex * (angle_degrees / 2.0).to_radians().tan()).max(policy.min_half);
    finite(&[half])?;
    Ok(half)
}

pub fn prism_sides(
    old_sides: u32,
    new_sides: u32,
    dimensions: Dimensions,
    angle_degrees: f64,
    policy: DimensionPolicy,
) -> Result<Dimensions> {
    policy.validate()?;
    finite(&dimensions.half_extents)?;
    finite(&dimensions.center)?;
    finite(&[angle_degrees])?;
    if !(3..=65536).contains(&old_sides) || !(3..=65536).contains(&new_sides) {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "prism counts must be in 3..65536",
        ));
    }
    if old_sides == new_sides {
        return Ok(dimensions);
    }
    let inner = if old_sides == 3 {
        dimensions.half_extents[0]
    } else {
        dimensions.half_extents[0] * (std::f64::consts::PI / f64::from(old_sides)).cos()
    };
    let mut result = dimensions;
    if new_sides >= 4 {
        let outer = inner / (std::f64::consts::PI / f64::from(new_sides)).cos();
        result.half_extents = [outer, outer, dimensions.half_extents[2]];
        result.center = [0.0, 0.0, dimensions.center[2]];
    } else {
        result.half_extents = [
            inner,
            triangle_half_width(inner, angle_degrees, None, policy)?,
            dimensions.half_extents[2],
        ];
    }
    finite(&result.half_extents)?;
    Ok(result)
}
