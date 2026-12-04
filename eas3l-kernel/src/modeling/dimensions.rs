//! Intrinsic dimension edits. Inputs/results use the caller's model units.
//!
//! Pointer reads, key interpretation, viewport projection and undo publication
//! belong to the client. These operations own the geometric boundary/support
//! rules and preserve an anchored opposite boundary after a size clamp.
use super::{ModelingError, Result};
use serde::{Deserialize, Serialize};

mod scaled;
pub use scaled::*;

pub type Vec2 = [f64; 2];
pub type Vec3 = [f64; 3];

/// Minimum edit sizes are caller policy, not a viewport unit assumption.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DimensionPolicy {
    pub min_half: f64,
    pub screw_min_half: f64,
}
impl Default for DimensionPolicy {
    fn default() -> Self {
        Self {
            min_half: f64::from(f32::MIN_POSITIVE),
            screw_min_half: f64::from(f32::MIN_POSITIVE),
        }
    }
}
impl DimensionPolicy {
    pub(super) fn validate(self) -> Result<()> {
        finite(&[self.min_half, self.screw_min_half])?;
        if self.min_half <= 0.0 || self.screw_min_half <= 0.0 {
            return Err(ModelingError::new(
                "INVALID_DIMENSION_POLICY",
                "minimum edit sizes must be positive",
            ));
        }
        Ok(())
    }
}

pub fn regular_profile(sides: usize) -> Result<Vec<Vec2>> {
    if !(4..=65536).contains(&sides) {
        return Err(ModelingError::new(
            "INVALID_PROFILE",
            "regular dimension profile needs 4..65536 sides",
        ));
    }
    let step = std::f64::consts::TAU / sides as f64;
    Ok((0..sides)
        .map(|index| {
            let angle = (index as f64 + 0.5) * step;
            [angle.cos(), angle.sin()]
        })
        .collect())
}

fn finite(values: &[f64]) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "dimension inputs must be finite",
        ))
    }
}
fn axes(axis: usize, side: i32) -> Result<()> {
    if axis < 3 && matches!(side, -1 | 1) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_BOUNDARY",
            "axis must be 0..2 and side must be -1 or 1",
        ))
    }
}
fn radial(kind: &str) -> bool {
    matches!(
        kind,
        "CYLINDER" | "CONE" | "CAPSULE" | "SPHERE" | "PRISM" | "SECTION" | "SCREW"
    )
}
fn boxed(kind: &str) -> bool {
    matches!(
        kind,
        "BOX"
            | "OBLONG"
            | "TRAPEZOID"
            | "TRIPRISM"
            | "ELLIPSOID"
            | "STADIUM"
            | "PLANE"
            | "INFILL"
            | "GYROID"
            | "DIAMOND"
            | "SCHWARZ_P"
    )
}
pub fn half_floor(kind: &str, policy: DimensionPolicy) -> f64 {
    if kind == "SCREW" {
        policy.screw_min_half
    } else {
        policy.min_half
    }
}
pub fn kind_for(kind: &str, axis: usize) -> Option<&'static str> {
    if axis >= 3 {
        return None;
    }
    if boxed(kind) {
        if matches!(kind, "ELLIPSOID" | "STADIUM" | "PLANE") {
            return Some(
                [
                    "width",
                    "length",
                    if kind == "PLANE" {
                        "thickness"
                    } else {
                        "height"
                    },
                ][axis],
            );
        }
        return Some(["width", "depth", "height"][axis]);
    }
    if radial(kind) {
        return Some(if axis < 2 || kind == "SPHERE" {
            "radius"
        } else {
            "height"
        });
    }
    if matches!(kind, "NGON" | "TEXT") && axis == 2 {
        Some("depth")
    } else {
        None
    }
}
pub fn extent(kind: &str, half: Vec3, axis: usize, policy: DimensionPolicy) -> Result<f64> {
    axes(axis, 1)?;
    policy.validate()?;
    finite(&half)?;
    let half = half.map(|value| value.max(half_floor(kind, policy)));
    Ok(if kind == "SPHERE" {
        half.into_iter().fold(f64::INFINITY, f64::min)
    } else if radial(kind) && axis < 2 {
        half[0].min(half[1])
    } else if kind == "CAPSULE" && axis == 2 {
        half[2].max(half[0].min(half[1]))
    } else {
        half[axis]
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryInput {
    pub kind: String,
    pub half_extents: Vec3,
    pub center: Vec3,
    pub axis: usize,
    pub side: i32,
    #[serde(default)]
    pub profile: Vec<Vec2>,
    #[serde(default)]
    pub direction: Option<Vec3>,
    #[serde(default)]
    pub policy: DimensionPolicy,
}
impl BoundaryInput {
    fn validate(&self) -> Result<()> {
        axes(self.axis, self.side)?;
        self.policy.validate()?;
        finite(&self.half_extents)?;
        finite(&self.center)?;
        for point in &self.profile {
            finite(point)?;
        }
        if let Some(direction) = self.direction {
            finite(&direction)?;
            let squared = direction.iter().map(|value| value * value).sum::<f64>();
            if (squared - 1.0).abs() > 1e-5 {
                return Err(ModelingError::new(
                    "INVALID_DIRECTION",
                    "dimension direction must be a unit vector",
                ));
            }
        }
        if self.profile.len() > 65536 {
            return Err(ModelingError::new(
                "CAPACITY",
                "dimension support profile exceeds 65536 points",
            ));
        }
        if kind_for(&self.kind, self.axis).is_none() {
            return Err(ModelingError::new(
                "INVALID_BOUNDARY",
                "unsupported primitive boundary",
            ));
        }
        Ok(())
    }
    fn radial_direction(&self) -> Option<Vec3> {
        if kind_for(&self.kind, self.axis) == Some("radius") {
            self.direction
        } else {
            None
        }
    }
}

pub fn boundary_point(input: &BoundaryInput) -> Result<Vec3> {
    input.validate()?;
    let radius = extent(&input.kind, input.half_extents, input.axis, input.policy)?;
    let mut result = input.center;
    if let Some(direction) = input.radial_direction() {
        let offset = if input.profile.is_empty() {
            let drop = if input.kind == "CONE" {
                input.half_extents[2].max(input.policy.min_half)
            } else {
                0.0
            };
            [
                direction[0] * radius,
                direction[1] * radius,
                direction[2] * radius - drop,
            ]
        } else {
            // The first maximum wins, preserving the authored support order.
            let mut best = input.profile[0];
            let mut score = best[0] * direction[0] + best[1] * direction[1];
            for point in &input.profile[1..] {
                let candidate = point[0] * direction[0] + point[1] * direction[1];
                if candidate > score {
                    best = *point;
                    score = candidate;
                }
            }
            [best[0] * radius, best[1] * radius, 0.0]
        };
        for axis in 0..3 {
            result[axis] += offset[axis];
        }
    } else if !input.profile.is_empty() && input.axis < 2 {
        let mut best = input.profile[0];
        for point in &input.profile[1..] {
            if f64::from(input.side) * point[input.axis] > f64::from(input.side) * best[input.axis]
            {
                best = *point;
            }
        }
        result[0] += best[0] * radius;
        result[1] += best[1] * radius;
    } else {
        result[input.axis] += f64::from(input.side) * radius;
        if matches!(input.kind.as_str(), "CONE" | "TRAPEZOID") && input.axis < 2 {
            result[2] -= input.half_extents[2].max(input.policy.min_half);
        } else if input.kind == "TRIPRISM" && input.axis < 2 {
            if input.axis == 1 {
                result[0] += input.half_extents[0].max(input.policy.min_half);
            }
            result[2] -= input.half_extents[2].max(input.policy.min_half);
        }
    }
    finite(&result)?;
    Ok(result)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResizeInput {
    pub boundary: BoundaryInput,
    pub motion: f64,
    #[serde(default)]
    pub symmetric: bool,
    #[serde(default)]
    pub minimum: Option<f64>,
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dimensions {
    pub half_extents: Vec3,
    pub center: Vec3,
}

/// Intrinsic stored dimensions, excluding renderer culling margins. A source
/// such as Screw supplies its already resolved intrinsic dimensions here.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadInput {
    pub kind: String,
    pub half_extents: Vec3,
    pub center: Vec3,
    #[serde(default)]
    pub place: Vec3,
    #[serde(default)]
    pub points: Vec<Vec2>,
    #[serde(default)]
    pub depth: f64,
    #[serde(default)]
    pub policy: DimensionPolicy,
}
pub fn read(input: &ReadInput) -> Result<Dimensions> {
    input.policy.validate()?;
    finite(&input.half_extents)?;
    finite(&input.center)?;
    finite(&input.place)?;
    finite(&[input.depth])?;
    if input.points.len() > 65536 {
        return Err(ModelingError::new(
            "CAPACITY",
            "dimension points exceed 65536",
        ));
    }
    for point in &input.points {
        finite(point)?;
    }
    let mut result = Dimensions {
        half_extents: input.half_extents,
        center: input.center,
    };
    if input.kind == "NGON" {
        result.center[2] = input.place[2];
        if !input.points.is_empty() {
            for axis in 0..2 {
                let low = input
                    .points
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::INFINITY, f64::min);
                let high = input
                    .points
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::NEG_INFINITY, f64::max);
                result.center[axis] = (low + high) * 0.5;
            }
        }
    } else if input.kind == "TEXT" {
        let depth = input.depth.max(input.policy.min_half);
        result.half_extents[2] = (depth * 0.5).max(input.policy.min_half);
        result.center[2] = depth * 0.5;
    }
    finite(&result.half_extents)?;
    finite(&result.center)?;
    Ok(result)
}

pub fn minimum_extent(
    kind: &str,
    axis: usize,
    thread_depth: f64,
    policy: DimensionPolicy,
) -> Result<f64> {
    axes(axis, 1)?;
    policy.validate()?;
    finite(&[thread_depth])?;
    if thread_depth < 0.0 {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "thread depth must be nonnegative",
        ));
    }
    let result = half_floor(kind, policy)
        + if kind == "SCREW" && axis < 2 {
            thread_depth
        } else {
            0.0
        };
    finite(&[result])?;
    Ok(result)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteInput {
    pub kind: String,
    pub dimensions: Dimensions,
    #[serde(default)]
    pub place: Vec3,
    #[serde(default)]
    pub thread_depth: f64,
    #[serde(default = "default_centered")]
    pub centered: bool,
    #[serde(default)]
    pub flipped: bool,
    #[serde(default)]
    pub policy: DimensionPolicy,
}
fn default_centered() -> bool {
    true
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DimensionWrites {
    pub half_extents: Vec3,
    pub bbox_center: Vec3,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_outer_radius: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_datum: Option<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngon_depth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curve_depth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prism_angle: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_height: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bevel: Option<f64>,
}
pub fn value_writes(input: &WriteInput) -> Result<DimensionWrites> {
    let Dimensions {
        half_extents: half,
        center,
    } = input.dimensions;
    input.policy.validate()?;
    finite(&half)?;
    finite(&center)?;
    finite(&input.place)?;
    finite(&[input.thread_depth])?;
    let mut values = DimensionWrites {
        half_extents: half,
        bbox_center: center,
        shape_outer_radius: None,
        shape_length: None,
        shape_datum: None,
        place: None,
        ngon_depth: None,
        curve_depth: None,
        prism_angle: None,
        shape_width: None,
        shape_height: None,
        bevel: None,
    };
    match input.kind.as_str() {
        "SCREW" => {
            if input.thread_depth < 0.0 {
                return Err(ModelingError::new(
                    "INVALID_DIMENSIONS",
                    "thread depth must be nonnegative",
                ));
            }
            let length = (2.0 * half[2]).max(2.0 * input.policy.screw_min_half);
            let core = (half[0].min(half[1]) - input.thread_depth).max(input.policy.screw_min_half);
            let datum = [
                center[0],
                center[1],
                center[2] - if input.centered { 0.0 } else { length / 2.0 },
            ];
            values.shape_outer_radius = Some(core);
            values.shape_length = Some(length);
            values.shape_datum = Some(datum);
            values.half_extents = [
                core + input.thread_depth,
                core + input.thread_depth,
                length / 2.0,
            ];
            // The datum is authoritative; these are the source's canonical
            // dimensions before any compiler culling or conversion padding.
            values.bbox_center = [
                datum[0],
                datum[1],
                datum[2] + if input.centered { 0.0 } else { length / 2.0 },
            ];
        }
        "NGON" => {
            values.place = Some([input.place[0], input.place[1], center[2]]);
            values.ngon_depth = Some(half[2]);
            values.bbox_center = [0.0, 0.0, center[2]];
        }
        "TEXT" => values.curve_depth = Some(2.0 * half[2]),
        "TRIPRISM" => values.prism_angle = Some(triangle_angle(half)?),
        _ => (),
    }
    if matches!(input.kind.as_str(), "ELLIPSOID" | "STADIUM" | "PLANE") {
        values.shape_width = Some(2.0 * half[0]);
        values.shape_length = Some(2.0 * half[1]);
        values.shape_height = Some(2.0 * half[2]);
        if input.kind == "STADIUM" {
            values.bevel = Some(half[0].min(half[1]));
        }
        if input.kind == "PLANE" {
            let sign = if input.flipped { 1.0 } else { -1.0 };
            values.shape_datum = Some([center[0], center[1], center[2] - sign * half[2]]);
        }
    }
    finite(&values.half_extents)?;
    finite(&values.bbox_center)?;
    for value in [
        values.shape_outer_radius,
        values.shape_length,
        values.ngon_depth,
        values.curve_depth,
        values.prism_angle,
        values.shape_width,
        values.shape_height,
        values.bevel,
    ]
    .into_iter()
    .flatten()
    {
        finite(&[value])?;
    }
    if let Some(datum) = values.shape_datum {
        finite(&datum)?;
    }
    Ok(values)
}
pub fn resize(input: &ResizeInput) -> Result<Dimensions> {
    let boundary = &input.boundary;
    boundary.validate()?;
    finite(&[input.motion])?;
    if let Some(minimum) = input.minimum {
        finite(&[minimum])?;
    }
    let kind = boundary.kind.as_str();
    let symmetric = input.symmetric && kind != "TEXT";
    let floor = half_floor(kind, boundary.policy);
    let mut minimum = input.minimum.unwrap_or(floor).max(floor);
    let mut values = boundary.half_extents.map(|value| value.max(floor));
    let mut center = boundary.center;
    let initial = extent(kind, values, boundary.axis, boundary.policy)?;
    if kind == "TEXT" {
        let top = (center[2] + initial + input.motion).max(2.0 * boundary.policy.min_half);
        values[2] = top * 0.5;
        center[2] = top * 0.5;
        finite(&values)?;
        finite(&center)?;
        return Ok(Dimensions {
            half_extents: values,
            center,
        });
    }
    if kind == "CAPSULE" && boundary.axis == 2 {
        minimum = minimum.max(values[0].min(values[1]));
    }
    let direction = boundary.radial_direction();
    if !boundary.profile.is_empty() && boundary.axis < 2 {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for point in &boundary.profile {
            let support =
                direction.map_or(point[boundary.axis], |d| point[0] * d[0] + point[1] * d[1]);
            low = low.min(support);
            high = high.max(support);
        }
        let span = high - low;
        if !span.is_finite() || span <= 1e-9 {
            return Err(ModelingError::new(
                "INVALID_PROFILE",
                "collapsed polygon radius",
            ));
        }
        let value =
            (initial + input.motion / (span * if symmetric { 0.5 } else { 1.0 })).max(minimum);
        let delta = value - initial;
        values[0] += delta;
        values[1] += delta;
        let fixed = if symmetric {
            0.5 * (low + high)
        } else if direction.is_some() || boundary.side > 0 {
            low
        } else {
            high
        };
        if let Some(d) = direction {
            center[0] -= d[0] * fixed * delta;
            center[1] -= d[1] * fixed * delta;
        } else {
            center[boundary.axis] -= fixed * delta;
        }
    } else {
        let mut value = (initial + input.motion / if symmetric { 1.0 } else { 2.0 }).max(minimum);
        if kind_for(kind, boundary.axis) == Some("radius") {
            if kind == "CAPSULE" {
                values[2] = values[2].max(initial);
                value = value.min(values[2]);
            }
            for item in &mut values[..if kind == "SPHERE" { 3 } else { 2 }] {
                *item += value - initial;
            }
        } else {
            values[boundary.axis] = value;
        }
        if !symmetric {
            if let Some(d) = direction {
                for axis in 0..3 {
                    center[axis] += d[axis] * (value - initial);
                }
            } else {
                center[boundary.axis] += f64::from(boundary.side) * (value - initial);
            }
        }
    }
    finite(&values)?;
    finite(&center)?;
    Ok(Dimensions {
        half_extents: values,
        center,
    })
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshDimensionsInput {
    pub source_center: Vec3,
    pub source_half: Vec3,
    pub scales: Vec3,
    pub offset: Vec3,
}
impl MeshDimensionsInput {
    fn validate(&self) -> Result<()> {
        for values in [
            self.source_center,
            self.source_half,
            self.scales,
            self.offset,
        ] {
            finite(&values)?;
        }
        if self.scales.iter().any(|value| *value <= 0.0) {
            return Err(ModelingError::new(
                "INVALID_DIMENSIONS",
                "mesh intrinsic scales must be positive",
            ));
        }
        if self.source_half.iter().any(|value| *value < 0.0) {
            return Err(ModelingError::new(
                "INVALID_DIMENSIONS",
                "mesh source extents must be nonnegative",
            ));
        }
        Ok(())
    }
    pub fn dimensions(&self) -> Result<Dimensions> {
        self.validate()?;
        let value = Dimensions {
            half_extents: std::array::from_fn(|axis| self.source_half[axis] * self.scales[axis]),
            center: std::array::from_fn(|axis| {
                self.source_center[axis] * self.scales[axis] + self.offset[axis]
            }),
        };
        finite(&value.half_extents)?;
        finite(&value.center)?;
        Ok(value)
    }
    pub fn native_center(&self) -> Result<Vec3> {
        self.validate()?;
        let value = std::array::from_fn(|axis| {
            self.source_center[axis] + self.offset[axis] / self.scales[axis]
        });
        finite(&value)?;
        Ok(value)
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshDimensionWrites {
    pub mesh_input_scale: Vec3,
    pub mesh_input_offset: Vec3,
}
pub fn resize_mesh(
    input: &MeshDimensionsInput,
    axis: usize,
    side: i32,
    motion: f64,
    symmetric: bool,
    policy: DimensionPolicy,
) -> Result<MeshDimensionWrites> {
    axes(axis, side)?;
    policy.validate()?;
    finite(&[motion])?;
    if input
        .source_half
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "mesh surface has no resizable volume",
        ));
    }
    let initial = input.dimensions()?;
    let target = (initial.half_extents[axis] + motion / if symmetric { 1.0 } else { 2.0 })
        .max(policy.min_half);
    let mut scales = input.scales;
    let mut offset = input.offset;
    scales[axis] = target / input.source_half[axis];
    let center = initial.center[axis]
        + if symmetric {
            0.0
        } else {
            f64::from(side) * (target - initial.half_extents[axis])
        };
    offset[axis] = center - input.source_center[axis] * scales[axis];
    finite(&scales)?;
    finite(&offset)?;
    Ok(MeshDimensionWrites {
        mesh_input_scale: scales,
        mesh_input_offset: offset,
    })
}
