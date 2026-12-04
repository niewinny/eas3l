//! Portable shape-fill, drawn-body and cage seed recipes. Client edit floors
//! are explicit policy; picking a plane and interpreting a pointer stay client
//! concerns. None of these operations compiles or evaluates a field.
use super::{
    dimensions::{DimensionPolicy, Dimensions},
    ModelingError, Result,
};
use serde::{Deserialize, Serialize};
mod callbacks;
pub use callbacks::{
    capsule_bump, infill_defaults, ngon_defaults, ngon_from_section, square_points, InfillSeed,
    InfillSeedPolicy, NgonDefaults, NgonSeedPolicy, SectionNgonSeed,
};
pub type Vec3 = [f64; 3];
pub type Maps = [[f64; 2]; 3];
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SeedPolicy {
    pub dimensions: DimensionPolicy,
    pub collapsed_span: f64,
    pub cage_floor: f64,
    pub triangle_angles: [f64; 2],
}
impl Default for SeedPolicy {
    fn default() -> Self {
        Self {
            dimensions: DimensionPolicy::default(),
            collapsed_span: 0.0,
            cage_floor: f64::from(f32::MIN_POSITIVE),
            triangle_angles: [0.0, 180.0],
        }
    }
}
fn finite(values: impl IntoIterator<Item = f64>) -> Result<()> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_SEED",
            "seed inputs and results must be finite",
        ))
    }
}
impl SeedPolicy {
    fn validate(self) -> Result<()> {
        self.dimensions.validate()?;
        finite([
            self.collapsed_span,
            self.cage_floor,
            self.triangle_angles[0],
            self.triangle_angles[1],
        ])?;
        if self.collapsed_span < 0.0
            || self.cage_floor <= 0.0
            || self.triangle_angles[0] < 0.0
            || self.triangle_angles[1] > 180.0
            || self.triangle_angles[0] > self.triangle_angles[1]
        {
            return Err(ModelingError::new(
                "INVALID_SEED_POLICY",
                "invalid seed tolerances or angle interval",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum SeedRequest {
    SquarePoints {
        half: [f64; 2],
    },
    InfillDefaults {
        half: Vec3,
        include_wall: bool,
        policy: InfillSeedPolicy,
    },
    NgonDefaults {
        half: Vec3,
        policy: NgonSeedPolicy,
    },
    CapsuleBump {
        half: Vec3,
    },
    AxisMap {
        from: [f64; 2],
        to: [f64; 2],
        #[serde(default)]
        policy: SeedPolicy,
    },
    BoxMap {
        source: Dimensions,
        destination: Dimensions,
        axes: [bool; 3],
        #[serde(default)]
        policy: SeedPolicy,
    },
    RectPoints {
        center: Vec3,
        half: Vec3,
        #[serde(default)]
        policy: SeedPolicy,
    },
    RegularPoints {
        center: Vec3,
        half: Vec3,
        sides: usize,
        #[serde(default)]
        edge_centered: bool,
        #[serde(default)]
        policy: SeedPolicy,
    },
    EllipsePoints {
        center: Vec3,
        half: Vec3,
        #[serde(default)]
        policy: SeedPolicy,
    },
    TorusRadii {
        half: Vec3,
        #[serde(default)]
        policy: SeedPolicy,
    },
    TriangleAngle {
        half: Vec3,
        #[serde(default)]
        policy: SeedPolicy,
    },
    StraightPath {
        center: Vec3,
        half: Vec3,
        round_ends: bool,
        #[serde(default)]
        policy: SeedPolicy,
    },
    LatheMap {
        source: Dimensions,
        destination: Dimensions,
        #[serde(default)]
        policy: SeedPolicy,
    },
    RectBounds {
        corner: [f64; 2],
        symmetry: [bool; 2],
    },
    CapExtension {
        rounding: f64,
        height: f64,
    },
    BoxBody {
        corner: [f64; 2],
        symmetry: [bool; 2],
        height: f64,
        offset: f64,
        is_add: bool,
        #[serde(default)]
        symmetric: bool,
        #[serde(default)]
        extension: f64,
        #[serde(default)]
        policy: SeedPolicy,
    },
    CylinderBody {
        radius: f64,
        height: f64,
        offset: f64,
        is_add: bool,
        #[serde(default)]
        symmetric: bool,
        #[serde(default)]
        extension: f64,
        #[serde(default)]
        policy: SeedPolicy,
    },
    ClampRound {
        value: f64,
        half: Vec3,
        channel: RoundingChannel,
    },
    LatticeRest {
        center: Vec3,
        size: Vec3,
        resolution: [usize; 3],
        indices: Vec<[usize; 3]>,
    },
    LatticeFit {
        points: Vec<Vec3>,
        #[serde(default)]
        policy: SeedPolicy,
    },
}
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RoundingChannel {
    Blend,
    Bevel,
    Rounding,
}
#[derive(Clone, Debug, Serialize)]
pub struct PathSeed {
    pub start: Vec3,
    pub end: Vec3,
    pub radius: f64,
}
#[derive(Clone, Debug, Serialize)]
pub struct CageSeed {
    pub center: Vec3,
    pub size: Vec3,
}
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum SeedReply {
    Infill(InfillSeed),
    NgonDefaults(NgonDefaults),
    OptionalVector(Option<Vec3>),
    Number(f64),
    Vector(Vec<f64>),
    Points(Vec<Vec3>),
    Outline(Vec<[f64; 2]>),
    Maps(Maps),
    Dimensions(Dimensions),
    Path(PathSeed),
    Cage(CageSeed),
}
impl SeedReply {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Infill(value) => finite(value.cell_size.into_iter().chain(value.wall)),
            Self::NgonDefaults(value) => {
                finite(value.points.iter().flatten().copied().chain([value.depth]))
            }
            Self::OptionalVector(value) => finite(value.iter().flatten().copied()),
            Self::Number(v) => finite([*v]),
            Self::Vector(v) => finite(v.iter().copied()),
            Self::Points(points) => finite(points.iter().flatten().copied()),
            Self::Outline(points) => finite(points.iter().flatten().copied()),
            Self::Maps(maps) => finite(maps.iter().flatten().copied()),
            Self::Dimensions(value) => finite(value.half_extents.into_iter().chain(value.center)),
            Self::Path(value) => finite(
                value
                    .start
                    .into_iter()
                    .chain(value.end)
                    .chain([value.radius]),
            ),
            Self::Cage(value) => finite(value.center.into_iter().chain(value.size)),
        }
    }
}
pub fn axis_map(from: [f64; 2], to: [f64; 2], policy: SeedPolicy) -> Result<[f64; 2]> {
    policy.validate()?;
    finite(from)?;
    finite(to)?;
    let span = from[1] - from[0];
    let result = if span <= policy.collapsed_span {
        [1.0, 0.5 * (to[0] + to[1]) - 0.5 * (from[0] + from[1])]
    } else {
        let scale = (to[1] - to[0]) / span;
        [scale, to[0] - from[0] * scale]
    };
    finite(result)?;
    Ok(result)
}
fn rect(corner: [f64; 2], symmetry: [bool; 2]) -> Result<[f64; 4]> {
    finite(corner)?;
    Ok([
        if symmetry[1] { -corner[0] } else { 0.0 },
        corner[0],
        if symmetry[0] { -corner[1] } else { 0.0 },
        corner[1],
    ])
}
fn span(
    base: f64,
    height: f64,
    lift: f64,
    symmetric: bool,
    extension: f64,
    policy: SeedPolicy,
) -> Result<[f64; 2]> {
    finite([base, height, lift, extension])?;
    policy.validate()?;
    let mut low = if symmetric { base - height } else { base };
    let mut high = base + height + if height >= 0.0 { lift } else { -lift };
    if (high - low).abs() < 2.0 * policy.dimensions.min_half {
        high = low + 2.0 * policy.dimensions.min_half;
    }
    if extension > 0.0 {
        low += if high > low { -extension } else { extension };
    }
    finite([low, high])?;
    Ok([low, high])
}
pub fn prepare(request: SeedRequest) -> Result<SeedReply> {
    let result = match request {
        SeedRequest::SquarePoints { half } => SeedReply::Outline(square_points(half)?),
        SeedRequest::InfillDefaults {
            half,
            include_wall,
            policy,
        } => SeedReply::Infill(infill_defaults(half, include_wall, policy)?),
        SeedRequest::NgonDefaults { half, policy } => {
            SeedReply::NgonDefaults(ngon_defaults(half, policy)?)
        }
        SeedRequest::CapsuleBump { half } => SeedReply::OptionalVector(capsule_bump(half)?),
        SeedRequest::AxisMap { from, to, policy } => {
            SeedReply::Vector(axis_map(from, to, policy)?.to_vec())
        }
        SeedRequest::BoxMap {
            source,
            destination,
            axes,
            policy,
        } => {
            finite(
                source
                    .half_extents
                    .into_iter()
                    .chain(source.center)
                    .chain(destination.half_extents)
                    .chain(destination.center),
            )?;
            policy.validate()?;
            let mut maps = [[1.0, 0.0]; 3];
            for i in 0..3 {
                if axes[i] {
                    maps[i] = axis_map(
                        [
                            source.center[i] - source.half_extents[i],
                            source.center[i] + source.half_extents[i],
                        ],
                        [
                            destination.center[i] - destination.half_extents[i],
                            destination.center[i] + destination.half_extents[i],
                        ],
                        policy,
                    )?;
                }
            }
            SeedReply::Maps(maps)
        }
        SeedRequest::RectPoints {
            center,
            half,
            policy,
        } => {
            policy.validate()?;
            finite(center)?;
            finite(half)?;
            let x = half[0].max(policy.dimensions.min_half);
            let y = half[1].max(policy.dimensions.min_half);
            SeedReply::Outline(callbacks::rectangle_points(center, [x, y])?)
        }
        SeedRequest::EllipsePoints {
            center,
            half,
            policy,
        } => {
            policy.validate()?;
            finite(center)?;
            finite(half)?;
            let x = half[0].max(policy.dimensions.min_half);
            let y = half[1].max(policy.dimensions.min_half);
            SeedReply::Outline(vec![
                [center[0] + x, center[1]],
                [center[0], center[1] + y],
                [center[0] - x, center[1]],
                [center[0], center[1] - y],
            ])
        }
        SeedRequest::RegularPoints {
            center,
            half,
            sides,
            edge_centered,
            policy,
        } => {
            policy.validate()?;
            finite(center)?;
            finite(half)?;
            if !(3..=65536).contains(&sides) {
                return Err(ModelingError::new(
                    "CAPACITY",
                    "polygon seed needs3..65536 sides",
                ));
            }
            let radius = half[0].min(half[1]).max(policy.dimensions.min_half);
            let offset = if edge_centered {
                -std::f64::consts::PI / sides as f64
            } else {
                0.0
            };
            SeedReply::Outline(
                (0..sides)
                    .map(|k| {
                        let a = std::f64::consts::TAU * k as f64 / sides as f64 + offset;
                        [center[0] + radius * a.cos(), center[1] + radius * a.sin()]
                    })
                    .collect(),
            )
        }
        SeedRequest::TorusRadii { half, policy } => {
            policy.validate()?;
            finite(half)?;
            let floor = policy.dimensions.min_half;
            let outer = half[0].min(half[2]).max(2.0 * floor);
            let minor = half[1].min(0.5 * outer).max(floor);
            SeedReply::Vector(vec![(outer - minor).max(floor), minor])
        }
        SeedRequest::TriangleAngle { half, policy } => {
            policy.validate()?;
            finite(half)?;
            let angle = super::dimensions::triangle_angle([
                half[0].max(policy.dimensions.min_half),
                half[1],
                half[2],
            ])?;
            SeedReply::Number(angle.clamp(policy.triangle_angles[0], policy.triangle_angles[1]))
        }
        SeedRequest::StraightPath {
            center,
            half,
            round_ends,
            policy,
        } => {
            policy.validate()?;
            finite(center)?;
            finite(half)?;
            let floor = policy.dimensions.min_half;
            let [x, y, z] = half.map(|v| v.max(floor));
            let radius = x
                .min(y)
                .min(if round_ends { 0.5 * z } else { f64::INFINITY })
                .max(floor);
            let reach = if round_ends { z - radius } else { z };
            SeedReply::Path(PathSeed {
                start: [center[0], center[1], center[2] - reach],
                end: [center[0], center[1], center[2] + reach],
                radius,
            })
        }
        SeedRequest::LatheMap {
            source,
            destination,
            policy,
        } => {
            policy.validate()?;
            finite(
                source
                    .half_extents
                    .into_iter()
                    .chain(source.center)
                    .chain(destination.half_extents)
                    .chain(destination.center),
            )?;
            let from = source.half_extents[0]
                .min(source.half_extents[1])
                .max(policy.collapsed_span);
            if from <= 0.0 {
                return Err(ModelingError::new(
                    "INVALID_SEED",
                    "lathe source has no radial span",
                ));
            }
            let to = destination.half_extents[0]
                .min(destination.half_extents[1])
                .max(policy.dimensions.min_half);
            let height = axis_map(
                [
                    source.center[2] - source.half_extents[2],
                    source.center[2] + source.half_extents[2],
                ],
                [
                    destination.center[2] - destination.half_extents[2],
                    destination.center[2] + destination.half_extents[2],
                ],
                policy,
            )?;
            SeedReply::Maps([[to / from, 0.0], [1.0, 0.0], height])
        }
        SeedRequest::RectBounds { corner, symmetry } => {
            SeedReply::Vector(rect(corner, symmetry)?.to_vec())
        }
        SeedRequest::CapExtension { rounding, height } => {
            finite([rounding, height])?;
            SeedReply::Number(rounding.max(0.0).min(height.max(0.0)))
        }
        SeedRequest::BoxBody {
            corner,
            symmetry,
            height,
            offset,
            is_add,
            symmetric,
            extension,
            policy,
        } => {
            policy.validate()?;
            finite([offset])?;
            let [x0, x1, y0, y1] = rect(corner, symmetry)?;
            let lift = if is_add { 0.0 } else { offset.max(0.0) };
            let [z0, z1] = span(lift, height, lift, symmetric, extension, policy)?;
            SeedReply::Dimensions(Dimensions {
                half_extents: [
                    ((x1 - x0).abs() * 0.5).max(policy.dimensions.min_half),
                    ((y1 - y0).abs() * 0.5).max(policy.dimensions.min_half),
                    ((z1 - z0).abs() * 0.5).max(policy.dimensions.min_half),
                ],
                center: [(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5],
            })
        }
        SeedRequest::CylinderBody {
            radius,
            height,
            offset,
            is_add,
            symmetric,
            extension,
            policy,
        } => {
            policy.validate()?;
            finite([radius, offset])?;
            let lift = if is_add { 0.0 } else { offset.max(0.0) };
            let [z0, z1] = span(lift, height, lift, symmetric, extension, policy)?;
            let radius = radius.abs().max(policy.dimensions.min_half);
            SeedReply::Dimensions(Dimensions {
                half_extents: [
                    radius,
                    radius,
                    ((z1 - z0).abs() * 0.5).max(policy.dimensions.min_half),
                ],
                center: [0.0, 0.0, (z0 + z1) * 0.5],
            })
        }
        SeedRequest::ClampRound {
            value,
            half,
            channel,
        } => {
            finite([value])?;
            finite(half)?;
            let value = value.max(0.0);
            SeedReply::Number(match channel {
                RoundingChannel::Blend => value,
                RoundingChannel::Bevel => value.min(half[0].min(half[1])),
                RoundingChannel::Rounding => value.min(2.0 * half[2]),
            })
        }
        SeedRequest::LatticeRest {
            center,
            size,
            resolution,
            indices,
        } => {
            finite(center)?;
            finite(size)?;
            if resolution.iter().any(|v| !(2..=8).contains(v))
                || indices.len() > 512
                || size.iter().any(|v| *v <= 0.0)
            {
                return Err(ModelingError::new(
                    "INVALID_CAGE",
                    "lattice needs positive size and2..8 controls per axis",
                ));
            }
            let mut points = Vec::with_capacity(indices.len());
            for index in indices {
                if (0..3).any(|i| index[i] >= resolution[i]) {
                    return Err(ModelingError::new(
                        "INVALID_INDEX",
                        "lattice control index is outside the grid",
                    ));
                }
                points.push(std::array::from_fn(|i| {
                    center[i] + (index[i] as f64 / (resolution[i] - 1) as f64 - 0.5) * size[i]
                }));
            }
            SeedReply::Points(points)
        }
        SeedRequest::LatticeFit { points, policy } => {
            policy.validate()?;
            if points.len() > 65536 {
                return Err(ModelingError::new(
                    "CAPACITY",
                    "cage fit exceeds65536 bounds points",
                ));
            }
            let bounds = super::conversion::surface_bounds(&points, 0.0)?;
            SeedReply::Cage(CageSeed {
                center: std::array::from_fn(|i| (bounds.minimum[i] + bounds.maximum[i]) * 0.5),
                size: bounds.extent().map(|v| v.max(policy.cage_floor)),
            })
        }
    };
    result.validate()?;
    Ok(result)
}
