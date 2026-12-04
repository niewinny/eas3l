//! Portable geometry requested by primitive-type callbacks. Client defaults
//! carry their model units explicitly; returned packets are published atomically.
use super::{finite, Result, Vec3};
use crate::modeling::{sources, ModelingError};
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InfillSeedPolicy {
    pub minimum_cell: f64,
    pub cell_fraction: f64,
    pub wall_fraction: f64,
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgonSeedPolicy {
    pub minimum_half: f64,
    pub depth_threshold: f64,
    pub default_depth: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct InfillSeed {
    pub cell_size: Vec3,
    pub wall: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct NgonDefaults {
    pub points: Vec<[f64; 2]>,
    pub depth: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SectionNgonSeed {
    pub points: Vec<[f64; 2]>,
    pub radii: Vec<f64>,
    pub profiles: Vec<u32>,
    pub smooths: Vec<f64>,
    pub place: Vec3,
    /// None means place-only publication: no valid polygon was constructed.
    pub depth: Option<f64>,
}

fn nonnegative(values: impl IntoIterator<Item = f64>) -> Result<()> {
    for value in values {
        finite([value])?;
        if value < 0.0 {
            return Err(ModelingError::new(
                "INVALID_SEED_POLICY",
                "seed defaults must be nonnegative",
            ));
        }
    }
    Ok(())
}

/// Signed raw half widths preserve the public square seed's authored points.
/// Clamping, when desired, is applied by the requesting seed policy.
pub fn square_points(half: [f64; 2]) -> Result<Vec<[f64; 2]>> {
    rectangle_points([0.0; 3], half)
}

pub(super) fn rectangle_points(center: Vec3, half: [f64; 2]) -> Result<Vec<[f64; 2]>> {
    finite(center)?;
    finite(half)?;
    let [x, y] = half;
    let result = vec![
        [center[0] - x, center[1] - y],
        [center[0] + x, center[1] - y],
        [center[0] + x, center[1] + y],
        [center[0] - x, center[1] + y],
    ];
    finite(result.iter().flatten().copied())?;
    Ok(result)
}

pub fn infill_defaults(
    half: Vec3,
    include_wall: bool,
    policy: InfillSeedPolicy,
) -> Result<InfillSeed> {
    finite(half)?;
    nonnegative([
        policy.minimum_cell,
        policy.cell_fraction,
        policy.wall_fraction,
    ])?;
    let cell = policy
        .minimum_cell
        .max(half[0].min(half[1]).min(half[2]) * policy.cell_fraction);
    let wall = if include_wall {
        Some(cell * policy.wall_fraction)
    } else {
        None
    };
    finite([cell].into_iter().chain(wall))?;
    Ok(InfillSeed {
        cell_size: [cell; 3],
        wall,
    })
}

pub fn ngon_defaults(half: Vec3, policy: NgonSeedPolicy) -> Result<NgonDefaults> {
    finite(half)?;
    nonnegative([
        policy.minimum_half,
        policy.depth_threshold,
        policy.default_depth,
    ])?;
    let points = square_points([
        half[0].max(policy.minimum_half),
        half[1].max(policy.minimum_half),
    ])?;
    let depth = if half[2] > policy.depth_threshold {
        half[2]
    } else {
        policy.default_depth
    };
    Ok(NgonDefaults { points, depth })
}

/// Preserve the type callback's pill rule, distinct from measuring or fitting
/// a Capsule: a collapsed cylindrical section is seeded at exactly 2 * radius.
pub fn capsule_bump(half: Vec3) -> Result<Option<Vec3>> {
    finite(half)?;
    let radius = half[0].min(half[1]);
    let result = (half[2] <= radius).then(|| [half[0], half[1], radius * 2.0]);
    if let Some(result) = result {
        finite(result)?;
    }
    Ok(result)
}

/// One shared section builder produces every joint/corner attribute, then
/// translates the complete polygon into the Ngon's object-origin frame.
#[allow(clippy::too_many_arguments)]
pub fn ngon_from_section(
    section: &sources::SectionSpec,
    half: Vec3,
    center: Vec3,
    side: f64,
    profile: u32,
    smooth: f64,
    minimum_half: f64,
) -> Result<SectionNgonSeed> {
    finite(half.into_iter().chain(center).chain([side, smooth]))?;
    nonnegative([minimum_half])?;
    let plain = sources::section::plain_section(section)?;
    // Bound complete input work before the sector builder allocates it.
    // Normalization is shared, and the Raw descriptor avoids normalizing
    // sampled/named controls a second time with a different family policy.
    let work = plain
        .line
        .len()
        .saturating_add(2)
        .max(4)
        .saturating_mul(plain.sides as usize)
        .saturating_mul(2);
    if work > 65536 {
        return Err(ModelingError::new(
            "CAPACITY",
            "Section-to-Ngon seed exceeds 65536 sector work points",
        ));
    }
    let resolved = sources::SectionSpec {
        kind: sources::SectionKind::Raw,
        line: plain.line,
        sides: plain.sides,
        inner: plain.inner,
        mirror: plain.mirror,
        joints: plain.joints,
        ..Default::default()
    };
    let radius = half[0].min(half[1]).max(minimum_half);
    let (mut points, radii, profiles, smooths) =
        sources::section::section_polygon(&resolved, radius, side, profile, smooth)?;
    let place = [0.0, 0.0, center[2]];
    if points.len() < 3 {
        return Ok(SectionNgonSeed {
            points: vec![],
            radii: vec![],
            profiles: vec![],
            smooths: vec![],
            place,
            depth: None,
        });
    }
    if points.len() > 65536
        || radii.len() != points.len()
        || profiles.len() != points.len()
        || smooths.len() != points.len()
    {
        return Err(ModelingError::new(
            "CAPACITY",
            "Section-to-Ngon seed needs complete aligned corner data within 65536 points",
        ));
    }
    for point in &mut points {
        point[0] += center[0];
        point[1] += center[1];
    }
    let result = SectionNgonSeed {
        points,
        radii,
        profiles,
        smooths,
        place,
        depth: Some(half[2].max(minimum_half)),
    };
    result.validate()?;
    Ok(result)
}

impl SectionNgonSeed {
    pub(super) fn validate(&self) -> Result<()> {
        finite(
            self.points
                .iter()
                .flatten()
                .copied()
                .chain(self.radii.iter().copied())
                .chain(self.smooths.iter().copied())
                .chain(self.place)
                .chain(self.depth),
        )
    }
}
