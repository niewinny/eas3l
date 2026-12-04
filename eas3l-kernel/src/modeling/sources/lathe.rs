//! Profile-plane authoring helpers shared by source resolution and edit queries.
use super::*;

pub const ON_AXIS: f64 = 1e-6;
const MAX_BORE_RADII: usize = 65536;

fn validate_bore_radii(radii: &[f64]) -> Result<()> {
    if radii.len() > MAX_BORE_RADII {
        return Err(capacity("Lathe bore query exceeds 65536 radii"));
    }
    finite(radii.iter().copied())
}

fn bore_from(radii: &[f64], radius: impl Fn(f64) -> f64) -> f64 {
    let widest = radii.iter().map(|value| radius(*value)).fold(0.0, f64::max);
    if widest <= ON_AXIS {
        return 0.1;
    }
    let mut bore = 0.35 * widest;
    if radii.len() >= 3 {
        for &value in &radii[1..radii.len() - 1] {
            let value = radius(value);
            if value > ON_AXIS {
                bore = bore.min(0.5 * value);
            }
        }
    }
    bore
}

/// Existing authoring rule: clamp supplied radial distances at zero, choose
/// 35% of the widest, limited to half the narrowest positive interior radius.
/// A path entirely on-axis uses the established isolated-bore value 0.1.
pub fn default_bore(radii: &[f64]) -> Result<f64> {
    validate_bore_radii(radii)?;
    Ok(bore_from(radii, |radius| radius.max(0.0)))
}

/// Semantic writes for opening a Lathe bore. Inputs are signed axis coordinates;
/// only first/last on-axis points move, to one shared nonnegative bore. Interior
/// coordinates inform its size but are never returned as writes or mutated.
pub fn open_bore(radii: &[f64]) -> Result<Vec<(usize, f64)>> {
    validate_bore_radii(radii)?;
    if radii.len() < 2 {
        return Ok(vec![]);
    }
    let bore = bore_from(radii, f64::abs);
    Ok([0, radii.len() - 1]
        .into_iter()
        .filter(|index| radii[*index].abs() <= ON_AXIS)
        .map(|index| (index, bore))
        .collect())
}

pub fn right_half(points: &[Vec2]) -> Result<Vec<Vec2>> {
    finite(points.iter().flatten().copied())?;
    if points.len() > 1_000_000 {
        return Err(capacity("lathe clipping capacity exceeded"));
    }
    let mut out = vec![];
    for i in 0..points.len() {
        let [px, pz] = points[(i + points.len() - 1) % points.len()];
        let [qx, qz] = points[i];
        if qx >= 0.0 {
            if px < 0.0 {
                let t = px / (px - qx);
                out.push([0.0, pz + (qz - pz) * t]);
            }
            out.push([qx, qz]);
        } else if px >= 0.0 {
            let t = px / (px - qx);
            out.push([0.0, pz + (qz - pz) * t]);
        }
    }
    finite(out.iter().flatten().copied())?;
    Ok(out)
}
pub fn ring_offset(major_radius: f64, vertices: &[Vec2]) -> Result<f64> {
    finite(vertices.iter().flatten().copied())?;
    finite([major_radius])?;
    Ok(major_radius
        .max(vertices.iter().map(|v| -v[0]).fold(0.0, f64::max))
        .max(0.0))
}
pub fn place_ring(major_radius: f64, vertices: &mut [Vec2]) -> Result<f64> {
    let offset = ring_offset(major_radius, vertices)?;
    for p in vertices {
        p[0] += offset;
        finite(*p)?;
    }
    Ok(offset)
}
pub fn place_height(height: f64, vertices: &mut [Vec2]) -> Result<()> {
    finite([height])?;
    if height != 0.0 {
        for p in vertices {
            p[1] += height;
            finite(*p)?;
        }
    }
    Ok(())
}
pub fn section_polygon(
    section: &SectionSpec,
    radius: f64,
    side: f64,
    profile: u32,
    smooth: f64,
) -> Result<(Vec<Vec2>, Vec<f64>, Vec<u32>, Vec<f64>)> {
    let mut poly = section::section_polygon(section, radius, side, profile, smooth)?;
    if section.kind == SectionKind::Polygon {
        let turn = std::f64::consts::PI / f64::from(section.sides.max(3));
        let (s, co) = (turn.sin(), turn.cos());
        for v in &mut poly.0 {
            *v = [v[0] * co - v[1] * s, v[0] * s + v[1] * co];
        }
    }
    Ok(poly)
}
pub fn section_extent(source: LatheSource, section: &SectionSpec) -> Result<Option<[f64; 4]>> {
    let mut points = section_polygon(section, 1.0, 0.0, 0, 0.0)?.0;
    if source == LatheSource::Ball {
        points = right_half(&points)?;
    }
    if points.len() < 3 {
        return Ok(None);
    }
    Ok(Some([
        points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
        points
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max),
        points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        points
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max),
    ]))
}
pub fn section_profile(
    source: LatheSource,
    section: &SectionSpec,
    radius: f64,
    major_radius: f64,
    side: f64,
    profile: u32,
    smooth: f64,
) -> Result<Option<(Vec<Vec2>, Vec<f64>, Vec<u32>, Vec<f64>)>> {
    if source == LatheSource::Points {
        return Ok(None);
    }
    finite([major_radius])?;
    let mut poly = section_polygon(section, radius, side, profile, smooth)?;
    if poly.0.len() < 3 {
        return Ok(None);
    }
    if source == LatheSource::Ring {
        place_ring(major_radius, &mut poly.0)?;
    }
    Ok(Some(poly))
}
pub fn key_loop(
    source: LatheSource,
    vertices: &[Vec2],
    radii: &[f64],
    profiles: &[u32],
) -> Result<Vec<Vec2>> {
    let out = ngon::rounded_outline(vertices, radii, profiles, std::f64::consts::PI / 12.0)?;
    if source == LatheSource::Ball {
        right_half(&out)
    } else {
        Ok(out)
    }
}
