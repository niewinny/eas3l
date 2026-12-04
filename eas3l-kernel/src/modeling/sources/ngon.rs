//! Ngon authoring/display geometry. Rounded proxy outlines intentionally
//! retain the existing Round/Chamfer sampling contract, separate from field rows.
use super::math::area;
use super::*;
const MAX_POINTS: usize = 65536;

fn validate_vertices(points: &[Vec2]) -> Result<()> {
    if points.len() > MAX_POINTS {
        return Err(capacity("polygon point capacity exceeded"));
    }
    finite(points.iter().flatten().copied())
}

fn validate_indices(count: usize, indices: Option<&[usize]>) -> Result<()> {
    if let Some(indices) = indices {
        if indices.len() > MAX_POINTS {
            return Err(capacity("polygon index capacity exceeded"));
        }
        if indices.iter().any(|index| *index >= count) {
            return Err(invalid("polygon vertex index out of range"));
        }
    }
    Ok(())
}

fn indexed<T>(
    count: usize,
    indices: Option<&[usize]>,
    visit: impl FnMut(usize) -> Result<T>,
) -> Result<Vec<T>> {
    match indices {
        Some(indices) => indices.iter().copied().map(visit).collect(),
        None => (0..count).map(visit).collect(),
    }
}

/// Signed legacy count convenience without narrowing a hostile large count.
/// The existing unsigned Rust constructor remains available unchanged.
pub fn regular_polygon_signed(sides: i64, radius: f64) -> Result<Vec<Vec2>> {
    if sides > MAX_POINTS as i64 {
        return Err(capacity("polygon point capacity exceeded"));
    }
    regular_polygon(sides.max(3) as usize, radius)
}

pub fn regular_polygon(sides: usize, radius: f64) -> Result<Vec<Vec2>> {
    finite([radius])?;
    let n = sides.max(3);
    if n > MAX_POINTS {
        return Err(capacity("polygon point capacity exceeded"));
    }
    let offset = -std::f64::consts::PI / n as f64;
    Ok((0..n)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64 + offset;
            [radius.max(0.0) * a.cos(), radius.max(0.0) * a.sin()]
        })
        .collect())
}

pub fn signed_area(points: &[Vec2]) -> Result<f64> {
    validate_vertices(points)?;
    let result = area(points);
    finite([result])?;
    Ok(result)
}

// Callers validate the complete collection once. The rounded-outline loop must
// not rescan all N coordinates for each of its N corners.
fn legs(p: &[Vec2], i: usize) -> Result<(Vec2, Vec2, Vec2)> {
    if p.is_empty() || i >= p.len() {
        return Err(invalid("polygon vertex index out of range"));
    }
    let b = p[i];
    let a = p[(i + p.len() - 1) % p.len()];
    let c = p[(i + 1) % p.len()];
    let incoming = [b[0] - a[0], b[1] - a[1]];
    let outgoing = [c[0] - b[0], c[1] - b[1]];
    finite(incoming.into_iter().chain(outgoing))?;
    Ok((b, incoming, outgoing))
}
pub fn outward_normal(points: &[Vec2], i: usize, orientation: Option<f64>) -> Result<Vec2> {
    validate_vertices(points)?;
    let orient = resolve_orientation(points, orientation)?;
    outward_normal_validated(points, i, orient)
}

/// Exterior normals aligned with an optional ordered index selection. The
/// polygon and indices are validated once; inferred orientation is shared.
pub fn outward_normals(
    points: &[Vec2],
    indices: Option<&[usize]>,
    orientation: Option<f64>,
) -> Result<Vec<Vec2>> {
    validate_vertices(points)?;
    validate_indices(points.len(), indices)?;
    if let Some(orientation) = orientation {
        finite([orientation])?;
    }
    if points.is_empty() || indices.is_some_and(<[usize]>::is_empty) {
        return Ok(vec![]);
    }
    let orient = resolve_orientation(points, orientation)?;
    indexed(points.len(), indices, |index| {
        outward_normal_validated(points, index, orient)
    })
}

fn resolve_orientation(points: &[Vec2], orientation: Option<f64>) -> Result<f64> {
    let orient = if let Some(orientation) = orientation {
        orientation
    } else {
        let signed = area(points);
        finite([signed])?;
        if signed >= 0.0 {
            1.0
        } else {
            -1.0
        }
    };
    finite([orient])?;
    Ok(orient)
}

fn outward_normal_validated(points: &[Vec2], i: usize, orient: f64) -> Result<Vec2> {
    let (_, mut a, mut b) = legs(points, i)?;
    let il = (a[0] * a[0] + a[1] * a[1]).sqrt();
    let ol = (b[0] * b[0] + b[1] * b[1]).sqrt();
    finite([il, ol])?;
    a = a.map(|v| v / if il == 0.0 { 1.0 } else { il });
    b = b.map(|v| v / if ol == 0.0 { 1.0 } else { ol });
    let mut x = a[0] - b[0];
    let mut y = a[1] - b[1];
    let mut l = (x * x + y * y).sqrt();
    if l < 1e-6 {
        x = a[1] * orient;
        y = -a[0] * orient;
        l = (x * x + y * y).sqrt();
        if l == 0.0 {
            l = 1.0
        }
    } else if (a[0] * b[1] - a[1] * b[0]) * orient < 0.0 {
        x = -x;
        y = -y
    }
    finite([l])?;
    let result = [x / l, y / l];
    finite(result)?;
    Ok(result)
}
pub fn max_rounding(points: &[Vec2], i: usize) -> Result<f64> {
    validate_vertices(points)?;
    max_rounding_validated(points, i)
}

/// Complete corner limits in point order, with one collection validation.
/// Returning the whole batch avoids transmitting the same polygon per corner.
/// `indices` selects corners, retaining their order and duplicates; None
/// requests all corners and an empty selection requests no corner work.
pub fn max_roundings_at(points: &[Vec2], indices: Option<&[usize]>) -> Result<Vec<f64>> {
    validate_vertices(points)?;
    validate_indices(points.len(), indices)?;
    indexed(points.len(), indices, |index| {
        max_rounding_validated(points, index)
    })
}

fn max_rounding_validated(points: &[Vec2], i: usize) -> Result<f64> {
    let (_, a, b) = legs(points, i)?;
    let ai = a[0].hypot(a[1]);
    let bi = b[0].hypot(b[1]);
    if ai < 1e-9 || bi < 1e-9 {
        return Ok(0.0);
    }
    let projection = a[0] * b[0] + a[1] * b[1];
    let scale = ai * bi;
    finite([projection, scale])?;
    let dot = (projection / scale).clamp(-1.0, 1.0);
    let tan = (0.5 * dot.acos()).tan();
    let result = 0.5 * ai.min(bi) / tan.max(1e-9);
    finite([result])?;
    Ok(result)
}
pub fn rounded_outline(
    points: &[Vec2],
    radii: &[f64],
    profiles: &[u32],
    segment_angle: f64,
) -> Result<Vec<Vec2>> {
    validate_vertices(points)?;
    if radii.len() > MAX_POINTS || profiles.len() > MAX_POINTS {
        return Err(capacity("polygon corner data capacity exceeded"));
    }
    finite(radii.iter().copied())?;
    finite([segment_angle])?;
    if points.len() < 3 {
        return Ok(points.to_vec());
    }
    let mut out = vec![];
    for i in 0..points.len() {
        let (p, a, b) = legs(points, i)?;
        let r = radii.get(i).copied().unwrap_or(0.0);
        let il = a[0].hypot(a[1]);
        let ol = b[0].hypot(b[1]);
        if il < 1e-9 || ol < 1e-9 || r <= 1e-9 {
            out.push(p);
            continue;
        }
        let a = a.map(|v| v / il);
        let b = b.map(|v| v / ol);
        let cross = a[0] * b[1] - a[1] * b[0];
        let turn = cross.abs().atan2(a[0] * b[0] + a[1] * b[1]);
        if turn < 1e-6 || turn > std::f64::consts::PI - 1e-6 {
            out.push(p);
            continue;
        }
        let mut t = r * (turn * 0.5).tan();
        let max_t = 0.5 * il.min(ol);
        let mut radius = r;
        if t > max_t {
            t = max_t;
            radius = t / (turn * 0.5).tan()
        }
        let start = [p[0] - a[0] * t, p[1] - a[1] * t];
        let end = [p[0] + b[0] * t, p[1] + b[1] * t];
        finite(start.into_iter().chain(end))?;
        if profiles.get(i) == Some(&1) {
            out.extend([start, end]);
            continue;
        }
        let side = if cross >= 0.0 { 1.0 } else { -1.0 };
        let center = [
            start[0] - a[1] * side * radius,
            start[1] + a[0] * side * radius,
        ];
        finite(center)?;
        let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
        let a1 = (end[1] - center[1]).atan2(end[0] - center[0]);
        let mut delta = a1 - a0;
        while delta > std::f64::consts::PI {
            delta -= std::f64::consts::TAU
        }
        while delta < -std::f64::consts::PI {
            delta += std::f64::consts::TAU
        }
        let count = (delta.abs() / segment_angle.max(0.001)).ceil().max(2.0) as usize;
        if out.len().saturating_add(count + 1) > 1_000_000 {
            return Err(capacity("polygon display output capacity exceeded"));
        }
        for j in 0..=count {
            let a = a0 + delta * (j as f64 / count as f64);
            out.push([center[0] + radius * a.cos(), center[1] + radius * a.sin()])
        }
    }
    finite(out.iter().flatten().copied())?;
    let mut dedup = vec![];
    for p in out {
        if dedup
            .last()
            .is_none_or(|q: &Vec2| (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-7)
        {
            dedup.push(p)
        }
    }
    if dedup.len() > 1 {
        let a = dedup[0];
        let b = *dedup.last().expect("outline");
        if (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-7 {
            dedup.pop();
        }
    }
    Ok(dedup)
}

pub fn prism_side_outline(
    points: &[Vec2],
    radii: &[f64],
    profiles: &[u32],
    cap_rounding: f64,
) -> Result<Vec<Vec2>> {
    finite([cap_rounding])?;
    // Cap rounding does not become a full-height side radius. The common
    // helper owns complete-input validation when any side corner is rounded.
    if radii.iter().any(|radius| *radius > 1e-9) {
        rounded_outline(points, radii, profiles, std::f64::consts::PI / 12.0)
    } else {
        validate_vertices(points)?;
        if radii.len() > MAX_POINTS || profiles.len() > MAX_POINTS {
            return Err(capacity("polygon corner data capacity exceeded"));
        }
        finite(radii.iter().copied())?;
        Ok(points.to_vec())
    }
}
