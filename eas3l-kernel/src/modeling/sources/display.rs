//! Native editor/display buffers made from the same built source.
use super::math::*;
use super::*;
pub type DisplayMesh = (Vec<Vec3>, Vec<Vec<usize>>);
fn budget(vertices: usize) -> Result<()> {
    if vertices > 1_000_000 {
        Err(capacity("source display vertex capacity exceeded"))
    } else {
        Ok(())
    }
}
pub fn outline_mesh(path: &BuiltPath, depth: f64, steps: usize) -> Result<DisplayMesh> {
    finite([depth])?;
    let mut poly = path.sample_outline(steps)?;
    let n = poly.len();
    if n < 3 {
        return Ok((vec![], vec![]));
    }
    budget(n.saturating_mul(2))?;
    if area(&poly) < 0.0 {
        poly.reverse()
    }
    let mut verts = poly.iter().map(|p| [p[0], p[1], 0.0]).collect::<Vec<_>>();
    verts.extend(poly.iter().map(|p| [p[0], p[1], depth.max(0.0)]));
    let mut faces = vec![(0..n).rev().collect(), (n..2 * n).collect()];
    for i in 0..n {
        let j = (i + 1) % n;
        faces.push(vec![i, j, n + j, n + i])
    }
    Ok((verts, faces))
}
pub fn revolve_mesh(points: &[Vec2], angle: f64, around: usize) -> Result<DisplayMesh> {
    finite(points.iter().flatten().copied())?;
    finite([angle])?;
    if points.len() < 3 || angle < 1e-3 {
        return Ok((vec![], vec![]));
    }
    // The field's full-revolution threshold is intentionally below TAU.
    let full = angle >= 62_831.0 / 10_000.0;
    let sweep = if full { std::f64::consts::TAU } else { angle };
    let steps = ((around.max(3) as f64 * sweep / std::f64::consts::TAU).ceil() as usize)
        .max(if full { 3 } else { 1 });
    let columns = steps + usize::from(!full);
    budget(points.len().saturating_mul(columns))?;
    let flip = area(points) < 0.0;
    let mut verts = vec![];
    let mut indices = vec![];
    for p in points {
        let x = p[0].max(0.0);
        if x <= 1e-6 {
            indices.push(vec![verts.len(); columns]);
            verts.push([0.0, 0.0, p[1]]);
        } else {
            let mut row = vec![];
            for c in 0..columns {
                let phi = sweep * c as f64 / steps as f64;
                row.push(verts.len());
                verts.push([x * phi.cos(), x * phi.sin(), p[1]])
            }
            indices.push(row)
        }
    }
    let mut faces = vec![];
    let mut face = |corners: Vec<usize>| {
        let mut f = corners
            .iter()
            .enumerate()
            .filter(|(i, v)| **v != corners[(i + corners.len() - 1) % corners.len()])
            .map(|(_, v)| *v)
            .collect::<Vec<_>>();
        if f.len() >= 3 {
            if flip {
                f.reverse()
            }
            faces.push(f)
        }
    };
    for i in 0..points.len() {
        let j = (i + 1) % points.len();
        for c in 0..steps {
            let d = (c + 1) % columns;
            face(vec![
                indices[i][c],
                indices[i][d],
                indices[j][d],
                indices[j][c],
            ])
        }
    }
    if !full {
        face(indices.iter().map(|v| v[0]).collect());
        face(indices.iter().rev().map(|v| v[columns - 1]).collect())
    }
    Ok((verts, faces))
}
fn bridge(faces: &mut Vec<Vec<usize>>, a: usize, b: usize, n: usize) {
    for k in 0..n {
        let next = (k + 1) % n;
        faces.push(vec![a + k, a + next, b + next, b + k])
    }
}
fn ring(verts: &mut Vec<Vec3>, center: Vec3, u: Vec3, v: Vec3, r: f64, n: usize) -> usize {
    let base = verts.len();
    for k in 0..n {
        let t = std::f64::consts::TAU * k as f64 / n as f64;
        let c = t.cos() * r;
        let s = t.sin() * r;
        verts.push(std::array::from_fn(|i| center[i] + u[i] * c + v[i] * s))
    }
    base
}
#[allow(clippy::too_many_arguments)]
pub fn tube_mesh(
    path: &BuiltPath,
    radius: f64,
    sides: usize,
    steps: usize,
    cap_rings: usize,
    radii: Option<&[Vec<f64>]>,
) -> Result<DisplayMesh> {
    finite([radius])?;
    let sides = sides.max(3);
    let steps = steps.max(1);
    budget(
        path.segments
            .len()
            .saturating_mul(steps.saturating_add(cap_rings).saturating_add(2))
            .saturating_mul(sides),
    )?;
    if let Some(r) = radii {
        finite(r.iter().flatten().copied())?
    }
    let tangents = super::path_queries::radius_tangents(&path.seg_radii, path.cyclic);
    let count = path.segments.len().min(tangents.len());
    if count == 0 {
        return Ok((vec![], vec![]));
    }
    let radius = radius.max(0.0);
    let radii = radii.filter(|r| r.len() >= count && r[..count].iter().all(|r| r.len() > steps));
    let mut rings = vec![];
    let mut tangent = None;
    for (si, tan) in tangents.iter().take(count).enumerate() {
        let seg = &path.segments[si];
        let r = path.seg_radii[si];
        let last = si == count - 1 && !path.cyclic;
        for k in 0..steps + usize::from(last) {
            let t = k as f64 / steps as f64;
            tangent = unit(bezier_tangent(seg, t))
                .or(tangent)
                .or_else(|| unit(sub(seg[3], seg[0])))
                .or(Some(Z));
            let f = radii.map_or_else(
                || super::path_queries::hermite_radius(r[0], r[1], tan[0], tan[1], t),
                |r| r[si][k].max(0.0),
            );
            rings.push((bezier(seg, t), tangent.unwrap_or(Z), radius * f));
        }
    }
    let mut verts = vec![];
    let mut faces = vec![];
    let mut u = perpendicular(rings[0].1);
    let mut previous = rings[0].1;
    let mut frames = vec![];
    let mut bases = vec![];
    for (c, t, r) in &rings {
        u = rotate_between(u, previous, *t);
        u = unit(sub(u, mul(*t, dot(u, *t)))).unwrap_or_else(|| perpendicular(*t));
        let v = cross(*t, u);
        previous = *t;
        frames.push((u, v));
        bases.push(ring(&mut verts, *c, u, v, *r, sides));
    }
    for p in bases.windows(2) {
        bridge(&mut faces, p[0], p[1], sides)
    }
    if path.cyclic {
        bridge(&mut faces, *bases.last().expect("rings"), bases[0], sides)
    } else {
        for (index, sign) in [(0, -1.0), (rings.len() - 1, 1.0)] {
            let (c, t, r) = rings[index];
            let (u, v) = frames[index];
            let mut prev = bases[index];
            for step in 1..=cap_rings {
                let angle = std::f64::consts::FRAC_PI_2 * step as f64 / (cap_rings + 1) as f64;
                let base = ring(
                    &mut verts,
                    add(c, mul(t, sign * r * angle.sin())),
                    u,
                    v,
                    r * angle.cos(),
                    sides,
                );
                if sign > 0.0 {
                    bridge(&mut faces, prev, base, sides)
                } else {
                    bridge(&mut faces, base, prev, sides)
                }
                prev = base
            }
            let pole = verts.len();
            verts.push(add(c, mul(t, sign * r)));
            for k in 0..sides {
                let next = (k + 1) % sides;
                faces.push(if sign > 0.0 {
                    vec![prev + k, prev + next, pole]
                } else {
                    vec![prev + next, prev + k, pole]
                })
            }
        }
    }
    Ok((verts, faces))
}
#[allow(clippy::too_many_arguments)]
pub fn rail_mesh(
    path: &BuiltPath,
    radius: f64,
    twists: [f64; 2],
    section: &SectionSpec,
    steps: usize,
    round: f64,
    profile: u32,
    smooth: f64,
) -> Result<DisplayMesh> {
    finite([radius, twists[0], twists[1], round, smooth])?;
    budget(
        path.segments
            .len()
            .saturating_mul(steps.max(1))
            .saturating_mul(4096),
    )?;
    let plain = section::plain_section(section)?;
    let (rings, closed) = eas3l_compile::curve::rail_rings(
        &path.segments,
        &path.seg_radii,
        &path.seg_twists(twists),
        path.cyclic,
        radius.max(0.0),
        &plain.native(round, profile, smooth),
        steps.max(1),
    );
    if rings.len() < 2 {
        return Ok((vec![], vec![]));
    }
    let n = rings[0].len();
    budget(rings.len().saturating_mul(n))?;
    let verts = rings.iter().flatten().copied().collect();
    let mut faces = vec![];
    for r in 0..rings.len() - 1 {
        bridge(&mut faces, r * n, (r + 1) * n, n)
    }
    let last = (rings.len() - 1) * n;
    if closed {
        bridge(&mut faces, last, 0, n)
    } else {
        faces.push((0..n).rev().collect());
        faces.push((last..last + n).collect())
    }
    Ok((verts, faces))
}
pub fn lobe_axes(
    path: &BuiltPath,
    twists: [f64; 2],
    section: &SectionSpec,
) -> Result<Vec<Option<Vec3>>> {
    finite(twists)?;
    let plain = section::plain_section(section)?;
    let (rings, _) = eas3l_compile::curve::rail_rings(
        &path.segments,
        &path.seg_radii,
        &path.seg_twists(twists),
        path.cyclic,
        1.0,
        &plain.native(0.0, 0, 0.0),
        1,
    );
    let rings = rings
        .into_iter()
        .filter(|r| !r.is_empty())
        .map(|r| {
            let c = std::array::from_fn(|i| r.iter().map(|p| p[i]).sum::<f64>() / r.len() as f64);
            (c, r[0])
        })
        .collect::<Vec<_>>();
    Ok(path
        .anchors
        .iter()
        .map(|(anchor, t)| {
            rings
                .iter()
                .min_by(|a, b| length(sub(a.0, *anchor)).total_cmp(&length(sub(b.0, *anchor))))
                .and_then(|(c, p)| {
                    let axis = sub(*p, *c);
                    unit(sub(axis, mul(*t, dot(axis, *t))))
                })
        })
        .collect())
}
