use super::math::*;
use super::*;

struct Arc {
    entry: Vec3,
    exit: Vec3,
    radius: f64,
}
fn fillet(previous: Vec3, p: Vec3, next: Vec3, r: f64) -> Option<Arc> {
    let a = norm(sub(p, previous))?;
    let b = norm(sub(next, p))?;
    if r <= 1e-9 {
        return None;
    }
    let turn = dot(a, b).clamp(-1.0, 1.0).acos();
    if turn < 1e-4 || turn > std::f64::consts::PI - 1e-4 {
        return None;
    }
    let lin = dot(sub(p, previous), sub(p, previous)).sqrt();
    let lout = dot(sub(next, p), sub(next, p)).sqrt();
    let tangent = (0.5 * turn).tan();
    let setback = (r * tangent).min(0.5 * lin).min(0.5 * lout);
    let radius = setback / tangent;
    if radius <= 1e-9 || norm(cross(a, b)).is_none() {
        return None;
    }
    Some(Arc {
        entry: sub(p, scale(a, setback)),
        exit: add(p, scale(b, setback)),
        radius,
    })
}
fn rotate_between(v: Vec3, from: Vec3, to: Vec3) -> Vec3 {
    let axis = cross(from, to);
    let s2 = dot(axis, axis);
    let c = dot(from, to);
    if s2 <= 1e-18 {
        return v;
    }
    let s = s2.sqrt();
    let k = scale(axis, 1.0 / s);
    let product = cross(k, v);
    let d = dot(k, v);
    std::array::from_fn(|i| v[i] * c + product[i] * s + k[i] * d * (1.0 - c))
}
pub fn prepare_sweep(
    world: &Matrix4,
    points: &[SweepPoint],
) -> Result<Option<(LegacyScope, Vec<LegacyScope>)>> {
    if points.len() < 2 {
        return Ok(None);
    }
    if points.len() > MAX_PREPARATION_POINTS {
        return Err(ModelingError::new(
            "CAPACITY",
            "sweep source point capacity exceeded",
        ));
    }
    let mut locations = Vec::with_capacity(points.len());
    let mut roundings = Vec::with_capacity(points.len());
    let lengths: [f64; 3] =
        std::array::from_fn(|i| vlength([world[i * 4], world[i * 4 + 1], world[i * 4 + 2]]));
    let mean = (lengths[0] + lengths[1] + lengths[2]) / 3.0;
    for p in points {
        finite(&p.co)?;
        finite(&[p.rounding])?;
        let q = matvec(world, p.co, true);
        finite(&q)?;
        if locations.last().is_some_and(|last| {
            let d = sub(q, *last);
            dot(d, d) <= 1e-12
        }) {
            continue;
        }
        locations.push(q);
        roundings.push(p.rounding.max(0.0) * mean);
    }
    if locations.len() < 2 {
        return Ok(None);
    }
    let total = locations
        .windows(2)
        .map(|p| {
            let d = sub(p[1], p[0]);
            dot(d, d).sqrt()
        })
        .sum::<f64>();
    if total < 1e-9 {
        return Ok(None);
    }
    let n = locations.len();
    let fallback = [0.0, 0.0, 1.0];
    let node_limit = eas3l_schema::limits::MAX_MIRRORS - 1;
    let mut verts = Vec::with_capacity((n * 2).min(node_limit));
    verts.push((
        locations[0],
        norm(sub(locations[1], locations[0])).unwrap_or(fallback),
        None,
    ));
    for i in 1..n - 1 {
        let p = locations[i];
        let a = norm(sub(p, locations[i - 1]));
        let b = norm(sub(locations[i + 1], p));
        let arc = fillet(locations[i - 1], p, locations[i + 1], roundings[i]);
        // Reserve the final point and the separate home slot. A valid source
        // may add two fillet nodes; reject before extending the output.
        let added = if arc.is_some() && a.is_some() && b.is_some() {
            2
        } else {
            1
        };
        if verts.len() + added + 1 > node_limit {
            return Err(ModelingError::new(
                "CAPACITY",
                "complete sweep exceeds MAX_MIRRORS",
            ));
        }
        if let (Some(arc), Some(a), Some(b)) = (arc, a, b) {
            verts.push((arc.entry, a, Some(arc.radius)));
            verts.push((arc.exit, b, None));
        } else {
            verts.push((p, b.or(a).unwrap_or(fallback), None));
        }
    }
    verts.push((
        locations[n - 1],
        norm(sub(locations[n - 1], locations[n - 2])).unwrap_or(fallback),
        None,
    ));
    let globals = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let owner = axes(world);
    let first = verts[0].1;
    let mut x = None;
    for pick in owner.into_iter().chain(globals) {
        let projected = sub(pick, scale(first, dot(pick, first)));
        if dot(projected, projected) > 1e-10 {
            x = norm(projected);
            break;
        }
    }
    let mut x = x.ok_or_else(|| {
        ModelingError::new("PREPARATION_INPUT", "sweep frame could not be seeded")
    })?;
    let mut previous = first;
    let mut frames = Vec::with_capacity(verts.len());
    for (_, t, _) in &verts {
        x = rotate_between(x, previous, *t);
        let projected = norm(sub(x, scale(*t, dot(x, *t))));
        x = if let Some(x) = projected {
            x
        } else {
            let mut pick = globals[0];
            let mut best = dot(pick, *t).abs();
            for candidate in globals.into_iter().skip(1) {
                let d = dot(candidate, *t).abs();
                if d < best {
                    best = d;
                    pick = candidate;
                }
            }
            norm(sub(pick, scale(*t, dot(pick, *t)))).ok_or_else(|| {
                ModelingError::new("PREPARATION_INPUT", "sweep frame projection failed")
            })?
        };
        frames.push([x, cross(*t, x), *t]);
        previous = *t;
    }
    let distances = verts
        .windows(2)
        .map(|v| {
            let d = sub(v[1].0, v[0].0);
            dot(d, d).sqrt()
        })
        .collect::<Vec<_>>();
    let mut nodes = Vec::with_capacity(verts.len());
    for (i, (p, _, arc)) in verts.iter().enumerate() {
        let mut pad = 0.0_f64;
        if i > 0 {
            pad = pad.max(distances[i - 1]);
        }
        if i < distances.len() {
            pad = pad.max(distances[i]);
        }
        pad *= 0.5;
        let mut entry = slot(*p, frames[i]);
        entry.flags = i as i32;
        entry.flip_flags = 4;
        entry.blend_radius = Some(pad);
        entry.taper = Some(0.0);
        if let Some(radius) = arc {
            entry.flip_flags = 12;
            entry.taper = Some(*radius);
            entry.blend_radius = Some(pad.max(*radius));
        }
        // The baseline does not emit endpoint roundings despite an older
        // comment claiming otherwise. Preserve the captured source behavior.
        nodes.push(entry);
    }
    let mut home = slot(origin(world), owner);
    home.flags = 2;
    home.flip_flags = 4;
    home.taper = Some(0.0);
    home.is_deform = Some(true);
    home.deform_type = Some("SWEEP".into());
    Ok(Some((home, nodes)))
}
