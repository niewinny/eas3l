use super::{Segment3, Vec2, Vec3};
pub const EPS: f64 = 1e-9;
pub const Z: Vec3 = [0.0, 0.0, 1.0];
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: Vec3, s: f64) -> Vec3 {
    a.map(|x| x * s)
}
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}
pub fn unit(a: Vec3) -> Option<Vec3> {
    let l = length(a);
    (l > EPS).then(|| a.map(|v| v / l))
}
pub fn angle(a: Vec3, b: Vec3) -> f64 {
    length(cross(a, b)).atan2(dot(a, b))
}
pub fn turned(a: Vec3, b: Vec3, t: f64) -> Vec3 {
    unit(sub(b, mul(a, dot(a, b)))).map_or(a, |s| add(mul(a, t.cos()), mul(s, t.sin())))
}
pub fn rotate_between(v: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let axis = cross(a, b);
    let s2 = dot(axis, axis);
    let c = dot(a, b);
    if s2 <= 1e-18 {
        return v;
    }
    let s = s2.sqrt();
    let k = axis.map(|v| v / s);
    let kv = cross(k, v);
    let kd = dot(k, v);
    std::array::from_fn(|i| v[i] * c + kv[i] * s + k[i] * kd * (1.0 - c))
}
pub fn arc_point(center: Vec3, spoke: Vec3, axis: Vec3, t: f64) -> Vec3 {
    let c = t.cos();
    let s = t.sin();
    let kv = cross(axis, spoke);
    let kd = dot(axis, spoke) * (1.0 - c);
    std::array::from_fn(|i| center[i] + spoke[i] * c + kv[i] * s + axis[i] * kd)
}
pub fn bezier(seg: &Segment3, t: f64) -> Vec3 {
    let u = 1.0 - t;
    let b = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
    std::array::from_fn(|i| {
        b[0] * seg[0][i] + b[1] * seg[1][i] + b[2] * seg[2][i] + b[3] * seg[3][i]
    })
}
pub fn bezier_tangent(seg: &Segment3, t: f64) -> Vec3 {
    let u = 1.0 - t;
    std::array::from_fn(|i| {
        3.0 * (u * u * (seg[1][i] - seg[0][i])
            + 2.0 * u * t * (seg[2][i] - seg[1][i])
            + t * t * (seg[3][i] - seg[2][i]))
    })
}
pub fn split_segment(s: &Segment3, t: f64) -> (Segment3, Segment3) {
    let mix = |a, b| add(a, mul(sub(b, a), t));
    let a = mix(s[0], s[1]);
    let b = mix(s[1], s[2]);
    let c = mix(s[2], s[3]);
    let ab = mix(a, b);
    let bc = mix(b, c);
    let at = mix(ab, bc);
    ([s[0], a, ab, at], [at, bc, c, s[3]])
}
pub fn line(a: Vec3, b: Vec3) -> Segment3 {
    let d = mul(sub(b, a), 1.0 / 3.0);
    [a, add(a, d), sub(b, d), b]
}
pub fn area(points: &[Vec2]) -> f64 {
    (0..points.len())
        .map(|i| {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        * 0.5
}
pub fn perpendicular(t: Vec3) -> Vec3 {
    let r = if t[2].abs() < 0.9 { Z } else { [1.0, 0.0, 0.0] };
    unit(sub(r, mul(t, dot(r, t)))).unwrap_or([1.0, 0.0, 0.0])
}

pub fn curve_bounds(segments: &[Segment3]) -> Option<(Vec3, Vec3)> {
    let first = segments.first()?;
    let mut lo = first[0];
    let mut hi = lo;
    for s in segments {
        for ax in 0..3 {
            for p in [s[0][ax], s[3][ax]] {
                lo[ax] = lo[ax].min(p);
                hi[ax] = hi[ax].max(p)
            }
            let a = s[1][ax] - s[0][ax];
            let b = s[2][ax] - s[1][ax];
            let c = s[3][ax] - s[2][ax];
            let qa = a - 2.0 * b + c;
            let qb = 2.0 * (b - a);
            let roots = if qa.abs() < 1e-10 {
                if qb.abs() > 1e-10 {
                    vec![-a / qb]
                } else {
                    vec![]
                }
            } else {
                let d = qb * qb - 4.0 * qa * a;
                if d >= 0.0 {
                    vec![(-qb + d.sqrt()) / (2.0 * qa), (-qb - d.sqrt()) / (2.0 * qa)]
                } else {
                    vec![]
                }
            };
            for t in roots {
                if t > 0.0 && t < 1.0 {
                    let u = 1.0 - t;
                    let v = u.powi(3) * s[0][ax]
                        + 3.0 * u.powi(2) * t * s[1][ax]
                        + 3.0 * u * t.powi(2) * s[2][ax]
                        + t.powi(3) * s[3][ax];
                    lo[ax] = lo[ax].min(v);
                    hi[ax] = hi[ax].max(v)
                }
            }
        }
    }
    Some((lo, hi))
}

/// The stored-f32 cubic-extrema contract used by extracted glyphs and the
/// host's public curve-bounds query. Narrowing only the inputs is insufficient:
/// the derivative, root and Bernstein evaluation stages are f32 as well.
pub fn curve_bounds_storage_f32(segments: &[Segment3]) -> super::Result<Option<(Vec3, Vec3)>> {
    let Some(first) = segments.first() else {
        return Ok(None);
    };
    let narrow = |value: f64| -> super::Result<f32> {
        super::finite([value])?;
        let value = value as f32;
        super::finite([f64::from(value)])?;
        Ok(value)
    };
    let mut lo = first[0].map(|v| v as f32);
    let mut hi = lo;
    for segment in segments {
        for axis in 0..3 {
            let [p0, p1, p2, p3] = [
                narrow(segment[0][axis])?,
                narrow(segment[1][axis])?,
                narrow(segment[2][axis])?,
                narrow(segment[3][axis])?,
            ];
            lo[axis] = lo[axis].min(p0).min(p3);
            hi[axis] = hi[axis].max(p0).max(p3);
            let a = p1 - p0;
            let b = p2 - p1;
            let c = p3 - p2;
            let qa = a - 2.0 * b + c;
            let qb = 2.0 * (b - a);
            super::finite([a, b, c, qa, qb].map(f64::from))?;
            let mut roots = [f32::NAN; 2];
            if qa.abs() < 1e-10 {
                if qb.abs() > 1e-10 {
                    roots[0] = -a / qb;
                }
            } else {
                let discriminant = qb * qb - 4.0 * qa * a;
                super::finite([f64::from(discriminant)])?;
                if discriminant >= 0.0 {
                    let root = discriminant.sqrt();
                    roots = [(-qb + root) / (2.0 * qa), (-qb - root) / (2.0 * qa)];
                }
            }
            for t in roots {
                if t > 0.0 && t < 1.0 {
                    let u = 1.0 - t;
                    let value = u.powf(3.0) * p0
                        + 3.0 * u.powf(2.0) * t * p1
                        + 3.0 * u * t.powf(2.0) * p2
                        + t.powf(3.0) * p3;
                    super::finite([f64::from(value)])?;
                    lo[axis] = lo[axis].min(value);
                    hi[axis] = hi[axis].max(value);
                }
            }
        }
    }
    Ok(Some((lo.map(f64::from), hi.map(f64::from))))
}
