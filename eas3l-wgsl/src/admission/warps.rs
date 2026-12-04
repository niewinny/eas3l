//! Finite-range proofs of the selected loft/sweep formulas.
use super::{numeric, operations, point_bound, rounded_bound, scalar_bound, GpuTapeError};
use eas3l_model::layout::ScopeSlot;

fn absolute(v: [f32; 4]) -> [f64; 3] {
    std::array::from_fn(|i| f64::from(v[i]).abs())
}
fn sum(v: [f64; 3]) -> f64 {
    v.into_iter().sum()
}
fn norm(v: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    point_bound(v, at)?;
    Ok(rounded_bound(
        v.into_iter().map(|x| x * x).sum::<f64>().sqrt(),
    ))
}

pub(super) fn loft_scalar(
    point: [f64; 3],
    a: &ScopeSlot,
    b: &ScopeSlot,
    left: f64,
    right: f64,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let start = absolute(a.origin);
    let end = absolute(b.origin);
    let seg = std::array::from_fn(|i| start[i] + end[i]);
    let length = norm(seg, at)?;
    let rel: [f64; 3] = std::array::from_fn(|i| point[i] + start[i]);
    let numerator = scalar_bound(
        (0..3).map(|i| rel[i] * seg[i]).sum(),
        at,
        "Loft chord dot product",
    )?;
    // Shader clamps its chord parameter after dividing by max(l²,1e-18).
    scalar_bound(numerator / 1e-18, at, "Loft chord parameter")?;
    let cap = scalar_bound(numerator / 1e-9 + length, at, "Loft end-plane range")?;
    scalar_bound(left.max(right).max(cap), at, "Loft field range")
}

pub(super) fn loft_collapse(
    point: [f64; 3],
    a: &ScopeSlot,
    b: &ScopeSlot,
    end_b: bool,
    at: usize,
) -> Result<[f64; 3], GpuTapeError> {
    let start = absolute(a.origin);
    let end = absolute(b.origin);
    let seg = std::array::from_fn(|i| start[i] + end[i]);
    let length = norm(seg, at)?;
    let rel: [f64; 3] = std::array::from_fn(|i| point[i] + start[i]);
    let numerator = scalar_bound(
        (0..3).map(|i| rel[i] * seg[i]).sum(),
        at,
        "Loft-collapse chord dot product",
    )?;
    scalar_bound(numerator / 1e-18, at, "Loft-collapse parameter quotient")?;
    let curvature = scalar_bound(
        f64::from(a.origin[3].max(0.0)) * length,
        at,
        "Loft Hermite tangent scale",
    )?;
    let ta = absolute(a.axis_z).map(|x| x * curvature);
    let tb = absolute(b.axis_z).map(|x| x * curvature);
    let center = std::array::from_fn(|i| rounded_bound(start[i] + end[i] + 0.15 * (ta[i] + tb[i])));
    let derivative =
        std::array::from_fn(|i| rounded_bound(2.0 * (start[i] + end[i] + ta[i] + tb[i])));
    let _ = point_bound(center, at)?;
    let _ = point_bound(derivative, at)?;
    let xmix = std::array::from_fn(|i| absolute(a.axis_x)[i] + absolute(b.axis_x)[i]);
    let _ = point_bound(xmix, at)?;
    // Unit z (chord or normalized derivative), then projection of X:
    // xp=xm-z*dot(xm,z). Normalize uses max(length,1e-9). Both unit
    // columns stay within1+roundoff; y=cross(z,x) has component bound2.
    let projected = xmix.map(|x| rounded_bound(x + sum(xmix)));
    let _ = point_bound(projected, at)?;
    let q = std::array::from_fn(|i| rounded_bound(point[i] + center[i]));
    let _ = point_bound(q, at)?;
    let u = scalar_bound(
        sum(q) * (1.0 + 32.0 * f64::from(f32::EPSILON)),
        at,
        "Loft transverse coordinate",
    )?;
    let v = scalar_bound(2.0 * u, at, "Loft transverse cross coordinate")?;
    let chosen = if end_b { b } else { a };
    point_bound(
        std::array::from_fn(|i| {
            rounded_bound(
                f64::from(chosen.origin[i]).abs()
                    + f64::from(chosen.axis_x[i]).abs() * u
                    + f64::from(chosen.axis_y[i]).abs() * v,
            )
        }),
        at,
    )
}

pub(super) fn sweep(
    point: [f64; 3],
    home: &ScopeSlot,
    nodes: &[ScopeSlot],
    at: usize,
) -> Result<[f64; 3], GpuTapeError> {
    if nodes.len() < 2 {
        return Ok(point);
    }
    let mut maximum: [f64; 3] = [0.0; 3];
    let mut x_axis = 0.0_f64;
    let mut z_axis = 0.0_f64;
    for node in nodes {
        let _ = point_bound(absolute(node.axis_x), at)?;
        let _ = point_bound(absolute(node.axis_z), at)?;
        x_axis = x_axis.max(sum(absolute(node.axis_x)));
        z_axis = z_axis.max(sum(absolute(node.axis_z)));
        for i in 0..3 {
            maximum[i] = maximum[i].max(f64::from(node.origin[i]).abs());
        }
    }
    let mut closest = maximum;
    for (i, a) in nodes.iter().enumerate() {
        let b = &nodes[(i + 1) % nodes.len()];
        let delta: [f64; 3] =
            std::array::from_fn(|k| f64::from(a.origin[k]).abs() + f64::from(b.origin[k]).abs());
        let _ = point_bound(delta, at)?;
        let rel: [f64; 3] = std::array::from_fn(|k| point[k] + f64::from(a.origin[k]).abs());
        let dot = scalar_bound(
            (0..3).map(|k| rel[k] * delta[k]).sum(),
            at,
            "Sweep segment projection numerator",
        )?;
        scalar_bound(dot / 1e-18, at, "Sweep segment projection quotient")?;
        let arc = a.flip_flags & 8 != 0 && a.origin[3] > 1e-9;
        if arc {
            // cross(ta,tb), its squared length, normalized axis, and the
            // three Rodrigues terms all execute before candidate selection.
            let cross = scalar_bound(2.0 * z_axis * z_axis, at, "Sweep arc tangent cross")?;
            let _ = point_bound([cross; 3], at)?;
            let radius = f64::from(a.origin[3]);
            let center: [f64; 3] = std::array::from_fn(|k| {
                rounded_bound(f64::from(a.origin[k]).abs() + 5.0 * z_axis * radius)
            });
            let d = std::array::from_fn(|k| point[k] + center[k]);
            let _ = point_bound(d, at)?;
            scalar_bound(
                sum(d) * z_axis.max(2.0 * z_axis),
                at,
                "Sweep arc angle dot products",
            )?;
            for k in 0..3 {
                closest[k] = closest[k].max(center[k]);
            }
        }
    }
    // Arc Rodrigues rotation has9 summed unit-axis terms as a bound. The
    // straight branch projects/normalizes X with a guarded denominator.
    let z = scalar_bound(
        (9.0 * z_axis).max(1.0 + 32.0 * f64::from(f32::EPSILON)),
        at,
        "Sweep transported Z",
    )?;
    let x = scalar_bound(
        (9.0 * x_axis).max(1.0 + 32.0 * f64::from(f32::EPSILON)),
        at,
        "Sweep transported X",
    )?;
    let projected = scalar_bound(
        x_axis + z * z * x_axis,
        at,
        "Sweep projected X intermediate",
    )?;
    let _ = point_bound([projected; 3], at)?;
    let y = scalar_bound(2.0 * z * x, at, "Sweep transported cross axis")?;
    let q: [f64; 3] = std::array::from_fn(|i| rounded_bound(point[i] + closest[i]));
    let _ = point_bound(q, at)?;
    let u = scalar_bound(sum(q) * x, at, "Sweep transverse U")?;
    let v = scalar_bound(sum(q) * y, at, "Sweep transverse V")?;
    let axial = scalar_bound(sum(q) * z_axis, at, "Sweep axial excess")?;
    point_bound(
        std::array::from_fn(|i| {
            rounded_bound(
                f64::from(home.origin[i]).abs()
                    + f64::from(home.axis_x[i]).abs() * u
                    + f64::from(home.axis_y[i]).abs() * v
                    + f64::from(home.axis_z[i]).abs() * axial,
            )
        }),
        at,
    )
}

pub(super) fn sweep_cap(
    point: [f64; 3],
    nodes: &[ScopeSlot],
    mut value: f64,
    at: usize,
) -> Result<f64, GpuTapeError> {
    if nodes.len() < 2 {
        return Ok(value);
    }
    for node in [nodes.first().unwrap(), nodes.last().unwrap()] {
        if node.origin[3] <= 1e-9 {
            continue;
        }
        let plane = scalar_bound(
            (0..3)
                .map(|i| {
                    (point[i] + f64::from(node.origin[i]).abs()) * f64::from(node.axis_z[i]).abs()
                })
                .sum(),
            at,
            "Sweep cap plane dot product",
        )?;
        value = operations::combine(
            value,
            plane,
            node.origin[3],
            (node.flags & 255) as f32,
            (node.flags >> 8) as f32 / 4096.0,
            at,
        )?;
    }
    if !value.is_finite() {
        return Err(numeric(at, "Sweep cap value is not finite"));
    }
    Ok(value)
}
