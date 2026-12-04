//! Explicit source arithmetic boundaries. Tuple operations use f64; the `v*`
//! operations reproduce stored-f32 vector/matrix source arithmetic. This is
//! preparation only, not another field evaluator.
use super::{LegacyScope, Vec3};
use crate::modeling::Matrix4;

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|v| v * s)
}
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    (0..3).fold(0.0, |v, i| v + a[i] * b[i])
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn norm(a: Vec3) -> Option<Vec3> {
    let d = dot(a, a);
    if d <= 1e-24 {
        None
    } else {
        Some(scale(a, 1.0 / d.sqrt()))
    }
}
pub fn f32v(a: Vec3) -> Vec3 {
    a.map(|v| f64::from(v as f32))
}
pub fn vsub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| f64::from(a[i] as f32 - b[i] as f32))
}
pub fn vscale(a: Vec3, s: f64) -> Vec3 {
    let s = s as f32;
    a.map(|v| f64::from(v as f32 * s))
}
pub fn vdot(a: Vec3, b: Vec3) -> f64 {
    (0..3)
        .rev()
        .fold(0.0, |s, i| s + f64::from(a[i] as f32 * b[i] as f32))
}
pub fn vlength(a: Vec3) -> f64 {
    vdot(a, a).sqrt()
}
pub fn vnorm(a: Vec3) -> Vec3 {
    let a = f32v(a);
    let d = (0..3).rev().fold(0.0, |s, i| s + a[i] * a[i]);
    if d > 1e-35 {
        let length = d.sqrt() as f32;
        vscale(a, f64::from(1.0f32 / length))
    } else {
        [0.0; 3]
    }
}
pub fn vcross(a: Vec3, b: Vec3) -> Vec3 {
    let a = a.map(|v| v as f32);
    let b = b.map(|v| v as f32);
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
    .map(f64::from)
}
pub fn orthogonal(v: Vec3) -> Vec3 {
    let v = v.map(|v| v as f32);
    let [x, y, z] = v.map(f32::abs);
    let axis = if x > y {
        if x > z {
            0
        } else {
            2
        }
    } else if y > z {
        1
    } else {
        2
    };
    match axis {
        0 => [-v[1] - v[2], v[0], v[0]],
        1 => [v[1], -v[0] - v[2], v[1]],
        _ => [v[2], v[2], -v[0] - v[1]],
    }
    .map(f64::from)
}
pub fn matvec(m: &Matrix4, p: Vec3, point: bool) -> Vec3 {
    let p = p.map(|v| v as f32);
    std::array::from_fn(|r| {
        let mut d = 0.0;
        for c in 0..3 {
            d += f64::from(m[c * 4 + r] as f32 * p[c]);
        }
        if point {
            d += f64::from(m[12 + r] as f32);
        }
        f64::from(d as f32)
    })
}
pub fn origin(m: &Matrix4) -> Vec3 {
    [m[12], m[13], m[14]].map(|v| f64::from(v as f32))
}
pub fn axes(m: &Matrix4) -> [Vec3; 3] {
    let fallback = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    std::array::from_fn(|i| {
        let v = [m[i * 4], m[i * 4 + 1], m[i * 4 + 2]];
        if vlength(v) > 0.0 {
            vnorm(v)
        } else {
            fallback[i]
        }
    })
}
pub fn slot(origin: Vec3, axes: [Vec3; 3]) -> LegacyScope {
    LegacyScope {
        origin,
        axis_x: axes[0],
        axis_y: axes[1],
        axis_z: axes[2],
        flags: 0,
        flip_flags: 0,
        blend_radius: Some(0.0),
        taper: None,
        pad5: None,
        is_array: None,
        is_circle_array: None,
        array_smooth: None,
        is_deform: None,
        deform_type: None,
    }
}
pub fn det3(m: [[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1])
        + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1])
}
/// Adjugate/determinant inversion with stored-f32 cofactor arithmetic, for the
/// source cage frame. It intentionally does not select a different SVD inverse.
pub fn inverse_f32(m: &Matrix4) -> Option<Matrix4> {
    let a = m.map(|v| v as f32);
    let cofactor = |row: usize, col: usize| {
        let rows = (0..4).filter(|i| *i != row).collect::<Vec<_>>();
        let cols = (0..4).filter(|i| *i != col).collect::<Vec<_>>();
        let minor = std::array::from_fn(|r| std::array::from_fn(|c| a[cols[c] * 4 + rows[r]]));
        let d = det3(minor);
        if (row + col).is_multiple_of(2) {
            d
        } else {
            -d
        }
    };
    let d = a[0] * cofactor(0, 0)
        + a[1] * cofactor(1, 0)
        + a[2] * cofactor(2, 0)
        + a[3] * cofactor(3, 0);
    if d == 0.0 {
        return None;
    }
    Some(std::array::from_fn(|i| {
        f64::from(cofactor(i / 4, i % 4) / d)
    }))
}
