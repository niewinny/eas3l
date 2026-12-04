//! Outward bounds behind the encoding's refusals, not a shader or a domain
//! evaluator.
use super::{unsupported, GpuTapeError};

pub(super) fn up(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value.next_up()
    }
}
pub(super) fn add(a: f64, b: f64) -> f64 {
    up(a + b)
}
pub(super) fn mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let value = a * b;
    if value == 0.0 {
        f64::from_bits(1)
    } else {
        up(value)
    }
}
pub(super) fn narrow(value: f64, label: &str) -> Result<f32, GpuTapeError> {
    let encoded = value as f32;
    if !value.is_finite() || !encoded.is_finite() {
        return Err(unsupported(format!(
            "{label} cannot be encoded as finite f32"
        )));
    }
    Ok(encoded)
}
pub(super) fn positive(value: f64, label: &str) -> Result<f32, GpuTapeError> {
    let encoded = narrow(value, label)?;
    if value <= 0.0 || !encoded.is_normal() || encoded <= 0.0 {
        return Err(unsupported(format!(
            "{label} needs a positive normal f32 representation"
        )));
    }
    Ok(encoded)
}
pub(super) fn point(value: [f64; 2], label: &str) -> Result<[f32; 2], GpuTapeError> {
    Ok([narrow(value[0], label)?, narrow(value[1], label)?])
}

fn sum_with_error(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let tail = sum - a;
    (sum, (a - (sum - tail)) + (b - tail))
}

/// Norm of the exact real vector represented by these two f64 inputs.
/// Inputs here are bounded by finite f32 geometry, so squaring cannot overflow
/// or underflow f64. sqrt is enclosed by adjacent representable values.
pub(super) fn norm_bounds(v: [f64; 2]) -> (f64, f64) {
    if v[0] == 0.0 {
        return (v[1].abs(), v[1].abs());
    }
    if v[1] == 0.0 {
        return (v[0].abs(), v[0].abs());
    }
    let a = v[0] * v[0];
    let b = v[1] * v[1];
    let ae = v[0].mul_add(v[0], -a);
    let be = v[1].mul_add(v[1], -b);
    let (sum, se) = sum_with_error(a, b);
    let root = sum.sqrt();
    if a != 0.0
        && b != 0.0
        && ae == 0.0
        && be == 0.0
        && se == 0.0
        && root * root == sum
        && root.mul_add(root, -sum) == 0.0
    {
        return (root, root);
    }
    let lost = if a == 0.0 || b == 0.0 {
        f64::from_bits(1)
    } else {
        0.0
    };
    let error = add(add(add(ae.abs(), be.abs()), se.abs()), lost);
    (
        ((sum - error).next_down().max(0.0))
            .sqrt()
            .next_down()
            .max(0.0),
        up(up(sum + error).sqrt()),
    )
}

/// L-infinity normalization preserves direction and makes at least one stored
/// component exactly+/-1. This avoids a subnormal direction denominator.
pub(super) fn direction(v: [f64; 2]) -> Result<[f32; 2], GpuTapeError> {
    let scale = v[0].abs().max(v[1].abs());
    if !scale.is_finite() || scale == 0.0 || scale > f64::from(f32::MAX) * 4.0 {
        return Err(unsupported("arc direction is not representable"));
    }
    let out = [(v[0] / scale) as f32, (v[1] / scale) as f32];
    let mut residual = 0.0;
    for i in 0..2 {
        let product = scale * f64::from(out[i]);
        let pe = scale.mul_add(f64::from(out[i]), -product);
        let (delta, de) = sum_with_error(v[i], -product);
        residual = add(residual, add(add(delta.abs(), pe.abs()), de.abs()));
    }
    // ||normalize(v)-normalize(scale*out)|| <= 2*||delta||/scale.
    // Angular displacement is at most twice that chord bound below one radian.
    let angle = if residual == 0.0 {
        0.0
    } else {
        up(mul(4.0, residual) / scale)
    };
    if !angle.is_finite() || angle >= 1.0 {
        return Err(unsupported("arc endpoint direction is ill-conditioned"));
    }
    Ok(out)
}

pub(super) fn projected(c: [f32; 2], r: f32, d: [f32; 2]) -> [f64; 2] {
    let v = d.map(f64::from);
    let n = v[0].hypot(v[1]);
    [
        f64::from(c[0]) + f64::from(r) * v[0] / n,
        f64::from(c[1]) + f64::from(r) * v[1] / n,
    ]
}

/// An exact proof that the ideal normalized endpoint equals a stored anchor.
/// It is intentionally narrow: unproved equality gets an explicit connector.
pub(super) fn exact_projected(c: [f32; 2], r: f32, d: [f32; 2], anchor: [f32; 2]) -> bool {
    let v = d.map(f64::from);
    let (lo, hi) = norm_bounds(v);
    if lo != hi || lo == 0.0 {
        return false;
    }
    for i in 0..2 {
        let product = f64::from(r) * v[i];
        if f64::from(r).mul_add(v[i], -product) != 0.0 {
            return false;
        }
        let quotient = product / lo;
        if quotient.mul_add(lo, -product) != 0.0 {
            return false;
        }
        let (sum, error) = sum_with_error(f64::from(c[i]), quotient);
        if error != 0.0 || sum != f64::from(anchor[i]) {
            return false;
        }
    }
    true
}

/// Separate from intrinsic geometry error. Covers dot/sqrt/div/mul/add for the
/// shared endpoint construction, including contraction and FTZ. No viewport
/// epsilon or shape-size policy is introduced here.
pub(super) fn endpoint_arithmetic(c: [f32; 2], r: f32) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let gamma = 16.0 * u / (1.0 - 16.0 * u);
    let magnitude = add(
        c.map(|x| f64::from(x).abs())
            .into_iter()
            .fold(0.0, f64::max),
        f64::from(r),
    );
    mul(
        2.0,
        add(
            mul(gamma, magnitude),
            mul(16.0 * f64::from(f32::MIN_POSITIVE), add(f64::from(r), 1.0)),
        ),
    )
}

pub(super) fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
pub(super) fn contains_minor(a: [f64; 2], b: [f64; 2], p: [f64; 2], cw: bool) -> bool {
    let sign = if cw { -1.0 } else { 1.0 };
    sign * cross(a, p) > 0.0 && sign * cross(p, b) > 0.0
}

pub(super) fn endpoint_bounds(c: [f32; 2], r: f32, d: [f32; 2]) -> ([f64; 2], [f64; 2]) {
    let v = d.map(f64::from);
    let (lo, hi) = norm_bounds(v);
    let mut minimum = [0.0; 2];
    let mut maximum = [0.0; 2];
    for i in 0..2 {
        if v[i] == 0.0 {
            minimum[i] = f64::from(c[i]);
            maximum[i] = minimum[i];
            continue;
        }
        let product = f64::from(r) * v[i];
        let pe = f64::from(r).mul_add(v[i], -product).abs();
        let lower = (product - pe).next_down();
        let upper = (product + pe).next_up();
        let q = [lower / lo, lower / hi, upper / lo, upper / hi];
        minimum[i] =
            (f64::from(c[i]) + q.into_iter().fold(f64::INFINITY, f64::min).next_down()).next_down();
        maximum[i] =
            (f64::from(c[i]) + q.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up()).next_up();
    }
    (minimum, maximum)
}
