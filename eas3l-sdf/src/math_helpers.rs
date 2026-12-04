// Math helper functions for SDF evaluation.
// Math helpers for SDF evaluation, mirroring the CPU evaluator primitives.

/// 1/sqrt(2) - 2-face edge chamfer normal coefficient.
pub const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// 1/(2*sqrt(2)-1) - triangular corner chamfer coefficient.
pub const CHAMFER_CORNER: f64 = 1.0 / (2.0 * std::f64::consts::SQRT_2 - 1.0);

/// Clamp `x` to `[lo, hi]`.
#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Smooth maximum - blends two values taking the larger, with smooth transition.
///
/// When `k < 0.0001` this falls back to a hard max.
///
/// The out-of-band early returns mirror `smax_bool`/`smin_bool` in
/// booleans/, where they are load-bearing: a prim pruned by the per-tile/
/// per-brick masks evaluates to a 1e10 sentinel, and the driver-chosen
/// `mix()` lowering (lerp form `x + t*(y-x)`) cancels it to 0 in f32 —
/// a phantom surface across every masked tile. The f64 mix here is exact at
/// the clamp, so the guards return bit-identical values.
#[inline]
pub fn smax(a: f64, b: f64, k: f64) -> f64 {
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return a.max(b);
    }
    if b - a >= k {
        return b;
    }
    if a - b >= k {
        return a;
    }
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    a * (1.0 - h) + b * h + k * h * (1.0 - h)
}

/// Smooth minimum - blends two values taking the smaller, with smooth transition.
///
/// When `k < 0.0001` this falls back to a hard min. Out-of-band early
/// returns: see [`smax`].
#[inline]
pub fn smin(a: f64, b: f64, k: f64) -> f64 {
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return a.min(b);
    }
    if b - a >= k {
        return a;
    }
    if a - b >= k {
        return b;
    }
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Smooth absolute value: replaces the crease at x=0 with a smooth fillet of
/// radius `k`. When `k < 1e-4` this is exactly `|x|`.
#[inline]
pub fn smooth_abs(x: f64, k: f64) -> f64 {
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return x.abs();
    }
    let h = clamp(0.5 - x / k, 0.0, 1.0);
    x * (1.0 - h) + (-x) * h + k * h * (1.0 - h)
}
