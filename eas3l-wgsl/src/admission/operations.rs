//! Range proofs for the selected scalar operators in booleans/ops.wgsl.

use super::{numeric, rounded_bound, scalar_bound, GpuTapeError};

/// A profiled min/max. `a` and `b` bound absolute scalar operands, so the
/// same proof covers union, reflected intersection and subtraction.
pub(super) fn combine(
    a: f64,
    b: f64,
    width: f32,
    profile: f32,
    smoothing: f32,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let shaped = profile + 0.5;
    if !shaped.is_finite() || shaped < i32::MIN as f32 || shaped >= 2147483648.0_f32 {
        return Err(numeric(
            at,
            "profile index cannot be converted to shader i32",
        ));
    }
    let maximum = a.max(b);
    let k = f64::from(width.max(0.0));
    // Every dispatcher takes literal min/max below this encoded threshold.
    if width < eas3l_schema::booleans::HARD_BLEND_FLOOR {
        return Ok(maximum);
    }
    scalar_bound(a + b + k, at, "Boolean operand sum/difference")?;
    let s = f64::from(smoothing.max(0.0));
    let extended = (4.5..13.5).contains(&profile) || (31.5..63.5).contains(&profile);
    if extended {
        let shape = (profile + 0.5) as i32;
        if matches!(shape, 5 | 6) {
            // edgeProfileMin's circle branch forms2*k*k-d*d only for
            // |d|<k. Both squares and their subtraction remain finite.
            scalar_bound(2.0 * k * k, at, "circular Boolean squared width")?;
        }
        if (32..=63).contains(&shape) {
            let steps = (shape - 32) / 2 + 1;
            let h = k / f64::from(2 * steps + 1);
            scalar_bound((a + b) / (2.0 * h), at, "terrace Boolean quotient")?;
            // edgeStepTriangle divides by2*s only on an inward profile.
            // Flush-to-zero backends cannot use a subnormal denominator.
            let effective = s.min(h * 0.5);
            if shape & 1 != 0 && effective > 0.0 && effective < f64::from(f32::MIN_POSITIVE) {
                return Err(numeric(
                    at,
                    "terrace Boolean smoothing has a subnormal denominator",
                ));
            }
        }
        // The normalized inward-root iteration sees d in[0,1], starts at
        // 1-d, and solves t^p+(t+d)^p=1 for p2/3/4/8. Its positive Newton
        // derivative is bounded away from0; no dimensional power is formed.
        // Circular/step/inward outputs stay within one k of an operand.
        // The remaining edge profiles call at most four smin/smax stages,
        // each deviating by at most s/4, with s clamped to k/2.
        return scalar_bound(
            rounded_bound(maximum + 2.0 * k),
            at,
            "profiled Boolean field",
        );
    }
    // Standard profiles form h in[0,1]; L2/L3/L8 subtract at most k/4,
    // sharp uses a convex mix and k*hp*(1-hp), and chamfer forms
    // (a+b-k)/2. Smoothed chamfer adds at most s/4 to that stage.
    let extra = if (profile + 0.5) as i32 == 1 && smoothing > 0.001 {
        s * 0.25
    } else {
        0.0
    };
    scalar_bound(
        rounded_bound(maximum + k * 0.5 + extra),
        at,
        "Boolean field",
    )
}
