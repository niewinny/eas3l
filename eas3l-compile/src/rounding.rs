//! Directed f64 → f32 rounding for conservative geometric bounds.
//!
//! A nearest-even cast can move a lower bound up or an upper bound down.
//! At large world coordinates one f32 ULP can exceed Chisel's fixed AABB
//! padding, so bounds used for culling must be rounded outward explicitly.

/// Round a lower bound down to an f32 that is no greater than `value`.
#[inline]
#[must_use]
pub fn floor_to_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if (rounded as f64) > value {
        next_down_f32(rounded)
    } else {
        rounded
    }
}

/// Round an upper bound up to an f32 that is no less than `value`.
#[inline]
#[must_use]
pub fn ceil_to_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if (rounded as f64) < value {
        next_up_f32(rounded)
    } else {
        rounded
    }
}

/// One ULP toward positive infinity.
#[inline]
fn next_up_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    let bits = value.to_bits();
    f32::from_bits(if value > 0.0 { bits + 1 } else { bits - 1 })
}

/// One ULP toward negative infinity.
#[inline]
fn next_down_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f32::from_bits(1);
    }
    let bits = value.to_bits();
    f32::from_bits(if value > 0.0 { bits - 1 } else { bits + 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_casts_never_cross_the_true_bound() {
        for value in [
            -1.0e20,
            -1_000_000.01,
            -1.000_000_01,
            -f64::from(f32::MIN_POSITIVE) * 0.5,
            0.0,
            f64::from(f32::MIN_POSITIVE) * 0.5,
            1.000_000_01,
            1_000_000.01,
            1.0e20,
        ] {
            assert!(
                f64::from(floor_to_f32(value)) <= value,
                "lower bound rounded inward for {value}",
            );
            assert!(
                f64::from(ceil_to_f32(value)) >= value,
                "upper bound rounded inward for {value}",
            );
        }
    }

    #[test]
    fn large_coordinate_fraction_steps_outward_by_one_ulp() {
        let value = 1_000_000.01f64;
        assert_eq!(value as f32, 1_000_000.0);
        assert_eq!(floor_to_f32(value), 1_000_000.0);
        assert!(ceil_to_f32(value) > 1_000_000.0);
    }
}
