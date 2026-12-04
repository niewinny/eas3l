//! Finite-support inward profiles and counted terraces, shared by joins and edges.
//!
//! Every branch is translation equivariant and monotone in both operands. Its
//! two nonnegative partials add to one, preserving a 1-Lipschitz input field.

use crate::math_helpers::{smax, smin};

#[inline]
#[must_use]
pub fn is_custom_profile(profile: f64) -> bool {
    eas3l_schema::booleans::is_extended_profile(profile)
}

/// Inward Lp contour, evaluated along the diagonal. Its nonnegative partials
/// add to one. Newton starts above the root and converges without a search.
#[inline]
fn inward_root<const AUTHORING: bool>(d: f64, power: u32) -> f64 {
    if power == 2 {
        return ((2.0 - d * d).max(0.0).sqrt() - d) * 0.5;
    }
    if power == 4 {
        if AUTHORING {
            return ((8.0 * (1.0 + d.powf(4.0))).sqrt() - 3.0 * d * d)
                .max(0.0)
                .sqrt()
                * 0.5
                - d * 0.5;
        }
        let d2 = d * d;
        return (((8.0 + 8.0 * d2 * d2).sqrt() - 3.0 * d2) * 0.25)
            .max(0.0)
            .sqrt()
            - d * 0.5;
    }
    let mut t = 1.0 - d;
    for _ in 0..5 {
        let a = t + d;
        if AUTHORING {
            t -= (t.powf(f64::from(power)) + a.powf(f64::from(power)) - 1.0)
                / (f64::from(power)
                    * (t.powf(f64::from(power - 1)) + a.powf(f64::from(power - 1))));
            t = t.max(0.0);
            continue;
        }
        let (tp, ap) = if power == 3 {
            (t * t, a * a)
        } else {
            let t2 = t * t;
            let a2 = a * a;
            (t2 * t2 * t2 * t, a2 * a2 * a2 * a)
        };
        t -= (tp * t + ap * a - 1.0) / (f64::from(power) * (tp + ap));
    }
    t.max(0.0)
}

#[inline]
fn inward_min<const AUTHORING: bool>(x: f64, y: f64, k: f64, profile: u32, smooth: f64) -> f64 {
    let lo = x.min(y);
    let hi = x.max(y);
    let d = hi - lo;
    let raw = if profile == 13 {
        (x + y - k) * 0.5
    } else if d >= k {
        hi - k
    } else {
        let power = match profile {
            9 => 2,
            10 => 4,
            11 => 3,
            _ => 8,
        };
        lo - k * inward_root::<AUTHORING>(d / k, power)
    };
    profile_smin::<AUTHORING>(lo, raw, smooth.max(0.0).min(k * 0.5))
}
#[inline]
fn profile_smin<const AUTHORING: bool>(a: f64, b: f64, k: f64) -> f64 {
    if !AUTHORING {
        return smin(a, b, k);
    }
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}
#[inline]
fn profile_smax<const AUTHORING: bool>(a: f64, b: f64, k: f64) -> f64 {
    if !AUTHORING {
        return smax(a, b, k);
    }
    -profile_smin::<true>(-a, -b, k)
}

#[inline]
fn counted_steps_min(x: f64, y: f64, k: f64, count: u32, inward: bool, smooth: f64) -> f64 {
    let lo = x.min(y);
    let h = k / f64::from(2 * count + 1);
    let d = (x - y).abs();
    let mut triangle = (d.rem_euclid(2.0 * h) - h).abs();
    if !inward {
        return lo.min((x + y - k + triangle) * 0.5);
    }
    let s = smooth.max(0.0).min(h * 0.5);
    if s > 0.0 {
        if triangle < s {
            triangle = triangle * triangle / (2.0 * s) + s * 0.5;
        } else if triangle > h - s {
            let v = h - triangle;
            triangle = h - (v * v / (2.0 * s) + s * 0.5);
        }
    }
    // The rounded triangular fold already smooths the last knee onto lo.
    // A second smooth-min would depress an entire coincident outer tread.
    lo.min((x + y - k - triangle) * 0.5)
}

/// A min-type profile. The circle equations define the exact zero contours;
/// evaluating along the diagonal keeps derivatives conservative for arbitrary
/// input-field normals. Smooth rounds the outward arc and shoulder knees.
/// Smooth eases the inward circle toward Soft, removing its curvature knee.
#[inline]
#[must_use]
pub fn profile_min(x: f64, y: f64, k: f64, profile: f64, smooth: f64) -> f64 {
    profile_min_impl::<false>(x, y, k, profile, smooth)
}

/// Source construction uses the established authored expression order. Its
/// finite-difference cubic fits amplify one-ULP scalar changes into different
/// f32 packed rows, so this arithmetic contract is separate from field-query
/// arithmetic. Both policies share the equations; const specialization removes
/// authoring-only powf/root/blend work from ordinary field evaluation.
#[inline]
#[must_use]
pub fn profile_min_authoring(x: f64, y: f64, k: f64, profile: f64, smooth: f64) -> f64 {
    profile_min_impl::<true>(x, y, k, profile, smooth)
}
#[inline]
fn profile_min_impl<const AUTHORING: bool>(
    x: f64,
    y: f64,
    k: f64,
    profile: f64,
    smooth: f64,
) -> f64 {
    let lo = x.min(y);
    if k < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return lo;
    }
    let hi = x.max(y);
    let difference = hi - lo;
    let sm = smooth.max(0.0).min(k * 0.5);
    let p = (profile + 0.5) as u32;
    if (9..=13).contains(&p) {
        return inward_min::<AUTHORING>(x, y, k, p, smooth);
    }
    if let Some((count, inward)) = eas3l_schema::booleans::counted_steps(profile) {
        return counted_steps_min(x, y, k, count, inward, smooth);
    }
    if p == 5 {
        if difference >= k {
            return lo;
        }
        let root = (2.0 * k * k - difference * difference).max(0.0).sqrt();
        let circle = lo.min((x + y - 2.0 * k + root) * 0.5);
        let h = 1.0 - difference / k;
        let soft = lo - k * h * h * h / 6.0;
        let t = 2.0 * sm / k;
        return circle * (1.0 - t) + soft * t;
    }
    if p == 6 {
        let circle = if difference >= k {
            hi - k
        } else {
            let root = (2.0 * k * k - difference * difference).max(0.0).sqrt();
            (x + y - root) * 0.5
        };
        return profile_smin::<AUTHORING>(lo, circle, sm);
    }
    let lo_s = profile_smin::<AUTHORING>(x, y, sm);
    let hi_s = profile_smax::<AUTHORING>(x, y, sm);
    if p == 7 {
        let shoulder = profile_smax::<AUTHORING>(hi_s - k, lo_s - k * 0.5, sm);
        return profile_smin::<AUTHORING>(lo_s, shoulder, sm);
    }
    if p == 8 {
        return profile_smin::<AUTHORING>(lo_s, hi_s - k, sm);
    }
    lo
}

/// Reflected min profile, applied to original signed face distances. Keeping
/// signed inputs is essential: the inward shoulders can reach beyond the
/// positive quadrant of the old rounded core.
#[inline]
#[must_use]
pub fn profile_max(a: f64, b: f64, k: f64, profile: f64, smooth: f64) -> f64 {
    -profile_min(-a, -b, k, profile, smooth)
}

#[cfg(test)]
#[path = "profiles/authoring_tests.rs"]
mod authoring_tests;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inward_originals_have_the_mirrored_lp_zero_contours() {
        for (profile, power) in [(9, 2), (10, 4), (11, 3), (12, 8), (13, 1)] {
            for i in 0..=100 {
                let x = f64::from(i) / 100.0;
                let y = (1.0 - x.powi(power)).max(0.0).powf(1.0 / f64::from(power));
                assert!(
                    profile_min(x, y, 1.0, f64::from(profile), 0.0).abs() < 1e-9,
                    "profile {profile} at {x}, {y}"
                );
            }
            assert_ne!(
                profile_min(1.0, 0.0, 1.0, f64::from(profile), 0.0),
                profile_min(1.0, 0.0, 1.0, f64::from(profile), 0.2),
                "every In profile uses extra smoothing"
            );
        }
    }

    #[test]
    fn counted_steps_preserve_each_terrace_and_have_local_smoothed_legs() {
        for count in 1..=16 {
            let out = f64::from(32 + 2 * (count - 1));
            let inward = out + 1.0;
            let h = 1.0 / f64::from(2 * count + 1);
            assert_ne!(
                profile_min(0.0, 0.0, 1.0, out, 0.0),
                profile_min(0.0, 0.0, 1.0, inward, 0.0)
            );
            for i in 0..=2 * count {
                let a = (f64::from(i) + 0.25) * h;
                let b = (f64::from(i) + 0.75) * h;
                let f = |d, p, s| profile_min(d, 0.0, 1.0, p, s);
                let slope = (f(b, out, 0.0) - f(a, out, 0.0)) / (b - a);
                assert!((slope - f64::from(i % 2)).abs() < 1e-12);
                assert_eq!(f(a, out, 0.0), f(a, out, 100.0));
            }
            for smooth in [0.0, h * 0.1, h * 0.5, 100.0] {
                let s = smooth.min(h * 0.5);
                for d in [1.0 + 2.0 * s + h * 0.01, 1.0 + h, 10.0] {
                    assert!(profile_min(d, 0.0, 1.0, inward, smooth).abs() < 1e-14);
                }
                if s > 0.0 {
                    let d = h * 0.99;
                    assert_ne!(
                        profile_min(d, 0.0, 1.0, inward, 0.0),
                        profile_min(d, 0.0, 1.0, inward, smooth)
                    );
                }
            }
        }
    }

    #[test]
    fn counted_in_smoothing_remains_active_at_millimetre_widths() {
        for k in [0.004_f64, 0.0004] {
            for count in [1_u32, 4, 16] {
                let profile = f64::from(33 + 2 * (count - 1));
                let pitch = k / f64::from(2 * count + 1);
                for fraction in [0.1, 0.5] {
                    let smooth = pitch * fraction;
                    let hard = profile_min(pitch, 0.0, k, profile, 0.0);
                    let softened = profile_min(pitch, 0.0, k, profile, smooth);
                    assert!(softened < hard, "k{k} count{count} smooth{smooth}");
                    assert!((softened - hard + smooth * 0.25).abs() < k * 1e-12);
                    assert!(
                        profile_min(k + 2.0 * smooth, 0.0, k, profile, smooth).abs() < k * 1e-12,
                        "small-scale smoothing must keep compact support"
                    );
                }
            }
        }
    }

    #[test]
    fn inward_and_counted_fields_are_conservative_and_translation_equivariant() {
        let eps = 1e-7;
        for profile in (9..=13).chain(32..=63) {
            for smooth in [0.0, 0.01, 0.2, 100.0] {
                for i in -100..=100 {
                    let x = f64::from(i) * 0.0123;
                    let y = 0.071;
                    let f = |a, b| profile_min(a, b, 0.5, f64::from(profile), smooth);
                    let gx = (f(x + eps, y) - f(x - eps, y)) / (2.0 * eps);
                    let gy = (f(x, y + eps) - f(x, y - eps)) / (2.0 * eps);
                    assert!(gx >= -1e-7 && gy >= -1e-7, "{profile}: {gx}, {gy}");
                    assert!((gx + gy - 1.0).abs() < 1e-7, "{profile}: {gx}, {gy}");
                    assert!((f(x + 0.19, y + 0.19) - f(x, y) - 0.19).abs() < 1e-13);
                    assert_eq!(profile_min(x, y, 0.0, f64::from(profile), smooth), x.min(y));
                }
            }
        }
    }

    #[test]
    fn circular_profiles_have_their_true_arc_zero_sets() {
        let k = 0.7;
        for i in 0..=40 {
            let angle = std::f64::consts::FRAC_PI_2 * f64::from(i) / 40.0;
            let (s, c) = angle.sin_cos();
            assert!(profile_min(k * (1.0 - c), k * (1.0 - s), k, 5.0, 0.0).abs() < 1e-14);
            assert!(profile_min(k * c, k * s, k, 6.0, 0.0).abs() < 1e-14);
        }
    }

    #[test]
    fn profiles_are_local_monotone_and_translation_equivariant() {
        let h = 1e-6;
        for p in 5..=8 {
            for smooth in [0.0, 0.07, 0.5, 10.0] {
                for i in -100..=100 {
                    let x = f64::from(i) * 0.025;
                    let y = 0.13;
                    let f = |a, b| profile_min(a, b, 0.5, f64::from(p), smooth);
                    let gx = (f(x + h, y) - f(x - h, y)) / (2.0 * h);
                    let gy = (f(x, y + h) - f(x, y - h)) / (2.0 * h);
                    assert!(
                        gx >= -1e-8 && gy >= -1e-8,
                        "p={p} s={smooth} x={x}: {gx}, {gy}"
                    );
                    assert!((gx + gy - 1.0).abs() < 1e-8);
                    assert!((f(x + 0.27, y + 0.27) - f(x, y) - 0.27).abs() < 1e-14);
                    assert_eq!(profile_min(x, y, 0.0, f64::from(p), smooth), x.min(y));
                }
                assert_eq!(profile_min(-3.0, 2.0, 0.5, f64::from(p), smooth), -3.0);
                assert_eq!(profile_min(2.0, -3.0, 0.5, f64::from(p), smooth), -3.0);
            }
        }
    }

    #[test]
    fn smoothing_does_not_jump_at_the_arc_or_step_band() {
        let h = 1e-8;
        for p in 5..=8 {
            for smooth in [0.0, 0.1, 2.0] {
                for boundary in [0.0, 0.5, 1.0, 1.5] {
                    let left = profile_min(boundary - h, 0.0, 1.0, f64::from(p), smooth);
                    let right = profile_min(boundary + h, 0.0, 1.0, f64::from(p), smooth);
                    assert!((left - right).abs() <= 2.1 * h, "{p} {smooth} {boundary}");
                }
            }
        }
        assert_eq!(profile_min(0.0, 0.0, 1.0, 7.0, 0.0), -0.5);
        assert_eq!(profile_min(0.0, 0.0, 1.0, 8.0, 0.0), -1.0);
        assert_eq!(
            profile_min(0.2, 0.3, 1.0, 8.0, 0.5),
            profile_min(0.2, 0.3, 1.0, 8.0, 5.0)
        );
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;
    #[test]
    fn advertised_drop_bounds_cover_new_profiles_and_smooth_extremes() {
        for profile in (5..=13).chain(32..=63) {
            for k in [0.0001_f64, 0.003, 0.4, 2.0] {
                for smooth in [0.0, k * 0.1, k * 0.5, k * 2.0] {
                    let bound = eas3l_schema::booleans::smooth_union_drop_bound(
                        k,
                        f64::from(profile),
                        smooth,
                    );
                    for step in -200..=200 {
                        let x = f64::from(step) * k / 50.0;
                        let y = 0.17 * k;
                        let actual = x.min(y) - profile_min(x, y, k, f64::from(profile), smooth);
                        assert!(
                            actual <= bound + 1e-12,
                            "p{profile} k{k} s{smooth} x{x}: drop{actual} > bound{bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn box_and_cylinder_keep_their_unit_lipschitz_certificate() {
        // The narrowest counted treads put some samples within 1e-5 of a
        // knee. Use a local derivative step: mixing different branches on
        // separate axes is not the gradient of a piecewise-smooth field.
        let h = 1e-7;
        for profile in (5..=13).chain(32..=63) {
            for rounding in [0.0, 0.2] {
                for smooth in [0.0, 0.02, 0.1, 1.0] {
                    for x in -5..=5 {
                        for y in -5..=5 {
                            for z in -5..=5 {
                                let p = [
                                    f64::from(x) * 0.21,
                                    f64::from(y) * 0.19,
                                    f64::from(z) * 0.23,
                                ];
                                for cylinder in [false, true] {
                                    let f = |p| {
                                        if cylinder {
                                            crate::primitives::sd_cylinder(
                                                p,
                                                0.6,
                                                0.7,
                                                rounding,
                                                f64::from(profile),
                                                smooth,
                                            )
                                        } else {
                                            crate::primitives::sd_box(
                                                p,
                                                [0.6, 0.5, 0.7],
                                                rounding,
                                                f64::from(profile),
                                                smooth,
                                            )
                                        }
                                    };
                                    let mut norm = 0.0;
                                    for axis in 0..3 {
                                        let mut a = p;
                                        let mut b = p;
                                        a[axis] += h;
                                        b[axis] -= h;
                                        let derivative = (f(a) - f(b)) / (2.0 * h);
                                        norm += derivative * derivative;
                                    }
                                    assert!(norm<=1.0001,"p{profile}, smooth{smooth}, point{p:?}, cylinder{cylinder}: grad2={norm}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
