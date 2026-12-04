//! Implicit threaded part: a helical thread with 45° bevelled ends, no head.
//!
//! The host passes three parameter pairs: (core radius, thread depth),
//! (signed pitch, length), (bevel, thread profile). Profiles 0..2 are
//! triangle/trapezoid/sinusoid; a negative pitch is a left-handed thread.
//! [`screw_rows_f64`] validates them once and packs two vec4 rows (the SSBO
//! is shared with curve data): (core radius, depth, 1/signed pitch, thread
//! phase at the centre), (half length, bevel plane, 1/Lipschitz bound,
//! profile). The part is centred on its bounding box; the thread phase is
//! measured from its lower end.

use super::sd_box;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

/// Validate the parameters and pack the constant descriptor once, before
/// evaluation. Every derived value an evaluator divides by or scales with
/// stays a normal f32, so no valid descriptor can collapse into a zero skin.
#[must_use]
pub fn screw_rows_f64(pairs: &[[f64; 2]]) -> Option<Vec<[f64; 4]>> {
    let &[[core, depth], [pitch, length], [bevel, profile]] = pairs else {
        return None;
    };
    if pairs
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || !(*v as f32).is_finite())
        || !(core > 0.0 && depth >= 0.0 && pitch != 0.0 && length > 0.0 && bevel >= 0.0)
        || ![0.0, 1.0, 2.0].contains(&profile)
    {
        return None;
    }
    let half = 0.5 * length;
    let crest = core + depth;
    // `H` bounds the derivative of the periodic profile (2 / 4 / pi).
    let slope = [2.0, 4.0, PI][profile as usize];
    let dz = depth * slope / pitch.abs();
    let dt = depth * slope / (PI * core);
    let lip = (1.0 + dz * dz + dt * dt)
        .sqrt()
        .max(1.0 + 2.0 * depth / core);
    // The bevel cone r + |z| = plane; an oversized bevel stops at a bicone.
    let plane = crest + half - bevel.min(crest).min(half);
    let rows = vec![
        [core, depth, 1.0 / pitch, (half / pitch).rem_euclid(1.0)],
        [half, plane, 1.0 / lip, profile],
    ];
    let normal = [core, rows[0][2], half, rows[1][2]];
    if rows.iter().flatten().any(|v| !(*v as f32).is_finite())
        || !normal.iter().all(|v| (*v as f32).is_normal())
    {
        return None;
    }
    Some(rows)
}

/// A globally 1-Lipschitz field, with the analytic helical zero surface.
///
/// The naive radial helical field `b = r-core-depth*h(phase)` has an angular
/// derivative singular at the axis. Let `a = r-core` and return `min(a,b/L)`.
/// For `r <= core/2`, `a` wins because `(core-r)*(L-1) >= depth`; outside
/// that disk `|grad(b)| <= sqrt(1+(depth*H/pitch)^2+(depth*H/(pi*core))^2)`.
/// Thus `L=max(1+2*depth/core, that bound)` proves global continuity and unit
/// Lipschitz without changing any zero or introducing an interior zero skin.
/// The end planes and the bevel cone `(r+|z|-k)/sqrt(2)` are unit-Lipschitz
/// too. The final exact bbox distance enforces the scene culling fidelity
/// outside the bbox.
#[must_use]
pub fn sd_screw(p: [f64; 3], half: [f64; 3], rows: &[[f64; 4]]) -> f64 {
    let &[[core, depth, inv_pitch, phase0], [half_length, bevel, inv_lip, profile]] = rows else {
        return 1e10;
    };
    let r = p[0].hypot(p[1]);
    let mut radial = r - core;
    // The root cylinder wins throughout this disk. Skipping atan2 also
    // avoids evaluating its indeterminate value at the axis itself.
    if depth > 0.0 && r > core * 0.5 {
        let phase = p[2] * inv_pitch + phase0 - p[1].atan2(p[0]) / TAU;
        let q = (phase - (phase + 0.5).floor()).abs();
        let h = match profile as u32 {
            0 => 1.0 - 2.0 * q,
            1 => ((0.375 - q) * 4.0).clamp(0.0, 1.0),
            _ => (1.0 + (TAU * q).cos()) * 0.5,
        };
        radial = radial.min((r - core - depth * h) * inv_lip);
    }
    let z = p[2].abs();
    radial
        .max(z - half_length)
        .max((r + z - bevel) * FRAC_1_SQRT_2)
        .max(sd_box(p, half, 0.0, 0.0, 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    const HALF: [f64; 3] = [1.0, 1.0, 1.5];

    fn packed(depth: f64, pitch: f64, bevel: f64, profile: u32) -> Vec<[f64; 4]> {
        screw_rows_f64(&[[0.8, depth], [pitch, 3.0], [bevel, f64::from(profile)]]).unwrap()
    }

    fn thread(profile: u32, q: f64) -> f64 {
        match profile {
            0 => 1.0 - 2.0 * q,
            1 => ((0.375 - q) * 4.0).clamp(0.0, 1.0),
            _ => (1.0 + (TAU * q).cos()) / 2.0,
        }
    }

    #[test]
    fn helical_surface_is_continuous_at_the_angular_seam_and_axis() {
        for profile in 0..3 {
            let data = packed(0.2, 0.6, 0.0, profile);
            for i in 1..40 {
                let z = -1.5 + 3.0 * f64::from(i) / 40.0;
                let a = sd_screw([-0.9, 1e-8, z], HALF, &data);
                let b = sd_screw([-0.9, -1e-8, z], HALF, &data);
                assert!((a - b).abs() < 2.1e-8);
                let a = sd_screw([1e-8, 0.0, z], HALF, &data);
                let b = sd_screw([-1e-8, 0.0, z], HALF, &data);
                assert!(a < 0.0 && b < 0.0 && (a - b).abs() < 2.1e-8);
            }
        }
    }

    #[test]
    fn threads_have_the_analytic_profile_zero_and_reverse_handedness() {
        for profile in 0..3 {
            for pitch in [0.6, -0.45] {
                let data = packed(0.2, pitch, 0.0, profile);
                let mirrored = packed(0.2, -pitch, 0.0, profile);
                for i in 0..32 {
                    let theta = TAU * f64::from(i) / 32.0;
                    let z = -0.3;
                    // The phase starts at the lower end, half the length below.
                    let phase = (z + 1.5) / pitch - theta / TAU;
                    let r = 0.8 + 0.2 * thread(profile, (phase - (phase + 0.5).floor()).abs());
                    let p = [r * theta.cos(), r * theta.sin(), z];
                    assert!(sd_screw(p, HALF, &data).abs() < 1e-12);
                    let (x, y) = (0.91 * theta.cos(), 0.91 * theta.sin());
                    let a = sd_screw([x, y, z], HALF, &data);
                    let b = sd_screw([x, -y, z], HALF, &mirrored);
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn thread_phase_is_anchored_at_the_lower_end_for_any_length() {
        let reference = packed(0.2, 0.6, 0.0, 0);
        for length in [3.0, 2.2, 0.7] {
            let data = screw_rows_f64(&[[0.8, 0.2], [0.6, length], [0.0, 0.0]]).unwrap();
            let half = [1.0, 1.0, length / 2.0];
            for i in 0..16 {
                let theta = TAU * f64::from(i) / 16.0;
                let p = [0.9 * theta.cos(), 0.9 * theta.sin(), 0.25 - length / 2.0];
                let q = [p[0], p[1], 0.25 - 1.5];
                let expected = sd_screw(q, HALF, &reference);
                assert!((sd_screw(p, half, &data) - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn bevel_chamfers_both_ends_at_forty_five_degrees() {
        // A thread depth of zero leaves the exact bevelled cylinder.
        let data = screw_rows_f64(&[[1.0, 0.0], [0.6, 3.0], [0.2, 0.0]]).unwrap();
        for z in [1.45, -1.45] {
            assert!(sd_screw([0.85, 0.0, z], HALF, &data).abs() < 1e-12);
            let outside = sd_screw([0.0, 0.9, z], HALF, &data);
            assert!((outside - 0.05 * FRAC_1_SQRT_2).abs() < 1e-12);
            assert!((sd_screw([0.75, 0.0, z], HALF, &data) + 0.05).abs() < 1e-12);
        }
        let sharp = screw_rows_f64(&[[1.0, 0.0], [0.6, 3.0], [0.0, 0.0]]).unwrap();
        assert!(sd_screw([0.99, 0.0, 1.49], HALF, &sharp) < 0.0);
        // An oversized bevel is clamped to a bicone, never past the axis.
        let bicone = screw_rows_f64(&[[1.0, 0.0], [0.6, 3.0], [9.0, 0.0]]).unwrap();
        assert!(sd_screw([0.0, 0.0, 1.49], HALF, &bicone) < 0.0);
        assert!(sd_screw([0.5, 0.0, 1.2], HALF, &bicone) > 0.0);
    }

    #[test]
    fn every_profile_and_bevel_is_globally_one_lipschitz() {
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32 as f64) / f64::from(u32::MAX)
        };
        for profile in 0..3 {
            for depth in [0.0, 0.2, 0.5] {
                for pitch in [0.08, 0.6, -0.9] {
                    for bevel in [0.0, 0.2, 5.0] {
                        let data = packed(depth, pitch, bevel, profile);
                        for _ in 0..400 {
                            let p = [next() * 4.0 - 2.0, next() * 4.0 - 2.0, next() * 4.0 - 2.0];
                            let q = [
                                p[0] + (next() - 0.5) * 0.02,
                                p[1] + (next() - 0.5) * 0.02,
                                p[2] + (next() - 0.5) * 0.02,
                            ];
                            let delta = (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>().sqrt();
                            assert!(
                                (sd_screw(p, HALF, &data) - sd_screw(q, HALF, &data)).abs()
                                    <= delta + 1e-12
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_or_unrepresentable_parameters_are_rejected() {
        assert!(screw_rows_f64(&[]).is_none());
        assert!(screw_rows_f64(&[[0.8, 0.2], [0.6, 3.0]]).is_none());
        assert!(screw_rows_f64(&[[0.8, 0.2], [0.6, 3.0], [0.0, 0.0], [0.0, 0.0]]).is_none());
        for pairs in [
            [[0.0, 0.2], [0.6, 3.0], [0.0, 0.0]],
            [[0.8, -0.1], [0.6, 3.0], [0.0, 0.0]],
            [[0.8, 0.2], [0.0, 3.0], [0.0, 0.0]],
            [[0.8, 0.2], [0.6, 0.0], [0.0, 0.0]],
            [[0.8, 0.2], [0.6, 3.0], [-0.1, 0.0]],
            [[0.8, 0.2], [0.6, 3.0], [0.0, 3.0]],
            [[0.8, 0.2], [0.6, 3.0], [0.0, 1.5]],
            [[0.8, f64::NAN], [0.6, 3.0], [0.0, 0.0]],
            // Overflows the bevel plane, underflows 1/pitch or 1/L in f32.
            [[3e38, 3e38], [0.6, 3.0], [0.0, 0.0]],
            [[0.8, 0.2], [1e-300, 3.0], [0.0, 0.0]],
            [[1.0, 1e30], [1e-30, 3.0], [0.0, 0.0]],
        ] {
            assert!(screw_rows_f64(&pairs).is_none(), "{pairs:?}");
        }
        assert!(screw_rows_f64(&[[1e-6, 1e-7], [-1e-6, 2e-6], [1e-7, 2.0]]).is_some());
    }

    #[test]
    fn malformed_descriptors_are_void_and_bounded_outside() {
        assert_eq!(sd_screw([0.0; 3], HALF, &[]), 1e10);
        let data = packed(0.2, 0.6, 0.2, 2);
        for p in [[3.0, 0.0, 0.0], [3.0, 4.0, 5.0], [0.0, 0.0, -3.0]] {
            assert!(sd_screw(p, HALF, &data) >= sd_box(p, HALF, 0.0, 0.0, 0.0));
        }
    }
}
