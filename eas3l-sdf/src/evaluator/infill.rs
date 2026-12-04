//! Shared periodic TPMS field used by standalone functions and solid infill.
//!
//! The analytic equation is not a signed distance. Each phase derivative is
//! bounded by 2 for Gyroid and Diamond, and by 1 for Schwarz P. Thus the
//! triangle inequality gives |grad_world f| <= c * sum(length(covector_i)),
//! even for nonuniform cells and sheared frames. Division by this GLOBAL
//! bound makes a 1-Lipschitz field; local gradient division would not.
//! The normalization also sets the values consumed by smooth booleans.
//! `ChiselProofs/Gyroid.lean` exhibits a blend whose sign changes if Gyroid
//! uses its sharp gradient bound as the scalar divisor.
//!
//! The approximate wall/offset controls use a separate nominal gradient
//! Kref = sqrt(3)/2 * Frobenius(covectors), or 1.5*k for isotropic cells.
//! This gives practical approximate dimensions without weakening marching.

use super::PrimitiveMirror;

#[inline]
pub(super) fn infill_field(
    source: f64,
    point: [f64; 3],
    frame: &PrimitiveMirror,
    wall: f64,
    shell: f64,
    offset: f64,
) -> f64 {
    let v = [
        point[0] - frame.origin[0],
        point[1] - frame.origin[1],
        point[2] - frame.origin[2],
    ];
    let mut phase = [0.0; 3];
    let mut sum_lengths = 0.0;
    let mut sum_squares = 0.0;
    for (i, axis) in frame.axes.iter().enumerate() {
        phase[i] = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
        let n2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        sum_lengths += n2.sqrt();
        sum_squares += n2;
    }
    let [x, y, z] = phase;
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();
    let f = match frame.flags {
        1 => sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz,
        2 => cx + cy + cz,
        _ => sx * cy + sy * cz + sz * cx,
    };
    let c = if frame.flags == 2 { 1.0 } else { 2.0 };
    // Degenerate/nonfinite pattern frames are empty rather than an unbounded
    // constant solid. Valid authoring frames have all three nonzero rows.
    let pattern = if !sum_lengths.is_finite() || sum_lengths <= 1.0e-12 {
        1.0e10
    } else {
        let nominal = 0.866_025_403_784_438_6 * sum_squares.sqrt();
        let g = f - offset * nominal;
        let value = match frame.flip_flags {
            1 => -g,
            2 => g,
            // A zero sheet thickness has no volume, so remove it explicitly
            // instead of leaving the zero-surface visible to ray marching.
            _ if wall <= 0.0 => return clip_infill(source, 1.0e10, shell),
            _ => g.abs() - 0.5 * wall * nominal,
        };
        value / (c * sum_lengths)
    };
    clip_infill(source, pattern, shell)
}

#[inline]
fn clip_infill(source: f64, pattern: f64, shell: f64) -> f64 {
    // max(source, min(pattern, -source-shell)) gives shell UNION infill
    // inside the source. At shell=0 this would leave a ghost source skin
    // even in empty cells, so disabled shell has its own explicit formula.
    if shell > 0.0 {
        source.max(pattern.min(-source - shell))
    } else {
        source.max(pattern)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(pattern: u32, mode: u32) -> PrimitiveMirror {
        PrimitiveMirror {
            origin: [0.0; 3],
            axes: [[2.7, 0.3, -0.2], [0.4, 4.2, 0.1], [0.2, -0.7, 6.1]],
            flags: pattern,
            flip_flags: mode,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        }
    }

    #[test]
    fn gyroid_scalar_keeps_the_smooth_union_surface() {
        let mut unit = frame(0, 2);
        unit.axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let point = [std::f64::consts::FRAC_PI_2, 0.0, 0.0];
        let field = infill_field(-2.0, point, &unit, 0.0, 0.0, 0.0);
        assert_eq!(field, 1.0 / 6.0);
        let blend = |value| crate::booleans::op_smooth_union(value, 0.125, 1.0);
        assert!(blend(field) < 0.0);
        assert!(blend(1.0 / 3.0_f64.sqrt()) > 0.0);
    }

    #[test]
    fn transformed_patterns_and_shells_are_globally_lipschitz() {
        for pattern in 0..3 {
            for mode in 0..3 {
                for shell in [0.0, 0.17] {
                    let f = frame(pattern, mode);
                    for i in 0..4000 {
                        let a = [
                            (f64::from(i) * 1.731).sin() * 2.0,
                            (f64::from(i) * 0.317).cos() * 1.7,
                            (f64::from(i) * 2.413).sin(),
                        ];
                        let b = [a[0] + 0.0013, a[1] - 0.0021, a[2] + 0.0017];
                        // Sphere source tests shell and clipping transitions,
                        // negative interiors, and pattern/host crossings.
                        let source =
                            |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.8;
                        let da = infill_field(source(a), a, &f, 0.08, shell, 0.035);
                        let db = infill_field(source(b), b, &f, 0.08, shell, 0.035);
                        let distance =
                            (0.0013_f64.powi(2) + 0.0021_f64.powi(2) + 0.0017_f64.powi(2)).sqrt();
                        assert!(
                            (da - db).abs() <= distance + 1e-12,
                            "{pattern}/{mode}/{shell}"
                        );
                        assert!(da >= source(a));
                    }
                }
            }
        }
    }

    #[test]
    fn periodic_seams_and_phase_translation_agree() {
        for pattern in 0..3 {
            let mut f = frame(pattern, 0);
            f.axes = [[3.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 7.0]];
            let p = [0.13, -0.41, 0.36];
            let d = infill_field(-10.0, p, &f, 0.08, 0.0, -0.02);
            for axis in 0..3 {
                let mut q = p;
                q[axis] += std::f64::consts::TAU / f.axes[axis][axis];
                assert!((infill_field(-10.0, q, &f, 0.08, 0.0, -0.02) - d).abs() < 1e-14);
            }
            f.origin = [0.4, -0.2, 0.9];
            let q = [p[0] + 0.4, p[1] - 0.2, p[2] + 0.9];
            assert!((infill_field(-10.0, q, &f, 0.08, 0.0, -0.02) - d).abs() < 1e-14);
        }
    }

    #[test]
    fn shell_disabled_has_no_host_skin_and_zero_sheet_is_empty() {
        let f = frame(2, 0); // cos(0)+cos(0)+cos(0)=3: empty pattern cell.
        assert!(infill_field(0.0, [0.0; 3], &f, 0.01, 0.0, 0.0) > 0.0);
        assert_eq!(infill_field(0.0, [0.0; 3], &f, 0.01, 0.1, 0.0), 0.0);
        assert!(infill_field(-0.05, [0.0; 3], &f, 0.01, 0.1, 0.0) < 0.0);
        let g = frame(0, 0); // Gyroid midsurface passes through origin.
        assert!(infill_field(-1.0, [0.0; 3], &g, 0.0, 0.0, 0.0) > 0.0);
        assert!(infill_field(-1.0, [0.0; 3], &g, 0.04, 0.0, 0.0) < 0.0);
    }

    #[test]
    fn nominal_wall_and_offset_define_the_authored_level_sets() {
        let mut f = frame(0, 0);
        f.axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // Along x at y=z=0, gyroid f=sin(x), Kref=1.5, L=6.
        let half_wall: f64 = 0.04;
        let x = (half_wall * 1.5).asin();
        assert!(infill_field(-1.0, [x, 0.0, 0.0], &f, half_wall * 2.0, 0.0, 0.0).abs() < 1e-14);
        f.flip_flags = 1;
        let x = (0.03_f64 * 1.5).asin();
        assert!(infill_field(-1.0, [x, 0.0, 0.0], &f, 0.9, 0.0, 0.03).abs() < 1e-14);
    }
}
