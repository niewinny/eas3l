use super::{
    invalid, scalar, vector, BoundaryRegion, DistanceGuarantee, Program2, Result2, RigidPlaneFrame,
    Vec3,
};
use std::sync::Arc;

/// Lift a planar value through the reference extrusion's slab and rounded caps.
///
/// The slab extends from `offset` to `offset + depth`. Callers validate the
/// parameters and query coordinates before using this arithmetic helper. It
/// preserves the reference evaluator's signed-infinity pass-through; that is
/// not an emptiness test or a substitute for checked-VM result validation.
#[inline]
pub fn extrusion_distance(
    phi: f64,
    normal_coordinate: f64,
    depth: f64,
    offset: f64,
    cap_rounding: f64,
) -> f64 {
    if phi.is_infinite() {
        return phi;
    }
    let r = cap_rounding;
    let a = phi + r;
    let b = (normal_coordinate - offset - depth / 2.0).abs() - depth / 2.0 + r;
    a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0) - r
}

/// Validated, immutable slab parameters in the same units as the planar field.
///
/// The rims take an edge profile as a Chisel shape's Cap Rounding does (`cap_profile`,
/// Chisel's profile number, with its `cap_smooth`). Round, the default, is the exact
/// reference arithmetic above; any other is the Chisel extrude tail
/// (`primitives::extrude_2d_with_rounding`, the WGSL `extrude2DWithRounding`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ExtrusionParameters {
    depth: f64,
    offset: f64,
    cap_rounding: f64,
    cap_profile: f64,
    cap_smooth: f64,
}

impl ExtrusionParameters {
    pub fn new(depth: f64, offset: f64, cap_rounding: f64) -> Result2<Self> {
        scalar(depth, "depth")?;
        scalar(offset, "offset")?;
        scalar(cap_rounding, "cap_rounding")?;
        if depth <= 0.0 || cap_rounding < 0.0 || cap_rounding > depth / 2.0 {
            return Err(invalid(
                "positive depth and cap rounding within half depth required",
            ));
        }
        Ok(Self {
            depth,
            offset,
            cap_rounding,
            cap_profile: 0.0,
            cap_smooth: 0.0,
        })
    }

    /// The same slab with its rims shaped by `profile` (a Chisel profile number) and its
    /// `smooth`, in the slab's units. Rims with no rounding have no shape, and Round
    /// takes no Smooth: both are dropped there, so the slab stays the reference one.
    pub fn with_cap_profile(self, profile: u32, smooth: f64) -> Result2<Self> {
        scalar(smooth, "cap_smooth")?;
        if !eas3l_schema::booleans::is_profile_number(profile) || smooth < 0.0 {
            return Err(invalid(
                "cap profile must be a Chisel edge profile and its smooth nonnegative",
            ));
        }
        if self.cap_rounding == 0.0 || profile == 0 {
            return Ok(self);
        }
        Ok(Self {
            cap_profile: f64::from(profile),
            cap_smooth: smooth,
            ..self
        })
    }

    /// The rims' Chisel profile number: 0 (Round) unless they are rounded and shaped.
    pub fn cap_profile(self) -> f64 {
        self.cap_profile
    }

    /// The Smooth of the rims' profile, in the slab's units; 0 for a Round slab.
    pub fn cap_smooth(self) -> f64 {
        self.cap_smooth
    }

    pub fn depth(self) -> f64 {
        self.depth
    }

    pub fn offset(self) -> f64 {
        self.offset
    }

    pub fn cap_rounding(self) -> f64 {
        self.cap_rounding
    }

    /// Apply the reference arithmetic. The caller validates `phi`, the query
    /// coordinate and the result according to its own evaluation contract.
    pub fn evaluate(self, phi: f64, normal_coordinate: f64) -> f64 {
        if self.cap_profile == 0.0 {
            return extrusion_distance(
                phi,
                normal_coordinate,
                self.depth,
                self.offset,
                self.cap_rounding,
            );
        }
        if phi.is_infinite() {
            return phi;
        }
        let half = self.depth / 2.0;
        crate::primitives::extrude_2d_with_rounding(
            phi,
            normal_coordinate - self.offset - half,
            half,
            self.cap_rounding,
            self.cap_profile,
            self.cap_smooth,
        )
    }
}

#[derive(Clone, Debug)]
pub struct Extrusion2 {
    pub program: Arc<Program2>,
    pub exact_region: Option<Arc<BoundaryRegion>>,
    pub frame: RigidPlaneFrame,
    pub depth: f64,
    pub offset: f64,
    pub cap_rounding: f64,
}
impl Extrusion2 {
    pub fn new(
        program: Arc<Program2>,
        exact_region: Option<Arc<BoundaryRegion>>,
        frame: RigidPlaneFrame,
        depth: f64,
        offset: f64,
        cap_rounding: f64,
    ) -> Result2<Self> {
        ExtrusionParameters::new(depth, offset, cap_rounding)?;
        RigidPlaneFrame::new(frame.origin, frame.x_axis, frame.y_axis)?;
        Ok(Self {
            program,
            exact_region,
            frame,
            depth,
            offset,
            cap_rounding,
        })
    }
    pub fn guarantee(&self) -> DistanceGuarantee {
        if self.cap_rounding != 0.0 {
            DistanceGuarantee::DistanceBound
        } else if self.exact_region.is_some() {
            DistanceGuarantee::ExactDistance
        } else {
            self.program.guarantee()
        }
    }
    pub fn evaluate_local(&self, point: Vec3) -> Result2<f64> {
        let [u, v, w] = vector(point, "solid query")?;
        let d = if let Some(region) = &self.exact_region {
            region.evaluate([u, v])?
        } else {
            self.program.evaluate([u, v])?
        };
        Ok(extrusion_distance(
            d,
            w,
            self.depth,
            self.offset,
            self.cap_rounding,
        ))
    }
    pub fn evaluate_world(&self, p: Vec3) -> Result2<f64> {
        self.evaluate_local(self.frame.to_local(p)?)
    }
    pub fn evaluate_many(&self, points: &[Vec3]) -> Result2<Vec<f64>> {
        points.iter().map(|&p| self.evaluate_world(p)).collect()
    }
}

#[cfg(test)]
mod cap_profile_tests {
    use super::*;

    /// Every profile number a rim takes, the gap left out.
    const PROFILES: [u32; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 32, 37, 63];

    fn grid() -> Vec<(f64, f64)> {
        let mut points = Vec::new();
        for i in -12..=12 {
            for j in -12..=12 {
                points.push((f64::from(i) * 0.21, f64::from(j) * 0.19 + 0.3));
            }
        }
        points
    }

    #[test]
    fn a_round_rim_is_the_reference_slab_bit_for_bit() {
        let slab = ExtrusionParameters::new(2.0, -1.0, 0.4).unwrap();
        let round = slab.with_cap_profile(0, 0.3).unwrap();
        assert_eq!(round, slab, "Round takes no Smooth");
        for (phi, z) in grid() {
            assert_eq!(
                round.evaluate(phi, z).to_bits(),
                extrusion_distance(phi, z, 2.0, -1.0, 0.4).to_bits()
            );
        }
    }

    #[test]
    fn a_shaped_rim_is_chisels_extrude_tail_about_the_slab_centre() {
        let slab = ExtrusionParameters::new(2.0, 0.5, 0.4).unwrap();
        for profile in PROFILES[1..].iter().copied() {
            for smooth in [0.0, 0.08] {
                let shaped = slab.with_cap_profile(profile, smooth).unwrap();
                assert_eq!(shaped.cap_profile(), f64::from(profile));
                assert_eq!(shaped.cap_smooth(), smooth);
                for (phi, z) in grid() {
                    let expected = crate::primitives::extrude_2d_with_rounding(
                        phi,
                        z - 0.5 - 1.0,
                        1.0,
                        0.4,
                        f64::from(profile),
                        smooth,
                    );
                    assert_eq!(shaped.evaluate(phi, z).to_bits(), expected.to_bits());
                }
                // Far from the rims every unsmoothed shape is the slab itself (a Smooth
                // softens the field inside too, as on any Chisel shape's chamfer).
                if smooth == 0.0 {
                    let inside = shaped.evaluate(-0.6, 1.5);
                    let above = shaped.evaluate(-3.0, 3.25);
                    assert!((inside + 0.6).abs() < 1e-12, "{profile}: {inside}");
                    assert!((above - 0.75).abs() < 1e-12, "{profile}: {above}");
                }
            }
        }
    }

    #[test]
    fn a_sharp_slab_drops_its_shape_and_bad_shapes_are_refused() {
        let sharp = ExtrusionParameters::new(2.0, 0.0, 0.0).unwrap();
        assert_eq!(sharp.with_cap_profile(1, 0.2).unwrap(), sharp);
        let slab = ExtrusionParameters::new(2.0, 0.0, 0.5).unwrap();
        for bad in [14, 20, 31, 64, 1000] {
            assert!(slab.with_cap_profile(bad, 0.0).is_err(), "{bad}");
        }
        assert!(slab.with_cap_profile(1, -0.1).is_err());
        assert!(slab.with_cap_profile(1, f64::NAN).is_err());
        assert!(slab.with_cap_profile(1, f64::INFINITY).is_err());
        assert_eq!(slab.evaluate(f64::NEG_INFINITY, 0.0), f64::NEG_INFINITY);
        assert_eq!(
            slab.with_cap_profile(37, 0.1)
                .unwrap()
                .evaluate(f64::INFINITY, 0.0),
            f64::INFINITY
        );
    }

    /// The GPU admission bounds a lifted value by `2 (|phi| + r + s + |z| + |offset| +
    /// depth + r + s) + r + s` (`eas3l-wgsl` `admission::profile::lift`, the Smooth
    /// added to the rounding): every shape stays inside it.
    #[test]
    fn every_shape_stays_inside_the_admission_bound() {
        let slab = ExtrusionParameters::new(2.0, -1.0, 0.9).unwrap();
        for profile in PROFILES {
            for smooth in [0.0, 0.3, 1.5] {
                let shaped = slab.with_cap_profile(profile, smooth).unwrap();
                let cap = shaped.cap_rounding() + shaped.cap_smooth();
                for (phi, z) in grid() {
                    let (phi, z) = (phi * 7.0, z * 5.0);
                    let value = shaped.evaluate(phi, z);
                    let a = phi.abs() + cap;
                    let b = z.abs() + 1.0 + 2.0 + cap;
                    assert!(
                        value.is_finite() && value.abs() <= 2.0 * (a + b) + cap,
                        "profile {profile} smooth {smooth} at ({phi}, {z}): {value}"
                    );
                }
            }
        }
    }
}
