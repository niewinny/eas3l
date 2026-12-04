//! Which primitive fields are proven 1-Lipschitz.
//!
//! The hierarchy bake's culling proofs (`hierarchy_bake_prune.wgsl`: the
//! hard-Difference ball test and the centre-walk region mask) bound a
//! member's value over a whole node from its value at the node centre, so
//! they are sound only when EVERY primitive of the chain evaluates to a
//! 1-Lipschitz field (`|f(a) - f(b)| <= |a - b|`). `evalBasePrim` scales the
//! local field by the prim's `min_scale`, the least singular value of its
//! transform, so the world field is 1-Lipschitz exactly when the LOCAL field
//! (`evalPrimitive` / `eas3l_sdf::primitives::eval_primitive`) is; the renderer
//! keeps its separate transform check.
//!
//! `tests/prim_lipschitz.rs`
//! samples every parameter set this module calls proven. Anything not named
//! here stays out (the bake then walks its full tape, the safe default).

use crate::ir::PrimIR;
use eas3l_schema::primitives::{
    PRIM_BOX, PRIM_CAPSULE, PRIM_CONE, PRIM_CYLINDER, PRIM_OBLONG, PRIM_PRISM, PRIM_SPHERE,
    PRIM_TORUS,
};

/// The rounding / bevel profile a profile code selects. The evaluators
/// branch on thresholds (`> 3.5` circular, `> 2.5` cubic, `> 1.5` sharp,
/// `< 0.5` round, chamfer between) and one of them uses a half-open range,
/// so only codes within `1e-3` of a whole class number are classified at
/// all: an in-between code is refused rather than guessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileClass {
    Round,
    Chamfer,
    Sharp,
    Cubic,
    Circular,
}

/// The class of a profile code, or `None` for a code that is not (within
/// `1e-3`) one of the five class numbers 0..=4.
#[must_use]
pub fn profile_class(code: f32) -> Option<ProfileClass> {
    if !code.is_finite() {
        return None;
    }
    let nearest = code.round();
    if (code - nearest).abs() > 1.0e-3 {
        return None;
    }
    match nearest as i32 {
        0 => Some(ProfileClass::Round),
        1 => Some(ProfileClass::Chamfer),
        2 => Some(ProfileClass::Sharp),
        3 => Some(ProfileClass::Cubic),
        4 => Some(ProfileClass::Circular),
        _ => None,
    }
}

/// Whether the local field of an analytic primitive with these parameters
/// (the `evalPrimitive` arguments, in the record's f32 units) is proven
/// 1-Lipschitz.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analytic_field_is_1_lipschitz(
    prim_type: u32,
    rounding: f32,
    profile: f32,
    chamfer_smooth: f32,
    shape_param: f32,
    bevel: f32,
    bevel_profile: f32,
    bevel_chamfer_smooth: f32,
    half_extents: [f32; 3],
) -> bool {
    let finite = [
        rounding,
        profile,
        chamfer_smooth,
        shape_param,
        bevel,
        bevel_profile,
        bevel_chamfer_smooth,
        half_extents[0],
        half_extents[1],
        half_extents[2],
    ]
    .iter()
    .all(|v| v.is_finite());
    if !finite {
        return false;
    }
    match prim_type {
        // The historical five: exact distances (sphere, torus, capsule) and
        // the box / cylinder whose every rounding branch is an L2-or-higher
        // norm of orthogonal axis distances or a max of unit-normal chamfer
        // planes — 1-Lipschitz for any profile code.
        PRIM_SPHERE | PRIM_BOX | PRIM_CYLINDER | PRIM_TORUS | PRIM_CAPSULE => true,
        // Oblong: orthogonal walls and caps; every bevel and cap profile is
        // an L2-or-higher norm of orthogonal positive parts, a max of unit
        // chamfer planes, or a polynomial smax of those (whose gradient is a
        // convex mix of the two sides'). Profile codes must be whole class
        // numbers: an in-between code can route the bevel through the
        // trapezoid's smooth-chamfer branch, which jumps.
        PRIM_OBLONG => {
            positive_extents(half_extents)
                && profile_class(profile).is_some()
                && profile_class(bevel_profile).is_some()
        }
        // Prism, 3 sides (isosceles triangle) and N sides (folded regular
        // polygon): the bevel corners combine non-orthogonal edge normals,
        // and the formulas' `lip1` factors scale the result by the worst
        // corner's bound (an obtuse apex is covered: 2s*sqrt(1-s) <= 0.77);
        // the cap stage is orthogonal. Any own Taper (`PrimIR::taper`, not an
        // argument here): the slice scale tilts the walls off the cap's
        // normal and `taper_lipschitz` corrects the field for exactly that
        // (`eas3l_sdf::primitives::sd_bevel_family`), so the set is the same.
        PRIM_PRISM => {
            positive_extents(half_extents)
                && profile_class(profile).is_some()
                && profile_class(bevel_profile).is_some()
        }
        // Cone: without rounding the field is Inigo Quilez's exact capped
        // cone (and the GPU's zero-height guard is a max of two 1-Lipschitz
        // terms); the Round profile is the exact distance to the inward-
        // shrunk frustum minus the rounding — exact only while the shrunk
        // frustum is a real one (no radius or height clamped). The Lp and
        // chamfer profiles combine the cap and the slant's non-orthogonal
        // normals with no correction, so they stay out.
        PRIM_CONE => {
            positive_extents(half_extents)
                && cone_is_1_lipschitz(rounding, profile, shape_param, half_extents)
        }
        _ => false,
    }
}

fn positive_extents(half_extents: [f32; 3]) -> bool {
    half_extents.iter().all(|&v| v > 0.0)
}

/// The cone arm of [`analytic_field_is_1_lipschitz`], with the evaluator's
/// own geometry (`sd_cone` / `sdCappedCone`): `r1 = min(hx, hy)`, `r2 = r1 *
/// shape_param`, `h = hz`; a rounding of 1e-4 or more takes the shrunk-frustum
/// branch, whose radii and height must all stay clear of their clamps.
fn cone_is_1_lipschitz(
    rounding: f32,
    profile: f32,
    shape_param: f32,
    half_extents: [f32; 3],
) -> bool {
    if rounding < 0.0001 {
        return true;
    }
    if profile_class(profile) != Some(ProfileClass::Round) {
        return false;
    }
    let r1 = f64::from(half_extents[0].min(half_extents[1]));
    let r2 = r1 * f64::from(shape_param);
    let h = f64::from(half_extents[2]);
    let rho = f64::from(rounding);
    if !(r1 > 0.0 && h > 0.0 && (0.0..=1.0).contains(&shape_param)) {
        return false;
    }
    let l = ((r2 - r1) * (r2 - r1) + 4.0 * h * h).sqrt();
    let r1s = r1 - rho * (l + r1 - r2) / (2.0 * h);
    let r2s = r2 - rho * (l + r2 - r1) / (2.0 * h);
    // Clear of the clamps (`max(h - r, 0.001)`, `max(r1s, 0.001)`,
    // `max(r2s, 0)`) and of the pointed-tip clip (`r2 < 0.001`), each with a
    // relative margin so the GPU's f32 arithmetic lands on the same side.
    let margin = 1.0e-4 * r1.max(h);
    h - rho >= 0.001 + margin && r1s >= 0.001 + margin && r2s >= margin && r2 >= 0.001 + margin
}

/// [`analytic_field_is_1_lipschitz`] for a resolved primitive record.
#[must_use]
pub fn prim_field_is_1_lipschitz(p: &PrimIR) -> bool {
    analytic_field_is_1_lipschitz(
        p.prim_type,
        p.rounding,
        p.profile,
        p.chamfer_smooth,
        p.shape_param,
        p.bevel,
        p.bevel_profile,
        p.bevel_chamfer_smooth,
        p.half_extents,
    )
}

/// The types [`analytic_field_is_1_lipschitz`] can accept for SOME
/// parameters — a cheap pre-filter for the structural recognizers, whose
/// eligibility itself is decided per primitive.
#[must_use]
pub fn type_can_be_1_lipschitz(prim_type: u32) -> bool {
    matches!(
        prim_type,
        PRIM_SPHERE
            | PRIM_BOX
            | PRIM_CYLINDER
            | PRIM_TORUS
            | PRIM_CAPSULE
            | PRIM_OBLONG
            | PRIM_PRISM
            | PRIM_CONE
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use eas3l_schema::primitives::PrimitiveType;

    #[test]
    fn profile_codes_classify_only_whole_class_numbers() {
        assert_eq!(profile_class(0.0), Some(ProfileClass::Round));
        assert_eq!(profile_class(1.0), Some(ProfileClass::Chamfer));
        assert_eq!(profile_class(2.0004), Some(ProfileClass::Sharp));
        assert_eq!(profile_class(3.0), Some(ProfileClass::Cubic));
        assert_eq!(profile_class(4.0), Some(ProfileClass::Circular));
        for code in [0.5, 1.5, 2.5, 3.5, -1.0, 5.0, f32::NAN, f32::INFINITY] {
            assert_eq!(profile_class(code), None, "{code}");
        }
    }

    #[test]
    fn a_type_proven_for_some_parameters_is_a_candidate() {
        let he = [0.4, 0.3, 0.5];
        for t in PrimitiveType::ALL {
            let t = t as u32;
            let proven_somewhere = [(0.0f32, 0.0f32, 1.0f32), (0.0, 0.0, 6.0), (0.05, 0.0, 0.5)]
                .iter()
                .any(|&(rounding, profile, shape)| {
                    analytic_field_is_1_lipschitz(
                        t, rounding, profile, 0.0, shape, 0.0, 0.0, 0.0, he,
                    )
                });
            if proven_somewhere {
                assert!(
                    type_can_be_1_lipschitz(t),
                    "type {t} is proven but no candidate"
                );
            }
        }
    }

    #[test]
    fn non_finite_or_in_between_parameters_are_refused() {
        let he = [0.4, 0.3, 0.5];
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_BOX,
            f32::NAN,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            he
        ));
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_OBLONG,
            0.1,
            1.5,
            0.0,
            0.0,
            0.1,
            0.0,
            0.0,
            he
        ));
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_PRISM, 0.1, 0.0, 0.0, 6.0, 0.1, 0.7, 0.0, he
        ));
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_OBLONG,
            0.1,
            0.0,
            0.0,
            0.0,
            0.1,
            0.0,
            0.0,
            [0.0, 0.3, 0.5]
        ));
        // A rounded cone off the Round profile, and one whose shrunk top
        // radius would clamp (pointed tip, deep rounding).
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_CONE, 0.05, 2.0, 0.0, 0.5, 0.0, 0.0, 0.0, he
        ));
        assert!(!analytic_field_is_1_lipschitz(
            PRIM_CONE, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, he
        ));
        assert!(analytic_field_is_1_lipschitz(
            PRIM_CONE, 0.02, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, he
        ));
        assert!(analytic_field_is_1_lipschitz(
            PRIM_CONE, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, he
        ));
    }
}
