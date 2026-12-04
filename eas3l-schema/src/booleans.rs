//! Boolean operation kind.
//!
//! Wire format used by the OP_BOOLEAN instruction's `idx` field on the
//! GPU side and by the Python `MODIFIER_TYPES["UNION"]`-style map on
//! the addon side. The Python dict additionally tacks on a `SOLIDIFY=6`
//! entry that conflates [`crate::ModifierType::Solidify`] with this
//! enum — historical artefact; the canonical boolean op range here is
//! 0..=5.

/// The smoothing-width floor: a boolean blend, or the `k` of a smooth
/// min / max / abs (mirror and array smoothing, edge-profile mins, cut and
/// emboss blends, material blends), below this is treated as zero — the
/// operation is the hard one. Every CPU, GPU and Python site that makes that
/// call compares against this value, each with its own operator and type.
///
/// The f32 sites (the compiler, WGSL, the renderer) compare the f32 field
/// with this f32. The standalone f64 bounds and evaluator compare the widened
/// field with [`HARD_BLEND_FLOOR_F64`], the f64 literal.
/// They disagree at exactly one value, [`HARD_BLEND_SPLIT`]. WGSL keeps its
/// `0.0001` literals; `eas3l_wgsl::source`'s threshold test pins every site.
///
/// Other `1e-4` thresholds in the kernels (rounding, bevel and cap sizes,
/// shell thickness, perspective and determinant guards, normal epsilons,
/// convexity minima) are different quantities that happen to share the
/// number; they do not use this.
pub const HARD_BLEND_FLOOR: f32 = 0.0001;

/// [`HARD_BLEND_FLOOR`] for the f64 sites: the f64 literal `0.0001`, not the
/// widened f32 (which is `0.0000999999974737875`).
pub const HARD_BLEND_FLOOR_F64: f64 = 0.0001;

/// The one blend where the f32 and f64 sites disagree: f32(0.0001) itself.
/// The compiler and the GPU (`blend < 0.0001` in f32) call it smooth and run
/// the smooth boolean with `k = 0.0001`; the standalone f64 bounds and
/// evaluator (the field widened to f64, `< 0.0001` in f64) call it hard.
/// Kept as is, and pinned by
/// `split_tests::the_blend_split_value_is_smooth_in_f32_and_hard_in_f64`.
pub const HARD_BLEND_SPLIT: f32 = HARD_BLEND_FLOOR;

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BooleanOp {
    Union = 0,
    Subtract = 1,
    Intersect = 2,
    SmoothUnion = 3,
    SmoothSubtract = 4,
    SmoothIntersect = 5,
}

impl BooleanOp {
    pub const COUNT: usize = 6;

    pub const ALL: [BooleanOp; Self::COUNT] = [
        Self::Union,
        Self::Subtract,
        Self::Intersect,
        Self::SmoothUnion,
        Self::SmoothSubtract,
        Self::SmoothIntersect,
    ];

    /// Map a smooth op back to its hard equivalent (used when the blend
    /// radius is below the noise floor).
    #[must_use]
    pub fn to_hard(self) -> Self {
        match self {
            Self::SmoothUnion => Self::Union,
            Self::SmoothSubtract => Self::Subtract,
            Self::SmoothIntersect => Self::Intersect,
            other => other,
        }
    }

    /// Stable Python-side enum string. Matches the EnumProperty in
    /// `properties/boolean_props.py`; Python reads the values through
    /// `eas3l_native.SCHEMA["BOOLEAN_OPS"]`.
    #[must_use]
    pub fn py_name(self) -> &'static str {
        match self {
            Self::Union => "UNION",
            Self::Subtract => "SUBTRACT",
            Self::Intersect => "INTERSECT",
            Self::SmoothUnion => "SMOOTH_UNION",
            Self::SmoothSubtract => "SMOOTH_SUBTRACT",
            Self::SmoothIntersect => "SMOOTH_INTERSECT",
        }
    }

    /// Shared shader-side identifier (e.g. `BOOL_OP_UNION`).
    #[must_use]
    fn shader_name(self) -> &'static str {
        match self {
            Self::Union => "BOOL_OP_UNION",
            Self::Subtract => "BOOL_OP_SUBTRACT",
            Self::Intersect => "BOOL_OP_INTERSECT",
            Self::SmoothUnion => "BOOL_OP_SMOOTH_UNION",
            Self::SmoothSubtract => "BOOL_OP_SMOOTH_SUBTRACT",
            Self::SmoothIntersect => "BOOL_OP_SMOOTH_INTERSECT",
        }
    }

    /// WGSL form: `const BOOL_OP_UNION: u32 = 0u;`.
    #[must_use]
    pub fn wgsl_define(self) -> String {
        format!("const {}: u32 = {}u;", self.shader_name(), self as u32)
    }
}

impl TryFrom<u32> for BooleanOp {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            v if v == Self::Union as u32 => Ok(Self::Union),
            v if v == Self::Subtract as u32 => Ok(Self::Subtract),
            v if v == Self::Intersect as u32 => Ok(Self::Intersect),
            v if v == Self::SmoothUnion as u32 => Ok(Self::SmoothUnion),
            v if v == Self::SmoothSubtract as u32 => Ok(Self::SmoothSubtract),
            v if v == Self::SmoothIntersect as u32 => Ok(Self::SmoothIntersect),
            _ => Err(()),
        }
    }
}

pub const BOOL_OP_UNION: u32 = BooleanOp::Union as u32;
pub const BOOL_OP_SUBTRACT: u32 = BooleanOp::Subtract as u32;
pub const BOOL_OP_INTERSECT: u32 = BooleanOp::Intersect as u32;
pub const BOOL_OP_SMOOTH_UNION: u32 = BooleanOp::SmoothUnion as u32;
pub const BOOL_OP_SMOOTH_SUBTRACT: u32 = BooleanOp::SmoothSubtract as u32;
pub const BOOL_OP_SMOOTH_INTERSECT: u32 = BooleanOp::SmoothIntersect as u32;

/// Legacy spherical/shoulder IDs, inward versions of the original profiles,
/// and counted Steps. Gaps stay invalid; all IDs fit the existing scalar lane.
#[must_use]
pub fn is_extended_profile(profile: f64) -> bool {
    (4.5..13.5).contains(&profile) || (31.5..63.5).contains(&profile)
}

/// Every edge profile number a rounding takes: the five L-norm classes (0..4), the
/// extended ones (5..13) and counted Steps (32..63). The gap 14..31 is no profile.
#[must_use]
pub fn is_profile_number(profile: u32) -> bool {
    profile <= 13 || (32..=63).contains(&profile)
}

/// Counted Steps: even IDs point Out, odd IDs point In; one through sixteen
/// terraces per side. The extra half tread avoids a degenerate one-step In.
#[must_use]
pub fn counted_steps(profile: f64) -> Option<(u32, bool)> {
    if !(31.5..63.5).contains(&profile) {
        return None;
    }
    let code = (profile + 0.5) as u32 - 32;
    Some((code / 2 + 1, !code.is_multiple_of(2)))
}

/// Maximum amount by which the implemented pairwise smooth-UNION profile can
/// lower its result below `min(a, b)`.
///
/// This is field-space displacement, not a world-space AABB pad. A bounds
/// producer must accumulate it along the expression path and divide by the
/// contributing primitive's distance fidelity before inflating a world box.
#[must_use]
pub fn smooth_union_drop_bound(blend: f64, profile: f64, smooth_r: f64) -> f64 {
    if !blend.is_finite() || blend < HARD_BLEND_FLOOR_F64 {
        return 0.0;
    }
    let k = blend;
    if is_extended_profile(profile) {
        let sr = if smooth_r.is_finite() {
            smooth_r.clamp(0.0, k * 0.5)
        } else {
            0.0
        };
        if profile >= 8.5 {
            // Every inward/terrace branch stays within k of min. Smoothing
            // is a conservative min and adds at most its radius / 4.
            return k + sr / 4.0;
        }
        match (profile + 0.5) as u32 {
            5 => k * (1.0 - std::f64::consts::FRAC_1_SQRT_2),
            6 => k * std::f64::consts::FRAC_1_SQRT_2 + sr / 4.0,
            7 => k / 2.0 + sr / 4.0,
            _ => k + sr / 4.0,
        }
    } else if profile > 3.5 {
        // Degree-8/tight: h^8*k/16.
        k / 16.0
    } else if profile > 2.5 {
        // Cubic: h^3*k/6.
        k / 6.0
    } else if profile > 1.5 {
        // Sharp: interpolation stays >= min; hp*(1-hp) <= 1/4.
        k / 4.0
    } else if profile < 0.5 {
        // L2/quadratic: h^2*k/4.
        k / 4.0
    } else {
        // Chamfer lies no more than k/2 below min. Its optional quadratic
        // smin can lower the result by a further smooth_r/4.
        let sr = if smooth_r.is_finite() && smooth_r > 0.001 {
            smooth_r
        } else {
            0.0
        };
        k / 2.0 + sr / 4.0
    }
}

/// Conservative field-space window in which one operand of the implemented
/// smooth Boolean profiles can still influence the result.
///
/// The chamfer edge smoother widens the comparison band; using `k + 2r` for
/// every profile deliberately matches the current CPU/GPU culling contract.
#[must_use]
pub fn smooth_boolean_influence_bound(blend: f64, smooth_r: f64) -> f64 {
    if !blend.is_finite() || blend < HARD_BLEND_FLOOR_F64 {
        return 0.0;
    }
    let sr = if smooth_r.is_finite() {
        smooth_r.abs()
    } else {
        0.0
    };
    blend + 2.0 * sr
}

/// Maximum real-arithmetic drop below the minimum of the N candidates.
/// Equal inputs attain k(N−1)/(2N), as proved in ChiselProofs.Projection.
/// This entry point follows the standalone f64 evaluator's blend floor.
#[must_use]
pub fn smooth_union_n_drop_bound(blend: f64, candidates: usize) -> f64 {
    if !blend.is_finite() || blend < HARD_BLEND_FLOOR_F64 || candidates < 2 {
        0.0
    } else {
        n_way_drop(blend, candidates)
    }
}

fn n_way_drop(blend: f64, candidates: usize) -> f64 {
    0.5 * blend * ((candidates - 1) as f64 / candidates as f64)
}

/// Output padding for the centered correction with finite encoded field operands.
/// Its last addition to the minimum rounds at the resulting field's scale.
/// The compiler accounts for that separately when transferring a sublevel.
#[must_use]
pub fn encoded_union_n_drop_bound(blend: f32, candidates: usize) -> f64 {
    if candidates < 2 || blend < HARD_BLEND_FLOOR {
        return 0.0;
    }
    let k = f64::from(blend);
    if !k.is_finite() || candidates > 16 || 4.0 * candidates as f64 * k * k >= f64::from(f32::MAX) {
        return f64::INFINITY;
    }
    // At most 16 nonnegative offsets are summed. With t < 2k, an update
    // differs from the exact active mean by E = 64 eps k (including division).
    // Every exact active mean is >= the root r. Equal counts give the same
    // active set, so |t-r| <= N E. If counts ever rise, the old threshold
    // was within N E of r: above r the exact update descends by >= (t-r)/N.
    // Subsequent rounds grow by at most E above r, or restart within N E
    // from below it. Otherwise counts strictly fall to the minimum shortcut.
    // The centered value has zero slope at r and slope Lipschitz N/k, so
    // its loss at distance <= (2N+1) E is <= N ((2N+1)E)^2/(2k).
    // For N <= 16 this uses < 5 eps k. The remaining allowance covers the
    // rounded weights, squared sum and division, all evaluated at scale k.
    n_way_drop(k, candidates) + 128.0 * f64::from(f32::EPSILON) * k
}

#[cfg(test)]
mod bound_tests {
    use super::*;

    #[test]
    fn counted_profile_ids_and_invalid_gaps_are_unambiguous() {
        for code in 32_u32..=63 {
            assert!(is_extended_profile(f64::from(code)));
            assert_eq!(
                counted_steps(f64::from(code)),
                Some(((code - 32) / 2 + 1, !code.is_multiple_of(2)))
            );
        }
        for code in [f64::NAN, f64::INFINITY, -1.0, 14.0, 31.0, 64.0] {
            assert!(!is_extended_profile(code));
            assert_eq!(counted_steps(code), None);
        }
    }

    #[test]
    fn profile_drop_constants_match_equal_inputs() {
        let k = 2.0;
        assert_eq!(smooth_union_drop_bound(k, 0.0, 0.0), 0.5);
        assert_eq!(smooth_union_drop_bound(k, 1.0, 0.0), 1.0);
        assert_eq!(smooth_union_drop_bound(k, 2.0, 0.0), 0.5);
        assert_eq!(smooth_union_drop_bound(k, 3.0, 0.0), k / 6.0);
        assert_eq!(smooth_union_drop_bound(k, 4.0, 0.0), k / 16.0);
        assert_eq!(smooth_union_drop_bound(k, 1.0, 0.8), 1.2);
        assert_eq!(
            smooth_union_drop_bound(k, 5.0, 0.0),
            k * (1.0 - std::f64::consts::FRAC_1_SQRT_2)
        );
        assert_eq!(
            smooth_union_drop_bound(k, 6.0, 0.0),
            k * std::f64::consts::FRAC_1_SQRT_2
        );
        assert_eq!(smooth_union_drop_bound(k, 7.0, 0.0), k / 2.0);
        assert_eq!(smooth_union_drop_bound(k, 8.0, 0.0), k);
        assert_eq!(smooth_union_drop_bound(k, 8.0, 100.0), k * 1.125);
    }

    #[test]
    fn n_way_drop_matches_the_projection_at_equal_inputs() {
        assert_eq!(smooth_union_n_drop_bound(1.0, 0), 0.0);
        assert_eq!(smooth_union_n_drop_bound(1.0, 1), 0.0);
        assert_eq!(smooth_union_n_drop_bound(1.0, 2), 0.25);
        assert_eq!(smooth_union_n_drop_bound(1.0, 7), 3.0 / 7.0);
        assert_eq!(smooth_union_n_drop_bound(1.0, 16), 15.0 / 32.0);
        assert_eq!(encoded_union_n_drop_bound(1.0, 1), 0.0);
        assert_eq!(
            encoded_union_n_drop_bound(HARD_BLEND_FLOOR.next_down(), 7),
            0.0
        );
        assert!(
            encoded_union_n_drop_bound(HARD_BLEND_SPLIT, 7)
                > f64::from(HARD_BLEND_SPLIT) * 3.0 / 7.0
        );
        assert!(encoded_union_n_drop_bound(1.0, 7) < 0.429);
        assert!(encoded_union_n_drop_bound(f32::MAX, 7).is_infinite());
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    #[test]
    fn the_floor_constants_are_the_literals_every_site_used() {
        assert_eq!(HARD_BLEND_FLOOR.to_bits(), 0.0001_f32.to_bits());
        assert_eq!(HARD_BLEND_FLOOR_F64.to_bits(), 0.0001_f64.to_bits());
        // Not the widened f32: the f64 sites keep the f64 literal.
        assert_ne!(HARD_BLEND_FLOOR_F64, f64::from(HARD_BLEND_FLOOR));
    }

    /// The f32 sites (the compiler's `blend < 0.0001`, every WGSL `k <
    /// 0.0001`) call f32(0.0001) smooth; the f64 sites (these helpers, the
    /// CPU evaluator's `k < 0.0001` on the widened field) call it hard. This
    /// difference is kept on purpose; this test fails if either side moves.
    #[test]
    fn the_blend_split_value_is_smooth_in_f32_and_hard_in_f64() {
        let blend = HARD_BLEND_SPLIT;
        assert!(blend >= HARD_BLEND_FLOOR, "f32 sites: smooth");
        assert!(f64::from(blend) < HARD_BLEND_FLOOR_F64, "f64 sites: hard");
        assert_eq!(smooth_union_drop_bound(f64::from(blend), 0.0, 0.0), 0.0);
        assert_eq!(smooth_boolean_influence_bound(f64::from(blend), 0.0), 0.0);
        assert_eq!(smooth_union_n_drop_bound(f64::from(blend), 3), 0.0);
        // The next f32 up is smooth on both sides.
        let above = f32::from_bits(blend.to_bits() + 1);
        assert!(f64::from(above) >= HARD_BLEND_FLOOR_F64);
        assert!(smooth_union_drop_bound(f64::from(above), 0.0, 0.0) > 0.0);
    }
}
