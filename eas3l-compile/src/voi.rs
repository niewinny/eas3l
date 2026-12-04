//! How far past its surface a chain's prims still change the field: the reach
//! tables behind the binner's blend inflation (VOI) and the brick bake's pads.
//! Over-inclusion is perf-only, never a tear.

use crate::ir::ChainIR;

/// Aggregate the chain's effective blend INFLUENCE reach from its modifier list:
/// `max(blend + 2·blend_smooth)` over smooth booleans — the marcher's TRUE smin/smax
/// influence radius (`texture_helpers/`: `threshold = ins.blend + 2.0*ins.smoothR`).
/// This is ONE `blend_smooth` WIDER than the surface overrun the bbox pads by
/// (`bbox::expand_chain_bbox` uses `blend + blend_smooth`), and intentionally so: the cull
/// VOI must include every prim that still CONTRIBUTES to the blend in the outer band
/// (`blend+smooth … blend+2·smooth`). If it doesn't, that prim is culled from a tile/brick
/// → replaced with the union/subtract identity `1e10` (`smin(d,1e10,k)=d`) → its slice of
/// the smooth-union bulge renders as if it weren't there → CLIPS. Over-include is safe;
/// under-include tears (the binner contract). Hard booleans contribute 0.
///
/// FAIL-LOUD (fail-quiet positive filter until 2026-07-10): the matches are
/// exhaustive over `ModifierType` / `BooleanOp` — a new modifier or boolean
/// variant fails compilation here until its cull reach is decided (a missed
/// blend-carrying variant would under-reach the classify band and CLIP), and
/// an out-of-enum wire value panics. Zero arms preserve the shipped numbers
/// byte-for-byte; each states why zero is sound. Two flagged derivation
/// questions for the per-region reach work (PERF-PLAN A2/A3): a mirror
/// slot's seam `blend_radius` and an array's `array_smooth` (marshalled in
/// `m.blend`) are both zero here today.
#[must_use]
pub fn chain_reach(chain: &ChainIR) -> f32 {
    chain_op_reaches(chain)
        .iter()
        .fold(0.0f32, |acc, (s, _)| acc.max(*s))
}

/// Per-modifier reach contributions, in MODIFIER LIST ORDER: `(smooth,
/// emboss)` per op. `smooth` is the smin/smax influence radius (the
/// [`chain_reach`] arm); `emboss` the outward displacement bound (the
/// [`chain_emboss_reach`] arm). Both public folds are max-reductions of the
/// two columns, so this table is the single source of the per-type decisions
/// (and of the A1 fail-loud discipline — see [`chain_reach`]'s doc).
#[must_use]
pub fn chain_op_reaches(chain: &ChainIR) -> Vec<(f32, f32)> {
    use eas3l_schema::booleans::BooleanOp;
    use eas3l_schema::modifiers::ModifierType;
    chain
        .modifiers
        .iter()
        .map(|m| {
            let mt = ModifierType::try_from(m.modifier_type as u32).unwrap_or_else(|_| {
                panic!(
                    "chain_reach: unknown modifier_type {} — wire corruption or a ModifierType \
                     variant missing from TryFrom; decide its cull reach explicitly",
                    m.modifier_type
                )
            });
            match mt {
                ModifierType::Boolean => {
                    let smooth = match BooleanOp::try_from(m.operation as u32) {
                        Ok(
                            BooleanOp::SmoothUnion
                            | BooleanOp::SmoothSubtract
                            | BooleanOp::SmoothIntersect,
                        ) => {
                            // 2× blend_smooth: match the marcher's influence threshold, NOT the
                            // surface overrun. A smin lip still bends the field out to
                            // blend+2·smooth even though the SURFACE only overruns by
                            // blend+smooth; cull that band and the bulge clips.
                            m.blend + 2.0 * m.blend_smooth
                        }
                        // Hard min/max is exact — no influence beyond the operands.
                        Ok(BooleanOp::Union | BooleanOp::Subtract | BooleanOp::Intersect) => 0.0,
                        Err(_) => panic!(
                            "chain_reach: boolean modifier carries unknown operation {} \
                             (the solidify sentinel 6 rides modifier_type SOLIDIFY, never BOOLEAN)",
                            m.operation
                        ),
                    };
                    // Carve: a positive offset (the spare emboss_radius float)
                    // moves the target's surface AND blend band up to `offset`
                    // beyond the target prim's own AABB, so it must inflate
                    // the cull binner's per-prim VOI — dropping it there
                    // replaces the target with the 1e10 identity in culled
                    // tiles and the carve band silently clips. Rides the
                    // SMOOTH column (offset 0 for classic booleans).
                    (smooth + m.emboss_radius.max(0.0), 0.0)
                }
                // The emboss column (see `chain_emboss_reach`'s doc for why it
                // is kept separate from the smooth column).
                ModifierType::Emboss => (
                    0.0,
                    m.blend.abs() * 2.0 + m.emboss_radius + m.emboss_inner_radius,
                ),
                // Solidify thickness is inside the expanded chain bbox the grid
                // derives from (the mesher-side envelope pad in bvh.rs does
                // count it); zero preserves the shipped classify behavior.
                ModifierType::Solidify | ModifierType::Infill => (0.0, 0.0),
                // Rigid replication / deform scopes: copies get their culling
                // via scope replication (`bbox::replicate_box_for_scopes`) or
                // the engulfing fallback; twist/bend/revolve/extrude/sweep
                // chains never localize.
                ModifierType::Mirror
                | ModifierType::Array
                | ModifierType::FieldArray
                | ModifierType::Twist
                | ModifierType::Taper
                | ModifierType::Bend
                | ModifierType::Revolve
                | ModifierType::Extrude
                | ModifierType::Sweep => (0.0, 0.0),
                // Lattice: deliberately ZERO, like the other deform scopes —
                // this reach is the classify SURFACE-BAND width and feeds the
                // voxel floors + smart-cap shell estimates; carrying the cage
                // band here (tried 2026-08-10) ballooned those and COARSENED
                // the whole chain's bricks (the expanded surface then eroded
                // at settle). The cage's geometric growth lives in the chain
                // bbox (scope expansion), and the partial param path covers
                // the OLD band by unioning the baked grid region into the
                // lattice dirty box — no reach needed.
                ModifierType::Lattice => (0.0, 0.0),
                // Unary planar cut: classify evaluates the full post-bisect
                // field, so the rounded cut edge is inside the surface band
                // regardless, and the cut's smin window never ADDS a prim
                // contribution the boolean reaches don't already cover.
                // (bvh.rs pads OP_BISECT for the mesher — extra conservatism
                // there, not needed for the cull VOI.)
                ModifierType::Bisect => (0.0, 0.0),
            }
        })
        .collect()
}

/// Per-op partial pads: for each modifier index `j`, the pad reach a
/// partial-rebake region needs when the CHANGED VALUE enters the accumulator
/// at op `j`: in the flat sequential value flow only ops at-or-after `j` can
/// see (and further bend) the change, so the pad is the SUFFIX max of the
/// smooth column plus the SUFFIX max of the emboss column — mirroring the
/// chain-wide `chain_reach + chain_emboss_reach`, which is exactly `pads[0]`.
/// ONLY sound for [`flat_sequential_modifiers`] chains; callers must gate.
#[must_use]
pub fn chain_op_suffix_pads(chain: &ChainIR) -> Vec<f32> {
    let ops = chain_op_reaches(chain);
    let mut pads = vec![0.0f32; ops.len()];
    let (mut s, mut e) = (0.0f32, 0.0f32);
    for j in (0..ops.len()).rev() {
        s = s.max(ops[j].0);
        e = e.max(ops[j].1);
        pads[j] = s + e;
    }
    pads
}

/// True when every modifier belongs to the BASE prim's contiguous range —
/// the flat sequential emission form where modifier-list order equals the
/// tape's value-flow order (op `j`'s output is consumed only by ops after
/// `j`, so suffix pads bound the propagation). Nested chains (operand prims
/// owning their own modifier sub-ranges) emit operand subtrees out of list
/// order; per-op suffix pads are NOT sound there and callers must fall back
/// to the chain-wide pad.
#[must_use]
pub fn flat_sequential_modifiers(chain: &ChainIR) -> bool {
    let m = chain.modifiers.len();
    if m == 0 {
        return true;
    }
    let mut ranges = chain.modifier_ranges.iter();
    match ranges.next() {
        Some(&(start, count)) if start == 0 && count == m => ranges.all(|&(_, count)| count == 0),
        _ => false,
    }
}

/// Emboss outward expansion the chain bbox was already padded by
/// (`bbox::expand_chain_bbox` step 3): `|strength|·2 + emboss_radius +
/// emboss_inner_radius`, max over the chain's emboss modifiers.
///
/// Kept SEPARATE from [`chain_reach`] on purpose: `chain_reach` is the smooth-blend
/// INFLUENCE radius (`blend + 2·blend_smooth`) feeding the cull binner. The
/// brick classify, by contrast, can safely add this emboss term: the chain's IR bbox (hence
/// the brick grid) is the AFTER-expansion bbox, so the embossed outer shell HAS
/// grid bricks — but `cs_classify`'s surface test `|d| < edge + reach` only
/// carried the smooth reach, so those shell bricks classified `PT_EMPTY` and the
/// march fell back to the analytic far field there, defeating the brick speedup
/// on exactly the embossed/rounded objects. Adding this term only WIDENS the
/// allocated band (more bricks, never fewer → never a hole), so it is risk-free.
/// (Per-prim rounding/bevel/chamfer is a separate, deeper gap: it is NOT in the
/// expanded bbox either, so the grid itself doesn't cover that shell — fixing it
/// needs grid + cull-bbox expansion + a live GPU test, deferred.)
#[must_use]
pub fn chain_emboss_reach(chain: &ChainIR) -> f32 {
    chain_op_reaches(chain)
        .iter()
        .fold(0.0f32, |acc, (_, e)| acc.max(*e))
}

/// The band a prim's CULL box must cover: the smooth-blend influence radius
/// PLUS the emboss expansion.
///
/// [`chain_reach`] is deliberately smooth-only and [`chain_emboss_reach`] is
/// deliberately separate (see their docs), but the CULL binner needs both:
/// an emboss raises the base surface up to `|strength|` beyond the base
/// prim's own AABB, and the outer smooth-union lip reaches
/// `emboss_radius + 2·blend_smooth` past the target's. On the legacy
/// (non-ExactRules) arm neither was inflated — a prim culled from a tile is
/// replaced with the `1e10` identity, so the raised bump simply CLIPS. The
/// ExactRules path already adds `strength.abs() + outer + inner` to both
/// operands (`bounds.rs combine_emboss`).
///
/// Over-include is safe here by the binner contract; under-include tears.
#[must_use]
pub fn chain_cull_reach(chain: &ChainIR) -> f32 {
    chain_reach(chain) + chain_emboss_reach(chain)
}

#[cfg(test)]
mod tests {
    use super::{chain_cull_reach, chain_emboss_reach, chain_reach};
    use crate::compile::RawModifier;
    use crate::ir::{ChainIR, ChainKind, ObjectId};
    use eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION;

    fn chain_with(modifiers: Vec<RawModifier>) -> ChainIR {
        ChainIR {
            base: ObjectId::default(),
            kind: ChainKind::Chain,
            prims: vec![],
            modifiers,
            modifier_ranges: vec![],
            instructions: vec![],
            output_kind: crate::ir::CompiledOutputKind::Field,
            profile_plans: vec![],
            profile_owner_inverses: vec![],
            profile_combine_bindings: vec![],
            profile_error: None,
            mirror_slots: vec![],
            scopes: vec![],
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
            bounds: Default::default(),
            curve_verts: vec![],
            object_names: vec![],
            content_hash: 0,
            mix: None,
            truncated: false,
            curve_error: None,
            reg_peak: 1,
            pt_peak: 1,
            local_shadow: None,
        }
    }

    /// Regression (this fix was applied once, then wiped by an unrelated `git reset
    /// --hard` — re-pinned here): the cull VOI reach must be `blend + 2·blend_smooth`
    /// (the marcher's smin/smax influence radius, `texture_helpers/ threshold`),
    /// NOT `blend + blend_smooth` (the surface overrun). Under-reaching culls a prim
    /// that still bends the blend in the outer band → the smooth-union bulge clips.
    #[test]
    fn chain_reach_is_blend_plus_two_blend_smooth() {
        let m = RawModifier {
            modifier_type: 0, // boolean
            operation: BOOL_OP_SMOOTH_UNION as i32,
            blend: 1.0,
            blend_smooth: 0.5,
            ..Default::default()
        };
        // blend + 2·blend_smooth = 1.0 + 1.0 = 2.0 (NOT 1.5).
        assert_eq!(chain_reach(&chain_with(vec![m])), 2.0);
    }

    #[test]
    fn chain_reach_zero_blend_smooth_unchanged() {
        // Pure L2 smooth-union (blend_smooth=0): reach == blend, the exact L2 influence
        // radius — the 2× term is a no-op, so this profile is unaffected by the fix.
        let m = RawModifier {
            modifier_type: 0,
            operation: BOOL_OP_SMOOTH_UNION as i32,
            blend: 0.8,
            blend_smooth: 0.0,
            ..Default::default()
        };
        assert_eq!(chain_reach(&chain_with(vec![m])), 0.8);
    }

    /// WR-25: the CULL band must cover an emboss too. `chain_reach` is
    /// deliberately smooth-only and `chain_emboss_reach` deliberately
    /// separate, but the binner needs BOTH: an emboss raises the base
    /// surface up to `|strength|` past the base prim's own AABB, and a
    /// culled prim is replaced with the `1e10` identity — so the raised bump
    /// simply clips. The ExactRules path already adds it to both operands.
    #[test]
    fn the_cull_band_covers_an_emboss() {
        use eas3l_schema::modifiers::ModifierType;
        let m = RawModifier {
            modifier_type: ModifierType::Emboss as u32 as i32,
            blend: 0.5,          // strength
            emboss_radius: 0.25, // outer
            emboss_inner_radius: 0.125,
            ..Default::default()
        };
        let strength = m.blend.abs();
        let chain = chain_with(vec![m]);
        // The smooth column stays zero — that separation is intentional.
        assert_eq!(chain_reach(&chain), 0.0);
        let emboss = chain_emboss_reach(&chain);
        assert!(emboss > 0.0, "the emboss column must carry the expansion");
        // ...but the CULL band is the sum, so the bump's tiles keep the prim.
        assert_eq!(chain_cull_reach(&chain), emboss);
        assert!(
            chain_cull_reach(&chain) >= strength,
            "the band must reach at least the raise strength",
        );
    }

    #[test]
    fn the_cull_band_still_covers_a_smooth_boolean() {
        let m = RawModifier {
            modifier_type: 0,
            operation: BOOL_OP_SMOOTH_UNION as i32,
            blend: 1.0,
            blend_smooth: 0.5,
            ..Default::default()
        };
        let chain = chain_with(vec![m]);
        assert_eq!(chain_cull_reach(&chain), 2.0);
    }

    #[test]
    fn chain_reach_handles_every_modifier_type() {
        // Exhaustiveness lock for the WIRE path: every schema modifier type
        // must pass the reach analysis without panicking, and every
        // non-boolean type must contribute ZERO (the shipped behavior the
        // 2026-07-10 fail-loud rewrite preserves; boolean-op default 0 =
        // hard Union → also zero). A new ModifierType variant already fails
        // the match at compile time; this pins the TryFrom decode side.
        use eas3l_schema::modifiers::ModifierType;
        for mt in ModifierType::ALL {
            let m = RawModifier {
                modifier_type: mt as u32 as i32,
                blend: 7.5, // must NOT leak into reach for any non-smooth type
                ..Default::default()
            };
            assert_eq!(
                chain_reach(&chain_with(vec![m])),
                0.0,
                "modifier type {mt:?} must contribute zero cull reach"
            );
        }
    }

    #[test]
    #[should_panic(expected = "unknown modifier_type")]
    fn chain_reach_unknown_modifier_type_is_fail_loud() {
        let m = RawModifier {
            modifier_type: 999,
            ..Default::default()
        };
        let _ = chain_reach(&chain_with(vec![m]));
    }

    #[test]
    fn chain_reach_hard_boolean_contributes_zero() {
        use eas3l_schema::booleans::BOOL_OP_SUBTRACT;
        let m = RawModifier {
            modifier_type: 0,
            operation: BOOL_OP_SUBTRACT as i32,
            blend: 9.0,
            blend_smooth: 9.0,
            ..Default::default()
        };
        assert_eq!(chain_reach(&chain_with(vec![m])), 0.0);
    }

    fn smooth(blend: f32) -> RawModifier {
        RawModifier {
            modifier_type: 0,
            operation: BOOL_OP_SMOOTH_UNION as i32,
            blend,
            blend_smooth: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn suffix_pads_are_suffix_maxima_and_pads0_is_chain_reach() {
        // ops: big 0.3 first, then smalls — editing op 1/2 only needs the
        // tail's reach.
        let chain = chain_with(vec![smooth(0.3), smooth(0.05), smooth(0.02)]);
        let pads = super::chain_op_suffix_pads(&chain);
        assert_eq!(pads.len(), 3);
        assert_eq!(pads[0], 0.3); // == chain_reach + chain_emboss_reach
        assert_eq!(
            pads[0],
            super::chain_reach(&chain) + super::chain_emboss_reach(&chain)
        );
        assert_eq!(pads[1], 0.05);
        assert_eq!(pads[2], 0.02);
        // Monotone non-increasing (suffix maxima).
        assert!(pads.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn suffix_pads_carry_the_emboss_column_additively() {
        use eas3l_schema::modifiers::MOD_EMBOSS;
        let emboss = RawModifier {
            modifier_type: MOD_EMBOSS as i32,
            blend: 0.1, // |strength|·2 = 0.2
            emboss_radius: 0.05,
            emboss_inner_radius: 0.0,
            ..Default::default()
        };
        // smooth 0.3 then emboss: pads[0] = 0.3 + 0.25 (the chain-wide
        // smooth+emboss SUM, mirroring `reach` in decide_bake_plan);
        // pads[1] = the emboss term alone.
        let chain = chain_with(vec![smooth(0.3), emboss]);
        let pads = super::chain_op_suffix_pads(&chain);
        assert!((pads[0] - 0.55).abs() < 1e-6);
        assert!((pads[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn flat_sequential_detection() {
        let mut chain = chain_with(vec![smooth(0.1), smooth(0.2)]);
        chain.modifier_ranges = vec![(0, 2), (2, 0), (2, 0)];
        assert!(super::flat_sequential_modifiers(&chain));
        // An operand prim owning its own sub-range → NOT flat sequential.
        chain.modifier_ranges = vec![(0, 1), (1, 1), (2, 0)];
        assert!(!super::flat_sequential_modifiers(&chain));
        // No modifiers at all is trivially flat.
        let empty = chain_with(vec![]);
        assert!(super::flat_sequential_modifiers(&empty));
    }
}
