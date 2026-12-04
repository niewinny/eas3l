//! The mesh-grid pool's storage format, single-sourced: the GPU pool packs
//! baked signed-distance samples as IEEE binary16 pairs
//! (`chis3l_renderer::mesh_grid_pool`), and the bake
//! quantizes with the SAME rule when it builds a `MeshSdfGrid`
//! (`eas3l_sdf::mesh_sdf::MeshSdfGrid::new`), so the bake result, the host cache,
//! the .blend blob, the CPU evaluator and the pool all carry one set of
//! numbers and no consumer has to remember to round.
//!
//! Lives in `schema` because that is the one crate both `sdf` (CPU) and
//! `renderer` (GPU) depend on; the renderer must not link the CPU crate on
//! its live path (`renderer/tests/import_rules.rs`). Hand-rolled so schema
//! stays dependency-free; `half` pins it bit-exactly in the dev tests.

/// Largest finite binary16. Samples beyond it are clamped before the pack —
/// an `inf` would poison every trilinear tap it touches, and a distance
/// clamped at 65 504 world units is still a sound lower bound.
pub const MAX: f32 = 65504.0;

/// The binary16 bits the pool stores for sample `v` (clamped to ±[`MAX`]).
#[inline]
pub fn bits(v: f32) -> u16 {
    to_f16_bits(v.clamp(-MAX, MAX))
}

/// The value sample `v` takes once it has been through the pool.
#[inline]
pub fn round(v: f32) -> f32 {
    if is_exact_half(v) {
        return v;
    }
    from_f16_bits(bits(v))
}

/// `v` is ±0 or a NORMAL binary16 value, which [`round`] returns unchanged:
/// its f32 exponent maps to a binary16 exponent in `1..=30` and its low 13
/// mantissa bits are zero, so `to_f16_bits` takes the normal branch with no
/// remainder (no rounding), `from_f16_bits` rebuilds exactly the same bits,
/// and the clamp never fires (the largest such value is [`MAX`] itself).
/// Every baked or cached grid is already quantized, so this is the path
/// almost every sample takes. Binary16 subnormals, NaN and the infinities
/// keep the full conversion. `tests::the_fast_path_is_exact` checks it
/// against the full conversion bit for bit.
#[inline]
fn is_exact_half(v: f32) -> bool {
    let x = v.to_bits();
    let exponent = (x >> 23) & 0xFF;
    x & 0x7FFF_FFFF == 0 || ((113..=142).contains(&exponent) && x & 0x1FFF == 0)
}

/// Quantize a whole grid to what the pool holds. Idempotent.
pub fn quantize_in_place(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = round(*v);
    }
}

/// `source` quantized to what the pool holds, in one copying pass — what
/// `to_vec` + [`quantize_in_place`] produce, without the second walk.
pub fn quantized(source: &[f32]) -> Vec<f32> {
    source.iter().map(|&v| round(v)).collect()
}

/// f32 → binary16 bits, round-to-nearest-even, subnormals kept, NaN → a
/// quiet NaN (payload dropped). No clamp — see [`bits`] for the pool rule.
pub fn to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let mant = x & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // A binary16 subnormal (or zero): the implicit bit joins the mantissa
        // and the whole thing shifts right by 1 - e further bits.
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (h & 1) == 1);
        return sign | (h + u16::from(round_up));
    }
    let h = ((e as u16) << 10) | (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1);
    // A carry out of the mantissa bumps the exponent, exactly as it should.
    sign | (h + u16::from(round_up))
}

/// binary16 bits → f32, exact.
pub fn from_f16_bits(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = (u32::from(h) >> 10) & 0x1F;
    let mant = u32::from(h) & 0x03FF;
    let bits = match exp {
        0 if mant == 0 => sign,
        0 => {
            // Subnormal: mant × 2^-24, renormalised into an f32 normal.
            let mut e: u32 = 127 - 14;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
        0x1F => sign | 0x7F80_0000 | (mant << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_binary16_pattern_decodes_like_half_and_round_trips() {
        for h in 0..=u16::MAX {
            let ours = from_f16_bits(h);
            let theirs = half::f16::from_bits(h).to_f32();
            if theirs.is_nan() {
                assert!(ours.is_nan(), "{h:#06x}");
                continue;
            }
            assert_eq!(ours.to_bits(), theirs.to_bits(), "{h:#06x}");
            assert_eq!(to_f16_bits(ours), h, "{h:#06x} round trip");
        }
    }

    #[test]
    fn f32_to_binary16_matches_half_bit_for_bit_on_a_sweep() {
        // Edge cases first, then a deterministic pseudo-random sweep over
        // every exponent (an LCG over the bit patterns).
        let mut cases: Vec<f32> = vec![
            0.0,
            -0.0,
            0.5,
            -2.0,
            65504.0,
            65519.9,
            65520.0,
            1e30,
            -1e30,
            6.1035156e-5,
            f32::from_bits(0x387F_FFFF),
            5.9604645e-8,
            2.9802322e-8,
            2.98023e-8,
            1.0000001,
            0.99999994,
            1024.5,
            1025.5,
            3.0e4,
            2.0e4,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..400_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            cases.push(f32::from_bits((state >> 32) as u32));
        }
        for v in cases {
            if v.is_nan() {
                assert_eq!(to_f16_bits(v) & 0x7C00, 0x7C00);
                assert_ne!(to_f16_bits(v) & 0x03FF, 0, "a NaN must stay a NaN");
                continue;
            }
            assert_eq!(
                to_f16_bits(v),
                half::f16::from_f32(v).to_bits(),
                "{v:e} ({:#010x})",
                v.to_bits()
            );
        }
    }

    /// The full conversion `round` short-circuits.
    fn round_by_conversion(v: f32) -> f32 {
        from_f16_bits(bits(v))
    }

    fn assert_fast_path_exact(x: u32) {
        let v = f32::from_bits(x);
        let expected = round_by_conversion(v);
        assert_eq!(round(v).to_bits(), expected.to_bits(), "{x:#010x}");
        if is_exact_half(v) {
            assert_eq!(expected.to_bits(), x, "{x:#010x} is not a fixed point");
        }
    }

    /// The fast path can only admit a pattern whose low 13 bits are zero, so
    /// walking ALL 2^19 such patterns (every sign, exponent and top-10
    /// mantissa) is a complete proof that it never departs from the full
    /// conversion; for every other pattern `round` IS the full conversion.
    /// Every binary16 value decoded (each ±0, normal, subnormal, infinity and
    /// NaN the pool can hold), both f32 neighbours of each, and a stride
    /// through all 2^32 patterns check the slow side too.
    #[test]
    fn the_fast_path_is_exact() {
        for high in 0..1u32 << 19 {
            assert_fast_path_exact(high << 13);
        }
        for h in 0..=u16::MAX {
            let x = from_f16_bits(h).to_bits();
            for candidate in [x.wrapping_sub(1), x, x.wrapping_add(1)] {
                assert_fast_path_exact(candidate);
            }
        }
        let mut x = 0u32;
        loop {
            assert_fast_path_exact(x);
            match x.checked_add(4099) {
                Some(next) => x = next,
                None => break,
            }
        }
        let source = [0.1f32, -0.0, 3.0e4, f32::NAN, 1e30, 6.0e-8, -2.0];
        let mut in_place = source;
        quantize_in_place(&mut in_place);
        let copied = quantized(&source);
        for (a, b) in in_place.iter().zip(&copied) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// The whole f32 space. ~4e9 patterns — run it in release:
    /// `cargo test -p eas3l-schema --release --lib grid_f16 -- --ignored`.
    #[test]
    #[ignore = "exhaustive; minutes in debug, seconds in release"]
    fn the_fast_path_is_exact_on_every_f32() {
        for x in 0..=u32::MAX {
            let v = f32::from_bits(x);
            assert_eq!(
                round(v).to_bits(),
                round_by_conversion(v).to_bits(),
                "{x:#010x}"
            );
        }
    }

    #[test]
    fn the_pool_rule_clamps_to_the_largest_finite_half() {
        assert_eq!(bits(1e30), 0x7BFF);
        assert_eq!(bits(-1e30), 0xFBFF);
        assert_eq!(round(1e30), MAX);
        assert_eq!(round(-1e30), -MAX);
        // Just above MAX would round to infinity without the clamp.
        assert_eq!(to_f16_bits(65520.0), 0x7C00);
        assert_eq!(bits(65520.0), 0x7BFF);
        for v in [0.0f32, 0.5, -2.0, 3.0e4, 2.0e4, 0.001953125] {
            assert_eq!(round(v), v, "{v}");
        }
        // Nearest, and idempotent.
        let v = 0.1234567f32;
        assert!((round(v) - v).abs() <= v * 2f32.powi(-11));
        assert_eq!(round(round(v)), round(v));
    }
}
