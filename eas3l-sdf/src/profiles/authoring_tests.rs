use super::{profile_min, profile_min_authoring};

#[test]
fn field_policy_preserves_original_profile_bits() {
    // Captured from the pre-policy eas3l-sdf rlib, before editing profiles.rs.
    // Six fixtures cover inward/outward/counts, smoothing and the hard cutoff.
    let cases = [
        (-0.37, 0.21, 0.8, 0.09),
        (0.013, -0.073, 0.14, 0.012),
        (0.19, 0.2, 0.31, 0.0),
        (-0.27, -0.91, 0.7, 0.00001),
        (0.4, 0.4, 1.0, 0.6),
        (-0.3, 0.2, 0.00001, 0.1),
    ];
    let mut hash = 0xcbf29ce484222325u64;
    for p in (5..=13).chain(32..=63) {
        for (a, b, k, s) in cases {
            for byte in profile_min(a, b, k, f64::from(p), s)
                .to_bits()
                .to_le_bytes()
            {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
    }
    assert_eq!(hash, 0xc08769eb9ee295bf);
}

#[test]
fn authoring_policy_preserves_independent_python_expression_bits() {
    // Frozen from the actual pre-port custom_profile_min function, evaluated
    // by Python's float/math operations; these are not another Rust formula.
    let cases: [(f64, f64, f64, f64, f64, u64); 22] = [
        (-0.37, 0.21, 0.8, 6.0, 0.09, 0xbfe21a2d316279c0),
        (0.013, -0.073, 0.14, 6.0, 0.012, 0xbfbe81d1a703a26f),
        (-0.37, 0.21, 0.8, 7.0, 0.09, 0xbfe2e147ae147ae2),
        (0.013, -0.073, 0.14, 7.0, 0.012, 0xbfc04189374bc6a8),
        (0.4, 0.4, 1.0, 7.0, 0.6, 0xbfc8dccccccccccc),
        (0.4, 0.4, 1.0, 8.0, 0.6, 0xbfde666666666666),
        (-0.37, 0.21, 0.8, 9.0, 0.09, 0xbfe21a2d316279c1),
        (0.013, -0.073, 0.14, 9.0, 0.012, 0xbfbe81d1a703a26f),
        (-0.37, 0.21, 0.8, 10.0, 0.09, 0xbfe2d8148cb9f00d),
        (0.013, -0.073, 0.14, 10.0, 0.012, 0xbfc029522f8c5c34),
        (-0.27, -0.91, 0.7, 10.0, 0.00001, 0xbfef0a29a4694b58),
        (-0.37, 0.21, 0.8, 11.0, 0.09, 0xbfe2b6b75633a507),
        (0.013, -0.073, 0.14, 11.0, 0.012, 0xbfbfe7208f0c14e2),
        (-0.27, -0.91, 0.7, 11.0, 0.00001, 0xbfef090b773e6217),
        (-0.37, 0.21, 0.8, 12.0, 0.09, 0xbfe2e140d23c5a54),
        (0.013, -0.073, 0.14, 12.0, 0.012, 0xbfc041415f03b1b8),
        (0.19, 0.2, 0.31, 12.0, 0.0, 0xbfb6c658f5f0e8d0),
        (-0.37, 0.21, 0.8, 13.0, 0.09, 0xbfdeb851eb851eb9),
        (-0.37, 0.21, 0.8, 32.0, 0.09, 0xbfd7ae147ae147ae),
        (-0.37, 0.21, 0.8, 33.0, 0.09, 0xbfe2b68cd4e40fae),
        (0.4, 0.4, 1.0, 62.0, 0.6, 0xbfb5b8a15b8a15b7),
        (0.4, 0.4, 1.0, 63.0, 0.6, 0xbfbc8253c8253c81),
    ];
    for (a, b, k, p, s, expected) in cases {
        assert_eq!(
            profile_min_authoring(a, b, k, p, s).to_bits(),
            expected,
            "profile{p} at{a},{b}"
        );
    }
}
