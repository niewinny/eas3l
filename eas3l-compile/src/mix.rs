//! Mix-Shader overlay evaluation (CPU mirror of the viewport's
//! `material_blend.wgsl::evalChainMaterial` overlay block).
//!
//! The viewport applies the chain's Mix-Shader overlay AFTER the lockstep
//! colour walk: it evaluates the FIELD primitive's signed distance at the
//! surface point, converts it to a factor with
//! `smoothstep(hw, -hw, d)` (`hw = max(smoothness, 0.001)`), and mixes the
//! walked colour toward the Shader-B colour. Convert's vertex-colour bake
//! calls [`apply_mix_overlay`] with the same `MixField` the GPU material
//! table is packed from (`pack_chain_material_bytes`), so the baked colours
//! match the screen.
//!
//! Field distance mirrors `evalMixField`'s external-field branch:
//! `evalPrimitive(pType, invMat * p, rounding, 0, 0, shapeParam, halfExt,
//! 0, 0, 0) * minScale`. CURVE-family fields have no packed vertex buffer
//! in the overlay entry (same on the GPU), so they degrade identically on
//! both sides.

use crate::ir::MixField;

/// Signed distance of the overlay FIELD primitive at world point `p` —
/// the external-field branch of `evalMixField` in f64 (inputs upcast from
/// the f32 wire values, like the rest of the CPU mirrors).
pub fn eval_mix_field_distance(mix: &MixField, p: [f64; 3]) -> f64 {
    let m = &mix.inv_matrix; // column-major, WORLD → Mix-field coordinates
    let (x, y, z) = (p[0], p[1], p[2]);
    let lx = m[0] as f64 * x + m[4] as f64 * y + m[8] as f64 * z + m[12] as f64;
    let ly = m[1] as f64 * x + m[5] as f64 * y + m[9] as f64 * z + m[13] as f64;
    let lz = m[2] as f64 * x + m[6] as f64 * y + m[10] as f64 * z + m[14] as f64;
    let d = eas3l_sdf::primitives::eval_primitive(
        mix.field_type,
        [lx, ly, lz],
        mix.rounding as f64,
        0.0, // profile — the overlay entry carries none (GPU passes 0)
        0.0, // chamfer_smooth
        mix.shape_param as f64,
        [
            mix.half_extents[0] as f64,
            mix.half_extents[1] as f64,
            mix.half_extents[2] as f64,
        ],
        0.0, // precomp_cone_n_x — GPU's evalPrimitive derives none here
        0.0, // precomp_cone_n_y
        0.0, // bevel
        0.0, // bevel_profile
        0.0, // bevel_chamfer_smooth
        0.0, // taper: the overlay entry carries none (GPU passes 0)
    );
    d * mix.min_scale as f64
}

/// Mix every `rgba` colour toward the overlay's Shader-B colour by the
/// field-distance factor — the exact `evalChainMaterial` tail:
/// `factor = smoothstep(hw, -hw, d)`, `color = mix(color, mixColor, factor)`,
/// with the GPU's `d < 1e9` invalid-field guard. `rgba` and `points` are
/// parallel (one colour per surface point); alpha is left untouched.
pub fn apply_mix_overlay(rgba: &mut [[f32; 4]], points: &[[f64; 3]], mix: &MixField) {
    let hw = f64::from(mix.smoothness).max(0.001);
    for (c, p) in rgba.iter_mut().zip(points.iter()) {
        let d = eval_mix_field_distance(mix, *p);
        if d >= 1e9 {
            continue; // invalid field — GPU leaves the walked colour
        }
        // WGSL smoothstep(edge0=hw, edge1=-hw, d): t decreasing in d.
        let t = ((d - hw) / (-2.0 * hw)).clamp(0.0, 1.0);
        let f = (t * t * (3.0 - 2.0 * t)) as f32;
        c[0] += (mix.color[0] - c[0]) * f;
        c[1] += (mix.color[1] - c[1]) * f;
        c[2] += (mix.color[2] - c[2]) * f;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];

    fn sphere_field(r: f32, smoothness: f32) -> MixField {
        MixField {
            color: [1.0, 1.0, 1.0],
            smoothness,
            field_type: crate::schema::primitives::PRIM_SPHERE,
            rounding: 0.0,
            min_scale: 1.0,
            shape_param: 0.0,
            half_extents: [r, r, r],
            inv_matrix: IDENTITY,
        }
    }

    #[test]
    fn field_distance_is_the_prim_sdf() {
        let mix = sphere_field(1.0, 0.1);
        assert!((eval_mix_field_distance(&mix, [0.0, 0.0, 0.0]) - (-1.0)).abs() < 1e-9);
        assert!((eval_mix_field_distance(&mix, [2.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn overlay_factor_matches_wgsl_smoothstep() {
        let mix = sphere_field(1.0, 0.1);
        let points = [
            [0.0, 0.0, 0.0], // deep inside: d=-1   → factor 1 → full mix colour
            [1.0, 0.0, 0.0], // surface:    d=0    → factor 0.5 → midpoint
            [3.0, 0.0, 0.0], // far out:    d=2    → factor 0 → untouched
        ];
        let mut rgba = [[0.0f32, 0.0, 0.0, 1.0]; 3];
        apply_mix_overlay(&mut rgba, &points, &mix);
        assert!((rgba[0][0] - 1.0).abs() < 1e-6, "inside → mix colour");
        assert!((rgba[1][0] - 0.5).abs() < 1e-6, "surface → 50/50");
        assert!(rgba[2][0].abs() < 1e-6, "outside → untouched");
        for c in &rgba {
            assert_eq!(c[3], 1.0, "alpha untouched");
        }
    }

    #[test]
    fn min_scale_scales_the_distance() {
        let mut mix = sphere_field(1.0, 0.1);
        mix.min_scale = 0.5;
        assert!((eval_mix_field_distance(&mix, [3.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
    }
}
