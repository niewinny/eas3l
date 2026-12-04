//! The Taper modifier's step factor on the real CPU kernel.
//!
//! `proofs/ChiselProofs/TaperModifier.lean` proves, for the formulas, that
//! a tapered field times `min(1, 1 - amount) / (1 + |amount| * radius / width)`
//! is a safe march step for every sample. This test ties the code to that: with
//! the window and radius the compiler resolves, a step of the kernel's field
//! times that factor never reaches the solid, and a full step does.

use eas3l_compile::build_scene;
use eas3l_compile::compile::RawModifier;
use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
use eas3l_compile::ir::{ChainIR, ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_schema::opcodes::OP_TAPER;

/// A cylinder of radius 1.2 and height 4 along Z with a Taper along Z. A
/// cylinder keeps the general warp; a Box would take the constructed taper.
fn tapered(amount: f32) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims: vec![RawPrim {
            obj: ObjectId(1),
            world_matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bbox_center: [0.0; 3],
            prim_type: eas3l_schema::primitives::PRIM_CYLINDER,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [1.2, 1.2, 2.0],
            min_scale_unused: 0.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.8, 0.8, 0.8],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: Default::default(),
        }],
        modifiers: vec![RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_TAPER as i32,
            source_idx: 0,
            slot_entry: Some(PrimMirrorEntry {
                origin: [0.0; 4],
                axis_x: [1.0, 0.0, 0.0, 0.0],
                axis_y: [0.0, 1.0, 0.0, 0.0],
                axis_z: [0.0, 0.0, 1.0, 0.0],
                flags: 2,
                flip_flags: 1,
                blend_radius: amount,
                ..Default::default()
            }),
            ..Default::default()
        }],
        modifier_ranges: vec![(0, 1)],
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1)],
        mix: None,
    }
}

fn built(raw: &RawChainDelta) -> ChainIR {
    let scene = build_scene(&SceneDelta {
        dirty: vec![raw.clone()],
        removed: Vec::new(),
        full_resync: true,
    });
    assert_eq!(scene.chains.len(), 1);
    let chain = scene
        .chains
        .into_iter()
        .next()
        .map(std::sync::Arc::unwrap_or_clone)
        .unwrap();
    assert!(!chain.truncated);
    chain
}

/// `taperModifierW` from the slot the compiler resolved: the clamped amount,
/// the window `origin.w .. _pad5` and the radius in `flip_flags`.
fn shipped_factor(chain: &ChainIR) -> f64 {
    let ops: Vec<_> = chain
        .instructions
        .iter()
        .filter(|ins| ins.op_type == OP_TAPER as i32)
        .collect();
    assert_eq!(ops.len(), 1, "one Taper op");
    assert_eq!(ops[0].aux1, 0.0, "the general warp, not the Box taper");
    let slot = &chain.mirror_slots[ops[0].idx as usize];
    let width = f64::from(f32::from_bits(slot._pad5 as u32)) - f64::from(slot.origin[3]);
    let radius = f64::from(f32::from_bits(slot.flip_flags as u32));
    assert!(width > 3.9 && width < 4.2, "window width {width}");
    assert!(radius > 1.19 && radius < 1.8, "radius {radius}");
    let amount = f64::from(slot.blend_radius).clamp(-1.0, 0.99);
    1.0f64.min(1.0 - amount) / (1.0 + amount.abs() * radius / width)
}

/// How many of the scanned march steps reach the solid. From every sample
/// outside the shape, in each of 14 directions, a step of `field * factor` is
/// walked in 16 parts; a part where the field is not positive is a crossing.
fn crossings(raw: &RawChainDelta, factor: f64) -> usize {
    let compiled = compile_chain(raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    let field = |p: [f64; 3]| compiled.evaluator.evaluate_single_exact(p);
    let mut directions: Vec<[f64; 3]> = Vec::new();
    for x in [-1.0f64, 0.0, 1.0] {
        for y in [-1.0f64, 0.0, 1.0] {
            for z in [-1.0f64, 0.0, 1.0] {
                let n = (x * x + y * y + z * z).sqrt();
                if n == 1.0 || n > 1.7 {
                    directions.push([x / n, y / n, z / n]);
                }
            }
        }
    }
    assert_eq!(directions.len(), 14);
    let mut outside = 0usize;
    let mut found = 0usize;
    for ix in 0..15 {
        for iy in 0..15 {
            for iz in 0..13 {
                let p = [
                    -3.5 + 0.5 * f64::from(ix) + 0.037,
                    -3.5 + 0.5 * f64::from(iy) + 0.071,
                    -3.0 + 0.5 * f64::from(iz) + 0.013,
                ];
                let d = field(p);
                if d <= 1e-6 {
                    continue;
                }
                outside += 1;
                let step = d * factor;
                for dir in &directions {
                    for part in 1..=16 {
                        let t = step * f64::from(part) / 16.0 * (1.0 - 1e-9);
                        let q = [p[0] + t * dir[0], p[1] + t * dir[1], p[2] + t * dir[2]];
                        if field(q) <= 0.0 {
                            found += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(outside > 1500, "the scan saw {outside} samples outside");
    found
}

#[test]
fn a_step_of_the_field_times_the_taper_factor_never_crosses_the_surface() {
    for amount in [0.3f32, 0.6, 0.95, -0.5, -1.0] {
        let raw = tapered(amount);
        let factor = shipped_factor(&built(&raw));
        assert_eq!(
            crossings(&raw, factor),
            0,
            "amount {amount} factor {factor}"
        );
    }
}

#[test]
fn a_full_step_crosses_a_strong_taper() {
    // The floor of the test above: the same scan must be able to fail. At
    // amount 0.6 the narrow end divides the cross-section by 0.4.
    let raw = tapered(0.6);
    assert!(shipped_factor(&built(&raw)) < 0.4);
    assert!(crossings(&raw, 1.0) > 0);
}
