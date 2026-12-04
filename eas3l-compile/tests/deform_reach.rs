//! Twist and Bend step factors on the real CPU kernel.
//!
//! `proofs/ChiselProofs/StepFactors.lean` proves, for the formulas, that a
//! twisted or bent field times a factor built from the content's reach is a
//! safe march step. These tests tie the code to that: the compiler stamps a
//! reach that covers the content, and a step of the kernel's field times the
//! proven factor never crosses the surface, at sizes well past a unit from the
//! deform axis. The factor used before reach existed, `1 / (1 + |k|)`, steps
//! through the same shapes, which is what keeps this test honest.

use eas3l_compile::build_scene;
use eas3l_compile::compile::{RawModifier, OP_BEND, OP_TWIST};
use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
use eas3l_compile::ir::{ChainIR, ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};
use eas3l_compile::layout::PrimMirrorEntry;

const MOD_TWIST: i32 = eas3l_schema::modifiers::MOD_TWIST as i32;
const MOD_BEND: i32 = eas3l_schema::modifiers::MOD_BEND as i32;

/// A plate 2 wide, 0.05 thick and 6 tall, standing 3 units from the origin.
fn plate() -> RawPrim {
    RawPrim {
        obj: ObjectId(1),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: eas3l_schema::primitives::PRIM_BOX,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0, 0.025, 3.0],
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
    }
}

fn frame(axes: [[f32; 3]; 3], strength: f32) -> PrimMirrorEntry {
    PrimMirrorEntry {
        origin: [0.0; 4],
        axis_x: [axes[0][0], axes[0][1], axes[0][2], 0.0],
        axis_y: [axes[1][0], axes[1][1], axes[1][2], 0.0],
        axis_z: [axes[2][0], axes[2][1], axes[2][2], 0.0],
        flags: 2, // about / along Z
        flip_flags: 0,
        blend_radius: strength,
        _pad5: 0,
    }
}

const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn raw_chain(modifier_type: i32, slot: PrimMirrorEntry) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims: vec![plate()],
        modifiers: vec![RawModifier {
            modifier_type,
            source_idx: 0,
            target_idx: 0,
            operation: 0,
            slot_entry: Some(slot),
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

/// The reach stamped on the chain's one deform op.
fn stamped_reach(chain: &ChainIR, op: i32) -> f32 {
    let ops: Vec<_> = chain
        .instructions
        .iter()
        .filter(|ins| ins.op_type == op)
        .collect();
    assert_eq!(ops.len(), 1, "one deform op");
    ops[0].aux1
}

/// The proven factor: `1 / sqrt(1 + m^2/2 + m sqrt(1 + m^2/4))` for a twist and
/// `1 / (1 + m)` for a bend, `m = |k| * reach`.
fn proven_factor(twist: bool, strength: f64, reach: f64) -> f64 {
    let m = strength.abs() * reach;
    if twist {
        1.0 / (1.0 + 0.5 * m * m + m * (1.0 + 0.25 * m * m).sqrt()).sqrt()
    } else {
        1.0 / (1.0 + m)
    }
}

#[test]
fn the_stamped_reach_covers_the_content() {
    // Twist about Z: the plate's far corners are hypot(4, 0.025) from the axis.
    let twist = built(&raw_chain(MOD_TWIST, frame(IDENTITY, 1.0)));
    let reach = f64::from(stamped_reach(&twist, OP_TWIST));
    assert!(
        (4.0f64.hypot(0.025)..4.2).contains(&reach),
        "twist reach {reach}"
    );

    // Bend along Z turns the (Z, X) plane: the far corners are hypot(3, 4) out.
    let bend = built(&raw_chain(MOD_BEND, frame(IDENTITY, 1.0)));
    let reach = f64::from(stamped_reach(&bend, OP_BEND));
    assert!((5.0..5.2).contains(&reach), "bend reach {reach}");
}

#[test]
fn a_frame_that_is_not_orthonormal_keeps_no_reach() {
    // Unit axes that are not at right angles: the proofs do not cover this
    // frame, so the op keeps zero and the VMs keep the older factor.
    let skewed = [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
    for (modifier, op) in [(MOD_TWIST, OP_TWIST), (MOD_BEND, OP_BEND)] {
        let chain = built(&raw_chain(modifier, frame(skewed, 1.0)));
        assert_eq!(stamped_reach(&chain, op), 0.0);
    }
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
    let mut found = 0usize;
    for ix in 0..11 {
        for iy in 0..11 {
            for iz in 0..9 {
                let p = [
                    -5.0 + f64::from(ix) + 0.137,
                    -5.0 + f64::from(iy) + 0.071,
                    -4.0 + f64::from(iz) + 0.213,
                ];
                let d = field(p);
                if d <= 1e-6 {
                    continue;
                }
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
    found
}

#[test]
fn a_step_of_the_field_times_its_factor_never_crosses_the_surface() {
    for (modifier, op, twist) in [(MOD_TWIST, OP_TWIST, true), (MOD_BEND, OP_BEND, false)] {
        for strength in [0.5f32, 1.0, -1.0, 3.0] {
            let raw = raw_chain(modifier, frame(IDENTITY, strength));
            let reach = f64::from(stamped_reach(&built(&raw), op));
            let factor = proven_factor(twist, f64::from(strength), reach);
            assert_eq!(
                crossings(&raw, factor),
                0,
                "twist={twist} strength={strength} reach={reach} factor={factor}"
            );
        }
    }
}

#[test]
fn the_factor_used_before_reach_existed_steps_through() {
    // The floor of the test above: the same scan must be able to fail. Three
    // units out, 1 / (1 + |k|) lets a step pass through the plate.
    for modifier in [MOD_TWIST, MOD_BEND] {
        let raw = raw_chain(modifier, frame(IDENTITY, 1.0));
        assert!(
            crossings(&raw, 1.0 / (1.0 + 1.0)) > 0,
            "modifier {modifier}"
        );
    }
}
