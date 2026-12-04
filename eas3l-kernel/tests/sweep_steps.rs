//! The path Sweep's march step on the real CPU kernel, with the frames the
//! preparation writes.
//!
//! `proofs/ChiselProofs/Sweep.lean` proves, for the formulas, that the
//! sweep's point map never spreads two points apart along a run and around a
//! mitered corner, and that it tears where a path passes itself. These tests
//! tie the code to that. Around a sharp and a rounded corner, in and out of
//! the path's plane, a full step of the swept field never reaches the solid:
//! no factor is needed there. Where the path passes itself the legacy factor
//! steps into the neighbouring pass, and the factor the proof gives
//! for that tear does not. A profile centred on the path does not jump there.

use eas3l_compile::cpu::compile_chain;
use eas3l_kernel::modeling::identity_matrix;
use eas3l_kernel::modeling::preparation::{
    prepare_scope, PreparationPolicy, ScopeInput, ScopeSpec, SweepPoint,
};
use eas3l_kernel::{CpuCompileOptions, CpuInputs};
use eas3l_model::{ChainKind, ObjectId, RawChainDelta, RawModifier, RawPrim};

const OP_CURVE_SWEEP: i32 = eas3l_schema::opcodes::OP_CURVE_SWEEP as i32;

/// A bar along the home Z axis: `half` its section's half sizes, `offset` how
/// far the section sits from the path.
fn bar(offset: [f64; 2], half: [f32; 2]) -> RawPrim {
    RawPrim {
        obj: ObjectId(1),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, offset[0], offset[1], 0.0,
            1.0,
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
        half_extents: [half[0], half[1], 5.0],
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

/// The bar swept along `points`, each with its corner rounding, prepared the
/// way the add-on's Sweep modifier is.
fn swept(points: &[([f64; 3], f64)], prim: RawPrim) -> RawChainDelta {
    let input = ScopeInput {
        world: identity_matrix(),
        pivot: None,
        half_extents: [1.0; 3],
        bbox_center: None,
        spec: ScopeSpec::Sweep {
            points: points
                .iter()
                .map(|(co, rounding)| SweepPoint {
                    co: *co,
                    rounding: *rounding,
                })
                .collect(),
        },
    };
    let prepared = prepare_scope(&input, None, PreparationPolicy::default())
        .unwrap()
        .unwrap();
    let home = prepared.entry.as_ref().unwrap().to_slot().unwrap();
    let nodes = prepared
        .fence
        .iter()
        .map(|node| node.to_slot().unwrap())
        .collect();
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims: vec![prim],
        modifiers: vec![RawModifier {
            modifier_type: prepared.modifier_type,
            source_idx: 0,
            target_idx: prepared.target_idx,
            operation: 0,
            slot_entry: Some(home),
            fence_entries: nodes,
            ..Default::default()
        }],
        modifier_ranges: vec![(0, 1)],
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1)],
        mix: None,
    };
    let built = eas3l_compile::build_chain(&raw);
    assert!(!built.truncated);
    assert_eq!(
        built
            .instructions
            .iter()
            .filter(|ins| ins.op_type == OP_CURVE_SWEEP)
            .count(),
        1,
        "the chain is a path sweep"
    );
    raw
}

/// How many of the scanned march steps reach the solid. From every sample
/// outside the shape in a 9 x 9 x 5 grid about `centre`, in each of 14
/// directions, a step of `field * factor` is walked in 16 parts; a part where
/// the field is not positive is a crossing.
fn crossings(raw: &RawChainDelta, factor: f64, centre: [f64; 3]) -> usize {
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
    for ix in 0..9 {
        for iy in 0..9 {
            for iz in 0..5 {
                let p = [
                    centre[0] - 4.0 + f64::from(ix) + 0.137,
                    centre[1] - 4.0 + f64::from(iy) + 0.071,
                    centre[2] - 2.0 + f64::from(iz) + 0.213,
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
    assert!(outside > 300, "the scan saw {outside} samples outside");
    found
}

/// Legs 40 long, so the scanned corners are far from the path's ends and from
/// every other run. The last leg leaves the plane of the first two.
fn cornered(rounding: f64) -> Vec<([f64; 3], f64)> {
    vec![
        ([-40.0, 0.0, 0.0], 0.0),
        ([0.0, 0.0, 0.0], rounding),
        ([0.0, 40.0, 0.0], rounding),
        ([0.0, 40.0, 40.0], 0.0),
    ]
}

#[test]
fn the_carried_frame_puts_the_bar_on_the_same_side_of_every_run() {
    let raw = swept(&cornered(0.0), bar([0.6, 0.25], [0.5, 0.2]));
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    let field = |p: [f64; 3]| compiled.evaluator.evaluate_single_exact(p);
    // First run along +X: its frame's X is world Y, its Y world Z.
    assert!(field([-10.0, 0.6, 0.25]) < -0.15);
    // After the turn to +Y the frame's X is world -X.
    assert!(field([-0.6, 10.0, 0.25]) < -0.15);
    // After the turn to +Z the frame's Y is world -Y.
    assert!(field([-0.6, 40.0 - 0.25, 10.0]) < -0.15);
    // The mirror images of those points are outside.
    assert!(field([-10.0, -0.6, -0.25]) > 0.3);
    assert!(field([0.6, 10.0, -0.25]) > 0.3);
}

#[test]
fn a_full_step_never_crosses_around_a_corner() {
    // An off-centre section that is not square: the hardest profile for a
    // frame that came out turned or mirrored at a corner.
    for rounding in [0.0, 3.0] {
        let raw = swept(&cornered(rounding), bar([0.6, 0.25], [0.5, 0.2]));
        for corner in [[0.0, 0.0, 0.0], [0.0, 40.0, 0.0]] {
            assert_eq!(
                crossings(&raw, 1.0, corner),
                0,
                "rounding {rounding} corner {corner:?}"
            );
            // The floor: the same scan must be able to fail.
            assert!(
                crossings(&raw, 1.5, corner) > 0,
                "rounding {rounding} corner {corner:?}"
            );
        }
    }
}

/// A path that winds once and passes under its own first run, 2 below it and
/// running the same way.
fn wound() -> Vec<([f64; 3], f64)> {
    [
        [-40.0, 0.0, 0.0],
        [40.0, 0.0, 0.0],
        [40.0, 30.0, 0.0],
        [-50.0, 30.0, 0.0],
        [-50.0, -2.0, 0.0],
        [40.0, -2.0, 0.0],
    ]
    .into_iter()
    .map(|co| (co, 0.0))
    .collect()
}

#[test]
fn where_the_path_passes_itself_the_fixed_factor_steps_through() {
    // A rod 0.6 square carried 0.6 to the left of the path: the two passes'
    // rods stay 0.8 apart and neither reaches the half-way plane y = -1.
    let raw = swept(&wound(), bar([0.6, 0.0], [0.3, 0.3]));
    let between = [0.0, -1.0, 0.0];
    assert!(crossings(&raw, 0.7, between) > 0);
    // `tear_safe_step`: the tear is 1 from both passes and the rod reaches
    // hypot(0.9, 0.3) from the path.
    let reach = 0.9f64.hypot(0.3);
    assert_eq!(crossings(&raw, (1.0 - reach) / (1.0 + reach), between), 0);
}

#[test]
fn the_natural_end_can_meet_a_branch_with_the_opposite_sign() {
    let raw = swept(&wound(), bar([0.6, 0.0], [0.3, 0.3]));
    assert!(eas3l_compile::sweep::is_guarded_sweep_box(
        &eas3l_compile::build_chain(&raw)
    ));
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    let field = |x| compiled.evaluator.evaluate_single_exact([x, 0.6, 0.0]);
    // At this x the starting endpoint and the final straight run are equally
    // close. The natural cap extends five units behind the start, across
    // that boundary. An arbitrarily short displacement changes sign.
    let switch = -40.0 - (2.6_f64.powi(2) - 0.6_f64.powi(2)).sqrt();
    for delta in [0.001, 0.00001, 0.0000001] {
        assert!(field(switch - delta) > 1.0);
        assert!(field(switch + delta) < -0.2);
    }
}

#[test]
fn a_centred_profile_reads_the_same_from_both_passes() {
    // The same path with the bar centred on it. The section coordinate still
    // jumps half way between the passes, from -1 to +1, but a centred box is
    // its own mirror image, so the swept field does not: a full step is safe.
    let raw = swept(&wound(), bar([0.0, 0.0], [0.5, 0.2]));
    assert_eq!(crossings(&raw, 1.0, [0.0, -1.0, 0.0]), 0);
}

#[test]
fn straight_sweep_guard_uses_the_geometry_and_the_terminal_tape() {
    use eas3l_compile::{build_chain, sweep::is_guarded_sweep_box};
    let points = [([0., 0., 0.], 0.), ([3., 4., 1.], 0.), ([5., 2., 7.], 0.)];
    let mut chain = build_chain(&swept(&points, bar([0.6, 0.], [0.3, 0.3])));
    assert!(is_guarded_sweep_box(&chain), "a tilted polyline");
    chain.prims[0].rounding = 0.1;
    assert!(!is_guarded_sweep_box(&chain), "a different section field");
    chain.prims[0].rounding = 0.;
    chain.instructions.push(Default::default());
    assert!(
        !is_guarded_sweep_box(&chain),
        "another op can change the surface"
    );
    let rounded = build_chain(&swept(&cornered(3.), bar([0.6, 0.], [0.3, 0.3])));
    assert!(
        !is_guarded_sweep_box(&rounded),
        "fillet arcs have a different projection"
    );
}
