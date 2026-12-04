use criterion::{black_box, criterion_group, criterion_main, Criterion};
use std::time::Duration;

use eas3l_schema::opcodes::{
    OP_BOOLEAN, OP_EVAL_PRIM, OP_HARD_BOOLEAN, OP_POP_POINT, OP_PUSH_POINT,
};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator};
use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE};

/// Build a small multi-primitive scene: sphere + box boolean union.
fn make_test_scene() -> SDFEvaluator {
    let sphere = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [1.0, 1.0, 1.0],
        bbox_min: [-1.0, -1.0, -1.0],
        bbox_max: [1.0, 1.0, 1.0],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    };

    let box_prim = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, -0.5],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_BOX,
        rounding: 0.05,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [0.8, 0.8, 0.8],
        bbox_min: [-0.3, -0.8, -0.8],
        bbox_max: [1.3, 0.8, 0.8],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    };

    let eval = |idx| Instruction {
        op: OP_EVAL_PRIM,
        idx,
        ..Default::default()
    };
    let union = Instruction {
        op: OP_BOOLEAN,
        blend: 0.1,
        ..Default::default()
    };
    SDFEvaluator::new_with_instructions(
        vec![sphere, box_prim],
        vec![eval(0), eval(1), union],
        vec![],
    )
}

fn bench_evaluate_single(c: &mut Criterion) {
    let eval = make_test_scene();
    c.bench_function("evaluate_single", |b| {
        b.iter(|| eval.evaluate_single(black_box([0.5, 0.3, 0.1])));
    });
}

fn bench_evaluate_batch(c: &mut Criterion) {
    let eval = make_test_scene();
    // 10k points in a grid
    let mut points = Vec::with_capacity(10_000);
    for i in 0..22 {
        for j in 0..22 {
            for k in 0..22 {
                if points.len() >= 10_000 {
                    break;
                }
                let x = -2.0 + 4.0 * i as f64 / 21.0;
                let y = -2.0 + 4.0 * j as f64 / 21.0;
                let z = -2.0 + 4.0 * k as f64 / 21.0;
                points.push([x, y, z]);
            }
        }
    }
    c.bench_function("evaluate_10k_points", |b| {
        b.iter(|| eval.evaluate(black_box(&points)));
    });
}

fn grid_points(n: usize, half: f64) -> Vec<[f64; 3]> {
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n * n * n);
    for iz in 0..n {
        for iy in 0..n {
            for ix in 0..n {
                let x = -half + 2.0 * half * ix as f64 / (n - 1) as f64;
                let y = -half + 2.0 * half * iy as f64 / (n - 1) as f64;
                let z = -half + 2.0 * half * iz as f64 / (n - 1) as f64;
                pts.push([x, y, z]);
            }
        }
    }
    pts
}

// ----------------------------------------------------------------------------
// Stress test — chain scaling
//
// Question: why is a chain of 36 objects slow to evaluate?
// This benchmark family answers WHY by isolating each cost in the pipeline:
//
//   - `evaluate`             — the CPU mirror of one march step's tape walk
//                              (the viewport itself marches in WGSL: cs_main / evalInstructions).
//   - `evaluate_exact`       — used by various analysis paths that
//                              need cull-free SDF evaluation.
//
// Scene layout is the *worst case* for the envelope cull: spheres packed into
// a dense 3-D cluster so every primitive contributes at every point.
// ----------------------------------------------------------------------------

/// Build an `n`-sphere chain packed into a cube of side `cluster_side`.
/// Spheres are placed on a regular grid filling that cube (so e.g. n=36
/// gets `floor(cbrt(36)) = 3` per axis = 27 spheres + 9 extras tucked
/// into the next layer). Worst case for the envelope cull because every
/// primitive overlaps the cluster's centre region.
fn make_clustered_spheres_evaluator(n: usize, cluster_side: f64, radius: f64) -> SDFEvaluator {
    let per_axis = (n as f64).cbrt().ceil() as usize;
    let step = cluster_side / per_axis.max(1) as f64;
    let start = -0.5 * cluster_side + 0.5 * step;
    let mut prims: Vec<Primitive> = Vec::with_capacity(n);
    let mut instructions: Vec<Instruction> = Vec::with_capacity(2 + 2 * n);
    instructions.push(Instruction {
        op: OP_PUSH_POINT,
        idx: 0,
        blend: 0.0,
        profile: 0.0,
        smooth: 0.0,
        pad0: 0,
        aux1: 0.0,
        aux2: 0.0,
        ..Default::default()
    });
    let mut placed = 0;
    'fill: for iz in 0..per_axis {
        for iy in 0..per_axis {
            for ix in 0..per_axis {
                if placed >= n {
                    break 'fill;
                }
                let cx = start + ix as f64 * step;
                let cy = start + iy as f64 * step;
                let cz = start + iz as f64 * step;
                prims.push(Primitive {
                    inv_matrix: [
                        [1.0, 0.0, 0.0, -cx],
                        [0.0, 1.0, 0.0, -cy],
                        [0.0, 0.0, 1.0, -cz],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    prim_type: PRIM_SPHERE,
                    rounding: 0.0,
                    profile: 0.0,
                    chamfer_smooth: 0.0,
                    shape_param: 0.0,
                    half_extents: [radius, radius, radius],
                    bbox_min: [cx - radius, cy - radius, cz - radius],
                    bbox_max: [cx + radius, cy + radius, cz + radius],
                    min_scale: 1.0,
                    curve_faces: None,
                    precomp_r: 0.0,
                    cone_n_x: 0.0,
                    cone_n_y: 0.0,
                    is_cyclic: false,
                    bevel: 0.0,
                    bevel_profile: 0.0,
                    bevel_chamfer_smooth: 0.0,
                    taper: 0.0,
                    grid: None,
                    profile_payload: None,
                });
                instructions.push(Instruction {
                    op: OP_EVAL_PRIM,
                    idx: placed,
                    blend: 0.0,
                    profile: 0.0,
                    smooth: 0.0,
                    pad0: 0,
                    aux1: 0.0,
                    aux2: 0.0,
                    ..Default::default()
                });
                if placed > 0 {
                    instructions.push(Instruction {
                        op: OP_HARD_BOOLEAN,
                        idx: 0,
                        blend: 0.0,
                        profile: 0.0,
                        smooth: 0.0,
                        pad0: 0,
                        aux1: 0.0,
                        aux2: 0.0,
                        ..Default::default()
                    });
                }
                placed += 1;
            }
        }
    }
    instructions.push(Instruction {
        op: OP_POP_POINT,
        idx: 0,
        blend: 0.0,
        profile: 0.0,
        smooth: 0.0,
        pad0: 0,
        aux1: 0.0,
        aux2: 0.0,
        ..Default::default()
    });
    SDFEvaluator::new_with_instructions(prims, instructions, vec![])
}

/// SDF-eval scaling under chain primitive count. Two eval paths
/// reported per N so the ratio between them is visible at a glance.
fn bench_chain_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain_scaling");
    // Cap each measurement window — the bigger N values are slow and
    // criterion's default warmup × measurement is excessive.
    group.measurement_time(Duration::from_secs(5));
    group.warm_up_time(Duration::from_secs(1));
    group.sample_size(20);

    // Sweep the reported pain point and beyond. 36 ≈ the reported
    // chain, 100 ≈ "stress test" target, 200 ≈ ceiling.
    for &n_prims in &[10usize, 36, 100, 200] {
        let cluster_side = 2.0_f64;
        let eval = make_clustered_spheres_evaluator(n_prims, cluster_side, 0.15);

        // Points-of-interest: 32³ grid covering the cluster bbox + a
        // small halo. Mimics what a raymarch pass at a tight viewport
        // angle would query.
        let pts = grid_points(32, cluster_side);

        group.bench_function(format!("evaluate_{n_prims}prims"), |b| {
            b.iter(|| eval.evaluate(black_box(&pts)));
        });
        group.bench_function(format!("evaluate_exact_{n_prims}prims"), |b| {
            b.iter(|| eval.evaluate_exact(black_box(&pts)));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_evaluate_single,
    bench_evaluate_batch,
    bench_chain_scaling,
);
criterion_main!(benches);
