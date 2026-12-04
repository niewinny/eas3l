use criterion::{black_box, criterion_group, criterion_main, Criterion};
use eas3l_meshing::mesher::{DualContouringMesher, MarchingCubesMesher, NoProgress};
use eas3l_meshing::qef::QEFSolver;
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_BOOLEAN, OP_EVAL_PRIM};
use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE};
use std::sync::Arc;

/// Build a small multi-primitive scene: sphere + box boolean union.
fn make_test_scene() -> SDFEvaluator {
    let sphere = Primitive {
        profile_payload: None,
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
    };

    let box_prim = Primitive {
        profile_payload: None,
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

fn bench_qef_solve(c: &mut Criterion) {
    c.bench_function("qef_solve", |b| {
        b.iter(|| {
            let mut qef = QEFSolver::new();
            qef.add([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
            qef.add([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
            qef.add([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
            qef.add([0.5, 0.5, 0.0], [0.707, 0.707, 0.0]);
            black_box(qef.solve(0.1))
        });
    });
}

fn bench_marching_cubes_64(c: &mut Criterion) {
    let eval = Arc::new(make_test_scene());
    let mesher = MarchingCubesMesher::new(eval, 64);
    let progress = NoProgress;
    c.bench_function("marching_cubes_res64", |b| {
        b.iter(|| {
            mesher.generate(
                black_box([-2.0, -2.0, -2.0]),
                black_box([2.0, 2.0, 2.0]),
                &progress,
            )
        });
    });
}

fn bench_dual_contouring_64(c: &mut Criterion) {
    let eval = Arc::new(make_test_scene());
    let mesher = DualContouringMesher::new(eval, 64);
    let progress = NoProgress;
    c.bench_function("dual_contouring_res64", |b| {
        b.iter(|| {
            mesher.generate(
                black_box([-2.0, -2.0, -2.0]),
                black_box([2.0, 2.0, 2.0]),
                &progress,
            )
        });
    });
}

criterion_group!(
    benches,
    bench_qef_solve,
    bench_marching_cubes_64,
    bench_dual_contouring_64,
);
criterion_main!(benches);
