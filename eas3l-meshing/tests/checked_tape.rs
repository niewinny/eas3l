//! Checked-tape jobs return original query failures without publishing a mesh.
use eas3l_meshing::adaptive::AdaptiveDualContouringMesher;
use eas3l_meshing::mesher::{
    DualContouringMesher, MarchingCubesMesher, MeshOutput, NoProgress, ProgressCallback,
};
use eas3l_sdf::evaluator::{
    Instruction, Primitive, PrimitiveMirror, SDFEvaluator, TapeErrorKind, OP_EVAL_PRIM,
    OP_FRAME_ENTER, OP_FRAME_EXIT, OP_SMOOTH_UNION_N, OP_TWIST,
};
use eas3l_sdf::primitives::PRIM_SPHERE;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn sphere(radius: f64, x: f64) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: [
            [1.0, 0.0, 0.0, -x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [radius; 3],
        bbox_min: [x - radius, -radius, -radius],
        bbox_max: [x + radius, radius, radius],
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
    }
}

fn frame(origin: [f64; 3]) -> PrimitiveMirror {
    PrimitiveMirror {
        origin,
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    }
}

fn framed_union() -> Arc<SDFEvaluator> {
    let mut placement = frame([0.25, -0.125, 0.5]);
    // Frame slots are proper rigid placements. Signed/nonuniform source
    // geometry remains inside the complete two-primitive field they move.
    placement.axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut source = sphere(0.75, -0.4);
    source.inv_matrix[0][0] = -0.5;
    source.inv_matrix[1][1] = 2.0;
    source.inv_matrix[2][2] = 0.8;
    source.min_scale = 0.5;
    source.bbox_min = [-0.7, -0.375, -0.9375];
    source.bbox_max = [2.3, 0.375, 0.9375];
    let tape = vec![
        Instruction {
            op: OP_FRAME_ENTER,
            idx: 0,
            pad0: 4,
            ..Default::default()
        },
        Instruction {
            op: OP_EVAL_PRIM,
            idx: 0,
            dst: 0,
            ..Default::default()
        },
        Instruction {
            op: OP_EVAL_PRIM,
            idx: 1,
            dst: 1,
            ..Default::default()
        },
        Instruction {
            op: OP_SMOOTH_UNION_N,
            idx: 2,
            pad0: 0x10,
            dst: 2,
            blend: 0.125,
            ..Default::default()
        },
        Instruction {
            op: OP_FRAME_EXIT,
            idx: 0,
            pad0: 4,
            src_a: 2,
            dst: 7,
            ..Default::default()
        },
    ];
    Arc::new(
        SDFEvaluator::try_new_with_instructions(
            vec![source, sphere(0.5, 0.4)],
            tape,
            vec![placement],
        )
        .unwrap(),
    )
}

fn refusing_field() -> Arc<SDFEvaluator> {
    let mut warp = frame([0.0; 3]);
    warp.flags = 2;
    warp.blend_radius = 1.0e300;
    let twist = Instruction {
        op: OP_TWIST,
        idx: 1,
        ..Default::default()
    };
    // Each warp is finite/admissible. The combined correction product can
    // become unrepresentable, as in the evaluator's real numeric-error gate.
    let tape = vec![
        Instruction {
            op: OP_FRAME_ENTER,
            idx: 0,
            pad0: 4,
            ..Default::default()
        },
        twist.clone(),
        twist,
        Instruction {
            op: OP_EVAL_PRIM,
            idx: 0,
            dst: 0,
            ..Default::default()
        },
        Instruction {
            op: OP_FRAME_EXIT,
            idx: 0,
            pad0: 4,
            src_a: 0,
            dst: 0,
            ..Default::default()
        },
    ];
    Arc::new(
        SDFEvaluator::try_new_with_instructions(
            vec![sphere(1.0, 0.0)],
            tape,
            vec![frame([0.0; 3]), warp],
        )
        .unwrap(),
    )
}

fn assert_empty(mesh: &MeshOutput) {
    assert!(mesh.vertices.is_empty());
    assert!(mesh.face_indices.is_empty());
    assert!(mesh.face_sizes.is_empty());
    assert!(mesh.loop_starts.is_empty());
}

fn assert_same(a: &MeshOutput, b: &MeshOutput) {
    assert_eq!(
        a.vertices.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.vertices.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a.face_indices, b.face_indices);
    assert_eq!(a.face_sizes, b.face_sizes);
    assert_eq!(a.loop_starts, b.loop_starts);
}

#[test]
fn framed_n_way_tape_produces_a_complete_finite_adaptive_mesh() {
    let evaluator = framed_union();
    assert!(evaluator.has_checked_tape_ops());
    let mesher = AdaptiveDualContouringMesher::new(evaluator.clone(), 16, 1, 30.0);
    let mesh = mesher
        .try_generate([-2.5; 3], [2.5; 3], &NoProgress)
        .unwrap();
    assert!(!mesh.vertices.is_empty());
    assert!(!mesh.face_indices.is_empty());
    assert_eq!(mesh.vertices.len() % 3, 0);
    assert_eq!(mesh.face_sizes.len(), mesh.loop_starts.len());
    assert_eq!(
        mesh.face_sizes.iter().map(|n| *n as usize).sum::<usize>(),
        mesh.face_indices.len()
    );
    assert!(mesh.vertices.iter().all(|v| v.is_finite()));
    assert!(mesh
        .face_indices
        .iter()
        .all(|index| *index >= 0 && (*index as usize) < mesh.vertices.len() / 3));
    let points: Vec<[f64; 3]> = mesh
        .vertices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p.map(f64::from))
        .collect();
    // One base-cell bound on residual, including ordinary f32 mesh storage.
    let base_cell = 5.0 * 32.0 / 30.0 / 16.0;
    let values = evaluator.try_evaluate_exact(&points).unwrap();
    assert!(values.iter().all(|v| v.is_finite() && v.abs() < base_cell));
}

#[test]
fn numeric_query_refusal_is_recoverable_and_does_not_poison_later_jobs() {
    let good = AdaptiveDualContouringMesher::new(framed_union(), 8, 1, 30.0);
    let before = good.try_generate([-2.5; 3], [2.5; 3], &NoProgress).unwrap();
    assert!(!before.vertices.is_empty());
    let field = refusing_field();
    let expected = field
        .try_evaluate_single_exact([1.0, 0.0, 0.0])
        .unwrap_err();
    let failing = AdaptiveDualContouringMesher::new(field.clone(), 8, 1, 30.0);
    for _ in 0..2 {
        let issue = match failing.try_generate([-1.2; 3], [1.2; 3], &NoProgress) {
            Err(issue) => issue,
            Ok(_) => panic!("an unrepresentable checked query must not publish a mesh"),
        };
        assert_eq!(issue.kind, TapeErrorKind::Numeric);
        assert_eq!(issue.code(), expected.code());
        assert_eq!(issue.instruction, expected.instruction);
        assert_eq!(issue.message, expected.message);
    }
    assert_eq!(
        field
            .try_evaluate_single_exact([1.0, 0.0, 0.0])
            .unwrap_err(),
        expected
    );
    let after = good.try_generate([-2.5; 3], [2.5; 3], &NoProgress).unwrap();
    assert_same(&before, &after);
}

struct CancelAtRefinement(AtomicBool);
impl ProgressCallback for CancelAtRefinement {
    fn report(&self, _progress: f64, message: &str) {
        if message == "Refining octree..." {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[test]
fn checked_cancellation_and_degenerate_domains_keep_the_empty_contract() {
    let bad = AdaptiveDualContouringMesher::new(refusing_field(), 8, 1, 30.0);
    let already_cancelled = CancelAtRefinement(AtomicBool::new(true));
    assert_empty(
        &bad.try_generate([-1.2; 3], [1.2; 3], &already_cancelled)
            .unwrap(),
    );
    assert_empty(&bad.try_generate([0.0; 3], [0.0; 3], &NoProgress).unwrap());
    let good = AdaptiveDualContouringMesher::new(framed_union(), 8, 1, 30.0);
    let cancel = CancelAtRefinement(AtomicBool::new(false));
    assert_empty(&good.try_generate([-2.5; 3], [2.5; 3], &cancel).unwrap());
    assert!(cancel.is_cancelled());
    assert!(!good
        .try_generate([-2.5; 3], [2.5; 3], &NoProgress)
        .unwrap()
        .vertices
        .is_empty());
}

#[test]
fn ordinary_try_generate_keeps_the_existing_sphere_fingerprint() {
    let field = Arc::new(SDFEvaluator::new_with_instructions(
        vec![sphere(1.0, 0.0)],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        Vec::new(),
    ));
    assert!(!field.has_checked_tape_ops());
    let mesher = AdaptiveDualContouringMesher::new(field, 8, 0, 30.0);
    let mesh = mesher
        .try_generate([-1.4; 3], [1.4; 3], &NoProgress)
        .unwrap();
    let legacy = mesher.generate([-1.4; 3], [1.4; 3], &NoProgress);
    assert_same(&mesh, &legacy);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    };
    eat(&(mesh.vertices.len() as u64).to_le_bytes());
    for value in &mesh.vertices {
        eat(&value.to_bits().to_le_bytes());
    }
    eat(&(mesh.face_indices.len() as u64).to_le_bytes());
    for value in &mesh.face_indices {
        eat(&(*value as u64).to_le_bytes());
    }
    eat(&(mesh.face_sizes.len() as u64).to_le_bytes());
    for value in &mesh.face_sizes {
        eat(&(*value as u64).to_le_bytes());
    }
    for value in &mesh.loop_starts {
        eat(&(*value as u64).to_le_bytes());
    }
    // Existing adaptive_dc_parity.rs oracle, not regenerated by this change.
    assert_eq!(hash, 0x3c63_9b97_9e0a_9df8);
}

fn uniform_mesh(
    dual: bool,
    evaluator: Arc<SDFEvaluator>,
    progress: &dyn ProgressCallback,
) -> Result<MeshOutput, eas3l_sdf::evaluator::TapeError> {
    if dual {
        DualContouringMesher::new(evaluator, 16).try_generate([-2.5; 3], [2.5; 3], progress)
    } else {
        MarchingCubesMesher::new(evaluator, 16).try_generate([-2.5; 3], [2.5; 3], progress)
    }
}

#[test]
fn both_uniform_meshers_produce_finite_checked_surfaces() {
    for dual in [false, true] {
        let field = framed_union();
        let mesh = uniform_mesh(dual, field.clone(), &NoProgress).unwrap();
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.face_indices.is_empty());
        assert!(mesh.vertices.iter().all(|value| value.is_finite()));
        assert_eq!(mesh.face_sizes.len(), mesh.loop_starts.len());
        assert_eq!(
            mesh.face_sizes.iter().sum::<i32>() as usize,
            mesh.face_indices.len()
        );
        assert!(mesh
            .face_indices
            .iter()
            .all(|index| { *index >= 0 && (*index as usize) < mesh.vertices.len() / 3 }));
        let points: Vec<[f64; 3]> = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|point| point.map(f64::from))
            .collect();
        // The requested domain plus the established one-cell margin spans
        // 5.625 units. One lattice cell bounds this field's mesh residual.
        let values = field.try_evaluate_exact(&points).unwrap();
        assert!(values.iter().all(|value| value.abs() < 5.625 / 16.0));
    }
}

#[test]
fn both_uniform_meshers_return_original_numeric_errors_and_remain_usable() {
    let bad = refusing_field();
    let expected = bad.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap_err();
    for dual in [false, true] {
        let good = framed_union();
        let before = uniform_mesh(dual, good.clone(), &NoProgress).unwrap();
        for _ in 0..2 {
            let issue = match uniform_mesh(dual, bad.clone(), &NoProgress) {
                Err(issue) => issue,
                Ok(_) => panic!("a failed sample must not publish a partial uniform mesh"),
            };
            assert_eq!(issue, expected);
        }
        let cancelled = CancelAtRefinement(AtomicBool::new(true));
        assert_empty(&uniform_mesh(dual, bad.clone(), &cancelled).unwrap());
        assert_same(&before, &uniform_mesh(dual, good, &NoProgress).unwrap());
    }
}
