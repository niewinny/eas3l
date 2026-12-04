use eas3l_kernel::field::progress::{NoProgress, ProgressCallback};
use eas3l_kernel::modeling::{conversion::*, identity_matrix};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
fn request() -> FieldGridRequest {
    FieldGridRequest {
        world_bounds: Bounds {
            minimum: [-1.0; 3],
            maximum: [1.0; 3],
        },
        world_matrix: identity_matrix(),
        resolution: 4,
        padding: 1,
        surface_local: None,
        policy: ConversionPolicy {
            max_voxels: 216,
            points_per_batch: 17,
            ..Default::default()
        },
    }
}
#[test]
fn preflight_prices_the_complete_grid_before_sampling() {
    let mut input = request();
    let plan = FieldGridPlan::new(&input).unwrap();
    assert_eq!(plan.dims(), [6; 3]);
    assert_eq!(plan.origin(), [-1.5; 3]);
    assert_eq!(plan.spacing(), 0.5);
    assert_eq!(plan.sample_count(), 216);
    input.policy.max_voxels = 215;
    assert_eq!(FieldGridPlan::new(&input).unwrap_err().code, "CAPACITY");
    input.policy.max_voxels = 216;
    input.resolution = 0;
    assert!(FieldGridPlan::new(&input).is_err());
}
#[test]
fn batches_can_split_a_plane_and_sample_cell_centres() {
    let plan = FieldGridPlan::new(&request()).unwrap();
    let count = AtomicUsize::new(0);
    let asset = plan
        .sample(
            |points| {
                assert!(points.len() <= 17);
                count.fetch_add(points.len(), Ordering::Relaxed);
                points.iter().map(|p| p[0]).collect()
            },
            &NoProgress,
        )
        .unwrap();
    assert_eq!(count.load(Ordering::Relaxed), 216);
    assert_eq!(
        &*asset.asset.samples,
        &(0..216)
            .map(|i| -1.25 + 0.5 * (i % 6) as f32)
            .collect::<Vec<_>>()
    );
    assert_eq!(asset.lipschitz_before, 1.0);
}

#[test]
fn a_failed_sampling_batch_refuses_the_asset_and_the_plan_remains_usable() {
    use eas3l_kernel::modeling::ModelingError;
    let plan = FieldGridPlan::new(&request()).unwrap();
    let calls = AtomicUsize::new(0);
    let result = plan.try_sample(
        |points| {
            if calls.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(ModelingError::new(
                    "UNREPRESENTABLE_TAPE_QUERY",
                    "failed query",
                ));
            }
            Ok(points.iter().map(|point| point[0]).collect())
        },
        &NoProgress,
    );
    let issue = result
        .err()
        .expect("the incomplete grid must not be published");
    assert_eq!(issue.code, "UNREPRESENTABLE_TAPE_QUERY");
    assert_eq!(calls.load(Ordering::Relaxed), 2, "stop at the failed batch");
    let complete = plan
        .sample(
            |points| points.iter().map(|point| point[0]).collect(),
            &NoProgress,
        )
        .unwrap();
    assert_eq!(complete.asset.samples.len(), plan.sample_count());
    assert_eq!(plan.dims(), [6; 3]);
}

#[test]
fn native_checked_query_failure_is_returned_before_grid_publication() {
    use eas3l_kernel::{modeling::*, CpuCompileOptions, CpuInputs};
    use eas3l_sdf::evaluator::{
        Instruction, PrimitiveMirror, SDFEvaluator, OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT,
        OP_TWIST,
    };
    let shape = Shape::new(ShapeDescription {
        version: 1,
        output_id: "sphere".into(),
        nodes: vec![Node {
            id: "sphere".into(),
            op: Operation::Primitive {
                primitive: PrimitiveSpec::sphere(0.5),
            },
        }],
    })
    .unwrap();
    let good = shape
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let frame = PrimitiveMirror {
        origin: [0.0; 3],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        flags: 0,
        flip_flags: 0,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    let mut twist = frame.clone();
    twist.flags = 2;
    twist.blend_radius = 1.0e300;
    let warp = Instruction {
        op: OP_TWIST,
        idx: 1,
        ..Default::default()
    };
    let bad = SDFEvaluator::try_new_with_instructions(
        good.evaluator.primitives.clone(),
        vec![
            Instruction {
                op: OP_FRAME_ENTER,
                idx: 0,
                pad0: 4,
                ..Default::default()
            },
            warp.clone(),
            warp,
            Instruction {
                op: OP_EVAL_PRIM,
                idx: 0,
                ..Default::default()
            },
            Instruction {
                op: OP_FRAME_EXIT,
                idx: 0,
                pad0: 4,
                ..Default::default()
            },
        ],
        vec![frame, twist],
    )
    .unwrap();
    let expected = bad.try_evaluate_single_exact([1.0, 0.0, 0.0]).unwrap_err();
    let plan = FieldGridPlan::new(&request()).unwrap();
    for _ in 0..2 {
        let issue = plan
            .convert(&bad, &NoProgress)
            .err()
            .expect("failed query must refuse the grid");
        assert_eq!(issue.code, expected.code());
        assert_eq!(issue.message, expected.to_string());
    }
    let complete = plan.convert(&good.evaluator, &NoProgress).unwrap();
    assert_eq!(complete.asset.samples.len(), plan.sample_count());
    assert!(complete.asset.samples.iter().all(|value| value.is_finite()));
}
#[test]
fn normalization_preserves_signs_and_edge_zero_crossings() {
    let mut data = vec![-2.0, 1.0, 2.0, 5.0, -2.0, 1.0, 2.0, 5.0];
    let original = data.clone();
    assert_eq!(normalize_grid(&mut data, [2; 3], 1.0).unwrap(), 5.0);
    assert!(trilinear_bound(&data, [2; 3], 1.0).unwrap() <= 1.0);
    for (old, new) in original.iter().zip(&data) {
        assert_eq!(old.is_sign_positive(), new.is_sign_positive());
    }
    let crossing = |a: f32, b: f32| f64::from(-a) / f64::from(b - a);
    assert!((crossing(original[0], original[1]) - crossing(data[0], data[1])).abs() < 1e-7);
    let mut unrepresentable = vec![f32::MAX, f32::from_bits(1), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let saved = unrepresentable.clone();
    assert_eq!(
        normalize_grid(&mut unrepresentable, [2; 3], 1.0)
            .unwrap_err()
            .code,
        "NUMBER_RANGE"
    );
    assert_eq!(unrepresentable, saved);
}
struct Stop {
    stopped: AtomicBool,
    reports: AtomicUsize,
}
impl ProgressCallback for Stop {
    fn report(&self, _: f64, _: &str) {
        self.reports.fetch_add(1, Ordering::Relaxed);
        self.stopped.store(true, Ordering::Relaxed);
    }
    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}
#[test]
fn cancellation_and_invalid_field_results_publish_no_asset() {
    let plan = FieldGridPlan::new(&request()).unwrap();
    let stop = Stop {
        stopped: AtomicBool::new(false),
        reports: AtomicUsize::new(0),
    };
    let result = plan.sample(|points| vec![0.0; points.len()], &stop);
    assert_eq!(result.err().unwrap().code, "CANCELLED");
    assert_eq!(stop.reports.load(Ordering::Relaxed), 1);
    assert_eq!(
        plan.sample(|_| vec![], &NoProgress).err().unwrap().code,
        "INVALID_FIELD"
    );
    assert_eq!(
        plan.sample(|points| vec![f64::NAN; points.len()], &NoProgress)
            .err()
            .unwrap()
            .code,
        "INVALID_FIELD"
    );
}
#[test]
fn domain_tightening_never_grows_the_envelope() {
    let mut matrix = identity_matrix();
    matrix[12] = 2.0;
    let world = Bounds {
        minimum: [0.0, -2.0, -2.0],
        maximum: [4.0, 2.0, 2.0],
    };
    let reversed = Bounds {
        minimum: [1.0; 3],
        maximum: [-1.0; 3],
    };
    assert_eq!(
        grid_domain(world, matrix, Some(reversed)).unwrap(),
        Bounds {
            minimum: [-1.0; 3],
            maximum: [1.0; 3]
        }
    );
    let outside = Bounds {
        minimum: [100.0; 3],
        maximum: [101.0; 3],
    };
    assert_eq!(
        grid_domain(world, matrix, Some(outside)).unwrap(),
        Bounds {
            minimum: [-2.0; 3],
            maximum: [2.0; 3]
        }
    );
    let bounds = surface_bounds(&[[0.0, 2.0, 1.0], [3.0, -2.0, 1.0]], 0.2).unwrap();
    assert_eq!(bounds.minimum, [-0.2, -2.2, 0.8]);
    assert_eq!(bounds.maximum, [3.2, 2.2, 1.2]);
}
#[test]
fn metric_uses_least_singular_value_under_shear() {
    let mut matrix = identity_matrix();
    matrix[4] = 1.0;
    let expected = (3.0f64 - 5.0f64.sqrt()).sqrt() / 2.0f64.sqrt();
    assert!((minimum_scale(matrix).unwrap() - expected).abs() < 1e-14);
    let display = display_mesh_plan(request().world_bounds, matrix, 4).unwrap();
    assert_eq!(display.cell, 0.5);
    assert_eq!(display.inverse_matrix[4], -1.0);
}

#[test]
fn asset_hash_matches_the_existing_little_endian_persistence_contract() {
    // Independently generated with Python hashlib.blake2b(digest_size=8)
    // over <8f samples, <3q dimensions and <4d spacing/origin.
    let samples = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    assert_eq!(
        grid_hash(&samples, [2; 3], 0.25, [1.0, 2.0, 3.0]).unwrap(),
        14_857_802_391_344_715_906
    );
}
