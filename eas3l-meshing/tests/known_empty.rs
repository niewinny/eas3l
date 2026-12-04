//! Certified no-surface jobs never construct a sampling domain or lattice.
use eas3l_meshing::mesher::{
    AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, MeshOutput,
    ProgressCallback,
};
use eas3l_sdf::evaluator::SDFEvaluator;
use std::sync::{Arc, Mutex};

struct Completion {
    cancelled: bool,
    events: Mutex<Vec<f64>>,
}

impl ProgressCallback for Completion {
    fn report(&self, progress: f64, message: &str) {
        assert_eq!(progress, 1.0, "an empty job must not begin sampling");
        assert_eq!(message, "No surface");
        self.events.lock().unwrap().push(progress);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled
    }
}

fn assert_empty(mesh: MeshOutput) {
    assert!(mesh.vertices.is_empty());
    assert!(mesh.face_indices.is_empty());
    assert!(mesh.face_sizes.is_empty());
    assert!(mesh.loop_starts.is_empty());
}

#[test]
fn every_mesher_accepts_empty_output_without_bounds_or_lattice_capacity() {
    let field = Arc::new(SDFEvaluator::new_known_empty());
    // These unused arguments cannot describe or allocate a finite sample grid.
    // A known-empty result has no finite surface box to pass to a mesher.
    let minimum = [f64::NAN, f64::NEG_INFINITY, f64::NAN];
    let maximum = [f64::INFINITY; 3];
    let progress = Completion {
        cancelled: false,
        events: Mutex::new(Vec::new()),
    };
    assert_empty(
        MarchingCubesMesher::new(field.clone(), usize::MAX)
            .try_generate(minimum, maximum, &progress)
            .unwrap(),
    );
    assert_empty(
        DualContouringMesher::new(field.clone(), usize::MAX)
            .try_generate(minimum, maximum, &progress)
            .unwrap(),
    );
    assert_empty(
        AdaptiveDualContouringMesher::new(field, usize::MAX, usize::MAX, 30.0)
            .try_generate(minimum, maximum, &progress)
            .unwrap(),
    );
    assert_eq!(*progress.events.lock().unwrap(), [1.0; 3]);
}

#[test]
fn already_cancelled_empty_jobs_do_not_report_a_new_completion() {
    let field = Arc::new(SDFEvaluator::new_known_empty());
    let progress = Completion {
        cancelled: true,
        events: Mutex::new(Vec::new()),
    };
    assert_empty(
        MarchingCubesMesher::new(field.clone(), usize::MAX)
            .try_generate([0.0; 3], [0.0; 3], &progress)
            .unwrap(),
    );
    assert_empty(
        DualContouringMesher::new(field.clone(), usize::MAX)
            .try_generate([0.0; 3], [0.0; 3], &progress)
            .unwrap(),
    );
    assert_empty(
        AdaptiveDualContouringMesher::new(field, usize::MAX, usize::MAX, 30.0)
            .try_generate([0.0; 3], [0.0; 3], &progress)
            .unwrap(),
    );
    assert!(progress.events.lock().unwrap().is_empty());
}
