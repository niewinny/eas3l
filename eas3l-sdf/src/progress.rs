//! Shared progress and cancellation for CPU field baking and mesh generation.

/// Reports progress and allows cooperative cancellation of CPU geometry work.
pub trait ProgressCallback: Sync {
    fn report(&self, progress: f64, message: &str);
    fn is_cancelled(&self) -> bool;
}

/// A progress sink that never requests cancellation.
pub struct NoProgress;

impl ProgressCallback for NoProgress {
    fn report(&self, _progress: f64, _message: &str) {}

    fn is_cancelled(&self) -> bool {
        false
    }
}
