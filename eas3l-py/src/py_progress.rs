use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use eas3l_sdf::progress::ProgressCallback;

/// Thread-safe progress reporter that periodically calls back to Python.
///
/// The reporter is designed to be used from within a `py.allow_threads` block:
/// the mesh-generation loop calls [`report`] at appropriate intervals, which
/// re-acquires the GIL just long enough to invoke the Python callback.
///
/// A 100ms debounce avoids excessive GIL reacquisition.
pub struct ProgressReporter {
    callback: Option<Py<PyAny>>,
    cancelled: Arc<AtomicBool>,
    start: Instant,
    /// Milliseconds since `start` of the last GIL-acquiring report.
    last_report_ms: AtomicU64,
}

impl ProgressReporter {
    /// Create a new progress reporter.
    ///
    /// * `callback` - Optional Python callable `(progress: float, message: str)`.
    /// * `cancelled` - Shared cancellation flag.
    pub fn new(callback: Option<Py<PyAny>>, cancelled: Arc<AtomicBool>) -> Self {
        Self {
            callback,
            cancelled,
            start: Instant::now(),
            last_report_ms: AtomicU64::new(0),
        }
    }
}

impl ProgressCallback for ProgressReporter {
    fn report(&self, progress: f64, message: &str) {
        if let Some(ref cb) = self.callback {
            let elapsed_ms = self.start.elapsed().as_millis() as u64;
            let last = self.last_report_ms.load(Ordering::Relaxed);
            // Debounce: skip GIL reacquisition if <100ms since last report,
            // unless this is the final progress (1.0) which should always fire.
            if progress < 1.0 && elapsed_ms.wrapping_sub(last) < 100 {
                return;
            }
            self.last_report_ms.store(elapsed_ms, Ordering::Relaxed);
            Python::attach(|py| {
                if let Err(_e) = cb.call1(py, (progress, message)) {
                    self.cancelled.store(true, Ordering::Relaxed);
                }
            });
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}
