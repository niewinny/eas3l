//! CPU cost of the CURVE_TUBE kernel, per evaluation — a deterministic
//! wall-clock harness:
//!
//! ```text
//! cargo run -p eas3l-compile --release --example tube_bench
//! ```
//!
//! Three paths (a short S, a muscle with a swelling radius, a long wire) are
//! sampled over two point sets: uniform in the padded bounding box (what a
//! coarse hierarchy level sees) and a band around the surface (what a brick
//! bake mostly evaluates). The numbers are noisy while anything else builds;
//! compare arms inside one run only.

#[path = "../tests/tube_fixtures/mod.rs"]
mod tube_fixtures;

use std::time::Instant;

use tube_fixtures::{band_points, bbox_points, fixtures, TubeFixture};

fn time_fixture(fx: &TubeFixture, label: &str, points: &[[f64; 3]]) {
    let eval = fx.evaluator();
    // Warm-up pass, then the timed passes.
    let mut acc = 0.0;
    for p in points {
        acc += eval(*p);
    }
    let passes = 5;
    let start = Instant::now();
    for _ in 0..passes {
        for p in points {
            acc += eval(*p);
        }
    }
    let ns = start.elapsed().as_nanos() as f64 / (passes * points.len()) as f64;
    println!(
        "{:<10} {:<5} segments={:<4} rows={:<5} {:>9.1} ns/eval   (checksum {:.6})",
        fx.name,
        label,
        fx.segments.len(),
        fx.row_count(),
        ns,
        acc
    );
}

fn main() {
    for fx in fixtures() {
        let bbox = bbox_points(&fx, 20_000, 0x5EED_0001);
        let band = band_points(&fx, 20_000, 0x5EED_0002);
        time_fixture(&fx, "bbox", &bbox);
        time_fixture(&fx, "band", &band);
    }
}
