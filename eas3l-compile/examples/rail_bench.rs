//! CPU cost of the CURVE_RAIL kernel, per evaluation — a deterministic
//! wall-clock harness:
//!
//! ```text
//! cargo run -p eas3l-compile --release --example rail_bench
//! ```
//!
//! Each rail is sampled over two point sets: uniform in the padded bounding
//! box (what a coarse hierarchy level sees) and a band round the section's
//! outer radius (what a brick bake mostly evaluates). The same path is then
//! walked as a TUBE of the rail's radius, and the star's own ten-vertex
//! outline as an extruded CURVE over a band round it — the two neighbours a
//! rail's cost is measured against. The numbers are noisy while anything
//! else builds; compare rows inside one run only.

#[path = "../tests/rail_fixtures/mod.rs"]
mod rail_fixtures;

use std::time::Instant;

use eas3l_compile::curve;
use eas3l_sdf::primitives::{sd_curve_faces, sd_curve_tube};
use rail_fixtures::{band_points, bbox_points, Lcg, RailFixture};

fn time(label: &str, set: &str, rows: usize, points: usize, eval: &dyn Fn(usize) -> f64) {
    // Warm-up pass, then the timed passes.
    let mut acc = 0.0;
    for i in 0..points {
        acc += eval(i);
    }
    let passes = 5;
    let start = Instant::now();
    for _ in 0..passes {
        for i in 0..points {
            acc += eval(i);
        }
    }
    let ns = start.elapsed().as_nanos() as f64 / (passes * points) as f64;
    println!("{label:<22} {set:<5} rows={rows:<5} {ns:>9.1} ns/eval   (checksum {acc:.6})");
}

fn time_rail(fx: &RailFixture) {
    let eval = fx.evaluator();
    let rows = fx.row_count();
    for (set, pts) in [
        ("bbox", bbox_points(fx, 20_000, 0x5EED_0001)),
        ("band", band_points(fx, 20_000, 0x5EED_0002)),
    ] {
        time(&format!("rail {}", fx.name), set, rows, pts.len(), &|i| {
            eval(pts[i])
        });
    }
}

/// The same path as a tube of the rail's radius.
fn time_tube(fx: &RailFixture) {
    let rows = curve::tube_buffer(
        &fx.segments,
        &fx.seg_scales,
        fx.is_cyclic,
        [0.0; 3],
        fx.radius,
        usize::MAX,
    )
    .map(widen)
    .expect("tube builds");
    for (set, pts) in [
        ("bbox", bbox_points(fx, 20_000, 0x5EED_0001)),
        ("band", band_points(fx, 20_000, 0x5EED_0002)),
    ] {
        time(
            &format!("tube {}", fx.name),
            set,
            rows.len(),
            pts.len(),
            &|i| sd_curve_tube(pts[i], fx.radius, &rows),
        );
    }
}

/// The star's outline as an extruded CURVE: a band round its outer radius.
fn time_outline() {
    let (outline, _) = curve::rail_section_outline(&curve::RailSection::STAR);
    let rows = curve::build_rounded_polygon_buffer_profiled(
        &outline,
        &vec![0.0; outline.len()],
        &[],
        &[],
        usize::MAX,
        0.0,
    )
    .map(widen)
    .expect("outline builds");
    let mut rng = Lcg(0x5EED_0003);
    let pts: Vec<[f64; 3]> = (0..20_000)
        .map(|_| {
            let (a, r) = (rng.range(0.0, std::f64::consts::TAU), rng.range(0.2, 1.4));
            [r * a.cos(), r * a.sin(), rng.range(-1.4, 1.4)]
        })
        .collect();
    time(
        "curve star (10 verts)",
        "band",
        rows.len(),
        pts.len(),
        &|i| sd_curve_faces(pts[i], [1.0, 1.0, 1.0], 0.0, 0.0, 0.0, &rows),
    );
}

fn main() {
    let rails = [
        rail_fixtures::straight_star(),
        rail_fixtures::s_curve(),
        rail_fixtures::corners(),
        rail_fixtures::worked(),
        rail_fixtures::flower(),
        rail_fixtures::ratchet(),
        rail_fixtures::gear(),
        rail_fixtures::wire("wire64", 64),
        rail_fixtures::wire("wire256", 256),
    ];
    for fx in &rails {
        time_rail(fx);
    }
    for fx in [&rails[1], &rails[7], &rails[8]] {
        time_tube(fx);
    }
    time_outline();
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
