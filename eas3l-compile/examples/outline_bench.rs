//! What the CURVE prim's outline costs, per build and per evaluation — a
//! deterministic wall-clock harness:
//!
//! ```text
//! cargo run -p eas3l-compile --release --example outline_bench
//! ```
//!
//! Every fixture outline is built twice: with the CURVE prim's builder
//! (`curve::outline_buffer`, arm `arcs`) and with the tangent-polygon fit
//! TEXT still uses (`curve::faces_from_bezier_oriented`, arm `polygon` — what the
//! CURVE prim was built with before, though from segments the Outline shape
//! cut up for it, so its real numbers were a little better than this arm's
//! at corners). Per arm: the vertices the kernel walks, how far the curve
//! strays from the built outline (share of the outline's diagonal), what a
//! build costs, and what one `sd_curve_faces_2d` evaluation costs over two
//! point sets — uniform in the padded box (what a coarse hierarchy level
//! sees) and a band round the outline (what a brick bake mostly evaluates).
//! The kernel's cost is linear in the vertices. Timings are noisy while
//! anything else builds; compare arms inside one run only.

#[path = "../tests/outline_fixtures/mod.rs"]
mod outline_fixtures;

use std::time::Instant;

use eas3l_compile::curve;
use eas3l_sdf::primitives::sd_curve_faces_2d;
use outline_fixtures::{bbox, diagonal, eval, outlines, sampled, widen, Lcg, Pt, Seg};

const BUDGET: usize = 5461;

fn ns_per_eval(rows: &[[f64; 4]], points: &[Pt]) -> f64 {
    // Warm-up pass, then the timed passes.
    let mut acc = 0.0;
    for p in points {
        acc += sd_curve_faces_2d(*p, rows);
    }
    let passes = 5;
    let start = Instant::now();
    for _ in 0..passes {
        for p in points {
            acc += sd_curve_faces_2d(*p, rows);
        }
    }
    std::hint::black_box(acc);
    start.elapsed().as_nanos() as f64 / (passes * points.len()) as f64
}

fn arm(name: &str, label: &str, segs: &[Seg], build: &dyn Fn() -> Option<Vec<[f32; 4]>>) {
    let reps = 200;
    let start = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(build());
    }
    let build_us = start.elapsed().as_micros() as f64 / f64::from(reps);
    let Some(rows) = build() else {
        println!("{name:<11} {label:<8} no rows");
        return;
    };
    let wide = widen(&rows);
    let diag = diagonal(segs);
    let stray = sampled(segs, 600)
        .into_iter()
        .map(|p| sd_curve_faces_2d(p, &wide).abs())
        .fold(0.0, f64::max);
    let (lo, hi) = bbox(segs);
    let pad = 0.1 * diag;
    let mut rng = Lcg(0x5EED_0001);
    let boxed: Vec<Pt> = (0..20_000)
        .map(|_| {
            [
                lo[0] - pad + rng.next() * (hi[0] - lo[0] + 2.0 * pad),
                lo[1] - pad + rng.next() * (hi[1] - lo[1] + 2.0 * pad),
            ]
        })
        .collect();
    let band: Vec<Pt> = (0..20_000)
        .map(|_| {
            let seg = &segs[(rng.next() * segs.len() as f64) as usize % segs.len()];
            let p = eval(seg, rng.next());
            [
                p[0] + (rng.next() - 0.5) * 0.1 * pad,
                p[1] + (rng.next() - 0.5) * 0.1 * pad,
            ]
        })
        .collect();
    println!(
        "{:<11} {:<8} segments={:<3} vertices={:<3} rows={:<4} stray={:>7.4}%  build={:>6.1} us  bbox={:>6.1} ns/eval  band={:>6.1} ns/eval",
        name,
        label,
        segs.len(),
        rows[0][0] as usize,
        rows.len(),
        100.0 * stray / diag,
        build_us,
        ns_per_eval(&wide, &boxed),
        ns_per_eval(&wide, &band),
    );
}

fn main() {
    for (name, segs) in outlines() {
        // Centred on the origin, as the fixtures are drawn.
        let cen = Some([0.0, 0.0]);
        arm(&name, "arcs", &segs, &|| {
            curve::outline_buffer(&segs, true, cen, BUDGET, None, 0.0)
        });
        arm(&name, "polygon", &segs, &|| {
            curve::faces_from_bezier_oriented(&segs, true, cen, BUDGET, None, 7, 0.0, false)
        });
    }
}
