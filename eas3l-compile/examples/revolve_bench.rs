//! What the CURVE_REVOLVE prim's profile costs, per build and per
//! evaluation — a deterministic wall-clock harness:
//!
//! ```text
//! cargo run -p eas3l-compile --release --example revolve_bench
//! ```
//!
//! Every fixture profile is built with the revolve's builder
//! (`curve::revolve_buffer`: the CURVE prim's rows, closed round the far
//! side of the axis) and turned a full turn. Per profile: the vertices the
//! kernel walks and the rows that is (a header row and three a vertex), how
//! far the curve strays from the built profile (share of the profile's
//! diagonal), what a build costs, and what one `sd_curve_revolve`
//! evaluation costs over two point sets — uniform in the solid's padded box
//! (what a coarse hierarchy level sees) and a band round the surface (what a
//! brick bake mostly evaluates).
//!
//! Then the same profiles turned two thirds of the way (240 degrees), five
//! sixths (300) and a quarter (90), sharp and with a side rounding (the
//! rounding of the edges the cut makes: `sd_curve_revolve`'s third
//! argument, and with it the notch rounding the builder gives a solid past
//! half a turn, `curve::revolve_notch_rounding`), over the box, over a band
//! round the two cut faces and over a cylinder round the axis, which is
//! where the rounding's own arithmetic runs.
//!
//! The last column is what the kernel this replaced walked: a polygon of 48
//! samples a segment, one row each, the segments that closed the profile
//! included (two for a profile from the axis and back). Both kernels cost
//! about the same per row and sample — 5 ns a polygon row, 6 ns a row here
//! (a vertex is three) — so the rows are the comparison. Timings are noisy
//! while anything else builds.

#[path = "../tests/outline_fixtures/mod.rs"]
mod outline_fixtures;

use std::f64::consts::TAU;
use std::time::Instant;

use eas3l_compile::curve;
use eas3l_sdf::primitives::{sd_curve_faces_2d, sd_curve_revolve};
use outline_fixtures::{bbox, diagonal, eval, profiles, sampled, widen, Lcg, Profile};

const BUDGET: usize = 5461;
/// The side roundings the partial turns are timed with.
const SIDES: [f64; 3] = [0.0, 0.05, 0.2];

fn ns_per_eval(rows: &[[f64; 4]], points: &[[f64; 3]]) -> f64 {
    ns_per_turn(rows, points, TAU, 0.0, 0.0)
}

/// The kernel, as the evaluator calls it.
#[inline(always)]
fn turned(p: [f64; 3], angle: f64, side: f64, notch: f64, rows: &[[f64; 4]]) -> f64 {
    sd_curve_revolve(p, angle, side, notch, rows)
}

/// The notch rounding the builder hands the kernel with the side rounding
/// `side`.
fn notch_of(side: f64, angle: f64, rows: &[[f64; 4]]) -> f64 {
    curve::revolve_notch_rounding(side, angle, rows)
}

/// As `ns_per_eval`, turned through `angle` with the side rounding `side`
/// and the notch rounding `notch`. The best of three timings (each five
/// passes): the columns are compared with each other, and a build elsewhere
/// on the machine moves one of them. The angle and the roundings go through
/// `black_box`: the evaluator reads them off a prim per sample, where
/// nothing can hoist the angle's sine and cosine out of a loop as an
/// inlined call with constants here would.
fn ns_per_turn(rows: &[[f64; 4]], points: &[[f64; 3]], angle: f64, side: f64, notch: f64) -> f64 {
    // Warm-up pass, then the timed passes.
    let mut acc = 0.0;
    for p in points {
        acc += turned(
            *p,
            std::hint::black_box(angle),
            std::hint::black_box(side),
            std::hint::black_box(notch),
            rows,
        );
    }
    let passes = 5;
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..passes {
            for p in points {
                acc += turned(
                    *p,
                    std::hint::black_box(angle),
                    std::hint::black_box(side),
                    std::hint::black_box(notch),
                    rows,
                );
            }
        }
        best = best.min(start.elapsed().as_nanos() as f64 / (passes * points.len()) as f64);
    }
    std::hint::black_box(acc);
    best
}

/// What a partial turn costs, sharp and with a side rounding.
fn partial(name: &str, p: &Profile) {
    let Some(rows) = curve::revolve_buffer(&p.segments, p.cyclic, 0.0, BUDGET, None, 0.0) else {
        return;
    };
    let wide = widen(&rows);
    let diag = diagonal(&p.segments);
    let (lo, hi) = bbox(&p.segments);
    let pad = 0.1 * diag;
    let mut rng = Lcg(0x5EED_0005);
    let boxed: Vec<[f64; 3]> = (0..20_000)
        .map(|_| {
            [
                (2.0 * rng.next() - 1.0) * (hi[0] + pad),
                (2.0 * rng.next() - 1.0) * (hi[0] + pad),
                lo[1] - pad + rng.next() * (hi[1] - lo[1] + 2.0 * pad),
            ]
        })
        .collect();
    // A cylinder round the axis, 0.4 across: where the two faces meet.
    let axis: Vec<[f64; 3]> = (0..20_000)
        .map(|_| {
            [
                (rng.next() - 0.5) * 0.4,
                (rng.next() - 0.5) * 0.4,
                lo[1] - pad + rng.next() * (hi[1] - lo[1] + 2.0 * pad),
            ]
        })
        .collect();
    println!("{name:<15} rows={:<4}", rows.len());
    for degrees in [240.0_f64, 300.0, 90.0] {
        let angle = degrees.to_radians();
        // A band round the two cut faces: inside the profile's box, within
        // a quarter of a unit of either face.
        let faces: Vec<[f64; 3]> = (0..20_000)
            .map(|k| {
                let face = if k % 2 == 0 { 0.0 } else { angle };
                let (sin, cos) = face.sin_cos();
                let (along, across) = (rng.next() * (hi[0] + pad), (rng.next() - 0.5) * 0.5);
                [
                    along * cos - across * sin,
                    along * sin + across * cos,
                    lo[1] - pad + rng.next() * (hi[1] - lo[1] + 2.0 * pad),
                ]
            })
            .collect();
        let mut line = format!("  {degrees:>3.0} deg");
        for side in SIDES {
            let notch = notch_of(side, angle, &wide);
            line += &format!(
                "  | r={side:<4} notch={notch:<4}: {:>5.1} / {:>5.1} / {:>5.1}",
                ns_per_turn(&wide, &boxed, angle, side, notch),
                ns_per_turn(&wide, &faces, angle, side, notch),
                ns_per_turn(&wide, &axis, angle, side, notch)
            );
        }
        println!("{line}");
    }
}

fn row(name: &str, p: &Profile) {
    let build = || curve::revolve_buffer(&p.segments, p.cyclic, 0.0, BUDGET, None, 0.0);
    let reps = 200;
    let start = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(build());
    }
    let build_us = start.elapsed().as_micros() as f64 / f64::from(reps);
    let Some(rows) = build() else {
        println!("{name:<15} no rows");
        return;
    };
    let wide = widen(&rows);
    let diag = diagonal(&p.segments);
    let stray = sampled(&p.segments, 600)
        .into_iter()
        .map(|q| sd_curve_faces_2d(q, &wide).abs())
        .fold(0.0, f64::max);
    let (lo, hi) = bbox(&p.segments);
    let pad = 0.1 * diag;
    let mut rng = Lcg(0x5EED_0003);
    let boxed: Vec<[f64; 3]> = (0..20_000)
        .map(|_| {
            [
                (2.0 * rng.next() - 1.0) * (hi[0] + pad),
                (2.0 * rng.next() - 1.0) * (hi[0] + pad),
                lo[1] - pad + rng.next() * (hi[1] - lo[1] + 2.0 * pad),
            ]
        })
        .collect();
    let band: Vec<[f64; 3]> = (0..20_000)
        .map(|_| {
            let seg =
                &p.segments[(rng.next() * p.segments.len() as f64) as usize % p.segments.len()];
            let q = eval(seg, rng.next());
            let r = (q[0] + (rng.next() - 0.5) * 0.1 * pad).max(0.0);
            let turn = TAU * rng.next();
            [
                r * turn.cos(),
                r * turn.sin(),
                q[1] + (rng.next() - 0.5) * 0.1 * pad,
            ]
        })
        .collect();
    // The polygon kernel's rows: 48 a segment, the closure's included.
    let (first, last) = (p.segments[0][0], p.segments[p.segments.len() - 1][3]);
    let closing = match (p.cyclic, first[0] == 0.0 && last[0] == 0.0) {
        (true, _) => 0,
        (false, true) => 2,
        (false, false) => 1,
    };
    println!(
        "{:<15} segments={:<3} vertices={:<3} rows={:<4} stray={:>7.4}%  build={:>6.1} us  bbox={:>6.1} ns/eval  band={:>6.1} ns/eval  (polygon rows: {})",
        name,
        p.segments.len(),
        rows[0][0] as usize,
        rows.len(),
        100.0 * stray / diag,
        build_us,
        ns_per_eval(&wide, &boxed),
        ns_per_eval(&wide, &band),
        48 * (p.segments.len() + closing),
    );
}

fn main() {
    for (name, p) in profiles() {
        row(&name, &p);
    }
    println!();
    println!(
        "partial turns, ns/eval over the box / over a band round the cut faces / round the axis, \
         by side rounding r and the notch rounding that goes with it:"
    );
    for (name, p) in profiles() {
        partial(&name, &p);
    }
}
