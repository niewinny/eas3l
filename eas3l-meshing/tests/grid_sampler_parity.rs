//! Byte-identity gate for the uniform grid sampler (`stream_sdf_lattice`).
//!
//! Marching Cubes and uniform Dual Contouring both source their lattice from
//! that one sampler, which used to materialise every `(res+1)^3` coordinate
//! as three f64 up front (24 B/sample, ~24 GiB at MC's res-1024 cap) before
//! evaluating in 100k slices. Streaming those coordinates into one reusable
//! batch — and, for MC, triangulating each cell layer as soon as its two
//! lattice planes are sampled instead of keeping the whole grid — must not
//! move a vertex, change the sample ORDER the consumers index by
//! (`i*n*n + j*n + k`), or move the cancel boundary; the progress cadence the
//! modal job shows is pinned too (MC's one combined bar, DC's 0-30 % span).
//!
//! The hashes are recorded from this crate's own output, not frozen goldens:
//! they may only change when the mesh is deliberately changed.
//! `cargo test -p eas3l-sdf --test grid_sampler_parity`.
//!
//! Cases straddle the 100_000-point batch seam on purpose (res 47 -> 48³ =
//! 110,592 samples, so the seam falls mid-row; res 64 -> 65³ = 274,625, three
//! batches) and use an ASYMMETRIC box over an off-centre bbox, because a
//! sphere over a cubic domain hashes identically under an axis swap — which
//! is exactly the mistake a rewritten index decomposition would make.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use eas3l_meshing::mesher::{DualContouringMesher, MarchingCubesMesher};
use eas3l_meshing::mesher::{MeshOutput, NoProgress, ProgressCallback};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE, PRIM_TORUS};

fn identity_prim(prim_type: u32, half_ext: [f64; 3]) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: half_ext,
        bbox_min: [-half_ext[0], -half_ext[1], -half_ext[2]],
        bbox_max: half_ext,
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

/// FNV-1a over every vertex bit pattern and every index the mesher emits.
fn mesh_fingerprint(out: &MeshOutput) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    eat(&(out.vertices.len() as u64).to_le_bytes());
    for v in &out.vertices {
        eat(&v.to_bits().to_le_bytes());
    }
    eat(&(out.face_indices.len() as u64).to_le_bytes());
    for i in &out.face_indices {
        eat(&(*i as u64).to_le_bytes());
    }
    eat(&(out.face_sizes.len() as u64).to_le_bytes());
    for n in &out.face_sizes {
        eat(&(*n as u64).to_le_bytes());
    }
    for s in &out.loop_starts {
        eat(&(*s as u64).to_le_bytes());
    }
    h
}

/// Deliberately not axis-symmetric: an i<->k swap in the index decomposition
/// must change the hash.
const BMIN: [f64; 3] = [-1.3, -0.9, -1.1];
const BMAX: [f64; 3] = [1.1, 1.2, 0.7];

/// One primitive's field: the smallest tape.
fn one_prim(prim: Primitive) -> SDFEvaluator {
    SDFEvaluator::new_with_instructions(
        vec![prim],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    )
}

fn eval_for(name: &str) -> Arc<SDFEvaluator> {
    let prim = match name {
        "sphere" => identity_prim(PRIM_SPHERE, [1.0, 1.0, 1.0]),
        "box" => identity_prim(PRIM_BOX, [0.8, 0.5, 0.6]),
        "torus" => {
            let mut p = identity_prim(PRIM_TORUS, [1.0, 1.0, 0.35]);
            p.shape_param = 0.35;
            p
        }
        other => panic!("unknown evaluator {other}"),
    };
    Arc::new(one_prim(prim))
}

fn run_mc(name: &str, res: usize) -> MeshOutput {
    MarchingCubesMesher::new(eval_for(name), res).generate(BMIN, BMAX, &NoProgress)
}

fn run_dc(name: &str, res: usize) -> MeshOutput {
    DualContouringMesher::new(eval_for(name), res).generate(BMIN, BMAX, &NoProgress)
}

// (mesher, prim, resolution, fingerprint) — recorded from this crate's output.
const CASES: &[(&str, &str, usize, u64)] = &[
    ("mc", "sphere", 16, 0x5c38_f1a2_231d_0fe3),
    ("mc", "box", 24, 0x0e0c_867d_f418_64e9),
    ("mc", "torus", 31, 0x5ce4_a0b4_a47b_b2d4),
    // 48³ = 110,592 samples: the batch seam lands mid-row.
    ("mc", "sphere", 47, 0xd7f3_aa3b_04f8_932b),
    // 65³ = 274,625 samples: three batches, last one short.
    ("mc", "box", 64, 0x960a_8cc0_aef9_52d3),
    ("dc", "sphere", 16, 0x1402_fdbe_acc8_a91d),
    ("dc", "box", 24, 0xaed7_0009_a697_5b82),
    ("dc", "torus", 47, 0x0cc7_7a22_9283_a08f),
];

#[test]
fn uniform_sampler_output_is_byte_stable() {
    let mut mismatches = Vec::new();
    for (mesher, name, res, expected) in CASES {
        let out = match *mesher {
            "mc" => run_mc(name, *res),
            "dc" => run_dc(name, *res),
            other => panic!("unknown mesher {other}"),
        };
        assert!(
            !out.vertices.is_empty(),
            "{mesher} {name} res={res} produced no vertices — the case is vacuous"
        );
        let got = mesh_fingerprint(&out);
        if got != *expected {
            mismatches.push(format!(
                "    (\"{mesher}\", \"{name}\", {res}, 0x{got:016x}),   // was 0x{expected:016x}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "uniform sampler output moved:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn the_asymmetric_case_would_catch_an_axis_swap() {
    // Guards the guard: if the fixture were axis-symmetric, a transposed
    // index decomposition would hash identically and the gate above would be
    // blind to the exact mistake it exists to catch.
    let normal = mesh_fingerprint(&run_mc("box", 24));
    let swapped = {
        let prim = identity_prim(PRIM_BOX, [0.6, 0.5, 0.8]);
        let eval = Arc::new(one_prim(prim));
        mesh_fingerprint(&MarchingCubesMesher::new(eval, 24).generate(
            [BMIN[2], BMIN[1], BMIN[0]],
            [BMAX[2], BMAX[1], BMAX[0]],
            &NoProgress,
        ))
    };
    assert_ne!(normal, swapped, "fixture is symmetric under an axis swap");
}

/// The resident-brick entry point (`marching_cubes_from_grid`, f32 samples,
/// no margin expansion) shares the triangle loop with the evaluator path but
/// none of its sampling, so it gets its own ordered gate. The field is the
/// tangle cube `x⁴−5x²+y⁴−5y²+z⁴−5z²+11.8`: pure IEEE `+`/`*`, so the hash
/// is platform-independent (no libm), and its genus-5 surface makes many
/// cells share edges across every lattice plane — the edge cache's
/// first-come vertex numbering is what this pins.
fn tangle_grid(res: usize, bmin: [f64; 3], bmax: [f64; 3]) -> Vec<f32> {
    let n = res + 1;
    let coord = |a: usize, idx: usize| bmin[a] + (bmax[a] - bmin[a]) * (idx as f64 / res as f64);
    let quartic = |c: f64| c * c * c * c - 5.0 * c * c;
    let mut values = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let v = quartic(coord(0, i)) + quartic(coord(1, j)) + quartic(coord(2, k)) + 11.8;
                values.push(v as f32);
            }
        }
    }
    values
}

// (resolution, fingerprint) over the asymmetric box below.
const FROM_GRID_CASES: &[(usize, u64)] = &[
    (5, 0x985f_1514_b1cb_1bcf),
    (23, 0x1c17_da40_6905_2a63),
    (64, 0x1f4b_bbde_1403_e8db),
];

#[test]
fn from_grid_triangulation_is_byte_stable() {
    let (bmin, bmax) = ([-2.9, -2.7, -3.1], [3.0, 2.8, 2.6]);
    let mut mismatches = Vec::new();
    for (res, expected) in FROM_GRID_CASES {
        let out = eas3l_meshing::mesher::marching_cubes_from_grid(
            &tangle_grid(*res, bmin, bmax),
            bmin,
            bmax,
            *res,
            &NoProgress,
        );
        assert!(
            !out.vertices.is_empty(),
            "from_grid res={res} produced no vertices — the case is vacuous"
        );
        let got = mesh_fingerprint(&out);
        if got != *expected {
            mismatches.push(format!(
                "    ({res}, 0x{got:016x}),   // was 0x{expected:016x}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "from_grid triangulation moved:\n{}",
        mismatches.join("\n")
    );
}

/// Records every `report` call so the cadence and the cancel boundary are
/// observable.
struct Recorder {
    reports: std::sync::Mutex<Vec<(f64, String)>>,
    /// Cancel once this many sampling BATCHES have been reported (a batch
    /// report is the one carrying a non-zero fraction). `usize::MAX` never
    /// cancels.
    cancel_after_batches: usize,
    batches: AtomicUsize,
}

impl Recorder {
    fn new(cancel_after_batches: usize) -> Self {
        Self {
            reports: std::sync::Mutex::new(Vec::new()),
            cancel_after_batches,
            batches: AtomicUsize::new(0),
        }
    }
}

impl ProgressCallback for Recorder {
    fn report(&self, progress: f64, message: &str) {
        if message == "Sampling SDF grid..." && progress > 0.0 {
            self.batches.fetch_add(1, Ordering::SeqCst);
        }
        self.reports
            .lock()
            .unwrap()
            .push((progress, message.to_string()));
    }
    fn is_cancelled(&self) -> bool {
        self.batches.load(Ordering::SeqCst) >= self.cancel_after_batches
    }
}

/// 65³ = 274,625 samples = 3 batches of 100k (the last one short): after the
/// mesher's own opening 0.0 report the sampler must report exactly three
/// times, at `span · sampled/total`, ending exactly on its span.
fn assert_sampling_cadence(reports: &[(f64, String)], span: f64) {
    let sampling: Vec<_> = reports
        .iter()
        .filter(|(_, m)| m == "Sampling SDF grid...")
        .collect();
    assert_eq!(
        sampling.len(),
        4,
        "expected the opening report plus one per 100k batch, got {sampling:?}"
    );
    assert_eq!(sampling[0].0, 0.0, "the opening report must stay at 0.0");
    let total = 65f64 * 65.0 * 65.0;
    for (idx, (pct, _)) in sampling[1..].iter().enumerate() {
        let end = ((idx + 1) * 100_000).min(total as usize) as f64;
        assert!(
            (*pct - span * (end / total)).abs() < 1e-12,
            "batch report {idx} was {pct}, expected {}",
            span * (end / total)
        );
    }
    assert_eq!(
        sampling.last().unwrap().0,
        span,
        "the last batch must land exactly on the span"
    );
}

#[test]
fn marching_cubes_progress_is_one_monotonic_bar() {
    // MC samples and triangulates in one pass, so its bar is the sampled
    // fraction of the lattice (span 1.0) and then "Done" — no separate
    // triangle phase, and never a step backwards.
    let rec = Recorder::new(usize::MAX);
    let out = MarchingCubesMesher::new(eval_for("box"), 64).generate(BMIN, BMAX, &rec);
    assert!(!out.vertices.is_empty());

    let reports = rec.reports.lock().unwrap().clone();
    assert_sampling_cadence(&reports, 1.0);
    assert_eq!(
        reports.last().unwrap(),
        &(1.0, "Done".to_string()),
        "the bar must end on Done"
    );
    assert!(
        reports
            .iter()
            .all(|(_, m)| m == "Sampling SDF grid..." || m == "Done"),
        "MC reports only the combined sampling bar and Done: {reports:?}"
    );
    assert!(
        reports.windows(2).all(|w| w[0].0 <= w[1].0),
        "MC progress went backwards: {reports:?}"
    );
}

#[test]
fn dual_contouring_sampling_cadence_is_unchanged() {
    // Uniform DC still samples the whole grid first, inside 0-30 % of its bar.
    let rec = Recorder::new(usize::MAX);
    let out = DualContouringMesher::new(eval_for("box"), 64).generate(BMIN, BMAX, &rec);
    assert!(!out.vertices.is_empty());
    assert_sampling_cadence(&rec.reports.lock().unwrap(), 0.3);
}

#[test]
fn cancelling_between_batches_yields_an_empty_mesh() {
    // The cancel check sits at the TOP of each batch, so a cancel raised
    // after the first batch must abandon the whole mesh rather than emit a
    // partially-sampled one.
    let rec = Recorder::new(1);
    let out = MarchingCubesMesher::new(eval_for("box"), 64).generate(BMIN, BMAX, &rec);
    assert!(
        out.vertices.is_empty() && out.face_indices.is_empty(),
        "cancelled sampling must produce no geometry"
    );
    let reports = rec.reports.lock().unwrap().clone();
    let batches = reports
        .iter()
        .filter(|(pct, m)| m == "Sampling SDF grid..." && *pct > 0.0)
        .count();
    assert_eq!(
        batches, 1,
        "cancel must land at the top of batch 2, after exactly one batch"
    );
}

/// Opt-in measurement, not a gate: `cargo test -p eas3l-sdf --test
/// grid_sampler_parity --release -- --ignored --nocapture --test-threads=1`.
///
/// VmHWM is a per-process high-water mark, so run ONE of these per
/// invocation and read the deltas between rows.
#[test]
#[ignore]
fn measure_mc_sampler_cost() {
    for res in [64usize, 128, 192] {
        let t0 = std::time::Instant::now();
        let out = run_mc("box", res);
        println!(
            "MC  res {res:4}  lattice {n}³  {ms:8.1} ms  peak RSS {rss} MB  verts {v}",
            n = res + 1,
            ms = t0.elapsed().as_secs_f64() * 1e3,
            rss = peak_rss_kb() / 1024,
            v = out.vertices.len() / 3,
        );
    }
}

#[test]
#[ignore]
fn measure_dc_sampler_cost() {
    for res in [64usize, 128, 192] {
        let t0 = std::time::Instant::now();
        let out = run_dc("box", res);
        println!(
            "DC  res {res:4}  lattice {n}³  {ms:8.1} ms  peak RSS {rss} MB  verts {v}",
            n = res + 1,
            ms = t0.elapsed().as_secs_f64() * 1e3,
            rss = peak_rss_kb() / 1024,
            v = out.vertices.len() / 3,
        );
    }
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v.to_string()))
        })
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}
