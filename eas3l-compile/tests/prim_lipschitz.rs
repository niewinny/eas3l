//! Which analytic primitive fields are 1-Lipschitz, measured on the CPU
//! evaluator the GPU walk mirrors (`eas3l_sdf::primitives::eval_primitive`;
//! `renderer/tests/vm_parity.rs` pins the WGSL to it).
//!
//! The hierarchy bake's two culling proofs (`hierarchy_bake_prune.wgsl`:
//! the hard-Difference ball test and the centre-walk region mask) are sound
//! only when EVERY primitive of the chain evaluates to a 1-Lipschitz field:
//! a member's value at the node centre must bound its value over the whole
//! node within the node radius. `eas3l_compile::lipschitz::prim_field_is_1_lipschitz`
//! names the parameter sets that hold; this file checks them by sampling.
//!
//! Sampling: random parameter sets per primitive class, then straight lines
//! through the shape's surroundings walked in small steps (a step's
//! |Δf| / |Δx| is the directional slope, and a jump anywhere on the line —
//! a discontinuity — shows as a huge one), plus random point pairs at a far
//! reach (the global bound).

use eas3l_compile::lipschitz::analytic_field_is_1_lipschitz;
use eas3l_schema::primitives::{
    PRIM_BOX, PRIM_CAPSULE, PRIM_CONE, PRIM_CYLINDER, PRIM_OBLONG, PRIM_PRISM, PRIM_SPHERE,
    PRIM_TORUS, PRIM_TRAPEZOID,
};
use eas3l_sdf::primitives::eval_primitive;

/// Deterministic LCG (no `rand` in this crate's dev-dependencies).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[((self.next() * items.len() as f64) as usize).min(items.len() - 1)]
    }
}

/// One primitive's parameters, in the record's own (f32) units.
#[derive(Clone, Copy, Debug)]
struct Prim {
    prim_type: u32,
    rounding: f32,
    profile: f32,
    chamfer_smooth: f32,
    shape_param: f32,
    bevel: f32,
    bevel_profile: f32,
    bevel_chamfer_smooth: f32,
    half_extents: [f32; 3],
    /// The Field's own Taper (a PRISM's; the evaluator ignores it on every
    /// other type here).
    taper: f32,
}

impl Prim {
    fn proven(&self) -> bool {
        analytic_field_is_1_lipschitz(
            self.prim_type,
            self.rounding,
            self.profile,
            self.chamfer_smooth,
            self.shape_param,
            self.bevel,
            self.bevel_profile,
            self.bevel_chamfer_smooth,
            self.half_extents,
        )
    }

    /// The local field exactly as `evalPrimitive` / `eval_primitive` takes
    /// it, with the cone's slant normal derived as the evaluator does.
    fn eval(&self, p: [f64; 3]) -> f64 {
        let he = self.half_extents.map(f64::from);
        let (mut nx, mut ny) = (0.0, 0.0);
        if self.prim_type == PRIM_CONE {
            let r = he[0].min(he[1]);
            let k2x = r * f64::from(self.shape_param) - r;
            let k2y = 2.0 * he[2];
            let l = (k2x * k2x + k2y * k2y).sqrt();
            if l > 1e-20 {
                nx = k2y / l;
                ny = -k2x / l;
            }
        }
        eval_primitive(
            self.prim_type,
            p,
            f64::from(self.rounding),
            f64::from(self.profile),
            f64::from(self.chamfer_smooth),
            f64::from(self.shape_param),
            he,
            nx,
            ny,
            f64::from(self.bevel),
            f64::from(self.bevel_profile),
            f64::from(self.bevel_chamfer_smooth),
            f64::from(self.taper),
        )
    }

    fn size(&self) -> f64 {
        let he = self.half_extents.map(f64::from);
        he[0].max(he[1]).max(he[2])
    }
}

/// A random parameter set of `prim_type` drawn over the ranges the add-on
/// produces (profiles are the exact class codes 0..4; smooth radii from 0 up
/// past the half-rounding switch).
fn random_prim(rng: &mut Lcg, prim_type: u32) -> Prim {
    let he = [
        rng.range(0.15, 1.0) as f32,
        rng.range(0.15, 1.0) as f32,
        rng.range(0.15, 1.0) as f32,
    ];
    // The user's models are millimetres in a metre scene: draw the same
    // shapes down to a few millimetres, and a third of them thin (one axis
    // down to 1/50 of the others), where the evaluators' absolute clamps
    // (0.001, 0.0001) start to matter.
    let scale = rng.pick(&[1.0f32, 1.0, 0.1, 0.01, 0.003]);
    let thin_axis = (rng.next() * 6.0) as usize; // 0..2 thin, 3..5 none
    let he = [0, 1, 2].map(|i| {
        let thin = if i == thin_axis {
            rng.range(0.02, 0.15) as f32
        } else {
            1.0
        };
        he[i] * scale * thin
    });
    let min_xy = he[0].min(he[1]);
    let min_all = min_xy.min(he[2]);
    let maybe = |rng: &mut Lcg, v: f32| if rng.next() < 0.25 { 0.0 } else { v };
    let v = rng.range(0.0, f64::from(min_all) * 0.6) as f32;
    let rounding = maybe(rng, v);
    let v = rng.range(0.0, f64::from(min_xy)) as f32;
    let bevel = maybe(rng, v);
    let v = rng.range(0.0, f64::from(rounding.max(1e-3 * scale))) as f32;
    let chamfer_smooth = maybe(rng, v);
    let v = rng.range(0.0, f64::from(bevel.max(1e-3 * scale))) as f32;
    let bevel_chamfer_smooth = maybe(rng, v);
    let profiles = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    let profile = rng.pick(&profiles);
    let bevel_profile = rng.pick(&profiles);
    let shape_param = match prim_type {
        PRIM_PRISM => rng.pick(&[3.0f32, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 32.0]),
        PRIM_TRAPEZOID | PRIM_CONE => {
            if rng.next() < 0.2 {
                1.0
            } else {
                rng.range(0.0, 1.0) as f32
            }
        }
        _ => 0.0,
    };
    Prim {
        prim_type,
        rounding,
        profile,
        chamfer_smooth,
        shape_param,
        bevel,
        bevel_profile,
        bevel_chamfer_smooth,
        half_extents: he,
        taper: 0.0,
    }
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The largest |f(a) - f(b)| / |a - b| found for `prim`: `lines` straight
/// walks of `steps` steps across the shape's surroundings, and `pairs`
/// random far pairs. Returns (ratio, a, b).
fn worst_slope(
    prim: &Prim,
    rng: &mut Lcg,
    lines: usize,
    steps: usize,
    pairs: usize,
) -> (f64, [f64; 3], [f64; 3]) {
    let s = prim.size();
    let reach = 1.6 * s;
    let mut worst = (0.0f64, [0.0; 3], [0.0; 3]);
    let note =
        |a: [f64; 3], b: [f64; 3], fa: f64, fb: f64, worst: &mut (f64, [f64; 3], [f64; 3])| {
            let gap = dist(a, b);
            if gap > 0.0 {
                let ratio = (fa - fb).abs() / gap;
                if ratio > worst.0 {
                    *worst = (ratio, a, b);
                }
            }
        };
    for _ in 0..lines {
        let o = [
            rng.range(-reach, reach),
            rng.range(-reach, reach),
            rng.range(-reach, reach),
        ];
        let mut d = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
        d = [d[0] / n, d[1] / n, d[2] / n];
        let step = 2.0 * reach / steps as f64;
        let start = [
            o[0] - d[0] * reach,
            o[1] - d[1] * reach,
            o[2] - d[2] * reach,
        ];
        let mut prev = start;
        let mut f_prev = prim.eval(prev);
        for k in 1..=steps {
            let t = step * k as f64;
            let cur = [
                start[0] + d[0] * t,
                start[1] + d[1] * t,
                start[2] + d[2] * t,
            ];
            let f_cur = prim.eval(cur);
            note(prev, cur, f_prev, f_cur, &mut worst);
            prev = cur;
            f_prev = f_cur;
        }
    }
    for _ in 0..pairs {
        let a = [
            rng.range(-reach, reach),
            rng.range(-reach, reach),
            rng.range(-reach, reach),
        ];
        let b = [
            rng.range(-reach, reach),
            rng.range(-reach, reach),
            rng.range(-reach, reach),
        ];
        note(a, b, prim.eval(a), prim.eval(b), &mut worst);
    }
    worst
}

/// The classes the exploration reports: type, bevel profile, bevel smooth on,
/// cap profile, cap smooth on, taper (cap ratio < 1).
fn class_key(p: &Prim) -> String {
    let sides = if p.prim_type == PRIM_PRISM {
        format!("/{}", if p.shape_param < 3.5 { "tri" } else { "N" })
    } else {
        String::new()
    };
    let taper = (matches!(p.prim_type, PRIM_TRAPEZOID | PRIM_CONE) && p.shape_param < 0.999)
        || p.taper > 0.0;
    format!(
        "type {}{sides} bev {}{} cap {}{} taper {} r>0 {} bev>0 {} mm {}",
        p.prim_type,
        p.bevel_profile,
        if p.bevel_chamfer_smooth > 0.0 {
            "s"
        } else {
            ""
        },
        p.profile,
        if p.chamfer_smooth > 0.0 { "s" } else { "" },
        taper,
        p.rounding > 0.0,
        p.bevel > 0.0,
        p.size() < 0.05
    )
}

/// Exploration (not a gate): the worst slope per class over many random
/// parameter sets. `cargo test -p eas3l-compile --release --test prim_lipschitz
/// -- --ignored --nocapture explore`.
#[test]
#[ignore = "exploration table; run in release with --nocapture"]
fn explore_slopes_per_class() {
    use std::collections::BTreeMap;
    let mut rng = Lcg(0x5EED_0001);
    let mut table: BTreeMap<String, (f64, usize, bool)> = BTreeMap::new();
    for &t in &[
        PRIM_BOX,
        PRIM_CYLINDER,
        PRIM_SPHERE,
        PRIM_TORUS,
        PRIM_CAPSULE,
        PRIM_OBLONG,
        PRIM_PRISM,
        PRIM_TRAPEZOID,
        PRIM_CONE,
    ] {
        for _ in 0..1500 {
            let p = random_prim(&mut rng, t);
            let (w, _, _) = worst_slope(&p, &mut rng, 6, 400, 40);
            let e = table.entry(class_key(&p)).or_insert((0.0, 0, true));
            e.0 = e.0.max(w);
            e.1 += 1;
            e.2 &= p.proven();
        }
    }
    for (k, (w, n, proven)) in &table {
        println!("{k:70} n={n:4} worst={w:10.6} proven={proven}");
    }
}

/// Check `quota` proven parameter sets drawn by `draw` (redrawing past the
/// ones the predicate refuses) and return how many were checked.
fn check_bucket(
    rng: &mut Lcg,
    label: &str,
    quota: usize,
    draw: &dyn Fn(&mut Lcg) -> Prim,
) -> usize {
    // `PRIM_LIPSCHITZ_DEEP=<n>` multiplies every quota (a deep run, e.g. 30,
    // in release); the default keeps the debug suite fast.
    let quota = quota
        * std::env::var("PRIM_LIPSCHITZ_DEEP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
    let mut proven_here = 0usize;
    let mut drawn = 0usize;
    while proven_here < quota && drawn < 50 * quota {
        drawn += 1;
        let p = draw(rng);
        if !p.proven() {
            continue;
        }
        proven_here += 1;
        let (w, a, b) = worst_slope(&p, rng, 4, 300, 30);
        assert!(
            w <= 1.0 + 1e-4,
            "{label}: slope {w} between {a:?} and {b:?} for proven params {p:?}"
        );
    }
    assert!(
        proven_here == quota,
        "{label}: only {proven_here} of {quota} draws were proven"
    );
    proven_here
}

/// THE GATE: every proven class is sampled bucket by bucket (each bevel
/// profile x cap profile x smooth on / off for the oblong and both prism
/// formulas, each cone branch, the historical five), and every proven
/// parameter set is 1-Lipschitz to f64 rounding.
#[test]
fn proven_parameter_sets_are_one_lipschitz() {
    let mut rng = Lcg(0x11B5_C0DE);
    let mut checked = 0usize;
    for &t in &[
        PRIM_BOX,
        PRIM_CYLINDER,
        PRIM_SPHERE,
        PRIM_TORUS,
        PRIM_CAPSULE,
    ] {
        checked += check_bucket(&mut rng, &format!("type {t}"), 12, &|rng| {
            random_prim(rng, t)
        });
    }
    let profiles = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    for (variant, t, sides) in [
        ("oblong", PRIM_OBLONG, 0.0f32),
        ("prism-3", PRIM_PRISM, 3.0),
        ("prism-N", PRIM_PRISM, -1.0),
    ] {
        for &bev in &profiles {
            for &cap in &profiles {
                for (bev_smooth, cap_smooth) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let label = format!(
                        "{variant} bevel {bev}{} cap {cap}{}",
                        if bev_smooth { "s" } else { "" },
                        if cap_smooth { "s" } else { "" }
                    );
                    checked += check_bucket(&mut rng, &label, 3, &|rng| {
                        let mut p = random_prim(rng, t);
                        if sides > 0.0 {
                            p.shape_param = sides;
                        } else if t == PRIM_PRISM {
                            p.shape_param = rng.pick(&[4.0f32, 5.0, 6.0, 7.0, 8.0, 12.0, 32.0]);
                        }
                        p.bevel_profile = bev;
                        p.profile = cap;
                        let size = p.size() as f32;
                        if p.bevel <= 0.0 {
                            p.bevel = 0.05 * size;
                        }
                        if p.rounding <= 0.0 {
                            p.rounding = 0.04 * size;
                        }
                        p.bevel_chamfer_smooth = if bev_smooth {
                            p.bevel * rng.range(0.05, 0.9) as f32
                        } else {
                            0.0
                        };
                        p.chamfer_smooth = if cap_smooth {
                            p.rounding * rng.range(0.05, 0.9) as f32
                        } else {
                            0.0
                        };
                        p
                    });
                }
            }
        }
    }
    checked += check_bucket(&mut rng, "cone unrounded", 40, &|rng| {
        let mut p = random_prim(rng, PRIM_CONE);
        p.rounding = 0.0;
        p
    });
    checked += check_bucket(&mut rng, "cone round", 40, &|rng| {
        let mut p = random_prim(rng, PRIM_CONE);
        p.profile = 0.0;
        p.rounding = (p.size() * rng.range(0.005, 0.2)) as f32;
        p.shape_param = rng.range(0.05, 1.0) as f32;
        p
    });
    // The own Taper (Chisel 6) on both prism formulas, up to pointed, after
    // every bucket above (their draws stay the same): its Lipschitz
    // correction (`eas3l_sdf::primitives::taper_lipschitz`) keeps every proven
    // prism 1-Lipschitz.
    for (variant, sides) in [("prism-3", 3.0f32), ("prism-N", -1.0)] {
        for &bev in &profiles {
            for &cap in &profiles {
                for &taper in &[0.25f32, 0.6, 1.0] {
                    let label = format!("{variant} bevel {bev} cap {cap} taper {taper}");
                    checked += check_bucket(&mut rng, &label, 2, &|rng| {
                        let mut p = random_prim(rng, PRIM_PRISM);
                        p.shape_param = if sides > 0.0 {
                            sides
                        } else {
                            rng.pick(&[4.0f32, 5.0, 6.0, 8.0, 12.0])
                        };
                        p.bevel_profile = bev;
                        p.profile = cap;
                        let size = p.size() as f32;
                        if p.bevel <= 0.0 {
                            p.bevel = 0.05 * size;
                        }
                        if p.rounding <= 0.0 {
                            p.rounding = 0.04 * size;
                        }
                        p.taper = taper;
                        p
                    });
                }
            }
        }
    }
    assert!(checked > 0);
}

/// Refused classes stay refused: a tapered trapezoid's region-switched cap
/// factor and its smooth-chamfer bevel branch jump (measured slopes of 10
/// to 70), and a cone's Lp / chamfer profiles combine non-orthogonal normals.
#[test]
fn refused_classes_are_never_proven() {
    let mut rng = Lcg(0x0FF5_1DE5);
    for _ in 0..2000 {
        let p = random_prim(&mut rng, PRIM_TRAPEZOID);
        assert!(!p.proven(), "a trapezoid was proven: {p:?}");
        let mut c = random_prim(&mut rng, PRIM_CONE);
        if c.rounding >= 0.0001 && c.profile != 0.0 {
            c.profile = rng.pick(&[1.0f32, 2.0, 3.0, 4.0]);
            assert!(!c.proven(), "a non-Round rounded cone was proven: {c:?}");
        }
    }
}

/// Diagnosis (not a gate): the worst rounded Round-profile cones, with
/// their parameters and the two points.
#[test]
#[ignore = "diagnosis; run in release with --nocapture"]
fn diagnose_round_cones() {
    let mut rng = Lcg(0xC0DE_0003);
    let mut found: Vec<(f64, Prim, [f64; 3], [f64; 3])> = Vec::new();
    for _ in 0..3000 {
        let mut p = random_prim(&mut rng, PRIM_CONE);
        p.profile = 0.0;
        if p.rounding <= 0.0 {
            continue;
        }
        let (w, a, b) = worst_slope(&p, &mut rng, 6, 400, 40);
        if w > 1.0001 {
            found.push((w, p, a, b));
        }
    }
    found.sort_by(|x, y| y.0.total_cmp(&x.0));
    println!("{} of the round cones exceed 1.0001", found.len());
    for (w, p, a, b) in found.iter().take(12) {
        let he = p.half_extents;
        let r = he[0].min(he[1]);
        println!(
            "w={w:8.3} r={r:.3} h={:.3} cap={:.3} round={:.3} round/r={:.2} round/h={:.2} a={a:?} fa={:.4} b={b:?} fb={:.4}",
            he[2],
            p.shape_param,
            p.rounding,
            p.rounding / r,
            p.rounding / he[2],
            p.eval(*a),
            p.eval(*b)
        );
    }
}
