//! Shared CURVE_TUBE fixtures for the tube tests and the timing harness:
//! deterministic paths, radii and sample points (no RNG crate — a fixed LCG).

#![allow(dead_code)]

use eas3l_compile::curve;
use eas3l_sdf::primitives::sd_curve_tube;

pub type Seg3 = [[f64; 3]; 4];

pub struct TubeFixture {
    pub name: &'static str,
    pub segments: Vec<Seg3>,
    /// Per-segment `[r_start, r_end]` relative radii (the wire form).
    pub seg_radii: Vec<[f64; 2]>,
    pub is_cyclic: bool,
    /// The prim's `tube_radius` (multiplies the relative radii).
    pub radius: f64,
}

/// Deterministic 64-bit LCG → uniform f64 in `[0, 1)`.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// Uniform Catmull-Rom through `pts` as cubic Béziers (one-sided ends).
pub fn catmull_rom(pts: &[[f64; 3]]) -> Vec<Seg3> {
    let n = pts.len();
    let tangent = |i: usize| -> [f64; 3] {
        let (a, b, f) = if i == 0 {
            (pts[0], pts[1], 1.0)
        } else if i == n - 1 {
            (pts[n - 2], pts[n - 1], 1.0)
        } else {
            (pts[i - 1], pts[i + 1], 0.5)
        };
        [(b[0] - a[0]) * f, (b[1] - a[1]) * f, (b[2] - a[2]) * f]
    };
    (0..n - 1)
        .map(|i| {
            let (a, b) = (pts[i], pts[i + 1]);
            let (ta, tb) = (tangent(i), tangent(i + 1));
            [
                a,
                [a[0] + ta[0] / 3.0, a[1] + ta[1] / 3.0, a[2] + ta[2] / 3.0],
                [b[0] - tb[0] / 3.0, b[1] - tb[1] / 3.0, b[2] - tb[2] / 3.0],
                b,
            ]
        })
        .collect()
}

fn radii_from_points(point_radii: &[f64]) -> Vec<[f64; 2]> {
    point_radii.windows(2).map(|w| [w[0], w[1]]).collect()
}

pub fn eval_bezier(seg: &Seg3, t: f64) -> [f64; 3] {
    let u = 1.0 - t;
    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        a * seg[0][0] + b * seg[1][0] + c * seg[2][0] + d * seg[3][0],
        a * seg[0][1] + b * seg[1][1] + c * seg[2][1] + d * seg[3][1],
        a * seg[0][2] + b * seg[1][2] + c * seg[2][2] + d * seg[3][2],
    ]
}

/// The short S the Add Curve Tube operator makes, constant radius.
pub fn s_curve() -> TubeFixture {
    let pts = [
        [-1.5, -0.5, 0.0],
        [-0.5, 0.5, 0.3],
        [0.5, -0.5, -0.3],
        [1.5, 0.5, 0.0],
    ];
    TubeFixture {
        name: "s_curve",
        segments: catmull_rom(&pts),
        seg_radii: radii_from_points(&[1.0, 1.0, 1.0, 1.0]),
        is_cyclic: false,
        radius: 0.2,
    }
}

/// A muscle: thin tendon ends, a fat belly, a gentle bend.
pub fn muscle() -> TubeFixture {
    let pts = [
        [-1.2, 0.0, 0.0],
        [-0.5, 0.25, 0.05],
        [0.2, 0.3, 0.0],
        [0.8, 0.1, -0.05],
        [1.3, -0.1, 0.0],
    ];
    TubeFixture {
        name: "muscle",
        segments: catmull_rom(&pts),
        seg_radii: radii_from_points(&[0.2, 0.9, 1.4, 0.7, 0.15]),
        is_cyclic: false,
        radius: 0.25,
    }
}

/// A long thin wire: `n` segments of a rising, wobbling helix.
pub fn wire(name: &'static str, n: usize) -> TubeFixture {
    let pts: Vec<[f64; 3]> = (0..=n)
        .map(|i| {
            let a = i as f64 * 0.55;
            let r = 1.0 + 0.25 * (a * 0.37).sin();
            [r * a.cos(), r * a.sin(), 0.06 * i as f64]
        })
        .collect();
    TubeFixture {
        name,
        segments: catmull_rom(&pts),
        seg_radii: vec![[1.0, 1.0]; n],
        is_cyclic: false,
        radius: 0.03,
    }
}

/// A planar S as fat as its own bends: the inside of each bend folds.
pub fn fat_s() -> TubeFixture {
    let pts = [
        [-1.0, 0.0, 0.0],
        [-0.33, 0.5, 0.0],
        [0.33, -0.5, 0.0],
        [1.0, 0.0, 0.0],
    ];
    TubeFixture {
        name: "fat_s",
        segments: catmull_rom(&pts),
        seg_radii: radii_from_points(&[1.0, 1.0, 1.0, 1.0]),
        is_cyclic: false,
        radius: 0.5,
    }
}

/// A fat body with an arm folded back over it, thinner toward both ends.
pub fn folded_arm() -> TubeFixture {
    let pts = [
        [1.3, 0.95, 0.0],
        [0.1, 1.15, 0.1],
        [-0.75, 0.55, 0.0],
        [-0.45, -0.25, -0.1],
        [0.6, -0.45, 0.0],
        [1.25, -1.2, 0.1],
    ];
    TubeFixture {
        name: "folded_arm",
        segments: catmull_rom(&pts),
        seg_radii: radii_from_points(&[0.55, 0.9, 1.15, 1.2, 1.0, 0.8]),
        is_cyclic: false,
        radius: 0.5,
    }
}

/// A hairpin: two legs running back along each other, close enough to touch.
pub fn hairpin() -> TubeFixture {
    let pts = [
        [-2.2, 0.42, 0.0],
        [-0.6, 0.42, 0.0],
        [0.45, 0.0, 0.0],
        [-0.6, -0.42, 0.0],
        [-2.2, -0.42, 0.0],
    ];
    TubeFixture {
        name: "hairpin",
        segments: catmull_rom(&pts),
        seg_radii: radii_from_points(&[1.0; 5]),
        is_cyclic: false,
        radius: 0.36,
    }
}

/// Tubes that overlap themselves — where the self blend acts.
pub fn folded_fixtures() -> Vec<TubeFixture> {
    vec![fat_s(), folded_arm(), hairpin()]
}

pub fn fixtures() -> Vec<TubeFixture> {
    vec![
        s_curve(),
        muscle(),
        wire("wire64", 64),
        wire("wire256", 256),
    ]
}

impl TubeFixture {
    pub fn max_rel_radius(&self) -> f64 {
        self.seg_radii
            .iter()
            .fold(0.0f64, |m, r| m.max(r[0]).max(r[1]))
    }

    /// Padded control-hull bounds: `(min, max)`.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let pad = self.radius * self.max_rel_radius() * 2.0 + 0.1;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for seg in &self.segments {
            for p in seg {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] - pad);
                    hi[k] = hi[k].max(p[k] + pad);
                }
            }
        }
        (lo, hi)
    }

    /// The packed tube rows, widened to f64 (what the CPU evaluator walks).
    pub fn rows(&self) -> Vec<[f64; 4]> {
        curve::tube_buffer(
            &self.segments,
            &self.seg_radii,
            self.is_cyclic,
            [0.0; 3],
            self.radius,
            usize::MAX,
        )
        .map(widen)
        .expect("tube fixture builds")
    }

    /// The same rows with the self blend switched off: the plain union of
    /// spheres, whose value the oracles know.
    pub fn rows_exact(&self) -> Vec<[f64; 4]> {
        let mut rows = self.rows();
        rows[1][3] = 0.0;
        rows[2][3] = 0.0;
        rows
    }

    /// The self-blend strength the builder set (0 = the tube never meets
    /// itself) and how many nodes it placed.
    pub fn blend(&self) -> (f64, usize) {
        let rows = self.rows();
        let (n, n_groups) = (rows[0][0] as usize, rows[0][1] as usize);
        let base = 1 + curve::TUBE_GROUP_ROWS * n_groups;
        let nodes = (0..n)
            .map(|i| (0.5 * rows[base + curve::TUBE_PIECE_ROWS * i + 4][2]).floor() as usize)
            .sum();
        (rows[1][3].abs(), nodes)
    }

    pub fn row_count(&self) -> usize {
        self.rows().len()
    }

    /// The CPU field of this tube as a closure over the packed rows.
    pub fn evaluator(&self) -> impl Fn([f64; 3]) -> f64 {
        let rows = self.rows();
        let radius = self.radius;
        move |p| sd_curve_tube(p, radius, &rows)
    }

    /// The plain union of spheres ([`TubeFixture::rows_exact`]) as a closure.
    pub fn exact_evaluator(&self) -> impl Fn([f64; 3]) -> f64 {
        let rows = self.rows_exact();
        let radius = self.radius;
        move |p| sd_curve_tube(p, radius, &rows)
    }
}

/// One piece decoded from the tube rows: `C(t) = p0 + t(c1 + t(c2 + t c3))`,
/// `R(t) = r[0] + t(r[1] + t(r[2] + t r[3]))` (relative radius).
#[derive(Clone, Copy, Debug)]
pub struct RowPiece {
    pub p0: [f64; 3],
    pub c1: [f64; 3],
    pub c2: [f64; 3],
    pub c3: [f64; 3],
    pub r: [f64; 4],
    pub dev: f64,
    pub rmax: f64,
}

impl RowPiece {
    pub fn point(&self, t: f64) -> [f64; 3] {
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = self.p0[k] + t * (self.c1[k] + t * (self.c2[k] + t * self.c3[k]));
        }
        out
    }

    pub fn velocity(&self, t: f64) -> [f64; 3] {
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = self.c1[k] + t * (2.0 * self.c2[k] + 3.0 * t * self.c3[k]);
        }
        out
    }

    pub fn radius(&self, t: f64) -> f64 {
        self.r[0] + t * (self.r[1] + t * (self.r[2] + t * self.r[3]))
    }

    pub fn radius_rate(&self, t: f64) -> f64 {
        self.r[1] + t * (2.0 * self.r[2] + 3.0 * t * self.r[3])
    }
}

/// Decode `(pieces, group_size, n_groups)` from packed tube rows.
pub fn decode_rows(rows: &[[f64; 4]]) -> (Vec<RowPiece>, usize, usize) {
    let n = rows[0][0] as usize;
    let n_groups = rows[0][1] as usize;
    let base = 1 + curve::TUBE_GROUP_ROWS * n_groups;
    let pieces = (0..n)
        .map(|i| {
            let b = base + curve::TUBE_PIECE_ROWS * i;
            let (a0, a1, a2, a3, a4) =
                (rows[b], rows[b + 1], rows[b + 2], rows[b + 3], rows[b + 4]);
            let c1 = [a2[0], a2[1], a2[2]];
            let c2 = [a3[0], a3[1], a3[2]];
            RowPiece {
                p0: [a0[0], a0[1], a0[2]],
                c1,
                c2,
                c3: [
                    a1[0] - c1[0] - c2[0],
                    a1[1] - c1[1] - c2[1],
                    a1[2] - c1[2] - c2[2],
                ],
                r: [a2[3], a3[3], a4[0], a4[1]],
                dev: a0[3],
                rmax: a1[3],
            }
        })
        .collect();
    (pieces, rows[0][2] as usize, n_groups)
}

/// `n` points uniform in the fixture's padded bounds.
pub fn bbox_points(fx: &TubeFixture, n: usize, seed: u64) -> Vec<[f64; 3]> {
    let (lo, hi) = fx.bounds();
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            [
                rng.range(lo[0], hi[0]),
                rng.range(lo[1], hi[1]),
                rng.range(lo[2], hi[2]),
            ]
        })
        .collect()
}

/// `n` points within two tube radii of the centre line.
pub fn band_points(fx: &TubeFixture, n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = Lcg(seed);
    let reach = fx.radius * fx.max_rel_radius() * 2.0;
    (0..n)
        .map(|_| {
            let seg = &fx.segments
                [(rng.next_f64() * fx.segments.len() as f64) as usize % fx.segments.len()];
            let c = eval_bezier(seg, rng.next_f64());
            [
                c[0] + rng.range(-reach, reach),
                c[1] + rng.range(-reach, reach),
                c[2] + rng.range(-reach, reach),
            ]
        })
        .collect()
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
