//! Shared CURVE_RAIL fixtures for the rail tests and the timing harness:
//! deterministic paths, sections and sample points (no RNG crate — a fixed
//! LCG), and the rail rows decoded back into pieces.

#![allow(dead_code)]

use eas3l_compile::curve::{self, RailSection};
use eas3l_sdf::primitives::sd_curve_rail;

pub type Seg3 = [[f64; 3]; 4];

pub struct RailFixture {
    pub name: &'static str,
    pub segments: Vec<Seg3>,
    /// Per-segment `[start, end]` scales and twists (the wire form).
    pub seg_scales: Vec<[f64; 2]>,
    pub seg_twists: Vec<[f64; 2]>,
    pub is_cyclic: bool,
    /// The prim's `tube_radius`: the section's outer radius at scale 1.
    pub radius: f64,
    pub line: Vec<[f64; 2]>,
    pub sides: u32,
    pub inner: f64,
    pub mirror: bool,
    /// The section's rounding, in section radii, and its profile.
    pub round: f64,
    pub profile: u32,
    /// Per point of `line`, its joint (`curve::JOINT_*`); empty: corners.
    pub joints: Vec<u8>,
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

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = norm(a).max(1e-300);
    [a[0] / l, a[1] / l, a[2] / l]
}

pub fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(a, b))
}

/// The straight cubic from `a` to `b`, handles at thirds.
pub fn straight(a: [f64; 3], b: [f64; 3]) -> Seg3 {
    let at = |t: f64| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
}

/// The straight legs through `pts` — a corner at every inner point — closed
/// back to the first for a loop.
pub fn polyline(pts: &[[f64; 3]], closed: bool) -> Vec<Seg3> {
    let n = pts.len();
    let count = if closed { n } else { n - 1 };
    (0..count)
        .map(|i| straight(pts[i], pts[(i + 1) % n]))
        .collect()
}

/// Uniform Catmull-Rom through `pts` as cubic Béziers: one-sided ends on an
/// open path, wrapped tangents on a loop.
pub fn catmull_rom(pts: &[[f64; 3]], closed: bool) -> Vec<Seg3> {
    let n = pts.len();
    let tangent = |i: usize| -> [f64; 3] {
        let (a, b, f) = if closed {
            (pts[(i + n - 1) % n], pts[(i + 1) % n], 0.5)
        } else if i == 0 {
            (pts[0], pts[1], 1.0)
        } else if i == n - 1 {
            (pts[n - 2], pts[n - 1], 1.0)
        } else {
            (pts[i - 1], pts[i + 1], 0.5)
        };
        [(b[0] - a[0]) * f, (b[1] - a[1]) * f, (b[2] - a[2]) * f]
    };
    let count = if closed { n } else { n - 1 };
    (0..count)
        .map(|i| {
            let j = (i + 1) % n;
            let (a, b) = (pts[i], pts[j]);
            let (ta, tb) = (tangent(i), tangent(j));
            [
                a,
                [a[0] + ta[0] / 3.0, a[1] + ta[1] / 3.0, a[2] + ta[2] / 3.0],
                [b[0] - tb[0] / 3.0, b[1] - tb[1] / 3.0, b[2] - tb[2] / 3.0],
                b,
            ]
        })
        .collect()
}

/// Per-segment `[start, end]` pairs from one value per point.
pub fn per_segment(values: &[f64], closed: bool) -> Vec<[f64; 2]> {
    let n = values.len();
    let count = if closed { n } else { n - 1 };
    (0..count)
        .map(|i| [values[i], values[(i + 1) % n]])
        .collect()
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

impl RailFixture {
    /// A plain rail: no scale change, no twist, the default star.
    pub fn plain(name: &'static str, segments: Vec<Seg3>, is_cyclic: bool, radius: f64) -> Self {
        let n = segments.len();
        RailFixture {
            name,
            segments,
            seg_scales: vec![[1.0, 1.0]; n],
            seg_twists: vec![[0.0, 0.0]; n],
            is_cyclic,
            radius,
            line: Vec::new(),
            sides: 5,
            inner: 0.5,
            mirror: true,
            round: 0.0,
            profile: 0,
            joints: Vec::new(),
        }
    }

    pub fn section(&self) -> RailSection<'_> {
        RailSection {
            keep_height: false,
            smooth: 0.0,
            line: &self.line,
            sides: self.sides,
            inner: self.inner,
            mirror: self.mirror,
            round: self.round,
            profile: self.profile,
            joints: &self.joints,
        }
    }

    pub fn max_scale(&self) -> f64 {
        self.seg_scales
            .iter()
            .fold(0.0f64, |m, s| m.max(s[0]).max(s[1]))
    }

    /// Control-hull bounds padded by `pad` section radii: `(min, max)`.
    pub fn bounds(&self, pad: f64) -> ([f64; 3], [f64; 3]) {
        let pad = self.radius * self.max_scale() * pad;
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

    /// The packed rail rows, widened to f64 (what the CPU evaluator walks).
    pub fn rows(&self) -> Vec<[f64; 4]> {
        self.rows_within(usize::MAX).expect("rail fixture builds")
    }

    pub fn rows_within(&self, max_slots: usize) -> Option<Vec<[f64; 4]>> {
        curve::rail_buffer(
            &self.segments,
            &self.seg_scales,
            &self.seg_twists,
            self.is_cyclic,
            [0.0; 3],
            self.radius,
            &self.section(),
            max_slots,
        )
        .map(widen)
    }

    pub fn row_count(&self) -> usize {
        self.rows().len()
    }

    /// The CPU field of this rail as a closure over the packed rows.
    pub fn evaluator(&self) -> impl Fn([f64; 3]) -> f64 {
        let rows = self.rows();
        let radius = self.radius;
        move |p| sd_curve_rail(p, radius, 0.0, 0.0, 0.0, &rows)
    }

    /// The display rings of this rail (`curve::rail_rings`).
    pub fn rings(&self, steps: usize) -> (Vec<Vec<[f64; 3]>>, bool) {
        curve::rail_rings(
            &self.segments,
            &self.seg_scales,
            &self.seg_twists,
            self.is_cyclic,
            self.radius,
            &self.section(),
            steps,
        )
    }
}

// --- the fixtures ----------------------------------------------------------------

/// One straight run along X, the default star.
pub fn straight_star() -> RailFixture {
    RailFixture::plain(
        "straight",
        vec![straight([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])],
        false,
        0.3,
    )
}

/// A level S through four smooth points, its bends several times wider
/// than its section.
pub fn s_curve() -> RailFixture {
    let pts = [
        [-1.5, -0.3, 0.0],
        [-0.5, 0.3, 0.0],
        [0.5, -0.3, 0.0],
        [1.5, 0.3, 0.0],
    ];
    RailFixture::plain("s_curve", catmull_rom(&pts, false), false, 0.1)
}

/// An S that leaves its plane.
pub fn s_curve_3d() -> RailFixture {
    let pts = [
        [-1.5, -0.3, 0.0],
        [-0.5, 0.3, 0.25],
        [0.5, -0.3, -0.25],
        [1.5, 0.3, 0.1],
    ];
    RailFixture::plain("s_curve_3d", catmull_rom(&pts, false), false, 0.1)
}

/// An S fatter than its own bends (`curvature * radius` up to 1.2): the
/// inside of each bend folds — past what the field promises a clean surface
/// for, and still inside every bound it keeps.
pub fn fat_s() -> RailFixture {
    let pts = [
        [-1.5, -0.5, 0.0],
        [-0.5, 0.5, 0.0],
        [0.5, -0.5, 0.0],
        [1.5, 0.5, 0.0],
    ];
    RailFixture::plain("fat_s", catmull_rom(&pts, false), false, 0.2)
}

/// A smooth loop of four quarter turns of radius 1 whose points stand
/// `lift` off its plane.
fn round_loop(lift: [f64; 4]) -> Vec<Seg3> {
    // The handle length of a quarter circle's cubic.
    const K: f64 = 0.552_284_749_830_793_4;
    let at = |i: usize| -> ([f64; 3], [f64; 3]) {
        let a = std::f64::consts::FRAC_PI_2 * i as f64;
        (
            [a.cos(), a.sin(), lift[i % 4]],
            [-a.sin() * K, a.cos() * K, 0.0],
        )
    };
    (0..4)
        .map(|i| {
            let ((a, ta), (b, tb)) = (at(i), at(i + 1));
            [
                a,
                [a[0] + ta[0], a[1] + ta[1], a[2] + ta[2]],
                [b[0] - tb[0], b[1] - tb[1], b[2] - tb[2]],
                b,
            ]
        })
        .collect()
}

/// Straight legs with a corner at each inner point: 53 degrees in the plane,
/// then a right angle out of it.
pub fn corners() -> RailFixture {
    let pts = [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [0.6, 0.8, 0.9],
    ];
    RailFixture::plain("corners", polyline(&pts, false), false, 0.12)
}

/// A hairpin of two straight legs: a turn of about 156 degrees, past the
/// miter limit.
pub fn sharp() -> RailFixture {
    let pts = [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.9, 0.4, 0.0]];
    RailFixture::plain("sharp", polyline(&pts, false), false, 0.1)
}

/// A level ring.
pub fn ring() -> RailFixture {
    RailFixture::plain("ring", round_loop([0.0; 4]), true, 0.15)
}

/// A loop that leaves its plane, and not evenly: its frame does not come
/// home.
pub fn saddle() -> RailFixture {
    RailFixture::plain("saddle", round_loop([0.5, -0.1, 0.3, -0.4]), true, 0.12)
}

/// A level triangle of straight legs: three miters of 120 degrees.
pub fn triangle() -> RailFixture {
    let pts = [[1.0, 0.0, 0.0], [-0.5, 0.866, 0.0], [-0.5, -0.866, 0.0]];
    RailFixture::plain("triangle", polyline(&pts, true), true, 0.1)
}

/// One straight run that turns once round on its way.
pub fn twisted() -> RailFixture {
    let mut fx = straight_star();
    fx.name = "twisted";
    fx.seg_twists = vec![[0.0, std::f64::consts::TAU]];
    fx
}

/// One straight run that tapers to a point.
pub fn taper() -> RailFixture {
    let mut fx = straight_star();
    fx.name = "taper";
    fx.seg_scales = vec![[1.0, 0.0]];
    fx
}

/// The 3D S with a scale and a twist of its own at every point.
pub fn worked() -> RailFixture {
    let mut fx = s_curve_3d();
    fx.name = "worked";
    fx.seg_scales = per_segment(&[1.0, 0.6, 1.3, 0.8], false);
    fx.seg_twists = per_segment(&[0.0, 0.9, -0.4, 1.6], false);
    fx
}

/// A flower: six mirrored lobes on a line that bulges outward.
pub fn flower() -> RailFixture {
    let mut fx = s_curve();
    fx.name = "flower";
    fx.sides = 6;
    fx.inner = 0.55;
    // A quarter circle from (0, 1) to (1, 0), bulging toward (1, 1).
    fx.line = (0..=32)
        .map(|k| {
            let a = std::f64::consts::FRAC_PI_2 * f64::from(k) / 32.0;
            [a.sin(), a.cos()]
        })
        .collect();
    fx
}

/// A ratchet: eight teeth, no mirror — each a ramp and a radial step back.
pub fn ratchet() -> RailFixture {
    let mut fx = s_curve();
    fx.name = "ratchet";
    fx.sides = 8;
    fx.inner = 0.7;
    fx.mirror = false;
    fx
}

/// A gear: twelve mirrored teeth with flat tops and flat valleys.
pub fn gear() -> RailFixture {
    let mut fx = straight_star();
    fx.name = "gear";
    fx.sides = 12;
    fx.inner = 0.75;
    fx.line = vec![[0.0, 1.0], [0.4, 1.0], [0.6, 0.0], [1.0, 0.0]];
    fx
}

/// A long thin rail: `n` segments of a rising, wobbling helix.
pub fn wire(name: &'static str, n: usize) -> RailFixture {
    let pts: Vec<[f64; 3]> = (0..=n)
        .map(|i| {
            let a = i as f64 * 0.55;
            let r = 1.0 + 0.25 * (a * 0.37).sin();
            [r * a.cos(), r * a.sin(), 0.06 * i as f64]
        })
        .collect();
    RailFixture::plain(name, catmull_rom(&pts, false), false, 0.03)
}

/// The shapes the field tests walk.
pub fn fixtures() -> Vec<RailFixture> {
    vec![
        straight_star(),
        s_curve(),
        s_curve_3d(),
        fat_s(),
        corners(),
        sharp(),
        ring(),
        saddle(),
        triangle(),
        twisted(),
        taper(),
        worked(),
        flower(),
        ratchet(),
        gear(),
    ]
}

// --- sample points ---------------------------------------------------------------

/// `n` points uniform in the bounds padded by two section radii.
pub fn bbox_points(fx: &RailFixture, n: usize, seed: u64) -> Vec<[f64; 3]> {
    let (lo, hi) = fx.bounds(2.0);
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

/// `n` points in a band round the section's outer radius: a point of the
/// path, pushed out between 0.2 and 1.4 radii in a random direction.
pub fn band_points(fx: &RailFixture, n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let seg = &fx.segments
                [(rng.next_f64() * fx.segments.len() as f64) as usize % fx.segments.len()];
            let c = eval_bezier(seg, rng.next_f64());
            let dir = unit([
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ]);
            let r = fx.radius * fx.max_scale() * rng.range(0.2, 1.4);
            [c[0] + dir[0] * r, c[1] + dir[1] * r, c[2] + dir[2] * r]
        })
        .collect()
}

/// A section off its path (its centre outside it) hands over to the tube
/// under a ceiling instead of on the ramp (`sd_curve_rail`'s head), as the
/// tests have it: the tube's distance `tube_d` plus a quadratic smooth min, a
/// quarter of what it mixes wide, of the section's excess `near - tube_d`
/// over it and the ceiling's, twice what is left to two bounds, its last 0.3
/// bound a parabola.
pub fn under_ceiling(near: f64, tube_d: f64, to_line: f64, bound: f64) -> f64 {
    let left = 2.0 * bound - to_line;
    if left <= 0.0 {
        return tube_d;
    }
    let room = if left < 0.3 * bound {
        left * left / (0.3 * bound)
    } else {
        2.0 * left - 0.3 * bound
    };
    let over = (near - tube_d).max(0.0);
    let width = 0.25 * (over + room);
    let h = if width > 0.0 {
        (1.0 - (over - room).abs() / width).max(0.0)
    } else {
        0.0
    };
    tube_d + over.min(room) - 0.25 * width * h * h
}

// --- the rows, decoded -----------------------------------------------------------

/// One piece decoded from the rail rows.
#[derive(Clone, Copy, Debug)]
pub struct RowPiece {
    pub p0: [f64; 3],
    pub c1: [f64; 3],
    pub c2: [f64; 3],
    pub c3: [f64; 3],
    pub dev: f64,
    pub bound: f64,
    /// Power-basis coefficients of the scale and of the twist.
    pub scale: [f64; 4],
    pub twist: [f64; 4],
    pub normal: [f64; 3],
    pub lean: [[f64; 2]; 2],
    pub cap: [bool; 2],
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

    pub fn tangent(&self, t: f64) -> [f64; 3] {
        unit(self.velocity(t))
    }

    pub fn scale(&self, t: f64) -> f64 {
        let s = &self.scale;
        s[0] + t * (s[1] + t * (s[2] + t * s[3]))
    }

    pub fn twist(&self, t: f64) -> f64 {
        let w = &self.twist;
        w[0] + t * (w[1] + t * (w[2] + t * w[3]))
    }

    /// The frame's normal at `t`: the start normal turned by the rotation
    /// that takes the start tangent to the tangent at `t`, written out as
    /// the rotation it is (Rodrigues) rather than the kernels' shortcut.
    pub fn normal(&self, t: f64) -> [f64; 3] {
        let (a, b) = (self.tangent(0.0), self.tangent(t));
        let axis = cross(a, b);
        let (sin, cos) = (norm(axis), dot(a, b));
        if sin < 1e-14 {
            return self.normal;
        }
        let k = unit(axis);
        let n = self.normal;
        let (kxn, kdn) = (cross(k, n), dot(k, n));
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[i] = n[i] * cos + kxn[i] * sin + k[i] * kdn * (1.0 - cos);
        }
        out
    }

    pub fn binormal(&self, t: f64) -> [f64; 3] {
        cross(self.tangent(t), self.normal(t))
    }
}

/// The decoded header and pieces of a rail buffer.
pub struct Decoded {
    pub pieces: Vec<RowPiece>,
    pub n_groups: usize,
    pub group_size: usize,
    pub bound_max: f64,
    pub edges: Vec<[f64; 4]>,
    /// The lobe count, negative without the mirror.
    pub sides: f64,
    pub inv_lip: f64,
    /// The unit section's distance at its own centre.
    pub centre: f64,
}

pub fn decode_rows(rows: &[[f64; 4]]) -> Decoded {
    let (n, n_groups, group_size) = (
        rows[0][0] as usize,
        rows[0][1] as usize,
        rows[0][2] as usize,
    );
    let n_edges = rows[1][0] as usize;
    let group_base = curve::RAIL_HEAD_ROWS + n_edges;
    let base = group_base + curve::RAIL_GROUP_ROWS * n_groups;
    assert_eq!(rows.len(), base + curve::RAIL_PIECE_ROWS * n, "row count");
    let pieces = (0..n)
        .map(|i| {
            let r = &rows[base + curve::RAIL_PIECE_ROWS * i..];
            let e = [r[1][0], r[1][1], r[1][2]];
            let c1 = [r[2][0], r[2][1], r[2][2]];
            let c2 = [r[3][0], r[3][1], r[3][2]];
            let ends = r[5][2] as usize;
            RowPiece {
                p0: [r[0][0], r[0][1], r[0][2]],
                c1,
                c2,
                c3: [
                    e[0] - c1[0] - c2[0],
                    e[1] - c1[1] - c2[1],
                    e[2] - c1[2] - c2[2],
                ],
                dev: r[0][3],
                bound: r[1][3],
                scale: [r[2][3], r[3][3], r[4][0], r[4][1]],
                twist: [r[4][2], r[4][3], r[5][0], r[5][1]],
                normal: [r[6][0], r[6][1], r[6][2]],
                lean: [[r[7][0], r[7][1]], [r[7][2], r[7][3]]],
                cap: [ends & 1 == 1, ends & 2 == 2],
            }
        })
        .collect();
    Decoded {
        pieces,
        n_groups,
        group_size,
        bound_max: rows[0][3],
        edges: rows[curve::RAIL_HEAD_ROWS..group_base].to_vec(),
        sides: rows[1][1],
        inv_lip: rows[1][2],
        centre: rows[1][3],
    }
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
