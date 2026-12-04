//! CURVE_TUBE (9) — the swept-sphere tube buffer.
//!
//! The tube is the UNION OF SPHERES whose centres run along the cubic-Bézier
//! path and whose radius follows the per-point radii: the field is
//! `min over t of |p - C(t)| - R(t)`, an exact distance outside the tube and
//! 1-Lipschitz everywhere (a min of sphere distances), so it needs no march
//! shrink and blends at its true scale. `sd_curve_tube` (sdf) and
//! `sdCurveTube` (WGSL) walk the rows packed here.
//!
//! Three things happen at build time so the per-sample walk stays short:
//!
//! * **Radius by arc length.** Per-point radii become one slope per point —
//!   monotone Fritsch-Carlson over the segments' arc lengths — and each
//!   segment's asked radius is the cubic Hermite through them IN ARC LENGTH:
//!   C1 along the path whatever the handle lengths, never past its two
//!   points, a two-point ramp one straight cone.
//! * **No seams.** A union of spheres creases wherever the radius asks for
//!   more than the path can carry — fat points close together, a thin one
//!   between them, a radius climbing faster than the path. The built radius
//!   is the asked one raised just enough that it cannot ([`Profile`]): necks
//!   fill in and close points flow into each other, continuously as they
//!   move.
//! * **Tame pieces.** Every segment is split (de Casteljau) until a piece
//!   turns less than [`TURN_MAX`], its control legs are within
//!   [`LEG_RATIO_MAX`] of each other, and one cubic carries its radius. On
//!   such a piece the closest point is a few Newton steps from the chord
//!   projection — no seed scan.
//! * **Bounds.** Each piece carries a capsule around its chord, and runs of
//!   pieces share a bounding box, so a sample skips whole groups with two row
//!   reads and solves only the piece or two it is actually nearest.
//! * **Self blend.** A tube fatter than its own bend, or folded back against
//!   itself, overlaps itself and the union creases there. Pieces where that
//!   can happen are marked with blend nodes ([`mark_blend`]) and the kernel
//!   joins the tube to itself with a smooth union across them. A tube with
//!   no such piece carries no mark and is walked exactly as before.
//!
//! Row layout (`[f32; 4]` each, positions centred on the prim `bbox_center`):
//!
//! ```text
//! 0                      (n_pieces, n_groups, group_size, rmax)      header
//! then 2 rows per group: (lo.xyz, 0) (hi.xyz, 0)                     group box
//!                        the FIRST group's lo row ends in the self-blend
//!                        strength (0 = the tube never blends with itself;
//!                        negative on a loop, which has no end spheres), its
//!                        hi row in how far the blend may lift the surface
//!                        off the plain tube (a share of the radius; for
//!                        whoever boxes the tube — the kernels do not read it)
//! then 5 rows per piece:
//!   +0  (P0.xyz, dev)    dev  = how far the piece strays from its chord
//!   +1  (e.xyz,  rmax)   e    = P3 - P0;  rmax = largest radius on the piece
//!   +2  (c1.xyz, r0)     C(t) = P0 + t(c1 + t(c2 + t c3)),  c3 = e - c1 - c2
//!   +3  (c2.xyz, r1)     R(t) = r0 + t(r1 + t(r2 + t r3))
//!   +4  (r2, r3, mark, rmin)     mark = varies + 2 * nodes: varies = 1 when
//!                                the radius changes on the piece, nodes its
//!                                self-blend node count; rmin = its smallest
//!                                radius
//! ```
//!
//! Radii in the rows are RELATIVE (Blender's point radius); the prim's
//! `tube_radius` multiplies them at evaluation.

/// One cubic Bézier in 3D.
pub type Seg3 = [[f64; 3]; 4];

/// Segments past this are dropped (a deterministic cap, like the old path).
const MAX_TUBE_SEGMENTS: usize = 256;

/// A piece turns at most this much — 45 degrees, summed over its control legs.
const TURN_MAX: f64 = std::f64::consts::FRAC_PI_4;

/// A piece's longest control leg is at most this many times its shortest.
const LEG_RATIO_MAX: f64 = 3.0;

/// Splits per segment are capped at `2^MAX_SPLIT_DEPTH` pieces.
const MAX_SPLIT_DEPTH: u32 = 3;

/// How soft a neck is: the built radius keeps `(R^2)'' <= 2 * SOFTNESS` by
/// arc length. 1 is the edge of a crease; at 0.5 the fillet between two close
/// balls is as round as the neck is thick, and a radius climbs at most
/// `sqrt(0.5)` per unit of path (a 45-degree cone).
const SOFTNESS: f64 = 0.5;

/// Samples of the asked radius per segment for the profile's hull.
const PROFILE_SAMPLES: usize = 24;

/// A piece's radius may miss the profile by this fraction of it (of
/// [`FIT_FLOOR`] times the fattest point, where the tube is thinner than
/// that) before the piece is split.
const RADIUS_FIT: f64 = 0.02;
const FIT_FLOOR: f64 = 0.05;

/// A piece whose own cubic reaches this much of a crease (`(R^2)'' / 2`) is
/// split.
const CREASE_MAX: f64 = 0.9;

/// Where a bridge meets the asked radius, the samples round the meeting are
/// split this many ways, this many times over.
const REFINE_ROUNDS: usize = 2;
const REFINE_SPLIT: usize = 8;

/// How far a tube blends with ITSELF, as a share of the local radius: the
/// `k` of the smooth union the kernel takes across a fold. At 0.3 a fold at
/// right angles gets a fillet about 0.4 radii round; shallower folds get
/// rounder ones.
const SELF_BLEND: f64 = 0.3;

/// A piece is marked for the blend once `curvature * radius` reaches this
/// anywhere on it. The tube overlaps itself from 1; the kernel eases the
/// blend in from a third, so the inner wall fills gradually as a bend
/// tightens instead of at once when it folds. Marking from 0.45 leaves the
/// first of that out — under a hundredth of the radius — and with it every
/// tube whose bends stay wider than about twice its radius.
const BLEND_BEND: f64 = 0.45;

/// ... or once another stretch of the path comes within this many blend
/// reaches of touching it,
const BLEND_NEAR: f64 = 1.5;

/// ... "another stretch" being one beyond such a bend, or one the path
/// reaches only by a way at least this much longer than the gap between them
/// (not simply the next piece along a fat tube).
const BLEND_FOLD: f64 = 0.6;

/// Blend nodes sit this far apart, as a share of the local radius — inside
/// the width the kernel's sum needs to read as an integral — and a piece
/// carries at most [`BLEND_NODES_MAX`] (the kernels' loop bound).
const BLEND_NODE_STEP: f64 = 0.33;
const BLEND_NODES_MAX: u32 = 32;

/// How much of a blend reach a tube marked only for its bends may lift its
/// OUTER surface: this share at the mark, growing at this rate with
/// `curvature * radius` (measured: a tenth of the radius at 1.5, a third of
/// a reach, where this allows a whole one).
const BLEND_LIFT_MIN: f64 = 0.2;
const BLEND_LIFT_RATE: f64 = 1.2;

/// Rows per piece.
pub const TUBE_PIECE_ROWS: usize = 5;

/// Rows per group box.
pub const TUBE_GROUP_ROWS: usize = 2;

/// Pieces per bounding-box group: `sqrt(n)` balances the two passes,
/// clamped so a short tube keeps one or two groups and a long one stays
/// shallow.
pub(super) fn group_size(n_pieces: usize) -> usize {
    ((n_pieces as f64).sqrt().ceil() as usize).clamp(4, 32)
}

const EPS: f64 = 1e-12;

pub(super) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn len(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// de Casteljau at the midpoint: the cubic on `[0, 0.5]` and on `[0.5, 1]`.
pub(super) fn halves(p: &Seg3) -> (Seg3, Seg3) {
    let (p01, p12, p23) = (
        lerp(p[0], p[1], 0.5),
        lerp(p[1], p[2], 0.5),
        lerp(p[2], p[3], 0.5),
    );
    let (p012, p123) = (lerp(p01, p12, 0.5), lerp(p12, p23, 0.5));
    let mid = lerp(p012, p123, 0.5);
    ([p[0], p01, p012, mid], [mid, p123, p23, p[3]])
}

/// Summed turning of the control legs and the longest / shortest leg ratio
/// (zero-length legs skipped) — the two "is this piece tame" tests.
pub(super) fn is_tame(p: &Seg3) -> bool {
    let legs = [sub(p[1], p[0]), sub(p[2], p[1]), sub(p[3], p[2])];
    let lens = legs.map(len);
    let chord = len(sub(p[3], p[0]));
    let scale = lens[0].max(lens[1]).max(lens[2]).max(chord);
    if scale < EPS {
        return true;
    }
    let live: Vec<usize> = (0..3).filter(|&i| lens[i] > 1e-9 * scale).collect();
    let mut turn = 0.0;
    for w in live.windows(2) {
        let c = dot(legs[w[0]], legs[w[1]]) / (lens[w[0]] * lens[w[1]]);
        turn += c.clamp(-1.0, 1.0).acos();
    }
    if turn > TURN_MAX {
        return false;
    }
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for &i in &live {
        lo = lo.min(lens[i]);
        hi = hi.max(lens[i]);
    }
    live.len() < 2 || hi <= LEG_RATIO_MAX * lo
}

/// A cubic's velocity at `t`.
pub(super) fn velocity(p: &Seg3, t: f64) -> [f64; 3] {
    let u = 1.0 - t;
    let mut v = [0.0; 3];
    for (k, out) in v.iter_mut().enumerate() {
        *out = 3.0
            * (u * u * (p[1][k] - p[0][k])
                + 2.0 * u * t * (p[2][k] - p[1][k])
                + t * t * (p[3][k] - p[2][k]));
    }
    v
}

/// Arc length of a cubic from `ta` to `tb`, by 8-point Gauss-Legendre on its
/// speed.
pub(super) fn arc_between(p: &Seg3, ta: f64, tb: f64) -> f64 {
    const X: [f64; 4] = [
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const W: [f64; 4] = [
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_48,
        0.101_228_536_290_376_26,
    ];
    let (mid, half) = (0.5 * (ta + tb), 0.5 * (tb - ta));
    let mut s = 0.0;
    for k in 0..4 {
        s += W[k] * (len(velocity(p, mid - half * X[k])) + len(velocity(p, mid + half * X[k])));
    }
    half * s
}

/// A POLY edge arrives as the degenerate cubic `[a, a, b, b]`: a straight
/// line whose speed is zero at both ends. Re-space its handles at thirds —
/// the same line at uniform speed — so the projection never divides by a
/// vanishing speed.
pub(super) fn straighten(p: &Seg3) -> Seg3 {
    let chord = len(sub(p[3], p[0]));
    let tight = 1e-9 * chord.max(EPS);
    if len(sub(p[1], p[0])) <= tight && len(sub(p[2], p[3])) <= tight {
        return [
            p[0],
            lerp(p[0], p[3], 1.0 / 3.0),
            lerp(p[0], p[3], 2.0 / 3.0),
            p[3],
        ];
    }
    *p
}

/// One radius slope per point, per unit of ARC LENGTH: Fritsch-Carlson
/// weighted harmonic means of the neighbouring secants (zero where they
/// disagree in sign, the one-sided secant at an open end). One value per
/// point keeps the radius C1 across it; the harmonic mean never exceeds three
/// times either secant, which keeps each span monotone.
pub(super) fn radius_slopes(node_r: &[f64], lengths: &[f64], is_cyclic: bool) -> Vec<f64> {
    let n_seg = lengths.len();
    let n_node = node_r.len();
    let end = |i: usize| -> usize {
        if is_cyclic {
            (i + 1) % n_node
        } else {
            i + 1
        }
    };
    let secant: Vec<f64> = (0..n_seg)
        .map(|i| {
            if lengths[i] > EPS {
                (node_r[end(i)] - node_r[i]) / lengths[i]
            } else {
                0.0
            }
        })
        .collect();
    (0..n_node)
        .map(|j| {
            // Segments meeting at node j: `prev` ends here, `next` starts here.
            let prev = if j > 0 {
                Some(j - 1)
            } else if is_cyclic {
                Some(n_seg - 1)
            } else {
                None
            };
            let next = (j < n_seg).then_some(j);
            match (prev, next) {
                (Some(a), Some(b)) => {
                    let (da, db) = (secant[a], secant[b]);
                    if da * db <= 0.0 {
                        0.0
                    } else {
                        let w1 = 2.0 * lengths[b] + lengths[a];
                        let w2 = lengths[b] + 2.0 * lengths[a];
                        (w1 + w2) / (w1 / da + w2 / db)
                    }
                }
                (None, Some(b)) => secant[b],
                (Some(a), None) => secant[a],
                (None, None) => 0.0,
            }
        })
        .collect()
}

/// A source segment with the radius its two points ask for, as a function of
/// ARC LENGTH: the cubic Hermite through their radii `r` with their slopes
/// `m`.
struct Span {
    p: Seg3,
    length: f64,
    r: [f64; 2],
    m: [f64; 2],
}

impl Span {
    /// `(radius, slope per arc length)` at arc length `s` from the start.
    fn radius(&self, s: f64) -> (f64, f64) {
        let l = self.length;
        if l <= EPS {
            return (self.r[0], 0.0);
        }
        let h = (s / l).clamp(0.0, 1.0);
        let (h2, h3) = (h * h, h * h * h);
        let value = (2.0 * h3 - 3.0 * h2 + 1.0) * self.r[0]
            + (h3 - 2.0 * h2 + h) * l * self.m[0]
            + (3.0 * h2 - 2.0 * h3) * self.r[1]
            + (h3 - h2) * l * self.m[1];
        let slope = (6.0 * h2 - 6.0 * h) * (self.r[0] - self.r[1]) / l
            + (3.0 * h2 - 4.0 * h + 1.0) * self.m[0]
            + (3.0 * h2 - 2.0 * h) * self.m[1];
        (value, slope)
    }
}

/// A sample of the asked radius: arc position along the (unrolled) path, the
/// radius there (absolute — the tube radius multiplied in), and where on
/// which span it was read.
#[derive(Clone, Copy)]
struct Sample {
    s: f64,
    r: f64,
    span: usize,
    local: f64,
    /// Lifted onto an end cone: the asked radius no longer stands here.
    raised: bool,
}

/// A sample that made the hull: arc position, SQUARED radius, and its place
/// in the sample list.
#[derive(Clone, Copy)]
struct Knot {
    s: f64,
    q: f64,
    sample: usize,
    raised: bool,
}

/// The squared radius on the BRIDGE from `a` to `b`, and its slope, at `s`:
/// the profile through both whose second derivative is `2 * SOFTNESS`
/// everywhere. At softness 1 it would be the family of spheres through the
/// circle where spheres `a` and `b` cut each other — their bare union, with
/// its crease; below 1 the neck is fatter and the two meet in a fillet.
fn bridge(a: Knot, b: Knot, s: f64) -> (f64, f64) {
    let span = b.s - a.s;
    let chord = (b.q - a.q) / span;
    (
        a.q + chord * (s - a.s) - SOFTNESS * (s - a.s) * (b.s - s),
        chord - SOFTNESS * (a.s + b.s - 2.0 * s),
    )
}

/// Whether the asked radius stands between two neighbouring hull knots:
/// they are neighbouring samples, and neither was lifted.
fn stands(a: Knot, b: Knot) -> bool {
    b.sample == a.sample + 1 && !a.raised && !b.raised
}

/// Lift the samples at the FIRST end onto the steepest cone the softness
/// allows — slope `sqrt(SOFTNESS)`, the cone whose `(R^2)''` is exactly the
/// bound — wherever a later sample's cone reaches over them. The other end is
/// the same call on the reversed list.
fn raise_end(samples: &mut [Sample]) {
    let slope = SOFTNESS.sqrt();
    let Some(s0) = samples.first().map(|m| m.s) else {
        return;
    };
    // The cone through sample m reads `r_m - slope * |s_m - s0|` at the end.
    let reach = |m: &Sample| m.r - slope * (m.s - s0).abs();
    let Some(top) =
        (0..samples.len()).max_by(|&a, &b| reach(&samples[a]).total_cmp(&reach(&samples[b])))
    else {
        return;
    };
    let (st, rt) = (samples[top].s, samples[top].r);
    for sample in &mut samples[..top] {
        sample.r = rt - slope * (st - sample.s).abs();
        sample.raised = true;
    }
}

/// The upper hull of the samples' `R^2 - SOFTNESS * s^2`, left to right: a
/// knot goes when the bridge between its neighbours passes over it. An open
/// path's ends are lifted first.
fn close_profile(samples: &[Sample], is_cyclic: bool) -> Vec<Knot> {
    let mut lifted = samples.to_vec();
    if !is_cyclic {
        raise_end(&mut lifted);
        lifted.reverse();
        raise_end(&mut lifted);
        lifted.reverse();
    }
    let mut hull: Vec<Knot> = Vec::with_capacity(lifted.len());
    for (sample, m) in lifted.iter().enumerate() {
        let knot = Knot {
            s: m.s,
            q: m.r * m.r,
            sample,
            raised: m.raised,
        };
        while hull.len() >= 2 {
            let (a, mid) = (hull[hull.len() - 2], hull[hull.len() - 1]);
            if mid.q > bridge(a, knot, mid.s).0 {
                break;
            }
            hull.pop();
        }
        hull.push(knot);
    }
    hull
}

/// The radius the tube is BUILT with along the whole path: what the points
/// ask for ([`Span::radius`]), raised wherever that would crease the surface.
///
/// The surface of a union of spheres along a line is `y^2 = max over s of
/// R(s)^2 - (x - s)^2`, and it is smooth exactly while the sphere that wins
/// slides along continuously — while `R(s)^2 - s^2` is concave, i.e.
/// `(R^2)'' <= 2`. Past that the winner jumps and the surface shows a hard
/// seam: two fat points close together with a thin one between, a radius
/// climbing faster than the path, a valley too sharp for its width. So the
/// profile here is the smallest one above the asked radius with `(R^2)'' <=
/// 2 * SOFTNESS`: the upper hull of `R^2 - SOFTNESS * s^2` over samples of
/// the asked radius. Where the hull touches, the asked radius stands; where
/// it spans a gap, a [`bridge`] fills the neck. Points far apart are never
/// touched, and the fill grows continuously as they close in.
///
/// On a loop that bound alone keeps the radius from climbing faster than
/// `sqrt(SOFTNESS)` per unit of path. An open path's two ends need it said:
/// each is lifted onto the steepest such cone any sample asks for
/// ([`raise_end`]), so a thin end next to a fat point becomes a round end
/// rather than a sphere buried inside its neighbour.
struct Profile {
    scale: f64,
    starts: Vec<f64>,
    total: f64,
    is_cyclic: bool,
    /// Arc position the hull starts at (a loop is unrolled from its fattest
    /// sample, which is always on the hull).
    origin: f64,
    hull: Vec<Knot>,
}

impl Profile {
    fn new(spans: &[Span], is_cyclic: bool, scale: f64) -> Self {
        let mut starts = Vec::with_capacity(spans.len());
        let mut total = 0.0;
        for span in spans {
            starts.push(total);
            total += span.length;
        }
        let mut profile = Profile {
            scale,
            starts,
            total,
            is_cyclic,
            origin: 0.0,
            hull: Vec::new(),
        };
        if scale <= EPS || total <= EPS {
            return profile;
        }
        let asked = |span: usize, local: f64| scale * spans[span].radius(local).0.max(0.0);

        let tight = 1e-12 * total;
        let mut samples: Vec<Sample> = Vec::with_capacity(spans.len() * PROFILE_SAMPLES + 1);
        let push = |samples: &mut Vec<Sample>, s: f64, span: usize, local: f64| {
            let mut m = Sample {
                s,
                r: asked(span, local),
                span,
                local,
                raised: false,
            };
            // A zero-length segment stacks samples: keep the fattest, on the
            // span the path goes on with.
            if let Some(last) = samples.last_mut() {
                if s - last.s <= tight {
                    m.s = last.s;
                    m.r = m.r.max(last.r);
                    *last = m;
                    return;
                }
            }
            samples.push(m);
        };
        for (i, span) in spans.iter().enumerate() {
            for k in 0..PROFILE_SAMPLES {
                let local = span.length * k as f64 / PROFILE_SAMPLES as f64;
                push(&mut samples, profile.starts[i] + local, i, local);
            }
        }
        if is_cyclic {
            let first = (0..samples.len())
                .max_by(|&a, &b| samples[a].r.total_cmp(&samples[b].r))
                .unwrap_or(0);
            samples.rotate_left(first);
            profile.origin = samples[0].s;
            for m in &mut samples {
                if m.s < profile.origin {
                    m.s += total;
                }
            }
            let mut wrap = samples[0];
            wrap.s += total;
            samples.push(wrap);
        } else {
            let last = spans.len() - 1;
            push(&mut samples, total, last, spans[last].length);
        }

        // The hull's bridges start and end ON samples, so where a bridge
        // meets the asked radius the two slopes differ by what the radius
        // turns within one sample — a small kink the wrong way. Resample the
        // intervals round every such meeting and close again.
        let mut hull = close_profile(&samples, is_cyclic);
        for _ in 0..REFINE_ROUNDS {
            let mut refine = vec![false; samples.len()];
            for k in 1..hull.len().saturating_sub(1) {
                let (a, m, b) = (hull[k - 1], hull[k], hull[k + 1]);
                if !m.raised && !(stands(a, m) && stands(m, b)) {
                    refine[m.sample.saturating_sub(1)] = true;
                    refine[m.sample] = true;
                }
            }
            if !refine.iter().any(|&r| r) {
                break;
            }
            let mut finer: Vec<Sample> = Vec::with_capacity(samples.len() + 64);
            for (k, m) in samples.iter().enumerate() {
                finer.push(*m);
                let Some(next) = samples.get(k + 1) else {
                    break;
                };
                if !refine[k] {
                    continue;
                }
                for j in 1..REFINE_SPLIT {
                    let step = (next.s - m.s) * j as f64 / REFINE_SPLIT as f64;
                    let local = (m.local + step).min(spans[m.span].length);
                    finer.push(Sample {
                        s: m.s + step,
                        r: asked(m.span, local),
                        span: m.span,
                        local,
                        raised: false,
                    });
                }
            }
            samples = finer;
            hull = close_profile(&samples, is_cyclic);
        }
        profile.hull = hull;
        profile
    }

    /// `(radius, slope per arc length)`, relative to the tube radius, at arc
    /// length `local` along span `i`.
    fn radius(&self, spans: &[Span], i: usize, local: f64) -> (f64, f64) {
        let asked = spans[i].radius(local);
        if self.hull.len() < 2 {
            return asked;
        }
        let mut s = self.starts[i] + local;
        if self.is_cyclic {
            // One value for the loop's seam, whichever side asks.
            if s >= self.total {
                s -= self.total;
            }
            if s < self.origin {
                s += self.total;
            }
        }
        let k = self
            .hull
            .partition_point(|v| v.s <= s)
            .clamp(1, self.hull.len() - 1);
        let (a, b) = (self.hull[k - 1], self.hull[k]);
        if stands(a, b) {
            return asked;
        }
        let (q, dq) = bridge(a, b, s);
        let r = q.max(0.0).sqrt();
        let slope = (dq / (2.0 * r.max(1e-9 * self.scale))).clamp(-1.0, 1.0);
        (r / self.scale, slope / self.scale)
    }
}

/// One built piece: a cubic and its radius as a cubic Bézier in the same
/// parameter.
#[derive(Clone, Copy, Debug)]
struct Piece {
    p: Seg3,
    r: [f64; 4],
    /// Self-blend nodes on the piece ([`mark_blend`]); 0 = none.
    nodes: u32,
}

impl Piece {
    fn radius(&self, u: f64) -> f64 {
        let v = 1.0 - u;
        let r = &self.r;
        v * v * v * r[0] + 3.0 * v * v * u * r[1] + 3.0 * v * u * u * r[2] + u * u * u * r[3]
    }

    /// `(R^2)'' / 2 = R'^2 + R R''` by arc length at `u`, in absolute radii:
    /// under 1 the surface is smooth there (see [`Profile`]).
    fn crease(&self, u: f64, scale: f64) -> f64 {
        let (v, r, p) = (1.0 - u, &self.r, &self.p);
        let d1 =
            3.0 * (v * v * (r[1] - r[0]) + 2.0 * v * u * (r[2] - r[1]) + u * u * (r[3] - r[2]));
        let d2 = 6.0 * (v * (r[2] - 2.0 * r[1] + r[0]) + u * (r[3] - 2.0 * r[2] + r[1]));
        let vel = velocity(p, u);
        let mut acc = [0.0; 3];
        for (k, out) in acc.iter_mut().enumerate() {
            *out = 6.0
                * (v * (p[2][k] - 2.0 * p[1][k] + p[0][k])
                    + u * (p[3][k] - 2.0 * p[2][k] + p[1][k]));
        }
        let vv = dot(vel, vel);
        if vv <= EPS {
            return 0.0;
        }
        let slope = scale * d1 / vv.sqrt();
        let bend = scale * (d2 - d1 * dot(vel, acc) / vv) / vv;
        slope * slope + scale * self.radius(u) * bend
    }

    /// `curvature * radius` at `u`, in absolute radii: at 1 the tube's inner
    /// wall has shrunk to a line, past it the tube overlaps itself.
    fn bend(&self, u: f64, scale: f64) -> f64 {
        let (v, p) = (1.0 - u, &self.p);
        let vel = velocity(p, u);
        let mut acc = [0.0; 3];
        for (k, out) in acc.iter_mut().enumerate() {
            *out = 6.0
                * (v * (p[2][k] - 2.0 * p[1][k] + p[0][k])
                    + u * (p[3][k] - 2.0 * p[2][k] + p[1][k]));
        }
        let vv = dot(vel, vel);
        if vv <= EPS {
            return 0.0;
        }
        let cross = [
            vel[1] * acc[2] - vel[2] * acc[1],
            vel[2] * acc[0] - vel[0] * acc[2],
            vel[0] * acc[1] - vel[1] * acc[0],
        ];
        len(cross) / (vv * vv.sqrt()) * scale * self.radius(u).max(0.0)
    }

    /// The worst [`Piece::crease`] along the piece.
    fn worst_crease(&self, scale: f64) -> f64 {
        [0.0, 0.25, 0.5, 0.75, 1.0]
            .iter()
            .map(|&u| self.crease(u, scale))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// The tube under construction: the source segments, their asked radius, and
/// the profile actually built.
struct Path {
    spans: Vec<Span>,
    profile: Profile,
    /// The thinnest radius a piece's fit is measured against (relative).
    fit_floor: f64,
}

impl Path {
    /// The path of `segments` with per-segment endpoint radii `seg_radii`
    /// (relative to `radius`, the tube radius). `None` for no segments.
    fn new(
        segments: &[Seg3],
        seg_radii: &[[f64; 2]],
        is_cyclic: bool,
        radius: f64,
    ) -> Option<Self> {
        let n_in = segments.len().min(seg_radii.len()).min(MAX_TUBE_SEGMENTS);
        if n_in == 0 {
            return None;
        }
        // A truncated loop is no longer a loop.
        let is_cyclic = is_cyclic && n_in == segments.len().min(seg_radii.len());
        let segs: Vec<Seg3> = segments[..n_in].iter().map(straighten).collect();

        // Radii per POINT: each segment's start radius, plus the last end
        // radius on an open path (the wire's shared endpoints agree).
        let mut node_r: Vec<f64> = (0..n_in).map(|i| seg_radii[i][0].max(0.0)).collect();
        if !is_cyclic {
            node_r.push(seg_radii[n_in - 1][1].max(0.0));
        }
        let lengths: Vec<f64> = segs.iter().map(|p| arc_between(p, 0.0, 1.0)).collect();
        let slope = radius_slopes(&node_r, &lengths, is_cyclic);

        let spans: Vec<Span> = (0..n_in)
            .map(|i| {
                let j = if is_cyclic { (i + 1) % n_in } else { i + 1 };
                Span {
                    p: segs[i],
                    length: lengths[i],
                    r: [node_r[i], node_r[j]],
                    m: [slope[i], slope[j]],
                }
            })
            .collect();
        let profile = Profile::new(&spans, is_cyclic, radius.abs());
        let fit_floor = FIT_FLOOR * node_r.iter().fold(0.0f64, |a, &b| a.max(b));
        Some(Path {
            spans,
            profile,
            fit_floor,
        })
    }

    /// The two candidate pieces of span `i` on `[ta, tb]` (`p` is that
    /// stretch of the cubic), both through the profile's radius at the two
    /// ends, so the radius follows the PATH whatever the cubic's own
    /// parameter speed does between them:
    ///
    /// * the Hermite, which also takes the profile's slope at both ends — C1
    ///   with its neighbours;
    /// * the parabola, whose slope runs straight from one end to the other.
    ///   It takes the profile's slope at one end only and leaves the other
    ///   with a slope that turns DOWN across the joint. A radius may do that
    ///   freely — a downward kink is a point's own sphere showing, never a
    ///   seam — and it is what fits the stretch where a fat point's short cap
    ///   runs into a filled neck, which a C1 cubic overshoots.
    fn candidates(&self, i: usize, p: Seg3, ta: f64, tb: f64) -> [Piece; 2] {
        let span = &self.spans[i];
        let (ra, ma) = self
            .profile
            .radius(&self.spans, i, arc_between(&span.p, 0.0, ta));
        let (rb, mb) = self
            .profile
            .radius(&self.spans, i, arc_between(&span.p, 0.0, tb));
        let width = tb - ta;
        // Slopes per unit of the piece's own parameter.
        let (da, db) = (
            ma * len(velocity(&span.p, ta)) * width,
            mb * len(velocity(&span.p, tb)) * width,
        );
        let end = db.max(2.0 * (rb - ra) - da);
        let start = 2.0 * (rb - ra) - end;
        [
            Piece {
                p,
                r: [ra, ra + da / 3.0, rb - db / 3.0, rb],
                nodes: 0,
            },
            Piece {
                p,
                r: [ra, ra + start / 3.0, rb - end / 3.0, rb],
                nodes: 0,
            },
        ]
    }

    /// Whether `piece` carries the radius on `[ta, tb]`: it stays within
    /// [`RADIUS_FIT`] of the profile, and it does not crease.
    fn radius_fits(&self, i: usize, piece: &Piece, ta: f64, tb: f64) -> bool {
        let span = &self.spans[i];
        piece.worst_crease(self.profile.scale) <= CREASE_MAX
            && [0.25, 0.5, 0.75].iter().all(|&u| {
                let t = ta + u * (tb - ta);
                let (want, _) = self
                    .profile
                    .radius(&self.spans, i, arc_between(&span.p, 0.0, t));
                (piece.radius(u) - want).abs() <= RADIUS_FIT * want.max(self.fit_floor)
            })
    }

    /// Split `[ta, tb]` of span `i` until every piece is tame and one cubic
    /// carries its radius.
    fn split_into(&self, i: usize, p: Seg3, ta: f64, tb: f64, depth: u32, out: &mut Vec<Piece>) {
        let candidates = self.candidates(i, p, ta, tb);
        if is_tame(&p) || depth == 0 {
            if let Some(piece) = candidates
                .iter()
                .find(|piece| self.radius_fits(i, piece, ta, tb))
            {
                out.push(*piece);
                return;
            }
        }
        if depth == 0 {
            // Out of splits: the smoother of the two.
            let scale = self.profile.scale;
            let [hermite, parabola] = candidates;
            out.push(
                if parabola.worst_crease(scale) < hermite.worst_crease(scale) {
                    parabola
                } else {
                    hermite
                },
            );
            return;
        }
        let (a, b) = halves(&p);
        let tm = 0.5 * (ta + tb);
        self.split_into(i, a, ta, tm, depth - 1, out);
        self.split_into(i, b, tm, tb, depth - 1, out);
    }
}

/// Distance from `x` to the segment `a -> a + e`.
pub(super) fn dist_to_chord(x: [f64; 3], a: [f64; 3], e: [f64; 3]) -> f64 {
    let q = sub(x, a);
    let ee = dot(e, e);
    let t = if ee > EPS {
        (dot(q, e) / ee).clamp(0.0, 1.0)
    } else {
        0.0
    };
    len([q[0] - e[0] * t, q[1] - e[1] * t, q[2] - e[2] * t])
}

/// Distance between the segments `a -> a + d` and `b -> b + e`.
fn segment_gap(a: [f64; 3], d: [f64; 3], b: [f64; 3], e: [f64; 3]) -> f64 {
    let r = sub(a, b);
    let (dd, ee, f) = (dot(d, d), dot(e, e), dot(e, r));
    let (s, t) = if dd <= EPS && ee <= EPS {
        (0.0, 0.0)
    } else if dd <= EPS {
        (0.0, (f / ee).clamp(0.0, 1.0))
    } else {
        let c = dot(d, r);
        if ee <= EPS {
            ((-c / dd).clamp(0.0, 1.0), 0.0)
        } else {
            let b2 = dot(d, e);
            let den = dd * ee - b2 * b2;
            let s = if den > EPS {
                ((b2 * f - c * ee) / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = (b2 * s + f) / ee;
            if t < 0.0 {
                ((-c / dd).clamp(0.0, 1.0), 0.0)
            } else if t > 1.0 {
                (((b2 - c) / dd).clamp(0.0, 1.0), 1.0)
            } else {
                (s, t)
            }
        }
    };
    len([
        r[0] + d[0] * s - e[0] * t,
        r[1] + d[1] * s - e[1] * t,
        r[2] + d[2] * s - e[2] * t,
    ])
}

/// Mark the pieces where the tube can overlap ITSELF with blend nodes.
/// Returns how far the blend may then lift the surface off the plain tube, as
/// a share of the radius — `None` when no piece was marked.
///
/// A union of spheres creases where two separate stretches of the path are
/// both the nearest: on the inside of a bend tighter than the tube is thick,
/// and where the tube is folded back against itself. There the kernel takes a
/// smooth union across the tube's own length — a sum over nodes spaced along
/// the marked pieces — and the crease becomes a fillet. It costs a sample
/// several times the plain walk, so only the pieces that can need it carry
/// nodes: one that bends to [`BLEND_BEND`], one another stretch comes close
/// to, and the neighbour on either side of those (the sum reaches a little
/// way along the path).
///
/// The lift is at most one blend reach ([`SELF_BLEND`]), and that much only
/// where stretches lie against each other. A tube marked for its bends alone
/// fills on the INSIDE of them, which no box face sees; its outside lifts
/// with how far past folding the bend is ([`BLEND_LIFT_MIN`] of a reach at
/// the mark, all of it by `curvature * radius` about 1.3).
fn mark_blend(pieces: &mut [Piece], scale: f64, is_cyclic: bool) -> Option<f64> {
    struct Bound {
        a: [f64; 3],
        e: [f64; 3],
        mid: [f64; 3],
        /// Radius of a sphere about `mid` holding the piece's centre line.
        half: f64,
        dev: f64,
        chord: f64,
        rmax: f64,
        rmin: f64,
    }
    let n = pieces.len();
    if scale <= EPS || n == 0 {
        return None;
    }
    let bounds: Vec<Bound> = pieces
        .iter()
        .map(|pc| {
            let p = &pc.p;
            let e = sub(p[3], p[0]);
            let dev = dist_to_chord(p[1], p[0], e).max(dist_to_chord(p[2], p[0], e));
            let chord = len(e);
            let r = &pc.r;
            Bound {
                a: p[0],
                e,
                mid: lerp(p[0], p[3], 0.5),
                half: 0.5 * chord + dev,
                dev,
                chord,
                rmax: scale * r[0].max(r[1]).max(r[2]).max(r[3]).max(0.0),
                rmin: scale * r[0].min(r[1]).min(r[2]).min(r[3]).max(0.0),
            }
        })
        .collect();

    let bend: Vec<f64> = pieces
        .iter()
        .map(|pc| {
            [0.0, 0.25, 0.5, 0.75, 1.0]
                .iter()
                .map(|&u| pc.bend(u, scale))
                .fold(0.0f64, f64::max)
        })
        .collect();
    let worst_bend = bend.iter().fold(0.0f64, |a, &b| a.max(b));
    let mut need: Vec<bool> = bend.iter().map(|&b| b >= BLEND_BEND).collect();
    let mut lies_against = false;
    // How many bent pieces come before each piece.
    let mut bent_before = Vec::with_capacity(n + 1);
    let mut bent = 0usize;
    for &flag in &need {
        bent_before.push(bent);
        bent += usize::from(flag);
    }
    bent_before.push(bent);

    // Path length before each piece (chords: a tame piece's is its arc to a
    // few percent).
    let mut before = Vec::with_capacity(n + 1);
    let mut total = 0.0;
    for b in &bounds {
        before.push(total);
        total += b.chord;
    }
    before.push(total);
    for i in 0..n {
        for j in i + 2..n {
            if need[i] && need[j] {
                continue;
            }
            let (bi, bj) = (&bounds[i], &bounds[j]);
            let reach = bi.rmax + bj.rmax + BLEND_NEAR * SELF_BLEND * bi.rmax.max(bj.rmax);
            if len(sub(bi.mid, bj.mid)) - bi.half - bj.half > reach {
                continue;
            }
            let gap = (segment_gap(bi.a, bi.e, bj.a, bj.e) - bi.dev - bj.dev).max(0.0);
            let mut along = before[j] - before[i + 1];
            if is_cyclic {
                along = along.min(total - (before[j + 1] - before[i]));
            }
            // A bend between them (or, on a loop, the other way round).
            let mut folds = bent_before[j + 1] > bent_before[i];
            if is_cyclic {
                folds = folds || bent - (bent_before[j] - bent_before[i + 1]) > 0;
            }
            if gap <= reach && (folds || gap <= BLEND_FOLD * along) {
                need[i] = true;
                need[j] = true;
                lies_against |= !folds;
            }
        }
    }

    let marked = need.clone();
    for i in 0..n {
        if !marked[i] {
            continue;
        }
        if i > 0 {
            need[i - 1] = true;
        } else if is_cyclic {
            need[n - 1] = true;
        }
        if i + 1 < n {
            need[i + 1] = true;
        } else if is_cyclic {
            need[0] = true;
        }
    }

    let mut any = false;
    for pc in pieces.iter_mut() {
        pc.nodes = 0;
    }
    for i in 0..n {
        if !need[i] {
            continue;
        }
        let b = &bounds[i];
        // A piece that tapers to nothing is spaced by a quarter of its fat
        // end: the kernel drops the nodes too thin to blend.
        let thin = b.rmin.max(0.25 * b.rmax);
        if thin <= EPS {
            continue;
        }
        let count = (b.chord / (BLEND_NODE_STEP * thin)).ceil();
        pieces[i].nodes = (count as u32).clamp(1, BLEND_NODES_MAX);
        any = true;
    }
    let lift = if lies_against {
        1.0
    } else {
        ((worst_bend - BLEND_BEND) * BLEND_LIFT_RATE).clamp(BLEND_LIFT_MIN, 1.0)
    };
    any.then_some(SELF_BLEND * lift)
}

/// Build the tube rows from 3D cubic-Bézier `segments` and per-segment
/// endpoint radii `seg_radii` (`[r_start, r_end]`, relative to `radius`, the
/// prim's tube radius). `center` is the prim `bbox_center`; `max_slots` the
/// remaining curve-row budget — the split depth drops first, then whole
/// segments, until the rows fit. `None` when nothing survives.
#[must_use]
pub fn tube_buffer(
    segments: &[Seg3],
    seg_radii: &[[f64; 2]],
    is_cyclic: bool,
    center: [f64; 3],
    radius: f64,
    max_slots: usize,
) -> Option<Vec<[f32; 4]>> {
    let path = Path::new(segments, seg_radii, is_cyclic, radius)?;
    let n_in = path.spans.len();

    // Split to pieces within the row budget: shallower splits first, then
    // fewer segments.
    let rows_for = |n: usize| 1 + TUBE_GROUP_ROWS * n.div_ceil(group_size(n)) + TUBE_PIECE_ROWS * n;
    let mut pieces: Vec<Piece> = Vec::new();
    let mut keep = n_in;
    let mut depth = MAX_SPLIT_DEPTH;
    loop {
        pieces.clear();
        for (i, span) in path.spans[..keep].iter().enumerate() {
            path.split_into(i, span.p, 0.0, 1.0, depth, &mut pieces);
        }
        if rows_for(pieces.len()) <= max_slots {
            break;
        }
        if depth > 0 {
            depth -= 1;
        } else {
            keep -= 1;
            if keep == 0 {
                return None;
            }
        }
    }
    let blend = mark_blend(&mut pieces, path.profile.scale, path.profile.is_cyclic);
    let n = pieces.len();
    let gsz = group_size(n);
    let n_groups = n.div_ceil(gsz);

    let rmax_all = pieces.iter().flat_map(|pc| pc.r).fold(0.0f64, f64::max);
    let mut rows: Vec<[f32; 4]> = Vec::with_capacity(rows_for(n));
    rows.push([n as f32, n_groups as f32, gsz as f32, rmax_all as f32]);

    // Group boxes: the bounds of the group's control points (the curve lies
    // inside its control hull), widened a hair for the f32 store.
    for group in pieces.chunks(gsz) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for pc in group {
            for q in &pc.p {
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k] - center[k]);
                    hi[k] = hi[k].max(q[k] - center[k]);
                }
            }
        }
        let slack = |v: f64| 1e-6 + 1e-6 * v.abs();
        rows.push([
            (lo[0] - slack(lo[0])) as f32,
            (lo[1] - slack(lo[1])) as f32,
            (lo[2] - slack(lo[2])) as f32,
            0.0,
        ]);
        rows.push([
            (hi[0] + slack(hi[0])) as f32,
            (hi[1] + slack(hi[1])) as f32,
            (hi[2] + slack(hi[2])) as f32,
            0.0,
        ]);
    }
    if let Some(lift) = blend {
        // A path cut short by the row budget has ends again.
        let looped = path.profile.is_cyclic && keep == n_in;
        rows[1][3] = if looped { -SELF_BLEND } else { SELF_BLEND } as f32;
        rows[2][3] = lift as f32;
    }

    for pc in &pieces {
        let p = &pc.p;
        let e = sub(p[3], p[0]);
        let c1 = [
            3.0 * (p[1][0] - p[0][0]),
            3.0 * (p[1][1] - p[0][1]),
            3.0 * (p[1][2] - p[0][2]),
        ];
        let c2 = [
            3.0 * (p[2][0] - 2.0 * p[1][0] + p[0][0]),
            3.0 * (p[2][1] - 2.0 * p[1][1] + p[0][1]),
            3.0 * (p[2][2] - 2.0 * p[1][2] + p[0][2]),
        ];
        // The curve stays inside its control hull and distance-to-a-segment is
        // convex, so the two inner control points bound the stray.
        let dev = dist_to_chord(p[1], p[0], e).max(dist_to_chord(p[2], p[0], e));
        let dev = dev * (1.0 + 1e-5) + 1e-6;
        let r = &pc.r;
        // Bernstein coefficients bound the radius from both sides.
        let rmax = r[0].max(r[1]).max(r[2]).max(r[3]) * (1.0 + 1e-6);
        let rmin = (r[0].min(r[1]).min(r[2]).min(r[3]) * (1.0 - 1e-6)).max(0.0);
        let (r1, r2, r3) = (
            3.0 * (r[1] - r[0]),
            3.0 * (r[2] - 2.0 * r[1] + r[0]),
            r[3] - 3.0 * r[2] + 3.0 * r[1] - r[0],
        );
        let varies = if r1 != 0.0 || r2 != 0.0 || r3 != 0.0 {
            1.0
        } else {
            0.0
        };
        let mark = varies + 2.0 * pc.nodes as f32;
        rows.push([
            (p[0][0] - center[0]) as f32,
            (p[0][1] - center[1]) as f32,
            (p[0][2] - center[2]) as f32,
            dev as f32,
        ]);
        rows.push([e[0] as f32, e[1] as f32, e[2] as f32, rmax as f32]);
        rows.push([c1[0] as f32, c1[1] as f32, c1[2] as f32, r[0] as f32]);
        rows.push([c2[0] as f32, c2[1] as f32, c2[2] as f32, r1 as f32]);
        rows.push([r2 as f32, r3 as f32, mark, rmin as f32]);
    }
    Some(rows)
}

/// The radius the tube is BUILT with — relative to `radius`, like the point
/// radii — at `per_segment + 1` even steps of every segment's own parameter
/// (`t = k / per_segment`). What a display mesh needs to follow the field
/// where the builder fills a neck or rounds an end. One row per segment.
#[must_use]
pub fn tube_radius_profile(
    segments: &[Seg3],
    seg_radii: &[[f64; 2]],
    is_cyclic: bool,
    radius: f64,
    per_segment: usize,
) -> Vec<Vec<f64>> {
    let Some(path) = Path::new(segments, seg_radii, is_cyclic, radius) else {
        return Vec::new();
    };
    let steps = per_segment.max(1);
    path.spans
        .iter()
        .enumerate()
        .map(|(i, span)| {
            (0..=steps)
                .map(|k| {
                    // By the CALLER's parameter: a POLY edge is re-spaced
                    // here, and its own parameter eases in and out.
                    let t = k as f64 / steps as f64;
                    let local = arc_between(&segments[i], 0.0, t).min(span.length);
                    path.profile.radius(&path.spans, i, local).0
                })
                .collect()
        })
        .collect()
}

/// How far the tube's OUTER surface may stand off the plain union of
/// spheres, as a share of the local radius: up to [`SELF_BLEND`] where the
/// builder marks the tube as overlapping itself (the kernel then joins it to
/// itself with a fillet — see [`mark_blend`] for how much of that reaches
/// the outside), 0 where it does not. What a bounding box round the tube
/// must allow for.
#[must_use]
pub fn tube_self_blend(
    segments: &[Seg3],
    seg_radii: &[[f64; 2]],
    is_cyclic: bool,
    radius: f64,
) -> f64 {
    // The rows themselves: the mark is decided on the built pieces.
    tube_buffer(segments, seg_radii, is_cyclic, [0.0; 3], radius, usize::MAX)
        .map_or(0.0, |rows| f64::from(rows[2][3]))
}

/// A packed tube's size as `(path length, mean radius)` — the radius RELATIVE
/// (the prim's `tube_radius` multiplies it) and weighted by length. Lengths
/// are chords: a tame piece's chord is within a few percent of its arc, which
/// is all a sizing decision needs. `row(i)` reads row `i` of the tube's own
/// `n_rows`; `None` for an empty or malformed buffer.
#[must_use]
pub fn tube_extent(n_rows: usize, row: impl Fn(usize) -> [f32; 4]) -> Option<(f32, f32)> {
    if n_rows < 1 + TUBE_GROUP_ROWS + TUBE_PIECE_ROWS {
        return None;
    }
    let header = row(0);
    let (n_pieces, n_groups) = (header[0] as usize, header[1] as usize);
    let base = 1 + TUBE_GROUP_ROWS * n_groups;
    if n_pieces == 0 || n_rows < base + TUBE_PIECE_ROWS * n_pieces {
        return None;
    }
    let (mut length, mut weighted) = (0.0f32, 0.0f32);
    for i in 0..n_pieces {
        let b = base + TUBE_PIECE_ROWS * i;
        let e = row(b + 1);
        let chord = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        let (r0, r1, tail) = (row(b + 2)[3], row(b + 3)[3], row(b + 4));
        let r_end = r0 + r1 + tail[0] + tail[1];
        length += chord;
        weighted += chord * 0.5 * (r0.max(0.0) + r_end.max(0.0));
    }
    (length > 0.0 && length.is_finite() && weighted.is_finite())
        .then(|| (length, weighted / length))
}
