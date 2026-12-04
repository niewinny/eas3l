//! Outlines for the CURVE outline builder's tests and bench
//! (`eas3l_compile::curve::outline_buffer`), and what both read off its rows.
//!
//! `fixtures/outlines.json` holds closed loops of 2D cubic Béziers, frozen:
//! the Outline shape's path rule (`engine/outline_path.py`) on the point
//! sets its probes and tests use — `arch` (the shape as added), `plate` (a
//! tab on a plate with rounded corners), `star` / `star_sharp`, `kidney`,
//! `ell`, `mix` — three hand-made Bézier loops as the old Curve shape sent
//! them: `d` and `blob` (curves running into corners) and `circle` — and the
//! ear of the reference scene (tests/blend/metal_moon_child.blend, object
//! `oor`): `ear`, the path through the 23 SMOOTH points it migrates to, and
//! `ear_curve`, the old Curve's five segments those points were fitted to.
//!
//! `fixtures/profiles.json` holds PROFILES for the revolve
//! (`eas3l_compile::curve::revolve_buffer`; x the distance from the axis, y the
//! height), frozen: the Lathe shape's path rule (`engine/lathe_path.py`) on
//! the point sets its probes use — `stock` (the shape as added), `steps_sharp`
//! / `steps_filleted` (a stepped post, its corners sharp and rounded), `ring`
//! (a closed profile off the axis), `cone`, `dome`, `can`, `bowl`, `vase`
//! (open, from the axis and back to it) and `cup` (open, both ends off the
//! axis). Each is the path's OWN segments: an open one is not closed.

#![allow(dead_code)]

use std::collections::BTreeMap;

pub type Pt = [f64; 2];
pub type Seg = [Pt; 4];

const FIX: &str = include_str!("../fixtures/outlines.json");

/// The fixture outlines by name, in name order.
pub fn outlines() -> BTreeMap<String, Vec<Seg>> {
    serde_json::from_str(FIX).expect("outlines.json")
}

/// A revolve profile: its own segments, and whether they are a loop.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Profile {
    pub cyclic: bool,
    pub segments: Vec<Seg>,
}

/// The fixture profiles by name, in name order.
pub fn profiles() -> BTreeMap<String, Profile> {
    serde_json::from_str(include_str!("../fixtures/profiles.json")).expect("profiles.json")
}

pub fn profile(name: &str) -> Profile {
    profiles()
        .remove(name)
        .unwrap_or_else(|| panic!("no profile {name}"))
}

pub fn outline(name: &str) -> Vec<Seg> {
    outlines()
        .remove(name)
        .unwrap_or_else(|| panic!("no outline {name}"))
}

/// `segs` travelled the other way round.
pub fn reversed(segs: &[Seg]) -> Vec<Seg> {
    segs.iter()
        .rev()
        .map(|s| [s[3], s[2], s[1], s[0]])
        .collect()
}

/// `segs` scaled about the origin and moved.
pub fn placed(segs: &[Seg], scale: f64, by: Pt) -> Vec<Seg> {
    segs.iter()
        .map(|s| s.map(|p| [p[0] * scale + by[0], p[1] * scale + by[1]]))
        .collect()
}

/// A closed loop of straight cubics through `corners`.
pub fn polygon(corners: &[Pt]) -> Vec<Seg> {
    (0..corners.len())
        .map(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
            let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            [a, at(1.0 / 3.0), at(2.0 / 3.0), b]
        })
        .collect()
}

/// The smooth closed loop through `points` (Catmull-Rom handles).
pub fn smooth_loop(points: &[Pt]) -> Vec<Seg> {
    let n = points.len();
    (0..n)
        .map(|i| {
            let (p0, p1, p2, p3) = (
                points[(i + n - 1) % n],
                points[i],
                points[(i + 1) % n],
                points[(i + 2) % n],
            );
            [
                p1,
                [p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0],
                [p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0],
                p2,
            ]
        })
        .collect()
}

pub fn eval(seg: &Seg, t: f64) -> Pt {
    let u = 1.0 - t;
    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        a * seg[0][0] + b * seg[1][0] + c * seg[2][0] + d * seg[3][0],
        a * seg[0][1] + b * seg[1][1] + c * seg[2][1] + d * seg[3][1],
    ]
}

/// The outline sampled `per_seg` times a segment, in path order.
pub fn sampled(segs: &[Seg], per_seg: usize) -> Vec<Pt> {
    segs.iter()
        .flat_map(|s| (0..per_seg).map(move |k| eval(s, k as f64 / per_seg as f64)))
        .collect()
}

/// `(lo, hi)` of the outline itself (the curve, not its control points).
pub fn bbox(segs: &[Seg]) -> (Pt, Pt) {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in sampled(segs, 64) {
        for a in 0..2 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

pub fn diagonal(segs: &[Seg]) -> f64 {
    let (lo, hi) = bbox(segs);
    (hi[0] - lo[0]).hypot(hi[1] - lo[1])
}

pub fn dist(a: Pt, b: Pt) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn unit(a: Pt) -> Option<Pt> {
    let l = a[0].hypot(a[1]);
    (l > 0.0).then(|| [a[0] / l, a[1] / l])
}

/// The signed angle from `a` to `b`.
pub fn angle(a: Pt, b: Pt) -> f64 {
    (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1])
}

/// Unit direction a segment leaves (`at_end` false) or arrives along.
pub fn end_tangent(seg: &Seg, at_end: bool) -> Option<Pt> {
    let order: [(usize, usize); 3] = if at_end {
        [(2, 3), (1, 3), (0, 3)]
    } else {
        [(0, 1), (0, 2), (0, 3)]
    };
    order
        .iter()
        .map(|&(a, b)| [seg[b][0] - seg[a][0], seg[b][1] - seg[a][1]])
        .find(|d| d[0].hypot(d[1]) > 1e-12)
        .and_then(unit)
}

/// The points where the path's tangent breaks by more than `least`, with the
/// signed angle it turns by there (positive = to the left of travel).
pub fn corners(segs: &[Seg], least: f64) -> Vec<(Pt, f64)> {
    let n = segs.len();
    (0..n)
        .filter_map(|i| {
            let arrive = end_tangent(&segs[i], true)?;
            let leave = end_tangent(&segs[(i + 1) % n], false)?;
            let turn = angle(arrive, leave);
            (turn.abs() > least).then_some((segs[i][3], turn))
        })
        .collect()
}

/// Even-odd point-in-polygon.
pub fn inside(p: Pt, poly: &[Pt]) -> bool {
    let mut hit = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        {
            hit = !hit;
        }
        j = i;
    }
    hit
}

/// Distance from `p` to the closed polyline `poly`.
pub fn polyline_distance(p: Pt, poly: &[Pt]) -> f64 {
    let mut best = f64::INFINITY;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[j], poly[i]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l2 = d[0] * d[0] + d[1] * d[1];
        let t = if l2 > 0.0 {
            (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        best = best.min(dist(p, [a[0] + t * d[0], a[1] + t * d[1]]));
        j = i;
    }
    best
}

pub fn widen(rows: &[[f32; 4]]) -> Vec<[f64; 4]> {
    rows.iter()
        .map(|r| [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64])
        .collect()
}

/// One vertex of the packed rows.
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub tprev: Pt,
    pub tnext: Pt,
    pub o: Pt,
    pub r: f64,
    /// +1 an arc turning left, -1 right.
    pub side: f64,
    pub cos_half: f64,
    /// 0 a sharp vertex, 1 an arc.
    pub kind: u32,
}

pub fn vertices(rows: &[[f32; 4]]) -> Vec<Vertex> {
    let n = rows[0][0] as usize;
    assert_eq!(rows.len(), 1 + 3 * n, "rows are a header and 3 per vertex");
    (0..n)
        .map(|i| {
            let (a, b, c) = (rows[1 + 3 * i], rows[2 + 3 * i], rows[3 + 3 * i]);
            Vertex {
                tprev: [a[0] as f64, a[1] as f64],
                tnext: [a[2] as f64, a[3] as f64],
                o: [b[0] as f64, b[1] as f64],
                r: b[2] as f64,
                side: b[3] as f64,
                cos_half: c[2] as f64,
                kind: c[3] as u32,
            }
        })
        .collect()
}

/// One stretch of the packed outline, in travel order: an arc or a straight
/// face, with the directions it starts and ends along.
#[derive(Clone, Copy, Debug)]
pub struct Stretch {
    pub from: Pt,
    pub to: Pt,
    pub leave: Pt,
    pub arrive: Pt,
    pub is_arc: bool,
}

/// The packed outline as stretches: every arc, and every face longer than
/// `floor`.
pub fn stretches(rows: &[[f32; 4]], floor: f64) -> Vec<Stretch> {
    let verts = vertices(rows);
    let n = verts.len();
    let mut out = Vec::new();
    for (i, v) in verts.iter().enumerate() {
        if v.kind == 1 {
            let along = |p: Pt| {
                let spoke = unit([p[0] - v.o[0], p[1] - v.o[1]]).unwrap();
                [-spoke[1] * v.side, spoke[0] * v.side]
            };
            out.push(Stretch {
                from: v.tprev,
                to: v.tnext,
                leave: along(v.tprev),
                arrive: along(v.tnext),
                is_arc: true,
            });
        }
        let next = verts[(i + 1) % n].tprev;
        if dist(v.tnext, next) > floor {
            let dir = unit([next[0] - v.tnext[0], next[1] - v.tnext[1]]).unwrap();
            out.push(Stretch {
                from: v.tnext,
                to: next,
                leave: dir,
                arrive: dir,
                is_arc: false,
            });
        }
    }
    out
}

/// Deterministic uniform numbers in `[0, 1)`.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}
