//! Extracted host curves: 2D control polygons and 3D rational NURBS retain
//! distinct contracts. Font shaping and dependency-graph reads are host-owned.
use super::math::*;
use super::*;
use serde::Serialize;
use std::collections::BTreeSet;
#[derive(Clone, Debug, Serialize)]
pub struct ExtractedCurve {
    pub segments_3d: Vec<Segment3>,
    pub seg_radii: Vec<[f64; 2]>,
    pub is_cyclic: bool,
}
pub fn nurbs_knots(
    n: usize,
    order: usize,
    cyclic: bool,
    endpoint: bool,
    bezier: bool,
) -> Result<Vec<f64>> {
    if !(2..=MAX_NURBS_ORDER).contains(&order) || n > MAX_PATH_POINTS {
        return Err(capacity("NURBS control/order capacity exceeded"));
    }
    let inner = if bezier { order - 1 } else { 1 };
    let head = if endpoint {
        order - usize::from(cyclic)
    } else if bezier {
        2usize.min(inner)
    } else {
        1
    };
    let tail = if cyclic {
        2 * order - 1
    } else if endpoint {
        order
    } else {
        0
    };
    let count = n + order + if cyclic { order - 1 } else { 0 };
    if tail > count {
        return Err(invalid("invalid NURBS knot dimensions"));
    }
    let mut knots = vec![0.0; count];
    let mut repeat = head;
    let mut current = 0.0;
    let offset = usize::from(endpoint && cyclic);
    if offset > 0 {
        knots[0] = current;
        current += 1.0
    }
    for value in knots.iter_mut().take(count - tail).skip(offset) {
        *value = current;
        repeat -= 1;
        if repeat == 0 {
            current += 1.0;
            repeat = inner
        }
    }
    let start = count - tail;
    for i in 0..tail {
        knots[start + i] = current + knots[i] - knots[0]
    }
    Ok(knots)
}
pub const MAX_NURBS_ORDER: usize = 64;
fn deboor(u: f64, order: usize, ctrl: &[[f64; 5]], knots: &[f64]) -> [f64; 5] {
    let p = order - 1;
    let j = knots
        .partition_point(|&v| v <= u)
        .saturating_sub(1)
        .max(p)
        .min(ctrl.len() - 1);
    let mut d = (0..order).map(|i| ctrl[j - p + i]).collect::<Vec<_>>();
    for r in 1..order {
        for i in (r..=p).rev() {
            let ki = j - p + i;
            let den = knots[ki + order - r] - knots[ki];
            let a = if den == 0.0 {
                0.0
            } else {
                (u - knots[ki]) / den
            };
            d[i] = std::array::from_fn(|ax| d[i - 1][ax] + (d[i][ax] - d[i - 1][ax]) * a)
        }
    }
    d[p]
}
pub fn sample_nurbs(s: &ExtractedSpline) -> Result<(Vec<Vec3>, Vec<f64>, bool, BTreeSet<usize>)> {
    let ExtractedSpline::Nurbs {
        points,
        radii,
        weights,
        cyclic,
        order,
        endpoint,
        bezier,
        resolution,
    } = s
    else {
        return Err(invalid("NURBS sampler requires NURBS input"));
    };
    let n = points.len();
    let order = (*order).max(2);
    if n < order {
        return Ok((vec![], vec![], false, BTreeSet::new()));
    }
    if n > MAX_PATH_POINTS || order > MAX_NURBS_ORDER {
        return Err(capacity("NURBS input capacity exceeded"));
    }
    finite(points.iter().flatten().chain(radii).chain(weights).copied())?;
    let hom = |i: usize| {
        let w = weights.get(i).copied().filter(|v| *v > 0.0).unwrap_or(1.0);
        let r = radii.get(i).copied().unwrap_or(1.0);
        [
            points[i][0] * w,
            points[i][1] * w,
            points[i][2] * w,
            r * w,
            w,
        ]
    };
    let mut ctrl = (0..n).map(hom).collect::<Vec<_>>();
    if *cyclic {
        ctrl.extend((0..order - 1).map(hom))
    }
    finite(ctrl.iter().flatten().copied())?;
    let knots = nurbs_knots(n, order, *cyclic, *endpoint, *bezier)?;
    let lo = knots[order - 1];
    let hi = knots[if *cyclic { n + order - 1 } else { n }];
    if hi <= lo {
        return Ok((vec![], vec![], false, BTreeSet::new()));
    }
    let mut edges = vec![];
    let mut corners = vec![];
    for &v in &knots {
        if v >= lo && v <= hi {
            if edges.last().is_none_or(|p| v > *p) {
                edges.push(v)
            }
            if knots.iter().filter(|&&x| x == v).count() >= order - 1 && !corners.contains(&v) {
                corners.push(v)
            }
        }
    }
    let spans = edges
        .windows(2)
        .filter(|p| p[1] > p[0])
        .map(|p| (p[0], p[1]))
        .collect::<Vec<_>>();
    let budget = if *cyclic { 240 } else { 239 };
    let mut us = vec![];
    if spans.len() > budget {
        us.extend(
            (0..budget + usize::from(!*cyclic))
                .map(|i| lo + (hi - lo) * (i as f64 / budget as f64)),
        )
    } else {
        let res = (*resolution)
            .clamp(2, 4)
            .min((budget / spans.len().max(1)).max(1));
        for (a, b) in spans {
            for i in 0..res {
                us.push(a + (b - a) * (i as f64 / res as f64))
            }
        }
        if !*cyclic {
            us.push(hi)
        }
    }
    let mut samples = vec![];
    let mut rs = vec![];
    let mut marks = BTreeSet::new();
    for u in us {
        let h = deboor(u, order, &ctrl, &knots);
        if h[4] == 0.0 {
            continue;
        }
        if corners.contains(&u) {
            marks.insert(samples.len());
        }
        samples.push([h[0] / h[4], h[1] / h[4], h[2] / h[4]]);
        rs.push(h[3] / h[4]);
    }
    finite(samples.iter().flatten().chain(&rs).copied())?;
    Ok((samples, rs, *cyclic, marks))
}
fn points(s: &ExtractedSpline) -> (&[Vec3], &[f64], bool) {
    match s {
        ExtractedSpline::Bezier {
            points,
            radii,
            cyclic,
            ..
        }
        | ExtractedSpline::Poly {
            points,
            radii,
            cyclic,
        }
        | ExtractedSpline::Nurbs {
            points,
            radii,
            cyclic,
            ..
        } => (points, radii, *cyclic),
    }
}
pub fn extract_curve(
    s: &ExtractedSpline,
    three: bool,
    xz: bool,
    plane: Option<&Matrix4>,
) -> Result<ExtractedCurve> {
    extract_curve_projected(s, three, xz, plane, None)
}
pub fn extract_curve_projected(
    s: &ExtractedSpline,
    three: bool,
    xz: bool,
    plane: Option<&Matrix4>,
    projection: Option<&[Vec3; 3]>,
) -> Result<ExtractedCurve> {
    let (p, r, cyclic) = points(s);
    if p.len() > MAX_PATH_POINTS {
        return Err(capacity("extracted curve point capacity exceeded"));
    }
    finite(p.iter().flatten().chain(r).copied())?;
    if let Some(m) = plane {
        finite(*m)?
    }
    if let Some(frame) = projection {
        finite(frame.iter().flatten().copied())?;
    }
    if plane.is_some() && projection.is_some() {
        return Err(invalid("supply one curve projection frame"));
    }
    let mut out = ExtractedCurve {
        segments_3d: vec![],
        seg_radii: vec![],
        is_cyclic: cyclic,
    };
    let minimum = if three || matches!(s, ExtractedSpline::Bezier { .. }) {
        2
    } else {
        3
    };
    if p.len() < minimum {
        return Ok(out);
    }
    let project = |p: Vec3| {
        if three {
            return p;
        }
        if let Some([o, u, v]) = projection {
            let d = std::array::from_fn::<_, 3, _>(|i| p[i] - o[i]);
            return [
                d[0] * u[0] + d[1] * u[1] + d[2] * u[2],
                d[0] * v[0] + d[1] * v[1] + d[2] * v[2],
                0.0,
            ];
        }
        if let Some(m) = plane {
            let d = [p[0] - m[12], p[1] - m[13], p[2] - m[14]];
            [
                d[0] * m[0] + d[1] * m[1] + d[2] * m[2],
                d[0] * m[4] + d[1] * m[5] + d[2] * m[6],
                0.0,
            ]
        } else {
            [p[0], if xz { p[2] } else { p[1] }, 0.0]
        }
    };
    if three && matches!(s, ExtractedSpline::Nurbs { .. }) {
        let (samples, radii, looped, corners) = sample_nurbs(s)?;
        let n = samples.len();
        if n >= 2 {
            let tangent = |i: usize, arriving: bool| {
                let (a, b, f) = if corners.contains(&i) {
                    if arriving {
                        (samples[(i + n - 1) % n], samples[i], 1.0)
                    } else {
                        (samples[i], samples[(i + 1) % n], 1.0)
                    }
                } else if looped {
                    (samples[(i + n - 1) % n], samples[(i + 1) % n], 0.5)
                } else if i == 0 {
                    (samples[0], samples[1], 1.0)
                } else if i == n - 1 {
                    (samples[n - 2], samples[n - 1], 1.0)
                } else {
                    (samples[i - 1], samples[i + 1], 0.5)
                };
                mul(sub(b, a), f)
            };
            for i in 0..if looped { n } else { n - 1 } {
                let j = (i + 1) % n;
                let a = samples[i];
                let b = samples[j];
                out.segments_3d.push([
                    a,
                    add(a, mul(tangent(i, false), 1.0 / 3.0)),
                    sub(b, mul(tangent(j, true), 1.0 / 3.0)),
                    b,
                ]);
                out.seg_radii.push([radii[i], radii[j]])
            }
            out.is_cyclic = looped;
            finite(out.segments_3d.iter().flatten().flatten().copied())?;
            return Ok(out);
        }
    }
    for i in 0..if cyclic { p.len() } else { p.len() - 1 } {
        let j = (i + 1) % p.len();
        let a = project(p[i]);
        let b = project(p[j]);
        let seg = match s {
            ExtractedSpline::Bezier {
                handles_in,
                handles_out,
                ..
            } => {
                let a_handle = handles_out.get(i).copied().unwrap_or(p[i]);
                let b_handle = handles_in.get(j).copied().unwrap_or(p[j]);
                [a, project(a_handle), project(b_handle), b]
            }
            _ => [a, a, b, b],
        };
        out.segments_3d.push(seg);
        out.seg_radii.push([
            r.get(i).copied().unwrap_or(1.0),
            r.get(j).copied().unwrap_or(1.0),
        ])
    }
    finite(out.segments_3d.iter().flatten().flatten().copied())?;
    Ok(out)
}
