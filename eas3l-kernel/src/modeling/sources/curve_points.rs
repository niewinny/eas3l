//! Curve-to-editable-point conversion, independent of Blender datablocks.
use super::math::*;
use super::*;
use serde::Serialize;
pub type PointRow = (Vec3, f64, u8, Vec3, Vec3);
pub fn is_straight(s: &Segment3) -> bool {
    let chord = sub(s[3], s[0]);
    let span = dot(chord, chord);
    let slack = 2.0f64.powi(-21) * s.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    for h in [s[1], s[2]] {
        let rel = sub(h, s[0]);
        if span <= slack * slack {
            if length(rel) > slack {
                return false;
            }
            continue;
        }
        let along = dot(rel, chord) / span;
        let off = (dot(rel, rel) - along * along * span).max(0.0).sqrt();
        let reach = slack / span.sqrt();
        if off > 1e-6 * span.sqrt() + slack || along < -reach || along > 1.0 + reach {
            return false;
        }
    }
    true
}
pub fn is_edge(s: &Segment3) -> bool {
    if !is_straight(s) {
        return false;
    }
    let chord = length(sub(s[3], s[0]));
    let tight = 1e-9 * chord.max(1e-12);
    if length(sub(s[1], s[0])) <= tight && length(sub(s[2], s[3])) <= tight {
        return true;
    }
    let slack =
        1e-6 * chord + 2.0f64.powi(-21) * s.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    let third = std::array::from_fn(|i| s[0][i] + (s[3][i] - s[0][i]) / 3.0);
    let two = std::array::from_fn(|i| s[0][i] + 2.0 * (s[3][i] - s[0][i]) / 3.0);
    length(sub(s[1], third)) <= slack && length(sub(s[2], two)) <= slack
}
pub fn curve_size(s: &[Segment3]) -> f64 {
    let Some(first) = s.first() else { return 0.0 };
    let mut lo = first[0];
    let mut hi = lo;
    for seg in s {
        for k in 0..5 {
            let p = bezier(seg, 0.25 * k as f64);
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
    }
    length(sub(hi, lo))
}
pub fn joints(s: &[Segment3], r: Option<&[[f64; 2]]>, cyclic: bool) -> Result<Vec<PointRow>> {
    if r.is_some_and(|r| r.len() != s.len()) {
        return Err(invalid("curve radii must match complete segment count"));
    }
    let n = s.len();
    if n == 0 {
        return Ok(vec![]);
    }
    let straight = s.iter().map(is_edge).collect::<Vec<_>>();
    Ok((0..n + usize::from(!cyclic))
        .map(|k| {
            let leaving = (k < n).then_some(k);
            let arriving = if k > 0 || cyclic {
                Some((k + n - 1) % n)
            } else {
                None
            };
            let co = leaving.map_or_else(|| s[arriving.expect("end")][3], |i| s[i][0]);
            let radius = r.map_or(1.0, |r| {
                leaving.map_or_else(|| r[arriving.expect("end")][1], |i| r[i][0])
            });
            if [arriving, leaving]
                .into_iter()
                .flatten()
                .all(|i| straight[i])
            {
                (co, radius, CORNER, [0.0; 3], [0.0; 3])
            } else {
                (
                    co,
                    radius,
                    FREE,
                    arriving.map_or([0.0; 3], |i| sub(s[i][2], co)),
                    leaving.map_or([0.0; 3], |i| sub(s[i][1], co)),
                )
            }
        })
        .collect())
}
pub fn halved(
    s: &[Segment3],
    r: Option<&[[f64; 2]]>,
    cyclic: bool,
) -> Result<(Vec<Segment3>, Option<Vec<[f64; 2]>>)> {
    if s.len() > 32768 || r.is_some_and(|r| r.len() != s.len()) {
        return Err(capacity(
            "complete curve split metadata or segment capacity exceeded",
        ));
    }
    let tangents = r.map(|r| radius_tangents(r, cyclic));
    let mut out = vec![];
    let mut rs = r.map(|_| vec![]);
    for (i, seg) in s.iter().enumerate() {
        let (a, b) = split_segment(seg, 0.5);
        out.extend([a, b]);
        if let (Some(r), Some(t), Some(out)) = (r, &tangents, &mut rs) {
            let middle = hermite_radius(r[i][0], r[i][1], t[i][0], t[i][1], 0.5);
            out.extend([[r[i][0], middle], [middle, r[i][1]]])
        }
    }
    Ok((out, rs))
}
pub fn onto_axis(points: Vec<PointRow>) -> (Vec<PointRow>, bool) {
    let mut crossed = false;
    let rows = points
        .into_iter()
        .map(|(mut p, r, k, mut a, mut b)| {
            let shift = -p[0];
            if shift > 1e-6 {
                crossed = true;
                p[0] = 0.0;
                if k == FREE {
                    a[0] -= shift;
                    b[0] -= shift
                }
            } else if shift > 0.0 {
                p[0] = 0.0
            }
            (p, r, k, a, b)
        })
        .collect();
    (rows, crossed)
}
pub fn dynamic_segments(s: Vec<[Vec<f64>; 4]>) -> Result<(Vec<Segment3>, usize)> {
    let n = s.first().map_or(3, |s| s[0].len());
    if !(2..=3).contains(&n) || s.iter().flatten().any(|p| p.len() != n) {
        return Err(invalid("curve coordinates must share dimension2 or3"));
    }
    if s.len() > 65536 {
        return Err(capacity("curve source segment capacity exceeded"));
    }
    finite(s.iter().flatten().flatten().copied())?;
    Ok((
        s.into_iter()
            .map(|s| s.map(|p| std::array::from_fn(|i| p.get(i).copied().unwrap_or(0.0))))
            .collect(),
        n,
    ))
}
#[derive(Clone, Debug, Serialize)]
pub struct ConvertedPoints {
    pub shape: &'static str,
    pub points: Vec<PointRow>,
    pub cyclic: bool,
    pub size: f64,
    pub crosses_axis: bool,
    pub segments: usize,
}
pub fn convert(
    shape: CurveBody,
    segs: Vec<[Vec<f64>; 4]>,
    radii: Option<Vec<[f64; 2]>>,
    cyclic: bool,
) -> Result<ConvertedPoints> {
    let (mut chain, dim) = dynamic_segments(segs)?;
    let size = curve_size(&chain);
    if let Some(r) = &radii {
        finite(r.iter().flatten().copied())?;
        if r.len() != chain.len() {
            return Err(invalid("curve radii must match complete segment count"));
        }
    }
    let (mut radii, mut looped, need, name) = match shape {
        CurveBody::Tube => (radii, cyclic && chain.len() >= 2, 2, "TUBE"),
        CurveBody::Outline => {
            if dim != 2 {
                return Err(invalid("Outline conversion requires planar2D segments"));
            }
            if !cyclic && !chain.is_empty() {
                let a = chain.last().expect("chain")[3];
                let b = chain[0][0];
                if length(sub(b, a)) > EPS {
                    let d = mul(sub(b, a), 1.0 / 3.0);
                    chain.push([a, add(a, d), add(a, mul(d, 2.0)), b])
                }
            }
            (None, true, 3, "OUTLINE")
        }
        CurveBody::Lathe => {
            if dim != 2 {
                return Err(invalid("Lathe conversion requires planar2D segments"));
            }
            let axes = chain
                .iter()
                .enumerate()
                .filter(|(_, s)| s.iter().all(|p| p[0].abs() <= 1e-6))
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            let mut closed = cyclic;
            if cyclic && axes.len() == 1 && chain.len() >= 3 {
                let i = axes[0];
                chain = chain[i + 1..].iter().chain(&chain[..i]).copied().collect();
                closed = false
            }
            for s in &mut chain {
                for p in s {
                    *p = [p[0], 0.0, p[1]]
                }
            }
            (None, closed && chain.len() >= 2, 3, "LATHE")
        }
    };
    if chain.is_empty() {
        looped = matches!(shape, CurveBody::Outline)
    }
    while !chain.is_empty()
        && size > 1e-7
        && (chain.len() + usize::from(!looped)) < need.max(if looped { 3 } else { 2 })
    {
        (chain, radii) = halved(&chain, radii.as_deref(), looped)?
    }
    let points = joints(&chain, radii.as_deref(), looped)?;
    let (points, crosses) = if shape == CurveBody::Lathe {
        onto_axis(points)
    } else {
        (points, false)
    };
    let segments = if looped {
        points.len()
    } else {
        points.len().saturating_sub(1)
    };
    Ok(ConvertedPoints {
        shape: name,
        points,
        cyclic: looped,
        size,
        crosses_axis: crosses,
        segments,
    })
}
