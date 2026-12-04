use super::*;
use eas3l_compile::curve::{rail_section_joints, rail_section_outline, RailSection};
use serde::Serialize;
#[derive(Clone, Debug, Serialize)]
pub struct PlainSection {
    pub line: Vec<Vec2>,
    pub sides: u32,
    pub inner: f64,
    pub mirror: bool,
    pub joints: Vec<u8>,
    /// A point's scale moves the width alone (`RailSection::keep_height`).
    pub keep_height: bool,
}
impl PlainSection {
    pub fn native(&self, round: f64, profile: u32, smooth: f64) -> RailSection<'_> {
        RailSection {
            keep_height: self.keep_height,
            line: &self.line,
            sides: self.sides,
            inner: self.inner,
            mirror: self.mirror,
            round,
            profile,
            smooth,
            joints: &self.joints,
        }
    }
}
pub fn rectangle_outline(aspect: f64) -> Vec<Vec2> {
    let a = aspect.clamp(0.01, 100.0).atan();
    let (x, y) = (a.cos(), a.sin());
    vec![[x, y], [-x, y], [-x, -y], [x, -y]]
}
pub fn rectangle_size(radius: f64, aspect: f64) -> Vec2 {
    let p = rectangle_outline(aspect)[0];
    [2.0 * radius.max(0.0) * p[0], 2.0 * radius.max(0.0) * p[1]]
}
pub fn rectangle_of_size(width: f64, height: f64, keep: &str) -> Vec2 {
    let mut w = width.max(1e-9);
    let mut h = height.max(1e-9);
    let a = (h / w).clamp(0.01, 100.0);
    if keep == "height" {
        w = h / a
    } else {
        h = w * a
    }
    [0.5 * w.hypot(h), a]
}
pub fn cross_outline(span: f64, width: f64) -> Vec<Vec2> {
    let e = (span * 0.5).max(0.001);
    let a = (width * 0.5).min(e).max(0.0001);
    if (a - e).abs() <= 1e-9 {
        return vec![[-e, -e], [e, -e], [e, e], [-e, e]];
    }
    vec![
        [-a, -e],
        [a, -e],
        [a, -a],
        [e, -a],
        [e, a],
        [a, a],
        [a, e],
        [-a, e],
        [-a, a],
        [-e, a],
        [-e, -a],
        [-a, -a],
    ]
}
pub fn points_section(points: &[Vec2]) -> Option<(Vec<Vec2>, f64)> {
    if points.len() < 3 {
        return None;
    }
    let radius = points.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
    if radius <= 1e-9 {
        return None;
    }
    Some((
        points
            .iter()
            .map(|p| [p[0] / radius, p[1] / radius])
            .collect(),
        radius.max(0.001),
    ))
}
pub fn line_joints(line: &[Vec2], widget: &[[f64; 4]]) -> Result<Vec<u8>> {
    finite(
        line.iter()
            .flatten()
            .chain(widget.iter().flatten())
            .copied(),
    )?;
    if line.len() > 65536 || widget.len() > 65536 {
        return Err(capacity("section widget capacity exceeded"));
    }
    if line.is_empty() || widget.is_empty() {
        return Ok(vec![]);
    }
    Ok(line
        .iter()
        .map(|p| {
            if widget.iter().any(|r| {
                (r[2] == 1.0 || r[2] == 2.0 || r[3] == 1.0 || r[3] == 2.0)
                    && (p[0] - r[0]).abs() <= 1e-6
                    && (p[1] - r[1]).abs() <= 1e-6
            }) {
                0
            } else {
                1
            }
        })
        .collect())
}
pub fn rail_joints(joints: &[u8], smooth_arcs: bool) -> Result<Vec<u8>> {
    if joints.len() > 65536 || joints.iter().any(|v| *v > 2) {
        return Err(invalid("invalid section joints"));
    }
    let mut out = joints
        .iter()
        .map(|v| {
            if *v == 2 || (smooth_arcs && *v == 1) {
                *v
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    if out.iter().all(|v| *v == 0) {
        out.clear();
    }
    Ok(out)
}
pub fn plain_section(s: &SectionSpec) -> Result<PlainSection> {
    finite(s.line.iter().chain(&s.points).flatten().copied())?;
    finite(s.widget.iter().flatten().copied())?;
    finite([s.inner, s.aspect])?;
    if s.line.len() > 4096 || s.points.len() > 4096 || s.sides > 4096 {
        return Err(capacity("section source capacity exceeded"));
    }
    if s.kind == SectionKind::Raw {
        if s.sides == 0
            || (!s.joints.is_empty() && s.joints.len() != s.line.len())
            || s.joints.iter().any(|v| *v > 2)
        {
            return Err(invalid("invalid resolved section descriptor"));
        }
        return Ok(PlainSection {
            line: s.line.clone(),
            sides: s.sides,
            inner: s.inner,
            mirror: s.mirror,
            joints: s.joints.clone(),
            keep_height: s.keep_height,
        });
    }
    let mut mirror = if s.kind == SectionKind::Custom {
        s.mirror
    } else {
        s.kind != SectionKind::Ratchet
    };
    let mut sides = s.sides.max(if mirror { 1 } else { 2 });
    let mut inner = s.inner.clamp(0.0, 1.0);
    let mut joints = vec![];
    let line = match s.kind {
        SectionKind::Cross => {
            sides = 1;
            inner = 0.0;
            mirror = false;
            cross_outline(2.0, 2.0 * s.inner.clamp(0.001, 1.0))
        }
        SectionKind::Rectangle => {
            sides = 1;
            inner = 0.0;
            mirror = false;
            rectangle_outline(s.aspect)
        }
        SectionKind::Points => {
            if let Some((p, _)) = points_section(&s.points) {
                sides = 1;
                inner = 0.0;
                mirror = false;
                p
            } else {
                mirror = true;
                vec![]
            }
        }
        SectionKind::Polygon => {
            sides = sides.max(3);
            inner = (std::f64::consts::PI / f64::from(sides)).cos();
            mirror = true;
            vec![]
        }
        SectionKind::Gear => {
            mirror = true;
            joints = vec![2, 0, 0, 2];
            vec![[1.0, 0.0], [0.56, 0.0], [0.44, 1.0], [0.0, 1.0]]
        }
        SectionKind::Flower => {
            mirror = true;
            joints = vec![0, 1, 1, 1, 1, 1, 0];
            (0..=6)
                .map(|i| {
                    let a = (15.0 * f64::from(i)).to_radians();
                    [
                        (a.cos() * 1e6).round_ties_even() / 1e6,
                        (a.sin() * 1e6).round_ties_even() / 1e6,
                    ]
                })
                .collect()
        }
        SectionKind::Custom => {
            if !s.joints.is_empty() {
                joints = s.joints.clone()
            } else if !s.widget.is_empty() {
                joints = line_joints(&s.line, &s.widget)?;
            }
            s.line.clone()
        }
        _ => vec![],
    };
    if joints.iter().any(|j| *j > 2) {
        return Err(invalid("unknown section joint kind"));
    }
    Ok(PlainSection {
        line,
        sides,
        inner,
        mirror,
        joints,
        // (Only a rectangle keeps its height: a Line's section.)
        keep_height: s.keep_height && s.kind == SectionKind::Rectangle,
    })
}
pub fn section_joints(s: &SectionSpec) -> Result<(Vec<Vec2>, Vec<u8>)> {
    let plain = plain_section(s)?;
    Ok(rail_section_joints(&plain.native(0.0, 0, 0.0)))
}
pub fn section_outline(
    s: &SectionSpec,
    rounding: f64,
    profile: u32,
    smooth: f64,
) -> Result<(Vec<Vec2>, bool)> {
    let p = plain_section(s)?;
    Ok(rail_section_outline(&p.native(rounding, profile, smooth)))
}
fn turn(p: &[Vec2], i: usize) -> Option<f64> {
    let n = p.len();
    let a = p[(i + n - 1) % n];
    let b = p[i];
    let c = p[(i + 1) % n];
    let u = [b[0] - a[0], b[1] - a[1]];
    let v = [c[0] - b[0], c[1] - b[1]];
    if u[0].hypot(u[1]) < 1e-12 || v[0].hypot(v[1]) < 1e-12 {
        return None;
    }
    Some((u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]))
}
pub fn section_joint_data(s: &SectionSpec) -> Result<(Vec<Vec2>, Vec<bool>, Vec<f64>)> {
    let (points, kinds) = section_joints(s)?;
    let walked = points
        .iter()
        .zip(&kinds)
        .filter(|(_, k)| **k != 2)
        .map(|(p, k)| (*p, *k))
        .collect::<Vec<_>>();
    let p = walked.iter().map(|v| v.0).collect::<Vec<_>>();
    let mut kept = vec![];
    for (i, (point, kind)) in walked.iter().enumerate() {
        let Some(t) = turn(&p, i) else { continue };
        if t.abs() < 0.5f64.to_radians() {
            continue;
        }
        let widest = if *kind == 1 {
            let a = p[(i + p.len() - 1) % p.len()];
            let b = p[(i + 1) % p.len()];
            let shortest = (point[0] - a[0])
                .hypot(point[1] - a[1])
                .min((b[0] - point[0]).hypot(b[1] - point[1]));
            (0.5 * shortest / (0.5 * t.abs()).tan()).min(4.0)
        } else {
            0.0
        };
        kept.push((*point, *kind == 1, widest));
    }
    if kept.len() < 3 {
        kept = points.into_iter().map(|p| (p, false, 0.0)).collect()
    }
    Ok((
        kept.iter().map(|v| v.0).collect(),
        kept.iter().map(|v| v.1).collect(),
        kept.iter().map(|v| v.2).collect(),
    ))
}
pub fn section_polygon(
    s: &SectionSpec,
    radius: f64,
    side: f64,
    profile: u32,
    smooth: f64,
) -> Result<(Vec<Vec2>, Vec<f64>, Vec<u32>, Vec<f64>)> {
    finite([radius, side, smooth])?;
    let (points, flags, widest) = section_joint_data(s)?;
    Ok((
        points.iter().map(|p| p.map(|a| a * radius)).collect(),
        flags
            .iter()
            .zip(&widest)
            .map(|(flag, w)| if *flag { w * radius } else { side.max(0.0) })
            .collect(),
        flags
            .iter()
            .map(|flag| if *flag { 0 } else { profile })
            .collect(),
        flags
            .iter()
            .map(|flag| if *flag { 0.0 } else { smooth.max(0.0) })
            .collect(),
    ))
}
