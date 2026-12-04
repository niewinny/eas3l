use super::{
    compensated_sum, cross, invalid, length, scalar, sub, vector, Arc2, Result2, Segment2, Vec2,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

pub fn length_tolerance(scale: f64) -> f64 {
    1e-9f64.max(1e-10 * scale)
}
fn line_ray_crossings(segment: Segment2, [x, y]: Vec2) -> i32 {
    let a = segment.start;
    let b = segment.end;
    if a[1] <= y && y < b[1] {
        return i32::from(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > x);
    }
    if b[1] <= y && y < a[1] {
        return -i32::from(b[0] + (y - b[1]) * (a[0] - b[0]) / (a[1] - b[1]) > x);
    }
    0
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "UPPERCASE")]
pub enum Span2 {
    Line(Segment2),
    Arc(Arc2),
}
impl Span2 {
    pub fn validated(self) -> Result2<Self> {
        match self {
            Self::Line(s) => Ok(Self::Line(Segment2::new(s.start, s.end)?)),
            Self::Arc(a) => Ok(Self::Arc(Arc2::new(a.start, a.end, a.center, a.clockwise)?)),
        }
    }
    pub fn start(&self) -> Vec2 {
        match self {
            Self::Line(s) => s.start,
            Self::Arc(a) => a.start,
        }
    }
    pub fn end(&self) -> Vec2 {
        match self {
            Self::Line(s) => s.end,
            Self::Arc(a) => a.end,
        }
    }
    pub fn length(&self) -> f64 {
        match self {
            Self::Line(s) => s.length(),
            Self::Arc(a) => a.radius() * a.sweep().abs(),
        }
    }
    pub fn point_at(&self, f: f64) -> Result2<Vec2> {
        match self {
            Self::Line(s) => s.point_at(f),
            Self::Arc(a) => a.point_at(f),
        }
    }
    pub fn tangent_at(&self, f: f64) -> Result2<Vec2> {
        match self {
            Self::Line(s) => {
                scalar(f, "curve fraction")?;
                if !(0.0..=1.0).contains(&f) {
                    return Err(invalid("curve fraction must be between zero and one"));
                }
                Ok(s.direction())
            }
            Self::Arc(a) => a.tangent_at(f),
        }
    }
    pub fn distance(&self, p: Vec2) -> Result2<f64> {
        match self {
            Self::Line(s) => s.distance(p, false),
            Self::Arc(a) => a.distance(p),
        }
    }
    pub fn reversed(&self) -> Self {
        match self {
            Self::Line(s) => Self::Line(Segment2 {
                start: s.end,
                end: s.start,
            }),
            Self::Arc(a) => Self::Arc(Arc2 {
                start: a.end,
                end: a.start,
                center: a.center,
                clockwise: !a.clockwise,
            }),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundarySpan {
    pub source_id: Option<String>,
    pub role: String,
    pub geometry: Span2,
    pub parameter_start: f64,
    pub parameter_end: f64,
}
impl BoundarySpan {
    pub fn new(
        source_id: Option<String>,
        role: String,
        geometry: Span2,
        parameter_start: f64,
        parameter_end: f64,
    ) -> Result2<Self> {
        if source_id.as_ref().is_some_and(|x| x.trim().is_empty()) {
            return Err(invalid("boundary source ID must be nonempty or None"));
        }
        if role.is_empty() {
            return Err(invalid("boundary role must be nonempty"));
        }
        scalar(parameter_start, "parameter_start")?;
        scalar(parameter_end, "parameter_end")?;
        if parameter_start == parameter_end {
            return Err(invalid("boundary parameter interval must be nonzero"));
        }
        Ok(Self {
            source_id,
            role,
            geometry: geometry.validated()?,
            parameter_start,
            parameter_end,
        })
    }
    pub fn validated(self) -> Result2<Self> {
        Self::new(
            self.source_id,
            self.role,
            self.geometry,
            self.parameter_start,
            self.parameter_end,
        )
    }
    pub fn start(&self) -> Vec2 {
        self.geometry.start()
    }
    pub fn end(&self) -> Vec2 {
        self.geometry.end()
    }
    pub fn length(&self) -> f64 {
        self.geometry.length()
    }
    pub fn point_at(&self, f: f64) -> Result2<Vec2> {
        self.geometry.point_at(f)
    }
    pub fn tangent_at(&self, f: f64) -> Result2<Vec2> {
        self.geometry.tangent_at(f)
    }
    pub fn curvature(&self) -> f64 {
        match self.geometry {
            Span2::Line(_) => 0.0,
            Span2::Arc(a) => (if a.clockwise { -1.0 } else { 1.0 }) / a.radius(),
        }
    }
    pub fn reversed(&self) -> Self {
        Self {
            geometry: self.geometry.reversed(),
            parameter_start: self.parameter_end,
            parameter_end: self.parameter_start,
            ..self.clone()
        }
    }
    pub fn trimmed(&self, start: f64, end: f64) -> Result2<Self> {
        let a = self.point_at(start)?;
        let b = self.point_at(end)?;
        let geometry = match self.geometry {
            Span2::Line(_) => Span2::Line(Segment2::new(a, b)?),
            Span2::Arc(arc) => Span2::Arc(Arc2::new(a, b, arc.center, arc.clockwise)?),
        };
        let interval = self.parameter_end - self.parameter_start;
        Self::new(
            self.source_id.clone(),
            self.role.clone(),
            geometry,
            self.parameter_start + interval * start,
            self.parameter_start + interval * end,
        )
    }
    pub fn area_integral(&self, origin: Vec2) -> f64 {
        let a = sub(self.start(), origin);
        let b = sub(self.end(), origin);
        match self.geometry {
            Span2::Line(_) => 0.5 * cross(a, b),
            Span2::Arc(arc) => {
                0.5 * (cross(sub(arc.center, origin), sub(b, a))
                    + arc.radius().powi(2) * arc.sweep())
            }
        }
    }
    pub fn ray_crossings(&self, point: Vec2) -> Result2<i32> {
        let [x, y] = vector(point, "query point")?;
        if let Span2::Line(s) = self.geometry {
            return Ok(line_ray_crossings(s, [x, y]));
        }
        let Span2::Arc(arc) = self.geometry else {
            unreachable!()
        };
        let mut breaks = vec![0.0, 1.0];
        for angle in [PI / 2.0, 3.0 * PI / 2.0] {
            let progress = if arc.clockwise {
                arc.start_angle() - angle
            } else {
                angle - arc.start_angle()
            }
            .rem_euclid(TAU);
            let f = progress / arc.sweep().abs();
            if 1e-12 < f && f < 1.0 - 1e-12 {
                breaks.push(f);
            }
        }
        breaks.sort_by(f64::total_cmp);
        let mut total = 0;
        for pair in breaks.windows(2) {
            let start = pair[0];
            let end = pair[1];
            let a = arc.point_at(start)?;
            let b = arc.point_at(end)?;
            let up = a[1] <= y && y < b[1];
            let down = b[1] <= y && y < a[1];
            if !(up || down) {
                continue;
            }
            let h = (y - arc.center[1]) / arc.radius();
            let radial_x = arc.radius() * ((1.0 - h) * (1.0 + h)).max(0.0).sqrt();
            let middle = arc.start_angle() + (start + end) * 0.5 * arc.sweep();
            let crossing = arc.center[0]
                + if middle.cos() >= 0.0 {
                    radial_x
                } else {
                    -radial_x
                };
            if crossing > x {
                total += if up { 1 } else { -1 };
            }
        }
        Ok(total)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
/// Tolerated endpoint gaps have implicit straight seams. They participate in
/// every numeric boundary query without adding authored spans or provenance IDs.
pub struct BoundaryLoop {
    pub spans: Vec<BoundarySpan>,
}
impl BoundaryLoop {
    pub fn new(spans: Vec<BoundarySpan>) -> Result2<Self> {
        if spans.is_empty() {
            return Err(invalid("boundary loop needs spans"));
        }
        let spans = spans
            .into_iter()
            .map(BoundarySpan::validated)
            .collect::<Result2<Vec<_>>>()?;
        let tolerance = length_tolerance(
            spans
                .iter()
                .map(BoundarySpan::length)
                .fold(0.0f64, f64::max),
        );
        for i in 0..spans.len() {
            if length(sub(spans[i].end(), spans[(i + 1) % spans.len()].start()))? > tolerance {
                return Err(invalid("boundary loop is open"));
            }
        }
        Ok(Self { spans })
    }
    #[inline]
    fn join_after(&self, index: usize) -> Option<Segment2> {
        let start = self.spans[index].end();
        let end = self.spans[(index + 1) % self.spans.len()].start();
        (start != end).then_some(Segment2 { start, end })
    }
    pub fn signed_area(&self) -> f64 {
        let origin = self.spans[0].start();
        compensated_sum(self.spans.iter().enumerate().flat_map(|(i, s)| {
            std::iter::once(s.area_integral(origin)).chain(
                self.join_after(i)
                    .map(|j| 0.5 * cross(sub(j.start, origin), sub(j.end, origin))),
            )
        }))
    }
    pub fn reversed(&self) -> Self {
        Self {
            spans: self
                .spans
                .iter()
                .rev()
                .map(BoundarySpan::reversed)
                .collect(),
        }
    }
    pub fn winding_number(&self, p: Vec2) -> Result2<i32> {
        vector(p, "query point")?;
        self.spans.iter().enumerate().try_fold(0, |total, (i, s)| {
            Ok(total
                + s.ray_crossings(p)?
                + self
                    .join_after(i)
                    .map(|j| line_ray_crossings(j, p))
                    .unwrap_or(0))
        })
    }
    pub fn distance(&self, p: Vec2) -> Result2<f64> {
        vector(p, "query point")?;
        self.spans
            .iter()
            .enumerate()
            .try_fold(f64::INFINITY, |d, (i, s)| {
                let distance = d.min(s.geometry.distance(p)?);
                if let Some(join) = self.join_after(i) {
                    Ok(distance.min(join.distance(p, false)?))
                } else {
                    Ok(distance)
                }
            })
    }
    pub fn contains(&self, p: Vec2) -> Result2<bool> {
        Ok(self.winding_number(p)? != 0)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryRegion {
    pub loops: Vec<BoundaryLoop>,
    pub operation_id: String,
}
impl BoundaryRegion {
    pub fn new(loops: Vec<BoundaryLoop>, operation_id: String) -> Result2<Self> {
        if operation_id.trim().is_empty() {
            return Err(invalid("region operation ID must be nonempty"));
        }
        let loops = loops
            .into_iter()
            .map(|l| BoundaryLoop::new(l.spans))
            .collect::<Result2<Vec<_>>>()?;
        let region = Self {
            loops,
            operation_id,
        };
        if region.area() < -1e-12 {
            return Err(invalid(
                "region boundary orientation has negative material area",
            ));
        }
        Ok(region)
    }
    pub fn boundary(&self) -> impl Iterator<Item = &BoundarySpan> {
        self.loops.iter().flat_map(|l| l.spans.iter())
    }
    pub fn is_empty(&self) -> bool {
        self.loops.is_empty()
    }
    pub fn area(&self) -> f64 {
        compensated_sum(self.loops.iter().map(BoundaryLoop::signed_area))
    }
    pub fn contains(&self, p: Vec2) -> Result2<bool> {
        vector(p, "query point")?;
        let winding = self
            .loops
            .iter()
            .try_fold(0, |n, l| -> Result2<_> { Ok(n + l.winding_number(p)?) })?;
        if winding != 0 {
            return Ok(true);
        }
        for l in &self.loops {
            if l.distance(p)? == 0.0 {
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub fn evaluate(&self, p: Vec2) -> Result2<f64> {
        vector(p, "query point")?;
        let d = self
            .loops
            .iter()
            .try_fold(f64::INFINITY, |d, l| -> Result2<_> {
                Ok(d.min(l.distance(p)?))
            })?;
        Ok(if self.contains(p)? { -d } else { d })
    }
    pub fn evaluate_many(&self, points: &[Vec2]) -> Result2<Vec<f64>> {
        points.iter().map(|&p| self.evaluate(p)).collect()
    }
    pub fn contributors(&self) -> Vec<String> {
        let mut ids = self
            .boundary()
            .filter_map(|s| s.source_id.clone())
            .collect::<Vec<_>>();
        ids.sort();
        ids.dedup();
        ids
    }
}
