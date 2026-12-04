use super::math::*;
use super::*;
use serde_json::{json, Value};
const GAUSS: [(f64, f64); 5] = [
    (-0.906179845938664, 0.2369268850561891),
    (-0.5384693101056831, 0.4786286704993665),
    (0.0, 0.5688888888888889),
    (0.5384693101056831, 0.4786286704993665),
    (0.906179845938664, 0.2369268850561891),
];
pub fn segment_length(seg: &Segment3) -> f64 {
    let a = mul(sub(seg[1], seg[0]), 3.0);
    let b = mul(sub(seg[2], seg[1]), 3.0);
    let c = mul(sub(seg[3], seg[2]), 3.0);
    let mut total = 0.0;
    for step in 0..4 {
        let mid = (step as f64 + 0.5) / 4.0;
        for (node, weight) in GAUSS {
            let t = mid + 0.125 * node;
            let u = 1.0 - t;
            total += weight
                * 0.125
                * length(std::array::from_fn(|i| {
                    u * u * a[i] + 2.0 * u * t * b[i] + t * t * c[i]
                }));
        }
    }
    total
}
pub fn radius_tangents(r: &[[f64; 2]], cyclic: bool) -> Vec<[f64; 2]> {
    let n = r.len();
    if n == 0 {
        return vec![];
    }
    let mut p = r.iter().map(|v| v[0]).collect::<Vec<_>>();
    if !cyclic {
        p.push(r[n - 1][1])
    }
    let m = p.len();
    let t = (0..m)
        .map(|i| {
            if cyclic {
                (p[(i + 1) % m] - p[(i + m - 1) % m]) * 0.5
            } else if i == 0 {
                p[1] - p[0]
            } else if i == m - 1 {
                p[m - 1] - p[m - 2]
            } else {
                (p[i + 1] - p[i - 1]) * 0.5
            }
        })
        .collect::<Vec<_>>();
    (0..n)
        .map(|i| [t[i], t[if cyclic { (i + 1) % m } else { i + 1 }]])
        .collect()
}
pub fn hermite_radius(a: f64, b: f64, ta: f64, tb: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    ((2.0 * t3 - 3.0 * t2 + 1.0) * a
        + (t3 - 2.0 * t2 + t) * ta
        + (-2.0 * t3 + 3.0 * t2) * b
        + (t3 - t2) * tb)
        .max(0.0)
}
pub fn segment_turn(seg: &Segment3) -> f64 {
    let legs = (0..3)
        .filter_map(|i| unit(sub(seg[i + 1], seg[i])))
        .collect::<Vec<_>>();
    legs.windows(2)
        .map(|p| dot(p[0], p[1]).clamp(-1.0, 1.0).acos())
        .sum()
}
fn turn_factor(seg: &Segment3) -> usize {
    ((segment_turn(seg) / (std::f64::consts::TAU / 3.0) - 1e-9).ceil() as usize).clamp(1, 3)
}
fn checked_samples(n: usize, steps: usize) -> Result<()> {
    if steps == 0 || n.checked_mul(steps).is_none_or(|v| v > 1_000_000) {
        Err(capacity("display sampling capacity exceeded"))
    } else {
        Ok(())
    }
}
fn straight(s: &Segment3, axes: [usize; 2], tol: f64) -> bool {
    let a = s[0];
    let b = s[3];
    let d = [b[axes[0]] - a[axes[0]], b[axes[1]] - a[axes[1]]];
    let len = d[0].hypot(d[1]);
    len <= EPS
        || [s[1], s[2]].iter().all(|p| {
            ((p[axes[0]] - a[axes[0]]) * d[1] - (p[axes[1]] - a[axes[1]]) * d[0]).abs() <= tol * len
        })
}
impl BuiltPath {
    pub fn max_radius_factor(&self) -> f64 {
        self.seg_radii
            .iter()
            .zip(radius_tangents(&self.seg_radii, self.cyclic))
            .map(|(r, t)| r[0].max(r[1]) + (4.0 / 27.0) * (t[0].abs() + t[1].abs()))
            .fold(0.0, f64::max)
    }
    pub fn packet(&self) -> Value {
        serde_json::to_value(self).expect("finite validated path")
    }
    pub fn seg_twists(&self, twists: [f64; 2]) -> Vec<[f64; 2]> {
        let n = self.segments.len();
        if n == 0 || twists == [0.0; 2] {
            return vec![[0.0; 2]; n];
        }
        let lengths = self.segments.iter().map(segment_length).collect::<Vec<_>>();
        let closing = self.cyclic && n > 1 && self.spans.last() == Some(&Some(n - 1));
        let run = if closing { n - 1 } else { n };
        let total = lengths[..run].iter().sum::<f64>();
        if total <= 0.0 {
            return vec![[0.0; 2]; n];
        }
        let mut along = 0.0;
        let mut out = vec![];
        for len in &lengths[..run] {
            let start = twists[0] + (twists[1] - twists[0]) * (along / total);
            along += len;
            out.push([start, twists[0] + (twists[1] - twists[0]) * (along / total)])
        }
        if closing {
            out.push([twists[1], twists[0]])
        }
        out
    }
    pub fn tube_bounds(&self, radius: f64) -> Result<Option<SourceBounds>> {
        finite([radius])?;
        let Some((lo, hi)) = curve_bounds(&self.segments) else {
            return Ok(None);
        };
        let reach = eas3l_compile::curve::tube_self_blend(
            &self.segments,
            &self.seg_radii,
            self.cyclic,
            radius.max(0.0),
        );
        let best = self
            .seg_radii
            .iter()
            .zip(radius_tangents(&self.seg_radii, self.cyclic))
            .map(|(r, t)| r[0].max(r[1]) + (4.0 / 27.0) * (t[0].abs() + t[1].abs()))
            .fold(0.0, f64::max);
        let pad = radius.max(0.0) * best * (1.0 + reach);
        Ok(Some(SourceBounds {
            center: std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5),
            half_extents: std::array::from_fn(|i| ((hi[i] - lo[i]) * 0.5 + pad).max(0.001)),
        }))
    }
    pub fn outline_bounds(&self, depth: f64) -> Result<Option<SourceBounds>> {
        finite([depth])?;
        if !self.cyclic {
            return Ok(None);
        }
        let Some((lo, hi)) = curve_bounds(&self.segments) else {
            return Ok(None);
        };
        let ex = hi[0] - lo[0];
        let ey = hi[1] - lo[1];
        let pad = 0.02f64.max(0.01 * ex.hypot(ey));
        let h = depth.max(0.0) * 0.5;
        Ok(Some(SourceBounds {
            center: [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, h],
            half_extents: [
                (ex * 0.5 + pad).max(0.001),
                (ey * 0.5 + pad).max(0.001),
                h.max(0.001),
            ],
        }))
    }
    pub fn lathe_bounds(&self) -> Result<Option<SourceBounds>> {
        let Some((lo, hi)) = curve_bounds(&self.segments) else {
            return Ok(None);
        };
        let r = lo[0].abs().max(hi[0].abs()).max(0.001);
        Ok(Some(SourceBounds {
            center: [0.0, 0.0, (lo[2] + hi[2]) * 0.5],
            half_extents: [r, r, ((hi[2] - lo[2]) * 0.5).max(0.001)],
        }))
    }
    /// `keep_height`: the section keeps its height (a Line): it reaches a
    /// section radius out whatever the scale under 1.
    pub fn rail_bounds(
        &self,
        radius: f64,
        twists: [f64; 2],
        keep_height: bool,
    ) -> Result<Option<SourceBounds>> {
        finite([radius, twists[0], twists[1]])?;
        let Some((lo, hi)) = curve_bounds(&self.segments) else {
            return Ok(None);
        };
        let reach = self.rail_reach(twists, keep_height)?;
        let pad = radius.max(0.0) * reach + 0.02;
        Ok(Some(SourceBounds {
            center: std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5),
            half_extents: std::array::from_fn(|i| ((hi[i] - lo[i]) * 0.5 + pad).max(0.001)),
        }))
    }
    pub fn rail_reach(&self, twists: [f64; 2], keep_height: bool) -> Result<f64> {
        finite(twists)?;
        Ok(eas3l_compile::curve::rail_reach(
            &self.segments,
            &self.seg_radii,
            &self.seg_twists(twists),
            self.cyclic,
            keep_height,
        ))
    }
    pub fn profile_segments(&self) -> Vec<Segment2> {
        let mut segs = self
            .segments
            .iter()
            .map(|s| s.map(|p| [p[0], p[2]]))
            .collect::<Vec<_>>();
        if !self.cyclic && !segs.is_empty() {
            let a = segs.last().expect("profile")[3];
            let b = segs[0][0];
            if (b[0] - a[0]).hypot(b[1] - a[1]) > EPS {
                let d = [(b[0] - a[0]) / 3.0, (b[1] - a[1]) / 3.0];
                segs.push([a, [a[0] + d[0], a[1] + d[1]], [b[0] - d[0], b[1] - d[1]], b])
            }
        }
        segs
    }
    pub fn profile_loop(&self, steps: usize) -> Result<Vec<Vec2>> {
        checked_samples(self.segments.len(), steps)?;
        let mut out = vec![];
        let mut add = |p: Vec3| {
            let p = [p[0].max(0.0), p[2]];
            if out
                .last()
                .is_none_or(|v: &Vec2| (p[0] - v[0]).hypot(p[1] - v[1]) > 1e-6)
            {
                out.push(p)
            }
        };
        for s in &self.segments {
            let count = if straight(s, [0, 2], 1e-7) { 1 } else { steps };
            for k in 0..count {
                add(bezier(s, k as f64 / count as f64))
            }
        }
        if !self.cyclic {
            if let Some(s) = self.segments.last() {
                add(s[3])
            }
        }
        while out.len() > 1
            && (out[0][0] - out.last().expect("profile")[0])
                .hypot(out[0][1] - out.last().expect("profile")[1])
                <= 1e-6
        {
            out.pop();
        }
        Ok(out)
    }
    pub fn sample_outline(&self, steps: usize) -> Result<Vec<Vec2>> {
        checked_samples(self.segments.len(), steps)?;
        if !self.cyclic {
            return Ok(vec![]);
        }
        let mut out = vec![];
        for s in &self.segments {
            let count = if straight(s, [0, 1], 1e-7) { 1 } else { steps };
            for k in 0..count {
                let p = bezier(s, k as f64 / count as f64);
                let p = [p[0], p[1]];
                if out
                    .last()
                    .is_none_or(|q: &Vec2| (p[0] - q[0]).hypot(p[1] - q[1]) > EPS)
                {
                    out.push(p)
                }
            }
        }
        while out.len() > 1
            && (out[0][0] - out.last().expect("outline")[0])
                .hypot(out[0][1] - out.last().expect("outline")[1])
                <= EPS
        {
            out.pop();
        }
        Ok(out)
    }
    pub fn query(&self, q: PathQuery) -> Result<Value> {
        Ok(match q {
            PathQuery::RailReach {
                twists,
                keep_height,
            } => json!(self.rail_reach(twists, keep_height)?),
            PathQuery::RailBounds {
                radius,
                twists,
                keep_height,
            } => json!(self
                .rail_bounds(radius, twists, keep_height)?
                .map(|b| (b.center, b.half_extents))),
            PathQuery::MaxRadiusFactor => json!(self.max_radius_factor()),
            PathQuery::SelfBlendReach { radius } => {
                finite([radius])?;
                json!(eas3l_compile::curve::tube_self_blend(
                    &self.segments,
                    &self.seg_radii,
                    self.cyclic,
                    radius
                ))
            }
            PathQuery::OutlineSpline => {
                json!({"kind":"faces","is_cyclic":self.cyclic&&!self.segments.is_empty(),"segments":if self.cyclic{self.segments.iter().map(|s|s.map(|p|[p[0],p[1]])).collect::<Vec<_>>()}else{vec![]}})
            }
            PathQuery::LatheSpline { rounding } => {
                finite([rounding])?;
                let live = !self.segments.is_empty();
                json!({"kind":"revolve","is_cyclic":live,"resolution_u":if live{12}else{0},"rounding":if live{rounding}else{0.0},"segments":self.profile_segments()})
            }
            PathQuery::RailSpline { twists, section } => {
                finite(twists)?;
                let s = section::plain_section(&section)?;
                let mut packet = json!({"kind":"rail","is_cyclic":self.cyclic,"segments_3d":self.segments,"seg_radii":self.seg_radii,"seg_twists":self.seg_twists(twists),"section_line":s.line,"section_sides":s.sides,"section_inner":s.inner,"section_mirror":s.mirror,"section_joints":s.joints});
                // (Only a Line carries it: every other Rail's packet is as it was.)
                if s.keep_height {
                    packet["section_keep_height"] = json!(true);
                }
                packet
            }
            PathQuery::Bounds => json!(curve_bounds(&self.segments)),
            PathQuery::TubeBounds { radius } => json!(self
                .tube_bounds(radius)?
                .map(|b| (b.center, b.half_extents))),
            PathQuery::OutlineBounds { depth } => json!(self
                .outline_bounds(depth)?
                .map(|b| (b.center, b.half_extents))),
            PathQuery::LatheBounds => {
                json!(self.lathe_bounds()?.map(|b| (b.center, b.half_extents)))
            }
            PathQuery::SegTwists { twists } => {
                finite(twists)?;
                json!(self.seg_twists(twists))
            }
            PathQuery::SampleOutline { per_segment } => json!(self.sample_outline(per_segment)?),
            PathQuery::ProfileLoop { per_segment } => json!(self.profile_loop(per_segment)?),
            PathQuery::SamplePath { per_segment } => {
                checked_samples(self.segments.len(), per_segment.saturating_mul(3))?;
                let mut out = vec![];
                for s in &self.segments {
                    let steps = per_segment * turn_factor(s);
                    for k in 0..steps {
                        out.push(bezier(s, k as f64 / steps as f64))
                    }
                }
                if !self.cyclic {
                    if let Some(s) = self.segments.last() {
                        out.push(s[3])
                    }
                }
                json!(out)
            }
            PathQuery::TurnSteps {
                per_segment,
                budget,
            } => {
                let steps = per_segment.max(1);
                let mut f = self.segments.iter().map(turn_factor).max().unwrap_or(1);
                while f > 1 && steps.saturating_mul(f).saturating_mul(self.segments.len()) > budget
                {
                    f -= 1
                }
                json!(steps * f)
            }
            PathQuery::SplitSpan { span, t } => {
                finite([t])?;
                json!(self.spans.get(span).copied().flatten().map(|i| {
                    let (l, r) = split_segment(&self.segments[i], t);
                    let co = l[3];
                    (
                        co,
                        sub(l[2], co),
                        sub(r[1], co),
                        sub(l[1], l[0]),
                        sub(r[2], r[3]),
                    )
                }))
            }
            PathQuery::PointHandles { index } => json!(self.point_handles(index)),
            PathQuery::FreeHandles { index } => {
                let (a, b) = self.point_handles(index);
                json!((a.unwrap_or([0.0; 3]), b.unwrap_or([0.0; 3])))
            }
            PathQuery::SpanMidpoint { span } => json!(self
                .spans
                .get(span)
                .copied()
                .flatten()
                .map(|i| bezier(&self.segments[i], 0.5))),
            PathQuery::EndDirection { end } => json!(if self.cyclic || self.anchors.is_empty() {
                None
            } else if end == 0 {
                Some(mul(self.anchors[0].1, -1.0))
            } else {
                Some(self.anchors.last().expect("anchors").1)
            }),
            PathQuery::BuiltRadii {
                radius,
                per_segment,
            } => {
                finite([radius])?;
                checked_samples(self.segments.len(), per_segment.saturating_add(1))?;
                json!(eas3l_compile::curve::tube_radius_profile(
                    &self.segments,
                    &self.seg_radii,
                    self.cyclic,
                    radius,
                    per_segment
                ))
            }
            PathQuery::TubeMesh {
                radius,
                sides,
                per_segment,
                cap_rings,
                radii,
            } => json!(super::display::tube_mesh(
                self,
                radius,
                sides,
                per_segment,
                cap_rings,
                radii.as_deref()
            )?),
            PathQuery::OutlineMesh { depth, per_segment } => {
                json!(super::display::outline_mesh(self, depth, per_segment)?)
            }
            PathQuery::LatheMesh {
                angle,
                around,
                per_segment,
            } => json!(super::display::revolve_mesh(
                &self.profile_loop(per_segment)?,
                angle,
                around
            )?),
            PathQuery::RailMesh {
                radius,
                twists,
                section,
                per_piece,
                rounding,
                profile,
                smooth,
            } => json!(super::display::rail_mesh(
                self, radius, twists, &section, per_piece, rounding, profile, smooth
            )?),
            PathQuery::LobeAxes { twists, section } => {
                json!(super::display::lobe_axes(self, twists, &section)?)
            }
        })
    }
    fn point_handles(&self, i: usize) -> (Option<Vec3>, Option<Vec3>) {
        if i >= self.count {
            return (None, None);
        }
        let incoming = if self.cyclic {
            Some((i + self.count - 1) % self.count)
        } else {
            i.checked_sub(1)
        };
        let a = incoming
            .and_then(|i| self.spans.get(i).copied().flatten())
            .map(|i| sub(self.segments[i][2], self.segments[i][3]));
        let b = self
            .spans
            .get(i)
            .copied()
            .flatten()
            .map(|i| sub(self.segments[i][1], self.segments[i][0]));
        (a, b)
    }
}
