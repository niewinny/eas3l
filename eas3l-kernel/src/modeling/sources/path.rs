//! One path rule shared by source fields and their editor queries.
use super::math::*;
use super::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const SMOOTH: u8 = 0;
pub const CORNER: u8 = 1;
pub const FREE: u8 = 2;
pub const END_AXIS: u8 = 3;
pub const MAX_PATH_POINTS: usize = 4096;
pub const MAX_PATH_SEGMENTS: usize = 65536;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fillet {
    pub entry: Vec3,
    pub exit: Vec3,
    pub center: Vec3,
    pub axis: Vec3,
    pub span: f64,
    pub radius: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pieces: Option<Vec<Segment3>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub middle: Option<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smooth: Option<f64>,
}
pub fn fillet_corner(prev: Vec3, p: Vec3, next: Vec3, r: f64) -> Option<Fillet> {
    // curve_convert's vector normalization deliberately has a smaller zero
    // threshold than the path tangent rule.
    let norm = |v| {
        let l = length(v);
        (l > 1e-12).then(|| mul(v, 1.0 / l))
    };
    let a = norm(sub(p, prev))?;
    let b = norm(sub(next, p))?;
    if r <= 1e-9 {
        return None;
    }
    let turn = dot(a, b).clamp(-1.0, 1.0).acos();
    if turn < 1e-4 || turn > std::f64::consts::PI - 1e-4 {
        return None;
    }
    let tan = (turn * 0.5).tan();
    let setback = (r * tan)
        .min(0.5 * length(sub(p, prev)))
        .min(0.5 * length(sub(next, p)));
    let radius = setback / tan;
    if radius <= 1e-9 {
        return None;
    }
    let axis = norm(cross(a, b))?;
    let entry = sub(p, mul(a, setback));
    let exit = add(p, mul(b, setback));
    let center = add(entry, mul(cross(axis, a), radius));
    Some(Fillet {
        entry,
        exit,
        center,
        axis,
        span: turn,
        radius,
        profile: None,
        pieces: None,
        middle: None,
        smooth: None,
    })
}
pub fn fillet_segments(a: &Fillet) -> Vec<Segment3> {
    let n = ((a.span / (0.5 * std::f64::consts::PI) - 1e-9).ceil() as usize).max(1);
    let theta = a.span / n as f64;
    let h = (4.0 / 3.0) * (0.25 * theta).tan() * a.radius;
    let spoke = sub(a.entry, a.center);
    let mut out = vec![];
    for k in 0..n {
        let mut p0 = arc_point(a.center, spoke, a.axis, theta * k as f64);
        let mut p3 = arc_point(a.center, spoke, a.axis, theta * (k + 1) as f64);
        let t0 = mul(cross(a.axis, sub(p0, a.center)), 1.0 / a.radius);
        let t3 = mul(cross(a.axis, sub(p3, a.center)), 1.0 / a.radius);
        if k == 0 {
            p0 = a.entry
        }
        if k == n - 1 {
            p3 = a.exit
        }
        out.push([p0, add(p0, mul(t0, h)), sub(p3, mul(t3, h)), p3])
    }
    out
}
pub fn custom_profile_pieces(profile: u32) -> usize {
    eas3l_schema::booleans::counted_steps(f64::from(profile))
        .map_or(16, |(n, _)| 16usize.max(8 * n as usize + 16))
}
pub fn custom_profile_smooth(radius: f64, profile: u32, smooth: f64) -> f64 {
    if let Some((n, inward)) = eas3l_schema::booleans::counted_steps(f64::from(profile)) {
        if !inward {
            return 0.0;
        }
        smooth.max(0.0).min(radius / (2.0 * f64::from(2 * n + 1)))
    } else {
        smooth.max(0.0).min(radius * 0.5)
    }
}
pub fn custom_profile_knots(radius: f64, profile: u32, smooth: f64) -> Vec<f64> {
    let count = eas3l_schema::booleans::counted_steps(f64::from(profile)).map(|v| v.0);
    let mut sm = custom_profile_smooth(radius, profile, smooth);
    if count.is_none() && profile != 5 && sm < 1e-4 {
        sm = 0.0
    }
    let band = if profile == 5 {
        radius
    } else {
        radius + 2.0 * sm
    };
    let mut out = vec![band, 0.0, -band];
    if let Some(n) = count {
        let n = n as i32;
        let ex = 2 * n + 1;
        let pitch = radius / f64::from(ex);
        let mut knots = vec![-radius];
        knots.extend((-ex + 1..ex).map(|j| f64::from(j) * pitch));
        knots.push(radius);
        for v in knots {
            if sm != 0.0 {
                out.extend([v - sm, v + sm])
            } else {
                out.push(v)
            }
        }
    } else if sm == 0.0 && profile == 7 {
        out.extend([radius * 0.5, -radius * 0.5])
    }
    out.sort_by(|a, b| b.total_cmp(a));
    out.dedup_by(|a, b| *a == *b);
    out
}
pub fn profiled(mut arc: Fillet, corner: Vec3, profile: u32, smooth: f64) -> Fillet {
    if eas3l_sdf::profiles::is_custom_profile(f64::from(profile)) {
        let na = unit(sub(arc.entry, arc.center)).expect("nonzero fillet spoke");
        let nb = unit(sub(arc.exit, arc.center)).expect("nonzero fillet spoke");
        let c = dot(na, nb);
        let sine2 = (1.0 - c * c).max(0.0);
        let radius = 0.25 * length(sub(arc.entry, corner)) * sine2.sqrt();
        arc.profile = Some(profile);
        arc.smooth = Some(smooth);
        if radius < 1e-4 || sine2 < 1e-14 {
            arc.entry = corner;
            arc.exit = corner;
            arc.pieces = Some(vec![]);
            arc.middle = Some(corner);
            return arc;
        }
        let mut sm = custom_profile_smooth(radius, profile, smooth);
        if eas3l_schema::booleans::counted_steps(f64::from(profile)).is_none()
            && profile != 5
            && sm < 1e-4
        {
            sm = 0.0
        }
        let point = |d: f64| {
            let a = d * 0.5;
            let b = -d * 0.5;
            let value =
                -eas3l_sdf::profiles::profile_min_authoring(-a, -b, radius, f64::from(profile), sm);
            let a = a - value;
            let b = b - value;
            add(
                corner,
                add(mul(na, (a - c * b) / sine2), mul(nb, (b - c * a) / sine2)),
            )
        };
        let fit = |a: f64, b: f64| {
            let p0 = point(a);
            let p3 = point(b);
            let step = b - a;
            let h = step * 1e-5;
            let da = mul(sub(point(a + h), p0), 1.0 / h);
            let db = mul(sub(p3, point(b - h)), 1.0 / h);
            let piece = [
                p0,
                add(p0, mul(da, step / 3.0)),
                sub(p3, mul(db, step / 3.0)),
                p3,
            ];
            let error = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
                .into_iter()
                .map(|t| length(sub(bezier(&piece, t), point(a + step * t))))
                .fold(0.0, f64::max);
            (a, b, piece, error)
        };
        let knots = custom_profile_knots(radius, profile, sm);
        let mut spans = knots
            .windows(2)
            .map(|p| fit(p[0], p[1]))
            .collect::<Vec<_>>();
        while spans.len() < custom_profile_pieces(profile) {
            let index = (0..spans.len())
                .max_by(|&a, &b| spans[a].3.total_cmp(&spans[b].3).then_with(|| b.cmp(&a)))
                .expect("profile knots");
            let (a, b, _, error) = spans[index];
            if error <= radius * 2.5e-4 {
                break;
            }
            let mid = (a + b) * 0.5;
            spans.splice(index..=index, [fit(a, mid), fit(mid, b)]);
        }
        let pieces = spans.into_iter().map(|v| v.2).collect::<Vec<_>>();
        arc.entry = pieces[0][0];
        arc.exit = pieces.last().expect("profile pieces")[3];
        arc.pieces = Some(pieces);
        arc.middle = Some(point(0.0));
        return arc;
    }
    let reach = match profile {
        2 => Some(0.6364143),
        3 => Some(0.8251979),
        4 => Some(0.3319838),
        _ => None,
    };
    if profile == 1 {
        let d = sub(arc.exit, arc.entry);
        arc.pieces = Some(vec![line(arc.entry, arc.exit)]);
        arc.middle = Some(add(arc.entry, mul(d, 0.5)))
    } else if let Some(r) = reach {
        let a = add(corner, mul(sub(arc.entry, corner), r));
        let b = add(corner, mul(sub(arc.exit, corner), r));
        arc.entry = a;
        arc.exit = b;
        arc.pieces = Some(vec![[
            a,
            add(a, mul(sub(corner, a), 2.0 / 3.0)),
            add(b, mul(sub(corner, b), 2.0 / 3.0)),
            b,
        ]]);
        arc.middle = Some(mul(add(add(a, b), mul(corner, 2.0)), 0.25))
    } else {
        return arc;
    }
    arc.profile = Some(profile);
    arc
}
fn smoothed(mut cut: Fillet, corner: Vec3, smooth: f64, rooms: [f64; 2]) -> Fillet {
    let start = cut.entry;
    let end = cut.exit;
    let into = unit(sub(corner, start));
    let out = unit(sub(end, corner));
    let first = into
        .filter(|_| rooms[0] > EPS)
        .and_then(|d| fillet_corner(sub(start, mul(d, 2.0 * rooms[0])), start, end, smooth));
    let last = out
        .filter(|_| rooms[1] > EPS)
        .and_then(|d| fillet_corner(start, end, add(end, mul(d, 2.0 * rooms[1])), smooth));
    if first.is_none() && last.is_none() {
        return cut;
    }
    let mut pieces = first.as_ref().map_or(vec![], fillet_segments);
    let a = first.as_ref().map_or(start, |f| f.exit);
    let b = last.as_ref().map_or(end, |f| f.entry);
    let mut closing = last.as_ref().map_or(vec![], fillet_segments);
    if length(sub(b, a)) > EPS {
        pieces.push(line(a, b))
    } else if !pieces.is_empty() && !closing.is_empty() {
        closing[0][0] = pieces.last().expect("first fillet")[3]
    }
    pieces.extend(closing);
    cut.entry = first.map_or(start, |f| f.entry);
    cut.exit = last.map_or(end, |f| f.exit);
    cut.pieces = Some(pieces);
    cut.smooth = Some(smooth);
    cut
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PathData {
    pub segments: Vec<Segment3>,
    pub seg_radii: Vec<[f64; 2]>,
    pub seg_points: Vec<[usize; 2]>,
    pub count: usize,
    pub cyclic: bool,
    pub spans: Vec<Option<usize>>,
    pub anchors: Vec<(Vec3, Vec3)>,
    pub fillets: Vec<Option<Fillet>>,
    pub point_ids: Vec<String>,
}
/// A validated source path. Deref only exposes shared data; there is no
/// DerefMut or public constructor accepting unchecked cached geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuiltPath {
    data: PathData,
}
impl std::ops::Deref for BuiltPath {
    type Target = PathData;
    fn deref(&self) -> &PathData {
        &self.data
    }
}
impl Serialize for BuiltPath {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.data.serialize(s)
    }
}
impl BuiltPath {
    pub(super) fn from_data(data: PathData) -> Self {
        Self { data }
    }
    pub(super) fn data_copy(&self) -> PathData {
        self.data.clone()
    }
}
#[derive(Copy, Clone)]
struct Lead {
    a: Vec3,
    b: Vec3,
    arrive: Option<Vec3>,
    leave: Option<Vec3>,
}
#[derive(Copy, Clone)]
struct Legs {
    a: Option<Vec3>,
    b: Option<Vec3>,
    la: f64,
    lb: f64,
    normal: Vec3,
    turn: f64,
}
fn tangents(
    pts: &[Vec3],
    corner: &[bool],
    cyclic: bool,
    lead: &[Option<Lead>],
) -> Vec<Option<Vec3>> {
    let n = pts.len();
    let interior = |i| cyclic || (i > 0 && i < n - 1);
    let mut legs = vec![None; n];
    for i in 0..n {
        if !interior(i) {
            continue;
        }
        let a = sub(pts[i], pts[(i + n - 1) % n]);
        let b = sub(pts[(i + 1) % n], pts[i]);
        let la = length(a);
        let lb = length(b);
        let ua = (la > EPS).then(|| mul(a, 1.0 / la));
        let ub = (lb > EPS).then(|| mul(b, 1.0 / lb));
        let (normal, turn) = match (ua, ub) {
            (Some(a), Some(b)) => (cross(a, b), angle(a, b)),
            _ => ([0.0; 3], 0.0),
        };
        legs[i] = Some(Legs {
            a: ua,
            b: ub,
            la,
            lb,
            normal,
            turn,
        });
    }
    let cost = |i: usize, j: usize| {
        if corner[j] {
            return 2.0;
        }
        if !interior(j) {
            return 1.5;
        }
        let a = legs[i].expect("interior legs");
        let b = legs[j].expect("interior legs");
        let si = length(a.normal);
        let sj = length(b.normal);
        if a.turn <= EPS || si <= EPS || sj <= EPS {
            return 2.0;
        }
        let sense = dot(a.normal, b.normal) / (si * sj);
        2.0 - (sense * b.turn / a.turn).clamp(-1.0, 1.0)
    };
    let mut out = vec![None; n];
    for i in 0..n {
        if corner[i] {
            continue;
        }
        let Some(l) = legs[i] else { continue };
        let (Some(a), Some(b)) = (l.a, l.b) else {
            out[i] = l.a.or(l.b);
            continue;
        };
        let mut t = unit(add(
            mul(a, cost(i, (i + n - 1) % n) / l.la),
            mul(b, cost(i, (i + 1) % n) / l.lb),
        ))
        .unwrap_or(a);
        let ca = (std::f64::consts::FRAC_PI_4 * (1.0 + (l.lb / l.la).min(1.0))).max(0.5 * l.turn);
        let cb = (std::f64::consts::FRAC_PI_4 * (1.0 + (l.la / l.lb).min(1.0))).max(0.5 * l.turn);
        if angle(t, a) > ca {
            t = turned(a, b, ca)
        } else if angle(t, b) > cb {
            t = turned(b, a, cb)
        }
        out[i] = Some(t)
    }
    if !cyclic {
        for (end, neighbour) in [(0, 1), (n - 1, n - 2)] {
            let run = if end == 0 {
                sub(pts[neighbour], pts[end])
            } else {
                sub(pts[end], pts[neighbour])
            };
            let Some(chord) = unit(run) else { continue };
            if corner[end] {
                out[end] = Some(chord);
                continue;
            }
            let mut lean = if interior(neighbour) {
                out[neighbour]
            } else {
                None
            };
            if let Some(l) = lead[neighbour] {
                lean = if end == 0 { l.arrive } else { l.leave }
            }
            out[end] = Some(lean.map_or(chord, |l| {
                let mirrored = sub(mul(chord, 2.0 * dot(l, chord)), l);
                unit(add(mul(mirrored, 0.5), mul(chord, 0.5))).unwrap_or(chord)
            }));
        }
    }
    out
}
fn handle(length: f64, cos: f64) -> f64 {
    2.0 * length / (3.0 * (1.0 + cos.max(0.0)))
}

pub fn build_path(spec: &PathSpec) -> Result<Arc<BuiltPath>> {
    let mut normalized = spec.clone();
    if !normalized.profiles_enabled {
        normalized.profiles.clear()
    }
    if !normalized.smooths_enabled {
        normalized.smooths.clear()
    }
    let spec = &normalized;
    validate_path(spec)?;
    let mut pts = spec.points.clone();
    let n = pts.len();
    if n < 2 {
        return Ok(Arc::new(BuiltPath::default()));
    }
    let cyclic = spec.cyclic && n >= 3;
    let at = |v: &[f64], i, default| v.get(i).copied().unwrap_or(default);
    let rad = (0..n)
        .map(|i| at(&spec.radii, i, 1.0).max(0.0))
        .collect::<Vec<_>>();
    let kind = (0..n)
        .map(|i| spec.kinds.get(i).copied().unwrap_or(SMOOTH))
        .collect::<Vec<_>>();
    let mut corner = kind
        .iter()
        .map(|k| *k == CORNER || *k == END_AXIS)
        .collect::<Vec<_>>();
    let mut held = vec![false; n];
    if !cyclic {
        for i in [0, n - 1] {
            if kind[i] == END_AXIS {
                held[i] = true;
                pts[i] = [0.0, 0.0, pts[i][2]]
            }
        }
    }
    let lead = (0..n)
        .map(|i| {
            if kind[i] != FREE {
                return None;
            }
            let a = spec
                .handles
                .as_ref()
                .and_then(|v| v[0].get(i))
                .copied()
                .unwrap_or([0.0; 3]);
            let b = spec
                .handles
                .as_ref()
                .and_then(|v| v[1].get(i))
                .copied()
                .unwrap_or([0.0; 3]);
            Some(Lead {
                a,
                b,
                arrive: unit(mul(a, -1.0)),
                leave: unit(b),
            })
        })
        .collect::<Vec<_>>();
    let mut fillets = vec![None; n];
    let mut entry = pts.clone();
    let mut leave = pts.clone();
    for i in 0..n {
        if !(cyclic || (i > 0 && i < n - 1)) {
            corner[i] = held[i];
            continue;
        }
        let radius = at(&spec.roundings, i, 0.0).max(0.0);
        if corner[i] && radius > 0.0 {
            if let Some(mut a) =
                fillet_corner(pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n], radius)
            {
                if !spec.profiles.is_empty() {
                    a = profiled(
                        a,
                        pts[i],
                        spec.profiles.get(i).copied().unwrap_or(0),
                        at(&spec.smooths, i, 0.0),
                    );
                }
                entry[i] = a.entry;
                leave[i] = a.exit;
                fillets[i] = Some(a)
            }
        }
    }
    if !spec.smooths.is_empty() && !spec.profiles.is_empty() {
        let reach = fillets
            .iter()
            .enumerate()
            .map(|(i, a)| a.as_ref().map_or(0.0, |a| length(sub(a.entry, pts[i]))))
            .collect::<Vec<_>>();
        for i in 0..n {
            if fillets[i].as_ref().is_none_or(|a| a.profile != Some(1)) {
                continue;
            }
            let smooth = at(&spec.smooths, i, 0.0);
            if smooth <= 0.0 {
                continue;
            }
            let before = (i + n - 1) % n;
            let after = (i + 1) % n;
            let rooms = [
                0.5 * (length(sub(pts[i], pts[before])) - reach[i] - reach[before]),
                0.5 * (length(sub(pts[after], pts[i])) - reach[i] - reach[after]),
            ];
            let a = smoothed(fillets[i].take().expect("chamfer"), pts[i], smooth, rooms);
            entry[i] = a.entry;
            leave[i] = a.exit;
            fillets[i] = Some(a)
        }
    }
    let tangents = tangents(&pts, &corner, cyclic, &lead);
    let span_count = if cyclic { n } else { n - 1 };
    let mut path = PathData {
        count: n,
        cyclic,
        spans: vec![None; span_count],
        point_ids: spec.point_ids.clone(),
        ..Default::default()
    };
    for i in 0..n {
        if let Some(a) = &fillets[i] {
            let pieces = a.pieces.clone().unwrap_or_else(|| fillet_segments(a));
            for seg in pieces {
                path.segments.push(seg);
                path.seg_radii.push([rad[i]; 2]);
                path.seg_points.push([i, i]);
            }
        }
        if i >= span_count {
            continue;
        }
        let j = (i + 1) % n;
        let start = leave[i];
        let end = entry[j];
        let run = sub(end, start);
        let len = length(run);
        let direction = (len > EPS).then(|| mul(run, 1.0 / len));
        let (h1, h2) = if lead[i].is_some() || lead[j].is_some() {
            let h1 = lead[i].map_or_else(
                || {
                    direction.map_or(start, |d| {
                        let t = tangents[i].unwrap_or(d);
                        add(start, mul(t, handle(len, dot(t, d))))
                    })
                },
                |l| add(start, l.b),
            );
            let h2 = lead[j].map_or_else(
                || {
                    direction.map_or(end, |d| {
                        let t = tangents[j].unwrap_or(d);
                        sub(end, mul(t, handle(len, dot(t, d))))
                    })
                },
                |l| add(end, l.a),
            );
            if direction.is_none() && length(sub(h1, start)) <= EPS && length(sub(h2, end)) <= EPS {
                continue;
            }
            (h1, h2)
        } else {
            let Some(d) = direction else { continue };
            let t0 = tangents[i].unwrap_or(d);
            let t1 = tangents[j].unwrap_or(d);
            (
                add(start, mul(t0, handle(len, dot(t0, d)))),
                sub(end, mul(t1, handle(len, dot(t1, d)))),
            )
        };
        path.spans[i] = Some(path.segments.len());
        path.segments.push([start, h1, h2, end]);
        path.seg_radii.push([rad[i], rad[j]]);
        path.seg_points.push([i, j]);
    }
    for i in 0..n {
        let mut tangent = tangents[i];
        if let Some(l) = lead[i] {
            tangent = if !cyclic && i == 0 {
                l.leave
            } else if !cyclic && i == n - 1 {
                l.arrive
            } else {
                match (l.arrive, l.leave) {
                    (Some(a), Some(b)) => unit(add(a, b)).or(Some(b)),
                    _ => l.arrive.or(l.leave),
                }
            }
        }
        let mut p = pts[i];
        if !(cyclic || (i > 0 && i < n - 1)) {
            let other = if i == 0 { pts[1] } else { pts[n - 2] };
            let run = if i == 0 { sub(other, p) } else { sub(p, other) };
            tangent = tangent.or_else(|| unit(run)).or(Some(Z));
        } else {
            let a = unit(sub(p, pts[(i + n - 1) % n]));
            let b = unit(sub(pts[(i + 1) % n], p));
            if tangent.is_none() {
                if let (Some(a), Some(b)) = (a, b) {
                    tangent = unit(add(a, b))
                }
            }
            tangent = tangent.or(a).or(b).or(Some(Z));
            if let Some(arc) = &fillets[i] {
                p = arc.middle.unwrap_or_else(|| {
                    arc_point(
                        arc.center,
                        sub(arc.entry, arc.center),
                        arc.axis,
                        arc.span * 0.5,
                    )
                });
            }
        }
        path.anchors.push((p, tangent.unwrap_or(Z)))
    }
    path.fillets = fillets;
    if path.segments.len() > MAX_PATH_SEGMENTS {
        return Err(capacity("complete path exceeds segment safety bound"));
    }
    finite(path.segments.iter().flatten().flatten().copied())?;
    Ok(Arc::new(BuiltPath::from_data(path)))
}
pub fn validate_path(s: &PathSpec) -> Result<()> {
    if s.points.len() > MAX_PATH_POINTS {
        return Err(capacity("path point capacity exceeded"));
    }
    finite(s.points.iter().flatten().copied())?;
    finite(
        s.radii
            .iter()
            .chain(&s.roundings)
            .chain(&s.smooths)
            .chain(&s.twists)
            .copied(),
    )?;
    if let Some(h) = &s.handles {
        finite(h.iter().flatten().flatten().copied())?
    }
    if s.kinds.iter().any(|&k| k > END_AXIS) {
        return Err(invalid("unknown path point kind"));
    }
    let n = s.points.len();
    if [
        s.radii.len(),
        s.kinds.len(),
        s.roundings.len(),
        s.profiles.len(),
        s.smooths.len(),
        s.twists.len(),
    ]
    .into_iter()
    .any(|len| len > n)
        || s.handles
            .as_ref()
            .is_some_and(|h| h.iter().any(|v| v.len() > n))
    {
        return Err(invalid("path metadata cannot exceed point count"));
    }
    if !s.point_ids.is_empty()
        && (s.point_ids.len() != s.points.len()
            || s.point_ids.iter().any(|id| id.trim().is_empty())
            || s.point_ids
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != s.point_ids.len())
    {
        return Err(invalid("point IDs must be nonempty and parallel to points"));
    }
    Ok(())
}
