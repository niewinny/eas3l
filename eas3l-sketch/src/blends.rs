//! Corner blends: tangent arcs that round chosen corners of a hard output's boundary.
//!
//! A corner is where two spans of different sources meet at an angle. A blend names its corner by
//! those sources, never by a coordinate or an index, so it follows the corner through every edit
//! and does nothing while the output has no such corner. The arc replaces the corner in the
//! boundary itself: what draws, what a pick reads and what a solid is lifted from are one region.
use crate::topology::{distance, parameter};
use crate::{Result, SketchError};
use eas3l_model::sketch::{CornerBlend, CornerKey, CornerSide, Model};
use eas3l_sdf::field2::{
    length_tolerance, Arc2, BoundaryLoop, BoundaryRegion, BoundarySpan, Segment2, Span2, Vec2,
};
use serde::Serialize;
use std::collections::BTreeSet;
use std::sync::Arc;

pub const PARTS: [&str; 3] = ["CURVE", "START_EXTENSION", "END_EXTENSION"];
/// The role of a blend's arc in a region, before the blend's id.
pub const BLEND_ROLE: &str = "blend:";
/// Below this sine of the turn two spans run on smoothly, or fold straight back: no corner.
const SMOOTH_TURN: f64 = 1e-6;
/// Two arcs on one span may meet, or overlap, by this length: half of the least gap any loop
/// closes over, so a span they take whole leaves a loop that still closes.
const MEET: f64 = 0.5e-9;

fn sub(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn left(a: Vec2) -> Vec2 {
    [-a[1], a[0]]
}
fn along(origin: Vec2, direction: Vec2, distance: f64) -> Vec2 {
    [
        origin[0] + direction[0] * distance,
        origin[1] + direction[1] * distance,
    ]
}

fn part(role: &str) -> Option<&'static str> {
    match role {
        "source" | "support" => Some(PARTS[0]),
        "start_extension" => Some(PARTS[1]),
        "end_extension" => Some(PARTS[2]),
        _ => None,
    }
}
fn side(span: &BoundarySpan) -> Option<CornerSide> {
    Some(CornerSide {
        source: span.source_id.clone()?,
        part: part(&span.role)?.into(),
    })
}

/// What a span lies on, as far as telling two crossings apart needs: a line's direction as its
/// source runs, whichever way the boundary walks it, or a circle's centre.
enum Support {
    Line(Vec2),
    Circle(Vec2),
}
fn support(span: &BoundarySpan) -> Support {
    match &span.geometry {
        Span2::Line(line) => {
            let direction = line.direction();
            Support::Line(if span.parameter_end < span.parameter_start {
                [-direction[0], -direction[1]]
            } else {
                direction
            })
        }
        Span2::Arc(arc) => Support::Circle(arc.center),
    }
}
fn sign(value: f64) -> i32 {
    if value >= 0.0 {
        1
    } else {
        -1
    }
}

/// The corner the boundary turns at between `incoming` and `outgoing`, or `None` where they are
/// not two sources' parts.
fn corner_key(incoming: &BoundarySpan, outgoing: &BoundarySpan, at: Vec2) -> Option<CornerKey> {
    let mut sides = [(side(incoming)?, incoming), (side(outgoing)?, outgoing)];
    if sides[0].0 == sides[1].0 {
        return None;
    }
    if sides[1].0 < sides[0].0 {
        sides.swap(0, 1);
    }
    let branch = match (support(sides[0].1), support(sides[1].1)) {
        (Support::Line(_), Support::Line(_)) => 0,
        (Support::Line(direction), Support::Circle(center))
        | (Support::Circle(center), Support::Line(direction)) => {
            sign(dot(sub(at, center), direction))
        }
        (Support::Circle(first), Support::Circle(second)) => {
            sign(cross(sub(second, first), sub(at, first)))
        }
    };
    let [(first, _), (second, _)] = sides;
    Some(CornerKey {
        sides: [first, second],
        branch,
    })
}

/// Where a region's boundary turns a corner that can be blended.
struct Vertex {
    loop_index: usize,
    /// The span that ends here. The next one in its loop starts here.
    span_index: usize,
    key: CornerKey,
    position: Vec2,
    /// The directions the boundary arrives and leaves in.
    arriving: Vec2,
    leaving: Vec2,
}
impl Vertex {
    /// Positive where the boundary turns left.
    fn turn(&self) -> f64 {
        cross(self.arriving, self.leaving)
    }
}

fn vertices(region: &BoundaryRegion) -> Result<Vec<Vertex>> {
    let mut result = vec![];
    for (loop_index, loop_) in region.loops.iter().enumerate() {
        let count = loop_.spans.len();
        if count < 2 {
            continue;
        }
        for span_index in 0..count {
            let incoming = &loop_.spans[span_index];
            let outgoing = &loop_.spans[(span_index + 1) % count];
            let position = incoming.end();
            let Some(key) = corner_key(incoming, outgoing, position) else {
                continue;
            };
            let vertex = Vertex {
                loop_index,
                span_index,
                key,
                position,
                arriving: incoming.tangent_at(1.0)?,
                leaving: outgoing.tangent_at(0.0)?,
            };
            if vertex.turn().abs() > SMOOTH_TURN {
                result.push(vertex);
            }
        }
    }
    Ok(result)
}

/// A span moved sideways by a blend's radius: where the arc's centre can be.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Offset {
    Line { point: Vec2, direction: Vec2 },
    Circle { center: Vec2, radius: f64 },
}
/// `span` moved `radius` to its left for a positive `side` and to its right for a negative one.
fn offset(span: &BoundarySpan, side: f64, radius: f64, tol: f64) -> Option<Offset> {
    match &span.geometry {
        Span2::Line(line) => {
            let direction = line.direction();
            Some(Offset::Line {
                point: along(line.start, left(direction), side * radius),
                direction,
            })
        }
        Span2::Arc(arc) => {
            // Walking a counter-clockwise arc, its centre is on the left.
            let inward = if arc.clockwise { -side } else { side };
            let radius = arc.radius() - inward * radius;
            (radius > tol).then_some(Offset::Circle {
                center: arc.center,
                radius,
            })
        }
    }
}
fn line_circle(point: Vec2, direction: Vec2, center: Vec2, radius: f64, tol: f64) -> Vec<Vec2> {
    let foot = along(point, direction, dot(sub(center, point), direction));
    let reach = radius * radius - distance(foot, center).powi(2);
    if reach < -tol * radius {
        return vec![];
    }
    let half = reach.max(0.0).sqrt();
    vec![along(foot, direction, half), along(foot, direction, -half)]
}
pub(crate) fn crossings(first: &Offset, second: &Offset, tol: f64) -> Vec<Vec2> {
    match (first, second) {
        (
            Offset::Line { point, direction },
            Offset::Line {
                point: other,
                direction: other_direction,
            },
        ) => {
            let spread = cross(*direction, *other_direction);
            if spread.abs() < SMOOTH_TURN * SMOOTH_TURN {
                return vec![];
            }
            let reach = cross(sub(*other, *point), *other_direction) / spread;
            vec![along(*point, *direction, reach)]
        }
        (Offset::Line { point, direction }, Offset::Circle { center, radius })
        | (Offset::Circle { center, radius }, Offset::Line { point, direction }) => {
            line_circle(*point, *direction, *center, *radius, tol)
        }
        (
            Offset::Circle { center, radius },
            Offset::Circle {
                center: other,
                radius: other_radius,
            },
        ) => {
            let apart = distance(*center, *other);
            if apart <= tol {
                return vec![];
            }
            let axis = [
                (other[0] - center[0]) / apart,
                (other[1] - center[1]) / apart,
            ];
            let reach =
                (apart * apart + radius * radius - other_radius * other_radius) / (2.0 * apart);
            line_circle(
                along(*center, axis, reach),
                left(axis),
                *center,
                *radius,
                tol,
            )
        }
    }
}
/// The point of `span`'s own line or circle nearest `center`: where an arc about it touches.
fn touch(span: &BoundarySpan, center: Vec2) -> Option<Vec2> {
    match &span.geometry {
        Span2::Line(line) => {
            let direction = line.direction();
            Some(along(
                line.start,
                direction,
                dot(sub(center, line.start), direction),
            ))
        }
        Span2::Arc(arc) => {
            let away = distance(center, arc.center);
            (away > 0.0).then(|| {
                along(
                    arc.center,
                    [
                        (center[0] - arc.center[0]) / away,
                        (center[1] - arc.center[1]) / away,
                    ],
                    arc.radius(),
                )
            })
        }
    }
}

/// One corner's arc and how much of each edge it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fillet {
    pub arc: Arc2,
    /// How many whole spans the arc passes on the way in before the one it touches, and that
    /// span's fraction where it now ends.
    reach_in: usize,
    cut_in: f64,
    /// The same on the way out: the span touched now starts at this fraction.
    reach_out: usize,
    cut_out: f64,
}

/// Whether `next` carries `span` on: the same part of the same source along the same line or
/// circle. An arrangement cuts an edge wherever another curve meets it, and a circle at its
/// four quarter points, and none of those joins is an end of the edge.
fn continues(span: &BoundarySpan, next: &BoundarySpan, tol: f64) -> bool {
    if span.source_id.is_none() || span.source_id != next.source_id || span.role != next.role {
        return false;
    }
    match (&span.geometry, &next.geometry) {
        (Span2::Line(a), Span2::Line(b)) => {
            let (a, b) = (a.direction(), b.direction());
            cross(a, b).abs() <= SMOOTH_TURN && dot(a, b) > 0.0
        }
        (Span2::Arc(a), Span2::Arc(b)) => {
            a.clockwise == b.clockwise
                && distance(a.center, b.center) <= tol
                && (a.radius() - b.radius()).abs() <= tol
        }
        _ => false,
    }
}

/// The spans of one edge, from `first` on along the boundary or back along it, nearest first.
fn edge(spans: &[BoundarySpan], first: usize, forward: bool, tol: f64) -> Vec<usize> {
    let count = spans.len();
    let mut run = vec![first];
    while run.len() < count - 1 {
        let last = *run.last().expect("a run starts with one span");
        let next = if forward {
            (last + 1) % count
        } else {
            (last + count - 1) % count
        };
        let carried = if forward {
            continues(&spans[last], &spans[next], tol)
        } else {
            continues(&spans[next], &spans[last], tol)
        };
        if !carried {
            break;
        }
        run.push(next);
    }
    run
}

/// Where on an edge's spans `point` lies: how many spans along, and its fraction there.
fn place(
    spans: &[BoundarySpan],
    run: &[usize],
    point: Vec2,
    tol: f64,
) -> Result<Option<(usize, f64)>> {
    for (reach, &index) in run.iter().enumerate() {
        if let Some(fraction) = parameter(&spans[index], point, tol)? {
            return Ok(Some((reach, fraction)));
        }
    }
    Ok(None)
}

/// The arc of `radius` tangent to both edges in the corner at `position` between them, or `None`
/// when no such arc touches both within their lengths. `turn` is positive where the boundary
/// turns left there.
fn fillet(
    spans: &[BoundarySpan],
    incoming: &[usize],
    outgoing: &[usize],
    turn: f64,
    position: Vec2,
    radius: f64,
    tol: f64,
) -> Result<Option<Fillet>> {
    let (before, after) = (&spans[incoming[0]], &spans[outgoing[0]]);
    // The centre lies on the side the boundary turns to.
    let side = turn.signum();
    let (Some(first), Some(second)) = (
        offset(before, side, radius, tol),
        offset(after, side, radius, tol),
    ) else {
        return Ok(None);
    };
    let mut best: Option<(f64, Fillet)> = None;
    for center in crossings(&first, &second, tol) {
        let (Some(from), Some(to)) = (touch(before, center), touch(after, center)) else {
            continue;
        };
        let (Some((reach_in, cut_in)), Some((reach_out, cut_out))) = (
            place(spans, incoming, from, tol)?,
            place(spans, outgoing, to, tol)?,
        ) else {
            continue;
        };
        let Ok(arc) = Arc2::new(from, to, center, side < 0.0) else {
            continue;
        };
        let away = distance(center, position);
        if best.as_ref().is_none_or(|(least, _)| away < *least) {
            best = Some((
                away,
                Fillet {
                    arc,
                    reach_in,
                    cut_in,
                    reach_out,
                    cut_out,
                },
            ));
        }
    }
    Ok(best.map(|(_, fillet)| fillet))
}

/// One blend at one corner of a region.
#[derive(Clone, Debug)]
pub struct Placed {
    /// The blend's place in the list given.
    pub blend: usize,
    pub loop_index: usize,
    pub span_index: usize,
    /// The arc, or `None` when the radius finds no room there: the corner stays sharp.
    pub fillet: Option<Fillet>,
}
#[derive(Clone, Debug)]
pub struct Applied {
    pub region: Arc<BoundaryRegion>,
    pub placed: Vec<Placed>,
}

fn tolerance(region: &BoundaryRegion) -> f64 {
    length_tolerance(
        region
            .boundary()
            .map(BoundarySpan::length)
            .fold(0.0f64, f64::max),
    )
}

/// `span` between two of its own points, which are exactly the arcs' ends.
fn kept(span: &BoundarySpan, from: (f64, Vec2), to: (f64, Vec2)) -> Result<BoundarySpan> {
    let geometry = match span.geometry {
        Span2::Line(_) => Span2::Line(Segment2::new(from.1, to.1)?),
        Span2::Arc(arc) => Span2::Arc(Arc2::new(from.1, to.1, arc.center, arc.clockwise)?),
    };
    let interval = span.parameter_end - span.parameter_start;
    Ok(BoundarySpan::new(
        span.source_id.clone(),
        span.role.clone(),
        geometry,
        span.parameter_start + interval * from.0,
        span.parameter_start + interval * to.0,
    )?)
}

/// `sharp` with every blend that finds its corner and has room there. Blends claim room in their
/// order: one that would overlap an earlier arc on a shared span stays out. Nothing here refuses
/// a region for a blend that does not apply.
pub fn apply(sharp: &Arc<BoundaryRegion>, blends: &[CornerBlend]) -> Result<Applied> {
    let found = vertices(sharp)?;
    let tol = tolerance(sharp);
    let mut placed = vec![];
    // Per loop and span: where it now starts and ends, and the arc after it.
    let mut starts: Vec<Vec<Option<(f64, Vec2)>>> = sharp
        .loops
        .iter()
        .map(|loop_| vec![None; loop_.spans.len()])
        .collect();
    let mut ends = starts.clone();
    // Spans an arc passed whole on its way to the one it touches.
    let mut passed: Vec<Vec<bool>> = sharp
        .loops
        .iter()
        .map(|loop_| vec![false; loop_.spans.len()])
        .collect();
    let mut arcs: Vec<Vec<Option<(usize, Arc2)>>> = sharp
        .loops
        .iter()
        .map(|loop_| vec![None; loop_.spans.len()])
        .collect();
    for (index, blend) in blends.iter().enumerate() {
        for vertex in found.iter().filter(|vertex| vertex.key == blend.corner) {
            let at = vertex.loop_index;
            let spans = &sharp.loops[at].spans;
            let before = vertex.span_index;
            let incoming = edge(spans, before, false, tol);
            let outgoing = edge(spans, (before + 1) % spans.len(), true, tol);
            let mut fitted = None;
            if arcs[at][before].is_none() {
                if let Some(candidate) = fillet(
                    spans,
                    &incoming,
                    &outgoing,
                    vertex.turn(),
                    vertex.position,
                    blend.radius,
                    tol,
                )? {
                    let (touched_in, touched_out) =
                        (incoming[candidate.reach_in], outgoing[candidate.reach_out]);
                    // Nothing has a claim on what the arc passes, and it stops short of an
                    // arc already on the far end of either span it touches.
                    let free = incoming[..candidate.reach_in]
                        .iter()
                        .chain(&outgoing[..candidate.reach_out])
                        .all(|&span| {
                            !passed[at][span]
                                && starts[at][span].is_none()
                                && ends[at][span].is_none()
                        });
                    let low = starts[at][touched_in].map_or(0.0, |cut| cut.0);
                    let high = ends[at][touched_out].map_or(1.0, |cut| cut.0);
                    if free
                        && !passed[at][touched_in]
                        && !passed[at][touched_out]
                        && ends[at][touched_in].is_none()
                        && starts[at][touched_out].is_none()
                        && candidate.cut_in >= low - MEET / spans[touched_in].length()
                        && candidate.cut_out <= high + MEET / spans[touched_out].length()
                    {
                        fitted = Some(candidate);
                    }
                }
            }
            if let Some(candidate) = fitted {
                for &span in incoming[..candidate.reach_in]
                    .iter()
                    .chain(&outgoing[..candidate.reach_out])
                {
                    passed[at][span] = true;
                }
                ends[at][incoming[candidate.reach_in]] =
                    Some((candidate.cut_in, candidate.arc.start));
                starts[at][outgoing[candidate.reach_out]] =
                    Some((candidate.cut_out, candidate.arc.end));
                arcs[at][before] = Some((index, candidate.arc));
            }
            placed.push(Placed {
                blend: index,
                loop_index: vertex.loop_index,
                span_index: before,
                fillet: fitted,
            });
        }
    }
    if placed.iter().all(|place| place.fillet.is_none()) {
        return Ok(Applied {
            region: sharp.clone(),
            placed,
        });
    }
    let mut loops = vec![];
    for (loop_index, loop_) in sharp.loops.iter().enumerate() {
        let mut spans = vec![];
        for (span_index, span) in loop_.spans.iter().enumerate() {
            let from = starts[loop_index][span_index];
            let to = ends[loop_index][span_index];
            if passed[loop_index][span_index] {
                // An arc took it whole.
            } else if from.is_none() && to.is_none() {
                spans.push(span.clone());
            } else {
                let from = from.unwrap_or((0.0, span.start()));
                let to = to.unwrap_or((1.0, span.end()));
                // Two arcs that meet take the whole span between them.
                if (to.0 - from.0) * span.length() > MEET {
                    spans.push(kept(span, from, to)?);
                }
            }
            if let Some((blend, arc)) = arcs[loop_index][span_index] {
                spans.push(BoundarySpan::new(
                    None,
                    format!("{BLEND_ROLE}{}", blends[blend].id),
                    Span2::Arc(arc),
                    0.0,
                    1.0,
                )?);
            }
        }
        loops.push(BoundaryLoop::new(spans)?);
    }
    Ok(Applied {
        region: Arc::new(BoundaryRegion::new(loops, sharp.operation_id.clone())?),
        placed,
    })
}

/// What a solid's Side Rounding may be: zero or a positive length, about a finite axis if any.
pub fn validate_rounding(radius: f64, axis_u: Option<f64>) -> Result<()> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(SketchError::new(
            "INVALID_ROUNDING",
            "a corner rounding is zero or a positive length",
        ));
    }
    if axis_u.is_some_and(|u| !u.is_finite()) {
        return Err(SketchError::new(
            "INVALID_ROUNDING",
            "the axis a corner rounding leaves sharp must be finite",
        ));
    }
    Ok(())
}

/// The role of an arc a solid's Side Rounding puts in a region.
pub const ROUNDING_ROLE: &str = "side_rounding";
/// How many halvings find the largest radius a corner has room for.
const ROUNDING_SEARCH_STEPS: usize = 48;
/// How far a rounding's arc may end past its room on an edge: two arcs that meet on one edge
/// then overlap by `MEET` at most, and an arc that takes an edge whole ends within this of the
/// edge's own end. Both stay inside the least gap a loop closes over.
const REACH: f64 = MEET / 2.0;

/// `region` with every corner rounded by `radius`: a solid's Side Rounding.
///
/// A corner is any join where the boundary turns, whatever meets there. A blend's arc joins its
/// edges smoothly, so a blended corner is none and keeps the radius it was given. Each corner
/// takes `radius` where it has room and the largest radius that fits where it has not. An arc
/// may take half of an edge that has another corner at its far end, as an Ngon's corner may,
/// and all of an edge that has none, so two arcs meet at the middle of the edge they share and
/// never pass it. A corner on the line `u = axis_u` stays sharp: turned about that line it is
/// no edge of the solid. Nothing here refuses a region for a corner that has no room, and a
/// region with nothing to round comes back as it is.
pub fn round_corners(
    region: &Arc<BoundaryRegion>,
    radius: f64,
    axis_u: Option<f64>,
) -> Result<Arc<BoundaryRegion>> {
    validate_rounding(radius, axis_u)?;
    let tol = tolerance(region);
    // An arc smaller than this is lost in a solid's single precision: the corner stays sharp.
    let least = tol * 1e3;
    if radius < least {
        return Ok(region.clone());
    }
    let mut changed = false;
    let mut loops = Vec::with_capacity(region.loops.len());
    for loop_ in &region.loops {
        let spans = &loop_.spans;
        let count = spans.len();
        // Per join, where span `index` ends and the next one starts: its turn if it is a corner.
        let mut turns: Vec<Option<f64>> = vec![None; count];
        if count >= 2 {
            for (index, incoming) in spans.iter().enumerate() {
                let outgoing = &spans[(index + 1) % count];
                let turn = cross(incoming.tangent_at(1.0)?, outgoing.tangent_at(0.0)?);
                let on_axis = axis_u.is_some_and(|u| (incoming.end()[0] - u).abs() <= tol);
                if turn.abs() > SMOOTH_TURN && !on_axis {
                    turns[index] = Some(turn);
                }
            }
        }
        let mut starts: Vec<Option<(f64, Vec2)>> = vec![None; count];
        let mut ends = starts.clone();
        let mut passed = vec![false; count];
        let mut arcs: Vec<Option<Arc2>> = vec![None; count];
        for index in 0..count {
            let Some(turn) = turns[index] else {
                continue;
            };
            let incoming = edge(spans, index, false, tol);
            let outgoing = edge(spans, (index + 1) % count, true, tol);
            let length = |run: &[usize]| run.iter().map(|&span| spans[span].length()).sum::<f64>();
            // The joins at the far ends of the two edges: a corner there takes its half.
            let far_in = (incoming[incoming.len() - 1] + count - 1) % count;
            let far_out = outgoing[outgoing.len() - 1];
            let room = |run: &[usize], far: usize| {
                length(run) * if turns[far].is_some() { 0.5 } else { 1.0 }
            };
            let (room_in, room_out) = (room(&incoming, far_in), room(&outgoing, far_out));
            let position = spans[index].end();
            let fits = |radius: f64| -> Result<Option<Fillet>> {
                let Some(candidate) =
                    fillet(spans, &incoming, &outgoing, turn, position, radius, tol)?
                else {
                    return Ok(None);
                };
                let (touched_in, touched_out) = (
                    &spans[incoming[candidate.reach_in]],
                    &spans[outgoing[candidate.reach_out]],
                );
                // The arc has to end on the spans themselves. A point is still found on a span
                // from a tolerance past its end, and an arc that starts out there leaves the
                // loop open by that much: the search for the largest radius ends exactly there.
                if distance(touched_in.point_at(candidate.cut_in)?, candidate.arc.start) > REACH
                    || distance(touched_out.point_at(candidate.cut_out)?, candidate.arc.end) > REACH
                {
                    return Ok(None);
                }
                let taken_in = length(&incoming[..candidate.reach_in])
                    + (1.0 - candidate.cut_in) * touched_in.length();
                let taken_out = length(&outgoing[..candidate.reach_out])
                    + candidate.cut_out * touched_out.length();
                Ok(
                    (taken_in <= room_in + REACH && taken_out <= room_out + REACH)
                        .then_some(candidate),
                )
            };
            let mut fitted = fits(radius)?;
            if fitted.is_none() {
                let (mut low, mut high) = (0.0, radius);
                for _ in 0..ROUNDING_SEARCH_STEPS {
                    let middle = (low + high) / 2.0;
                    match fits(middle)? {
                        Some(candidate) => {
                            low = middle;
                            fitted = Some(candidate);
                        }
                        None => high = middle,
                    }
                }
                if low < least {
                    fitted = None;
                }
            }
            let Some(candidate) = fitted else {
                continue;
            };
            for &span in incoming[..candidate.reach_in]
                .iter()
                .chain(&outgoing[..candidate.reach_out])
            {
                passed[span] = true;
            }
            ends[incoming[candidate.reach_in]] = Some((candidate.cut_in, candidate.arc.start));
            starts[outgoing[candidate.reach_out]] = Some((candidate.cut_out, candidate.arc.end));
            arcs[index] = Some(candidate.arc);
            changed = true;
        }
        let mut rounded = vec![];
        for (index, span) in spans.iter().enumerate() {
            let (from, to) = (starts[index], ends[index]);
            if passed[index] {
                // An arc took it whole.
            } else if from.is_none() && to.is_none() {
                rounded.push(span.clone());
            } else {
                let from = from.unwrap_or((0.0, span.start()));
                let to = to.unwrap_or((1.0, span.end()));
                // Two arcs that meet take the whole span between them.
                if (to.0 - from.0) * span.length() > MEET {
                    rounded.push(kept(span, from, to)?);
                }
            }
            if let Some(arc) = arcs[index] {
                rounded.push(BoundarySpan::new(
                    None,
                    ROUNDING_ROLE.into(),
                    Span2::Arc(arc),
                    0.0,
                    1.0,
                )?);
            }
        }
        loops.push(BoundaryLoop::new(rounded)?);
    }
    if !changed {
        return Ok(region.clone());
    }
    Ok(Arc::new(BoundaryRegion::new(
        loops,
        region.operation_id.clone(),
    )?))
}

/// A corner of a hard output, for a host to show and select.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Corner {
    pub key: CornerKey,
    /// The sharp corner, whether or not it is blended.
    pub position: Vec2,
    /// The unit direction from the corner between its two edges, toward a blend's centre.
    pub inward: Vec2,
    /// The angle between the two edges at the corner, in radians, from 0 to pi.
    pub angle: f64,
    pub blend_id: Option<String>,
    /// The saved radius, or 0 with no blend.
    pub radius: f64,
    /// `SHARP` with no blend, `BLENDED`, or `UNFIT` for a blend whose radius finds no room.
    pub state: String,
    /// The arc's start, end and centre when blended.
    pub arc: Option<[Vec2; 3]>,
}

/// Every corner of `sharp` that can be blended, with what `blends` does there.
pub fn corners(sharp: &Arc<BoundaryRegion>, blends: &[CornerBlend]) -> Result<Vec<Corner>> {
    let applied = apply(sharp, blends)?;
    let mut result = vec![];
    for vertex in vertices(sharp)? {
        let place = applied.placed.iter().find(|place| {
            place.loop_index == vertex.loop_index && place.span_index == vertex.span_index
        });
        let turn = vertex.turn();
        let between = [
            left(vertex.arriving)[0] + left(vertex.leaving)[0],
            left(vertex.arriving)[1] + left(vertex.leaving)[1],
        ];
        let length = between[0].hypot(between[1]);
        result.push(Corner {
            position: vertex.position,
            inward: [
                turn.signum() * between[0] / length,
                turn.signum() * between[1] / length,
            ],
            angle: std::f64::consts::PI - turn.atan2(dot(vertex.arriving, vertex.leaving)).abs(),
            blend_id: place.map(|place| blends[place.blend].id.clone()),
            radius: place.map_or(0.0, |place| blends[place.blend].radius),
            state: match place {
                None => "SHARP",
                Some(place) if place.fillet.is_some() => "BLENDED",
                Some(_) => "UNFIT",
            }
            .into(),
            arc: place
                .and_then(|place| place.fillet)
                .map(|fillet| [fillet.arc.start, fillet.arc.end, fillet.arc.center]),
            key: vertex.key,
        });
    }
    Ok(result)
}

/// The saved blends of a model: what a load checks, with no geometry.
pub fn validate(model: &Model) -> Result<()> {
    if model.blends.is_empty() {
        return Ok(());
    }
    if model.version < 3 {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "corner blends need model version 3",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut keys = BTreeSet::new();
    for blend in &model.blends {
        crate::document::id(&blend.id)?;
        crate::document::finite(blend.radius)?;
        if blend.radius <= 0.0 {
            return Err(SketchError::new(
                "INVALID_BLEND",
                "a corner blend needs a positive radius",
            ));
        }
        validate_key(&blend.corner)?;
        for side in &blend.corner.sides {
            if model.document.entity(&side.source).is_none() {
                return Err(SketchError::new(
                    "MISSING_SOURCE",
                    format!("missing source {}", side.source),
                ));
            }
        }
        if !ids.insert(&blend.id) || !keys.insert(&blend.corner) {
            return Err(SketchError::new(
                "DUPLICATE_ID",
                "a corner has one blend, with its own id",
            ));
        }
    }
    Ok(())
}
pub fn validate_key(key: &CornerKey) -> Result<()> {
    for side in &key.sides {
        crate::document::id(&side.source)?;
        if !PARTS.contains(&side.part.as_str()) {
            return Err(SketchError::new(
                "INVALID_BLEND",
                "unknown part of a corner's source",
            ));
        }
    }
    if key.sides[0] >= key.sides[1] || !(-1..=1).contains(&key.branch) {
        return Err(SketchError::new(
            "INVALID_BLEND",
            "a corner names two different parts in order, and a branch of -1, 0 or 1",
        ));
    }
    Ok(())
}
