//! Offset: a new closed curve around what is selected, as a CAD offset makes it.
//!
//! - Curves: curves that join end to end are offset as one chain. A closed chain gets a closed
//!   curve outside it for a positive distance, inside it for a negative one, and with
//!   `both_sides` one of each; a circle the same. An open chain gets one closed curve around it:
//!   both its sides, joined across its two ends. Where two moved curves part at a corner the gap
//!   is filled: a tangent arc about the corner (`ROUND`), a straight line between the two moved
//!   ends (`LINEAR`), or the two curves carried on along their own lines or circles until they
//!   meet (`NATURAL`). Where they overlap instead they are cut back to where they cross. The same
//!   choice shapes an open chain's ends: a half circle about each end, a straight line across at
//!   each end, or the chain carried on by the distance along its own first and last curves and
//!   then a straight line across.
//! - Faces: the outline of each chosen face offset the same way, outward for a positive distance,
//!   its holes with it, as plain closed curves. The face and the output stay as they are.
//! - Vertices: new vertices on the curves either side of each chosen vertex, the distance along
//!   them, each curve split in two there.
//!
//! The new geometry is plain: nothing links it to what it was made from. An offset that would
//! run a curve backwards, shrink an arc to nothing or make a chain cross itself has no room: a
//! typed distance is refused, a pointer's stops at the largest that fits.
use crate::blends::{crossings, Offset as Support};
use crate::commands::{finish, reject, CommandOutcome, CommandResult};
use crate::compiler::{compile_profile, spans_bounds};
use crate::document::{source_geometry, SourceGeometry};
use crate::topology::{distance, span_intersections};
use crate::{Result, SketchError};
use eas3l_model::sketch::{ConstraintKind, Entity, Model, OperationKind, Point};
use eas3l_sdf::field2::{
    length_tolerance, Arc2, BoundaryLoop, BoundaryRegion, BoundarySpan, Segment2, Span2, Vec2,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// How the gap that opens at a corner, where two moved curves part, is filled, and how the two
/// ends of an open chain are closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GapFill {
    /// A tangent arc about the corner: every point of it the distance from the corner. An open
    /// chain's end is a half circle about it.
    #[default]
    Round,
    /// A straight line between the two moved ends. An open chain's end is a straight line across
    /// at the end.
    Linear,
    /// The two curves carried on along their own lines or circles until they meet. An open
    /// chain is carried on by the distance past each end, then closed by a straight line across.
    Natural,
}

/// A face of a compiled operation, as the selection names it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceRef {
    pub operation_id: String,
    pub key: String,
}

/// Below this sine of the turn two curves run on smoothly.
const SMOOTH_TURN: f64 = 1e-6;
/// A round fill that turns less than this, in radians, is its chord: it differs from the arc by
/// less than a millionth of the distance, and single precision cannot tell so shallow an arc from
/// a line.
const LEAST_CAP_SWEEP: f64 = 1e-4;
/// How far from their corner two moved curves may meet, in distances: past it a natural fill at
/// a sharp corner is a straight line instead of a spike.
const MEET_REACH: f64 = 32.0;
/// How near a crossing of two neighbouring curves may lie to the point they share and still be
/// that point, as a share of the chain's size: tangent curves cross in a spread of about the
/// square root of the arithmetic's precision.
const JOINT_SHARE: f64 = 1e-6;
/// How many halvings a pointer's limited distance takes to find the room there is.
const SEARCH_STEPS: usize = 40;

fn sub(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
/// The right of a curve walked along `a`: the outside of a counter-clockwise loop.
fn right(a: Vec2) -> Vec2 {
    [a[1], -a[0]]
}
fn along(origin: Vec2, direction: Vec2, distance: f64) -> Vec2 {
    [
        origin[0] + direction[0] * distance,
        origin[1] + direction[1] * distance,
    ]
}
fn wrapped(angle: f64) -> f64 {
    let turned = angle.rem_euclid(TAU);
    if turned > PI {
        turned - TAU
    } else {
        turned
    }
}
/// A point of a circle, as near `p` as its arithmetic allows.
fn on_circle(center: Vec2, radius: f64, p: Vec2) -> Vec2 {
    let away = distance(p, center);
    if away == 0.0 {
        return p;
    }
    along(
        center,
        [(p[0] - center[0]) / away, (p[1] - center[1]) / away],
        radius,
    )
}
fn line(start: Vec2, end: Vec2) -> Option<Span2> {
    Segment2::new(start, end).ok().map(Span2::Line)
}
fn tolerance(spans: &[Span2]) -> f64 {
    length_tolerance(spans.iter().map(Span2::length).fold(0.0f64, f64::max))
}

/// One curve of a chain moved to its right.
#[derive(Clone, Copy)]
struct Moved {
    support: Support,
    start: Vec2,
    end: Vec2,
}

fn moved(span: &Span2, d: f64, tol: f64) -> Option<Moved> {
    match span {
        Span2::Line(segment) => {
            let direction = segment.direction();
            let side = right(direction);
            let start = along(segment.start, side, d);
            Some(Moved {
                support: Support::Line {
                    point: start,
                    direction,
                },
                start,
                end: along(segment.end, side, d),
            })
        }
        Span2::Arc(arc) => {
            // Walking a counter-clockwise arc, its right is away from its centre.
            let outward = if arc.clockwise { -1.0 } else { 1.0 };
            let before = arc.radius();
            let radius = before + outward * d;
            if radius <= tol {
                return None;
            }
            let scaled = |p: Vec2| {
                [
                    arc.center[0] + (p[0] - arc.center[0]) * (radius / before),
                    arc.center[1] + (p[1] - arc.center[1]) * (radius / before),
                ]
            };
            Some(Moved {
                support: Support::Circle {
                    center: arc.center,
                    radius,
                },
                start: scaled(arc.start),
                end: scaled(arc.end),
            })
        }
    }
}

/// Where two moved curves' lines or circles cross nearest their corner, if near enough.
fn meet(first: &Moved, second: &Moved, corner: Vec2, d: f64, tol: f64) -> Option<Vec2> {
    let reach = MEET_REACH * d.abs() + tol;
    crossings(&first.support, &second.support, tol)
        .into_iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite() && distance(*p, corner) <= reach)
        .min_by(|p, q| distance(*p, corner).total_cmp(&distance(*q, corner)))
}

/// How one corner joins its two moved curves: where the first now ends, where the second now
/// starts, and what fills the gap between them.
struct Join {
    end: Vec2,
    start: Vec2,
    between: Option<Span2>,
}

/// An arc of `sweep` radians from `start` to `end` about `center`, as stored arcs: each at most
/// a half turn.
fn arc_run(
    center: Vec2,
    radius: f64,
    start: Vec2,
    end: Vec2,
    sweep: f64,
    clockwise: bool,
) -> Option<Vec<Span2>> {
    let sense = if clockwise { -1.0 } else { 1.0 };
    let count = if sweep <= PI - 1e-9 {
        1
    } else {
        (sweep / FRAC_PI_2).ceil() as usize
    };
    let first = (start[1] - center[1]).atan2(start[0] - center[0]);
    let mut points = vec![start];
    for index in 1..count {
        let at = first + sense * sweep * index as f64 / count as f64;
        points.push([center[0] + radius * at.cos(), center[1] + radius * at.sin()]);
    }
    points.push(end);
    (0..count)
        .map(|index| {
            Arc2::new(points[index], points[index + 1], center, clockwise)
                .ok()
                .map(Span2::Arc)
        })
        .collect()
}

fn join(
    incoming: &Span2,
    outgoing: &Span2,
    first: &Moved,
    second: &Moved,
    d: f64,
    gap: GapFill,
    tol: f64,
) -> Result<Join> {
    let (end, start) = (first.end, second.start);
    let kept = |between| Join {
        end,
        start,
        between,
    };
    if distance(end, start) <= tol {
        return Ok(kept(None));
    }
    let bridge = || kept(line(end, start));
    let arriving = incoming.tangent_at(1.0)?;
    let leaving = outgoing.tangent_at(0.0)?;
    let turn = cross(arriving, leaving);
    if turn.abs() <= SMOOTH_TURN {
        return Ok(bridge());
    }
    let corner = incoming.end();
    let met = |p: Vec2| Join {
        end: p,
        start: p,
        between: None,
    };
    // Moved to the right, a corner the chain turns left at opens; one it turns right at closes.
    if turn * d > 0.0 {
        match gap {
            GapFill::Round => {
                if turn.atan2(dot(arriving, leaving)).abs() < LEAST_CAP_SWEEP {
                    return Ok(bridge());
                }
                // About the corner: both moved ends are the distance from it.
                let to = along(corner, right(leaving), d);
                return Ok(match Arc2::new(end, to, corner, turn < 0.0) {
                    Ok(arc) => kept(Some(Span2::Arc(arc))),
                    Err(_) => bridge(),
                });
            }
            GapFill::Linear => return Ok(bridge()),
            GapFill::Natural => {}
        }
    }
    Ok(match meet(first, second, corner, d, tol) {
        Some(p) => met(p),
        None => bridge(),
    })
}

/// `span` moved, from `start` to `end` along its moved line or circle. `None` where it would run
/// backwards, and no spans where it shrank to its two ends meeting.
fn rebuilt(span: &Span2, moved: &Moved, start: Vec2, end: Vec2, tol: f64) -> Option<Vec<Span2>> {
    match (span, moved.support) {
        (Span2::Line(_), Support::Line { direction, .. }) => {
            let length =
                dot(sub(end, moved.start), direction) - dot(sub(start, moved.start), direction);
            if length <= tol {
                return (length >= -tol).then(Vec::new);
            }
            Some(vec![line(start, end)?])
        }
        (Span2::Arc(arc), Support::Circle { center, radius }) => {
            let (start, end) = (
                on_circle(center, radius, start),
                on_circle(center, radius, end),
            );
            let sense = if arc.clockwise { -1.0 } else { 1.0 };
            let angle = |p: Vec2| (p[1] - center[1]).atan2(p[0] - center[0]);
            // How far each end moved on along the arc's own direction.
            let cut = wrapped(sense * (angle(start) - angle(moved.start)));
            let grown = wrapped(sense * (angle(end) - angle(moved.end)));
            let sweep = arc.sweep().abs() - cut + grown;
            if sweep * radius <= tol {
                return (sweep * radius >= -tol).then(Vec::new);
            }
            if sweep >= TAU - 1e-9 {
                return None;
            }
            arc_run(center, radius, start, end, sweep, arc.clockwise)
        }
        _ => None,
    }
}

fn boundary(span: &Span2) -> Result<BoundarySpan> {
    Ok(BoundarySpan::new(None, "offset".into(), *span, 0.0, 1.0)?)
}

/// Whether the chains cross themselves or each other anywhere but where neighbours meet.
fn simple(chains: &[(Vec<Span2>, bool)]) -> Result<bool> {
    let all: Vec<Span2> = chains
        .iter()
        .flat_map(|(spans, _)| spans.iter().copied())
        .collect();
    let tol = tolerance(&all);
    let scale = spans_bounds(all.iter().map(boundary).collect::<Result<Vec<_>>>()?.iter())?
        .map_or(1.0, |(low, high)| distance(low, high))
        .max(tol);
    let near = JOINT_SHARE * scale;
    let mut items = vec![];
    for (chain, (spans, closed)) in chains.iter().enumerate() {
        for (index, span) in spans.iter().enumerate() {
            let bounded = boundary(span)?;
            let (low, high) = spans_bounds(std::iter::once(&bounded))?
                .ok_or_else(|| SketchError::new("INVALID_OFFSET", "a curve has no extent"))?;
            items.push((
                chain,
                index,
                *closed,
                spans.len(),
                bounded,
                [low[0] - near, low[1] - near],
                [high[0] + near, high[1] + near],
            ));
        }
    }
    for (first, (chain_a, at_a, closed, count, a, low_a, high_a)) in items.iter().enumerate() {
        for (chain_b, at_b, _, _, b, low_b, high_b) in &items[first + 1..] {
            if (0..2).any(|axis| low_a[axis] > high_b[axis] || low_b[axis] > high_a[axis]) {
                continue;
            }
            let Ok((points, _)) = span_intersections(a, b, tol) else {
                return Ok(false);
            };
            let mut joints = vec![];
            if chain_a == chain_b {
                if *at_b == at_a + 1 || (*closed && *at_a == 0 && *at_b == count - 1) {
                    joints.push(if *at_b == at_a + 1 {
                        a.end()
                    } else {
                        a.start()
                    });
                }
                if *closed && *count == 2 {
                    joints.extend([a.start(), a.end()]);
                }
            }
            if points
                .iter()
                .any(|p| joints.iter().all(|joint| distance(*p, *joint) > near))
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// `spans`, a chain of curves end to end, moved `d` to their right, its corners filled by `gap`.
/// `None` when the chain has no room for it: a curve would run backwards or an arc shrink to
/// nothing, or a closed chain would turn inside out.
pub fn offset_chain(
    spans: &[Span2],
    closed: bool,
    d: f64,
    gap: GapFill,
) -> Result<Option<Vec<Span2>>> {
    if spans.is_empty() {
        return Ok(None);
    }
    let tol = tolerance(spans);
    let mut moves = vec![];
    for span in spans {
        let Some(next) = moved(span, d, tol) else {
            return Ok(None);
        };
        moves.push(next);
    }
    let count = spans.len();
    let mut starts: Vec<Vec2> = moves.iter().map(|m| m.start).collect();
    let mut ends: Vec<Vec2> = moves.iter().map(|m| m.end).collect();
    let mut between: Vec<Option<Span2>> = vec![None; count];
    let joins = if closed { count } else { count - 1 };
    for index in 0..joins {
        let next = (index + 1) % count;
        let joined = join(
            &spans[index],
            &spans[next],
            &moves[index],
            &moves[next],
            d,
            gap,
            tol,
        )?;
        ends[index] = joined.end;
        starts[next] = joined.start;
        between[index] = joined.between;
    }
    let mut out = vec![];
    for index in 0..count {
        let Some(pieces) = rebuilt(
            &spans[index],
            &moves[index],
            starts[index],
            ends[index],
            tol,
        ) else {
            return Ok(None);
        };
        out.extend(pieces);
        if let Some(span) = between[index] {
            out.push(span);
        }
    }
    if out.is_empty() {
        return Ok(None);
    }
    if closed {
        let before = loop_of(spans)?.signed_area();
        let Ok(after) = loop_of(&out) else {
            return Ok(None);
        };
        let after = after.signed_area();
        if before * after <= 0.0 || after.abs() <= tol * tol {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

fn loop_of(spans: &[Span2]) -> Result<BoundaryLoop> {
    Ok(BoundaryLoop::new(
        spans.iter().map(boundary).collect::<Result<Vec<_>>>()?,
    )?)
}

/// `span` carried on along its own line or circle: `before` further back from its start and
/// `after` further on from its end. `None` where an arc would come round to a whole circle.
fn carried(span: &Span2, before: f64, after: f64) -> Option<Vec<Span2>> {
    match span {
        Span2::Line(segment) => {
            let direction = segment.direction();
            Some(vec![line(
                along(segment.start, direction, -before),
                along(segment.end, direction, after),
            )?])
        }
        Span2::Arc(arc) => {
            let radius = arc.radius();
            let sense = if arc.clockwise { -1.0 } else { 1.0 };
            let sweep = arc.sweep().abs() + (before + after) / radius;
            if sweep >= TAU - 1e-9 {
                return None;
            }
            let turned = |p: Vec2, angle: f64| {
                let (sin, cos) = angle.sin_cos();
                let (x, y) = (p[0] - arc.center[0], p[1] - arc.center[1]);
                [
                    arc.center[0] + x * cos - y * sin,
                    arc.center[1] + x * sin + y * cos,
                ]
            };
            // An end that is not carried on stays the very point it was.
            let start = if before == 0.0 {
                arc.start
            } else {
                turned(arc.start, -sense * before / radius)
            };
            let end = if after == 0.0 {
                arc.end
            } else {
                turned(arc.end, sense * after / radius)
            };
            arc_run(arc.center, radius, start, end, sweep, arc.clockwise)
        }
    }
}

/// What closes an open chain's outline at one end, from `from` on one side round to `to` on the
/// other: `about` is the chain's end and `forward` the way the chain runs out of it.
fn end_cap(
    from: Vec2,
    to: Vec2,
    about: Vec2,
    forward: Vec2,
    d: f64,
    gap: GapFill,
) -> Option<Vec<Span2>> {
    match gap {
        GapFill::Round => {
            // A half circle is two stored arcs: one of a half turn has no side of its own.
            let tip = along(about, forward, d);
            Some(vec![
                Span2::Arc(Arc2::new(from, tip, about, false).ok()?),
                Span2::Arc(Arc2::new(tip, to, about, false).ok()?),
            ])
        }
        GapFill::Linear | GapFill::Natural => Some(vec![line(from, to)?]),
    }
}

/// The closed curve around an open chain: `spans` offset `d`, a positive distance, to both
/// sides and closed across its two ends as `gap` shapes them, walked counter-clockwise. `None`
/// when the chain has no room for it.
pub fn offset_around(spans: &[Span2], d: f64, gap: GapFill) -> Result<Option<Vec<Span2>>> {
    if spans.is_empty() || d <= 0.0 {
        return Ok(None);
    }
    // A natural end is the chain carried on by the distance, closed straight across.
    let mut path = vec![];
    for (index, span) in spans.iter().enumerate() {
        let before = if index == 0 { d } else { 0.0 };
        let after = if index + 1 == spans.len() { d } else { 0.0 };
        if gap != GapFill::Natural || (before == 0.0 && after == 0.0) {
            path.push(*span);
            continue;
        }
        let Some(longer) = carried(span, before, after) else {
            return Ok(None);
        };
        path.extend(longer);
    }
    let back: Vec<Span2> = path.iter().rev().map(Span2::reversed).collect();
    let (Some(mut out), Some(other)) = (
        offset_chain(&path, false, d, gap)?,
        offset_chain(&back, false, d, gap)?,
    ) else {
        return Ok(None);
    };
    for (side, run) in [(other, &path), (vec![], &back)] {
        let last = run.last().expect("a chain has a curve");
        let from = out.last().expect("an offset has a curve").end();
        // The far side starts across this end; the last cap comes back to where the curve began.
        let to = side.first().unwrap_or(&out[0]).start();
        let Some(cap) = end_cap(from, to, last.end(), last.tangent_at(1.0)?, d, gap) else {
            return Ok(None);
        };
        out.extend(cap);
        out.extend(side);
    }
    let tol = tolerance(&out);
    let Ok(outline) = loop_of(&out) else {
        return Ok(None);
    };
    if outline.signed_area() <= tol * tol {
        return Ok(None);
    }
    Ok(Some(out))
}

/// The circle a closed chain is, when it is one: arcs of one centre, radius and way round that
/// make a whole turn.
fn whole_circle(spans: &[Span2]) -> Option<(Vec2, f64)> {
    let Some(Span2::Arc(first)) = spans.first() else {
        return None;
    };
    let radius = first.radius();
    let tol = length_tolerance(radius);
    let mut turned = 0.0;
    for span in spans {
        let Span2::Arc(arc) = span else {
            return None;
        };
        if arc.clockwise != first.clockwise
            || distance(arc.center, first.center) > tol
            || (arc.radius() - radius).abs() > tol
        {
            return None;
        }
        turned += arc.sweep().abs();
    }
    ((turned - TAU).abs() <= 1e-9).then_some((first.center, radius))
}

/// Chosen curves joined end to end, walked one way: every curve as its own span or reversed.
#[derive(Clone, Debug)]
struct Chain {
    spans: Vec<Span2>,
    closed: bool,
}

/// What the chosen curves offset as: their chains, and their circles as (centre, radius).
struct Curves {
    chains: Vec<Chain>,
    circles: Vec<(Vec2, f64)>,
    /// Where a handle for the first chosen curve stands, and the way a positive distance moves it.
    frame: Option<(Vec2, Vec2)>,
}

fn curves(model: &Model, sources: &[String]) -> Result<Curves> {
    let document = &model.document;
    let mut seen = BTreeSet::new();
    let mut ends: Vec<(String, String, Span2, usize)> = vec![];
    let mut circles = vec![];
    let mut frame = None;
    for (order, id) in sources.iter().enumerate() {
        if !seen.insert(id.as_str()) {
            continue;
        }
        let entity = document
            .entity(id)
            .ok_or_else(|| SketchError::new("MISSING_SOURCE", format!("missing source {id}")))?;
        match (entity, source_geometry(document, id)?) {
            (_, SourceGeometry::Circle(circle)) => {
                if frame.is_none() {
                    frame = Some((
                        [circle.center[0] + circle.radius, circle.center[1]],
                        [1.0, 0.0],
                    ));
                }
                circles.push((circle.center, circle.radius));
            }
            (Entity::Line { start, end, .. }, SourceGeometry::Line(segment)) => {
                ends.push((start.clone(), end.clone(), Span2::Line(segment), order));
            }
            (Entity::Arc { start, end, .. }, SourceGeometry::Arc(arc)) => {
                ends.push((start.clone(), end.clone(), Span2::Arc(arc), order));
            }
            _ => {
                return Err(SketchError::new(
                    "INVALID_OFFSET",
                    "only lines, arcs and circles offset",
                ))
            }
        }
    }
    // Curves meet where they share a point.
    let mut at: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, (start, end, _, _)) in ends.iter().enumerate() {
        at.entry(start.as_str()).or_default().push(index);
        at.entry(end.as_str()).or_default().push(index);
    }
    let mut used = vec![false; ends.len()];
    // Walk on from `point` along unused curves while the chain does not branch there.
    let walk = |first: usize, from: &str, used: &mut Vec<bool>| {
        let mut steps: Vec<(usize, bool)> = vec![];
        let (mut index, mut point) = (first, from.to_string());
        loop {
            used[index] = true;
            let (start, end, _, _) = &ends[index];
            let forward = *start == point;
            steps.push((index, !forward));
            point = if forward { end.clone() } else { start.clone() };
            let next = at[point.as_str()]
                .iter()
                .copied()
                .filter(|&other| !used[other])
                .collect::<Vec<_>>();
            if at[point.as_str()].len() != 2 || next.len() != 1 {
                return (steps, point == from && at[from].len() == 2);
            }
            index = next[0];
        }
    };
    let mut walks = vec![];
    // Open chains start where a chain ends or branches.
    let starts: Vec<(usize, String)> = at
        .iter()
        .filter(|(_, curves)| curves.len() != 2)
        .flat_map(|(point, curves)| curves.iter().map(move |&index| (index, point.to_string())))
        .collect();
    for (index, point) in starts {
        if !used[index] {
            walks.push(walk(index, &point, &mut used));
        }
    }
    // What is left are loops.
    for index in 0..ends.len() {
        if !used[index] {
            let start = ends[index].0.clone();
            walks.push(walk(index, &start, &mut used));
        }
    }
    let mut chains = vec![];
    for (steps, closed) in walks {
        let mut spans: Vec<Span2> = steps
            .iter()
            .map(|&(index, reversed)| {
                let span = ends[index].2;
                if reversed {
                    span.reversed()
                } else {
                    span
                }
            })
            .collect();
        let mut order: Vec<(usize, bool)> = steps.clone();
        let flip = if closed {
            // A loop runs counter-clockwise: its right is its outside.
            loop_of(&spans)?.signed_area() < 0.0
        } else {
            // An open chain runs the way its first chosen curve does.
            let first = steps
                .iter()
                .min_by_key(|&&(index, _)| ends[index].3)
                .expect("a chain has a curve");
            first.1
        };
        if flip {
            spans = spans.iter().rev().map(Span2::reversed).collect();
            order = order
                .iter()
                .rev()
                .map(|&(index, reversed)| (index, !reversed))
                .collect();
        }
        // The chain's first chosen curve, where in the chain it is and when it was chosen.
        let lead = order
            .iter()
            .enumerate()
            .min_by_key(|(_, &(index, _))| ends[index].3)
            .map(|(at, _)| at)
            .expect("a chain has a curve");
        chains.push((ends[order[lead].0].3, lead, Chain { spans, closed }));
    }
    chains.sort_by_key(|(first, _, _)| *first);
    // The handle stands on the first chosen curve unless a circle was chosen before it.
    let circle_first = sources
        .iter()
        .position(|id| matches!(document.entity(id), Some(Entity::Circle { .. })));
    if let Some((first, lead, chain)) = chains.first() {
        if circle_first.is_none_or(|circle| *first < circle) {
            let span = chain.spans[*lead];
            frame = Some((span.point_at(0.5)?, right(span.tangent_at(0.5)?)));
        }
    }
    Ok(Curves {
        chains: chains.into_iter().map(|(_, _, chain)| chain).collect(),
        circles,
        frame,
    })
}

/// Where the drag handle for offsetting `sources` stands and the unit way a positive distance
/// moves it: the middle of the first chosen curve, toward its right or a loop's outside.
pub fn curve_frame(model: &Model, sources: &[String]) -> Result<Option<(Vec2, Vec2)>> {
    Ok(curves(model, sources)?.frame)
}

/// New geometry written into a model, ids from one base.
struct Writer {
    base: String,
    used: BTreeSet<String>,
    counter: usize,
}
impl Writer {
    fn new(model: &Model, base: &str) -> Result<Self> {
        crate::document::id(base)?;
        let mut used: BTreeSet<String> =
            model.document.points.iter().map(|p| p.id.clone()).collect();
        used.extend(model.document.entities.iter().map(|e| e.id().to_string()));
        used.extend(model.operations.iter().map(|op| op.id.clone()));
        Ok(Self {
            base: base.into(),
            used,
            counter: 0,
        })
    }
    fn id(&mut self, kind: &str) -> String {
        loop {
            let id = format!("{}:{kind}{}", self.base, self.counter);
            self.counter += 1;
            if self.used.insert(id.clone()) {
                return id;
            }
        }
    }
    fn point(&mut self, model: &mut Model, position: Vec2, role: &str) -> String {
        let id = self.id("p");
        model.document.points.push(Point {
            id: id.clone(),
            position,
            role: role.into(),
        });
        id
    }
    /// A closed curve: its curves end to end on shared points, the last ending where the first
    /// starts, or one circle when that is what it is.
    fn outline(&mut self, model: &mut Model, spans: &[Span2]) -> Vec<String> {
        if let Some((center, radius)) = whole_circle(spans) {
            return vec![self.circle(model, center, radius)];
        }
        let first = self.point(model, spans[0].start(), "authored");
        let mut previous = first.clone();
        let mut ids = vec![];
        for (index, span) in spans.iter().enumerate() {
            let end = if index + 1 == spans.len() {
                first.clone()
            } else {
                self.point(model, span.end(), "authored")
            };
            let id = match span {
                Span2::Line(_) => {
                    let id = self.id("line");
                    model.document.entities.push(Entity::Line {
                        id: id.clone(),
                        start: previous.clone(),
                        end: end.clone(),
                        construction: false,
                        extension: "none".into(),
                    });
                    id
                }
                Span2::Arc(arc) => {
                    let center = self.point(model, arc.center, "implicit_center");
                    let id = self.id("arc");
                    model.document.entities.push(Entity::Arc {
                        id: id.clone(),
                        start: previous.clone(),
                        end: end.clone(),
                        center,
                        clockwise: arc.clockwise,
                        construction: false,
                        extension: "none".into(),
                    });
                    id
                }
            };
            ids.push(id);
            previous = end;
        }
        ids
    }
    fn circle(&mut self, model: &mut Model, center: Vec2, radius: f64) -> String {
        let center = self.point(model, center, "authored");
        let id = self.id("circle");
        model.document.entities.push(Entity::Circle {
            id: id.clone(),
            center,
            radius,
            construction: false,
        });
        id
    }
}

/// The largest distance toward zero that `fits`, with `wanted` itself first: refused when it
/// does not fit and `exact`, or when nothing but zero does.
fn fitted(
    wanted: f64,
    exact: bool,
    mut fits: impl FnMut(f64) -> Result<bool>,
) -> CommandResult<f64> {
    if fits(wanted)? {
        return Ok(wanted);
    }
    if exact {
        return Err(reject(
            "OFFSET_TOO_LARGE",
            "the offset has no room at this distance",
        ));
    }
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..SEARCH_STEPS {
        let middle = 0.5 * (low + high);
        if fits(middle * wanted)? {
            low = middle;
        } else {
            high = middle;
        }
    }
    if low <= 0.0 {
        return Err(reject("OFFSET_TOO_LARGE", "the offset has no room"));
    }
    Ok(low * wanted)
}

fn finite_distance(distance: f64) -> CommandResult<()> {
    if !distance.is_finite() {
        return Err(reject(
            "INVALID_OFFSET",
            "an offset distance is a finite length",
        ));
    }
    Ok(())
}

/// A new closed curve `distance` from each chain of the chosen `sources`: outside a closed
/// chain or circle for a positive distance, inside for a negative one, with `both_sides` one of
/// each; around an open chain whichever the sign. `created["entity:<n>"]` names each new curve
/// and `created["offset_distance"]` the distance used.
pub fn offset_curves(
    model: &Model,
    sources: &[String],
    distance: f64,
    both_sides: bool,
    gap: GapFill,
    id_base: &str,
    exact: bool,
) -> CommandResult<CommandOutcome> {
    finite_distance(distance)?;
    if sources.is_empty() {
        return Err(reject("INVALID_OFFSET", "choose curves to offset"));
    }
    let found = curves(model, sources)?;
    if distance == 0.0 {
        return finish(model, model.clone(), false, BTreeMap::new(), None);
    }
    let sides: &[f64] = if both_sides { &[1.0, -1.0] } else { &[1.0] };
    let made = |d: f64| -> Result<Option<Vec<(Vec<Span2>, bool)>>> {
        let mut out = vec![];
        for chain in &found.chains {
            if !chain.closed {
                let Some(spans) = offset_around(&chain.spans, d.abs(), gap)? else {
                    return Ok(None);
                };
                out.push((spans, true));
                continue;
            }
            for side in sides {
                let Some(spans) = offset_chain(&chain.spans, true, side * d, gap)? else {
                    return Ok(None);
                };
                out.push((spans, true));
            }
        }
        if !simple(&out)? {
            return Ok(None);
        }
        Ok(Some(out))
    };
    let circles_fit = |d: f64| {
        found.circles.iter().all(|(_, radius)| {
            sides
                .iter()
                .all(|side| radius + side * d > length_tolerance(*radius))
        })
    };
    let used = fitted(
        distance,
        exact,
        |d| Ok(circles_fit(d) && made(d)?.is_some()),
    )?;
    let chains = made(used)?.expect("a fitted distance fits");
    let mut candidate = model.clone();
    let mut writer = Writer::new(model, id_base)?;
    let mut made_ids = vec![];
    for (spans, _) in &chains {
        made_ids.extend(writer.outline(&mut candidate, spans));
    }
    for (center, radius) in &found.circles {
        for side in sides {
            made_ids.push(writer.circle(&mut candidate, *center, radius + side * used));
        }
    }
    let mut created: BTreeMap<String, String> = made_ids
        .into_iter()
        .enumerate()
        .map(|(index, id)| (format!("entity:{index}"), id))
        .collect();
    created.insert("offset_distance".into(), format!("{used:?}"));
    finish(model, candidate, false, created, None)
}

/// The loops of a face: its outer loop, then its holes, each as a closed chain walked with the
/// face on its left, so a positive distance moves every one of them out of the face.
fn face_loops(model: &Model, face: &FaceRef) -> CommandResult<Vec<Vec<Span2>>> {
    let owner;
    let compiled_from = if model.operation(&face.operation_id).is_some() {
        model
    } else {
        owner = crate::faces::closed_shape_model(model)?;
        if owner.operation(&face.operation_id).is_none() {
            return Err(reject(
                "MISSING_FACE",
                "the face to offset no longer exists",
            ));
        }
        &owner
    };
    let profile = compile_profile(compiled_from, Some(&face.operation_id))?;
    let region: &BoundaryRegion = profile.region.as_deref().ok_or_else(|| {
        reject(
            "OFFSET_SMOOTH_FACE",
            "a smooth output's face has no outline of lines and arcs to offset",
        )
    })?;
    let found = crate::faces::profile_faces(&profile)?
        .into_iter()
        .find(|candidate| candidate.key == face.key)
        .ok_or_else(|| reject("MISSING_FACE", "the face to offset no longer exists"))?;
    let outer = found.outer.ok_or_else(|| {
        reject(
            "MISSING_FACE",
            "a whole Boolean chain has no one outline to offset",
        )
    })?;
    Ok(std::iter::once(outer)
        .chain(found.holes.iter().copied())
        .map(|index| {
            region.loops[index]
                .spans
                .iter()
                .map(|span| span.geometry)
                .collect()
        })
        .collect())
}

/// Where the drag handle for offsetting a face stands: the middle of its outline's longest
/// curve, and the unit way out of the face there.
pub fn face_frame(model: &Model, face: &FaceRef) -> Result<Option<(Vec2, Vec2)>> {
    let loops = face_loops(model, face).map_err(|error| error.error)?;
    let Some(span) = loops[0]
        .iter()
        .max_by(|a, b| a.length().total_cmp(&b.length()))
    else {
        return Ok(None);
    };
    Ok(Some((span.point_at(0.5)?, right(span.tangent_at(0.5)?))))
}

/// Each chosen face's outline offset `distance` out of it (into it for a negative one), its
/// holes with it, as new plain closed curves: the faces and the output stay as they are.
/// `created["entity:<n>"]` names each new curve.
pub fn offset_faces(
    model: &Model,
    faces: &[FaceRef],
    distance: f64,
    gap: GapFill,
    id_base: &str,
    exact: bool,
) -> CommandResult<CommandOutcome> {
    finite_distance(distance)?;
    if faces.is_empty() {
        return Err(reject("INVALID_OFFSET", "choose faces to offset"));
    }
    let loops: Vec<Vec<Vec<Span2>>> = faces
        .iter()
        .map(|face| face_loops(model, face))
        .collect::<CommandResult<_>>()?;
    if distance == 0.0 {
        return finish(model, model.clone(), false, BTreeMap::new(), None);
    }
    let made = |d: f64| -> Result<Option<Vec<Vec<Vec<Span2>>>>> {
        let mut out = vec![];
        for face in &loops {
            let mut moved_loops = vec![];
            for spans in face {
                let Some(next) = offset_chain(spans, true, d, gap)? else {
                    return Ok(None);
                };
                moved_loops.push((next, true));
            }
            if !simple(&moved_loops)? || !holes_inside(&moved_loops)? {
                return Ok(None);
            }
            out.push(moved_loops.into_iter().map(|(spans, _)| spans).collect());
        }
        Ok(Some(out))
    };
    let used = fitted(distance, exact, |d| Ok(made(d)?.is_some()))?;
    let moved_faces = made(used)?.expect("a fitted distance fits");
    let mut candidate = model.clone();
    let mut writer = Writer::new(model, id_base)?;
    let mut created = BTreeMap::new();
    for spans in moved_faces.iter().flatten() {
        for id in writer.outline(&mut candidate, spans) {
            created.insert(format!("entity:{}", created.len()), id);
        }
    }
    created.insert("offset_distance".into(), format!("{used:?}"));
    finish(model, candidate, false, created, None)
}

/// Whether each moved hole still lies inside the moved outer loop: with no crossing, a hole
/// that grew past it lies outside whole.
fn holes_inside(loops: &[(Vec<Span2>, bool)]) -> Result<bool> {
    let outer = loop_of(&loops[0].0)?;
    for (hole, _) in &loops[1..] {
        if !outer.contains(hole[0].point_at(0.5)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The curves `point` is an end of, each with whether it is that curve's start.
fn ends_at<'a>(model: &'a Model, point: &str) -> Vec<(&'a Entity, bool)> {
    model
        .document
        .entities
        .iter()
        .filter_map(|entity| match entity {
            Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => {
                if start == point {
                    Some((entity, true))
                } else if end == point {
                    Some((entity, false))
                } else {
                    None
                }
            }
            Entity::Circle { .. } => None,
        })
        .collect()
}

fn entity_length(model: &Model, id: &str) -> Result<f64> {
    Ok(match source_geometry(&model.document, id)? {
        SourceGeometry::Line(segment) => segment.length(),
        SourceGeometry::Arc(arc) => arc.radius() * arc.sweep().abs(),
        SourceGeometry::Circle(circle) => TAU * circle.radius,
    })
}

/// The point `d` along a curve from one of its ends.
fn along_curve(model: &Model, id: &str, from_start: bool, d: f64) -> Result<Vec2> {
    Ok(match source_geometry(&model.document, id)? {
        SourceGeometry::Line(segment) => {
            let length = segment.length();
            segment.point_at(if from_start {
                d / length
            } else {
                1.0 - d / length
            })?
        }
        SourceGeometry::Arc(arc) => {
            let length = arc.radius() * arc.sweep().abs();
            arc.point_at(if from_start {
                d / length
            } else {
                1.0 - d / length
            })?
        }
        SourceGeometry::Circle(_) => unreachable!("a circle has no ends"),
    })
}

/// Splits curve `id` at `q`, `d` along it from its end `point`: the piece from `point` to `q` is
/// a new curve, `id` keeps the rest. Relations that hold at `point` move to the new piece; a
/// Length becomes the Distance between the curve's old ends; a curve held equal in length to
/// another, or with a midpoint, is refused.
fn split(
    candidate: &mut Model,
    writer: &mut Writer,
    id: &str,
    point: &str,
    q: Vec2,
) -> CommandResult<(String, String)> {
    if candidate
        .operations
        .iter()
        .any(|op| op.kind == OperationKind::Pick && op.source_ids().iter().any(|s| s == id))
    {
        return Err(reject(
            "OFFSET_FILLED_EDGE",
            "a filled region is bounded by this curve: its vertices cannot be offset",
        ));
    }
    let entity = candidate
        .document
        .entity(id)
        .expect("a split curve")
        .clone();
    let (start, end) = match &entity {
        Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => {
            (start.clone(), end.clone())
        }
        Entity::Circle { .. } => unreachable!("a circle has no ends"),
    };
    let other = if start == point {
        end.clone()
    } else {
        start.clone()
    };
    for constraint in &candidate.constraints {
        if !constraint.references.iter().any(|r| r == id) {
            continue;
        }
        match constraint.kind {
            ConstraintKind::EqualLength | ConstraintKind::Midpoint => {
                return Err(reject(
                    "OFFSET_HELD_EDGE",
                    "a curve held equal in length, or holding a midpoint, cannot be split: remove that relation first",
                ));
            }
            _ => {}
        }
    }
    let q_id = writer.point(candidate, q, "authored");
    let piece = writer.id(match entity {
        Entity::Line { .. } => "line",
        _ => "arc",
    });
    // The new piece runs the curve's own way.
    let (piece_start, piece_end) = if start == point {
        (point.to_string(), q_id.clone())
    } else {
        (q_id.clone(), point.to_string())
    };
    let new_entity = match &entity {
        Entity::Line { construction, .. } => Entity::Line {
            id: piece.clone(),
            start: piece_start,
            end: piece_end,
            construction: *construction,
            extension: "none".into(),
        },
        Entity::Arc {
            center,
            clockwise,
            construction,
            ..
        } => Entity::Arc {
            id: piece.clone(),
            start: piece_start,
            end: piece_end,
            center: center.clone(),
            clockwise: *clockwise,
            construction: *construction,
            extension: "none".into(),
        },
        Entity::Circle { .. } => unreachable!("a circle has no ends"),
    };
    // A line's support or an arc's tangent rays would run over the new piece and the output
    // would give its stretch to the curve it came from: both pieces are plain curves, unless the
    // curve is a side region's, which needs its support.
    let sided = candidate.operations.iter().any(|op| {
        matches!(op.kind, OperationKind::Left | OperationKind::Right)
            && op.sources.iter().any(|s| s == id)
    });
    for slot in &mut candidate.document.entities {
        match slot {
            Entity::Line {
                id: kept,
                start,
                end,
                extension,
                ..
            }
            | Entity::Arc {
                id: kept,
                start,
                end,
                extension,
                ..
            } if kept == id => {
                if start == point {
                    *start = q_id.clone();
                } else {
                    *end = q_id.clone();
                }
                if !sided {
                    *extension = "none".into();
                }
            }
            _ => {}
        }
    }
    let position = candidate
        .document
        .entities
        .iter()
        .position(|e| e.id() == id)
        .expect("a split curve");
    candidate.document.entities.insert(position + 1, new_entity);
    // Rings stay in order: the new piece goes on the side of `id` that touches `point`.
    let touches = |model: &Model, entity_id: &str, point: &str| {
        model
            .document
            .entity(entity_id)
            .is_some_and(|e| e.point_ids().contains(&point))
    };
    let snapshot = candidate.clone();
    for op in &mut candidate.operations {
        for ring in &mut op.rings {
            if let Some(at) = ring.iter().position(|member| member == id) {
                let previous = &ring[(at + ring.len() - 1) % ring.len()];
                let before = previous != id && touches(&snapshot, previous, point);
                ring.insert(if before { at } else { at + 1 }, piece.clone());
            }
        }
    }
    // A tape entry lists its operand's sources: the piece joins it where its ring did.
    let operands: BTreeMap<String, Vec<String>> = candidate
        .operations
        .iter()
        .map(|op| (op.id.clone(), op.source_ids()))
        .collect();
    if let Some(tape) = &mut candidate.tape {
        for entry in &mut tape.entries {
            let grew = entry
                .operation_id
                .as_ref()
                .and_then(|op| operands.get(op))
                .is_some_and(|sources| sources.contains(&piece));
            if grew && !entry.source_ids.contains(&piece) {
                let at = entry.source_ids.iter().position(|member| member == id);
                entry.source_ids.insert(
                    at.map_or(entry.source_ids.len(), |at| at + 1),
                    piece.clone(),
                );
            }
        }
    }
    // Relations: what meets the curve at `point` now meets the new piece there.
    let piece_ref = piece.clone();
    for constraint in &mut candidate.constraints {
        let Some(at) = constraint.references.iter().position(|r| r == id) else {
            continue;
        };
        match constraint.kind {
            ConstraintKind::Length => {
                constraint.kind = ConstraintKind::Distance;
                constraint.references = vec![point.to_string(), other.clone()];
            }
            ConstraintKind::Tangent => {
                let partner = &constraint.references[1 - at.min(1)];
                if touches(&snapshot, partner, point) {
                    constraint.references[at] = piece_ref.clone();
                }
            }
            ConstraintKind::PointOnSegment | ConstraintKind::PointOnArc => {
                let held = snapshot
                    .document
                    .point(&constraint.references[0])
                    .map(|p| p.position);
                if let Some(held) = held {
                    let along_piece =
                        distance(
                            held,
                            snapshot.document.point(point).expect("a point").position,
                        ) < distance(q, snapshot.document.point(point).expect("a point").position);
                    if along_piece {
                        constraint.references[at] = piece_ref.clone();
                    }
                }
            }
            _ => {}
        }
    }
    // Corner blends at `point` now name the new piece.
    for blend in &mut candidate.blends {
        let sides = blend.corner.sides.clone();
        for (index, side) in sides.iter().enumerate() {
            if side.source == id && touches(&snapshot, &sides[1 - index].source, point) {
                blend.corner.sides[index].source = piece_ref.clone();
            }
        }
        blend.corner.sides.sort();
    }
    Ok((piece, q_id))
}

/// New vertices on the curves either side of each chosen vertex, `distance` along them: every
/// line or arc that ends at a chosen vertex is split there. `created["point:<n>"]` names each new
/// vertex and `created["offset_distance"]` the distance used.
pub fn offset_vertices(
    model: &Model,
    points: &[String],
    distance: f64,
    id_base: &str,
    exact: bool,
) -> CommandResult<CommandOutcome> {
    finite_distance(distance)?;
    if points.is_empty() {
        return Err(reject("INVALID_OFFSET", "choose vertices to offset"));
    }
    let chosen: Vec<String> = points
        .iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .cloned()
        .collect();
    let mut cuts: Vec<(String, String, bool)> = vec![];
    for point in &chosen {
        if model.document.point(point).is_none() {
            return Err(reject("MISSING_SOURCE", "a vertex to offset is missing"));
        }
        for (entity, from_start) in ends_at(model, point) {
            cuts.push((entity.id().to_string(), point.clone(), from_start));
        }
    }
    if cuts.is_empty() {
        return Err(reject(
            "INVALID_OFFSET",
            "the chosen vertices end no line or arc",
        ));
    }
    if distance <= 0.0 {
        return finish(model, model.clone(), false, BTreeMap::new(), None);
    }
    // Room: a curve cut at both ends keeps a piece between its two cuts.
    let mut room = f64::INFINITY;
    for (id, _, _) in &cuts {
        let length = entity_length(model, id)?;
        let times = cuts.iter().filter(|(other, _, _)| other == id).count() as f64;
        room = room.min(length / times);
    }
    // What a split leaves has to be a curve the sketch can tell from a point: a millionth of
    // the room, and ten times the sketch's own length tolerance, at least.
    let margin = (1e-6 * room).max(10.0 * length_tolerance(distance_scale(model)));
    let used = fitted(distance, exact, |d| Ok(d < room - margin))?;
    let mut candidate = model.clone();
    let mut writer = Writer::new(model, id_base)?;
    let mut created = BTreeMap::new();
    for (index, (id, point, from_start)) in cuts.iter().enumerate() {
        // Where on the curve as it now stands: a curve cut before keeps its other end.
        let q = along_curve(&candidate, id, *from_start, used)?;
        let (_, q_id) = split(&mut candidate, &mut writer, id, point, q)?;
        created.insert(format!("point:{index}"), q_id);
    }
    created.insert("offset_distance".into(), format!("{used:?}"));
    let outcome = finish(model, candidate, true, created, None)?;
    // A split changes no shape: a solve that moved a point means a relation did not carry over,
    // an output of another size a blend or a side that no longer finds its curve.
    let moves = || {
        reject(
            "OFFSET_MOVES_GEOMETRY",
            "splitting these curves would change the sketch: a relation or blend on them does not carry over",
        )
    };
    let scale = distance_scale(model);
    for point in &model.document.points {
        if let Some(now) = outcome.model.document.point(&point.id) {
            if crate::topology::distance(now.position, point.position) > 1e-9 * scale {
                return Err(moves());
            }
        }
    }
    if let (Some(before), Some(after)) = (output_area(model), output_area(&outcome.model)) {
        if (before - after).abs() > 1e-9 * before.abs().max(scale * scale * 1e-6) {
            return Err(moves());
        }
    }
    Ok(outcome)
}

fn distance_scale(model: &Model) -> f64 {
    distance(model.document.domain.minimum, model.document.domain.maximum).max(1.0)
}

/// The area of a sketch's exact output, blends and all: none for no output or a smooth one.
fn output_area(model: &Model) -> Option<f64> {
    model.output_id.as_ref()?;
    compile_profile(model, None)
        .ok()?
        .region
        .as_ref()
        .map(|region| region.area())
}

/// Where the drag handle for offsetting `points` stands and the unit way a positive distance
/// moves it: on the first chosen vertex, along the first curve that ends there.
pub fn vertex_frame(model: &Model, points: &[String]) -> Result<Option<(Vec2, Vec2)>> {
    for point in points {
        let Some(position) = model.document.point(point).map(|p| p.position) else {
            continue;
        };
        if let Some((entity, from_start)) = ends_at(model, point).into_iter().next() {
            let span = match source_geometry(&model.document, entity.id())? {
                SourceGeometry::Line(segment) => Span2::Line(segment),
                SourceGeometry::Arc(arc) => Span2::Arc(arc),
                SourceGeometry::Circle(_) => continue,
            };
            let tangent = if from_start {
                span.tangent_at(0.0)?
            } else {
                let back = span.tangent_at(1.0)?;
                [-back[0], -back[1]]
            };
            return Ok(Some((position, tangent)));
        }
    }
    Ok(None)
}
