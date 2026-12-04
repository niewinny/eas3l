//! Analytic clipped arrangements. Directed half-edges preserve contacts and holes.
use crate::document::{domain, source_geometry, validate_document, SourceGeometry};
use crate::{Result, SketchError};
use eas3l_model::sketch::{Document, Entity};
use eas3l_sdf::field2::{
    circle_circle, length_tolerance, line_circle, line_line, Arc2, BoundaryLoop, BoundaryRegion,
    BoundarySpan, Circle2, IntersectionKind, RectDomain, Segment2, Span2, Vec2,
};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::TAU;
use std::sync::Arc;

pub fn distance(a: Vec2, b: Vec2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn diagonal(d: &RectDomain) -> f64 {
    (d.maximum[0] - d.minimum[0]).hypot(d.maximum[1] - d.minimum[1])
}
fn span(
    source: Option<String>,
    role: impl Into<String>,
    geometry: Span2,
    p0: f64,
    p1: f64,
) -> Result<BoundarySpan> {
    Ok(BoundarySpan::new(source, role.into(), geometry, p0, p1)?)
}
fn domain_edges(d: &RectDomain) -> Result<Vec<BoundarySpan>> {
    let [x0, y0] = d.minimum;
    let [x1, y1] = d.maximum;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    (0..4)
        .map(|i| {
            span(
                None,
                format!("domain:{}", ["bottom", "right", "top", "left"][i]),
                Span2::Line(Segment2::new(corners[i], corners[(i + 1) % 4])?),
                0.0,
                1.0,
            )
        })
        .collect()
}
fn clip_line(
    origin: Vec2,
    direction: Vec2,
    d: &RectDomain,
    mut low: f64,
    mut high: f64,
) -> Option<(Vec2, Vec2, f64, f64)> {
    for axis in 0..2 {
        if direction[axis] == 0.0 {
            if origin[axis] < d.minimum[axis] || origin[axis] > d.maximum[axis] {
                return None;
            }
            continue;
        }
        let first = (d.minimum[axis] - origin[axis]) / direction[axis];
        let second = (d.maximum[axis] - origin[axis]) / direction[axis];
        low = low.max(first.min(second));
        high = high.min(first.max(second));
        if high <= low {
            return None;
        }
    }
    Some((
        [
            origin[0] + low * direction[0],
            origin[1] + low * direction[1],
        ],
        [
            origin[0] + high * direction[0],
            origin[1] + high * direction[1],
        ],
        low,
        high,
    ))
}
pub fn parameter(span: &BoundarySpan, point: Vec2, tol: f64) -> Result<Option<f64>> {
    Ok(match &span.geometry {
        Span2::Line(g) => {
            let len = distance(g.start, g.end);
            let delta = [g.end[0] - g.start[0], g.end[1] - g.start[1]];
            let f = ((point[0] - g.start[0]) * delta[0] + (point[1] - g.start[1]) * delta[1])
                / (len * len);
            if f < -tol / len || f > 1.0 + tol / len {
                None
            } else {
                let f = f.clamp(0.0, 1.0);
                (distance(g.point_at(f)?, point) <= tol).then_some(f)
            }
        }
        Span2::Arc(g) => {
            let radius = distance(g.start, g.center);
            let start = (g.start[1] - g.center[1]).atan2(g.start[0] - g.center[0]);
            let end = (g.end[1] - g.center[1]).atan2(g.end[0] - g.center[0]);
            let sweep = if g.clockwise {
                (start - end).rem_euclid(TAU)
            } else {
                (end - start).rem_euclid(TAU)
            };
            let radial = [point[0] - g.center[0], point[1] - g.center[1]];
            if (radial[0].hypot(radial[1]) - radius).abs() > tol {
                None
            } else {
                let angle = radial[1].atan2(radial[0]);
                let mut progress = if g.clockwise {
                    (start - angle).rem_euclid(TAU)
                } else {
                    (angle - start).rem_euclid(TAU)
                };
                if TAU - progress <= tol / radius {
                    progress = 0.0;
                }
                (progress <= sweep + tol / radius).then_some((progress / sweep).clamp(0.0, 1.0))
            }
        }
    })
}
pub fn span_intersections(
    a: &BoundarySpan,
    b: &BoundarySpan,
    tol: f64,
) -> Result<(Vec<Vec2>, IntersectionKind)> {
    let sources = || {
        [a.source_id.clone(), b.source_id.clone()]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    };
    let result = match (&a.geometry, &b.geometry) {
        (Span2::Line(x), Span2::Line(y)) => {
            let result = line_line(x, y)?;
            if result.kind == IntersectionKind::Coincident {
                let len = distance(x.start, x.end);
                let direction = [(x.end[0] - x.start[0]) / len, (x.end[1] - x.start[1]) / len];
                let p = y.start;
                let q = y.end;
                let p = (p[0] - x.start[0]) * direction[0] + (p[1] - x.start[1]) * direction[1];
                let q = (q[0] - x.start[0]) * direction[0] + (q[1] - x.start[1]) * direction[1];
                let lo = 0.0_f64.max(p.min(q));
                let hi = len.min(p.max(q));
                if hi - lo > tol {
                    return Err(SketchError::new(
                        "UnsupportedOverlap",
                        "overlapping analytic spans require explicit resolution",
                    )
                    .sources(sources()));
                }
                let points = if lo - hi > tol {
                    vec![]
                } else {
                    let t = ((lo + hi) * 0.5).clamp(0.0, len);
                    vec![[x.start[0] + direction[0] * t, x.start[1] + direction[1] * t]]
                };
                return Ok((points, IntersectionKind::Point));
            }
            result
        }
        (Span2::Line(x), Span2::Arc(y)) => {
            line_circle(x, &Circle2::new(y.center, distance(y.start, y.center))?)?
        }
        (Span2::Arc(x), Span2::Line(y)) => {
            line_circle(y, &Circle2::new(x.center, distance(x.start, x.center))?)?
        }
        (Span2::Arc(x), Span2::Arc(y)) => {
            let result = circle_circle(
                &Circle2::new(x.center, distance(x.start, x.center))?,
                &Circle2::new(y.center, distance(y.start, y.center))?,
            )?;
            if result.kind == IntersectionKind::Coincident {
                for (own, other) in [(a, b), (b, a)] {
                    for f in [0.0, 0.5, 1.0] {
                        if let Some(p) = parameter(other, own.point_at(f)?, tol)? {
                            let margin = tol / other.geometry.length();
                            if p > margin && p < 1.0 - margin {
                                return Err(SketchError::new(
                                    "UnsupportedOverlap",
                                    "overlapping analytic spans require explicit resolution",
                                )
                                .sources(sources()));
                            }
                        }
                    }
                }
                let mut points = vec![];
                for p in [x.start, x.end, y.start, y.end] {
                    if parameter(a, p, tol)?.is_some() && parameter(b, p, tol)?.is_some() {
                        points.push(p);
                    }
                }
                return Ok((points, IntersectionKind::Point));
            }
            result
        }
    };
    let mut points = vec![];
    for p in result.points {
        if parameter(a, p, tol)?.is_some() && parameter(b, p, tol)?.is_some() {
            points.push(p);
        }
    }
    Ok((points, result.kind))
}
fn unique_cuts(mut cuts: Vec<f64>, margin: f64) -> Vec<f64> {
    cuts.sort_by(f64::total_cmp);
    let mut result: Vec<f64> = vec![];
    for cut in cuts {
        if result.last().is_none_or(|x| cut - *x > margin) {
            result.push(cut);
        } else if cut == 1.0 {
            *result.last_mut().unwrap() = 1.0;
        }
    }
    result
}
fn clipped_arc(span: &BoundarySpan, d: &RectDomain, tol: f64) -> Result<Vec<BoundarySpan>> {
    let mut cuts = vec![0.0, 1.0];
    for edge in domain_edges(d)? {
        for p in span_intersections(span, &edge, tol)?.0 {
            if let Some(t) = parameter(span, p, tol)? {
                cuts.push(t);
            }
        }
    }
    let mut result = vec![];
    for pair in unique_cuts(cuts, tol / span.geometry.length()).windows(2) {
        if pair[1] - pair[0] > tol / span.geometry.length() {
            let p = span.point_at((pair[0] + pair[1]) * 0.5)?;
            if p[0] >= d.minimum[0]
                && p[0] <= d.maximum[0]
                && p[1] >= d.minimum[1]
                && p[1] <= d.maximum[1]
            {
                result.push(span.trimmed(pair[0], pair[1])?);
            }
        }
    }
    Ok(result)
}
pub fn circle_spans(id: &str, circle: &Circle2) -> Result<Vec<BoundarySpan>> {
    let mut result = vec![];
    // A source circle has no authored seam. Share exact cardinal coordinates
    // so sin(2*pi) cannot create a winding gap across the interior horizontal ray.
    let [x, y] = circle.center;
    let r = circle.radius;
    let cardinal = [[x + r, y], [x, y + r], [x - r, y], [x, y - r], [x + r, y]];
    for i in 0..4 {
        let p = cardinal[i];
        let q = cardinal[i + 1];
        result.push(span(
            Some(id.into()),
            "source",
            Span2::Arc(Arc2::new(p, q, circle.center, false)?),
            i as f64 / 4.0,
            (i + 1) as f64 / 4.0,
        )?);
    }
    Ok(result)
}
/// What an arrangement keeps of a raw span after cutting the others with it.
#[derive(Clone, Copy)]
enum Kept {
    Whole,
    /// A closed ring's line: its support cuts what it crosses, and only its own stretch is an edge.
    Own(Segment2),
    /// A closed ring's arc's tangent ray: it only cuts.
    Nothing,
}
impl Kept {
    fn holds(&self, span: &BoundarySpan, f: f64) -> Result<bool> {
        Ok(match self {
            Self::Whole => true,
            Self::Nothing => false,
            Self::Own(line) => {
                let p = span.point_at(f)?;
                let d = line.direction();
                let t = (p[0] - line.start[0]) * d[0] + (p[1] - line.start[1]) * d[1];
                t > 0.0 && t < line.length()
            }
        })
    }
}
/// Whether two lines on one support keep no stretch in common, so that what overlaps only cuts.
fn kept_apart(a: (&BoundarySpan, Kept), b: (&BoundarySpan, Kept), tol: f64) -> bool {
    if matches!((a.1, b.1), (Kept::Whole, Kept::Whole)) {
        return false;
    }
    let kept = |(span, kept): (&BoundarySpan, Kept)| match (kept, span.geometry) {
        (Kept::Own(line), _) | (Kept::Whole, Span2::Line(line)) => Some(line),
        _ => None,
    };
    let (Some(x), Some(y)) = (kept(a), kept(b)) else {
        return true;
    };
    let along = x.direction();
    let at = |p: Vec2| (p[0] - x.start[0]) * along[0] + (p[1] - x.start[1]) * along[1];
    let (p, q) = (at(y.start), at(y.end));
    0.0_f64.max(p.min(q)) + tol >= x.length().min(p.max(q))
}
/// Where a raw span sharing a stretch cuts the other: the ends of what the arrangement keeps of
/// it, and the ends of its source's own line or arc, where that source stops drawing.
fn shared_ends(document: &Document, (span, kept): (&BoundarySpan, Kept)) -> Result<Vec<Vec2>> {
    let mut ends = match kept {
        Kept::Whole => vec![span.geometry.start(), span.geometry.end()],
        Kept::Own(line) => vec![line.start, line.end],
        Kept::Nothing => vec![],
    };
    if let Some(id) = &span.source_id {
        match source_geometry(document, id)? {
            SourceGeometry::Line(g) => ends.extend([g.start, g.end]),
            SourceGeometry::Arc(g) => ends.extend([g.start, g.end]),
            SourceGeometry::Circle(_) => {}
        }
    }
    Ok(ends)
}
/// Whether an edge's source draws it: a line's own stretch, an arc, a circle. A support past its
/// line's ends, a tangent ray and the domain only bound.
fn drawn(document: &Document, span: &BoundarySpan) -> Result<bool> {
    let Some(id) = &span.source_id else {
        return Ok(false);
    };
    Ok(match span.role.as_str() {
        "source" => true,
        "support" => match source_geometry(document, id)? {
            SourceGeometry::Line(g) => {
                let p = span.point_at(0.5)?;
                let d = g.direction();
                let t = (p[0] - g.start[0]) * d[0] + (p[1] - g.start[1]) * d[1];
                t > 0.0 && t < g.length()
            }
            _ => false,
        },
        _ => false,
    })
}
/// Whether two edges between the same two vertices are one stretch: two lines always are, two
/// arcs when they bulge the same way.
fn same_stretch(a: &Span2, b: &Span2, tol: f64) -> Result<bool> {
    Ok(match (a, b) {
        (Span2::Line(_), Span2::Line(_)) => true,
        (Span2::Arc(_), Span2::Arc(_)) => distance(a.point_at(0.5)?, b.point_at(0.5)?) <= tol,
        _ => false,
    })
}
fn source_spans(
    document: &Document,
    ids: &[String],
    supported: Option<&BTreeSet<String>>,
    tol: f64,
) -> Result<Vec<(BoundarySpan, Kept)>> {
    let d = domain(&document.domain)?;
    let extended = |id: &str| supported.is_none_or(|set| set.contains(id));
    let mut selected: Vec<_> = document
        .entities
        .iter()
        .filter(|e| ids.iter().any(|id| id == e.id()))
        .collect();
    selected.sort_by_key(|e| e.id());
    let mut result = vec![];
    for entity in selected {
        let geometry = source_geometry(document, entity.id())?;
        let extent = match &geometry {
            SourceGeometry::Line(g) => distance(g.start, g.end),
            SourceGeometry::Circle(g) => g.radius * TAU,
            SourceGeometry::Arc(g) => Span2::Arc(*g).length(),
        };
        if extent <= tol {
            return Err(SketchError::new(
                "BelowTolerance",
                "authored source below supported geometric tolerance",
            )
            .sources([entity.id().into()]));
        }
        match (entity, geometry) {
            (Entity::Line { extension, .. }, SourceGeometry::Line(g)) => {
                let (lo, hi) = if extension == "infinite_support" {
                    (f64::NEG_INFINITY, f64::INFINITY)
                } else {
                    (0.0, 1.0)
                };
                if let Some((a, b, lo, hi)) = clip_line(
                    g.start,
                    [g.end[0] - g.start[0], g.end[1] - g.start[1]],
                    &d,
                    lo,
                    hi,
                ) {
                    result.push((
                        span(
                            Some(entity.id().into()),
                            if extension == "infinite_support" {
                                "support"
                            } else {
                                "source"
                            },
                            Span2::Line(Segment2::new(a, b)?),
                            lo,
                            hi,
                        )?,
                        if extension == "infinite_support" && !extended(entity.id()) {
                            Kept::Own(g)
                        } else {
                            Kept::Whole
                        },
                    ));
                }
            }
            (_, SourceGeometry::Circle(g)) => {
                for s in circle_spans(entity.id(), &g)? {
                    result.extend(
                        clipped_arc(&s, &d, tol)?
                            .into_iter()
                            .map(|s| (s, Kept::Whole)),
                    );
                }
            }
            (Entity::Arc { extension, .. }, SourceGeometry::Arc(g)) => {
                result.extend(
                    clipped_arc(
                        &span(Some(entity.id().into()), "source", Span2::Arc(g), 0.0, 1.0)?,
                        &d,
                        tol,
                    )?
                    .into_iter()
                    .map(|s| (s, Kept::Whole)),
                );
                if extension == "tangent_rays" {
                    let radius = distance(g.start, g.center);
                    let first = g.tangent_at(0.0)?;
                    let last = g.tangent_at(1.0)?;
                    for (role, origin, direction) in [
                        ("start_extension", g.start, [-first[0], -first[1]]),
                        ("end_extension", g.end, last),
                    ] {
                        if let Some((a, b, lo, hi)) =
                            clip_line(origin, direction, &d, 0.0, f64::INFINITY)
                        {
                            result.push((
                                span(
                                    Some(entity.id().into()),
                                    role,
                                    Span2::Line(Segment2::new(a, b)?),
                                    lo / radius,
                                    hi / radius,
                                )?,
                                if extended(entity.id()) {
                                    Kept::Whole
                                } else {
                                    Kept::Nothing
                                },
                            ));
                        }
                    }
                }
            }
            _ => {
                return Err(SketchError::new(
                    "INVALID_SOURCE",
                    "entity and resolved geometry mismatch",
                ))
            }
        }
    }
    Ok(result)
}
fn oriented(spans: &[BoundarySpan], edge: usize) -> BoundarySpan {
    if edge.is_multiple_of(2) {
        spans[edge / 2].clone()
    } else {
        spans[edge / 2].reversed()
    }
}
fn origin(nodes: &[[usize; 2]], edge: usize) -> usize {
    nodes[edge / 2][edge % 2]
}
fn destination(nodes: &[[usize; 2]], edge: usize) -> usize {
    nodes[edge / 2][1 - edge % 2]
}
fn split_walk(walk: Vec<usize>, nodes: &[[usize; 2]]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = vec![];
    for edge in walk {
        if groups
            .last()
            .is_some_and(|g| destination(nodes, *g.last().unwrap()) == origin(nodes, edge))
        {
            groups.last_mut().unwrap().push(edge);
        } else {
            groups.push(vec![edge]);
        }
    }
    if groups.len() > 1
        && destination(nodes, *groups.last().unwrap().last().unwrap())
            == origin(nodes, groups[0][0])
    {
        let mut end = groups.pop().unwrap();
        end.extend(std::mem::take(&mut groups[0]));
        groups[0] = end;
    }
    groups
}
fn walk_boundaries(
    nodes: &[[usize; 2]],
    outgoing: &[Vec<usize>],
    allowed: &BTreeSet<usize>,
) -> Result<Vec<Vec<usize>>> {
    let mut remaining = allowed.clone();
    let mut result = vec![];
    while let Some(&start) = remaining.first() {
        let mut walk = vec![];
        let mut edge = start;
        loop {
            if !remaining.remove(&edge) {
                if edge == start {
                    break;
                }
                return Err(SketchError::new(
                    "InvalidHalfEdge",
                    "boundary traversal did not form a cycle",
                ));
            }
            walk.push(edge);
            let around = &outgoing[destination(nodes, edge)];
            let twin = around
                .iter()
                .position(|x| *x == (edge ^ 1))
                .ok_or_else(|| SketchError::new("InvalidHalfEdge", "missing twin"))?;
            edge = (1..=around.len())
                .map(|step| around[(twin + around.len() - step) % around.len()])
                .find(|x| allowed.contains(x))
                .ok_or_else(|| {
                    SketchError::new(
                        "InvalidHalfEdge",
                        "exposed boundary terminates unexpectedly",
                    )
                })?;
        }
        let members: BTreeSet<_> = walk.iter().copied().collect();
        let nonbridges = walk
            .into_iter()
            .filter(|e| !members.contains(&(e ^ 1)))
            .collect();
        result.extend(split_walk(nonbridges, nodes));
    }
    Ok(result)
}
/// A box that holds all of a span: an arc's whole circle stands in for the arc.
fn span_box(span: &Span2) -> (Vec2, Vec2) {
    match span {
        Span2::Line(line) => (
            [
                line.start[0].min(line.end[0]),
                line.start[1].min(line.end[1]),
            ],
            [
                line.start[0].max(line.end[0]),
                line.start[1].max(line.end[1]),
            ],
        ),
        Span2::Arc(arc) => {
            let r = distance(arc.start, arc.center);
            (
                [arc.center[0] - r, arc.center[1] - r],
                [arc.center[0] + r, arc.center[1] + r],
            )
        }
    }
}
fn boxes_meet(a: &(Vec2, Vec2), b: &(Vec2, Vec2), margin: f64) -> bool {
    (0..2).all(|i| a.0[i] - margin <= b.1[i] && b.0[i] - margin <= a.1[i])
}
/// Which spans may lie near a point: each span sits in every square its box touches.
struct SpanGrid {
    origin: Vec2,
    size: f64,
    columns: usize,
    rows: usize,
    cells: Vec<Vec<usize>>,
}
impl SpanGrid {
    fn new(spans: &[BoundarySpan], d: &RectDomain, tol: f64) -> Self {
        let width = (d.maximum[0] - d.minimum[0]).max(tol);
        let height = (d.maximum[1] - d.minimum[1]).max(tol);
        // About one span to a square, and never so many squares that they cost more than spans.
        let size = (width * height / spans.len().max(1) as f64).sqrt().max(tol);
        let columns = ((width / size).ceil() as usize).clamp(1, 512);
        let rows = ((height / size).ceil() as usize).clamp(1, 512);
        let size = (width / columns as f64).max(height / rows as f64);
        let mut grid = Self {
            origin: d.minimum,
            size,
            columns,
            rows,
            cells: vec![vec![]; columns * rows],
        };
        for (index, span) in spans.iter().enumerate() {
            let (low, high) = span_box(&span.geometry);
            let ([c0, r0], [c1, r1]) = (grid.square(low), grid.square(high));
            for r in r0..=r1 {
                for c in c0..=c1 {
                    grid.cells[r * columns + c].push(index);
                }
            }
        }
        grid
    }
    fn square(&self, p: Vec2) -> [usize; 2] {
        let at = |value: f64, origin: f64, count: usize| {
            (((value - origin) / self.size).floor().max(0.0) as usize).min(count - 1)
        };
        [
            at(p[0], self.origin[0], self.columns),
            at(p[1], self.origin[1], self.rows),
        ]
    }
    /// Every span whose box meets the square of half side `reach` around `p`, each once.
    fn near(&self, p: Vec2, reach: f64, seen: &mut [bool], found: &mut Vec<usize>) {
        for index in found.drain(..) {
            seen[index] = false;
        }
        let ([c0, r0], [c1, r1]) = (
            self.square([p[0] - reach, p[1] - reach]),
            self.square([p[0] + reach, p[1] + reach]),
        );
        for r in r0..=r1 {
            for c in c0..=c1 {
                for &index in &self.cells[r * self.columns + c] {
                    if !seen[index] {
                        seen[index] = true;
                        found.push(index);
                    }
                }
            }
        }
    }
}
/// A point clear of every span but the one it leaves, on a span's left. Its clearance from the
/// nearest other span matters only below the cap, so only spans that near are measured.
fn left_witness(
    loop_: &BoundaryLoop,
    spans: &[BoundarySpan],
    grid: &SpanGrid,
    tol: f64,
    scale: f64,
    predicate: impl Fn(Vec2) -> Result<bool>,
) -> Result<Vec2> {
    let mut ordered: Vec<_> = loop_.spans.iter().collect();
    ordered.sort_by(|a, b| b.geometry.length().total_cmp(&a.geometry.length()));
    let mut seen = vec![false; spans.len()];
    let mut found = vec![];
    for span in ordered {
        for f in [0.5, 0.37, 0.63] {
            let p = span.point_at(f)?;
            let mut cap = (span.geometry.length() / 8.0).min(scale * 1e-4);
            if let Span2::Arc(g) = &span.geometry {
                cap = cap.min(distance(g.start, g.center) / 8.0);
            }
            let mut nearest = scale;
            grid.near(p, 4.0 * cap, &mut seen, &mut found);
            for &other in &found {
                let d = spans[other].geometry.distance(p)?;
                if d > tol {
                    nearest = nearest.min(d);
                }
            }
            let clearance = (nearest / 4.0).min(cap);
            if clearance <= 4.0 * tol {
                continue;
            }
            let offset = clearance.min((8.0 * tol).max(scale * 1e-6));
            let t = span.tangent_at(f)?;
            let witness = [p[0] - t[1] * offset, p[1] + t[0] * offset];
            let mut clear = true;
            grid.near(witness, tol, &mut seen, &mut found);
            for &other in &found {
                if spans[other].geometry.distance(witness)? <= tol {
                    clear = false;
                    break;
                }
            }
            if clear && predicate(witness)? {
                return Ok(witness);
            }
        }
    }
    Err(SketchError::new(
        "UnresolvedInterior",
        "could not establish a strict face interior within tolerance",
    ))
}

#[derive(Clone, Debug)]
pub struct ArrangementCell {
    pub id: String,
    pub region: Arc<BoundaryRegion>,
    pub witness: Vec2,
}
#[derive(Clone, Debug)]
pub struct Contact {
    pub kind: IntersectionKind,
    pub source_ids: Vec<String>,
    pub position: Vec2,
}
#[derive(Clone, Debug)]
pub struct Arrangement {
    pub document_id: String,
    pub revision: u64,
    pub domain: RectDomain,
    pub source_ids: Vec<String>,
    pub cells: Vec<ArrangementCell>,
    pub contacts: Vec<Contact>,
    pub tolerance: f64,
    pub(crate) spans: Vec<BoundarySpan>,
    pub(crate) edge_nodes: Vec<[usize; 2]>,
    pub(crate) outgoing: Vec<Vec<usize>>,
    pub(crate) cell_halfedges: Vec<Vec<usize>>,
    pub(crate) document: Arc<Document>,
}
impl Arrangement {
    pub fn pick(&self, point: Vec2) -> Result<Option<&ArrangementCell>> {
        for x in point {
            crate::document::finite(x)?;
        }
        if point[0] < self.domain.minimum[0]
            || point[0] > self.domain.maximum[0]
            || point[1] < self.domain.minimum[1]
            || point[1] > self.domain.maximum[1]
        {
            return Ok(None);
        }
        let mut interior = None;
        for cell in &self.cells {
            let d = cell.region.evaluate(point)?;
            if d.abs() <= self.tolerance || (d < 0.0 && interior.is_some()) {
                return Err(SketchError::new(
                    "RegionAmbiguous",
                    "pick must be in a strict cell interior",
                ));
            }
            if d < 0.0 {
                interior = Some(cell);
            }
        }
        Ok(interior)
    }
}
pub fn build_arrangement(
    document: &Document,
    source_ids: Option<&[String]>,
) -> Result<Arrangement> {
    arrange(document, source_ids, None)
}
/// The arrangement an output's region is read from. Only `supported` sources keep their supports
/// and tangent rays as edges, as a picked cell needs. A closed ring's boundary is its own stretch,
/// so past it a support only cuts what it crosses. The cells are then far fewer, and whole cells of
/// `build_arrangement`, and the region they leave has the same spans in the same order.
pub fn build_output_arrangement(
    document: &Document,
    source_ids: &[String],
    supported: &BTreeSet<String>,
) -> Result<Arrangement> {
    arrange(document, Some(source_ids), Some(supported))
}
fn arrange(
    document: &Document,
    source_ids: Option<&[String]>,
    supported: Option<&BTreeSet<String>>,
) -> Result<Arrangement> {
    validate_document(document)?;
    let mut ids = source_ids.map(|x| x.to_vec()).unwrap_or_else(|| {
        document
            .entities
            .iter()
            .filter(|e| !e.construction())
            .map(|e| e.id().into())
            .collect()
    });
    ids.sort();
    if ids.windows(2).any(|x| x[0] == x[1]) {
        return Err(SketchError::new(
            "DUPLICATE_ID",
            "duplicate arrangement source",
        ));
    }
    if ids.iter().any(|id| document.entity(id).is_none()) {
        return Err(SketchError::new(
            "RegionMissing",
            "missing arrangement source",
        ));
    }
    let d = domain(&document.domain)?;
    let scale = diagonal(&d);
    let tol = length_tolerance(scale);
    let mut raw = domain_edges(&d)?;
    let mut kept = vec![Kept::Whole; raw.len()];
    for (span, keep) in source_spans(document, &ids, supported, tol)? {
        raw.push(span);
        kept.push(keep);
    }
    if raw.iter().any(|s| s.geometry.length() <= tol) {
        return Err(SketchError::new(
            "BelowTolerance",
            "clipped span below supported tolerance",
        ));
    }
    let mut cuts = vec![vec![0.0, 1.0]; raw.len()];
    let mut contacts = vec![];
    // Spans whose boxes stay apart by more than the tolerance share no point and no stretch.
    let boxes: Vec<_> = raw.iter().map(|s| span_box(&s.geometry)).collect();
    for i in 0..raw.len() {
        for j in i + 1..raw.len() {
            if !boxes_meet(&boxes[i], &boxes[j], tol) {
                continue;
            }
            let (points, kind) = match span_intersections(&raw[i], &raw[j], tol) {
                Err(error) if error.code == "UnsupportedOverlap" => {
                    if kept_apart((&raw[i], kept[i]), (&raw[j], kept[j]), tol) {
                        continue;
                    }
                    // A shared stretch: both are cut where either's kept stretch or own line
                    // ends, and of the edges both then keep along it one stays, below.
                    let mut ends = shared_ends(document, (&raw[i], kept[i]))?;
                    ends.extend(shared_ends(document, (&raw[j], kept[j]))?);
                    (ends, IntersectionKind::Point)
                }
                result => result?,
            };
            for p in points {
                if let Some(t) = parameter(&raw[i], p, tol)? {
                    cuts[i].push(t);
                }
                if let Some(t) = parameter(&raw[j], p, tol)? {
                    cuts[j].push(t);
                }
                if kind == IntersectionKind::Tangent {
                    contacts.push(Contact {
                        kind,
                        source_ids: [raw[i].source_id.clone(), raw[j].source_id.clone()]
                            .into_iter()
                            .flatten()
                            .collect(),
                        position: p,
                    });
                }
            }
        }
    }
    let mut spans = vec![];
    for ((s, cuts), keep) in raw.iter().zip(cuts).zip(&kept) {
        for pair in unique_cuts(cuts, tol / s.geometry.length()).windows(2) {
            if (pair[1] - pair[0]) * s.geometry.length() > tol
                && keep.holds(s, (pair[0] + pair[1]) * 0.5)?
            {
                spans.push(s.trimmed(pair[0], pair[1])?);
            }
        }
    }
    let mut vertices: Vec<Vec2> = vec![];
    let mut nodes = vec![];
    // Vertices by square of side `tol`: one within `tol` of a point lies in its square or next.
    let square = |p: Vec2| ((p[0] / tol).floor() as i64, (p[1] / tol).floor() as i64);
    let mut placed: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for s in &spans {
        let mut pair = [0; 2];
        for (axis, p) in [s.geometry.start(), s.geometry.end()]
            .into_iter()
            .enumerate()
        {
            let (x, y) = square(p);
            let mut matches = vec![];
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for &i in placed.get(&(x + dx, y + dy)).into_iter().flatten() {
                        if distance(p, vertices[i]) <= tol {
                            matches.push(i);
                        }
                    }
                }
            }
            matches.sort_unstable();
            if matches.len() > 1 {
                return Err(SketchError::new(
                    "UnresolvedVertex",
                    "distinct events are closer than geometric tolerance",
                ));
            }
            pair[axis] = if let Some(i) = matches.first() {
                *i
            } else {
                vertices.push(p);
                placed.entry((x, y)).or_default().push(vertices.len() - 1);
                vertices.len() - 1
            };
        }
        if pair[0] == pair[1] {
            return Err(SketchError::new(
                "UnresolvedVertex",
                "nonzero span collapsed to one vertex",
            ));
        }
        nodes.push(pair);
    }
    // Sources sharing a stretch each keep an edge along it, and one stays: the source that draws
    // it, the first by id among several. Where none draws it, the first in raw order, the domain's
    // edges before the sources by id.
    let mut along: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    let mut shared = vec![false; spans.len()];
    for (index, pair) in nodes.iter().enumerate() {
        let earlier = along
            .entry([pair[0].min(pair[1]), pair[0].max(pair[1])])
            .or_default();
        let mut same = None;
        for (slot, &first) in earlier.iter().enumerate() {
            if same_stretch(&spans[first].geometry, &spans[index].geometry, tol)? {
                same = Some(slot);
                break;
            }
        }
        match same {
            None => earlier.push(index),
            Some(slot) => {
                let first = earlier[slot];
                if drawn(document, &spans[index])? && !drawn(document, &spans[first])? {
                    shared[first] = true;
                    earlier[slot] = index;
                } else {
                    shared[index] = true;
                }
            }
        }
    }
    if shared.contains(&true) {
        let mut flags = shared.iter();
        spans.retain(|_| !flags.next().copied().unwrap_or(false));
        let mut flags = shared.iter();
        nodes.retain(|_| !flags.next().copied().unwrap_or(false));
    }
    let mut outgoing = vec![vec![]; vertices.len()];
    for edge in 0..2 * spans.len() {
        outgoing[origin(&nodes, edge)].push(edge);
    }
    for edges in &mut outgoing {
        let mut keyed = vec![];
        for &edge in edges.iter() {
            let s = oriented(&spans, edge);
            let t = s.tangent_at(0.0)?;
            let mut angle = t[1].atan2(t[0]).rem_euclid(TAU);
            if angle.min(TAU - angle) < 1e-9 {
                angle = 0.0;
            }
            keyed.push(((angle * 1e9).round() as i64, s.curvature(), edge));
        }
        keyed.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then(a.2.cmp(&b.2))
        });
        *edges = keyed.into_iter().map(|x| x.2).collect();
    }
    let walks = walk_boundaries(&nodes, &outgoing, &(0..2 * spans.len()).collect())?;
    let area_tol = (tol * tol).max(64.0 * f64::EPSILON * scale * scale);
    let mut positives = vec![];
    let mut negatives = vec![];
    for walk in walks {
        let loop_ = BoundaryLoop::new(walk.iter().map(|&e| oriented(&spans, e)).collect())?;
        if loop_.signed_area().abs() <= area_tol {
            return Err(SketchError::new(
                "BelowTolerance",
                "non-bridge face has unresolved area",
            ));
        }
        if loop_.signed_area() > 0.0 {
            positives.push((loop_, walk));
        } else {
            negatives.push((loop_, walk));
        }
    }
    let grid = SpanGrid::new(&spans, &d, tol);
    // A loop holds no point outside the box of its spans.
    let outer_boxes: Vec<_> = positives
        .iter()
        .map(|(outer, _)| {
            let mut low = [f64::INFINITY; 2];
            let mut high = [f64::NEG_INFINITY; 2];
            for span in &outer.spans {
                let (a, b) = span_box(&span.geometry);
                for i in 0..2 {
                    low[i] = low[i].min(a[i]);
                    high[i] = high[i].max(b[i]);
                }
            }
            (low, high)
        })
        .collect();
    let mut holes: Vec<Vec<(BoundaryLoop, Vec<usize>)>> = vec![vec![]; positives.len()];
    for (loop_, walk) in negatives {
        let witness = left_witness(&loop_, &spans, &grid, tol, scale, |_| Ok(true))?;
        let mut owner = None;
        for (i, (outer, _)) in positives.iter().enumerate() {
            if boxes_meet(&outer_boxes[i], &(witness, witness), 0.0)
                && outer.contains(witness)?
                && owner.is_none_or(|j: usize| outer.signed_area() < positives[j].0.signed_area())
            {
                owner = Some(i);
            }
        }
        if let Some(i) = owner {
            holes[i].push((loop_, walk));
        }
    }
    let mut cells = vec![];
    let mut cell_halfedges = vec![];
    for (i, ((outer, walk), inner)) in positives.into_iter().zip(holes).enumerate() {
        let mut loops = vec![outer.clone()];
        loops.extend(inner.iter().map(|x| x.0.clone()));
        let region = Arc::new(BoundaryRegion::new(loops, format!("cell:{i}"))?);
        let witness = left_witness(&outer, &spans, &grid, tol, scale, |p| {
            Ok(region.evaluate(p)? < -tol)
        })?;
        cells.push(ArrangementCell {
            id: format!("{}:{}:cell:{i}", document.id, document.revision),
            region,
            witness,
        });
        let mut edges = walk;
        edges.extend(inner.into_iter().flat_map(|x| x.1));
        cell_halfedges.push(edges);
    }
    let area = (d.maximum[0] - d.minimum[0]) * (d.maximum[1] - d.minimum[1]);
    let sum: f64 = cells.iter().map(|c| c.region.area()).sum();
    if (sum - area).abs() > area_tol.max(1e-9 * area.abs()) {
        return Err(SketchError::new(
            "InvalidPartition",
            "analytic faces do not partition domain",
        ));
    }
    Ok(Arrangement {
        document_id: document.id.clone(),
        revision: document.revision,
        domain: d,
        source_ids: ids,
        cells,
        contacts,
        tolerance: tol,
        spans,
        edge_nodes: nodes,
        outgoing,
        cell_halfedges,
        document: Arc::new(document.clone()),
    })
}
pub fn region_from_cells(
    arrangement: &Arrangement,
    cells: &[&ArrangementCell],
    operation_id: &str,
) -> Result<BoundaryRegion> {
    if cells.iter().any(|candidate| {
        !arrangement
            .cells
            .iter()
            .any(|owned| std::ptr::eq(owned, *candidate))
    }) {
        return Err(SketchError::new(
            "StaleCell",
            "region cells belong to another arrangement",
        ));
    }
    let mut allowed = BTreeSet::new();
    for (i, cell) in arrangement.cells.iter().enumerate() {
        if cells.iter().any(|candidate| std::ptr::eq(cell, *candidate)) {
            allowed.extend(arrangement.cell_halfedges[i].iter().copied());
        }
    }
    let exposed = allowed
        .iter()
        .copied()
        .filter(|e| !allowed.contains(&(e ^ 1)))
        .collect();
    let mut loops = vec![];
    for walk in walk_boundaries(&arrangement.edge_nodes, &arrangement.outgoing, &exposed)? {
        loops.push(BoundaryLoop::new(
            walk.into_iter()
                .map(|e| oriented(&arrangement.spans, e))
                .collect(),
        )?);
    }
    Ok(BoundaryRegion::new(loops, operation_id.into())?)
}
