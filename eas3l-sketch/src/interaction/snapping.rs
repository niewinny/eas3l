use super::selection::{Exposure, Shown};
use super::*;
use crate::compiler::CompiledProfile;
use crate::document::{source_geometry, SourceGeometry};
use crate::faces::face_centers;
use crate::topology::parameter;
use eas3l_model::sketch::Domain;
use eas3l_sdf::field2::{
    circle_circle, length_tolerance, line_circle, line_line, Arc2, Circle2, Segment2, Span2,
};
use std::collections::HashMap;
use std::f64::consts::TAU;

/// The sketch's origin as a snap target: the `datum` a candidate at it refers to. Named in
/// `exclude_ids`, it offers nothing.
pub const SKETCH_ORIGIN: &str = "sketch_origin";
/// The sketch's two axes as snap targets, the lines through its origin along the drawing X
/// and Y: the `datum` a candidate on one refers to, with the subpart `x_axis` or `y_axis`.
/// Named in `exclude_ids`, they offer nothing.
pub const SKETCH_AXES: &str = "sketch_axes";

pub fn line_interval(
    origin: [f64; 2],
    direction: [f64; 2],
    domain: &Domain,
    mut lower: f64,
    mut upper: f64,
) -> Option<[f64; 2]> {
    for i in 0..2 {
        if direction[i] == 0.0 {
            if origin[i] < domain.minimum[i] || origin[i] > domain.maximum[i] {
                return None;
            }
        } else {
            let a = (domain.minimum[i] - origin[i]) / direction[i];
            let b = (domain.maximum[i] - origin[i]) / direction[i];
            lower = lower.max(a.min(b));
            upper = upper.min(a.max(b));
            if upper < lower {
                return None;
            }
        }
    }
    Some([lower, upper])
}
fn line_point(origin: [f64; 2], direction: [f64; 2], interval: [f64; 2], t: f64) -> [f64; 2] {
    std::array::from_fn(|i| {
        origin[i] + direction[i] * (interval[0] + t * (interval[1] - interval[0]))
    })
}

pub(super) fn closest_screen(
    curve: impl Fn(f64) -> Result<[f64; 2]>,
    project: &Projection,
    pointer: [f64; 2],
    periodic: bool,
) -> Result<Option<([f64; 2], f64)>> {
    let measure = |t: f64| -> Result<([f64; 2], f64)> {
        let t = if periodic {
            t.rem_euclid(1.0)
        } else {
            t.clamp(0.0, 1.0)
        };
        let p = curve(t)?;
        Ok((
            p,
            project
                .project(p)
                .map_or(f64::INFINITY, |q| distance(q, pointer)),
        ))
    };
    let steps = if periodic { 64 } else { 24 };
    let mut samples = vec![];
    for i in 0..=steps {
        samples.push(measure(i as f64 / steps as f64)?);
    }
    let mut best = samples
        .iter()
        .copied()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("sample endpoints");
    if !best.1.is_finite() {
        return Ok(None);
    }
    // Refine every sampled local minimum. Positions always lie on the analytic
    // source; this is parameter bracketing, never a polygon distance oracle.
    for i in 0..=steps {
        if i > 0 && samples[i].1 > samples[i - 1].1 || i < steps && samples[i].1 > samples[i + 1].1
        {
            continue;
        }
        let t = i as f64 / steps as f64;
        let mut lower = t - 1.0 / steps as f64;
        let mut upper = t + 1.0 / steps as f64;
        if !periodic {
            lower = lower.max(0.0);
            upper = upper.min(1.0);
        }
        let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
        let mut left = upper - ratio * (upper - lower);
        let mut right = lower + ratio * (upper - lower);
        for _ in 0..48 {
            if measure(left)?.1 <= measure(right)?.1 {
                upper = right;
                right = left;
                left = upper - ratio * (upper - lower);
            } else {
                lower = left;
                left = right;
                right = lower + ratio * (upper - lower);
            }
        }
        for position in [left, right, (lower + upper) / 2.0] {
            let candidate = measure(position)?;
            if candidate.1 < best.1 {
                best = candidate;
            }
        }
    }
    Ok(Some(best))
}

/// The point of these spans nearest the pointer on screen, and how far it is.
pub(super) fn closest_on_spans(
    spans: &[Span2],
    project: &Projection,
    pointer: [f64; 2],
) -> Result<Option<([f64; 2], f64)>> {
    let mut nearest: Option<([f64; 2], f64)> = None;
    for span in spans {
        let found = closest_screen(|t| numeric(span.point_at(t)), project, pointer, false)?;
        if let Some(found) = found {
            if nearest.is_none_or(|best| found.1 < best.1) {
                nearest = Some(found);
            }
        }
    }
    Ok(nearest)
}

/// Whether this point of a source's own curve is drawn.
fn shows(shown: Shown, p: [f64; 2], tolerance: f64) -> Result<bool> {
    match shown {
        Shown::Whole => Ok(true),
        Shown::Spans(spans) => {
            for span in spans {
                if parameter(span, p, tolerance)?.is_some() {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Shown::Outline(outline, id) => outline.shows(id, p, tolerance),
    }
}

/// Whether this point of a line's support lies between the line's own ends.
fn on_own_segment(line: &Segment2, p: [f64; 2], tolerance: f64) -> bool {
    let d = line.direction();
    let t = (p[0] - line.start[0]) * d[0] + (p[1] - line.start[1]) * d[1];
    t >= -tolerance && t <= line.length() + tolerance
}

/// The ends of the circle's diameter through `p`, nearer first and numbered so, or none
/// when `p` is at the centre and every diameter runs through it.
fn diameter_ends(
    center: [f64; 2],
    radius: f64,
    p: [f64; 2],
    tolerance: f64,
) -> impl Iterator<Item = (usize, [f64; 2])> {
    let delta = [p[0] - center[0], p[1] - center[1]];
    let d = delta[0].hypot(delta[1]);
    let ends = (d > tolerance).then(|| {
        [1.0, -1.0].map(|side| {
            let scale = side * radius / d;
            [center[0] + delta[0] * scale, center[1] + delta[1] * scale]
        })
    });
    ends.into_iter().flatten().enumerate()
}

#[derive(Clone)]
struct IntersectionCurve<'a> {
    reference: SelectionRef,
    geometry: SourceGeometry,
    line_range: Option<[f64; 2]>,
    /// What is drawn of the source this is the curve of. A tangent ray is a guide: whole.
    shown: Shown<'a>,
    tolerance: f64,
}
impl IntersectionCurve<'_> {
    fn contains(&self, p: [f64; 2]) -> Result<bool> {
        match &self.geometry {
            SourceGeometry::Circle(_) => shows(self.shown, p, self.tolerance),
            SourceGeometry::Arc(a) => {
                Ok(numeric(a.contains_point(p))? && shows(self.shown, p, self.tolerance)?)
            }
            SourceGeometry::Line(a) => {
                let d = a.direction();
                let t = (p[0] - a.start[0]) * d[0] + (p[1] - a.start[1]) * d[1];
                let range = self.line_range.expect("line range");
                let tolerance = 1e-9 * a.length().max(1.0);
                if t < range[0] - tolerance || t > range[1] + tolerance {
                    return Ok(false);
                }
                // Past the line's own ends is its guide, which is drawn.
                Ok(!on_own_segment(a, p, self.tolerance) || shows(self.shown, p, self.tolerance)?)
            }
        }
    }
    /// Whether `p`, a point of this curve, lies on its source's drawn edge, not on a guide
    /// or on the support past the edge's ends.
    fn on_edge(&self, p: [f64; 2]) -> Result<bool> {
        Ok(match (self.reference.subpart.as_str(), &self.geometry) {
            // A sketch axis is a line all the way along.
            ("line_segment" | "arc_span" | "circle" | "x_axis" | "y_axis", _) => true,
            ("support_line", SourceGeometry::Line(line)) => {
                on_own_segment(line, p, self.tolerance) && shows(self.shown, p, self.tolerance)?
            }
            _ => false,
        })
    }
    fn circle(&self) -> Result<Circle2> {
        match &self.geometry {
            SourceGeometry::Circle(c) => Ok(*c),
            SourceGeometry::Arc(a) => numeric(Circle2::new(a.center, a.radius())),
            _ => Err(SketchError::new(
                "INVALID_GEOMETRY",
                "not a circular support",
            )),
        }
    }
}
fn intersections(a: &IntersectionCurve, b: &IntersectionCurve) -> Result<Vec<[f64; 2]>> {
    let result = match (&a.geometry, &b.geometry) {
        (SourceGeometry::Line(a), SourceGeometry::Line(b)) => numeric(line_line(a, b))?,
        (SourceGeometry::Line(line), _) => numeric(line_circle(line, &b.circle()?))?,
        (_, SourceGeometry::Line(line)) => numeric(line_circle(line, &a.circle()?))?,
        _ => numeric(circle_circle(&a.circle()?, &b.circle()?))?,
    };
    let mut points = vec![];
    for p in result.points {
        if a.contains(p)? && b.contains(p)? {
            points.push(p);
        }
    }
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    Ok(points)
}
struct Collector<'a> {
    document: &'a Document,
    project: &'a Projection,
    pointer: [f64; 2],
    settings: &'a SnapSettings,
    allowed: BTreeSet<SnapKind>,
    acquired: Option<&'a SnapCandidate>,
    candidates: Vec<SnapCandidate>,
    /// Each candidate's rank, see `rank`.
    ranks: Vec<u8>,
}
impl Collector<'_> {
    /// Offers a target, if it is in reach; returns whether it was.
    fn add(
        &mut self,
        kind: SnapKind,
        position: [f64; 2],
        reference: SelectionRef,
        point_id: Option<String>,
        relation: Option<&str>,
        secondary: Option<SelectionRef>,
        branch_hint: Option<[f64; 2]>,
        solution: usize,
        measured: Option<f64>,
    ) -> bool {
        if !self.allowed.contains(&kind) {
            return false;
        }
        let Some(screen) = self.project.project(position) else {
            return false;
        };
        let distance = measured.unwrap_or_else(|| distance(screen, self.pointer));
        let candidate = SnapCandidate {
            kind,
            position,
            reference,
            distance_px: distance,
            document_id: self.document.id.clone(),
            revision: self.document.revision,
            point_id,
            relation: relation.map(str::to_string),
            secondary_reference: secondary,
            branch_hint,
            solution,
        };
        let retained = self.acquired.is_some_and(|c| {
            c.document_id == self.document.id
                && c.revision == self.document.revision
                && c.key() == candidate.key()
        });
        // Grid steps cover the whole plane: even a coarse grid must offer its nearest
        // point outside the geometry acquisition radius.
        let offered = distance.is_finite()
            && (kind == SnapKind::Grid || distance <= self.settings.reach(kind, retained));
        if offered {
            self.candidates.push(candidate);
            self.ranks.push(rank(kind));
        }
        offered
    }
    fn curve(
        &mut self,
        kind: SnapKind,
        curve: impl Fn(f64) -> Result<[f64; 2]>,
        reference: SelectionRef,
        relation: &str,
        periodic: bool,
    ) -> Result<()> {
        self.curve_where(kind, curve, reference, relation, periodic, |_| Ok(true))
    }
    /// A curve's nearest point, as long as `keep` says that point is drawn.
    fn curve_where(
        &mut self,
        kind: SnapKind,
        curve: impl Fn(f64) -> Result<[f64; 2]>,
        reference: SelectionRef,
        relation: &str,
        periodic: bool,
        keep: impl Fn([f64; 2]) -> Result<bool>,
    ) -> Result<()> {
        if self.allowed.contains(&kind) {
            if let Some((p, d)) = closest_screen(curve, self.project, self.pointer, periodic)? {
                if keep(p)? {
                    self.add(
                        kind,
                        p,
                        reference,
                        None,
                        Some(relation),
                        None,
                        None,
                        0,
                        Some(d),
                    );
                }
            }
        }
        Ok(())
    }
    /// What a source's own curve offers: what of it is drawn. All of it; or what a Boolean
    /// left of it; or, on a smooth output, where the outline runs along it.
    #[allow(clippy::too_many_arguments)]
    fn own_curve(
        &mut self,
        kind: SnapKind,
        shown: Shown,
        curve: impl Fn(f64) -> Result<[f64; 2]>,
        reference: SelectionRef,
        relation: &str,
        periodic: bool,
        tolerance: f64,
    ) -> Result<()> {
        let spans = match shown {
            Shown::Whole => return self.curve(kind, curve, reference, relation, periodic),
            Shown::Outline(..) => {
                return self.curve_where(kind, curve, reference, relation, periodic, |p| {
                    shows(shown, p, tolerance)
                })
            }
            Shown::Spans(spans) => spans,
        };
        if self.allowed.contains(&kind) {
            let spans: Vec<Span2> = spans.iter().map(|span| span.geometry).collect();
            if let Some((p, d)) = closest_on_spans(&spans, self.project, self.pointer)? {
                self.add(
                    kind,
                    p,
                    reference,
                    None,
                    Some(relation),
                    None,
                    None,
                    0,
                    Some(d),
                );
            }
        }
        Ok(())
    }
}
/// Which targets come first. A target in reach comes before every target of a later rank,
/// however much nearer the cursor that one is: a vertex on an edge is never nearer than the
/// edge itself, and would otherwise never win. Within a rank the nearest comes first.
///
/// Vertices first, then the points an edge offers (square to it or tangent to it from the
/// last placed point, its midpoint), then the drawn edges themselves, then centres, then
/// where guide lines cross, then the guide lines and the sketch's own axes (`AXIS_LINE`), then
/// an axis a guide lies along (`AXIS_BEHIND_A_GUIDE`), then the grid, which is a fallback.
fn rank(kind: SnapKind) -> u8 {
    match kind {
        SnapKind::Point => 0,
        SnapKind::Perpendicular | SnapKind::Tangent => 1,
        SnapKind::Midpoint => 2,
        // EDGE_CROSSING is 3.
        SnapKind::Segment | SnapKind::Arc | SnapKind::Circle => 4,
        SnapKind::Center => 5,
        SnapKind::Intersection => 6,
        SnapKind::Extension | SnapKind::Support | SnapKind::Guide => 7,
        SnapKind::Grid => 9,
    }
}
/// A crossing on a drawn edge is a point of that edge: it comes before the edge, as a
/// midpoint does, or it would never win over it.
const EDGE_CROSSING: u8 = 3;
/// A place along one of the sketch's own axes. An axis is a line of the plane, not a drawn
/// edge: it ranks with the guide lines, so the last placed point's level and plumb guides
/// and every point's guides hold beside it, and the nearest line has the cursor.
const AXIS_LINE: u8 = 7;
/// A guide that lies along an axis stands for it: the level guide of a last point on the
/// axis, a point's dashed guide, the dashed rest of a line drawn along it. The two are one
/// line, but each measures the cursor's distance its own way, so which is nearer says
/// nothing: the axis waits behind the guide lines there.
const AXIS_BEHIND_A_GUIDE: u8 = 8;

fn priority(kind: SnapKind) -> u8 {
    match kind {
        SnapKind::Point => 0,
        SnapKind::Center => 1,
        SnapKind::Intersection => 2,
        SnapKind::Midpoint => 3,
        SnapKind::Perpendicular | SnapKind::Tangent => 4,
        SnapKind::Arc | SnapKind::Circle | SnapKind::Segment => 5,
        SnapKind::Extension => 6,
        SnapKind::Support => 7,
        SnapKind::Guide => 8,
        SnapKind::Grid => 9,
    }
}

pub fn query_snaps(
    document: &Document,
    pointer_local: [f64; 2],
    project: &Projection,
    pointer_screen: Option<[f64; 2]>,
    settings: &SnapSettings,
    allowed_kinds: Option<&BTreeSet<SnapKind>>,
    exclude_ids: &[String],
    acquired: Option<&SnapCandidate>,
    anchor: Option<[f64; 2]>,
) -> Result<Vec<SnapCandidate>> {
    query_drawn_snaps(
        document,
        None,
        &[],
        pointer_local,
        project,
        pointer_screen,
        settings,
        allowed_kinds,
        exclude_ids,
        &[],
        acquired,
        anchor,
        None,
    )
}

/// `query_snaps` over what is drawn. A stretch a Boolean cut away from a source of `profile`
/// draws nothing, so it offers no line, midpoint, intersection or tangent. Its points still draw,
/// and so do its guide past the source's ends, so those still offer themselves.
///
/// Every point offers a guide along each drawing axis, as `point_guides` draws them, and
/// their crossings with each other and with edges and guides are intersections.
///
/// The sketch's origin is a vertex and its two axes are lines, see `SKETCH_ORIGIN` and
/// `SKETCH_AXES`: an axis offers the point along it, where it crosses an edge or a guide, and
/// the foot of the perpendicular from the anchor. With the grid allowed, the point along an
/// axis is the grid's nearest one on it.
///
/// With an `anchor`, the point a drawing goes on from, each drawn edge also offers where a
/// line from the anchor would meet it square, and each circle or arc where such a line would
/// touch it.
///
/// Guides, supports and their crossings reach to `domain`, or to the document's own. A host
/// drawing an edit in progress passes the domain that edit has grown to, which is the one its
/// guides are drawn to, while the snap still belongs to `document` and its revision.
///
/// Each profile in `faces`, a closed shape's own, offers the centre of each of its faces,
/// unless a point is there already. A face with an excluded or stretched source offers
/// nothing: a move carries or reshapes it, and its centre is where it was.
///
/// An excluded source leaves out its points too. A source in `stretched_ids` is one a move
/// reshapes without carrying it whole: it offers nothing and covers no point's guide, being
/// where it was and not where it goes, but its points stay targets unless excluded.
#[allow(clippy::too_many_arguments)]
pub fn query_drawn_snaps(
    document: &Document,
    profile: Option<&CompiledProfile>,
    faces: &[&CompiledProfile],
    pointer_local: [f64; 2],
    project: &Projection,
    pointer_screen: Option<[f64; 2]>,
    settings: &SnapSettings,
    allowed_kinds: Option<&BTreeSet<SnapKind>>,
    exclude_ids: &[String],
    stretched_ids: &[String],
    acquired: Option<&SnapCandidate>,
    anchor: Option<[f64; 2]>,
    domain: Option<&Domain>,
) -> Result<Vec<SnapCandidate>> {
    finite(pointer_local)?;
    settings.validate()?;
    if let Some(p) = anchor {
        finite(p)?;
    }
    if let Some(d) = domain {
        crate::document::domain(d)?;
    }
    let guide_domain = domain.unwrap_or(&document.domain);
    let pointer = pointer_screen.or_else(|| project.project(pointer_local));
    let Some(pointer) = pointer else {
        return Ok(vec![]);
    };
    finite(pointer)?;
    let allowed = allowed_kinds.map_or_else(
        || settings.enabled_kinds.clone(),
        |k| settings.enabled_kinds.intersection(k).copied().collect(),
    );
    if allowed.is_empty() {
        return Ok(vec![]);
    }
    let exposed = Exposure::of(profile);
    let tolerance = length_tolerance(distance(document.domain.minimum, document.domain.maximum));
    let excluded: BTreeSet<_> = exclude_ids.iter().map(String::as_str).collect();
    let mut excluded_points = excluded.clone();
    // Sources that offer nothing: the excluded and the stretched.
    let mut silent = excluded.clone();
    silent.extend(stretched_ids.iter().map(String::as_str));
    let mut centers = BTreeSet::new();
    let mut endpoints = BTreeSet::new();
    for e in &document.entities {
        if excluded.contains(e.id()) {
            excluded_points.extend(e.point_ids());
        }
        match e {
            Entity::Circle { center, .. } => {
                centers.insert(center.as_str());
            }
            Entity::Arc {
                start, end, center, ..
            } => {
                centers.insert(center.as_str());
                endpoints.extend([start.as_str(), end.as_str()]);
            }
            Entity::Line { start, end, .. } => {
                endpoints.extend([start.as_str(), end.as_str()]);
            }
        }
    }
    let mut collect = Collector {
        document,
        project,
        pointer,
        settings,
        allowed,
        acquired,
        candidates: vec![],
        ranks: vec![],
    };
    let need_intersections = collect.allowed.contains(&SnapKind::Intersection);
    let mut intersection_curves = vec![];
    let mut points: Vec<_> = document.points.iter().collect();
    points.sort_by_key(|p| p.id.as_str());
    for p in points {
        if excluded_points.contains(p.id.as_str()) {
            continue;
        }
        let center = centers.contains(p.id.as_str()) && !endpoints.contains(p.id.as_str());
        let kind = if center {
            SnapKind::Center
        } else {
            SnapKind::Point
        };
        collect.add(
            kind,
            p.position,
            SelectionRef::new("point", &p.id, if center { "center" } else { "" }),
            Some(p.id.clone()),
            None,
            None,
            None,
            0,
            None,
        );
    }
    if collect.allowed.contains(&SnapKind::Center) {
        let reach = settings.point_release_px;
        for face in faces {
            if face
                .source_ids
                .iter()
                .any(|id| silent.contains(id.as_str()))
            {
                continue;
            }
            for (key, center) in face_centers(face)? {
                let near = project
                    .project(center)
                    .is_some_and(|screen| distance(screen, pointer) <= reach);
                if near
                    && !document
                        .points
                        .iter()
                        .any(|p| distance(p.position, center) <= tolerance)
                {
                    collect.add(
                        SnapKind::Center,
                        center,
                        SelectionRef::new("operation", &face.output_id, &key),
                        None,
                        Some("face_center"),
                        None,
                        None,
                        0,
                        None,
                    );
                }
            }
        }
    }
    let mut entities: Vec<_> = document
        .entities
        .iter()
        .filter(|e| !silent.contains(e.id()))
        .collect();
    entities.sort_by_key(|e| e.id());
    for entity in entities {
        let id = entity.id();
        let geometry = source_geometry(document, id)?;
        let shown = exposed.shown(id);
        match &geometry {
            SourceGeometry::Line(line) => {
                let midpoint = numeric(line.point_at(0.5))?;
                if shows(shown, midpoint, tolerance)? {
                    collect.add(
                        SnapKind::Midpoint,
                        midpoint,
                        SelectionRef::new("entity", id, "midpoint"),
                        None,
                        Some("midpoint"),
                        None,
                        None,
                        0,
                        None,
                    );
                }
                collect.own_curve(
                    SnapKind::Segment,
                    shown,
                    |t| numeric(line.point_at(t)),
                    SelectionRef::new("entity", id, "line_segment"),
                    "point_on_segment",
                    false,
                    tolerance,
                )?;
                if [
                    SnapKind::Support,
                    SnapKind::Extension,
                    SnapKind::Intersection,
                ]
                .iter()
                .any(|k| collect.allowed.contains(k))
                {
                    if let Some(interval) = line_interval(
                        line.start,
                        line.direction(),
                        guide_domain,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                    ) {
                        collect.curve_where(
                            SnapKind::Support,
                            |t| Ok(line_point(line.start, line.direction(), interval, t)),
                            SelectionRef::new("entity", id, "support_line"),
                            "point_on_support",
                            false,
                            |p| {
                                Ok(!on_own_segment(line, p, tolerance)
                                    || shows(shown, p, tolerance)?)
                            },
                        )?;
                        let extend = matches!(entity,Entity::Line{extension,..}if extension=="infinite_support");
                        if extend {
                            for (side, span) in [
                                ("start_extension", [interval[0], interval[1].min(0.0)]),
                                (
                                    "end_extension",
                                    [interval[0].max(line.length()), interval[1]],
                                ),
                            ] {
                                if span[0] < span[1] {
                                    collect.curve(
                                        SnapKind::Extension,
                                        |t| Ok(line_point(line.start, line.direction(), span, t)),
                                        SelectionRef::new("entity", id, side),
                                        "point_on_support",
                                        false,
                                    )?;
                                }
                            }
                        }
                        if need_intersections {
                            intersection_curves.push(IntersectionCurve {
                                reference: SelectionRef::new(
                                    "entity",
                                    id,
                                    if extend {
                                        "support_line"
                                    } else {
                                        "line_segment"
                                    },
                                ),
                                geometry: geometry.clone(),
                                line_range: Some(if extend {
                                    interval
                                } else {
                                    [0.0, line.length()]
                                }),
                                shown,
                                tolerance,
                            });
                        }
                    }
                }
            }
            SourceGeometry::Arc(arc) => {
                collect.own_curve(
                    SnapKind::Arc,
                    shown,
                    |t| numeric(arc.point_at(t)),
                    SelectionRef::new("entity", id, "arc_span"),
                    "point_on_arc",
                    false,
                    tolerance,
                )?;
                let circle = numeric(Circle2::new(arc.center, arc.radius()))?;
                collect.curve_where(
                    SnapKind::Support,
                    |t| numeric(circle.point_at(t * TAU)),
                    SelectionRef::new("entity", id, "support_circle"),
                    "point_on_circle",
                    true,
                    |p| Ok(!numeric(arc.contains_point(p))? || shows(shown, p, tolerance)?),
                )?;
                if need_intersections {
                    intersection_curves.push(IntersectionCurve {
                        reference: SelectionRef::new("entity", id, "arc_span"),
                        geometry: geometry.clone(),
                        line_range: None,
                        shown,
                        tolerance,
                    });
                }
                if matches!(entity,Entity::Arc{extension,..}if extension=="tangent_rays")
                    && (need_intersections || collect.allowed.contains(&SnapKind::Extension))
                {
                    for (side, ray) in ["start_extension", "end_extension"]
                        .into_iter()
                        .zip(numeric(arc.tangent_extensions())?)
                    {
                        if let Some(interval) = line_interval(
                            ray.origin,
                            ray.direction,
                            guide_domain,
                            0.0,
                            f64::INFINITY,
                        ) {
                            collect.curve(
                                SnapKind::Extension,
                                |t| Ok(line_point(ray.origin, ray.direction, interval, t)),
                                SelectionRef::new("entity", id, side),
                                "point_on_extension",
                                false,
                            )?;
                            if need_intersections {
                                let length =
                                    distance(guide_domain.minimum, guide_domain.maximum).max(1.0);
                                let end = [
                                    ray.origin[0] + ray.direction[0] * length,
                                    ray.origin[1] + ray.direction[1] * length,
                                ];
                                intersection_curves.push(IntersectionCurve {
                                    reference: SelectionRef::new("entity", id, side),
                                    geometry: SourceGeometry::Line(numeric(Segment2::new(
                                        ray.origin, end,
                                    ))?),
                                    line_range: Some(interval),
                                    shown: Shown::Whole,
                                    tolerance,
                                });
                            }
                        }
                    }
                }
            }
            SourceGeometry::Circle(circle) => {
                collect.own_curve(
                    SnapKind::Circle,
                    shown,
                    |t| numeric(circle.point_at(t * TAU)),
                    SelectionRef::new("entity", id, "circle"),
                    "point_on_circle",
                    true,
                    tolerance,
                )?;
                if need_intersections {
                    intersection_curves.push(IntersectionCurve {
                        reference: SelectionRef::new("entity", id, "circle"),
                        geometry: geometry.clone(),
                        line_range: None,
                        shown,
                        tolerance,
                    });
                }
            }
        }
        if let Some(anchor) = anchor {
            if collect.allowed.contains(&SnapKind::Tangent) {
                let circle = match &geometry {
                    SourceGeometry::Circle(c) => Some(*c),
                    SourceGeometry::Arc(a) => Some(numeric(Circle2::new(a.center, a.radius()))?),
                    _ => None,
                };
                if let Some(circle) = circle {
                    let delta = [anchor[0] - circle.center[0], anchor[1] - circle.center[1]];
                    let d = delta[0].hypot(delta[1]);
                    if d > circle.radius {
                        let angle = delta[1].atan2(delta[0]);
                        let offset = (circle.radius / d).acos();
                        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
                            let position = numeric(circle.point_at(angle + sign * offset))?;
                            let is_arc = matches!(geometry, SourceGeometry::Arc(_));
                            let inside = match &geometry {
                                SourceGeometry::Arc(a) => numeric(a.contains_point(position))?,
                                _ => true,
                            };
                            if inside && shows(shown, position, tolerance)? {
                                collect.add(
                                    SnapKind::Tangent,
                                    position,
                                    SelectionRef::new(
                                        "entity",
                                        id,
                                        if is_arc { "arc_span" } else { "circle" },
                                    ),
                                    None,
                                    Some("tangent"),
                                    None,
                                    Some(position),
                                    index,
                                    None,
                                );
                            }
                        }
                    }
                }
            }
            if collect.allowed.contains(&SnapKind::Perpendicular) {
                // Where a line from the anchor meets the drawn edge square: on a line, the
                // foot of the perpendicular; on a circle or an arc, either end of the diameter
                // the anchor lies on. A foot at the anchor itself would draw nothing.
                let (subpart, feet): (&str, Vec<(usize, [f64; 2])>) = match &geometry {
                    SourceGeometry::Line(line) => {
                        let d = line.direction();
                        let t =
                            (anchor[0] - line.start[0]) * d[0] + (anchor[1] - line.start[1]) * d[1];
                        let foot = [line.start[0] + d[0] * t, line.start[1] + d[1] * t];
                        let on = on_own_segment(line, foot, tolerance);
                        ("line_segment", if on { vec![(0, foot)] } else { vec![] })
                    }
                    SourceGeometry::Arc(a) => {
                        let mut feet = vec![];
                        for (index, foot) in diameter_ends(a.center, a.radius(), anchor, tolerance)
                        {
                            if numeric(a.contains_point(foot))? {
                                feet.push((index, foot));
                            }
                        }
                        ("arc_span", feet)
                    }
                    SourceGeometry::Circle(c) => (
                        "circle",
                        diameter_ends(c.center, c.radius, anchor, tolerance).collect(),
                    ),
                };
                for (index, foot) in feet {
                    if distance(foot, anchor) > tolerance && shows(shown, foot, tolerance)? {
                        collect.add(
                            SnapKind::Perpendicular,
                            foot,
                            SelectionRef::new("entity", id, subpart),
                            None,
                            Some("perpendicular"),
                            None,
                            Some(foot),
                            index,
                            None,
                        );
                    }
                }
            }
        }
    }
    // The sketch's own origin is a vertex, unless a point stands there already, which is
    // then the target, or the last placed point does: a line from the origin does not end
    // on it. Its axes are lines: endless ones, so a midpoint is all they lack.
    let origin = [0.0, 0.0];
    if !excluded.contains(SKETCH_ORIGIN)
        && !anchor.is_some_and(|a| distance(a, origin) <= tolerance)
        && !document.points.iter().any(|p| {
            !excluded_points.contains(p.id.as_str()) && distance(p.position, origin) <= tolerance
        })
    {
        collect.add(
            SnapKind::Point,
            origin,
            SelectionRef::new("datum", SKETCH_ORIGIN, ""),
            None,
            Some("origin"),
            None,
            None,
            0,
            None,
        );
    }
    if !excluded.contains(SKETCH_AXES)
        && [
            SnapKind::Segment,
            SnapKind::Intersection,
            SnapKind::Perpendicular,
        ]
        .iter()
        .any(|k| collect.allowed.contains(k))
    {
        // An axis reaches as far as the cursor and the guides do, and as far again.
        let reach = 2.0
            * [pointer_local, guide_domain.minimum, guide_domain.maximum]
                .iter()
                .map(|p| distance(*p, origin))
                .fold(1.0, f64::max);
        let step = settings
            .grid_step
            .filter(|_| collect.allowed.contains(&SnapKind::Grid));
        for (axis, along) in [("x_axis", [1.0, 0.0]), ("y_axis", [0.0, 1.0])] {
            let along = drawing_to_local(along, document.drawing_axis_angle);
            // Plus zero: a place on the far side of the origin has no negative zero in it.
            let at = |t: f64| [along[0] * t + 0.0, along[1] * t + 0.0];
            let reference = SelectionRef::new("datum", SKETCH_AXES, axis);
            if collect.allowed.contains(&SnapKind::Segment) {
                let nearest =
                    closest_screen(|t| Ok(at((2.0 * t - 1.0) * reach)), project, pointer, false)?;
                if let Some((p, d)) = nearest {
                    // The axes are two of the grid's own lines: with the grid on, the cursor
                    // goes to the grid's points along them, not anywhere between.
                    let t = p[0] * along[0] + p[1] * along[1];
                    let p = step.map_or(p, |step| at((t / step + 0.5).floor() * step));
                    if collect.add(
                        SnapKind::Segment,
                        p,
                        reference.clone(),
                        None,
                        Some("point_on_axis"),
                        None,
                        None,
                        0,
                        Some(d),
                    ) {
                        *collect.ranks.last_mut().expect("just offered") = AXIS_LINE;
                    }
                }
            }
            if need_intersections {
                intersection_curves.push(IntersectionCurve {
                    reference: reference.clone(),
                    geometry: SourceGeometry::Line(numeric(Segment2::new(at(-reach), at(reach)))?),
                    line_range: Some([0.0, 2.0 * reach]),
                    shown: Shown::Whole,
                    tolerance,
                });
            }
            if let Some(anchor) = anchor {
                // Where a line from the anchor meets the axis square, as on a drawn line.
                let foot = at(anchor[0] * along[0] + anchor[1] * along[1]);
                if distance(foot, anchor) > tolerance {
                    collect.add(
                        SnapKind::Perpendicular,
                        foot,
                        reference,
                        None,
                        Some("perpendicular"),
                        None,
                        Some(foot),
                        0,
                        None,
                    );
                }
            }
        }
    }
    if collect.allowed.contains(&SnapKind::Guide) {
        // Every point's X and Y guides. Only those passing the cursor within a point's reach
        // can have a crossing in reach, so only those meet the other curves.
        let reach = settings.release_px.max(settings.point_release_px);
        for guide in point_guides(document, guide_domain, &excluded_points, &silent)? {
            if guide.beyond(project, pointer, reach) {
                continue;
            }
            let reference = SelectionRef::new("point", &guide.point_id, guide.subpart());
            let Some((p, d)) = closest_screen(|t| Ok(guide.at(t)), project, pointer, false)? else {
                continue;
            };
            collect.add(
                SnapKind::Guide,
                p,
                reference.clone(),
                None,
                Some("point_on_guide"),
                None,
                None,
                0,
                Some(d),
            );
            if need_intersections && d <= reach {
                let line = numeric(Segment2::new(guide.start, guide.end))?;
                intersection_curves.push(IntersectionCurve {
                    reference,
                    geometry: SourceGeometry::Line(line),
                    line_range: Some([0.0, line.length()]),
                    shown: Shown::Whole,
                    tolerance,
                });
            }
        }
    }
    if need_intersections {
        for (index, a) in intersection_curves.iter().enumerate() {
            for b in &intersection_curves[index + 1..] {
                // A source's own curves, or one point's two guides, cross where it is.
                if a.reference.kind == b.reference.kind && a.reference.id == b.reference.id {
                    continue;
                }
                for (solution, p) in intersections(a, b)?.into_iter().enumerate() {
                    if (0..2)
                        .all(|i| p[i] >= guide_domain.minimum[i] && p[i] <= guide_domain.maximum[i])
                        && collect.add(
                            SnapKind::Intersection,
                            p,
                            a.reference.clone(),
                            None,
                            Some("intersection"),
                            Some(b.reference.clone()),
                            Some(p),
                            solution,
                            None,
                        )
                        && (a.on_edge(p)? || b.on_edge(p)?)
                    {
                        *collect.ranks.last_mut().expect("just offered") = EDGE_CROSSING;
                    }
                }
            }
        }
    }
    if collect.allowed.contains(&SnapKind::Grid) {
        if let Some(step) = settings.grid_step {
            let d = local_to_drawing(pointer_local, document.drawing_axis_angle);
            let p = d.map(|v| (v / step + 0.5).floor() * step);
            collect.add(
                SnapKind::Grid,
                drawing_to_local(p, document.drawing_axis_angle),
                SelectionRef::new("datum", "drawing_grid", ""),
                None,
                None,
                None,
                None,
                0,
                None,
            );
        }
    }
    if let Some(anchor) = anchor {
        if collect.allowed.contains(&SnapKind::Guide) {
            let a = local_to_drawing(anchor, document.drawing_axis_angle);
            let p = local_to_drawing(pointer_local, document.drawing_axis_angle);
            for (axis, position) in [("horizontal", [p[0], a[1]]), ("vertical", [a[0], p[1]])] {
                collect.add(
                    SnapKind::Guide,
                    drawing_to_local(position, document.drawing_axis_angle),
                    SelectionRef::new("datum", "drawing_axes", axis),
                    None,
                    Some(axis),
                    None,
                    None,
                    0,
                    None,
                );
            }
        }
    }
    // An axis steps behind a guide line whose place for the cursor lies on it.
    for (axis, along) in [("x_axis", [1.0, 0.0]), ("y_axis", [0.0, 1.0])] {
        let along = drawing_to_local(along, document.drawing_axis_angle);
        let on_axis = |p: [f64; 2]| (p[0] * along[1] - p[1] * along[0]).abs() <= tolerance;
        let an_axis =
            |c: &SnapCandidate| c.reference.kind == "datum" && c.reference.id == SKETCH_AXES;
        let covered = collect
            .ranks
            .iter()
            .zip(&collect.candidates)
            .any(|(rank, c)| *rank == AXIS_LINE && !an_axis(c) && on_axis(c.position));
        if covered {
            for (rank, c) in collect.ranks.iter_mut().zip(&collect.candidates) {
                if *rank == AXIS_LINE && an_axis(c) && c.reference.subpart == axis {
                    *rank = AXIS_BEHIND_A_GUIDE;
                }
            }
        }
    }
    // By rank, then the cursor's nearest, including while another target is acquired.
    let mut ranked: Vec<_> = collect.ranks.into_iter().zip(collect.candidates).collect();
    ranked.sort_by(|(rank_a, a), (rank_b, b)| rank_a.cmp(rank_b).then(nearest_first(a, b)));
    Ok(ranked.into_iter().map(|(_, candidate)| candidate).collect())
}

/// The cursor's nearest target first; at one distance, by kind, then what is drawn before
/// the sketch's own origin and axes, then by identity.
fn nearest_first(a: &SnapCandidate, b: &SnapCandidate) -> std::cmp::Ordering {
    let datum = |snap: &SnapCandidate| snap.reference.kind == "datum";
    a.distance_px
        .total_cmp(&b.distance_px)
        .then(priority(a.kind).cmp(&priority(b.kind)))
        .then(a.kind.name().cmp(b.kind.name()))
        .then(datum(a).cmp(&datum(b)))
        .then(a.key().cmp(&b.key()))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitResult {
    pub reference: SelectionRef,
    pub position: [f64; 2],
    pub distance_px: f64,
}
pub fn cycle_hits(
    candidates: &[HitResult],
    current: Option<&HitResult>,
    step: i64,
) -> Result<Option<HitResult>> {
    for hit in candidates {
        finite(hit.position)?;
        hit.reference.validate()?;
        if !hit.distance_px.is_finite() || hit.distance_px < 0.0 {
            return Err(SketchError::new(
                "INVALID_HIT",
                "hit distance must be finite and nonnegative",
            ));
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    let index = current.and_then(|hit| {
        candidates
            .iter()
            .position(|value| value.reference == hit.reference)
    });
    let index = index.map_or(if step >= 0 { 0 } else { candidates.len() - 1 }, |i| {
        (i as i64 + step).rem_euclid(candidates.len() as i64) as usize
    });
    Ok(Some(candidates[index].clone()))
}
pub fn query_hits(
    document: &Document,
    pointer_local: [f64; 2],
    project: &Projection,
    pointer_screen: Option<[f64; 2]>,
    radius_px: f64,
    exclude_ids: &[String],
    allowed_kinds: &[String],
) -> Result<Vec<HitResult>> {
    // A hit is a pick at one radius for every kind, not a snap.
    let settings = SnapSettings {
        acquire_px: radius_px,
        release_px: radius_px,
        point_acquire_px: radius_px,
        point_release_px: radius_px,
        ..SnapSettings::default()
    };
    let allowed = [
        SnapKind::Point,
        SnapKind::Center,
        SnapKind::Segment,
        SnapKind::Arc,
        SnapKind::Circle,
    ]
    .into_iter()
    .collect();
    let mut hits = query_snaps(
        document,
        pointer_local,
        project,
        pointer_screen,
        &settings,
        Some(&allowed),
        exclude_ids,
        None,
        None,
    )?;
    // Nearest first, a point no less than an edge: a snap's point tier is not a pick's.
    hits.sort_by(nearest_first);
    Ok(hits
        .into_iter()
        .filter(|c| allowed_kinds.contains(&c.reference.kind))
        .map(|c| HitResult {
            reference: c.reference,
            position: c.position,
            distance_px: c.distance_px,
        })
        .collect())
}
pub fn query_box_points(
    document: &Document,
    first: [f64; 2],
    second: [f64; 2],
    project: &Projection,
) -> Result<Vec<SelectionRef>> {
    finite(first)?;
    finite(second)?;
    Ok(document
        .points
        .iter()
        .filter(|p| {
            project.project(p.position).is_some_and(|p| {
                (0..2).all(|i| p[i] >= first[i].min(second[i]) && p[i] <= first[i].max(second[i]))
            })
        })
        .map(|p| SelectionRef::new("point", &p.id, ""))
        .collect())
}

/// Domain-clipped construction guides; hosts style/upload these native segments.
pub fn guide_segments(document: &Document, entity_id: &str) -> Result<Vec<[[f64; 2]; 2]>> {
    let entity = document
        .entity(entity_id)
        .ok_or_else(|| SketchError::new("MISSING_SOURCE", "missing guide source"))?;
    let mut result = vec![];
    match (entity, source_geometry(document, entity_id)?) {
        (Entity::Line { extension, .. }, SourceGeometry::Line(line))
            if extension == "infinite_support" =>
        {
            if let Some(range) = line_interval(
                line.start,
                line.direction(),
                &document.domain,
                f64::NEG_INFINITY,
                f64::INFINITY,
            ) {
                result.push([
                    line_point(line.start, line.direction(), range, 0.0),
                    line_point(line.start, line.direction(), range, 1.0),
                ]);
            }
        }
        (Entity::Arc { extension, .. }, SourceGeometry::Arc(arc))
            if extension == "tangent_rays" =>
        {
            for ray in numeric(arc.tangent_extensions())? {
                if let Some(range) = line_interval(
                    ray.origin,
                    ray.direction,
                    &document.domain,
                    0.0,
                    f64::INFINITY,
                ) {
                    result.push([
                        line_point(ray.origin, ray.direction, range, 0.0),
                        line_point(ray.origin, ray.direction, range, 1.0),
                    ]);
                }
            }
        }
        _ => {}
    }
    Ok(result)
}

/// A dashed guide through a sketch point along one drawing axis: `horizontal` runs along
/// the drawing X axis, `vertical` along Y.
#[derive(Clone, Debug, PartialEq)]
pub struct PointGuide {
    pub point_id: String,
    pub axis: &'static str,
    pub start: [f64; 2],
    pub end: [f64; 2],
}
impl PointGuide {
    pub fn subpart(&self) -> &'static str {
        if self.axis == "horizontal" {
            "horizontal_guide"
        } else {
            "vertical_guide"
        }
    }
    fn at(&self, t: f64) -> [f64; 2] {
        std::array::from_fn(|i| self.start[i] + t * (self.end[i] - self.start[i]))
    }
    /// Whether the cursor is farther than `reach` from all of this guide on screen. The
    /// guide's image lies on the screen line through its ends' images, so the distance to
    /// that line is never more than to the guide. False when an end does not project.
    fn beyond(&self, project: &Projection, pointer: [f64; 2], reach: f64) -> bool {
        let (Some(a), Some(b)) = (project.project(self.start), project.project(self.end)) else {
            return false;
        };
        let d = [b[0] - a[0], b[1] - a[1]];
        let length = d[0].hypot(d[1]);
        if length == 0.0 {
            return distance(a, pointer) > reach;
        }
        ((pointer[0] - a[0]) * d[1] - (pointer[1] - a[1]) * d[0]).abs() / length > reach
    }
}

/// Each point's guides along the drawing X and Y axes, clipped to `domain`.
///
/// Points on one guide share it, listed once for the first of them by id. A guide along an
/// extended line is that line's own dashed support and is left out, and the stretch an arc's
/// dashed tangent ray already covers is cut off: no two guides draw over one another. Points
/// in `excluded_points` own no guide, and sources in `excluded_entities` cover none.
pub fn point_guides(
    document: &Document,
    domain: &Domain,
    excluded_points: &BTreeSet<&str>,
    excluded_entities: &BTreeSet<&str>,
) -> Result<Vec<PointGuide>> {
    crate::document::domain(domain)?;
    let angle = document.drawing_axis_angle;
    let tolerance = length_tolerance(distance(document.domain.minimum, document.domain.maximum));
    // (name, local direction, the drawing coordinate that is constant along it)
    let axes = [
        ("horizontal", drawing_to_local([1.0, 0.0], angle), 1usize),
        ("vertical", drawing_to_local([0.0, 1.0], angle), 0usize),
    ];
    // Per axis: where extended lines run along it, and the dashed rays along it as
    // (offset across, start along, which way along).
    let mut supports: [Vec<f64>; 2] = [vec![], vec![]];
    let mut rays: [Vec<(f64, f64, f64)>; 2] = [vec![], vec![]];
    // One pass for the positions: looking each up by ID would scan the points per source.
    let mut positions = HashMap::with_capacity(document.points.len());
    for p in &document.points {
        positions.entry(p.id.as_str()).or_insert(p.position);
    }
    let at = |id: &str| {
        positions
            .get(id)
            .copied()
            .ok_or_else(|| SketchError::new("MISSING_SOURCE", format!("missing point {id}")))
    };
    for entity in &document.entities {
        if excluded_entities.contains(entity.id()) {
            continue;
        }
        match entity {
            Entity::Line {
                start,
                end,
                extension,
                ..
            } if extension == "infinite_support" => {
                let a = local_to_drawing(at(start)?, angle);
                let b = local_to_drawing(at(end)?, angle);
                for (k, &(_, _, across)) in axes.iter().enumerate() {
                    if (a[across] - b[across]).abs() <= tolerance {
                        supports[k].push((a[across] + b[across]) / 2.0);
                    }
                }
            }
            Entity::Arc {
                start,
                end,
                center,
                clockwise,
                extension,
                ..
            } if extension == "tangent_rays" => {
                // As `source_geometry` makes it.
                let arc = numeric(Arc2::new(at(start)?, at(end)?, at(center)?, *clockwise))?;
                for ray in numeric(arc.tangent_extensions())? {
                    let o = local_to_drawing(ray.origin, angle);
                    let d = local_to_drawing(ray.direction, angle);
                    let length = d[0].hypot(d[1]);
                    for (k, &(_, _, across)) in axes.iter().enumerate() {
                        if length > 0.0 && (d[across] / length).abs() <= 1e-9 {
                            rays[k].push((o[across], o[1 - across], d[1 - across].signum()));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for list in &mut supports {
        list.sort_by(f64::total_cmp);
    }
    let mut points: Vec<_> = document
        .points
        .iter()
        .filter(|p| !excluded_points.contains(p.id.as_str()))
        .map(|p| (local_to_drawing(p.position, angle), p))
        .collect();
    let mut guides = vec![];
    for (k, &(axis, direction, across)) in axes.iter().enumerate() {
        let along = 1 - across;
        points.sort_by(|a, b| {
            a.0[across]
                .total_cmp(&b.0[across])
                .then_with(|| a.1.id.cmp(&b.1.id))
        });
        let mut i = 0;
        while i < points.len() {
            let first = points[i].0[across];
            let mut j = i + 1;
            while j < points.len() && points[j].0[across] - first <= tolerance {
                j += 1;
            }
            let (drawn, owner) = points[i..j]
                .iter()
                .min_by(|a, b| a.1.id.cmp(&b.1.id))
                .expect("a nonempty run of points");
            i = j;
            let offset = drawn[across];
            let list = &supports[k];
            let at = list.partition_point(|v| *v < offset - tolerance);
            if list.get(at).is_some_and(|v| *v <= offset + tolerance) {
                continue;
            }
            let Some(mut range) = line_interval(
                owner.position,
                direction,
                domain,
                f64::NEG_INFINITY,
                f64::INFINITY,
            ) else {
                continue;
            };
            for &(ray_offset, ray_start, way) in &rays[k] {
                if (ray_offset - offset).abs() <= tolerance {
                    let s = ray_start - drawn[along];
                    if way > 0.0 {
                        range[1] = range[1].min(s);
                    } else {
                        range[0] = range[0].max(s);
                    }
                }
            }
            if range[1] - range[0] <= tolerance {
                continue;
            }
            guides.push(PointGuide {
                point_id: owner.id.clone(),
                axis,
                start: line_point(owner.position, direction, range, 0.0),
                end: line_point(owner.position, direction, range, 1.0),
            });
        }
    }
    Ok(guides)
}
