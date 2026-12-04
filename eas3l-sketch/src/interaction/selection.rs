//! What the three selection modes can pick: points, the edges on show, and faces.
use super::snapping::closest_on_spans;
use super::*;
use crate::compiler::CompiledProfile;
use crate::document::{source_geometry, SourceGeometry};
use crate::faces::{face_contains, profile_faces};
use crate::topology::circle_spans;
use eas3l_sdf::field2::{length_tolerance, BoundarySpan, Op2, Segment2, Span2};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SelectionMode {
    Points,
    Edges,
    Faces,
}

/// What a smooth output draws: the zero contour of its field, each stretch in the colour of the
/// contributing span nearest to it, as the field draw takes it. A source of the output shows
/// only there: the rest of its curve lies in the blend or in the material, and draws nothing.
pub(super) struct SmoothOutline<'a> {
    profile: &'a CompiledProfile,
    /// Every span of the program's boundary leaves, in the draw's order: the first of equally
    /// near spans owns a point there.
    spans: Vec<&'a BoundarySpan>,
    scale: f64,
}
impl<'a> SmoothOutline<'a> {
    fn new(profile: &'a CompiledProfile) -> Self {
        let spans = profile
            .program
            .instructions()
            .iter()
            .filter_map(|instruction| match &instruction.op {
                Op2::Boundary(region) => Some(region),
                _ => None,
            })
            .flat_map(|region| region.boundary())
            .filter(|span| span.source_id.is_some())
            .collect();
        let domain = &profile.model.document.domain;
        Self {
            profile,
            spans,
            scale: distance(domain.minimum, domain.maximum).max(1e-9),
        }
    }
    /// The source of the contributing span nearest to `p`.
    fn owner(&self, p: [f64; 2]) -> Result<Option<&'a str>> {
        let mut nearest: Option<(f64, &'a str)> = None;
        for span in &self.spans {
            let d = numeric(span.geometry.distance(p))?;
            if nearest.is_none_or(|(best, _)| d < best) {
                nearest = span.source_id.as_deref().map(|id| (d, id));
            }
        }
        Ok(nearest.map(|(_, id)| id))
    }
    /// Whether `p` lies on the outline, in a stretch this source owns.
    pub(super) fn shows(&self, id: &str, p: [f64; 2], tolerance: f64) -> Result<bool> {
        Ok(self.profile.evaluate(p)?.abs() <= tolerance && self.owner(p)? == Some(id))
    }
    /// The outline point that Newton steps along the field's gradient bring `p` to, if any.
    fn project(&self, p: [f64; 2]) -> Result<Option<[f64; 2]>> {
        let field = |q: [f64; 2]| self.profile.evaluate(q);
        let step = 1e-7 * self.scale;
        let mut q = p;
        for _ in 0..16 {
            let value = field(q)?;
            if value.abs() <= length_tolerance(self.scale) {
                return Ok(Some(q));
            }
            let gradient = [
                (field([q[0] + step, q[1]])? - field([q[0] - step, q[1]])?) / (2.0 * step),
                (field([q[0], q[1] + step])? - field([q[0], q[1] - step])?) / (2.0 * step),
            ];
            let squared = gradient[0] * gradient[0] + gradient[1] * gradient[1];
            if squared.is_nan() || squared <= 1e-12 {
                return Ok(None);
            }
            q = [
                q[0] - value * gradient[0] / squared,
                q[1] - value * gradient[1] / squared,
            ];
            if !(q[0].is_finite() && q[1].is_finite()) {
                return Ok(None);
            }
        }
        Ok((field(q)?.abs() <= 1e-6 * self.scale).then_some(q))
    }
    /// The outline in short straight pieces, by owner: what a box and select-all read. The zero
    /// crossings on a grid over the material's box, as the fallback outlines sample it.
    fn pieces(&self) -> Result<BTreeMap<&'a str, Vec<Span2>>> {
        const CELLS: usize = 96;
        let mut owned: BTreeMap<&'a str, Vec<Span2>> = BTreeMap::new();
        let Some((low, high)) = self.profile.bounds else {
            return Ok(owned);
        };
        let pad = 0.02 * (high[0] - low[0]).max(high[1] - low[1]) + 1e-6 * self.scale;
        let (low, high) = ([low[0] - pad, low[1] - pad], [high[0] + pad, high[1] + pad]);
        let mut grid = Vec::with_capacity((CELLS + 1) * (CELLS + 1));
        for y in 0..=CELLS {
            for x in 0..=CELLS {
                grid.push([
                    low[0] + (high[0] - low[0]) * x as f64 / CELLS as f64,
                    low[1] + (high[1] - low[1]) * y as f64 / CELLS as f64,
                ]);
            }
        }
        let values = numeric(self.profile.fast_program.evaluate_many(&grid))?;
        for y in 0..CELLS {
            for x in 0..CELLS {
                let lower = y * (CELLS + 1) + x;
                let cell = [lower, lower + 1, lower + CELLS + 2, lower + CELLS + 1];
                for triangle in [[cell[0], cell[1], cell[2]], [cell[0], cell[2], cell[3]]] {
                    let mut crossings = vec![];
                    for edge in 0..3 {
                        let (a, b) = (triangle[edge], triangle[(edge + 1) % 3]);
                        let (va, vb) = (values[a], values[b]);
                        if (va < 0.0) != (vb < 0.0) {
                            let f = va / (va - vb);
                            crossings.push([
                                grid[a][0] + f * (grid[b][0] - grid[a][0]),
                                grid[a][1] + f * (grid[b][1] - grid[a][1]),
                            ]);
                        }
                    }
                    if let [a, b] = crossings[..] {
                        if distance(a, b) <= length_tolerance(self.scale) {
                            continue;
                        }
                        let middle = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                        if let Some(id) = self.owner(middle)? {
                            owned
                                .entry(id)
                                .or_default()
                                .push(Span2::Line(numeric(Segment2::new(a, b))?));
                        }
                    }
                }
            }
        }
        Ok(owned)
    }
}

/// What of each source is drawn, as picks and snaps read it.
pub(super) enum Exposure<'a> {
    /// No output: every source draws whole.
    All,
    /// An exact output: each of its sources draws the region spans it bounds.
    Exact(BTreeMap<&'a str, Vec<&'a BoundarySpan>>),
    /// A smooth output: each of its sources draws the stretches of the outline it owns.
    Smooth(SmoothOutline<'a>, BTreeSet<&'a str>),
}
/// What of one source is drawn.
#[derive(Clone, Copy)]
pub(super) enum Shown<'a> {
    /// All of it: a source in no output, or a sketch with none.
    Whole,
    /// A source of an exact output: the region spans it bounds, none if a Boolean cut it away.
    Spans(&'a [&'a BoundarySpan]),
    /// A source of a smooth output: where the outline runs nearest to it.
    Outline(&'a SmoothOutline<'a>, &'a str),
}
impl<'a> Exposure<'a> {
    pub(super) fn of(profile: Option<&'a CompiledProfile>) -> Self {
        let Some(profile) = profile else {
            return Self::All;
        };
        let sources = profile.source_ids.iter().map(String::as_str);
        let Some(region) = &profile.region else {
            return Self::Smooth(SmoothOutline::new(profile), sources.collect());
        };
        let mut exposed: BTreeMap<&str, Vec<&BoundarySpan>> =
            sources.map(|id| (id, vec![])).collect();
        for span in region.boundary() {
            if let Some(spans) = span.source_id.as_deref().and_then(|id| exposed.get_mut(id)) {
                spans.push(span);
            }
        }
        Self::Exact(exposed)
    }
    pub(super) fn shown<'b>(&'b self, id: &'b str) -> Shown<'b> {
        match self {
            Self::All => Shown::Whole,
            Self::Exact(map) => map
                .get(id)
                .map_or(Shown::Whole, |spans| Shown::Spans(spans)),
            Self::Smooth(outline, sources) if sources.contains(id) => Shown::Outline(outline, id),
            Self::Smooth(..) => Shown::Whole,
        }
    }
}

/// What of each entity is on show, entity by entity, the ones with nothing left out.
///
/// A source of an exact output shows only where it bounds the material: a Boolean cut the rest
/// away. A source of a smooth output shows where the drawn outline runs nearest to it. Any other
/// entity is loose and shows whole, and so does every entity when the sketch has no output.
pub fn visible_stretches(
    document: &Document,
    profile: Option<&CompiledProfile>,
) -> Result<Vec<(String, Vec<Span2>)>> {
    stretches(document, &Exposure::of(profile), true)
}

/// `visible_stretches`, leaving a smooth output's sources out unless `outline` asks for them.
fn stretches(
    document: &Document,
    exposure: &Exposure,
    outline: bool,
) -> Result<Vec<(String, Vec<Span2>)>> {
    let pieces = match exposure {
        Exposure::Smooth(smooth, _) if outline => smooth.pieces()?,
        _ => BTreeMap::new(),
    };
    let mut result = vec![];
    for entity in &document.entities {
        let id = entity.id();
        let spans: Vec<Span2> = match exposure.shown(id) {
            Shown::Spans(spans) => spans.iter().map(|span| span.geometry).collect(),
            Shown::Outline(..) => pieces.get(id).cloned().unwrap_or_default(),
            Shown::Whole => match source_geometry(document, id)? {
                SourceGeometry::Line(line) => vec![Span2::Line(line)],
                SourceGeometry::Arc(arc) => vec![Span2::Arc(arc)],
                SourceGeometry::Circle(circle) => circle_spans(id, &circle)?
                    .into_iter()
                    .map(|span| span.geometry)
                    .collect(),
            },
        };
        if !spans.is_empty() {
            result.push((id.to_string(), spans));
        }
    }
    Ok(result)
}

fn face_reference(profile: &CompiledProfile, key: &str) -> SelectionRef {
    SelectionRef::new("operation", &profile.output_id, key)
}

/// The elements of this mode under the pointer, nearest first. A press tests nothing else.
pub fn query_selection_hits(
    mode: SelectionMode,
    document: &Document,
    profile: Option<&CompiledProfile>,
    pointer_local: [f64; 2],
    project: &Projection,
    pointer_screen: Option<[f64; 2]>,
    radius_px: f64,
) -> Result<Vec<HitResult>> {
    finite(pointer_local)?;
    if !radius_px.is_finite() || radius_px <= 0.0 {
        return Err(SketchError::new(
            "INVALID_HIT",
            "hit radius must be positive and finite",
        ));
    }
    let mut hits = vec![];
    if mode == SelectionMode::Faces {
        let Some(profile) = profile else {
            return Ok(hits);
        };
        for face in profile_faces(profile)? {
            if face_contains(profile, &face, pointer_local)? {
                hits.push(HitResult {
                    reference: face_reference(profile, &face.key),
                    position: pointer_local,
                    distance_px: 0.0,
                });
            }
        }
        return Ok(hits);
    }
    let Some(pointer) = pointer_screen.or_else(|| project.project(pointer_local)) else {
        return Ok(hits);
    };
    finite(pointer)?;
    if mode == SelectionMode::Points {
        for point in &document.points {
            if let Some(screen) = project.project(point.position) {
                hits.push(HitResult {
                    reference: SelectionRef::new("point", &point.id, ""),
                    position: point.position,
                    distance_px: distance(screen, pointer),
                });
            }
        }
    } else {
        let exposure = Exposure::of(profile);
        for (id, spans) in stretches(document, &exposure, false)? {
            if let Some((position, distance_px)) = closest_on_spans(&spans, project, pointer)? {
                hits.push(HitResult {
                    reference: SelectionRef::new("entity", &id, ""),
                    position,
                    distance_px,
                });
            }
        }
        // On a smooth output a press picks the drawn outline, by the source it is drawn for.
        if let Exposure::Smooth(outline, _) = &exposure {
            if let Some(position) = outline.project(pointer_local)? {
                if let (Some(id), Some(screen)) =
                    (outline.owner(position)?, project.project(position))
                {
                    hits.push(HitResult {
                        reference: SelectionRef::new("entity", id, ""),
                        position,
                        distance_px: distance(screen, pointer),
                    });
                }
            }
        }
    }
    hits.retain(|hit| hit.distance_px <= radius_px);
    hits.sort_by(|a, b| {
        a.distance_px
            .total_cmp(&b.distance_px)
            .then_with(|| a.reference.cmp(&b.reference))
    });
    Ok(hits)
}

/// Where a segment on screen meets a box: the part of it between the box's slabs, if any.
fn segment_meets_box(a: [f64; 2], b: [f64; 2], low: [f64; 2], high: [f64; 2]) -> bool {
    let (mut first, mut last) = (0.0_f64, 1.0_f64);
    for axis in 0..2 {
        let step = b[axis] - a[axis];
        if step == 0.0 {
            if a[axis] < low[axis] || a[axis] > high[axis] {
                return false;
            }
            continue;
        }
        let (near, far) = {
            let (u, v) = ((low[axis] - a[axis]) / step, (high[axis] - a[axis]) / step);
            (u.min(v), u.max(v))
        };
        first = first.max(near);
        last = last.min(far);
        if first > last {
            return false;
        }
    }
    true
}

/// A span's samples on screen. A straight span stays straight, but one end can lie behind the
/// camera, so it gets samples too. `None` is a sample behind the camera.
fn screen_samples(span: &Span2, project: &Projection) -> Result<Vec<Option<[f64; 2]>>> {
    let steps = match span {
        Span2::Line(_) => 8,
        Span2::Arc(arc) => ((arc.sweep().abs() / TAU * 64.0).ceil() as usize).max(8),
    };
    (0..=steps)
        .map(|step| Ok(project.project(numeric(span.point_at(step as f64 / steps as f64))?)))
        .collect()
}

fn span_meets_box(
    span: &Span2,
    project: &Projection,
    low: [f64; 2],
    high: [f64; 2],
) -> Result<bool> {
    Ok(screen_samples(span, project)?.windows(2).any(|pair| {
        matches!((pair[0], pair[1]), (Some(a), Some(b)) if segment_meets_box(a, b, low, high))
    }))
}

fn span_inside_box(
    span: &Span2,
    project: &Projection,
    low: [f64; 2],
    high: [f64; 2],
) -> Result<bool> {
    Ok(screen_samples(span, project)?.iter().all(|sample| {
        sample.is_some_and(|p| (0..2).all(|axis| p[axis] >= low[axis] && p[axis] <= high[axis]))
    }))
}

/// A smooth output has no boundary to test, so its field is read across the box.
fn smooth_output_in_box(
    profile: &CompiledProfile,
    project: &Projection,
    low: [f64; 2],
    high: [f64; 2],
) -> Result<bool> {
    const SAMPLES: usize = 8;
    for row in 0..=SAMPLES {
        for column in 0..=SAMPLES {
            let (u, v) = (column as f64 / SAMPLES as f64, row as f64 / SAMPLES as f64);
            let screen = [
                low[0] + u * (high[0] - low[0]),
                low[1] + v * (high[1] - low[1]),
            ];
            if let Some(local) = project.pointer_local(screen) {
                if profile.evaluate(local)? < 0.0 {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// What a dragged box selects, in screen pixels: points inside it, and faces it touches. Edges
/// go as in Blender's edge mode: those wholly inside, and if there are none, those it touches.
pub fn query_selection_box(
    mode: SelectionMode,
    document: &Document,
    profile: Option<&CompiledProfile>,
    first: [f64; 2],
    second: [f64; 2],
    project: &Projection,
) -> Result<Vec<SelectionRef>> {
    finite(first)?;
    finite(second)?;
    let low = [first[0].min(second[0]), first[1].min(second[1])];
    let high = [first[0].max(second[0]), first[1].max(second[1])];
    match mode {
        SelectionMode::Points => query_box_points(document, first, second, project),
        SelectionMode::Edges => {
            let mut inside = vec![];
            let mut touching = vec![];
            for (id, spans) in visible_stretches(document, profile)? {
                let mut whole = true;
                let mut meets = false;
                for span in &spans {
                    whole = whole && span_inside_box(span, project, low, high)?;
                    meets = meets || span_meets_box(span, project, low, high)?;
                }
                if whole {
                    inside.push(SelectionRef::new("entity", &id, ""));
                }
                if meets {
                    touching.push(SelectionRef::new("entity", &id, ""));
                }
            }
            Ok(if inside.is_empty() { touching } else { inside })
        }
        SelectionMode::Faces => {
            let Some(profile) = profile else {
                return Ok(vec![]);
            };
            let Some(region) = &profile.region else {
                return Ok(if smooth_output_in_box(profile, project, low, high)? {
                    vec![face_reference(profile, crate::faces::SMOOTH_FACE)]
                } else {
                    vec![]
                });
            };
            let center = [(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0];
            let center = project.pointer_local(center);
            let mut chosen = vec![];
            for face in profile_faces(profile)? {
                let mut touches = false;
                for index in face.outer.iter().chain(&face.holes) {
                    for span in &region.loops[*index].spans {
                        touches = touches || span_meets_box(&span.geometry, project, low, high)?;
                    }
                }
                // No boundary in the box: the box lies wholly inside the material or out of it.
                if !touches {
                    if let Some(center) = center {
                        touches = face_contains(profile, &face, center)?;
                    }
                }
                if touches {
                    chosen.push(face_reference(profile, &face.key));
                }
            }
            Ok(chosen)
        }
    }
}

/// Everything this mode can select: what select-all takes.
pub fn selectable_refs(
    mode: SelectionMode,
    document: &Document,
    profile: Option<&CompiledProfile>,
) -> Result<Vec<SelectionRef>> {
    Ok(match mode {
        SelectionMode::Points => document
            .points
            .iter()
            .map(|point| SelectionRef::new("point", &point.id, ""))
            .collect(),
        SelectionMode::Edges => visible_stretches(document, profile)?
            .into_iter()
            .map(|(id, _)| SelectionRef::new("entity", &id, ""))
            .collect(),
        SelectionMode::Faces => match profile {
            Some(profile) => profile_faces(profile)?
                .iter()
                .map(|face| face_reference(profile, &face.key))
                .collect(),
            None => vec![],
        },
    })
}
