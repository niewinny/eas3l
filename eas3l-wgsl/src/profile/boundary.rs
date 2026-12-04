//! A closed ideal decoded curve is defined by shared vertices.
use super::{invalid, math, unsupported, Budget, GpuTapeError};
use eas3l_sdf::field2::{Arc2, BoundaryRegion, BoundarySpan, Segment2, Span2};

enum Vertex {
    Stored([f32; 2]),
    ArcEndpoint { span: usize, end: u8 },
}
enum Span {
    Line {
        start: usize,
        end: usize,
        /// No author drew it: an implicit join or an encoding connector.
        seam: bool,
    },
    Arc {
        start: usize,
        end: usize,
        c: [f32; 2],
        r: f32,
        d: [[f32; 2]; 2],
        cw: bool,
        side: f32,
    },
}
impl Span {
    fn endpoints(&self) -> (usize, usize) {
        match *self {
            Self::Line { start, end, .. } | Self::Arc { start, end, .. } => (start, end),
        }
    }
    fn data_rows(&self) -> usize {
        match self {
            Self::Line { .. } => 1,
            Self::Arc { .. } => 3,
        }
    }
}

pub(super) struct BoundaryPlan {
    vertices: Vec<Vertex>,
    spans: Vec<Span>,
    loops: Vec<Range>,
    /// One per entry of `loops`, for the display only. A solid's rows have none.
    runs: Vec<RunBox>,
    /// The first span of each loop of the source, for the display only.
    loop_firsts: Vec<usize>,
    /// Optional whole closed-loop boxes for the solid walk, appended after geometry.
    loop_boxes: Vec<[f32; 4]>,
    loop_magnitude: f32,
}
struct Range {
    first: usize,
    count: usize,
}
/// What a pixel needs to skip a run of spans: where it lies, and how far up or down it goes.
struct RunBox {
    low: [f32; 2],
    high: [f32; 2],
    from_y: f32,
    to_y: f32,
}
/// The spans of a run on the display. Each costs a pixel more than the box that can skip it does,
/// and the first run a pixel reaches is walked whatever it holds.
const DISPLAY_RUN: usize = 8;

fn same_point(a: [f32; 2], b: [f32; 2]) -> bool {
    a[0] == b[0] && a[1] == b[1]
}
fn vector(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn collapses(a: [f32; 2], b: [f32; 2]) -> bool {
    let delta = [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
    ];
    same_point(a, b)
        || delta.into_iter().map(f64::abs).fold(0.0, f64::max) < f64::from(f32::MIN_POSITIVE)
}

/// The spans of a loop a solid stores, each with its ends as f32 holds them. A line, or an arc of
/// half a turn or less, whose two ends are one f32 point has no length in the rows: what is left
/// of an edge two corner blends use up between them is such a piece. Its neighbours already meet
/// at that point, so it is left out and they share the vertex. A loop with nothing else is refused.
fn stored_spans(
    spans: &[BoundarySpan],
) -> Result<Vec<(&BoundarySpan, [f32; 2], [f32; 2])>, GpuTapeError> {
    let mut kept = Vec::with_capacity(spans.len());
    for source in spans {
        let a = math::point(source.start(), "boundary anchor")?;
        let b = math::point(source.end(), "boundary anchor")?;
        let short = match source.geometry {
            Span2::Line(_) => true,
            Span2::Arc(arc) => arc.sweep().abs() <= std::f64::consts::PI,
        };
        if !(short && same_point(a, b)) {
            kept.push((source, a, b));
        }
    }
    if kept.is_empty() {
        return Err(unsupported(
            "boundary loop collapses in the GPU representation",
        ));
    }
    Ok(kept)
}

/// Two pieces in a row as one, if they are one line or one arc a stored span can hold.
fn one_piece(a: &Span2, b: &Span2) -> Option<Span2> {
    match (a, b) {
        (Span2::Line(a), Span2::Line(b)) if a.end == b.start => {
            let first = vector(a.end, a.start);
            let second = vector(b.end, b.start);
            let along = first[0] * second[0] + first[1] * second[1];
            let aside = first[0] * second[1] - first[1] * second[0];
            if along > 0.0 && aside.abs() <= 1.0e-9 * along {
                return Segment2::new(a.start, b.end).ok().map(Span2::Line);
            }
            None
        }
        (Span2::Arc(a), Span2::Arc(b))
            if a.end == b.start
                && a.center == b.center
                && a.clockwise == b.clockwise
                && a.sweep().abs() + b.sweep().abs() <= std::f64::consts::PI =>
        {
            Arc2::new(a.start, b.end, a.center, a.clockwise)
                .ok()
                .map(Span2::Arc)
        }
        _ => None,
    }
}

/// A stretch of one source reaches a region in pieces, cut wherever another source's line would
/// cross it. To the eye they are one, and every span costs every pixel of the quad. Each entry
/// says how many pieces it joined.
fn joined_pieces(spans: &[BoundarySpan]) -> Vec<(BoundarySpan, usize)> {
    let mut out: Vec<(BoundarySpan, usize)> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some((last, pieces)) = out.last_mut() {
            let whole = (last.source_id == span.source_id)
                .then(|| one_piece(&last.geometry, &span.geometry))
                .flatten()
                .and_then(|geometry| {
                    BoundarySpan::new(
                        span.source_id.clone(),
                        span.role.clone(),
                        geometry,
                        last.parameter_start,
                        span.parameter_end,
                    )
                    .ok()
                });
            if let Some(whole) = whole {
                *last = whole;
                *pieces += 1;
                continue;
            }
        }
        out.push((span.clone(), 1));
    }
    out
}

/// One piece of an arc between two knots, as f32 can store it.
enum ArcPiece {
    /// Its ends differ in height by more than their arithmetic: stored, on this side.
    Stored { side: f32 },
    /// f32 cannot tell its ends apart in angle or in height.
    Sliver(GpuTapeError),
}

fn arc_piece(
    c: [f32; 2],
    r: f32,
    d: [[f32; 2]; 2],
    clockwise: bool,
    arithmetic: f64,
) -> Result<ArcPiece, GpuTapeError> {
    let da = d[0].map(f64::from);
    let db = d[1].map(f64::from);
    let oriented = math::cross(da, db) * if clockwise { -1.0 } else { 1.0 };
    let opposed = (0..2).all(|k| da[k] == -db[k]);
    let cross_error = math::mul(
        8.0 * f64::from(f32::EPSILON),
        da[0].abs() * db[1].abs() + da[1].abs() * db[0].abs(),
    );
    if oriented <= cross_error && !opposed {
        return Ok(ArcPiece::Sliver(unsupported(
            "arc sweep collapses or is too shallow for f32 predicates",
        )));
    }
    let (alo, ahi) = math::endpoint_bounds(c, r, d[0]);
    let (blo, bhi) = math::endpoint_bounds(c, r, d[1]);
    let rising = blo[1] > ahi[1];
    let falling = alo[1] > bhi[1];
    let y_gap = if rising {
        blo[1] - ahi[1]
    } else if falling {
        alo[1] - bhi[1]
    } else {
        0.0
    };
    if y_gap <= math::mul(2.0, arithmetic) {
        return Ok(ArcPiece::Sliver(unsupported(
            "arc y extent is unresolved by its f32 endpoint construction",
        )));
    }
    let side = if rising {
        if clockwise {
            -1.0
        } else {
            1.0
        }
    } else if clockwise {
        1.0
    } else {
        -1.0
    };
    if da[0] * f64::from(side) < 0.0 || db[0] * f64::from(side) < 0.0 {
        return Err(unsupported(
            "encoded arc is not monotone on its stored branch",
        ));
    }
    Ok(ArcPiece::Stored { side })
}

impl BoundaryPlan {
    pub(super) fn new(region: &BoundaryRegion, budget: &mut Budget) -> Result<Self, GpuTapeError> {
        budget.charge(2 + region.loops.len())?;
        let mut out = Self {
            vertices: vec![],
            spans: vec![],
            loops: Vec::with_capacity(region.loops.len()),
            runs: vec![],
            loop_firsts: vec![],
            loop_boxes: vec![],
            loop_magnitude: 0.0,
        };
        for loop_ in &region.loops {
            let first_span = out.spans.len();
            let spans = stored_spans(&loop_.spans)?;
            let first_point = spans[0].1;
            let first_vertex = out.stored(first_point, budget)?;
            let mut current = first_vertex;
            let mut current_point = first_point;
            for (si, &(source, a, b)) in spans.iter().enumerate() {
                if !same_point(current_point, a) {
                    let next = out.stored(a, budget)?;
                    out.line(current, next, true, budget)?;
                    current = next;
                }
                let last = si + 1 == spans.len();
                let end = if last && same_point(b, first_point) {
                    first_vertex
                } else {
                    out.stored(b, budget)?
                };
                match source.geometry {
                    Span2::Line(_) => {
                        // Two f32 points a device may flush into one.
                        if collapses(a, b) {
                            return Err(unsupported(
                                "authored line collapses in the GPU representation",
                            ));
                        }
                        out.line(current, end, false, budget)?;
                    }
                    Span2::Arc(arc) => out.arc(arc, [a, b], [current, end], budget)?,
                }
                current = end;
                current_point = b;
            }
            if current != first_vertex {
                out.line(current, first_vertex, true, budget)?;
            }
            let count = out.spans.len() - first_span;
            for i in first_span..first_span + count {
                let (_, end) = out.spans[i].endpoints();
                let (start, _) = out.spans[first_span + (i - first_span + 1) % count].endpoints();
                if end != start {
                    return Err(invalid(
                        "decoded boundary is not closed by shared vertex identity",
                    ));
                }
            }
            out.loops.push(Range {
                first: first_span,
                count,
            });
        }
        for span in &out.spans {
            if let Span::Arc {
                start,
                end,
                c,
                r,
                d,
                ..
            } = span
            {
                if !out.vertex_matches(*start, *c, *r, d[0])
                    || !out.vertex_matches(*end, *c, *r, d[1])
                {
                    return Err(invalid(
                        "arc endpoints disagree with their shared vertex definitions",
                    ));
                }
            }
        }
        for vertex in &out.vertices {
            if let Vertex::ArcEndpoint { span, .. } = vertex {
                if !matches!(out.spans[*span], Span::Arc { .. }) {
                    return Err(invalid("projected vertex has no analytic arc"));
                }
            }
        }
        Ok(out)
    }
    /// A region's loops to draw, not to admit. What a solid refuses, a picture approximates: a
    /// line that collapses in f32 goes, and an arc too shallow for f32 becomes its chord. `owner`
    /// gets the input span of each decoded one.
    pub(super) fn display_loops(
        region: &BoundaryRegion,
        budget: &mut Budget,
        owner: &mut Vec<usize>,
    ) -> Result<Self, GpuTapeError> {
        budget.charge(2 + region.loops.len())?;
        let mut out = Self {
            vertices: vec![],
            spans: vec![],
            loops: Vec::with_capacity(region.loops.len()),
            runs: vec![],
            loop_firsts: vec![],
            loop_boxes: vec![],
            loop_magnitude: 0.0,
        };
        let mut input = 0;
        for loop_ in &region.loops {
            let first_span = out.spans.len();
            let pieces = joined_pieces(&loop_.spans);
            let first_point = math::point(pieces[0].0.start(), "boundary anchor")?;
            let first_vertex = out.stored(first_point, budget)?;
            let mut current = first_vertex;
            let mut current_point = first_point;
            for (si, (source, joined)) in pieces.iter().enumerate() {
                let a = math::point(source.start(), "boundary anchor")?;
                let b = math::point(source.end(), "boundary anchor")?;
                if !same_point(current_point, a) {
                    let next = out.stored(a, budget)?;
                    out.line(current, next, true, budget)?;
                    current = next;
                }
                if collapses(a, b) {
                    owner.resize(out.spans.len(), input);
                    input += joined;
                    current_point = a;
                    continue;
                }
                let last = si + 1 == pieces.len();
                let end = if last && same_point(b, first_point) {
                    first_vertex
                } else {
                    out.stored(b, budget)?
                };
                match source.geometry {
                    Span2::Line(_) => out.line(current, end, false, budget)?,
                    Span2::Arc(arc) => out.display_arc(arc, [a, b], [current, end], budget)?,
                }
                owner.resize(out.spans.len(), input);
                input += joined;
                current = end;
                current_point = b;
            }
            if current != first_vertex {
                out.line(current, first_vertex, true, budget)?;
            }
            owner.resize(out.spans.len(), input.saturating_sub(1));
            out.loops.push(Range {
                first: first_span,
                count: out.spans.len() - first_span,
            });
        }
        out.cut_into_runs(budget)?;
        Ok(out)
    }
    /// Open spans, each on its own vertices: the field's walk gives their distance and its sign
    /// means nothing. One range walks them all.
    pub(super) fn display_spans(
        spans: &[BoundarySpan],
        budget: &mut Budget,
        owner: &mut Vec<usize>,
    ) -> Result<Self, GpuTapeError> {
        budget.charge(3)?;
        let mut out = Self {
            vertices: vec![],
            spans: vec![],
            loops: vec![],
            runs: vec![],
            loop_firsts: vec![],
            loop_boxes: vec![],
            loop_magnitude: 0.0,
        };
        for (input, source) in spans.iter().enumerate() {
            let a = math::point(source.start(), "source point")?;
            let b = math::point(source.end(), "source point")?;
            if !collapses(a, b) {
                let start = out.stored(a, budget)?;
                let end = out.stored(b, budget)?;
                match source.geometry {
                    Span2::Line(_) => out.line(start, end, false, budget)?,
                    Span2::Arc(arc) => out.display_arc(arc, [a, b], [start, end], budget)?,
                }
            }
            owner.resize(out.spans.len(), input);
        }
        out.loops.push(Range {
            first: 0,
            count: out.spans.len(),
        });
        out.cut_into_runs(budget)?;
        Ok(out)
    }
    /// Each loop as short runs with their boxes. The walk adds up the same spans in the same order,
    /// so a pixel gets the same value, and most of a sketch is far from most pixels.
    fn cut_into_runs(&mut self, budget: &mut Budget) -> Result<(), GpuTapeError> {
        let mut pieces = vec![];
        let mut runs = vec![];
        self.loop_firsts = self.loops.iter().map(|range| range.first).collect();
        for range in &self.loops {
            let end = range.first + range.count;
            let mut first = range.first;
            while first < end {
                let count = DISPLAY_RUN.min(end - first);
                runs.push(self.run_box(first, count));
                pieces.push(Range { first, count });
                first += count;
            }
        }
        budget.charge(runs.len() + pieces.len().saturating_sub(self.loops.len()))?;
        self.loops = pieces;
        self.runs = runs;
        Ok(())
    }
    fn vertex_position(&self, index: usize) -> [f64; 2] {
        match self.vertices[index] {
            Vertex::Stored(point) => point.map(f64::from),
            Vertex::ArcEndpoint { span, end } => match self.spans[span] {
                Span::Arc { c, r, d, .. } => math::projected(c, r, d[usize::from(end)]),
                Span::Line { start, .. } => self.vertex_position(start),
            },
        }
    }
    fn vertex_bounds(&self, index: usize) -> Option<([f64; 2], [f64; 2])> {
        match self.vertices[index] {
            Vertex::Stored(point) => Some((point.map(f64::from), point.map(f64::from))),
            Vertex::ArcEndpoint { span, end } => {
                let Span::Arc { c, r, d, .. } = self.spans[span] else {
                    return None;
                };
                let (low, high) = math::endpoint_bounds(c, r, d[usize::from(end)]);
                let error = math::endpoint_arithmetic(c, r);
                Some((
                    low.map(|v| (v - error).next_down()),
                    high.map(|v| (v + error).next_up()),
                ))
            }
        }
    }
    /// Called only for `new`'s certified closed loops, after ALL mandatory rows
    /// have been budgeted. Optional acceleration must never refuse a payload
    /// that fitted before it, including when later owners consume the budget.
    pub(super) fn prepare_loop_culling(&mut self, budget: &mut Budget) {
        if self.loops.len() < 2 {
            return; // The first loop is always scanned; one loop cannot benefit.
        }
        let Some(total) = budget.used.checked_add(self.loops.len()) else {
            return;
        };
        if total > super::MAX_CURVE_VERTS {
            return;
        }
        let Some((boxes, magnitude)) = self.closed_loop_boxes() else {
            return; // Uncertain acceleration keeps the original complete walk.
        };
        budget.used = total;
        self.loop_boxes = boxes;
        self.loop_magnitude = magnitude;
    }
    fn closed_loop_boxes(&self) -> Option<(Vec<[f32; 4]>, f32)> {
        fn outward(value: f64, lower: bool) -> Option<f32> {
            let rounded = value as f32;
            if !value.is_finite() || !rounded.is_finite() {
                return None;
            }
            Some(if lower && f64::from(rounded) > value {
                rounded.next_down()
            } else if !lower && f64::from(rounded) < value {
                rounded.next_up()
            } else {
                rounded
            })
        }
        let mut boxes = Vec::with_capacity(self.loops.len());
        let mut magnitude = 0.0f64;
        for range in &self.loops {
            let mut low = [f64::INFINITY; 2];
            let mut high = [f64::NEG_INFINITY; 2];
            let mut include = |minimum: [f64; 2], maximum: [f64; 2]| {
                for axis in 0..2 {
                    low[axis] = low[axis].min(minimum[axis]);
                    high[axis] = high[axis].max(maximum[axis]);
                }
            };
            for span in &self.spans[range.first..range.first + range.count] {
                let (start, end) = span.endpoints();
                for vertex in [start, end] {
                    let (minimum, maximum) = self.vertex_bounds(vertex)?;
                    include(minimum, maximum);
                }
                if let Span::Arc { c, r, .. } = *span {
                    let error = math::endpoint_arithmetic(c, r);
                    // All four circle poles enclose every minor-arc branch.
                    // This deliberately gives up tight boxes for a simpler,
                    // conservative bound, including cancelled c +/- r.
                    include(
                        c.map(|v| (f64::from(v) - f64::from(r) - error).next_down()),
                        c.map(|v| (f64::from(v) + f64::from(r) + error).next_up()),
                    );
                    magnitude = magnitude.max(math::add(
                        c.map(|v| f64::from(v).abs())
                            .into_iter()
                            .fold(0.0, f64::max),
                        f64::from(r),
                    ));
                }
            }
            // Stored subnormal coordinates can flush to zero on the device.
            // Arc endpoint arithmetic is enclosed separately above.
            let flush = 64.0 * f64::from(f32::MIN_POSITIVE);
            boxes.push([
                outward((low[0] - flush).next_down(), true)?,
                outward((low[1] - flush).next_down(), true)?,
                outward((high[0] + flush).next_up(), false)?,
                outward((high[1] + flush).next_up(), false)?,
            ]);
            magnitude = low
                .into_iter()
                .chain(high)
                .map(f64::abs)
                .fold(magnitude, f64::max);
        }
        // Include endpoint differences as well as unreduced circle centers and
        // radii. A tiny final box must not hide large arithmetic magnitudes.
        let magnitude = outward(math::mul(2.0, magnitude), false)?;
        let guard = magnitude * (256.0 * f32::EPSILON);
        if magnitude >= f32::MAX / 16.0 || !guard.is_normal() {
            return None;
        }
        Some((boxes, magnitude))
    }
    fn run_box(&self, first: usize, count: usize) -> RunBox {
        let spans = &self.spans[first..first + count];
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        let mut reach = |point: [f64; 2]| {
            for axis in 0..2 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        };
        for span in spans {
            let (start, end) = span.endpoints();
            reach(self.vertex_position(start));
            reach(self.vertex_position(end));
            if let Span::Arc { c, r, d, cw, .. } = span {
                let (a, b) = (d[0].map(f64::from), d[1].map(f64::from));
                for pole in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
                    if math::contains_minor(a, b, pole, *cw) {
                        let (x, y) = (f64::from(c[0]), f64::from(c[1]));
                        reach([x + f64::from(*r) * pole[0], y + f64::from(*r) * pole[1]]);
                    }
                }
            }
        }
        // Rounded out past what the shader's own f32 arithmetic can make of a vertex.
        let size = low
            .into_iter()
            .chain(high)
            .map(f64::abs)
            .fold(0.0, f64::max);
        let pad = 8.0 * f64::from(f32::EPSILON) * size;
        let height_at = |index: usize| self.vertex_position(index)[1] as f32;
        RunBox {
            low: low.map(|value| (value - pad) as f32),
            high: high.map(|value| (value + pad) as f32),
            from_y: height_at(spans[0].endpoints().0),
            to_y: height_at(spans[count - 1].endpoints().1),
        }
    }
    fn display_arc(
        &mut self,
        arc: Arc2,
        anchors: [[f32; 2]; 2],
        vertices: [usize; 2],
        budget: &mut Budget,
    ) -> Result<(), GpuTapeError> {
        let [start, end] = vertices;
        let (vertex_mark, span_mark, budget_mark) =
            (self.vertices.len(), self.spans.len(), budget.used);
        if self.arc(arc, anchors, vertices, budget).is_err() {
            self.vertices.truncate(vertex_mark);
            self.spans.truncate(span_mark);
            budget.used = budget_mark;
            self.line(start, end, false, budget)?;
        }
        Ok(())
    }
    pub(super) fn span_count(&self) -> usize {
        self.spans.len()
    }
    pub(super) fn loop_firsts(&self) -> &[usize] {
        &self.loop_firsts
    }
    fn stored(&mut self, p: [f32; 2], budget: &mut Budget) -> Result<usize, GpuTapeError> {
        budget.charge(1)?;
        let index = self.vertices.len();
        self.vertices.push(Vertex::Stored(p));
        Ok(index)
    }
    fn endpoint(
        &mut self,
        span: usize,
        end: u8,
        c: [f32; 2],
        r: f32,
        d: [f32; 2],
        budget: &mut Budget,
    ) -> Result<usize, GpuTapeError> {
        let point = math::projected(c, r, d).map(|v| v as f32);
        if point.iter().any(|v| !v.is_finite()) {
            return Err(unsupported("arc endpoint position cannot be represented"));
        }
        if math::exact_projected(c, r, d, point) {
            return self.stored(point, budget);
        }
        budget.charge(1)?;
        let index = self.vertices.len();
        self.vertices.push(Vertex::ArcEndpoint { span, end });
        Ok(index)
    }
    fn vertex_matches(&self, index: usize, c: [f32; 2], r: f32, d: [f32; 2]) -> bool {
        match self.vertices.get(index) {
            Some(Vertex::Stored(point)) => math::exact_projected(c, r, d, *point),
            Some(Vertex::ArcEndpoint { span, end }) => match self.spans.get(*span) {
                Some(Span::Arc {
                    c: other,
                    r: rr,
                    d: dirs,
                    ..
                }) => *other == c && *rr == r && dirs[usize::from(*end)] == d,
                _ => false,
            },
            _ => false,
        }
    }
    fn line(
        &mut self,
        start: usize,
        end: usize,
        seam: bool,
        budget: &mut Budget,
    ) -> Result<(), GpuTapeError> {
        budget.charge(2)?;
        self.spans.push(Span::Line { start, end, seam });
        Ok(())
    }
    fn arc(
        &mut self,
        arc: Arc2,
        anchors: [[f32; 2]; 2],
        vertices: [usize; 2],
        budget: &mut Budget,
    ) -> Result<(), GpuTapeError> {
        let [a, b] = anchors;
        let [start, end] = vertices;
        if arc.sweep().abs() > std::f64::consts::PI {
            return Err(unsupported(
                "GPU arc must have an unambiguous minor/semicircle branch",
            ));
        }
        let r = math::positive(arc.radius(), "arc radius")?;
        let c = math::point(arc.center, "arc center")?;
        let raw_a = vector(arc.start, arc.center);
        let raw_b = vector(arc.end, arc.center);
        let mut raw = [raw_a, raw_b, [0.0; 2]];
        let mut knots = 2;
        for pole in [[0.0, 1.0], [0.0, -1.0]] {
            if math::contains_minor(raw_a, raw_b, pole, arc.clockwise) {
                if knots != 2 {
                    return Err(unsupported("arc extrema order is ill-conditioned"));
                }
                raw = [raw_a, pole, raw_b];
                knots = 3;
            }
        }
        let mut dirs = [[0.0f32; 2]; 3];
        for i in 0..knots {
            dirs[i] = math::direction(raw[i])?;
        }
        let arithmetic = math::endpoint_arithmetic(c, r);
        // Each piece between two knots is judged before any is stored. An end that lies within
        // rounding of a pole leaves a piece f32 cannot measure next to one it can: the measured
        // piece is stored and the connector below is the sliver's chord, which lies closer to the
        // arc than the endpoint arithmetic resolves. An arc with no measurable piece is refused.
        let mut pieces = [None, None];
        for i in 0..knots - 1 {
            pieces[i] = Some(arc_piece(
                c,
                r,
                [dirs[i], dirs[i + 1]],
                arc.clockwise,
                arithmetic,
            )?);
        }
        let stored = |piece: &Option<ArcPiece>| matches!(piece, Some(ArcPiece::Stored { .. }));
        let Some(last_stored) = pieces.iter().rposition(stored) else {
            for piece in pieces {
                if let Some(ArcPiece::Sliver(refusal)) = piece {
                    return Err(refusal);
                }
            }
            return Err(invalid("arc has no pieces"));
        };
        let mut current = start;
        let mut first = true;
        for (i, piece) in pieces.into_iter().enumerate() {
            let Some(ArcPiece::Stored { side }) = piece else {
                continue;
            };
            let d = [dirs[i], dirs[i + 1]];
            let start_exact = first && math::exact_projected(c, r, d[0], a);
            let end_exact = i == last_stored && math::exact_projected(c, r, d[1], b);
            let arc_index = self.spans.len() + usize::from(first && !start_exact);
            if first && !start_exact {
                let next = self.endpoint(arc_index, 0, c, r, d[0], budget)?;
                self.line(start, next, true, budget)?;
                current = next;
            }
            first = false;
            let target = if end_exact {
                end
            } else {
                self.endpoint(arc_index, 1, c, r, d[1], budget)?
            };
            budget.charge(4)?;
            self.spans.push(Span::Arc {
                start: current,
                end: target,
                c,
                r,
                d,
                cw: arc.clockwise,
                side,
            });
            current = target;
        }
        if current != end {
            self.line(current, end, true, budget)?;
        }
        Ok(())
    }

    pub(super) fn emit(self, rows: &mut Vec<[f32; 4]>, owner_start: usize) {
        let header = rows.len();
        rows.resize(header + 2, [0.0; 4]);
        let loop_base = rows.len();
        rows.resize(loop_base + self.loops.len(), [0.0; 4]);
        let box_base = rows.len();
        rows.resize(box_base + self.runs.len(), [0.0; 4]);
        let vertex_base = rows.len();
        rows.resize(vertex_base + self.vertices.len(), [0.0; 4]);
        let span_base = rows.len();
        rows.resize(span_base + self.spans.len(), [0.0; 4]);
        let mut data_offsets = Vec::with_capacity(self.spans.len());
        let mut offset = rows.len() - owner_start;
        for span in &self.spans {
            data_offsets.push(offset);
            offset += span.data_rows();
        }
        rows[header] = [
            self.loops.len() as f32,
            self.spans.len() as f32,
            (loop_base - owner_start) as f32,
            (span_base - owner_start) as f32,
        ];
        rows[header + 1] = [
            self.vertices.len() as f32,
            (vertex_base - owner_start) as f32,
            0.0,
            if self.runs.is_empty() {
                0.0
            } else {
                (box_base - owner_start) as f32
            },
        ];
        for (i, l) in self.loops.iter().enumerate() {
            rows[loop_base + i] = [l.first as f32, l.count as f32, 0.0, 0.0];
        }
        for (i, run) in self.runs.iter().enumerate() {
            rows[loop_base + i][2] = run.from_y;
            rows[loop_base + i][3] = run.to_y;
            rows[box_base + i] = [run.low[0], run.low[1], run.high[0], run.high[1]];
        }
        for (i, v) in self.vertices.iter().enumerate() {
            rows[vertex_base + i] = match *v {
                Vertex::Stored(p) => [0.0, p[0], p[1], 0.0],
                Vertex::ArcEndpoint { span, end } => {
                    [1.0, data_offsets[span] as f32, f32::from(end), 0.0]
                }
            };
        }
        for (i, span) in self.spans.into_iter().enumerate() {
            let data_rows = span.data_rows();
            // The shader does not read this lane.
            let flags = if matches!(span, Span::Line { seam: true, .. }) {
                1.0
            } else {
                0.0
            };
            let kind = match span {
                Span::Line { start, end, .. } => {
                    rows.push([start as f32, end as f32, 0.0, 0.0]);
                    0.0
                }
                Span::Arc {
                    start,
                    end,
                    c,
                    r,
                    d,
                    cw,
                    side,
                    ..
                } => {
                    rows.extend([
                        [c[0], c[1], r, if cw { -1.0 } else { 1.0 }],
                        [d[0][0], d[0][1], d[1][0], d[1][1]],
                        [start as f32, end as f32, side, 0.0],
                    ]);
                    1.0
                }
            };
            rows[span_base + i] = [kind, data_offsets[i] as f32, data_rows as f32, flags];
        }
        if !self.loop_boxes.is_empty() {
            rows[header + 1][2] = self.loop_magnitude;
            rows[header + 1][3] = (rows.len() - owner_start) as f32;
            rows.extend(self.loop_boxes);
        }
    }
}
