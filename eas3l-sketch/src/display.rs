//! What a sketch shows besides its field's rows, and the sampled outlines a host falls back on
//! when it cannot draw the field. Sampling never defines analytic fields.
use crate::document::{source_geometry, SourceGeometry};
use crate::topology::circle_spans;
use crate::{
    compiler::{spans_bounds, CompiledProfile},
    Result, SketchError,
};
use eas3l_model::sketch::Model;
use eas3l_sdf::field2::{BoundaryLoop, BoundarySpan, Span2, Vec2};
use std::collections::BTreeSet;

/// Every source that draws whole beside the result: one the result was not made from, any
/// construction source, and any named in `whole`, a shape still being drawn. Another source the
/// result was made from draws only what the result exposes, which the field already gives, so a
/// stretch that was cut away draws nothing. Without a result that is all of them.
pub fn lone_spans(
    model: &Model,
    profile: Option<&CompiledProfile>,
    whole: &[String],
) -> Result<Vec<BoundarySpan>> {
    let used: BTreeSet<&str> = profile
        .map(|p| p.source_ids.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let mut spans = vec![];
    for entity in &model.document.entities {
        let id = entity.id();
        if used.contains(id) && !entity.construction() && !whole.iter().any(|name| name == id) {
            continue;
        }
        let span =
            |geometry| BoundarySpan::new(Some(id.into()), "source".into(), geometry, 0.0, 1.0);
        match source_geometry(&model.document, id)? {
            SourceGeometry::Line(line) => spans.push(span(Span2::Line(line))?),
            SourceGeometry::Arc(arc) => spans.push(span(Span2::Arc(arc))?),
            SourceGeometry::Circle(circle) => spans.extend(circle_spans(id, &circle)?),
        }
    }
    Ok(spans)
}

/// The box a sketch's display covers on its plane, or `None` when it shows nothing.
pub fn display_bounds(
    profile: Option<&CompiledProfile>,
    lone: &[BoundarySpan],
) -> Result<Option<(Vec2, Vec2)>> {
    let field = profile.and_then(|p| p.bounds);
    let spans = spans_bounds(lone.iter())?;
    Ok(match (field, spans) {
        (Some((a, b)), Some((c, d))) => Some((
            [a[0].min(c[0]), a[1].min(c[1])],
            [b[0].max(d[0]), b[1].max(d[1])],
        )),
        (only, None) | (None, only) => only,
    })
}
fn sampled_loop(loop_: &BoundaryLoop, error: f64) -> Result<Vec<Vec2>> {
    let mut points = vec![];
    for span in &loop_.spans {
        let steps = match &span.geometry {
            Span2::Line(_) => 1,
            Span2::Arc(a) => {
                let radius = (a.start[0] - a.center[0]).hypot(a.start[1] - a.center[1]);
                let turn = a.sweep().abs();
                let ratio = (1.0 - error / radius).clamp(-1.0, 1.0);
                let step = (2.0 * ratio.acos()).clamp(1e-4, std::f64::consts::PI / 12.0);
                // Preserve the old overlay/selection sampling density while
                // allowing the requested chord error to refine it further.
                (turn / step).ceil().max(12.0).max((turn * 32.0).ceil()) as usize
            }
        };
        if points.len() + 2 * steps > 65536 {
            return Err(SketchError::new(
                "DISPLAY_CAPACITY",
                "display outline exceeds native sample budget",
            ));
        }
        for i in 0..steps {
            let f = i as f64 / steps as f64;
            points.push(span.point_at(f)?);
        }
    }
    Ok(points)
}
/// Polylines along the result: its loops, or for a smooth result the zero crossings on a grid over
/// the domain, one two-point line per crossed cell triangle.
pub fn display_outlines(
    profile: &CompiledProfile,
    error: f64,
    smooth_resolution: usize,
) -> Result<Vec<Vec<Vec2>>> {
    if !error.is_finite() || error <= 0.0 || !(2..=256).contains(&smooth_resolution) {
        return Err(SketchError::new(
            "INVALID_DISPLAY",
            "invalid display error or resolution",
        ));
    }
    let Some(region) = &profile.region else {
        return smooth_crossings(profile, smooth_resolution);
    };
    let mut result = vec![];
    for loop_ in &region.loops {
        let mut points = sampled_loop(loop_, error)?;
        if let Some(p) = points.first().copied() {
            points.push(p);
        }
        result.push(points);
    }
    Ok(result)
}
fn smooth_crossings(profile: &CompiledProfile, n: usize) -> Result<Vec<Vec<Vec2>>> {
    let d = &profile.model.document.domain;
    let mut coordinates = Vec::with_capacity((n + 1) * (n + 1));
    for y in 0..=n {
        for x in 0..=n {
            coordinates.push([
                d.minimum[0] + (d.maximum[0] - d.minimum[0]) * x as f64 / n as f64,
                d.minimum[1] + (d.maximum[1] - d.minimum[1]) * y as f64 / n as f64,
            ]);
        }
    }
    let values = profile.fast_program.evaluate_many(&coordinates)?;
    let mut result = vec![];
    for y in 0..n {
        for x in 0..n {
            let lower = y * (n + 1) + x;
            let cell = [lower, lower + 1, lower + n + 2, lower + n + 1];
            for triangle in [[cell[0], cell[1], cell[2]], [cell[0], cell[2], cell[3]]] {
                let mut crossings = vec![];
                for edge in 0..3 {
                    let a = triangle[edge];
                    let b = triangle[(edge + 1) % 3];
                    let va = values[a];
                    let vb = values[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let fraction = va / (va - vb);
                        let p = [
                            coordinates[a][0] + fraction * (coordinates[b][0] - coordinates[a][0]),
                            coordinates[a][1] + fraction * (coordinates[b][1] - coordinates[a][1]),
                        ];
                        for v in p {
                            crate::document::finite(v)?;
                        }
                        crossings.push(p);
                    }
                }
                if crossings.len() == 2 {
                    result.push(crossings);
                }
            }
        }
    }
    Ok(result)
}
