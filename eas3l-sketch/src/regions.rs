//! Persistent analytic source recipes; never rebind by transient face index.
use crate::document::{source_geometry, validate_document, validate_recipe, SourceGeometry};
use crate::topology::{
    build_arrangement, circle_spans, distance, span_intersections, Arrangement, ArrangementCell,
};
use crate::{Result, SketchError};
use eas3l_model::sketch::{BoundaryKey, Document, RegionRecipe, SourceWitness, SpanReference};
use eas3l_sdf::field2::{length_tolerance, BoundaryLoop, BoundaryRegion, BoundarySpan, Span2};
use std::collections::BTreeSet;

pub fn signature(region: &BoundaryRegion) -> Vec<Vec<BoundaryKey>> {
    let mut loops = vec![];
    for loop_ in &region.loops {
        let mut collapsed = vec![];
        for span in &loop_.spans {
            let key = (
                span.source_id.clone().unwrap_or_default(),
                span.role.clone(),
                if span.parameter_end > span.parameter_start {
                    1
                } else {
                    -1
                },
            );
            if collapsed.last() != Some(&key) {
                collapsed.push(key);
            }
        }
        if collapsed.len() > 1 && collapsed.first() == collapsed.last() {
            collapsed.pop();
        }
        let rotations: Vec<Vec<_>> = (0..collapsed.len())
            .map(|i| {
                collapsed[i..]
                    .iter()
                    .chain(collapsed[..i].iter())
                    .cloned()
                    .collect()
            })
            .collect();
        if let Some(minimum) = rotations.into_iter().min() {
            loops.push(minimum);
        }
    }
    loops.sort();
    loops
}
pub fn make_recipe(
    arrangement: &Arrangement,
    cell: &ArrangementCell,
    operation_id: &str,
) -> Result<RegionRecipe> {
    if !arrangement
        .cells
        .iter()
        .any(|owned| std::ptr::eq(owned, cell))
    {
        return Err(SketchError::new(
            "StaleCell",
            "cannot save a cell from another arrangement",
        ));
    }
    let mut candidate = None;
    for span in cell.region.boundary() {
        for fraction in [0.5, 0.37, 0.63] {
            let d = distance(cell.witness, span.point_at(fraction)?);
            if candidate.as_ref().is_none_or(|(best, _, _)| d < *best) {
                candidate = Some((d, span, fraction));
            }
        }
    }
    let (_, span, fraction) = candidate
        .ok_or_else(|| SketchError::new("RegionMissing", "cell has no exposed boundary"))?;
    let p = span.point_at(fraction)?;
    let t = span.tangent_at(fraction)?;
    let scale = (arrangement.domain.maximum[0] - arrangement.domain.minimum[0])
        .hypot(arrangement.domain.maximum[1] - arrangement.domain.minimum[1]);
    let offset = (-(cell.witness[0] - p[0]) * t[1] + (cell.witness[1] - p[1]) * t[0]) / scale;
    let recipe = RegionRecipe {
        format: "easel.region-recipe".into(),
        version: 1,
        document_id: arrangement.document_id.clone(),
        operation_id: operation_id.into(),
        source_ids: arrangement.source_ids.clone(),
        boundary_signature: signature(&cell.region),
        intervals: cell
            .region
            .boundary()
            .map(|s| SpanReference {
                source_id: s.source_id.clone(),
                role: s.role.clone(),
                parameter_start: s.parameter_start,
                parameter_end: s.parameter_end,
            })
            .collect(),
        witness: SourceWitness {
            source_id: span.source_id.clone(),
            role: span.role.clone(),
            parameter: span.parameter_start
                + fraction * (span.parameter_end - span.parameter_start),
            normal_offset: offset,
        },
    };
    validate_recipe(&recipe)?;
    Ok(recipe)
}
pub fn rebind_recipe<'a>(
    recipe: &RegionRecipe,
    arrangement: &'a Arrangement,
) -> Result<&'a ArrangementCell> {
    validate_recipe(recipe)?;
    if recipe.document_id != arrangement.document_id
        || recipe
            .source_ids
            .iter()
            .any(|id| !arrangement.source_ids.contains(id))
    {
        return Err(SketchError::new(
            "RegionMissing",
            "recipe document or source scope is missing",
        ));
    }
    let matches: Vec<_> = arrangement
        .cells
        .iter()
        .filter(|cell| signature(&cell.region) == recipe.boundary_signature)
        .collect();
    if matches.len() == 1 {
        return Ok(matches[0]);
    }
    if matches.len() > 1 {
        return Err(SketchError::new(
            "RegionAmbiguous",
            "a filled region's outline now encloses more than one area",
        ));
    }
    let expected_sources: BTreeSet<_> = recipe.source_ids.iter().collect();
    let current_sources: BTreeSet<_> = arrangement.source_ids.iter().collect();
    if expected_sources != current_sources {
        let original = build_arrangement(&arrangement.document, Some(&recipe.source_ids))?;
        let old: Vec<_> = original
            .cells
            .iter()
            .filter(|cell| signature(&cell.region) == recipe.boundary_signature)
            .collect();
        if old.len() == 1 {
            let mut descendants = 0;
            for cell in &arrangement.cells {
                if old[0].region.contains(cell.witness)? {
                    descendants += 1;
                }
            }
            if descendants > 1 {
                return Err(SketchError::new(
                    "RegionAmbiguous",
                    "a filled region was cut into several areas",
                ));
            }
        }
    }
    let expected: BTreeSet<_> = recipe
        .boundary_signature
        .iter()
        .flatten()
        .cloned()
        .collect();
    let mut plausible = 0;
    for cell in &arrangement.cells {
        let keys: BTreeSet<_> = signature(&cell.region).into_iter().flatten().collect();
        let common = keys.intersection(&expected).next().is_some();
        let conflicts = keys
            .iter()
            .any(|(s, r, d)| expected.contains(&(s.clone(), r.clone(), -*d)));
        if common && !conflicts {
            plausible += 1;
        }
    }
    if plausible > 1 {
        Err(SketchError::new(
            "RegionAmbiguous",
            "a filled region's outline now encloses more than one area",
        ))
    } else {
        Err(SketchError::new(
            "RegionMissing",
            "a filled region lost its outline: the curves that bounded it no longer close around it",
        ))
    }
}
fn connected_ring(document: &Document, ids: &[String], tol: f64) -> Result<BoundaryLoop> {
    let geometry: Vec<_> = ids
        .iter()
        .map(|id| source_geometry(document, id))
        .collect::<Result<_>>()?;
    if geometry.len() == 1 {
        if let SourceGeometry::Circle(circle) = &geometry[0] {
            return Ok(BoundaryLoop::new(circle_spans(&ids[0], circle)?)?);
        }
    }
    let mut spans = vec![];
    for (id, shape) in ids.iter().zip(geometry) {
        let shape = match shape {
            SourceGeometry::Line(g) => Span2::Line(g),
            SourceGeometry::Arc(g) => Span2::Arc(g),
            SourceGeometry::Circle(_) => {
                return Err(SketchError::new(
                    "InvalidBoundary",
                    "a circle must be a singleton ring",
                ))
            }
        };
        spans.push(BoundarySpan::new(
            Some(id.clone()),
            "source".into(),
            shape,
            0.0,
            1.0,
        )?);
    }
    if spans.is_empty() {
        return Err(SketchError::new(
            "InvalidBoundary",
            "closed source ring is empty",
        ));
    }
    for reverse in [false, true] {
        let mut ordered = vec![if reverse {
            spans[0].reversed()
        } else {
            spans[0].clone()
        }];
        for next in &spans[1..] {
            let end = ordered.last().unwrap().geometry.end();
            if distance(end, next.geometry.start()) <= tol {
                ordered.push(next.clone());
            } else if distance(end, next.geometry.end()) <= tol {
                ordered.push(next.reversed());
            } else {
                break;
            }
        }
        if ordered.len() == spans.len()
            && distance(
                ordered.last().unwrap().geometry.end(),
                ordered[0].geometry.start(),
            ) <= tol
        {
            return Ok(BoundaryLoop::new(ordered)?);
        }
    }
    Err(SketchError::new(
        "OpenBoundary",
        "ordered source spans do not form a closed ring",
    ))
}
fn validate_rings(loops: &[BoundaryLoop], tol: f64) -> Result<()> {
    for i in 0..loops.len() {
        for j in i..loops.len() {
            for (a, first) in loops[i].spans.iter().enumerate() {
                for (b, second) in loops[j].spans.iter().enumerate() {
                    if i == j && b <= a {
                        continue;
                    }
                    let points = span_intersections(first, second, tol)?.0;
                    if points.is_empty() {
                        continue;
                    }
                    let adjacent =
                        i == j && (b == a + 1 || (a == 0 && b == loops[i].spans.len() - 1));
                    let mut shared = vec![];
                    for p in [first.geometry.start(), first.geometry.end()] {
                        if [second.geometry.start(), second.geometry.end()]
                            .iter()
                            .any(|q| distance(p, *q) <= tol)
                        {
                            shared.push(p);
                        }
                    }
                    if !adjacent
                        || points
                            .iter()
                            .any(|p| !shared.iter().any(|q| distance(*p, *q) <= tol))
                    {
                        return Err(SketchError::new(
                            "SelfCrossingBoundary",
                            "source rings must be simple and disjoint",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
pub fn closed_source_region(
    document: &Document,
    rings: &[Vec<String>],
    operation_id: &str,
) -> Result<BoundaryRegion> {
    validate_document(document)?;
    let scale = (document.domain.maximum[0] - document.domain.minimum[0])
        .hypot(document.domain.maximum[1] - document.domain.minimum[1]);
    let tol = length_tolerance(scale);
    let mut loops = vec![];
    for ring in rings {
        if ring.is_empty() || ring.iter().collect::<BTreeSet<_>>().len() != ring.len() {
            return Err(SketchError::new(
                "InvalidBoundary",
                "rings need unique nonempty source IDs",
            ));
        }
        loops.push(connected_ring(document, ring, tol)?);
    }
    validate_rings(&loops, tol)?;
    let mut oriented = vec![];
    for (i, loop_) in loops.iter().enumerate() {
        if loop_.signed_area().abs() <= tol * tol {
            return Err(SketchError::new(
                "DegenerateBoundary",
                "closed source ring has no material area",
            ));
        }
        let mut depth = 0;
        for (j, other) in loops.iter().enumerate() {
            if i != j && other.contains(loop_.spans[0].geometry.start())? {
                depth += 1;
            }
        }
        let positive = depth % 2 == 0;
        oriented.push(if (loop_.signed_area() > 0.0) == positive {
            loop_.clone()
        } else {
            loop_.reversed()
        });
    }
    Ok(BoundaryRegion::new(oriented, operation_id.into())?)
}
