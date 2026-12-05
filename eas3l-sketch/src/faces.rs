//! The faces of a compiled profile: an outer loop with its holes, and what moves with it.
use crate::compiler::{region_bounds, CompiledProfile};
use crate::document::{operation_order, source_geometry, SourceGeometry};
use crate::Result;
use eas3l_model::sketch::{Document, Model, Operation, OperationKind};
use eas3l_sdf::field2::{cross, length_tolerance, sub, BoundaryLoop, BoundaryRegion, Span2, Vec2};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// A smooth output has no exact boundary, so all of it is one face, under this key.
pub const SMOOTH_FACE: &str = "";

/// Original closed outlines made from loose finite sources. Supports and tangent
/// guides never close a shape. Existing leaf operations already name their shapes.
pub fn closed_shape_operations(model: &Model) -> Result<Vec<Operation>> {
    let owned: BTreeSet<_> = model
        .operations
        .iter()
        .filter(|op| op.kind.is_leaf())
        .flat_map(Operation::source_ids)
        .collect();
    let document = &model.document;
    let scale = crate::topology::distance(document.domain.minimum, document.domain.maximum);
    let tolerance = length_tolerance(scale);
    let mut nodes = Vec::<Vec2>::new();
    let mut outgoing = Vec::<Vec<usize>>::new();
    let mut ends = Vec::new();
    let mut angles = Vec::new();
    let mut sources = Vec::new();
    let mut rings = Vec::new();
    for entity in &document.entities {
        if entity.construction() || owned.contains(entity.id()) {
            continue;
        }
        let span = match source_geometry(document, entity.id())? {
            SourceGeometry::Circle(_) => {
                rings.push(vec![entity.id().to_string()]);
                continue;
            }
            SourceGeometry::Line(line) => Span2::Line(line),
            SourceGeometry::Arc(arc) => Span2::Arc(arc),
        };
        let mut edge_nodes = [0; 2];
        for (side, point) in [span.start(), span.end()].into_iter().enumerate() {
            let index = nodes
                .iter()
                .position(|p| crate::topology::distance(*p, point) <= tolerance)
                .unwrap_or_else(|| {
                    nodes.push(point);
                    outgoing.push(vec![]);
                    nodes.len() - 1
                });
            edge_nodes[side] = index;
            outgoing[index].push(2 * sources.len() + side);
        }
        let first = span.tangent_at(0.0)?;
        let last = span.tangent_at(1.0)?;
        angles.extend([first[1].atan2(first[0]), (-last[1]).atan2(-last[0])]);
        ends.push(edge_nodes);
        sources.push(entity.id().to_string());
    }
    let mut visited = vec![false; 2 * sources.len()];
    for first in 0..visited.len() {
        if visited[first] {
            continue;
        }
        let mut edge = first;
        let mut ring = vec![];
        while !visited[edge] {
            visited[edge] = true;
            ring.push(sources[edge / 2].clone());
            let destination = ends[edge / 2][1 - edge % 2];
            let reverse = edge ^ 1;
            edge = *outgoing[destination]
                .iter()
                .min_by(|&&a, &&b| {
                    let turn = |candidate: usize| {
                        if candidate == reverse {
                            std::f64::consts::TAU
                        } else {
                            (angles[reverse] - angles[candidate]).rem_euclid(std::f64::consts::TAU)
                        }
                    };
                    turn(a).total_cmp(&turn(b)).then_with(|| a.cmp(&b))
                })
                .expect("an authored edge has a reverse at its destination");
        }
        if edge == first {
            rings.push(ring);
        }
    }
    let mut seen = BTreeSet::new();
    let mut used: BTreeSet<_> = model
        .operations
        .iter()
        .map(|op| op.id.clone())
        .chain(
            document
                .entities
                .iter()
                .map(|entity| entity.id().to_string()),
        )
        .chain(document.points.iter().map(|point| point.id.clone()))
        .collect();
    let mut operations = vec![];
    for ring in rings {
        let key: BTreeSet<_> = ring.iter().cloned().collect();
        if key.len() != ring.len() || seen.contains(&key) {
            continue;
        }
        let mut id = format!(
            "closed:{}",
            serde_json::to_string(&key).expect("source IDs serialize")
        );
        while used.contains(&id) {
            id.push('_');
        }
        // This is the same checked finite-boundary contract a drawn rectangle uses.
        // A gap, self crossing, degenerate loop or doubled-back branch is no face.
        if crate::regions::closed_source_region(document, std::slice::from_ref(&ring), &id).is_err()
        {
            continue;
        }
        seen.insert(key);
        used.insert(id.clone());
        operations.push(Operation {
            id,
            kind: OperationKind::Path,
            inputs: vec![],
            sources: vec![],
            rings: vec![ring],
            recipe: None,
            blend_width: 0.0,
        });
    }
    Ok(operations)
}

/// A disposable selection model: no source, output or saved revision changes.
pub fn closed_shape_model(model: &Model) -> Result<Model> {
    crate::document::validate_model(model)?;
    let mut result = model.clone();
    result.operations.extend(closed_shape_operations(model)?);
    Ok(result)
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileFace {
    /// Names the face while the same sources bound it. Opaque to every caller.
    pub key: String,
    /// The outer loop's index in the region's loops. A smooth output has none.
    pub outer: Option<usize>,
    /// The indices of its holes in the region's loops.
    pub holes: Vec<usize>,
    /// Every source that moves with the face: the drawn parts it is made of, whole.
    pub source_ids: Vec<String>,
    pub bounds: Option<(Vec2, Vec2)>,
}

/// The positive loop a hole lies in: the smallest, since an island in the hole is its own face.
fn owner(region: &BoundaryRegion, hole: &BoundaryLoop) -> Result<Option<usize>> {
    // The middle of a span: a shared corner could count as outside what it touches.
    let witness = hole.spans[0].point_at(0.5)?;
    let mut owner: Option<(usize, f64)> = None;
    for (index, candidate) in region.loops.iter().enumerate() {
        let area = candidate.signed_area();
        if area > 0.0 && candidate.contains(witness)? && owner.is_none_or(|(_, least)| area < least)
        {
            owner = Some((index, area));
        }
    }
    Ok(owner.map(|(index, _)| index))
}

fn source_sample(document: &Document, id: &str) -> Result<Vec2> {
    Ok(match source_geometry(document, id)? {
        SourceGeometry::Line(line) => line.point_at(0.5)?,
        SourceGeometry::Arc(arc) => arc.point_at(0.5)?,
        SourceGeometry::Circle(circle) => circle.point_at(0.0)?,
    })
}

/// The sources of every drawn part on the face's boundary or inside its outer loop. A part
/// goes whole: it stays one shape, and the stretches of it that the Boolean cut away must
/// keep their place on it. Parts of the output that do not reach the face stay where they are.
fn moving_sources(
    profile: &CompiledProfile,
    region: &BoundaryRegion,
    outer: usize,
    holes: &[usize],
) -> Result<Vec<String>> {
    let on_boundary: BTreeSet<&str> = std::iter::once(outer)
        .chain(holes.iter().copied())
        .flat_map(|index| &region.loops[index].spans)
        .filter_map(|span| span.source_id.as_deref())
        .collect();
    let model = &profile.model;
    let mut moving = BTreeSet::new();
    for id in operation_order(&model.operations, Some(&profile.output_id))? {
        let Some(operation) = model.operation(&id) else {
            continue;
        };
        if !operation.inputs.is_empty() {
            continue;
        }
        let sources = operation.source_ids();
        let mut reaches = sources.iter().any(|id| on_boundary.contains(id.as_str()));
        for id in &sources {
            reaches =
                reaches || region.loops[outer].contains(source_sample(&model.document, id)?)?;
        }
        if reaches {
            moving.extend(sources);
        }
    }
    Ok(moving.into_iter().collect())
}

pub fn profile_faces(profile: &CompiledProfile) -> Result<Vec<ProfileFace>> {
    let Some(region) = &profile.region else {
        return Ok(vec![ProfileFace {
            key: SMOOTH_FACE.into(),
            outer: None,
            holes: vec![],
            source_ids: profile.source_ids.clone(),
            bounds: profile.bounds,
        }]);
    };
    let mut faces = vec![];
    for (key, outer, holes) in region_faces(region)? {
        let outline = BoundaryRegion {
            loops: vec![region.loops[outer].clone()],
            operation_id: region.operation_id.clone(),
        };
        faces.push(ProfileFace {
            key,
            outer: Some(outer),
            source_ids: moving_sources(profile, region, outer, &holes)?,
            holes,
            bounds: region_bounds(&outline)?,
        });
    }
    Ok(faces)
}

/// The centre of each face of a profile, by the face's key: the centroid of its area, with
/// its holes taken out. A smooth output has no exact boundary, and so no centre.
pub fn face_centers(profile: &CompiledProfile) -> Result<Vec<(String, Vec2)>> {
    let Some(region) = &profile.region else {
        return Ok(vec![]);
    };
    let mut centers = vec![];
    for (key, outer, holes) in region_faces(region)? {
        let origin = region.loops[outer].spans[0].start();
        let mut area = 0.0;
        let mut moment = [0.0; 2];
        for index in std::iter::once(outer).chain(holes) {
            let (a, m) = loop_moments(&region.loops[index], origin);
            area += a;
            moment = [moment[0] + m[0], moment[1] + m[1]];
        }
        let center = [origin[0] + moment[0] / area, origin[1] + moment[1] / area];
        if area > 0.0 && center.iter().all(|v| v.is_finite()) {
            centers.push((key, center));
        }
    }
    Ok(centers)
}

/// A closed loop's signed area and its first moment of area about `origin`, the sums of the
/// triangles and circular sectors that fan out from `origin` along it.
fn loop_moments(boundary: &BoundaryLoop, origin: Vec2) -> (f64, Vec2) {
    let triangle = |a: Vec2, b: Vec2| {
        let area = 0.5 * cross(a, b);
        (
            area,
            [area * (a[0] + b[0]) / 3.0, area * (a[1] + b[1]) / 3.0],
        )
    };
    let mut area = 0.0;
    let mut moment = [0.0; 2];
    let mut add = |(a, m): (f64, Vec2)| {
        area += a;
        moment = [moment[0] + m[0], moment[1] + m[1]];
    };
    let spans = &boundary.spans;
    for (index, span) in spans.iter().enumerate() {
        let start = sub(span.start(), origin);
        let end = sub(span.end(), origin);
        match span.geometry {
            Span2::Line(_) => add(triangle(start, end)),
            Span2::Arc(arc) => {
                // The fan over an arc: the triangles from its ends to its centre, and the
                // sector the arc bounds about that centre.
                let center = sub(arc.center, origin);
                let (radius, sweep) = (arc.radius(), arc.sweep());
                let sector = 0.5 * radius * radius * sweep;
                let middle = arc.start_angle() + 0.5 * sweep;
                let reach = 2.0 / 3.0 * radius.powi(3) * (0.5 * sweep).sin();
                add(triangle(start, center));
                add((
                    sector,
                    [
                        sector * center[0] + reach * middle.cos(),
                        sector * center[1] + reach * middle.sin(),
                    ],
                ));
                add(triangle(center, end));
            }
        }
        // Spans meet within the length tolerance; close any gap as `signed_area` does.
        let next = sub(spans[(index + 1) % spans.len()].start(), origin);
        if next != end {
            add(triangle(end, next));
        }
    }
    (area, moment)
}

/// Each face of an exact region, as its key, its outer loop and its holes.
fn region_faces(region: &BoundaryRegion) -> Result<Vec<(String, usize, Vec<usize>)>> {
    let mut holes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, candidate) in region.loops.iter().enumerate() {
        if candidate.signed_area() < 0.0 {
            if let Some(outer) = owner(region, candidate)? {
                holes.entry(outer).or_default().push(index);
            }
        }
    }
    let mut named: BTreeMap<String, usize> = BTreeMap::new();
    let mut faces = vec![];
    for (outer, candidate) in region.loops.iter().enumerate() {
        if candidate.signed_area() <= 0.0 {
            continue;
        }
        let ids: BTreeSet<&str> = candidate
            .spans
            .iter()
            .filter_map(|span| span.source_id.as_deref())
            .collect();
        let name = format!("face:{}", ids.into_iter().collect::<Vec<_>>().join(","));
        // Faces bounded by the same sources tell apart by their order in the region.
        let repeat = named.entry(name.clone()).or_insert(0);
        let key = if *repeat == 0 {
            name
        } else {
            format!("{name}#{repeat}")
        };
        *repeat += 1;
        faces.push((key, outer, holes.remove(&outer).unwrap_or_default()));
    }
    Ok(faces)
}

pub fn face_contains(profile: &CompiledProfile, face: &ProfileFace, point: Vec2) -> Result<bool> {
    let Some(region) = &profile.region else {
        return Ok(profile.evaluate(point)? < 0.0);
    };
    let Some(outer) = face.outer else {
        return Ok(false);
    };
    if region.loops[outer].winding_number(point)? == 0 {
        return Ok(false);
    }
    for &hole in &face.holes {
        if region.loops[hole].winding_number(point)? != 0 {
            return Ok(false);
        }
    }
    Ok(true)
}
