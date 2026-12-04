//! Validate source graphs without solving or changing their saved coordinates.
use crate::{Result, SketchError};
use eas3l_model::sketch::*;
use eas3l_sdf::field2::{Arc2, Circle2, RectDomain, RigidPlaneFrame, Segment2, Vec2};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, TAU};

pub fn id(value: &str) -> Result<()> {
    if value.trim().is_empty() {
        Err(SketchError::new(
            "INVALID_ID",
            "source IDs must be nonempty strings",
        ))
    } else {
        Ok(())
    }
}
pub fn finite(value: f64) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SketchError::new(
            "INVALID_NUMBER",
            "expected a finite number",
        ))
    }
}
pub fn plane(value: &Plane) -> Result<RigidPlaneFrame> {
    Ok(RigidPlaneFrame::new(
        value.origin,
        value.x_axis,
        value.y_axis,
    )?)
}
pub fn domain(value: &Domain) -> Result<RectDomain> {
    Ok(RectDomain::new(value.minimum, value.maximum)?)
}
#[derive(Clone, Debug, PartialEq)]
pub enum SourceGeometry {
    Line(Segment2),
    Circle(Circle2),
    Arc(Arc2),
}
/// The room a fitted domain leaves past the sources, as a share of its larger span.
const FIT_DOMAIN_ROOM: f64 = 0.25;

/// Calls `include` with every point and radius a curve reaches: a line's two ends, a circle's
/// centre and radius, an arc's ends and each point where it crosses an axis between them.
pub(crate) fn curve_reach(shape: &SourceGeometry, include: &mut impl FnMut(Vec2, f64)) {
    match shape {
        SourceGeometry::Line(segment) => {
            include(segment.start, 0.0);
            include(segment.end, 0.0);
        }
        SourceGeometry::Circle(circle) => include(circle.center, circle.radius),
        SourceGeometry::Arc(arc) => {
            include(arc.start, 0.0);
            include(arc.end, 0.0);
            // Between its end points, an arc reaches furthest where it crosses an axis.
            let (start, sweep, radius) = (arc.start_angle(), arc.sweep(), arc.radius());
            for quarter in 0..4 {
                let angle = f64::from(quarter) * FRAC_PI_2;
                let turned = if sweep < 0.0 {
                    start - angle
                } else {
                    angle - start
                };
                if turned.rem_euclid(TAU) <= sweep.abs() {
                    let (sin, cos) = angle.sin_cos();
                    include(
                        [arc.center[0] + radius * cos, arc.center[1] + radius * sin],
                        0.0,
                    );
                }
            }
        }
    }
}

/// `domain` grown, never shrunk, on each side the box `low`..`high` passes, with room to spare.
pub(crate) fn domain_holding(domain: &Domain, low: Vec2, high: Vec2) -> Domain {
    let low = [low[0].min(domain.minimum[0]), low[1].min(domain.minimum[1])];
    let high = [
        high[0].max(domain.maximum[0]),
        high[1].max(domain.maximum[1]),
    ];
    let room = FIT_DOMAIN_ROOM * (high[0] - low[0]).max(high[1] - low[1]);
    let mut grown = domain.clone();
    for axis in 0..2 {
        if low[axis] < grown.minimum[axis] {
            grown.minimum[axis] = low[axis] - room;
        }
        if high[axis] > grown.maximum[axis] {
            grown.maximum[axis] = high[axis] + room;
        }
    }
    grown
}

/// `document` with its domain grown to hold the curves `sources`, or `None` when they already
/// lie inside it.
pub(crate) fn holding(document: &Document, sources: &[String]) -> Result<Option<Document>> {
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut include = |at: Vec2, reach: f64| {
        for axis in 0..2 {
            low[axis] = low[axis].min(at[axis] - reach);
            high[axis] = high[axis].max(at[axis] + reach);
        }
    };
    for id in sources {
        curve_reach(&source_geometry(document, id)?, &mut include);
    }
    let domain = &document.domain;
    if (0..2).all(|axis| low[axis] >= domain.minimum[axis] && high[axis] <= domain.maximum[axis]) {
        return Ok(None);
    }
    let mut wider = document.clone();
    wider.domain = domain_holding(domain, low, high);
    Ok(Some(wider))
}

pub fn source_geometry(document: &Document, entity_id: &str) -> Result<SourceGeometry> {
    let entity = document
        .entity(entity_id)
        .ok_or_else(|| SketchError::new("MISSING_SOURCE", format!("missing entity {entity_id}")))?;
    let point = |key: &str| {
        document
            .point(key)
            .map(|p| p.position)
            .ok_or_else(|| SketchError::new("MISSING_SOURCE", format!("missing point {key}")))
    };
    Ok(match entity {
        Entity::Line { start, end, .. } => {
            SourceGeometry::Line(Segment2::new(point(start)?, point(end)?)?)
        }
        Entity::Circle { center, radius, .. } => {
            SourceGeometry::Circle(Circle2::new(point(center)?, *radius)?)
        }
        Entity::Arc {
            start,
            end,
            center,
            clockwise,
            ..
        } => SourceGeometry::Arc(Arc2::new(
            point(start)?,
            point(end)?,
            point(center)?,
            *clockwise,
        )?),
    })
}
pub fn validate_document(document: &Document) -> Result<()> {
    if document.format != "easel.sources" || document.version != 1 || document.units != "mm" {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "expected easel.sources version1 in millimetres",
        ));
    }
    id(&document.id)?;
    plane(&document.plane)?;
    domain(&document.domain)?;
    finite(document.drawing_axis_angle)?;
    let mut ids = BTreeSet::new();
    for point in &document.points {
        validate_point(point)?;
        if !ids.insert(point.id.as_str()) {
            return Err(SketchError::new(
                "DUPLICATE_ID",
                "duplicate point/entity ID",
            ));
        }
    }
    for entity in &document.entities {
        validate_entity_value(entity)?;
        if !ids.insert(entity.id()) {
            return Err(SketchError::new(
                "DUPLICATE_ID",
                "duplicate point/entity ID",
            ));
        }
        source_geometry(document, entity.id())?;
    }
    Ok(())
}

pub fn validate_point(point: &Point) -> Result<()> {
    id(&point.id)?;
    for v in point.position {
        finite(v)?;
    }
    if !["authored", "implicit_center", "auxiliary"].contains(&point.role.as_str()) {
        return Err(SketchError::new("INVALID_ROLE", "unsupported point role"));
    }
    Ok(())
}
pub fn validate_entity_value(entity: &Entity) -> Result<()> {
    id(entity.id())?;
    for reference in entity.point_ids() {
        id(reference)?;
    }
    match entity {
        Entity::Line { extension, .. }
            if !["none", "infinite_support"].contains(&extension.as_str()) =>
        {
            return Err(SketchError::new(
                "INVALID_EXTENSION",
                "unsupported line extension",
            ))
        }
        Entity::Arc { extension, .. }
            if !["none", "tangent_rays"].contains(&extension.as_str()) =>
        {
            return Err(SketchError::new(
                "INVALID_EXTENSION",
                "unsupported arc extension",
            ))
        }
        Entity::Circle { radius, .. } => {
            finite(*radius)?;
            if *radius <= 0.0 {
                return Err(SketchError::new(
                    "INVALID_SIZE",
                    "circle radius must be positive",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn moved_point(document: &Document, key: &str, position: Vec2) -> Result<Document> {
    for v in position {
        finite(v)?;
    }
    let mut raw = document.clone();
    let point = raw
        .points
        .iter_mut()
        .find(|p| p.id == key)
        .ok_or_else(|| SketchError::new("MISSING_SOURCE", "missing point"))?;
    if point.position == position {
        return Ok(raw);
    }
    point.position = position;
    raw.revision = raw
        .revision
        .checked_add(1)
        .ok_or_else(|| SketchError::new("REVISION_OVERFLOW", "source revision exhausted"))?;
    validate_document(&raw)?;
    Ok(raw)
}
pub fn placed(document: &Document, value: Plane) -> Result<Document> {
    let mut raw = document.clone();
    if raw.plane == value {
        return Ok(raw);
    }
    raw.plane = value;
    raw.revision = raw
        .revision
        .checked_add(1)
        .ok_or_else(|| SketchError::new("REVISION_OVERFLOW", "source revision exhausted"))?;
    validate_document(&raw)?;
    Ok(raw)
}
pub fn with_drawing_axes(document: &Document, angle: f64) -> Result<Document> {
    finite(angle)?;
    let mut raw = document.clone();
    if raw.drawing_axis_angle == angle {
        return Ok(raw);
    }
    raw.drawing_axis_angle = angle;
    raw.revision = raw
        .revision
        .checked_add(1)
        .ok_or_else(|| SketchError::new("REVISION_OVERFLOW", "source revision exhausted"))?;
    Ok(raw)
}
pub fn drawing_coordinates(document: &Document, point: Vec2, inverse: bool) -> Result<Vec2> {
    let [x, y] = point;
    finite(x)?;
    finite(y)?;
    let (c, s) = (
        document.drawing_axis_angle.cos(),
        document.drawing_axis_angle.sin(),
    );
    let result = if inverse {
        [c * x + s * y, c * y - s * x]
    } else {
        [c * x - s * y, s * x + c * y]
    };
    for v in result {
        finite(v)?;
    }
    Ok(result)
}
pub fn validate_recipe(recipe: &RegionRecipe) -> Result<()> {
    if recipe.format != "easel.region-recipe" || recipe.version != 1 {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported region recipe",
        ));
    }
    id(&recipe.document_id)?;
    id(&recipe.operation_id)?;
    let mut ids = BTreeSet::new();
    for key in &recipe.source_ids {
        id(key)?;
        if !ids.insert(key) {
            return Err(SketchError::new("DUPLICATE_ID", "duplicate recipe source"));
        }
    }
    if recipe.intervals.is_empty() || recipe.boundary_signature.is_empty() {
        return Err(SketchError::new(
            "INVALID_RECIPE",
            "recipe needs source intervals and boundary signature",
        ));
    }
    for keys in &recipe.boundary_signature {
        if keys.is_empty() {
            return Err(SketchError::new(
                "INVALID_RECIPE",
                "empty boundary signature loop",
            ));
        }
        for (source, role, direction) in keys {
            if !source.is_empty() && !ids.contains(source) {
                return Err(SketchError::new(
                    "INVALID_RECIPE",
                    "signature source outside scope",
                ));
            }
            id(role)?;
            if ![-1, 1].contains(direction) {
                return Err(SketchError::new(
                    "INVALID_RECIPE",
                    "invalid signature direction",
                ));
            }
        }
    }
    for span in &recipe.intervals {
        id(&span.role)?;
        finite(span.parameter_start)?;
        finite(span.parameter_end)?;
        if span.parameter_start == span.parameter_end
            || span.source_id.as_ref().is_some_and(|x| !ids.contains(x))
        {
            return Err(SketchError::new(
                "INVALID_RECIPE",
                "invalid source boundary interval",
            ));
        }
    }
    let witness = &recipe.witness;
    id(&witness.role)?;
    finite(witness.parameter)?;
    finite(witness.normal_offset)?;
    if witness.normal_offset <= 0.0 || witness.source_id.as_ref().is_some_and(|x| !ids.contains(x))
    {
        return Err(SketchError::new(
            "INVALID_RECIPE",
            "invalid source-relative witness",
        ));
    }
    Ok(())
}
pub fn operation_order(operations: &[Operation], output_id: Option<&str>) -> Result<Vec<String>> {
    let mut table = BTreeMap::new();
    for operation in operations {
        id(&operation.id)?;
        if table.insert(operation.id.as_str(), operation).is_some() {
            return Err(SketchError::new("DUPLICATE_ID", "duplicate operation ID"));
        }
    }
    for op in operations {
        for key in &op.inputs {
            if !table.contains_key(key.as_str()) {
                return Err(SketchError::new(
                    "MISSING_INPUT",
                    format!("missing input of {}", op.id),
                ));
            }
        }
    }
    if output_id.is_some_and(|x| !table.contains_key(x)) {
        return Err(SketchError::new(
            "MISSING_OUTPUT",
            "output operation is missing",
        ));
    }
    let roots: Vec<&str> = output_id
        .map(|key| vec![key])
        .unwrap_or_else(|| table.keys().copied().collect());
    let mut states = BTreeMap::new();
    let mut ordered = vec![];
    for root in roots {
        let mut stack = vec![(root, false)];
        while let Some((key, exiting)) = stack.pop() {
            if exiting {
                states.insert(key, 2);
                ordered.push(key.to_string());
            } else {
                match states.get(key) {
                    Some(1) => {
                        return Err(SketchError::new("CYCLE", "operation links contain a cycle"))
                    }
                    Some(2) => continue,
                    _ => {}
                }
                states.insert(key, 1);
                stack.push((key, true));
                for child in table[key].inputs.iter().rev() {
                    stack.push((child, false));
                }
            }
        }
    }
    Ok(ordered)
}
pub fn validate_operation(op: &Operation) -> Result<()> {
    id(&op.id)?;
    for key in op
        .inputs
        .iter()
        .chain(op.sources.iter())
        .chain(op.rings.iter().flatten())
    {
        id(key)?;
    }
    finite(op.blend_width)?;
    if op.blend_width < 0.0 || (!op.kind.is_smooth() && op.blend_width != 0.0) {
        return Err(SketchError::new(
            "INVALID_BLEND",
            "invalid smooth blend width",
        ));
    }
    let valid = match op.kind {
        OperationKind::Circle | OperationKind::Left | OperationKind::Right => {
            op.sources.len() == 1
                && op.inputs.is_empty()
                && op.rings.is_empty()
                && op.recipe.is_none()
        }
        OperationKind::Path => {
            !op.rings.is_empty()
                && op.rings.iter().all(|x| !x.is_empty())
                && op.inputs.is_empty()
                && op.sources.is_empty()
                && op.recipe.is_none()
        }
        OperationKind::Pick => {
            !op.sources.is_empty()
                && op.inputs.is_empty()
                && op.rings.is_empty()
                && op.recipe.is_some()
        }
        _ => {
            op.inputs.len() == 2
                && op.sources.is_empty()
                && op.rings.is_empty()
                && op.recipe.is_none()
        }
    };
    if !valid {
        return Err(SketchError::new(
            "INVALID_OPERATION",
            "operation inputs do not match its kind",
        ));
    }
    if let Some(recipe) = &op.recipe {
        validate_recipe(recipe)?;
    }
    Ok(())
}
pub fn validate_model(model: &Model) -> Result<()> {
    if model.format != "easel.model" || ![1, 2, 3, 4].contains(&model.version) {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported saved model",
        ));
    }
    id(&model.name)?;
    validate_document(&model.document)?;
    operation_order(&model.operations, None)?;
    if let Some(output) = &model.output_id {
        operation_order(&model.operations, Some(output))?;
    }
    for op in &model.operations {
        validate_operation(op)?;
        if model.version == 1 && matches!(op.kind, OperationKind::Left | OperationKind::Right) {
            return Err(SketchError::new(
                "UNSUPPORTED_SCHEMA",
                "side regions need model version 2",
            ));
        }
        for source in op.source_ids() {
            if model.document.entity(&source).is_none() {
                return Err(SketchError::new(
                    "MISSING_SOURCE",
                    format!("missing source {source}"),
                ));
            }
        }
        if op.kind == OperationKind::Circle
            && !matches!(
                model.document.entity(&op.sources[0]),
                Some(Entity::Circle { .. })
            )
        {
            return Err(SketchError::new(
                "INVALID_SOURCE",
                "circle operation needs a circle entity",
            ));
        }
        if let Some(recipe) = &op.recipe {
            validate_recipe(recipe)?;
        }
        if matches!(op.kind, OperationKind::Left | OperationKind::Right)
            && !matches!(
                model.document.entity(&op.sources[0]),
                Some(Entity::Line { .. } | Entity::Arc { .. })
            )
        {
            return Err(SketchError::new(
                "INVALID_SOURCE",
                "a side region needs one line or arc",
            ));
        }
        if matches!(op.kind, OperationKind::Left | OperationKind::Right) {
            match model.document.entity(&op.sources[0]) {
                Some(Entity::Line { extension, .. }) if extension != "infinite_support" => {
                    return Err(SketchError::new(
                        "INVALID_EXTENSION",
                        "a side line requires infinite_support",
                    ));
                }
                Some(Entity::Arc { extension, .. }) if extension != "tangent_rays" => {
                    return Err(SketchError::new(
                        "INVALID_EXTENSION",
                        "a side arc requires tangent_rays",
                    ));
                }
                _ => {}
            }
        }
    }
    crate::tape::validate(model)?;
    crate::blends::validate(model)?;
    crate::solver::validate_constraints(&model.document, &model.constraints)?;
    Ok(())
}
pub fn validate_workspace(workspace: &Workspace) -> Result<()> {
    if workspace.format != "easel.workspace" || workspace.version != 1 {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported workspace",
        ));
    }
    let mut ids = BTreeSet::new();
    for model in &workspace.sketches {
        validate_model(model)?;
        if !ids.insert(model.id()) {
            return Err(SketchError::new("DUPLICATE_ID", "duplicate sketch ID"));
        }
    }
    if workspace
        .active_sketch_id
        .as_ref()
        .is_some_and(|x| !ids.contains(x.as_str()))
    {
        return Err(SketchError::new(
            "MISSING_SKETCH",
            "active sketch is missing",
        ));
    }
    Ok(())
}

pub fn validate_collection(collection: &Collection) -> Result<()> {
    if collection.format != "easel.collection.sources"
        || collection.version != 1
        || collection.units != "mm"
    {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported source collection",
        ));
    }
    let mut ids = BTreeSet::new();
    for document in &collection.sketches {
        validate_document(document)?;
        if !ids.insert(document.id.as_str()) {
            return Err(SketchError::new("DUPLICATE_ID", "duplicate sketch ID"));
        }
    }
    if collection
        .active_sketch_id
        .as_ref()
        .is_some_and(|key| !ids.contains(key.as_str()))
    {
        return Err(SketchError::new(
            "MISSING_SKETCH",
            "active sketch is missing",
        ));
    }
    Ok(())
}
pub fn collection_with(
    collection: &Collection,
    document: Document,
    activate: bool,
) -> Result<Collection> {
    validate_document(&document)?;
    let id = document.id.clone();
    let mut candidate = collection.clone();
    if let Some(slot) = candidate.sketches.iter_mut().find(|d| d.id == id) {
        *slot = document;
    } else {
        candidate.sketches.push(document);
    }
    if activate {
        candidate.active_sketch_id = Some(id);
    }
    validate_collection(&candidate)?;
    Ok(candidate)
}
pub fn collection_activate(
    collection: &Collection,
    sketch_id: Option<String>,
) -> Result<Collection> {
    let mut candidate = collection.clone();
    candidate.active_sketch_id = sketch_id;
    validate_collection(&candidate)?;
    Ok(candidate)
}
pub fn revised_model(model: &Model, mut candidate: Model) -> Result<Model> {
    candidate.document.revision = model.revision();
    validate_model(&candidate)?;
    if candidate == *model {
        return Ok(candidate);
    }
    candidate.document.revision = candidate
        .document
        .revision
        .checked_add(1)
        .ok_or_else(|| SketchError::new("REVISION_OVERFLOW", "source revision exhausted"))?;
    Ok(candidate)
}
pub fn validate_workspace_selection(workspace: &Workspace) -> Result<()> {
    let mut ids = BTreeSet::new();
    for model in &workspace.sketches {
        if !ids.insert(model.id()) {
            return Err(SketchError::new("DUPLICATE_ID", "duplicate sketch ID"));
        }
    }
    if workspace
        .active_sketch_id
        .as_ref()
        .is_some_and(|id| !ids.contains(id.as_str()))
    {
        return Err(SketchError::new(
            "MISSING_SKETCH",
            "active sketch is missing",
        ));
    }
    Ok(())
}
