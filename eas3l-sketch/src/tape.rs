//! Ordered sketch authoring. Its ordinary checked graph is derived on edits only.
use crate::commands::{apply_drawing, finish, reject, CommandOutcome, CommandResult};
use crate::document::{operation_order, source_geometry, SourceGeometry};
use crate::interaction::{DrawingIntent, DrawingKind};
use crate::{Result, SketchError};
use eas3l_model::sketch::{
    AuthoringTape, Document, Entity, Model, Operation, OperationKind, TapeEntry,
};
use eas3l_sdf::field2::{BoundaryRegion, Vec2};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

fn mode(value: &str) -> Result<Option<OperationKind>> {
    Ok(Some(match value {
        "UNION" => OperationKind::Union,
        "DIFFERENCE" => OperationKind::Difference,
        "INTERSECTION" => OperationKind::Intersection,
        "SMOOTH_UNION" => OperationKind::SmoothUnion,
        "SMOOTH_DIFFERENCE" => OperationKind::SmoothDifference,
        "SMOOTH_INTERSECTION" => OperationKind::SmoothIntersection,
        "SEPARATE" => return Ok(None),
        _ => {
            return Err(SketchError::new(
                "INVALID_OPERATION",
                "unsupported tape Boolean",
            ))
        }
    }))
}

fn side(value: &str) -> Result<()> {
    if ["LEFT", "MIDDLE", "RIGHT"].contains(&value) {
        Ok(())
    } else {
        Err(SketchError::new(
            "INVALID_SIDE",
            "choose Left, Middle or Right",
        ))
    }
}

pub(crate) fn fresh(model: &Model, base: &str) -> String {
    let mut id = base.to_string();
    while model.operation(&id).is_some()
        || model.document.entity(&id).is_some()
        || model.document.point(&id).is_some()
        || model.tape.as_ref().is_some_and(|t| {
            t.entries.iter().any(|e| e.id == id || e.join_id == id) || t.output_id == id
        })
    {
        id.push('_');
    }
    id
}

fn contributors(model: &Model, output: &str) -> Result<Vec<String>> {
    let mut ids = BTreeSet::new();
    for id in operation_order(&model.operations, Some(output))? {
        ids.extend(model.operation(&id).expect("checked graph").source_ids());
    }
    Ok(ids.into_iter().collect())
}

pub(crate) fn geometry_kind(document: &Document, ids: &[String]) -> &'static str {
    if ids.len() != 1 {
        return "PATH";
    }
    match document.entity(&ids[0]) {
        Some(Entity::Line { .. }) => "LINE",
        Some(Entity::Arc { .. }) => "ARC",
        Some(Entity::Circle { .. }) => "CIRCLE",
        None => "PATH",
    }
}

fn ordinary_fold(model: &Model, output: &str, entries: &mut Vec<TapeEntry>) -> Result<bool> {
    let op = model.operation(output).expect("validated output");
    if op.kind.is_leaf() {
        if entries
            .iter()
            .any(|entry| entry.operation_id.as_deref() == Some(output))
        {
            return Ok(false);
        }
        let ids = op.source_ids();
        entries.push(TapeEntry {
            id: output.into(),
            operation_id: Some(output.into()),
            kind: if op.kind == OperationKind::Pick {
                "PATH"
            } else {
                geometry_kind(&model.document, &ids)
            }
            .into(),
            source_ids: ids,
            boolean: "UNION".into(),
            blend_width: 0.0,
            side: match op.kind {
                OperationKind::Left => "LEFT",
                OperationKind::Right => "RIGHT",
                _ => "MIDDLE",
            }
            .into(),
            join_id: fresh(model, &format!("{output}:tape:join")),
        });
        return Ok(true);
    }
    if !model
        .operation(&op.inputs[1])
        .is_some_and(|right| right.kind.is_leaf())
        || !ordinary_fold(model, &op.inputs[0], entries)?
        || !ordinary_fold(model, &op.inputs[1], entries)?
    {
        return Ok(false);
    }
    let last = entries.last_mut().expect("right operand");
    last.boolean = serde_json::to_value(op.kind)
        .expect("Boolean kind")
        .as_str()
        .expect("kind name")
        .into();
    last.blend_width = op.blend_width;
    Ok(true)
}

/// Reading legacy authoring never converts it or invents a new graph order.
pub(crate) fn initial(model: &Model) -> Result<AuthoringTape> {
    if let Some(tape) = &model.tape {
        return Ok(tape.clone());
    }
    let mut tape = AuthoringTape {
        entries: vec![],
        output_id: fresh(model, &format!("{}:tape:output", model.id())),
    };
    if let Some(output) = &model.output_id {
        let reached: BTreeSet<_> = operation_order(&model.operations, Some(output))?
            .into_iter()
            .collect();
        let dormant_leaf = model
            .operations
            .iter()
            .any(|op| op.kind.is_leaf() && !reached.contains(&op.id));
        if dormant_leaf || !ordinary_fold(model, output, &mut tape.entries)? {
            tape.entries.clear();
            tape.entries.push(TapeEntry {
                id: output.clone(),
                operation_id: Some(output.clone()),
                source_ids: contributors(model, output)?,
                boolean: "UNION".into(),
                blend_width: 0.0,
                side: "MIDDLE".into(),
                kind: "EXISTING".into(),
                join_id: fresh(model, &format!("{output}:tape:join")),
            });
        }
    }
    let owned: BTreeSet<_> = model
        .operations
        .iter()
        .flat_map(Operation::source_ids)
        .collect();
    for entity in &model.document.entities {
        if entity.construction() || owned.contains(entity.id()) {
            continue;
        }
        let ids = vec![entity.id().to_string()];
        tape.entries.push(TapeEntry {
            id: entity.id().into(),
            operation_id: None,
            kind: geometry_kind(&model.document, &ids).into(),
            source_ids: ids,
            boolean: "UNION".into(),
            blend_width: 0.0,
            side: "MIDDLE".into(),
            join_id: fresh(model, &format!("{}:tape:join", entity.id())),
        });
    }
    Ok(tape)
}

fn combine(id: String, kind: OperationKind, inputs: Vec<String>, width: f64) -> Operation {
    Operation {
        id,
        kind,
        inputs,
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: width,
    }
}

fn generated(tape: &AuthoringTape) -> Result<Vec<Operation>> {
    let mut operations = vec![];
    let mut previous: Option<String> = None;
    for entry in &tape.entries {
        let boolean = mode(&entry.boolean)?;
        let Some(operand) = &entry.operation_id else {
            continue;
        };
        let input = match (&previous, boolean) {
            (Some(target), Some(kind)) => combine(
                entry.join_id.clone(),
                kind,
                vec![target.clone(), operand.clone()],
                entry.blend_width,
            ),
            _ => combine(
                entry.join_id.clone(),
                OperationKind::Union,
                vec![operand.clone(), operand.clone()],
                0.0,
            ),
        };
        previous = Some(entry.join_id.clone());
        operations.push(input);
    }
    if let Some(last) = operations.last() {
        let mut root = last.clone();
        root.id = tape.output_id.clone();
        operations.push(root);
    }
    Ok(operations)
}

pub(crate) fn rebuild(model: &mut Model) -> Result<()> {
    let tape = model.tape.as_ref().expect("authoring tape");
    let ids: BTreeSet<_> = tape
        .entries
        .iter()
        .map(|entry| entry.join_id.as_str())
        .chain(std::iter::once(tape.output_id.as_str()))
        .collect();
    model.operations.retain(|op| !ids.contains(op.id.as_str()));
    let operations = generated(tape)?;
    model.output_id = (!operations.is_empty()).then(|| tape.output_id.clone());
    model.operations.extend(operations);
    Ok(())
}

/// Structural authoring validation, with no geometry compile in the draw hot path.
pub fn validate(model: &Model) -> Result<()> {
    let Some(tape) = &model.tape else {
        return Ok(());
    };
    if model.version < 2 {
        return Err(SketchError::new(
            "UNSUPPORTED_SCHEMA",
            "ordered tape needs model version 2",
        ));
    }
    crate::document::id(&tape.output_id)?;
    let mut ids = BTreeSet::from([tape.output_id.as_str()]);
    let generated_ids: BTreeSet<_> = tape
        .entries
        .iter()
        .map(|entry| entry.join_id.as_str())
        .chain(std::iter::once(tape.output_id.as_str()))
        .collect();
    for entry in &tape.entries {
        crate::document::id(&entry.id)?;
        crate::document::id(&entry.join_id)?;
        if !ids.insert(entry.id.as_str()) || !ids.insert(entry.join_id.as_str()) {
            return Err(SketchError::new(
                "DUPLICATE_ID",
                "duplicate tape entry or generated operation",
            ));
        }
        let kind = mode(&entry.boolean)?;
        side(&entry.side)?;
        if !entry.blend_width.is_finite()
            || entry.blend_width < 0.0
            || (entry.blend_width != 0.0 && !kind.is_some_and(OperationKind::is_smooth))
        {
            return Err(SketchError::new(
                "INVALID_BLEND",
                "invalid tape blend width",
            ));
        }
        if !["LINE", "ARC", "CIRCLE", "PATH", "EXISTING"].contains(&entry.kind.as_str())
            || entry.source_ids.is_empty()
        {
            return Err(SketchError::new(
                "INVALID_TAPE",
                "invalid tape operand kind or sources",
            ));
        }
        let sources: BTreeSet<_> = entry.source_ids.iter().collect();
        if sources.len() != entry.source_ids.len()
            || sources.iter().any(|id| model.document.entity(id).is_none())
        {
            return Err(SketchError::new(
                "MISSING_SOURCE",
                "invalid tape source references",
            ));
        }
        if let Some(operand) = &entry.operation_id {
            if model.operation(operand).is_none()
                || operand == &tape.output_id
                || tape.entries.iter().any(|other| other.join_id == *operand)
            {
                return Err(SketchError::new(
                    "INVALID_TAPE",
                    "tape operand cannot depend on a generated prefix",
                ));
            }
            if entry.kind != "EXISTING"
                && !model
                    .operation(operand)
                    .expect("checked operand")
                    .kind
                    .is_leaf()
            {
                return Err(SketchError::new(
                    "INVALID_TAPE",
                    "an ordinary tape operand must be a leaf",
                ));
            }
            if entry.kind != "EXISTING" {
                let actual: BTreeSet<_> = model
                    .operation(operand)
                    .expect("checked operand")
                    .source_ids()
                    .into_iter()
                    .collect();
                let recorded: BTreeSet<_> = entry.source_ids.iter().cloned().collect();
                if actual != recorded {
                    return Err(SketchError::new(
                        "INVALID_TAPE",
                        "tape entry sources differ from its operand",
                    ));
                }
            }
            if operation_order(&model.operations, Some(operand))?
                .iter()
                .any(|id| generated_ids.contains(id.as_str()))
            {
                return Err(SketchError::new(
                    "INVALID_TAPE",
                    "an operand cannot depend on a generated tape prefix",
                ));
            }
            if entry.side != "MIDDLE" {
                let op = model.operation(operand).expect("checked operand");
                let expected = if entry.side == "LEFT" {
                    OperationKind::Left
                } else {
                    OperationKind::Right
                };
                if op.kind != expected
                    || op.sources != entry.source_ids
                    || !["LINE", "ARC"].contains(&entry.kind.as_str())
                {
                    return Err(SketchError::new(
                        "INVALID_TAPE",
                        "side and its operand disagree",
                    ));
                }
            }
        } else if entry.side != "MIDDLE" {
            return Err(SketchError::new(
                "INVALID_TAPE",
                "a side region must have an operand",
            ));
        }
    }
    for expected in generated(tape)? {
        if model.operation(&expected.id) != Some(&expected) {
            return Err(SketchError::new(
                "INVALID_TAPE",
                "saved tape graph differs from its ordered entries",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct EntryView {
    pub id: String,
    pub operation_id: Option<String>,
    pub source_ids: Vec<String>,
    pub boolean: String,
    pub blend_width: f64,
    pub side: String,
    pub kind: String,
    pub is_base: bool,
    pub join_id: String,
}

pub fn entries(model: &Model) -> Result<Vec<EntryView>> {
    crate::document::validate_model(model)?;
    let tape = initial(model)?;
    let mut first = true;
    Ok(tape
        .entries
        .iter()
        .map(|entry| {
            let is_base = entry.operation_id.is_some() && (first || entry.boolean == "SEPARATE");
            if entry.operation_id.is_some() {
                first = false;
            }
            EntryView {
                id: entry.id.clone(),
                operation_id: entry.operation_id.clone(),
                source_ids: entry.source_ids.clone(),
                boolean: entry.boolean.clone(),
                blend_width: entry.blend_width,
                side: entry.side.clone(),
                kind: entry.kind.clone(),
                is_base,
                join_id: entry.join_id.clone(),
            }
        })
        .collect())
}

/// Left/right of the complete directed finite arc plus its outward tangent rays.
fn on_left(geometry: &SourceGeometry, at: Vec2) -> Result<bool> {
    let cross = |t: Vec2, p: Vec2| t[0] * (at[1] - p[1]) - t[1] * (at[0] - p[0]);
    match geometry {
        SourceGeometry::Line(line) => Ok(cross(line.direction(), line.start) > 0.0),
        SourceGeometry::Arc(arc) => {
            let mut nearest = (f64::INFINITY, 0.0);
            let mut include = |p: Vec2, tangent: Vec2| {
                let distance = crate::topology::distance(p, at);
                if distance < nearest.0 {
                    nearest = (distance, cross(tangent, p));
                }
            };
            for f in [0.0, 1.0] {
                include(arc.point_at(f)?, arc.tangent_at(f)?);
            }
            let v = [at[0] - arc.center[0], at[1] - arc.center[1]];
            let angle = v[1].atan2(v[0]);
            if v != [0.0, 0.0] && arc.contains_angle(angle)? {
                let f = if arc.clockwise {
                    (arc.start_angle() - angle).rem_euclid(std::f64::consts::TAU)
                } else {
                    (angle - arc.start_angle()).rem_euclid(std::f64::consts::TAU)
                } / arc.sweep().abs();
                let f = f.clamp(0.0, 1.0);
                include(arc.point_at(f)?, arc.tangent_at(f)?);
            }
            for (i, ray) in arc.tangent_extensions()?.iter().enumerate() {
                let d = ((at[0] - ray.origin[0]) * ray.direction[0]
                    + (at[1] - ray.origin[1]) * ray.direction[1])
                    .max(0.0);
                include(ray.point_at(d)?, arc.tangent_at(i as f64)?);
            }
            Ok(nearest.1 > 0.0)
        }
        SourceGeometry::Circle(_) => Err(SketchError::new(
            "INVALID_SOURCE",
            "sides apply to a line or arc",
        )),
    }
}

pub fn side_region(
    document: &Document,
    source: &str,
    left: bool,
    operation: &str,
) -> Result<BoundaryRegion> {
    let geometry = source_geometry(document, source)?;
    let mut supported = document.clone();
    set_extension(&mut supported, source, true)?;
    let arrangement = crate::topology::build_arrangement(&supported, Some(&[source.to_string()]))?;
    let mut kept = vec![];
    for cell in &arrangement.cells {
        if on_left(&geometry, cell.witness)? == left {
            kept.push(cell);
        }
    }
    crate::topology::region_from_cells(&arrangement, &kept, operation)
}

fn set_extension(document: &mut Document, source: &str, supported: bool) -> Result<()> {
    match document.entities.iter_mut().find(|e| e.id() == source) {
        Some(Entity::Line { extension, .. }) => {
            *extension = if supported {
                "infinite_support"
            } else {
                "none"
            }
            .into()
        }
        Some(Entity::Arc { extension, .. }) => {
            *extension = if supported { "tangent_rays" } else { "none" }.into()
        }
        _ => {
            return Err(SketchError::new(
                "INVALID_SOURCE",
                "a side needs a line or arc",
            ))
        }
    }
    Ok(())
}

pub fn apply(
    model: &Model,
    intent: &DrawingIntent,
    id_base: &str,
    boolean: &str,
    curve_side: &str,
    dimensions: &BTreeMap<String, f64>,
) -> CommandResult<CommandOutcome> {
    mode(boolean)?;
    side(curve_side)?;
    let mut tape = initial(model)?;
    if tape.entries.iter().any(|e| e.id == id_base) {
        return Err(reject("DUPLICATE_ID", "tape entry already exists"));
    }
    let mut raw = model.clone();
    raw.version = raw.version.max(2);
    raw.tape = None;
    let old_entities = raw.document.entities.len();
    let old_operations = raw.operations.len();
    let old_constraints = raw.constraints.len();
    // Reuse geometry/solver contracts. The legacy material proposal is examined below,
    // never applied alongside a side or a short/ambiguous Middle boundary.
    let outcome = apply_drawing(&raw, intent, id_base, "SEPARATE", None, dimensions)?;
    let mut candidate = outcome.model;
    if intent.kind == DrawingKind::Rectangle {
        for constraint in &mut candidate.constraints[old_constraints..] {
            if matches!(
                constraint.kind,
                eas3l_model::sketch::ConstraintKind::Horizontal
                    | eas3l_model::sketch::ConstraintKind::Vertical
            ) && constraint.id.starts_with(&format!("{id_base}:rectangle"))
            {
                constraint.provenance = eas3l_model::sketch::ConstraintProvenance::Intrinsic;
            }
        }
    }
    let source_ids: Vec<_> = candidate.document.entities[old_entities..]
        .iter()
        .map(|e| e.id().to_string())
        .collect();
    let is_curve = matches!(intent.kind, DrawingKind::Line | DrawingKind::Arc);
    let curve_side = if is_curve { curve_side } else { "MIDDLE" };
    let mut materials: Vec<_> = candidate.operations[old_operations..]
        .iter()
        .filter(|op| {
            !is_curve
                || (curve_side == "MIDDLE"
                    && op.kind == OperationKind::Path
                    && op.source_ids().len() >= 3
                    && op.source_ids().iter().any(|id| source_ids.contains(id)))
        })
        .cloned()
        .collect();
    candidate.operations.truncate(old_operations);
    if is_curve {
        set_extension(
            &mut candidate.document,
            &source_ids[0],
            curve_side != "MIDDLE",
        )?;
        if curve_side != "MIDDLE" {
            materials = vec![Operation {
                id: fresh(&candidate, &format!("{id_base}:profile")),
                kind: if curve_side == "LEFT" {
                    OperationKind::Left
                } else {
                    OperationKind::Right
                },
                sources: source_ids.clone(),
                inputs: vec![],
                rings: vec![],
                recipe: None,
                blend_width: 0.0,
            }];
        }
    }
    if materials.len() > 1 {
        materials.clear(); // Keep ambiguous finite geometry editable; Make Face is explicit.
    }
    if is_curve && curve_side == "MIDDLE" {
        let owned: BTreeSet<_> = raw
            .operations
            .iter()
            .filter(|op| op.kind.is_leaf())
            .flat_map(Operation::source_ids)
            .collect();
        let tolerance = eas3l_sdf::field2::length_tolerance(crate::topology::distance(
            candidate.document.domain.minimum,
            candidate.document.domain.maximum,
        ));
        materials.retain(|material| {
            let ring: BTreeSet<_> = material.source_ids().into_iter().collect();
            let ends: Vec<_> = candidate
                .document
                .entities
                .iter()
                .filter(|e| ring.contains(e.id()))
                .flat_map(|entity| match entity {
                    Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => vec![
                        candidate
                            .document
                            .point(start)
                            .expect("source start")
                            .position,
                        candidate.document.point(end).expect("source end").position,
                    ],
                    _ => vec![],
                })
                .collect();
            !candidate
                .document
                .entities
                .iter()
                .filter(|e| !owned.contains(e.id()) && !ring.contains(e.id()))
                .any(|entity| match entity {
                    Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => {
                        [start, end].iter().any(|id| {
                            ends.iter().any(|p| {
                                crate::topology::distance(
                                    *p,
                                    candidate.document.point(id).expect("source end").position,
                                ) <= tolerance
                            })
                        })
                    }
                    _ => false,
                })
        });
    }
    let material = materials.pop();
    let owned = material
        .as_ref()
        .map(Operation::source_ids)
        .unwrap_or_else(|| source_ids.clone());
    if material.is_some() && is_curve && curve_side == "MIDDLE" {
        tape.entries.retain(|entry| {
            entry.operation_id.is_some() || !entry.source_ids.iter().all(|id| owned.contains(id))
        });
    }
    let entry = TapeEntry {
        id: id_base.into(),
        operation_id: material.as_ref().map(|op| op.id.clone()),
        source_ids: owned,
        boolean: boolean.into(),
        blend_width: 0.0,
        side: curve_side.into(),
        kind: if is_curve
            && material
                .as_ref()
                .is_some_and(|op| op.kind == OperationKind::Path)
        {
            "PATH".into()
        } else {
            geometry_kind(&candidate.document, &source_ids).into()
        },
        join_id: fresh(&candidate, &format!("{id_base}:tape:join")),
    };
    if let Some(material) = material {
        candidate.operations.push(material);
    }
    tape.entries.push(entry);
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    let mut created = outcome.created;
    created.remove("operation");
    created.insert("entry".into(), id_base.into());
    if let Some(output) = &candidate.output_id {
        created.insert("operation".into(), output.clone());
    }
    finish(model, candidate, false, created, outcome.report)
}

pub fn move_entries(
    model: &Model,
    selected: &[String],
    direction: &str,
) -> CommandResult<CommandOutcome> {
    if !["UP", "DOWN", "TOP", "BOTTOM"].contains(&direction) {
        return Err(reject(
            "INVALID_DIRECTION",
            "choose Up, Down, Top or Bottom",
        ));
    }
    let mut tape = initial(model)?;
    let selected: BTreeSet<_> = selected.iter().collect();
    if selected.is_empty()
        || selected
            .iter()
            .any(|id| !tape.entries.iter().any(|e| &e.id == *id))
    {
        return Err(reject("MISSING_ENTRY", "choose saved tape entries"));
    }
    let before = tape.entries.clone();
    match direction {
        "UP" => {
            for i in 1..tape.entries.len() {
                if selected.contains(&tape.entries[i].id)
                    && !selected.contains(&tape.entries[i - 1].id)
                {
                    tape.entries.swap(i, i - 1);
                }
            }
        }
        "DOWN" => {
            for i in (0..tape.entries.len().saturating_sub(1)).rev() {
                if selected.contains(&tape.entries[i].id)
                    && !selected.contains(&tape.entries[i + 1].id)
                {
                    tape.entries.swap(i, i + 1);
                }
            }
        }
        _ => tape
            .entries
            .sort_by_key(|entry| selected.contains(&entry.id) == (direction == "BOTTOM")),
    }
    if before == tape.entries {
        return finish(model, model.clone(), false, BTreeMap::new(), None);
    }
    let mut candidate = model.clone();
    candidate.version = candidate.version.max(2);
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    finish(model, candidate, false, BTreeMap::new(), None)
}

pub fn change_entry(
    model: &Model,
    entry_id: &str,
    boolean: Option<&str>,
    curve_side: Option<&str>,
    blend_width: Option<f64>,
) -> CommandResult<CommandOutcome> {
    let mut tape = initial(model)?;
    let generated: BTreeSet<_> = tape
        .entries
        .iter()
        .map(|e| e.join_id.clone())
        .chain(std::iter::once(tape.output_id.clone()))
        .collect();
    let entry = tape
        .entries
        .iter_mut()
        .find(|entry| entry.id == entry_id)
        .ok_or_else(|| reject("MISSING_ENTRY", "choose a saved tape entry"))?;
    if let Some(value) = boolean {
        mode(value)?;
        entry.boolean = value.into();
        if !mode(value)?.is_some_and(OperationKind::is_smooth) {
            entry.blend_width = 0.0;
        }
    }
    if let Some(width) = blend_width {
        entry.blend_width = width;
    }
    let mut candidate = model.clone();
    candidate.version = candidate.version.max(2);
    if let Some(value) = curve_side {
        side(value)?;
        if !["LINE", "ARC"].contains(&entry.kind.as_str()) || entry.source_ids.len() != 1 {
            return Err(reject(
                "INVALID_SIDE",
                "only a single line or arc has a side",
            ));
        }
        if value != entry.side {
            if let Some(operand) = &entry.operation_id {
                if candidate
                    .operations
                    .iter()
                    .any(|op| !generated.contains(&op.id) && op.inputs.contains(operand))
                {
                    return Err(reject(
                        "SOURCE_IN_USE",
                        "this side is used by another saved operation",
                    ));
                }
                candidate.operations.retain(|op| &op.id != operand);
            }
            entry.side = value.into();
            set_extension(
                &mut candidate.document,
                &entry.source_ids[0],
                value != "MIDDLE",
            )?;
            entry.operation_id = if value == "MIDDLE" {
                None
            } else {
                let id = fresh(&candidate, &format!("{}:profile", entry.id));
                candidate.operations.push(Operation {
                    id: id.clone(),
                    kind: if value == "LEFT" {
                        OperationKind::Left
                    } else {
                        OperationKind::Right
                    },
                    sources: entry.source_ids.clone(),
                    inputs: vec![],
                    rings: vec![],
                    recipe: None,
                    blend_width: 0.0,
                });
                Some(id)
            };
        }
    }
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    if model.tape.is_some() && candidate == *model {
        return finish(model, model.clone(), false, BTreeMap::new(), None);
    }
    finish(model, candidate, false, BTreeMap::new(), None)
}

pub fn make_face(
    model: &Model,
    references: &[String],
    id_base: &str,
    boolean: &str,
) -> CommandResult<CommandOutcome> {
    mode(boolean)?;
    let ids: BTreeSet<_> = references.iter().cloned().collect();
    if ids.len() < 3 || ids.len() != references.len() {
        return Err(reject(
            "INVALID_FACE",
            "a face group needs at least three unique finite entities",
        ));
    }
    let mut selection = model.clone();
    selection.tape = None;
    selection.operations.clear();
    selection.output_id = None;
    selection.document.entities.retain(|e| ids.contains(e.id()));
    let mut faces = crate::faces::closed_shape_operations(&selection)?
        .into_iter()
        .filter(|op| op.source_ids().into_iter().collect::<BTreeSet<_>>() == ids);
    let mut face = faces.next().ok_or_else(|| {
        reject(
            "OPEN_FACE",
            "selected finite entities do not form one simple closed boundary",
        )
    })?;
    if faces.next().is_some() {
        return Err(reject(
            "AMBIGUOUS_FACE",
            "selected sources contain competing faces",
        ));
    }
    let mut candidate = model.clone();
    candidate.version = candidate.version.max(2);
    let mut tape = initial(model)?;
    if tape.entries.iter().any(|e| e.id == id_base) {
        return Err(reject("DUPLICATE_ID", "tape entry already exists"));
    }
    face.id = fresh(&candidate, &format!("{id_base}:profile"));
    tape.entries.retain(|entry| {
        entry.operation_id.is_some() || !entry.source_ids.iter().all(|id| ids.contains(id))
    });
    tape.entries.push(TapeEntry {
        id: id_base.into(),
        operation_id: Some(face.id.clone()),
        source_ids: references.to_vec(),
        boolean: boolean.into(),
        blend_width: 0.0,
        side: "MIDDLE".into(),
        kind: "PATH".into(),
        join_id: fresh(&candidate, &format!("{id_base}:tape:join")),
    });
    candidate.operations.push(face);
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    finish(
        model,
        candidate,
        false,
        BTreeMap::from([("entry".into(), id_base.into())]),
        None,
    )
}

/// Map the legacy operation editor to authoritative ordered metadata.
pub fn change_generated(
    model: &Model,
    operation_id: &str,
    kind: Option<OperationKind>,
    inputs: Option<&[String]>,
    width: Option<f64>,
) -> Option<CommandResult<CommandOutcome>> {
    let tape = model.tape.as_ref()?;
    let entry = if operation_id == tape.output_id {
        tape.entries.iter().rev().find(|e| e.operation_id.is_some())
    } else {
        tape.entries.iter().find(|e| e.join_id == operation_id)
    }?;
    let current = model.operation(operation_id)?;
    if inputs.is_some_and(|values| values != current.inputs) {
        return Some(Err(reject(
            "LINEAR_TAPE",
            "ordered tape inputs are determined by position",
        )));
    }
    let boolean = kind.map(|kind| {
        serde_json::to_value(kind)
            .expect("operation kind")
            .as_str()
            .expect("kind name")
            .to_string()
    });
    Some(change_entry(
        model,
        &entry.id,
        boolean.as_deref(),
        None,
        width,
    ))
}

pub fn choose_region(
    model: &Model,
    point: Vec2,
    id_base: &str,
    sources: Option<&[String]>,
    restrict: bool,
) -> CommandResult<CommandOutcome> {
    let boolean = if restrict && model.output_id.is_some() {
        "INTERSECTION"
    } else {
        "SEPARATE"
    };
    append_region(model, point, id_base, sources, restrict, boolean)
}

/// Pick the cell at a point and join it to the output with a chosen Boolean. A pick that could
/// change nothing refuses: a Union inside the output, a cut or an overlap outside it.
pub fn choose_region_as(
    model: &Model,
    point: Vec2,
    id_base: &str,
    sources: Option<&[String]>,
    boolean: &str,
) -> CommandResult<CommandOutcome> {
    if let (Some(kind), Some(_)) = (mode(boolean)?, &model.output_id) {
        let inside = crate::compiler::compile_profile(model, None)?.evaluate(point)? < 0.0;
        let adds = matches!(kind, OperationKind::Union | OperationKind::SmoothUnion);
        if adds && inside {
            return Err(reject(
                "INSIDE_TARGET",
                "that region is already in the output",
            ));
        }
        if !adds && !inside {
            return Err(reject(
                "OUTSIDE_TARGET",
                "choose a region inside the current target",
            ));
        }
    }
    append_region(model, point, id_base, sources, false, boolean)
}

fn append_region(
    model: &Model,
    point: Vec2,
    id_base: &str,
    sources: Option<&[String]>,
    restrict: bool,
    boolean: &str,
) -> CommandResult<CommandOutcome> {
    let mut raw = model.clone();
    raw.tape = None;
    let before = raw.operations.len();
    let outcome = crate::commands::choose_region(&raw, point, id_base, sources, restrict)?;
    let mut candidate = outcome.model;
    let leaf = candidate.operations[before..]
        .iter()
        .find(|op| op.kind == OperationKind::Pick)
        .cloned()
        .expect("region command creates a Pick");
    candidate.operations.truncate(before);
    candidate.operations.push(leaf.clone());
    let mut tape = initial(model)?;
    if tape.entries.iter().any(|entry| entry.id == id_base) {
        return Err(reject("DUPLICATE_ID", "tape entry already exists"));
    }
    tape.entries.push(TapeEntry {
        id: id_base.into(),
        operation_id: Some(leaf.id.clone()),
        source_ids: leaf.source_ids(),
        boolean: boolean.into(),
        blend_width: 0.0,
        side: "MIDDLE".into(),
        kind: "PATH".into(),
        join_id: fresh(&candidate, &format!("{id_base}:tape:join")),
    });
    candidate.version = candidate.version.max(2);
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    let mut created = outcome.created;
    if let Some(output) = &candidate.output_id {
        created.insert("operation".into(), output.clone());
    }
    finish(model, candidate, false, created, outcome.report)
}
