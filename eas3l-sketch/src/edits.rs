//! Delete and Duplicate: sketch geometry removed with what stands on it, or copied with it.
//!
//! - Delete takes vertices, curves and shapes. A vertex takes every curve it is a point of. A
//!   curve takes every shape it bounds; the shape's other curves stay, loose. A shape named
//!   itself takes its fill and its outline, but for a curve that still bounds a shape that
//!   stays. Constraints and corner blends on what goes go with it, and so do points nothing
//!   uses any more. A filled region that only held a deleted curve in its scope keeps its cell.
//! - Duplicate takes curves and shapes. The copies lie where the originals do, on points of
//!   their own: curves that shared a point share its copy. A shape comes along when every curve
//!   that bounds it is copied, as its own entry at the end of the tape with the Boolean its
//!   original has. Constraints and corner blends that lie wholly within the copied curves are
//!   copied too, but for a fixed point, which would pin the copy where it is.
use crate::commands::{finish, reject, CommandOutcome, CommandResult};
use crate::document::operation_order;
use crate::tape::{fresh, geometry_kind, initial, rebuild};
use eas3l_model::sketch::{
    ConstraintKind, Entity, Model, Operation, OperationKind, Point, TapeEntry,
};
use std::collections::{BTreeMap, BTreeSet};

/// The curves that bound a shape: a filled region's are those its boundary names, the others
/// in its scope only stand in the arrangement it was picked from.
fn boundary(op: &Operation) -> Vec<String> {
    match &op.recipe {
        Some(recipe) if op.kind == OperationKind::Pick => {
            let named: BTreeSet<&str> = recipe
                .boundary_signature
                .iter()
                .flatten()
                .map(|(source, _, _)| source.as_str())
                .collect();
            op.sources
                .iter()
                .filter(|id| named.contains(id.as_str()))
                .cloned()
                .collect()
        }
        _ => op.source_ids(),
    }
}

/// The shapes named, each a leaf operation of the model.
fn shapes<'a>(model: &'a Model, operations: &[String]) -> CommandResult<BTreeSet<&'a str>> {
    let mut named = BTreeSet::new();
    for id in operations {
        match model.operation(id) {
            Some(op) if op.kind.is_leaf() => {
                named.insert(op.id.as_str());
            }
            Some(_) => {
                return Err(reject(
                    "INVALID_SHAPE",
                    "a Boolean of shapes is taken shape by shape",
                ))
            }
            None => return Err(reject("MISSING_SOURCE", "a named shape is missing")),
        }
    }
    Ok(named)
}

/// An entry for a curve no shape owns, as a drawn loose curve has.
fn loose_entry(model: &Model, source: &str) -> TapeEntry {
    let ids = vec![source.to_string()];
    TapeEntry {
        id: source.into(),
        operation_id: None,
        kind: geometry_kind(&model.document, &ids).into(),
        source_ids: ids,
        boolean: "UNION".into(),
        blend_width: 0.0,
        side: "MIDDLE".into(),
        join_id: fresh(model, &format!("{source}:tape:join")),
    }
}

/// Deletes the vertices `points`, the curves `sources` and the shapes `operations`.
pub fn delete_sources(
    model: &Model,
    points: &[String],
    sources: &[String],
    operations: &[String],
) -> CommandResult<CommandOutcome> {
    let document = &model.document;
    if points.is_empty() && sources.is_empty() && operations.is_empty() {
        return Err(reject(
            "INVALID_DELETE",
            "choose vertices, edges or faces to delete",
        ));
    }
    if points.iter().any(|id| document.point(id).is_none())
        || sources.iter().any(|id| document.entity(id).is_none())
    {
        return Err(reject(
            "MISSING_SOURCE",
            "a vertex or curve to delete is missing",
        ));
    }
    let named = shapes(model, operations)?;
    // A vertex takes every curve it is a point of.
    let chosen: BTreeSet<&str> = points.iter().map(String::as_str).collect();
    let mut gone: BTreeSet<String> = sources.iter().cloned().collect();
    for entity in &document.entities {
        if entity.point_ids().iter().any(|id| chosen.contains(id)) {
            gone.insert(entity.id().to_string());
        }
    }
    // A curve takes every shape it bounds.
    let leaves: Vec<&Operation> = model
        .operations
        .iter()
        .filter(|op| op.kind.is_leaf())
        .collect();
    let mut gone_shapes: BTreeSet<String> = named.iter().map(|id| id.to_string()).collect();
    for op in &leaves {
        if boundary(op).iter().any(|id| gone.contains(id)) {
            gone_shapes.insert(op.id.clone());
        }
    }
    // A shape named itself takes its outline, but for a curve that bounds a shape that stays.
    let kept: BTreeSet<String> = leaves
        .iter()
        .filter(|op| !gone_shapes.contains(&op.id))
        .flat_map(|op| boundary(op))
        .collect();
    let mut freed = BTreeSet::new();
    for op in &leaves {
        let outline = boundary(op);
        if named.contains(op.id.as_str()) {
            gone.extend(outline.into_iter().filter(|id| !kept.contains(id)));
        } else if gone_shapes.contains(&op.id) {
            freed.extend(outline);
        }
    }
    let mut candidate = model.clone();
    candidate.version = candidate.version.max(2);
    let mut tape = initial(model)?;
    // An older sketch whose shapes were never an ordered list is one operand: nothing leaves it.
    for entry in tape.entries.iter().filter(|entry| entry.kind == "EXISTING") {
        let inside = entry
            .operation_id
            .as_deref()
            .map(|id| operation_order(&model.operations, Some(id)))
            .transpose()?
            .unwrap_or_default();
        if entry.source_ids.iter().any(|id| gone.contains(id))
            || inside.iter().any(|id| gone_shapes.contains(id))
        {
            return Err(reject(
                "DELETE_UNSUPPORTED",
                "this older sketch keeps its shapes as one Boolean: its curves cannot be deleted one by one",
            ));
        }
    }
    candidate
        .document
        .entities
        .retain(|entity| !gone.contains(entity.id()));
    // Points nothing uses any more: the vertices named, and those of the curves that went.
    let used: BTreeSet<&str> = candidate
        .document
        .entities
        .iter()
        .flat_map(Entity::point_ids)
        .collect();
    let gone_points: BTreeSet<String> = document
        .entities
        .iter()
        .filter(|entity| gone.contains(entity.id()))
        .flat_map(Entity::point_ids)
        .chain(chosen.iter().copied())
        .filter(|id| !used.contains(id))
        .map(str::to_string)
        .collect();
    candidate
        .document
        .points
        .retain(|point| !gone_points.contains(&point.id));
    candidate
        .operations
        .retain(|op| !gone_shapes.contains(&op.id));
    // The tape's own joins are made again from the entries that stay.
    let generated: BTreeSet<&str> = tape
        .entries
        .iter()
        .map(|entry| entry.join_id.as_str())
        .chain(std::iter::once(tape.output_id.as_str()))
        .collect();
    candidate
        .operations
        .retain(|op| !generated.contains(op.id.as_str()));
    // An older graph's Booleans that stood on a shape that went go with it.
    loop {
        let present: BTreeSet<String> = candidate
            .operations
            .iter()
            .map(|op| op.id.clone())
            .collect();
        let before = candidate.operations.len();
        candidate
            .operations
            .retain(|op| op.inputs.iter().all(|input| present.contains(input)));
        if candidate.operations.len() == before {
            break;
        }
    }
    // A filled region keeps its cell without a curve that only stood in its scope.
    for op in &mut candidate.operations {
        if op.kind == OperationKind::Pick {
            op.sources.retain(|id| !gone.contains(id));
            if let Some(recipe) = &mut op.recipe {
                recipe.source_ids.retain(|id| !gone.contains(id));
            }
        }
    }
    candidate.constraints.retain(|constraint| {
        !constraint
            .references
            .iter()
            .any(|id| gone.contains(id) || gone_points.contains(id))
    });
    candidate.blends.retain(|blend| {
        !blend
            .corner
            .sides
            .iter()
            .any(|side| gone.contains(&side.source))
    });
    let scopes: BTreeMap<String, Vec<String>> = candidate
        .operations
        .iter()
        .map(|op| (op.id.clone(), op.source_ids()))
        .collect();
    tape.entries.retain_mut(|entry| match &entry.operation_id {
        Some(id) if gone_shapes.contains(id) => false,
        Some(id) => {
            if entry.kind != "EXISTING" {
                entry.source_ids = scopes[id].clone();
            }
            true
        }
        None => {
            entry.source_ids.retain(|id| !gone.contains(id));
            !entry.source_ids.is_empty()
        }
    });
    candidate.tape = Some(tape);
    // The curves a shape left behind are loose curves again, each listed as a drawn one is.
    let owned: BTreeSet<String> = candidate
        .operations
        .iter()
        .flat_map(Operation::source_ids)
        .collect();
    for source in freed
        .iter()
        .filter(|id| !gone.contains(*id) && !owned.contains(*id))
    {
        let listed = candidate.tape.as_ref().is_some_and(|tape| {
            tape.entries
                .iter()
                .any(|entry| entry.source_ids.contains(source))
        });
        if !listed {
            let entry = loose_entry(&candidate, source);
            candidate.tape.as_mut().expect("a tape").entries.push(entry);
        }
    }
    rebuild(&mut candidate)?;
    finish(model, candidate, false, BTreeMap::new(), None)
}

/// Ids for copies, in the order they are asked for: `<base>:<kind><number>`, the number padded
/// so that ids of one kind sort as they were made.
struct Ids<'a> {
    model: &'a Model,
    base: &'a str,
    taken: BTreeSet<String>,
    counter: usize,
}
impl Ids<'_> {
    fn next(&mut self, kind: &str) -> String {
        loop {
            let id = fresh(
                self.model,
                &format!("{}:{kind}{:05}", self.base, self.counter),
            );
            self.counter += 1;
            if self.taken.insert(id.clone()) {
                return id;
            }
        }
    }
}

/// Copies the curves `sources` and the shapes `operations`, with every shape whose whole
/// outline is copied. `created["copy:<id>"]` names the copy of each point, curve and shape.
pub fn duplicate_sources(
    model: &Model,
    sources: &[String],
    operations: &[String],
    id_base: &str,
) -> CommandResult<CommandOutcome> {
    crate::document::id(id_base)?;
    let document = &model.document;
    if sources.iter().any(|id| document.entity(id).is_none()) {
        return Err(reject("MISSING_SOURCE", "a curve to duplicate is missing"));
    }
    let named = shapes(model, operations)?;
    let leaves: Vec<&Operation> = model
        .operations
        .iter()
        .filter(|op| op.kind.is_leaf())
        .collect();
    let mut copied: BTreeSet<String> = sources.iter().cloned().collect();
    for op in &leaves {
        if named.contains(op.id.as_str()) {
            copied.extend(boundary(op));
        }
    }
    if copied.is_empty() {
        return Err(reject(
            "INVALID_DUPLICATE",
            "choose edges or faces to duplicate",
        ));
    }
    let mut ids = Ids {
        model,
        base: id_base,
        taken: model
            .constraints
            .iter()
            .map(|constraint| constraint.id.clone())
            .chain(model.blends.iter().map(|blend| blend.id.clone()))
            .collect(),
        counter: 0,
    };
    let mut copies: BTreeMap<String, String> = BTreeMap::new();
    let mut candidate = model.clone();
    candidate.version = candidate.version.max(2);
    let mut tape = initial(model)?;
    // Curves in id order, so two copies sort as their originals do: a corner blend names its
    // two sides in order, and which crossing it means hangs on that order.
    let curves: Vec<&Entity> = copied
        .iter()
        .map(|id| document.entity(id).expect("a checked curve"))
        .collect();
    for entity in &curves {
        for point in entity.point_ids() {
            if !copies.contains_key(point) {
                let original = document.point(point).expect("a curve's point");
                let id = ids.next("p");
                candidate.document.points.push(Point {
                    id: id.clone(),
                    position: original.position,
                    role: original.role.clone(),
                });
                copies.insert(point.to_string(), id);
            }
        }
    }
    for entity in &curves {
        let id = ids.next("curve");
        let copy = match entity {
            Entity::Line {
                start,
                end,
                construction,
                extension,
                ..
            } => Entity::Line {
                id: id.clone(),
                start: copies[start].clone(),
                end: copies[end].clone(),
                construction: *construction,
                extension: extension.clone(),
            },
            Entity::Circle {
                center,
                radius,
                construction,
                ..
            } => Entity::Circle {
                id: id.clone(),
                center: copies[center].clone(),
                radius: *radius,
                construction: *construction,
            },
            Entity::Arc {
                start,
                end,
                center,
                clockwise,
                construction,
                extension,
                ..
            } => Entity::Arc {
                id: id.clone(),
                start: copies[start].clone(),
                end: copies[end].clone(),
                center: copies[center].clone(),
                clockwise: *clockwise,
                construction: *construction,
                extension: extension.clone(),
            },
        };
        candidate.document.entities.push(copy);
        copies.insert(entity.id().to_string(), id);
    }
    // A curve listed on its own is listed again.
    for entity in &curves {
        let listed = tape.entries.iter().find(|entry| {
            entry.operation_id.is_none() && entry.source_ids == [entity.id().to_string()]
        });
        if let Some(original) = listed.cloned() {
            tape.entries.push(TapeEntry {
                id: ids.next("entry"),
                source_ids: vec![copies[entity.id()].clone()],
                join_id: ids.next("join"),
                ..original
            });
        }
    }
    // A shape comes along when every curve that bounds it does.
    for op in &leaves {
        let outline = boundary(op);
        if !outline.iter().all(|id| copied.contains(id)) {
            continue;
        }
        let id = ids.next("shape");
        let renamed = |source: &String| copies[source].clone();
        let mut copy = (*op).clone();
        copy.id = id.clone();
        copy.sources = outline
            .iter()
            .filter(|source| op.sources.contains(source))
            .map(renamed)
            .collect();
        for ring in &mut copy.rings {
            *ring = ring.iter().map(renamed).collect();
        }
        if let Some(recipe) = &mut copy.recipe {
            recipe.operation_id = id.clone();
            recipe.source_ids = copy.sources.clone();
            for (source, _, _) in recipe.boundary_signature.iter_mut().flatten() {
                if let Some(new) = copies.get(source) {
                    *source = new.clone();
                }
            }
            for span in &mut recipe.intervals {
                span.source_id = span.source_id.as_ref().map(renamed);
            }
            recipe.witness.source_id = recipe.witness.source_id.as_ref().map(renamed);
        }
        let entry = tape
            .entries
            .iter()
            .find(|entry| entry.kind != "EXISTING" && entry.operation_id.as_deref() == Some(&op.id))
            .cloned();
        let source_ids = copy.source_ids();
        tape.entries.push(match entry {
            Some(original) => TapeEntry {
                id: ids.next("entry"),
                operation_id: Some(id.clone()),
                source_ids,
                join_id: ids.next("join"),
                ..original
            },
            // A shape inside an older sketch's one Boolean joins as a drawn shape does.
            None => TapeEntry {
                id: ids.next("entry"),
                operation_id: Some(id.clone()),
                kind: if op.kind == OperationKind::Pick {
                    "PATH"
                } else {
                    geometry_kind(&candidate.document, &source_ids)
                }
                .into(),
                source_ids,
                boolean: "UNION".into(),
                blend_width: 0.0,
                side: match op.kind {
                    OperationKind::Left => "LEFT",
                    OperationKind::Right => "RIGHT",
                    _ => "MIDDLE",
                }
                .into(),
                join_id: ids.next("join"),
            },
        });
        candidate.operations.push(copy);
        copies.insert(op.id.clone(), id);
    }
    for constraint in &model.constraints {
        // A fixed point would pin the copy to where its original is.
        if constraint.kind == ConstraintKind::FixedPoint
            || !constraint
                .references
                .iter()
                .all(|id| copies.contains_key(id))
        {
            continue;
        }
        let mut copy = constraint.clone();
        copy.id = ids.next("constraint");
        copy.references = constraint
            .references
            .iter()
            .map(|id| copies[id].clone())
            .collect();
        candidate.constraints.push(copy);
    }
    for blend in &model.blends {
        if !blend
            .corner
            .sides
            .iter()
            .all(|side| copies.contains_key(&side.source))
        {
            continue;
        }
        let mut copy = blend.clone();
        copy.id = ids.next("blend");
        for side in &mut copy.corner.sides {
            side.source = copies[&side.source].clone();
        }
        candidate.blends.push(copy);
    }
    candidate.tape = Some(tape);
    rebuild(&mut candidate)?;
    let created = copies
        .into_iter()
        .map(|(original, copy)| (format!("copy:{original}"), copy))
        .collect();
    finish(model, candidate, false, created, None)
}
