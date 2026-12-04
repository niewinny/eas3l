//! Atomic edits of immutable source graphs. Commands operate on stable source
//! IDs; VM registers and expanded occurrences are compiler details.
use super::{
    ModelingError, Node, Operation, Result, Shape, ShapeDescription, MAX_DESCRIPTION_NODES,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum InputSlot {
    Child,
    Left,
    Right,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum Attachment {
    Output,
    Input { parent_id: String, slot: InputSlot },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum Command {
    Add {
        node: Node,
    },
    Replace {
        id: String,
        operation: Operation,
    },
    Remove {
        id: String,
    },
    Rename {
        id: String,
        new_id: String,
    },
    SetInput {
        id: String,
        slot: InputSlot,
        input_id: String,
    },
    SetOutput {
        id: String,
    },
    /// Exact permutation of a maximal unary stack, ordered outer to inner.
    /// Shared interior nodes require explicit edge edits instead.
    ReorderStack {
        outer_id: String,
        order: Vec<String>,
    },
    /// Move one unshared unary operation to the chosen output or input edge.
    Transfer {
        id: String,
        destination: Attachment,
    },
}
fn issue(code: &str, message: &str) -> ModelingError {
    ModelingError::new(code, message)
}
fn index(description: &ShapeDescription, id: &str) -> Result<usize> {
    description
        .nodes
        .iter()
        .position(|node| node.id == id)
        .ok_or_else(|| ModelingError::new("MISSING_NODE", format!("source node {id:?} is missing")))
}
fn input_mut(op: &mut Operation, slot: InputSlot) -> Result<&mut String> {
    match (op, slot) {
        (
            Operation::Modifier { child, .. } | Operation::Transform { child, .. },
            InputSlot::Child,
        ) => Ok(child),
        (Operation::Boolean { left, .. }, InputSlot::Left) => Ok(left),
        (Operation::Boolean { right, .. }, InputSlot::Right) => Ok(right),
        _ => Err(issue(
            "INVALID_INPUT_SLOT",
            "input slot does not belong to this operation",
        )),
    }
}
fn unary_child(op: &Operation) -> Option<&str> {
    match op {
        Operation::Modifier { child, .. } | Operation::Transform { child, .. } => Some(child),
        _ => None,
    }
}
fn replace_refs(description: &mut ShapeDescription, from: &str, to: &str, skip: &BTreeSet<String>) {
    if description.output_id == from {
        description.output_id = to.into();
    }
    for node in &mut description.nodes {
        if skip.contains(&node.id) {
            continue;
        }
        match &mut node.op {
            Operation::Modifier { child, .. } | Operation::Transform { child, .. } => {
                if child == from {
                    *child = to.into();
                }
            }
            Operation::Boolean { left, right, .. } => {
                if left == from {
                    *left = to.into();
                }
                if right == from {
                    *right = to.into();
                }
            }
            _ => (),
        }
    }
}
fn stack(description: &ShapeDescription, outer: &str) -> Result<Vec<String>> {
    let mut result = Vec::new();
    let mut current = outer;
    loop {
        let node = &description.nodes[index(description, current)?];
        match unary_child(&node.op) {
            Some(child) => {
                if result.iter().any(|id| id == current) {
                    return Err(issue("CYCLE", "unary stack contains a cycle"));
                }
                result.push(current.into());
                if result.len() > MAX_DESCRIPTION_NODES {
                    return Err(issue("CAPACITY", "unary stack exceeds node budget"));
                }
                current = child;
            }
            None => return Ok(result),
        }
    }
}
fn reorder(description: &mut ShapeDescription, outer: &str, order: &[String]) -> Result<()> {
    let original = stack(description, outer)?;
    let ids: BTreeSet<_> = original.iter().cloned().collect();
    if order.is_empty()
        || order.len() != original.len()
        || order.iter().cloned().collect::<BTreeSet<_>>() != ids
    {
        return Err(issue(
            "INVALID_ORDER",
            "stack order must be an exact nonempty permutation",
        ));
    }
    for node in &description.nodes {
        if !ids.contains(&node.id)
            && node
                .op
                .inputs()
                .iter()
                .any(|id| *id != outer && ids.contains(*id))
        {
            return Err(issue(
                "SHARED_STACK",
                "shared interior operations need explicit input edits",
            ));
        }
    }
    if description.output_id != outer && ids.contains(&description.output_id) {
        return Err(issue(
            "SHARED_STACK",
            "output refers to the interior of the reordered stack",
        ));
    }
    let base = unary_child(&description.nodes[index(description, original.last().unwrap())?].op)
        .unwrap()
        .to_owned();
    for (offset, id) in order.iter().enumerate() {
        let position = index(description, id)?;
        *input_mut(&mut description.nodes[position].op, InputSlot::Child)? =
            order.get(offset + 1).unwrap_or(&base).clone();
    }
    replace_refs(description, outer, &order[0], &ids);
    Ok(())
}
fn transfer(description: &mut ShapeDescription, id: &str, destination: &Attachment) -> Result<()> {
    let position = index(description, id)?;
    let child = unary_child(&description.nodes[position].op)
        .ok_or_else(|| issue("INVALID_TRANSFER", "transfer requires a unary operation"))?
        .to_owned();
    let references = usize::from(description.output_id == id)
        + description
            .nodes
            .iter()
            .map(|node| {
                node.op
                    .inputs()
                    .into_iter()
                    .filter(|input| *input == id)
                    .count()
            })
            .sum::<usize>();
    if references > 1 {
        return Err(issue(
            "SHARED_OPERATION",
            "shared operations need explicit input edits",
        ));
    }
    if matches!(destination, Attachment::Input { parent_id, .. } if parent_id == id) {
        return Err(issue(
            "CYCLE",
            "an operation cannot attach to its own input",
        ));
    }
    replace_refs(description, id, &child, &BTreeSet::new());
    let target = match destination {
        Attachment::Output => std::mem::replace(&mut description.output_id, id.into()),
        Attachment::Input { parent_id, slot } => {
            let parent = index(description, parent_id)?;
            std::mem::replace(
                input_mut(&mut description.nodes[parent].op, *slot)?,
                id.into(),
            )
        }
    };
    *input_mut(&mut description.nodes[position].op, InputSlot::Child)? = target;
    Ok(())
}

/// Apply all commands to a private copy and validate the entire final graph.
/// Intermediate references may be temporarily unresolved within a transaction.
/// Failure never mutates the supplied Shape or publishes a partial result.
pub fn apply(shape: &Shape, commands: &[Command]) -> Result<Shape> {
    if commands.len() > MAX_DESCRIPTION_NODES {
        return Err(issue("CAPACITY", "transaction exceeds command budget"));
    }
    let mut description = shape.description().clone();
    for command in commands {
        match command {
            Command::Add { node } => {
                if description
                    .nodes
                    .iter()
                    .any(|existing| existing.id == node.id)
                {
                    return Err(issue("DUPLICATE_ID", "source ID already exists"));
                }
                if description.nodes.len() >= MAX_DESCRIPTION_NODES {
                    return Err(issue("CAPACITY", "transaction exceeds source node budget"));
                }
                description.nodes.push(node.clone());
            }
            Command::Replace { id, operation } => {
                let position = index(&description, id)?;
                description.nodes[position].op = operation.clone();
            }
            Command::Remove { id } => {
                let position = index(&description, id)?;
                description.nodes.remove(position);
            }
            Command::Rename { id, new_id } => {
                let position = index(&description, id)?;
                if id != new_id && description.nodes.iter().any(|node| node.id == *new_id) {
                    return Err(issue("DUPLICATE_ID", "new source ID already exists"));
                }
                description.nodes[position].id = new_id.clone();
                replace_refs(&mut description, id, new_id, &BTreeSet::new());
            }
            Command::SetInput { id, slot, input_id } => {
                let position = index(&description, id)?;
                *input_mut(&mut description.nodes[position].op, *slot)? = input_id.clone();
            }
            Command::SetOutput { id } => description.output_id = id.clone(),
            Command::ReorderStack { outer_id, order } => {
                reorder(&mut description, outer_id, order)?
            }
            Command::Transfer { id, destination } => transfer(&mut description, id, destination)?,
        }
    }
    Shape::new_with_assets(description, shape.source_assets())
}
