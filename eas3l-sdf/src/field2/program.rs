use super::profile_payload::LeafRef;
use super::{BoundaryRegion, Error2, Result2, Vec2};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DistanceGuarantee {
    ExactDistance,
    DistanceBound,
    ImplicitOnly,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Boolean2 {
    Union,
    Intersection,
    Difference,
    SmoothUnion,
    SmoothIntersection,
    SmoothDifference,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Op2 {
    Circle {
        center: Vec2,
        radius: f64,
    },
    Box {
        center: Vec2,
        half_extents: Vec2,
    },
    HalfPlane {
        origin: Vec2,
        normal: Vec2,
    },
    Boundary(Arc<BoundaryRegion>),
    Combine {
        kind: Boolean2,
        a: usize,
        b: usize,
        width: f64,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct Instruction2 {
    pub id: String,
    pub source_ids: Vec<String>,
    pub op: Op2,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Program2 {
    instructions: Vec<Instruction2>,
    output_slot: usize,
    guarantee: DistanceGuarantee,
    contributors: Vec<String>,
}
fn error(code: &str, message: impl Into<String>) -> Error2 {
    Error2::new(code, message)
}
fn identifier(value: &str, label: &str) -> Result2<()> {
    if value.trim().is_empty() {
        return Err(error(
            "INVALID_ID",
            format!("{label} must be a nonempty string"),
        ));
    }
    Ok(())
}
fn finite(value: f64, label: &str) -> Result2<f64> {
    if !value.is_finite() {
        return Err(error("NONFINITE_NUMBER", format!("{label} must be finite")));
    }
    Ok(value)
}
impl Op2 {
    pub fn input_slots(&self) -> Vec<usize> {
        match self {
            Self::Combine { a, b, .. } => vec![*a, *b],
            _ => vec![],
        }
    }
    fn leaf(&self) -> Option<LeafRef<'_>> {
        Some(match self {
            Self::Circle { center, radius } => LeafRef::Circle {
                center: *center,
                radius: *radius,
            },
            Self::Box {
                center,
                half_extents,
            } => LeafRef::Box {
                center: *center,
                half_extents: *half_extents,
            },
            Self::HalfPlane { origin, normal } => LeafRef::HalfPlane {
                origin: *origin,
                normal: *normal,
            },
            Self::Boundary(region) => LeafRef::Boundary(region),
            Self::Combine { .. } => return None,
        })
    }
    fn validate(&self) -> Result2<()> {
        match self {
            Self::Combine { kind, width, .. } => {
                finite(*width, "blend width")?;
                let smooth = matches!(
                    kind,
                    Boolean2::SmoothUnion
                        | Boolean2::SmoothIntersection
                        | Boolean2::SmoothDifference
                );
                if *width < 0.0 || (!smooth && *width != 0.0) {
                    return Err(error(
                        "INVALID_BLEND",
                        "blend width must be nonnegative and belong to a smooth operation",
                    ));
                }
            }
            _ => self
                .leaf()
                .expect("non-combine is a planar leaf")
                .validate()?,
        }
        Ok(())
    }
}
pub fn smooth_min(a: f64, b: f64, width: f64) -> f64 {
    if width == 0.0 || a.is_infinite() || b.is_infinite() {
        return a.min(b);
    }
    let h = (width - (a - b).abs()).max(0.0) / width;
    a.min(b) - 0.25 * width * h * h
}
pub fn combine(kind: Boolean2, a: f64, b: f64, width: f64) -> f64 {
    match kind {
        Boolean2::Union => a.min(b),
        Boolean2::Intersection => a.max(b),
        Boolean2::Difference => a.max(-b),
        Boolean2::SmoothUnion => smooth_min(a, b, width),
        Boolean2::SmoothIntersection => -smooth_min(-a, -b, width),
        Boolean2::SmoothDifference => -smooth_min(-a, b, width),
    }
}
impl Program2 {
    pub fn new(instructions: Vec<Instruction2>, output_slot: usize) -> Result2<Self> {
        if output_slot >= instructions.len() {
            return Err(error("INVALID_SLOT", "output slot is out of range"));
        }
        if instructions.len() > 1_000_000 {
            return Err(error("CAPACITY", "2D instruction capacity exceeded"));
        }
        let mut ids = HashSet::new();
        let mut sources = HashSet::new();
        let mut contributors = Vec::new();
        for (i, instruction) in instructions.iter().enumerate() {
            identifier(&instruction.id, "node ID")?;
            if !ids.insert(&instruction.id) {
                return Err(error(
                    "DUPLICATE_ID",
                    format!("duplicate field ID {:?}", instruction.id),
                ));
            }
            instruction.op.validate()?;
            if instruction.op.input_slots().iter().any(|&slot| slot >= i) {
                return Err(error("INVALID_SLOT", "inputs must address earlier results"));
            }
            let mut local = HashSet::new();
            for source in &instruction.source_ids {
                identifier(source, "source ID")?;
                if !local.insert(source) {
                    return Err(error(
                        "DUPLICATE_SOURCE",
                        "source IDs must be unique per node",
                    ));
                }
                if sources.insert(source.clone()) {
                    contributors.push(source.clone());
                }
            }
        }
        let mut reachable = HashSet::new();
        let mut stack = vec![output_slot];
        while let Some(i) = stack.pop() {
            if reachable.insert(i) {
                stack.extend(instructions[i].op.input_slots());
            }
        }
        if reachable.len() != instructions.len() {
            return Err(error(
                "UNREACHABLE_INSTRUCTION",
                "tape contains unreachable instructions",
            ));
        }
        let guarantee = if matches!(instructions[output_slot].op, Op2::Combine { .. }) {
            DistanceGuarantee::DistanceBound
        } else {
            DistanceGuarantee::ExactDistance
        };
        Ok(Self {
            instructions,
            output_slot,
            guarantee,
            contributors,
        })
    }
    pub fn instructions(&self) -> &[Instruction2] {
        &self.instructions
    }
    pub fn output_slot(&self) -> usize {
        self.output_slot
    }
    pub fn output_id(&self) -> &str {
        &self.instructions[self.output_slot].id
    }
    pub fn guarantee(&self) -> DistanceGuarantee {
        self.guarantee
    }
    pub fn contributors(&self) -> &[String] {
        &self.contributors
    }
    pub fn evaluate(&self, point: Vec2) -> Result2<f64> {
        if !point.iter().all(|x| x.is_finite()) {
            return Err(error("NONFINITE_NUMBER", "query coordinate must be finite"));
        }
        let mut values = Vec::<f64>::with_capacity(self.instructions.len());
        for instruction in &self.instructions {
            let value = match &instruction.op {
                Op2::Combine { kind, a, b, width } => {
                    combine(*kind, values[*a], values[*b], *width)
                }
                _ => instruction
                    .op
                    .leaf()
                    .expect("non-combine is a planar leaf")
                    .evaluate(point)?,
            };
            let allows_infinity = matches!(instruction.op, Op2::Boundary(_) | Op2::Combine { .. });
            if value.is_nan() || (!allows_infinity && !value.is_finite()) {
                return Err(error(
                    "NONFINITE_RESULT",
                    format!("evaluation overflow at {:?}", instruction.id),
                ));
            }
            values.push(value);
        }
        Ok(values[self.output_slot])
    }
    pub fn evaluate_many(&self, points: &[Vec2]) -> Result2<Vec<f64>> {
        points.iter().map(|&p| self.evaluate(p)).collect()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FieldKind2 {
    Circle,
    Box,
    HalfPlane,
    Union,
    Intersection,
    Difference,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldNode2 {
    pub id: String,
    pub kind: FieldKind2,
    pub inputs: Vec<String>,
    pub parameters: Vec<f64>,
    pub source_ids: Vec<String>,
}
impl FieldNode2 {
    pub fn validate(&self) -> Result2<()> {
        identifier(&self.id, "node ID")?;
        for i in &self.inputs {
            identifier(i, "input ID")?;
        }
        let mut ids = HashSet::new();
        for s in &self.source_ids {
            identifier(s, "source ID")?;
            if !ids.insert(s) {
                return Err(error(
                    "DUPLICATE_SOURCE",
                    "source IDs must be unique per node",
                ));
            }
        }
        for &x in &self.parameters {
            finite(x, "parameter")?;
        }
        let (arity, count) = match self.kind {
            FieldKind2::Circle => (0, 3),
            FieldKind2::Box | FieldKind2::HalfPlane => (0, 4),
            _ => (2, 0),
        };
        if self.inputs.len() != arity || self.parameters.len() != count {
            return Err(error(
                "INVALID_ARITY",
                format!(
                    "{:?} needs {arity} inputs and {count} parameters",
                    self.kind
                ),
            ));
        }
        self.to_op(&vec![0; arity])?.validate()
    }
    pub fn to_op(&self, slots: &[usize]) -> Result2<Op2> {
        let p = &self.parameters;
        Ok(match self.kind {
            FieldKind2::Circle => Op2::Circle {
                center: [p[0], p[1]],
                radius: p[2],
            },
            FieldKind2::Box => Op2::Box {
                center: [p[0], p[1]],
                half_extents: [p[2], p[3]],
            },
            FieldKind2::HalfPlane => Op2::HalfPlane {
                origin: [p[0], p[1]],
                normal: [p[2], p[3]],
            },
            kind => Op2::Combine {
                kind: match kind {
                    FieldKind2::Union => Boolean2::Union,
                    FieldKind2::Intersection => Boolean2::Intersection,
                    _ => Boolean2::Difference,
                },
                a: slots[0],
                b: slots[1],
                width: 0.0,
            },
        })
    }
}
pub fn validate_graph(nodes: &[FieldNode2], output_id: &str) -> Result2<()> {
    identifier(output_id, "output ID")?;
    let mut table = HashMap::new();
    for (i, node) in nodes.iter().enumerate() {
        node.validate()?;
        if table.insert(node.id.as_str(), i).is_some() {
            return Err(error(
                "DUPLICATE_ID",
                format!("duplicate field ID {:?}", node.id),
            ));
        }
    }
    if !table.contains_key(output_id) {
        return Err(error(
            "MISSING_OUTPUT",
            format!("missing output {output_id:?}"),
        ));
    }
    for node in nodes {
        for input in &node.inputs {
            if !table.contains_key(input.as_str()) {
                return Err(error(
                    "MISSING_INPUT",
                    format!("{:?} references missing input {input:?}", node.id),
                ));
            }
        }
    }
    let mut roots = table.keys().copied().collect::<Vec<_>>();
    roots.sort_unstable();
    postorder(nodes, &table, &roots)?;
    Ok(())
}
fn postorder(
    nodes: &[FieldNode2],
    table: &HashMap<&str, usize>,
    roots: &[&str],
) -> Result2<Vec<usize>> {
    let mut states = vec![0u8; nodes.len()];
    let mut order = Vec::new();
    for &root in roots {
        let mut stack = vec![(table[root], false)];
        while let Some((i, exiting)) = stack.pop() {
            if exiting {
                states[i] = 2;
                order.push(i);
                continue;
            }
            if states[i] == 2 {
                continue;
            }
            if states[i] == 1 {
                return Err(error(
                    "CYCLE",
                    format!("field cycle reaches {:?}", nodes[i].id),
                ));
            }
            states[i] = 1;
            stack.push((i, true));
            for input in nodes[i].inputs.iter().rev() {
                stack.push((table[input.as_str()], false));
            }
        }
    }
    Ok(order)
}
pub fn compile_graph(nodes: &[FieldNode2], output_id: &str) -> Result2<Program2> {
    validate_graph(nodes, output_id)?;
    let table = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect::<HashMap<_, _>>();
    let order = postorder(nodes, &table, &[output_id])?;
    let slots = order
        .iter()
        .enumerate()
        .map(|(s, &i)| (nodes[i].id.as_str(), s))
        .collect::<HashMap<_, _>>();
    let instructions = order
        .iter()
        .map(|&i| {
            let node = &nodes[i];
            let inputs = node
                .inputs
                .iter()
                .map(|s| slots[s.as_str()])
                .collect::<Vec<_>>();
            Ok(Instruction2 {
                id: node.id.clone(),
                source_ids: node.source_ids.clone(),
                op: node.to_op(&inputs)?,
            })
        })
        .collect::<Result2<Vec<_>>>()?;
    let output_slot = slots[output_id];
    Program2::new(instructions, output_slot)
}
pub fn program_from_tape(
    nodes: &[FieldNode2],
    slots: &[Vec<usize>],
    output_slot: usize,
) -> Result2<Program2> {
    if nodes.len() != slots.len() || output_slot >= nodes.len() {
        return Err(error("INVALID_SLOT", "output slot is out of range"));
    }
    for (i, (node, inputs)) in nodes.iter().zip(slots).enumerate() {
        node.validate()?;
        if inputs.iter().any(|&s| s >= i) {
            return Err(error("INVALID_SLOT", "inputs must address earlier results"));
        }
        if inputs
            .iter()
            .map(|&s| nodes[s].id.clone())
            .collect::<Vec<_>>()
            != node.inputs
        {
            return Err(error(
                "INVALID_SLOT",
                "input slots must match node references",
            ));
        }
    }
    validate_graph(nodes, &nodes[output_slot].id)?;
    let instructions = nodes
        .iter()
        .zip(slots)
        .map(|(n, s)| {
            Ok(Instruction2 {
                id: n.id.clone(),
                source_ids: n.source_ids.clone(),
                op: n.to_op(s)?,
            })
        })
        .collect::<Result2<Vec<_>>>()?;
    Program2::new(instructions, output_slot)
}
