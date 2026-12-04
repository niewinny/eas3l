//! Rows for drawing a sketch with `sketch_display.wgsl`, in the layout `vmProfileLeaf` reads.
//!
//! This is a picture, not a solid: nothing here is admission, and a span a solid would refuse is
//! approximated. It refuses only what the shader cannot hold or a value f32 cannot.
use super::boundary::BoundaryPlan;
use super::{invalid, math, unsupported, Budget, GpuTapeError};
use eas3l_compile::profile::encoded_boolean;
use eas3l_sdf::field2::{BoundarySpan, Op2, Program2};

/// `SketchRows` in the shader, 64 KiB: the largest uniform block every desktop driver gives.
pub const DISPLAY_ROW_CAPACITY: usize = 4096;
/// `SketchColours` in the shader. A decoded span takes at least two rows.
pub const DISPLAY_COLOUR_CAPACITY: usize = 2048;
/// The registers of `sketchProgram`.
const DISPLAY_REGISTERS: usize = 16;
const LEAF_STEP: u32 = 255;

/// One sketch's rows, and whose source each decoded span is, in colour-table order.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplayRows {
    pub rows: Vec<[f32; 4]>,
    /// The source of each decoded span, or `None` for one no source owns.
    pub owners: Vec<Option<String>>,
    /// Where the lone sources' spans start in `owners`.
    pub lone_start: usize,
    /// Where each loop of the result's regions starts in `owners`, in their order.
    pub loop_starts: Vec<usize>,
}

impl DisplayRows {
    pub fn bytes(&self) -> Vec<u8> {
        bytemuck::cast_slice(&self.rows).to_vec()
    }
}

enum Leaf {
    Analytic(u32, [f32; 4]),
    Boundary(BoundaryPlan, Vec<Option<String>>),
}

fn owners_of(spans: &[&BoundarySpan], owner: &[usize]) -> Vec<Option<String>> {
    owner
        .iter()
        .map(|&input| spans.get(input).and_then(|span| span.source_id.clone()))
        .collect()
}

/// Value-numbered registers for a program in slot order, so a chain of any length fits.
fn registers(program: &Program2) -> Result<(Vec<u32>, usize), GpuTapeError> {
    let instructions = program.instructions();
    let output = program.output_slot();
    let mut last_use = vec![0; instructions.len()];
    for (slot, instruction) in instructions.iter().enumerate() {
        if let Op2::Combine { a, b, .. } = instruction.op {
            last_use[a] = slot;
            last_use[b] = slot;
        }
    }
    last_use[output] = usize::MAX;
    let mut assigned = vec![0u32; instructions.len()];
    let mut free = vec![];
    let mut count = 0u32;
    for (slot, instruction) in instructions.iter().enumerate() {
        if let Op2::Combine { a, b, .. } = instruction.op {
            if last_use[a] == slot {
                free.push(assigned[a]);
            }
            if last_use[b] == slot && b != a {
                free.push(assigned[b]);
            }
        }
        assigned[slot] = free.pop().unwrap_or_else(|| {
            count += 1;
            count - 1
        });
    }
    if count as usize > DISPLAY_REGISTERS {
        return Err(unsupported(format!(
            "sketch display program needs {count} registers, more than {DISPLAY_REGISTERS}"
        )));
    }
    let output_register = assigned[output] as usize;
    Ok((assigned, output_register))
}

/// Encode `program` for the display, or nothing when there is no material, with `lone` drawn as
/// plain lines beside it.
pub fn display_rows(
    program: Option<&Program2>,
    lone: &[BoundarySpan],
) -> Result<DisplayRows, GpuTapeError> {
    let mut budget = Budget { used: 0 };
    budget.charge(2)?;
    let mut leaves = vec![];
    let mut steps: Vec<[f32; 4]> = vec![];
    let mut output_register = 0;
    if let Some(program) = program {
        let (assigned, output) = registers(program)?;
        output_register = output;
        for (slot, instruction) in program.instructions().iter().enumerate() {
            let destination = assigned[slot];
            let row = match &instruction.op {
                Op2::Combine { kind, a, b, width } => {
                    let code = encoded_boolean(*kind) as u32 + 256 * destination;
                    [
                        code as f32,
                        assigned[*a] as f32,
                        assigned[*b] as f32,
                        math::narrow(*width, "blend width")?,
                    ]
                }
                op => {
                    let leaf = match op {
                        Op2::Circle { center, radius } => {
                            let c = math::point(*center, "circle center")?;
                            let r = math::positive(*radius, "circle radius")?;
                            Leaf::Analytic(0, [c[0], c[1], r, 0.0])
                        }
                        Op2::Box {
                            center,
                            half_extents,
                        } => {
                            let c = math::point(*center, "box center")?;
                            let h = [
                                math::positive(half_extents[0], "box half extent")?,
                                math::positive(half_extents[1], "box half extent")?,
                            ];
                            Leaf::Analytic(1, [c[0], c[1], h[0], h[1]])
                        }
                        Op2::HalfPlane { origin, normal } => {
                            let o = math::point(*origin, "half-plane origin")?;
                            let n = math::direction(*normal)?;
                            Leaf::Analytic(2, [o[0], o[1], n[0], n[1]])
                        }
                        Op2::Boundary(region) => {
                            let mut owner = vec![];
                            let plan =
                                BoundaryPlan::display_loops(region, &mut budget, &mut owner)?;
                            let spans: Vec<_> = region.boundary().collect();
                            Leaf::Boundary(plan, owners_of(&spans, &owner))
                        }
                        Op2::Combine { .. } => {
                            return Err(invalid("a Boolean is not a leaf"));
                        }
                    };
                    leaves.push(leaf);
                    [
                        (LEAF_STEP + 256 * destination) as f32,
                        (leaves.len() - 1) as f32,
                        0.0,
                        0.0,
                    ]
                }
            };
            budget.charge(1)?;
            steps.push(row);
        }
    }
    let lone_leaf = if lone.is_empty() {
        None
    } else {
        let mut owner = vec![];
        let plan = BoundaryPlan::display_spans(lone, &mut budget, &mut owner)?;
        let spans: Vec<_> = lone.iter().collect();
        leaves.push(Leaf::Boundary(plan, owners_of(&spans, &owner)));
        Some(leaves.len() - 1)
    };

    let mut rows = vec![[0.0f32; 4]; 2 + leaves.len()];
    let mut owners = vec![];
    let mut lone_start = 0;
    let mut loop_starts = vec![];
    let count = leaves.len();
    for (index, leaf) in leaves.into_iter().enumerate() {
        let offset = rows.len();
        let kind = match leaf {
            Leaf::Analytic(kind, data) => {
                rows.push(data);
                kind
            }
            Leaf::Boundary(plan, mut spans) => {
                debug_assert_eq!(spans.len(), plan.span_count());
                if Some(index) != lone_leaf {
                    loop_starts.extend(plan.loop_firsts().iter().map(|first| owners.len() + first));
                }
                plan.emit(&mut rows, 0);
                // The header's free lane: where this boundary's spans start in the colour table.
                rows[offset + 1][2] = owners.len() as f32;
                if Some(index) == lone_leaf {
                    lone_start = owners.len();
                }
                owners.append(&mut spans);
                3
            }
        };
        rows[2 + index] = [
            kind as f32,
            offset as f32,
            (rows.len() - offset) as f32,
            0.0,
        ];
    }
    if lone_leaf.is_none() {
        lone_start = owners.len();
    }
    let step_base = rows.len();
    rows.extend(steps.iter().copied());
    rows[0] = [1.0, count as f32, 2.0, rows.len() as f32];
    rows[1] = [
        step_base as f32,
        steps.len() as f32,
        output_register as f32,
        lone_leaf.map_or(-1.0, |leaf| leaf as f32),
    ];
    if rows.len() > DISPLAY_ROW_CAPACITY {
        return Err(unsupported(format!(
            "sketch display needs {} rows, more than {DISPLAY_ROW_CAPACITY}",
            rows.len()
        )));
    }
    if owners.len() > DISPLAY_COLOUR_CAPACITY {
        return Err(unsupported(format!(
            "sketch display has {} spans, more than {DISPLAY_COLOUR_CAPACITY}",
            owners.len()
        )));
    }
    Ok(DisplayRows {
        rows,
        owners,
        lone_start,
        loop_starts,
    })
}

#[cfg(test)]
#[path = "display_tests.rs"]
mod tests;
