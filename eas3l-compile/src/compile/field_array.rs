//! Compiler-owned full-prefix repetition. No primitive or source row is cloned.

use super::*;
use eas3l_schema::opcodes::{OP_FRAME_ENTER, OP_FRAME_EXIT, OP_SMOOTH_UNION_N};

pub(crate) const ENCODED_SMOOTH_FLOOR: f32 = f32::from_bits(0x38d1_b717);

/// How the legacy point fold expresses one complete-field Array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldForm {
    /// A Line of one copy changes nothing, so it has no instruction.
    Identity,
    Fold,
}

#[derive(Clone, Copy)]
pub(super) struct ArraySpec {
    pub count: usize,
    pub blend: f32,
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    z: [f64; 3],
    radius: f64,
    circle: bool,
}

impl ArraySpec {
    /// The Array as the complete field draws it. A blended one joins all its
    /// copies in one `OP_SMOOTH_UNION_N`, which reads at most
    /// `MAX_EVAL_REGISTERS` of them.
    pub fn parse(modifier: &RawModifier) -> Option<Self> {
        Self::parse_for_fold(modifier)
            .filter(|spec| !spec.smooth() || spec.count <= MAX_EVAL_REGISTERS)
    }

    /// The Array as the point fold draws it: the copy in the point's cell and
    /// a window of neighbours, so no join holds every copy and the count has no
    /// cap of its own.
    pub fn parse_for_fold(modifier: &RawModifier) -> Option<Self> {
        let slot = modifier.slot_entry.as_ref()?;
        if slot.flags <= 0
            || !matches!(slot.flip_flags, 0 | 1)
            // Native preparation historically uses 0 for a scope target;
            // direct source callers may use -1. Neither is an operand edge.
            || !matches!(modifier.target_idx, -1 | 0)
            || modifier.operation != BooleanOp::Union as i32
            || modifier.blend_profile != 0.0
            || modifier.blend_smooth != 0.0
            || modifier.emboss_radius != 0.0
            || modifier.emboss_inner_radius != 0.0
            || modifier.emboss_inner_profile != 0.0
            || modifier.emboss_inner_smooth != 0.0
            || !modifier.fence_entries.is_empty()
            || !modifier.material_blend.is_finite()
            || !modifier.blend.is_finite()
            || modifier.blend < 0.0
            || !slot.blend_radius.is_finite()
            || slot.blend_radius < 0.0
            || slot._pad5 != 0
            || [
                slot.origin[3],
                slot.axis_x[3],
                slot.axis_y[3],
                slot.axis_z[3],
            ]
            .iter()
            .any(|v| *v != 0.0)
            || slot
                .origin
                .into_iter()
                .chain(slot.axis_x)
                .chain(slot.axis_y)
                .chain(slot.axis_z)
                .any(|v| !v.is_finite())
        {
            return None;
        }
        let xyz = |v: [f32; 4]| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
        let origin = xyz(slot.origin);
        let mut x = xyz(slot.axis_x);
        let mut y = xyz(slot.axis_y);
        let mut z = xyz(slot.axis_z);
        let circle = slot.flip_flags == 1;
        if circle {
            // The descriptor stores N/U/V. Validate the encoded proper basis,
            // then recover its proper rotation in f64 before encoding copies.
            let axes = [x, y, z];
            for a in 0..3 {
                for b in 0..3 {
                    if (dot(axes[a], axes[b]) - if a == b { 1.0 } else { 0.0 }).abs()
                        > 16.0 * f64::from(f32::EPSILON)
                    {
                        return None;
                    }
                }
            }
            if dot(cross(x, y), z) <= 0.0 {
                return None;
            }
            x = unit(x)?;
            y = unit(sub(y, scale(x, dot(x, y))))?;
            z = cross(x, y);
        } else if slot.blend_radius != 0.0 || y != [0.0; 3] || z != [0.0; 3] {
            return None;
        }
        let count = slot.flags as usize;
        Some(Self {
            count,
            blend: modifier.blend,
            origin,
            x,
            y,
            z,
            radius: f64::from(slot.blend_radius),
            circle,
        })
    }

    pub fn smooth(self) -> bool {
        self.blend >= ENCODED_SMOOTH_FLOOR
    }

    /// `None` where the fold draws something else: it reads a zero radius as a
    /// Line, and it has no form for a lone Circle copy, which keeps its radial
    /// placement here.
    pub fn fold_form(self) -> Option<FoldForm> {
        if self.circle {
            (self.count >= 2 && self.radius > 0.0).then_some(FoldForm::Fold)
        } else if self.count >= 2 {
            Some(FoldForm::Fold)
        } else {
            Some(FoldForm::Identity)
        }
    }

    pub fn frame(self, index: usize) -> Option<PrimMirrorEntry> {
        let (axes, translation) = if self.circle {
            let angle = std::f64::consts::TAU * index as f64 / self.count as f64;
            let (s, c) = angle.sin_cos();
            let rotate = |v| {
                add(
                    add(scale(v, c), scale(cross(self.x, v), s)),
                    scale(self.x, dot(self.x, v) * (1.0 - c)),
                )
            };
            let axes = [
                rotate([1.0, 0.0, 0.0]),
                rotate([0.0, 1.0, 0.0]),
                rotate([0.0, 0.0, 1.0]),
            ];
            let radial = scale(add(scale(self.y, c), scale(self.z, s)), self.radius);
            (axes, add(sub(self.origin, rotate(self.origin)), radial))
        } else {
            (
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                if index == 0 {
                    [0.0; 3]
                } else {
                    scale(self.x, index as f64)
                },
            )
        };
        let lane = |v: [f64; 3]| -> Option<[f32; 4]> {
            let result = [v[0] as f32, v[1] as f32, v[2] as f32, 0.0];
            result.iter().all(|v| v.is_finite()).then_some(result)
        };
        Some(PrimMirrorEntry {
            origin: lane(translation)?,
            axis_x: lane(axes[0])?,
            axis_y: lane(axes[1])?,
            axis_z: lane(axes[2])?,
            ..Default::default()
        })
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn scale(a: [f64; 3], value: f64) -> [f64; 3] {
    a.map(|v| v * value)
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(value: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot(value, value).sqrt();
    (length.is_finite() && length > 0.0).then(|| scale(value, 1.0 / length))
}

impl Compiler<'_> {
    pub(super) fn field_frame_enter(
        &mut self,
        modifier_index: usize,
        copy_index: usize,
        spec: ArraySpec,
    ) -> Option<usize> {
        use eas3l_schema::limits::MAX_MIRRORS;
        if self.pt_depth >= MAX_POINT_STACK {
            self.truncated = true;
            self.pt_peak = self.pt_peak.max(self.pt_depth + 1);
            return None;
        }
        let key = (modifier_index, copy_index);
        let slot = if let Some(&slot) = self.field_slots.get(&key) {
            slot
        } else {
            if self.mirrors.len() >= MAX_MIRRORS {
                self.truncated = true;
                return None;
            }
            let Some(entry) = spec.frame(copy_index) else {
                self.truncated = true;
                return None;
            };
            let slot = self.mirrors.len() as i32;
            let xyz = |v: [f32; 4]| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
            self.scopes.push(ScopeEntry {
                kind: ScopeKind::FieldFrame {
                    modifier_index,
                    copy_index,
                },
                origin: xyz(entry.origin),
                axis_x: xyz(entry.axis_x),
                axis_y: xyz(entry.axis_y),
                axis_z: xyz(entry.axis_z),
                flags: 0,
                flip_flags: 0,
                blend_radius: 0.0,
                array_smooth: 0.0,
                pad5: 0,
            });
            self.mirrors.push(entry);
            self.field_slots.insert(key, slot);
            slot
        };
        let position = self.instructions.len();
        self.note_point_push();
        self.push_instr(InstructionEntry {
            op_type: OP_FRAME_ENTER as i32,
            idx: slot,
            ..Default::default()
        });
        Some(position)
    }

    pub(super) fn field_frame_exit(&mut self, enter: usize, child: i32) {
        let distance = self.instructions.len().saturating_sub(enter) as i32;
        let Some(open) = self.instructions.get_mut(enter) else {
            self.truncated = true;
            return;
        };
        open.pad0 = distance;
        let slot = open.idx;
        self.note_point_pop();
        self.push_instr(InstructionEntry {
            op_type: OP_FRAME_EXIT as i32,
            idx: slot,
            pad0: distance,
            src_a: child,
            dst: child,
            ..Default::default()
        });
    }

    pub(super) fn field_array_merge(&mut self, inputs: &[i32], blend: f32) -> i32 {
        let dst = inputs[0];
        let mut selectors = [0u32; 2];
        for (index, &reg) in inputs.iter().enumerate() {
            selectors[index / 8] |= (reg as u32) << (4 * (index % 8));
        }
        self.push_instr(InstructionEntry {
            op_type: OP_SMOOTH_UNION_N as i32,
            idx: inputs.len() as i32,
            blend,
            pad0: selectors[0] as i32,
            _pad1: selectors[1] as i32,
            dst,
            ..Default::default()
        });
        for &reg in &inputs[1..] {
            self.regs.free(reg);
        }
        dst
    }
}
