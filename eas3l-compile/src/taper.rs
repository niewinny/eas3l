//! Resolve the generic taper's window from its actual compiled source prefix.
//! Nothing is sampled or allocated on chains that carry no taper instruction.

use crate::bounds::{analyze_bounds, BoundQuality};
use crate::ir::{PrimIR, ScopeEntry};
use crate::layout::{InstructionEntry, PrimMirrorEntry};
use crate::rounding::{ceil_to_f32, floor_to_f32};
use eas3l_schema::opcodes::{OP_BOOL_SCOPE, OP_POP_POINT, OP_PUSH_POINT, OP_TAPER};

/// A bare Box's initial taper changes its sharp faces before edge rounding.
/// Keep the bracket and scope for bounds/composition, but mark its point op as
/// construction-only. The leaf carries its own four derived scalars, so two
/// occurrences of a shared primitive never overwrite each other's geometry.
/// Other source expressions keep the general domain-warp contract.
pub fn lower_box_rounding(
    prims: &[PrimIR],
    tape: &mut [InstructionEntry],
    slots: &[PrimMirrorEntry],
) {
    use eas3l_schema::opcodes::OP_EVAL_PRIM;

    for pos in 1..tape.len().saturating_sub(2) {
        if tape[pos - 1].op_type != OP_PUSH_POINT as i32
            || tape[pos].op_type != OP_TAPER as i32
            || tape[pos + 1].op_type != OP_EVAL_PRIM as i32
            || tape[pos + 2].op_type != OP_POP_POINT as i32
        {
            continue;
        }
        let (Ok(slot), Ok(prim_idx)) = (
            usize::try_from(tape[pos].idx),
            usize::try_from(tape[pos + 1].idx),
        ) else {
            continue;
        };
        let (Some(entry), Some(prim)) = (slots.get(slot), prims.get(prim_idx)) else {
            continue;
        };
        if prim.prim_type != eas3l_schema::primitives::PRIM_BOX
            || entry.blend_radius == 0.0
            || !(0..=2).contains(&entry.flags)
            || prim
                .half_extents
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
        {
            continue;
        }
        let axis = entry.flags as usize;
        let axes = [entry.axis_x, entry.axis_y, entry.axis_z];
        // The Box's actual frame must agree with the scope's orthonormal
        // frame. Rotations, reflections and nonuniform object scales qualify;
        // a sheared member retains the general warp instead of being silently
        // replaced by an incorrectly planar hexahedron.
        let m = &prim.inv_matrix;
        let mut diagonal = [0.0f64; 3];
        let mut aligned = true;
        for a in 0..3 {
            for b in 0..3 {
                let value: f64 = (0..3)
                    .map(|k| f64::from(m[k * 4 + a]) * f64::from(axes[b][k]))
                    .sum();
                if a == b {
                    diagonal[a] = value;
                } else {
                    let row_norm = (0..3)
                        .map(|k| f64::from(m[k * 4 + a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    aligned &= value.is_finite() && value.abs() <= 1e-6 * row_norm;
                }
            }
        }
        if !aligned || diagonal.iter().any(|v| !v.is_finite() || v.abs() <= 1e-12) {
            continue;
        }
        let lower = f64::from(entry.origin[3]);
        let upper = f64::from(f32::from_bits(entry._pad5 as u32));
        let width = upper - lower;
        if !width.is_finite() || width <= 1e-9 {
            continue;
        }
        let origin: [f64; 3] = std::array::from_fn(|a| {
            f64::from(m[12 + a])
                + (0..3)
                    .map(|k| f64::from(m[k * 4 + a]) * f64::from(entry.origin[k]))
                    .sum::<f64>()
        });
        let axial_scale = diagonal[axis].recip();
        let half = f64::from(prim.half_extents[axis]);
        // The native finite taper holds outside its window. The entire Box
        // must be inside that window for one set of planar faces to describe
        // it. AUTO_BOUNDS satisfies this; explicit native fixtures need not.
        let t0 = (axial_scale * (-half - origin[axis]) - lower) / width;
        let t1 = (axial_scale * (half - origin[axis]) - lower) / width;
        if t0.min(t1) < -1e-6 || t0.max(t1) > 1.0 + 1e-6 {
            continue;
        }
        let amount = f64::from(entry.blend_radius).clamp(-1.0, 0.99);
        let s0 = 1.0 + amount * (axial_scale * origin[axis] + lower) / width;
        let slope = -amount * axial_scale / width;
        let data = [s0, slope, origin[(axis + 1) % 3], origin[(axis + 2) % 3]];
        if data.iter().any(|v| !(*v as f32).is_finite()) || s0 - slope.abs() * half <= 0.0 {
            continue;
        }
        let stored = data.map(|v| v as f32);
        let mut cap_axial = [0.0f64; 2];
        let mut cap_motion = [0.0f64; 2];
        let mut finite_planes = true;
        for a in 0..2 {
            let h = prim.half_extents[(axis + 1 + a) % 3];
            let o = stored[2 + a];
            for side in [-1.0f32, 1.0] {
                let wall_slope = (side * h - o) * stored[1];
                let wall_origin = o * (1.0 - stored[0]) + side * h * stored[0];
                finite_planes &= wall_origin.is_finite() && (wall_slope * wall_slope).is_finite();
                let slope = f64::from(wall_slope);
                let length = (1.0 + slope * slope).sqrt();
                cap_axial[a] = cap_axial[a].max(slope.abs() / length);
                cap_motion[a] = cap_motion[a].max(length + slope.abs());
            }
        }
        // This is an exterior sublevel enclosure, distinct from the shader's
        // upper gradient bound. Round is an exact member-space distance.
        // The other profiles dominate the greatest unit-plane distance / Γ.
        // Clamp a point first to the caps, then to that rectangle: a field
        // deficit ε moves it at most ε*Γ*sqrt(1+Cx²+Cy²) to the sharp body.
        // Bounds apply this pad AFTER the retained construction scope.
        let gain = if prim.rounding < 0.0001 || prim.profile < 0.5 {
            1.0
        } else {
            ((1.0 + cap_axial[0] + cap_axial[1])
                * (1.0 + cap_motion[0].powi(2) + cap_motion[1].powi(2)))
            .sqrt()
        };
        let gain = ceil_to_f32(gain * (1.0 + 16.0 * f64::from(f32::EPSILON)));
        if !finite_planes || !gain.is_finite() {
            continue;
        }
        tape[pos].aux1 = 1.0;
        let leaf = &mut tape[pos + 1];
        leaf.pad0 = entry.flags + 1;
        leaf.blend = data[0] as f32;
        leaf.profile = data[1] as f32;
        leaf.smooth = data[2] as f32;
        leaf.aux1 = data[3] as f32;
        leaf.aux2 = gain;
    }
}

/// Stamp AUTO_BOUNDS taper slots innermost first. A taper scope brackets its
/// entire accumulated source (including booleans and earlier deformations),
/// so the canonical bounds analyzer can resolve that exact subexpression.
/// Invalid/unbounded inputs fail the enclosing build instead of loading an
/// unresolved payload. Explicit resolved payloads support native fixtures.
pub fn resolve_taper_bounds(
    prims: &[PrimIR],
    tape: &[InstructionEntry],
    slots: &mut [PrimMirrorEntry],
    scopes: &mut [ScopeEntry],
) -> bool {
    for (pos, ins) in tape.iter().enumerate().rev() {
        if ins.op_type != OP_TAPER as i32 {
            continue;
        }
        let Ok(slot) = usize::try_from(ins.idx) else {
            return false;
        };
        let Some(entry) = slots.get(slot).copied() else {
            return false;
        };
        // Only raw AUTO_BOUNDS input has this exact sentinel. Resolved slots
        // carry the source radial reach as positive f32 bits instead.
        if entry.flip_flags != 1 {
            continue;
        }
        let mut depth = 0usize;
        let Some(end) = tape.iter().enumerate().skip(pos + 1).find_map(|(i, next)| {
            match next.op_type as u32 {
                OP_PUSH_POINT | OP_BOOL_SCOPE => depth += 1,
                OP_POP_POINT if depth == 0 => return Some(i),
                OP_POP_POINT => depth -= 1,
                _ => {}
            }
            None
        }) else {
            return false;
        };
        let source = analyze_bounds(prims, &tape[pos + 1..end], scopes);
        if source.quality != BoundQuality::ExactRules || !source.output.is_valid() {
            return false;
        }
        let axis = entry.flags.clamp(0, 2) as usize;
        let axes = [entry.axis_x, entry.axis_y, entry.axis_z];
        if (0..3).any(|a| {
            (0..3).any(|b| {
                let dot: f64 = (0..3)
                    .map(|k| f64::from(axes[a][k]) * f64::from(axes[b][k]))
                    .sum();
                !dot.is_finite() || (dot - if a == b { 1.0 } else { 0.0 }).abs() > 1e-4
            })
        }) {
            return false;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut radius = 0.0f64;
        for corner in 0..8 {
            let rel: [f64; 3] = std::array::from_fn(|a| {
                f64::from(if corner & (1 << a) == 0 {
                    source.output.min[a]
                } else {
                    source.output.max[a]
                }) - f64::from(entry.origin[a])
            });
            let local: [f64; 3] =
                std::array::from_fn(|a| (0..3).map(|k| rel[k] * f64::from(axes[a][k])).sum());
            lo = lo.min(local[axis]);
            hi = hi.max(local[axis]);
            radius =
                radius.max((local[(axis + 1) % 3].powi(2) + local[(axis + 2) % 3].powi(2)).sqrt());
        }
        if !lo.is_finite() || !hi.is_finite() || !radius.is_finite() {
            return false;
        }
        let Some(scope) = scopes.get_mut(slot) else {
            return false;
        };
        let lower = floor_to_f32(lo);
        let upper = ceil_to_f32(hi);
        let radial_value = ceil_to_f32(radius.max(1e-6));
        if !lower.is_finite() || !upper.is_finite() || !radial_value.is_finite() {
            return false;
        }
        let radial = radial_value.to_bits() as i32;
        slots[slot].origin[3] = lower;
        slots[slot]._pad5 = upper.to_bits() as i32;
        slots[slot].flip_flags = radial;
        scope.array_smooth = lower;
        scope.pad5 = upper.to_bits() as i32;
        scope.flip_flags = radial;
    }
    true
}
