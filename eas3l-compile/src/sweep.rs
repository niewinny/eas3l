//! March support for a plain Box carried by an open polyline of straight runs.

use crate::ir::ChainIR;
use eas3l_schema::opcodes::{OP_CURVE_SWEEP, OP_EVAL_PRIM, OP_POP_POINT, OP_PUSH_POINT};
use eas3l_schema::primitives::PRIM_BOX;

/// The four-op tape leaves the Box as the final field. Another operation can
/// move the isosurface; a clearance for the Box alone cannot protect it.
/// Inspect the final encoded slots so localization and old tapes use the same test.
pub fn is_guarded_sweep_box(chain: &ChainIR) -> bool {
    let ([prim], [push, sweep, leaf, pop]) =
        (chain.prims.as_slice(), chain.instructions.as_slice())
    else {
        return false;
    };
    if push.op_type != OP_PUSH_POINT as i32
        || sweep.op_type != OP_CURVE_SWEEP as i32
        || leaf.op_type != OP_EVAL_PRIM as i32
        || leaf.idx != 0
        || leaf.pad0 != 0
        || pop.op_type != OP_POP_POINT as i32
        || prim.prim_type != PRIM_BOX
        || prim.rounding != 0.0
        || prim.bevel != 0.0
        || prim.taper != 0.0
        || !(prim.min_scale > 0.0 && prim.min_scale.is_finite())
        || !prim.inv_matrix.iter().all(|v| v.is_finite())
        || !prim.half_extents.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return false;
    }
    let Some(home) = usize::try_from(sweep.idx)
        .ok()
        .and_then(|i| chain.mirror_slots.get(i))
    else {
        return false;
    };
    let Ok(start) = usize::try_from(sweep.pad0) else {
        return false;
    };
    let count = sweep.aux1 as usize;
    let Some(nodes) = chain.mirror_slots.get(start..start.saturating_add(count)) else {
        return false;
    };
    if count < 3
        || home.flip_flags & 1 != 0
        || !home.origin[..3].iter().all(|v| v.is_finite())
        || [home.axis_x, home.axis_y, home.axis_z]
            .iter()
            .any(|axis| !axis[..3].iter().all(|v| v.is_finite()))
        || nodes
            .iter()
            .any(|node| node.flip_flags & 8 != 0 || node.origin[3] != 0.0)
    {
        return false;
    }
    // Exclude degenerate runs using the stricter of curveSweep's projection
    // and frame thresholds. Reject the fallback axis when the stored X is
    // parallel to its run; the ordinary transported frame stays in use.
    if !nodes.windows(2).all(|pair| {
        let delta: [f32; 3] = std::array::from_fn(|k| pair[1].origin[k] - pair[0].origin[k]);
        let l2 = delta.iter().map(|v| v * v).sum::<f32>();
        let t = delta.map(|v| v / l2.sqrt());
        let x = pair[0].axis_x;
        let dot = (0..3).map(|k| t[k] * x[k]).sum::<f32>();
        let x2 = (0..3).map(|k| (x[k] - t[k] * dot).powi(2)).sum::<f32>();
        l2.is_finite() && l2 > 1e-10 && x2.is_finite() && x2 > 1e-8
    }) {
        return false;
    }
    // Pull each Box plane through the actual primitive inverse and home
    // basis. Transverse projection has gain one. At a natural end the
    // axial excess uses that node's encoded axis, even on an older tape
    // where it differs from the segment direction. A margin below two
    // makes half the signed plane value a lower bound in path units.
    let cap_axis_gain = [nodes[0].axis_z, nodes[count - 1].axis_z].map(|a| {
        a[..3]
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt()
    });
    if cap_axis_gain.iter().any(|v| !v.is_finite()) {
        return false;
    }
    (0..3).all(|row| {
        let [u, v, w] = [home.axis_x, home.axis_y, home.axis_z].map(|a| {
            (0..3)
                .map(|k| f64::from(a[k]) * f64::from(prim.inv_matrix[4 * k + row]))
                .sum::<f64>()
        });
        let sweep_gain = u.hypot(v) + w.abs() * cap_axis_gain[0].max(cap_axis_gain[1]);
        let identity_gain = (0..3)
            .map(|k| f64::from(prim.inv_matrix[4 * k + row]).powi(2))
            .sum::<f64>()
            .sqrt();
        f64::from(prim.min_scale) * sweep_gain.max(identity_gain) < 1.99
    })
}
