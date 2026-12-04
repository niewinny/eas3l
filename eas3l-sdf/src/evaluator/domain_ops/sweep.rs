//! Loft collapse and the curve sweep (`OP_LOFT` / `OP_SWEEP_CAP` / the curve
//! sweep), with the cap bevel.
//!
//! The f64 bodies are BYTE-MIRRORS of the WGSL (`texture_helpers/` /
//! `booleans/`), pinned by `renderer/tests/vm_parity.rs`: move, never reflow.

use super::*;

/// Loft section collapse — see `Opcode::LoftCollapse`. Computes the chord
/// parameter between the two loft slot origins, a Hermite centerline whose
/// end tangents are the slot z-axes (pre-flipped downstream at extraction)
/// scaled by `curvature × chord length` (curvature rides `origin.w`, CPU
/// mirror field `taper`; 0 = straight), a transport frame (z = the curve
/// tangent, x = the interpolated profile X projected perpendicular), and
/// maps the sample's section coordinates onto the selected end's profile
/// plane and frame. WGSL byte-mirror: `loftCollapse` in booleans/.
pub(in crate::evaluator) fn op_loft_collapse(
    p: [f64; 3],
    ea: &PrimitiveMirror,
    eb: &PrimitiveMirror,
    end_b: bool,
) -> [f64; 3] {
    let a = ea.origin;
    let b = eb.origin;
    let seg = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2];
    if l2 <= 1e-18 {
        return p;
    }
    let l = l2.sqrt();
    let rel = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = ((rel[0] * seg[0] + rel[1] * seg[1] + rel[2] * seg[2]) / l2).clamp(0.0, 1.0);

    let m = ea.taper.max(0.0);
    let ka = m * l;
    let ta = [ea.axes[2][0] * ka, ea.axes[2][1] * ka, ea.axes[2][2] * ka];
    let tb = [eb.axes[2][0] * ka, eb.axes[2][1] * ka, eb.axes[2][2] * ka];

    // Hermite centerline + derivative (a, b, ta, tb).
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = 3.0 * t2 - 2.0 * t3;
    let h11 = t3 - t2;
    let d00 = 6.0 * t2 - 6.0 * t;
    let d10 = 3.0 * t2 - 4.0 * t + 1.0;
    let d01 = 6.0 * t - 6.0 * t2;
    let d11 = 3.0 * t2 - 2.0 * t;
    let mut c = [0.0f64; 3];
    let mut dc = [0.0f64; 3];
    for i in 0..3 {
        c[i] = a[i] * h00 + ta[i] * h10 + b[i] * h01 + tb[i] * h11;
        dc[i] = a[i] * d00 + ta[i] * d10 + b[i] * d01 + tb[i] * d11;
    }

    // Transport frame: z = the curve tangent (chord fallback), x = the
    // interpolated profile X projected perpendicular (deterministic axis
    // fallback), y closes the right-handed set.
    let dlen2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];
    let z = if dlen2 > 1e-12 {
        let inv = 1.0 / dlen2.sqrt();
        [dc[0] * inv, dc[1] * inv, dc[2] * inv]
    } else {
        [seg[0] / l, seg[1] / l, seg[2] / l]
    };
    let xm = [
        ea.axes[0][0] + (eb.axes[0][0] - ea.axes[0][0]) * t,
        ea.axes[0][1] + (eb.axes[0][1] - ea.axes[0][1]) * t,
        ea.axes[0][2] + (eb.axes[0][2] - ea.axes[0][2]) * t,
    ];
    let xd = xm[0] * z[0] + xm[1] * z[1] + xm[2] * z[2];
    let mut xp = [xm[0] - z[0] * xd, xm[1] - z[1] * xd, xm[2] - z[2] * xd];
    let xp2 = xp[0] * xp[0] + xp[1] * xp[1] + xp[2] * xp[2];
    if xp2 <= 1e-12 {
        let pick = if z[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let pd = pick[0] * z[0] + pick[1] * z[1] + pick[2] * z[2];
        xp = [
            pick[0] - z[0] * pd,
            pick[1] - z[1] * pd,
            pick[2] - z[2] * pd,
        ];
    }
    let xlen = (xp[0] * xp[0] + xp[1] * xp[1] + xp[2] * xp[2])
        .sqrt()
        .max(1e-9);
    let x = [xp[0] / xlen, xp[1] / xlen, xp[2] / xlen];
    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];

    // Section coordinates of the sample around the centerline.
    let q = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let q2x = q[0] * x[0] + q[1] * x[1] + q[2] * x[2];
    let q2y = q[0] * y[0] + q[1] * y[1] + q[2] * y[2];

    // Re-apply the same section coordinate at the selected end's plane.
    let (o, fx, fy) = if end_b {
        (b, eb.axes[0], eb.axes[1])
    } else {
        (a, ea.axes[0], ea.axes[1])
    };
    [
        o[0] + fx[0] * q2x + fy[0] * q2y,
        o[1] + fx[1] * q2x + fy[1] * q2y,
        o[2] + fx[2] * q2x + fy[2] * q2y,
    ]
}

#[inline]
fn sweep_unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 <= 1e-18 {
        None
    } else {
        let inv = 1.0 / l2.sqrt();
        Some([v[0] * inv, v[1] * inv, v[2] * inv])
    }
}

#[inline]
fn sweep_entity_is_arc(nodes: &[PrimitiveMirror], si: usize) -> bool {
    let n = nodes.len();
    if n < 2 || nodes[si].flip_flags & 8 == 0 || nodes[si].taper <= 1e-9 {
        return false;
    }
    let ta = nodes[si].axes[2];
    let tb = nodes[(si + 1) % n].axes[2];
    let cross = [
        ta[1] * tb[2] - ta[2] * tb[1],
        ta[2] * tb[0] - ta[0] * tb[2],
        ta[0] * tb[1] - ta[1] * tb[0],
    ];
    cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2] > 1e-18
}

/// Unit tangent at the start and end of one sweep entity.
#[inline]
fn sweep_entity_tangents(nodes: &[PrimitiveMirror], si: usize) -> Option<([f64; 3], [f64; 3])> {
    let n = nodes.len();
    if sweep_entity_is_arc(nodes, si) {
        return Some((
            sweep_unit(nodes[si].axes[2])?,
            sweep_unit(nodes[(si + 1) % n].axes[2])?,
        ));
    }
    let a = nodes[si].origin;
    let b = nodes[(si + 1) % n].origin;
    let tangent = sweep_unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]])?;
    Some((tangent, tangent))
}

/// CAD path sweep — see `Opcode::CurveSweep`. Projects the sample onto the
/// closest path entity and reads section coordinates in that entity's
/// rotation-minimizing frame. Every straight run keeps one constant frame;
/// at a sharp middle point the classic angle-bisecting plane (normal =
/// normalized incoming + outgoing) selects the incoming or outgoing run.
/// This is the same miter construction used by a mesh sweep, so profiles do
/// not begin twisting before they reach a corner.
///
/// A node with `flip_flags` bit 3 starts an EXACT FILLET ARC to the next
/// node (a rounded path corner): radius in the spare `origin.w` (CPU
/// mirror `taper`), plane axis and span derived from the entry/exit
/// tangents. The projection lands on the arc itself and the section
/// frame rotates analytically with it, so rounded corners are perfectly
/// smooth — no sampling.
///
/// On an open path the axial excess beyond the closest endpoint rides
/// through on home local Z, so the regions past the ends map onto the
/// profile's own halves (natural caps) — unless that end node carries an
/// END ROUNDING (spare `origin.w`): then the excess clamps to 0 (the
/// side wall extends) and the separately-emitted `OP_SWEEP_CAP` cuts the
/// end plane with an exact edge fillet.
///
/// WGSL byte-mirror: `curveSweep` in booleans/.
pub(in crate::evaluator) fn op_curve_sweep(
    p: [f64; 3],
    home: &PrimitiveMirror,
    nodes: &[PrimitiveMirror],
) -> [f64; 3] {
    let n = nodes.len();
    if n < 2 {
        return p;
    }
    let cyclic = home.flip_flags & 1 != 0;
    let nseg = if cyclic { n } else { n - 1 };

    // Closest point over the path entities: straight segments, or the
    // exact fillet arc when the run's start node carries bit 3. Arc
    // geometry derives from the entry/exit tangents: axis = a x b,
    // span = acos(a.b), center = entry + (axis x a) * r.
    let mut best_d2 = f64::INFINITY;
    let mut best_seg = 0usize;
    let mut best_t = 0.0f64;
    let mut best_c = nodes[0].origin;
    let mut best_arc = false;
    for si in 0..nseg {
        let a = nodes[si].origin;
        let b = nodes[(si + 1) % n].origin;
        if nodes[si].flip_flags & 8 != 0 && nodes[si].taper > 1e-9 {
            let ta = nodes[si].axes[2];
            let tb = nodes[(si + 1) % n].axes[2];
            let axm = [
                ta[1] * tb[2] - ta[2] * tb[1],
                ta[2] * tb[0] - ta[0] * tb[2],
                ta[0] * tb[1] - ta[1] * tb[0],
            ];
            let axl2 = axm[0] * axm[0] + axm[1] * axm[1] + axm[2] * axm[2];
            if axl2 > 1e-18 {
                let inv = 1.0 / axl2.sqrt();
                let axis = [axm[0] * inv, axm[1] * inv, axm[2] * inv];
                let dot = (ta[0] * tb[0] + ta[1] * tb[1] + ta[2] * tb[2]).clamp(-1.0, 1.0);
                let span = dot.acos();
                let r = nodes[si].taper;
                // Basis at the entry spoke: xs = -(axis x a), ys = a.
                let inward = [
                    axis[1] * ta[2] - axis[2] * ta[1],
                    axis[2] * ta[0] - axis[0] * ta[2],
                    axis[0] * ta[1] - axis[1] * ta[0],
                ];
                let center = [
                    a[0] + inward[0] * r,
                    a[1] + inward[1] * r,
                    a[2] + inward[2] * r,
                ];
                let xs = [-inward[0], -inward[1], -inward[2]];
                let q = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                let qx = q[0] * xs[0] + q[1] * xs[1] + q[2] * xs[2];
                let qy = q[0] * ta[0] + q[1] * ta[1] + q[2] * ta[2];
                let theta = qy.atan2(qx).clamp(0.0, span);
                let (sn, cs) = theta.sin_cos();
                let c = [
                    center[0] + (xs[0] * cs + ta[0] * sn) * r,
                    center[1] + (xs[1] * cs + ta[1] * sn) * r,
                    center[2] + (xs[2] * cs + ta[2] * sn) * r,
                ];
                let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_seg = si;
                    best_t = if span > 1e-9 { theta / span } else { 0.0 };
                    best_c = c;
                    best_arc = true;
                }
                continue;
            }
        }
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        if l2 <= 1e-18 {
            continue;
        }
        let rel = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let t = ((rel[0] * ab[0] + rel[1] * ab[1] + rel[2] * ab[2]) / l2).clamp(0.0, 1.0);
        let c = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if d2 < best_d2 {
            best_d2 = d2;
            best_seg = si;
            best_t = t;
            best_c = c;
            best_arc = false;
        }
    }
    if !best_d2.is_finite() {
        return p;
    }

    // A whole region outside a sharp corner projects to the shared endpoint
    // of both adjacent entities. Strict `<` in the closest-entity loop would
    // otherwise give that region to whichever entity happened to be visited
    // first. Partition it with the classic sweep miter plane instead.
    let junction = if best_t >= 1.0 - 1e-6 {
        if cyclic || best_seg + 1 < nseg {
            Some(((best_seg + 1) % n, best_seg, (best_seg + 1) % nseg))
        } else {
            None
        }
    } else if best_t <= 1e-6 {
        if cyclic || best_seg > 0 {
            Some((
                best_seg,
                if best_seg > 0 { best_seg - 1 } else { nseg - 1 },
                best_seg,
            ))
        } else {
            None
        }
    } else {
        None
    };
    if let Some((corner, incoming_seg, outgoing_seg)) = junction {
        if let (Some((_, incoming)), Some((outgoing, _))) = (
            sweep_entity_tangents(nodes, incoming_seg),
            sweep_entity_tangents(nodes, outgoing_seg),
        ) {
            let turn_dot =
                incoming[0] * outgoing[0] + incoming[1] * outgoing[1] + incoming[2] * outgoing[2];
            let bisector = [
                incoming[0] + outgoing[0],
                incoming[1] + outgoing[1],
                incoming[2] + outgoing[2],
            ];
            let bisector_l2 =
                bisector[0] * bisector[0] + bisector[1] * bisector[1] + bisector[2] * bisector[2];
            if turn_dot < 1.0 - 1e-6 && bisector_l2 > 1e-12 {
                let c = nodes[corner].origin;
                let rel = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let side = rel[0] * bisector[0] + rel[1] * bisector[1] + rel[2] * bisector[2];
                let selected = if side > 0.0 {
                    outgoing_seg
                } else {
                    incoming_seg
                };
                best_seg = selected;
                best_t = if selected == outgoing_seg { 0.0 } else { 1.0 };
                best_c = c;
                best_arc = sweep_entity_is_arc(nodes, selected);
            }
        }
    }

    // Section frame at the projection. ARC winner: rotate the entry
    // frame analytically around the arc axis by theta — exact rotation-
    // minimizing transport, zero faceting. STRAIGHT winner: the geometric
    // run tangent plus its start node's transported X, held constant all the
    // way to the miter plane. Y closes the right-handed set.
    let fa = &nodes[best_seg];
    let fb = &nodes[(best_seg + 1) % n];
    let t = best_t;
    let (z, x) = if best_arc {
        let ta = fa.axes[2];
        let tb = fb.axes[2];
        let axm = [
            ta[1] * tb[2] - ta[2] * tb[1],
            ta[2] * tb[0] - ta[0] * tb[2],
            ta[0] * tb[1] - ta[1] * tb[0],
        ];
        let axl = (axm[0] * axm[0] + axm[1] * axm[1] + axm[2] * axm[2])
            .sqrt()
            .max(1e-12);
        let axis = [axm[0] / axl, axm[1] / axl, axm[2] / axl];
        let dot = (ta[0] * tb[0] + ta[1] * tb[1] + ta[2] * tb[2]).clamp(-1.0, 1.0);
        let theta = t * dot.acos();
        let rot = |v: [f64; 3]| -> [f64; 3] {
            let (sn, cs) = theta.sin_cos();
            let kv = [
                axis[1] * v[2] - axis[2] * v[1],
                axis[2] * v[0] - axis[0] * v[2],
                axis[0] * v[1] - axis[1] * v[0],
            ];
            let kd = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
            [
                v[0] * cs + kv[0] * sn + axis[0] * kd * (1.0 - cs),
                v[1] * cs + kv[1] * sn + axis[1] * kd * (1.0 - cs),
                v[2] * cs + kv[2] * sn + axis[2] * kd * (1.0 - cs),
            ]
        };
        (rot(ta), rot(fa.axes[0]))
    } else {
        let ab = [
            fb.origin[0] - fa.origin[0],
            fb.origin[1] - fa.origin[1],
            fb.origin[2] - fa.origin[2],
        ];
        let z = sweep_unit(ab).unwrap_or(fa.axes[2]);
        let xd = fa.axes[0][0] * z[0] + fa.axes[0][1] * z[1] + fa.axes[0][2] * z[2];
        let mut xp = [
            fa.axes[0][0] - z[0] * xd,
            fa.axes[0][1] - z[1] * xd,
            fa.axes[0][2] - z[2] * xd,
        ];
        let xp2 = xp[0] * xp[0] + xp[1] * xp[1] + xp[2] * xp[2];
        if xp2 <= 1e-12 {
            let pick = if z[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let pd = pick[0] * z[0] + pick[1] * z[1] + pick[2] * z[2];
            xp = [
                pick[0] - z[0] * pd,
                pick[1] - z[1] * pd,
                pick[2] - z[2] * pd,
            ];
        }
        let xlen = (xp[0] * xp[0] + xp[1] * xp[1] + xp[2] * xp[2])
            .sqrt()
            .max(1e-9);
        (z, [xp[0] / xlen, xp[1] / xlen, xp[2] / xlen])
    };
    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];

    // Section coordinates around the projection; axial excess only past an
    // OPEN path's ends (the clamp zeroes it elsewhere), signed so the start
    // maps behind the home slice and the end in front of it.
    let q = [p[0] - best_c[0], p[1] - best_c[1], p[2] - best_c[2]];
    let u = q[0] * x[0] + q[1] * x[1] + q[2] * x[2];
    let v = q[0] * y[0] + q[1] * y[1] + q[2] * y[2];
    let mut w = 0.0;
    if !cyclic {
        // A ROUNDED end (taper > 0) clamps the excess to 0 instead: the
        // side wall extends past the end plane and the separately-emitted
        // OP_SWEEP_CAP cuts it there with an exact edge fillet.
        if best_seg == 0 && best_t <= 0.0 && nodes[0].taper <= 1e-9 {
            let e = nodes[0].origin;
            let tz = nodes[0].axes[2];
            w = ((p[0] - e[0]) * tz[0] + (p[1] - e[1]) * tz[1] + (p[2] - e[2]) * tz[2]).min(0.0);
        } else if best_seg == nseg - 1 && best_t >= 1.0 && nodes[n - 1].taper <= 1e-9 {
            let e = nodes[n - 1].origin;
            let tz = nodes[n - 1].axes[2];
            w = ((p[0] - e[0]) * tz[0] + (p[1] - e[1]) * tz[1] + (p[2] - e[2]) * tz[2]).max(0.0);
        }
    }

    let o = home.origin;
    let hx = home.axes[0];
    let hy = home.axes[1];
    let hz = home.axes[2];
    [
        o[0] + hx[0] * u + hy[0] * v + hz[0] * w,
        o[1] + hx[1] * u + hy[1] * v + hz[1] * w,
        o[2] + hx[2] * u + hy[2] * v + hz[2] * w,
    ]
}

/// Sweep end-cap edge BEVEL — see `Opcode::SweepCap`. Cuts the extended
/// side wall at the end plane through the PROFILED smooth-intersect
/// family (the same Round/Chamfer/Sharp/Soft/Tight classes the Ngon
/// corners and the bevel use): `r` is the bevel radius (0 = hard cut),
/// the end node's `flags` pack the class (bits 0-7) and the chamfer
/// smooth x4096 (bits 8+). 1-Lipschitz in both operands. WGSL
/// byte-mirror: the `OP_SWEEP_CAP` arm in texture_helpers/.
pub(in crate::evaluator) fn sweep_cap_bevel(a: f64, dp: f64, r: f64, flags: u32) -> f64 {
    if r < 1e-4 {
        return a.max(dp);
    }
    use eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT;
    let class = f64::from(flags & 0xff);
    let smooth = f64::from(flags >> 8) / 4096.0;
    apply_boolean_with_profile(a, dp, BOOL_OP_SMOOTH_INTERSECT, r, class, smooth)
}
