// =============================================================================
// Domain deformations — twist + bend + revolve + elongate
// =============================================================================

// [taper-modifier-axis:begin]
// Exact radial taper within the resolved source cylinder; radial translation
// outside it supplies a continuous global Lipschitz bound without phantom
// geometry. This whole region is absent before any TAPER tape commits.
fn taperModifierPoint(de: PrimMirrorEntry, p: vec3<f32>) -> vec3<f32> {
    let width = bitcast<f32>(de._pad5) - de.origin.w;
    let radius = bitcast<f32>(de.flipFlags);
    if (de.blendRadius == 0.0 || width <= 1e-9 || radius <= 0.0) { return p; }
    let rel = p - de.origin.xyz;
    var q = vec3<f32>(dot(rel, de.axisX.xyz), dot(rel, de.axisY.xyz), dot(rel, de.axisZ.xyz));
    let axis = clamp(de.flags, 0, 2);
    let a = (axis + 1) % 3;
    let b = (axis + 2) % 3;
    let amount = clamp(de.blendRadius, -1.0, 0.99);
    let t = clamp((q[axis] - de.origin.w) / width, 0.0, 1.0);
    let scale = 1.0 - amount * t;
    let r = sqrt(q[a] * q[a] + q[b] * q[b]);
    var inv = 1.0 / scale;
    if (r > scale * radius) { inv = 1.0 + (1.0 - scale) * radius / r; }
    q[a] = q[a] * inv;
    q[b] = q[b] * inv;
    return de.origin.xyz + q.x * de.axisX.xyz + q.y * de.axisY.xyz + q.z * de.axisZ.xyz;
}

fn taperModifierW(de: PrimMirrorEntry, prevW: f32) -> f32 {
    let width = bitcast<f32>(de._pad5) - de.origin.w;
    let radius = bitcast<f32>(de.flipFlags);
    if (de.blendRadius == 0.0 || width <= 1e-9 || radius <= 0.0) { return prevW; }
    let amount = clamp(de.blendRadius, -1.0, 0.99);
    let factor = min(1.0, 1.0 - amount) / (1.0 + abs(amount) * radius / width);
    return prevW * factor;
}
// [taper-modifier-axis:end]

// Twist around an axis: rotates the perpendicular plane proportionally
// to distance along the axis. axis: 0=X, 1=Y, 2=Z.
fn opTwist(p: vec3<f32>, k: f32, axis: i32) -> vec3<f32> {
    if (axis == 0) {
        let t = k * p.x;
        let c = cos(t);
        let s = sin(t);
        return vec3<f32>(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
    } else if (axis == 1) {
        let t = k * p.y;
        let c = cos(t);
        let s = sin(t);
        return vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    }
    let t = k * p.z;
    let c = cos(t);
    let s = sin(t);
    return vec3<f32>(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

// The axial coordinate a bend's angle reads: clamped into [lo, hi] when the
// slot's limits bit is set. Byte-mirror of evaluator.rs bend_reach.
fn bendReach(x: f32, limited: bool, lo: f32, hi: f32) -> f32 {
    if (limited) {
        return min(max(x, lo), hi);
    }
    return x;
}

// Bend along an axis — curves the axis toward the next perpendicular axis.
// Bend X → curves toward Y, Bend Y → curves toward Z, Bend Z → curves toward X.
// `limited` clamps the axial coordinate the ANGLE reads into [lo, hi]: still a
// rotation about the frame's perpendicular axis (norm-preserving, continuous);
// beyond a limit the material carries on rigidly. Unlimited is the old warp,
// bit for bit. Byte-mirror of evaluator.rs op_bend.
fn opBend(p: vec3<f32>, k: f32, axis: i32, limited: bool, lo: f32, hi: f32) -> vec3<f32> {
    if (axis == 0) {
        let t = k * bendReach(p.x, limited, lo, hi);
        let c = cos(t);
        let s = sin(t);
        return vec3<f32>(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
    } else if (axis == 1) {
        let t = k * bendReach(p.y, limited, lo, hi);
        let c = cos(t);
        let s = sin(t);
        return vec3<f32>(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
    }
    let t = k * bendReach(p.z, limited, lo, hi);
    let c = cos(t);
    let s = sin(t);
    return vec3<f32>(s * p.z + c * p.x, p.y, c * p.z - s * p.x);
}

// Revolve (lathe) around an axis: keep the axis coordinate, put
// (radial distance − w) on the first non-axis coordinate in XYZ order,
// zero the other — the child field is only ever sampled on its profile
// half-plane, whose zero-set slice sweeps 360° around the axis.
// axis: 0=X, 1=Y, 2=Z. Byte-mirror of evaluator.rs op_revolve.
// 1-Lipschitz (fold + slice), so deformW passes w through unchanged.
fn opRevolve(p: vec3<f32>, w: f32, axis: i32) -> vec3<f32> {
    if (axis == 0) {
        let r = length(p.yz);
        return vec3<f32>(p.x, r - w, 0.0);
    } else if (axis == 1) {
        let r = length(p.xz);
        return vec3<f32>(r - w, p.y, 0.0);
    }
    let r = length(p.xy);
    return vec3<f32>(r - w, 0.0, p.z);
}

// Loft section collapse — byte-mirror of evaluator.rs op_loft_collapse.
// Chord parameter between the two loft slot origins, a Hermite centerline
// (end tangents = the slot z-axes, pre-flipped downstream at extraction,
// scaled by curvature*chord — curvature rides origin.w), a transport frame
// (z = curve tangent, x = interpolated profile X), then the sample's
// section coordinates re-applied at the selected end's plane and frame.
fn loftCollapse(p: vec3<f32>, deA: PrimMirrorEntry, deB: PrimMirrorEntry, endB: bool) -> vec3<f32> {
    let a = deA.origin.xyz;
    let b = deB.origin.xyz;
    let seg = b - a;
    let l2 = dot(seg, seg);
    if (l2 <= 1e-18) {
        return p;
    }
    let l = sqrt(l2);
    let rel = p - a;
    let t = clamp(dot(rel, seg) / l2, 0.0, 1.0);

    let m = max(deA.origin.w, 0.0);
    let ka = m * l;
    let ta = deA.axisZ.xyz * ka;
    let tb = deB.axisZ.xyz * ka;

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
    let c = a * h00 + ta * h10 + b * h01 + tb * h11;
    let dc = a * d00 + ta * d10 + b * d01 + tb * d11;

    // Transport frame: z = curve tangent (chord fallback), x = interpolated
    // profile X projected perpendicular (deterministic axis fallback).
    var z = seg / l;
    let dlen2 = dot(dc, dc);
    if (dlen2 > 1e-12) {
        z = dc / sqrt(dlen2);
    }
    let xm = mix(deA.axisX.xyz, deB.axisX.xyz, t);
    var xp = xm - z * dot(xm, z);
    if (dot(xp, xp) <= 1e-12) {
        var pick = vec3<f32>(0.0, 0.0, 1.0);
        if (abs(z.z) >= 0.9) {
            pick = vec3<f32>(1.0, 0.0, 0.0);
        }
        xp = pick - z * dot(pick, z);
    }
    let x = xp / max(length(xp), 1e-9);
    let y = cross(z, x);

    // Section coordinates around the centerline, re-applied at the end.
    let q = p - c;
    let q2x = dot(q, x);
    let q2y = dot(q, y);
    if (endB) {
        return b + deB.axisX.xyz * q2x + deB.axisY.xyz * q2y;
    }
    return a + deA.axisX.xyz * q2x + deA.axisY.xyz * q2y;
}

fn sweepEntityIsArc(fenceStart: i32, n: i32, si: i32) -> bool {
    let ea = getMirrorEntry(fenceStart + si);
    if ((ea.flipFlags & 8) == 0 || ea.origin.w <= 1e-9) {
        return false;
    }
    let eb = getMirrorEntry(fenceStart + ((si + 1) % n));
    let axis = cross(ea.axisZ.xyz, eb.axisZ.xyz);
    return dot(axis, axis) > 1e-18;
}

// Unit tangent at one end of a sweep entity. Straight entities derive it from
// their endpoints; exact arcs retain their authored entry/exit tangents.
fn sweepEntityTangent(
    fenceStart: i32, n: i32, si: i32, atEnd: bool
) -> vec3<f32> {
    let ea = getMirrorEntry(fenceStart + si);
    let eb = getMirrorEntry(fenceStart + ((si + 1) % n));
    if (sweepEntityIsArc(fenceStart, n, si)) {
        let tangent = select(ea.axisZ.xyz, eb.axisZ.xyz, atEnd);
        return tangent / max(length(tangent), 1e-9);
    }
    let delta = eb.origin.xyz - ea.origin.xyz;
    return delta / max(length(delta), 1e-9);
}

// CAD path sweep — byte-mirror of evaluator.rs op_curve_sweep. Projects
// the sample onto the closest path entity — a straight segment, or the
// EXACT fillet arc when the run's start node carries flipFlags bit 3
// (radius in the spare origin.w; plane axis and span derived from the
// entry/exit tangents) — reads its section coordinates in the entity's
// frame. Straight runs keep one constant transported frame and sharp
// junctions switch on the incoming+outgoing angle-bisecting miter plane;
// arcs rotate the entry frame analytically (zero faceting). The section is
// then re-applied in the HOME frame. Open-path axial excess rides home
// local Z as a natural cap unless that end node carries an end rounding
// in origin.w: then the side wall extends and OP_SWEEP_CAP cuts it with
// the edge fillet.
fn curveSweep(p: vec3<f32>, home: PrimMirrorEntry, fenceStart: i32, count: i32) -> vec3<f32> {
    let n = count;
    if (n < 2) {
        return p;
    }
    let cyclic = (home.flipFlags & 1) != 0;
    var nseg = n - 1;
    if (cyclic) {
        nseg = n;
    }

    // Closest point over the path entities.
    var bestD2 = 1e30;
    var bestSeg = 0;
    var bestT = 0.0;
    var bestC = getMirrorEntry(fenceStart).origin.xyz;
    var bestArc = false;
    for (var si: i32 = 0; si < nseg; si = si + 1) {
        let ea = getMirrorEntry(fenceStart + si);
        let a = ea.origin.xyz;
        let b = getMirrorEntry(fenceStart + ((si + 1) % n)).origin.xyz;
        if ((ea.flipFlags & 8) != 0 && ea.origin.w > 1e-9) {
            let ta = ea.axisZ.xyz;
            let tb = getMirrorEntry(fenceStart + ((si + 1) % n)).axisZ.xyz;
            let axm = cross(ta, tb);
            let axl2 = dot(axm, axm);
            if (axl2 > 1e-18) {
                let axis = axm / sqrt(axl2);
                let span = acos(clamp(dot(ta, tb), -1.0, 1.0));
                let r = ea.origin.w;
                let inward = cross(axis, ta);
                let center = a + inward * r;
                let xs = -inward;
                let q = p - center;
                let theta = clamp(atan2(dot(q, ta), dot(q, xs)), 0.0, span);
                let c = center + (xs * cos(theta) + ta * sin(theta)) * r;
                let d = p - c;
                let d2 = dot(d, d);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestSeg = si;
                    bestT = select(0.0, theta / span, span > 1e-9);
                    bestC = c;
                    bestArc = true;
                }
                continue;
            }
        }
        let ab = b - a;
        let l2 = dot(ab, ab);
        if (l2 <= 1e-18) {
            continue;
        }
        let t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
        let c = a + ab * t;
        let d = p - c;
        let d2 = dot(d, d);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestSeg = si;
            bestT = t;
            bestC = c;
            bestArc = false;
        }
    }
    // [sweep-nearest] Camera march may reuse this closest-site result.
    if (bestD2 >= 1e30) {
        return p;
    }

    // Resolve the shared-endpoint region at a sharp middle point with the
    // same angle-bisecting miter plane as a classic mesh sweep.
    var hasJunction = false;
    var corner = 0;
    var incomingSeg = 0;
    var outgoingSeg = 0;
    if (bestT >= 1.0 - 1e-6) {
        if (cyclic || bestSeg + 1 < nseg) {
            hasJunction = true;
            corner = (bestSeg + 1) % n;
            incomingSeg = bestSeg;
            outgoingSeg = (bestSeg + 1) % nseg;
        }
    } else if (bestT <= 1e-6) {
        if (cyclic || bestSeg > 0) {
            hasJunction = true;
            corner = bestSeg;
            incomingSeg = select(nseg - 1, bestSeg - 1, bestSeg > 0);
            outgoingSeg = bestSeg;
        }
    }
    if (hasJunction) {
        let incoming = sweepEntityTangent(fenceStart, n, incomingSeg, true);
        let outgoing = sweepEntityTangent(fenceStart, n, outgoingSeg, false);
        let turnDot = dot(incoming, outgoing);
        let bisector = incoming + outgoing;
        if (turnDot < 1.0 - 1e-6 && dot(bisector, bisector) > 1e-12) {
            let c = getMirrorEntry(fenceStart + corner).origin.xyz;
            let selected = select(incomingSeg, outgoingSeg, dot(p - c, bisector) > 0.0);
            bestSeg = selected;
            bestT = select(1.0, 0.0, selected == outgoingSeg);
            bestC = c;
            bestArc = sweepEntityIsArc(fenceStart, n, selected);
        }
    }

    // Section frame at the projection: arcs rotate the entry frame
    // analytically around the arc axis by theta; straight runs hold the
    // geometric tangent and transported start-X constant to the miter.
    let fa = getMirrorEntry(fenceStart + bestSeg);
    let fb = getMirrorEntry(fenceStart + ((bestSeg + 1) % n));
    let t = bestT;
    var z = fa.axisZ.xyz;
    var x = fa.axisX.xyz;
    if (bestArc) {
        let ta = fa.axisZ.xyz;
        let tb = fb.axisZ.xyz;
        let axm = cross(ta, tb);
        let axis = axm / max(length(axm), 1e-12);
        let theta = t * acos(clamp(dot(ta, tb), -1.0, 1.0));
        let sn = sin(theta);
        let cs = cos(theta);
        z = ta * cs + cross(axis, ta) * sn + axis * dot(axis, ta) * (1.0 - cs);
        let xe = fa.axisX.xyz;
        x = xe * cs + cross(axis, xe) * sn + axis * dot(axis, xe) * (1.0 - cs);
    } else {
        let delta = fb.origin.xyz - fa.origin.xyz;
        if (dot(delta, delta) > 1e-12) {
            z = delta / length(delta);
        }
        var xp = fa.axisX.xyz - z * dot(fa.axisX.xyz, z);
        if (dot(xp, xp) <= 1e-12) {
            var pick = vec3<f32>(0.0, 0.0, 1.0);
            if (abs(z.z) >= 0.9) {
                pick = vec3<f32>(1.0, 0.0, 0.0);
            }
            xp = pick - z * dot(pick, z);
        }
        x = xp / max(length(xp), 1e-9);
    }
    let y = cross(z, x);

    // Section coordinates around the projection; axial excess only past
    // an OPEN path's UNROUNDED ends (rounded ends extend the body — the
    // cap op cuts them), signed so the start maps behind the home slice.
    let q = p - bestC;
    let u = dot(q, x);
    let v = dot(q, y);
    var w = 0.0;
    if (!cyclic) {
        let e0 = getMirrorEntry(fenceStart);
        let e1 = getMirrorEntry(fenceStart + n - 1);
        if (bestSeg == 0 && bestT <= 0.0 && e0.origin.w <= 1e-9) {
            w = min(dot(p - e0.origin.xyz, e0.axisZ.xyz), 0.0);
        } else if (bestSeg == nseg - 1 && bestT >= 1.0 && e1.origin.w <= 1e-9) {
            w = max(dot(p - e1.origin.xyz, e1.axisZ.xyz), 0.0);
        }
    }

    return home.origin.xyz
        + home.axisX.xyz * u
        + home.axisY.xyz * v
        + home.axisZ.xyz * w;
}

// Elongate (extrude) along an axis: clamp the axis coordinate to a window
// ([0, len] one-sided when mode == 0, [-len, len] symmetric when mode == 1)
// and subtract the clamp — the shape is cut at the anchor plane and a
// straight section is inserted. axis: 0=X, 1=Y, 2=Z. Byte-mirror of
// evaluator.rs op_elongate.
//
// taper (<= 0 means 1 — the zero-default slot value is identity) scales
// the cross-section along the window: perpendicular coordinates divide by
// s(t) = 1 + (taper - 1)*t. taper == 1 is bit-identical to the untapered
// map and 1-Lipschitz (deformW passes w through); taper != 1 gets a
// twist-style deformW shrink.
fn opElongate(p: vec3<f32>, len: f32, axis: i32, mode: i32, taper: f32) -> vec3<f32> {
    let l = max(len, 0.0);
    // Window per mode: 0 = [0, l], 1 = [-l, l], 2 = [-l, 0] (the loft's
    // target-side collapse). Byte-mirror of evaluator.rs op_elongate.
    var lo = 0.0;
    var hi = l;
    if (mode == 1) {
        lo = -l;
    } else if (mode == 2) {
        lo = -l;
        hi = 0.0;
    }
    let k = select(taper, 1.0, taper <= 0.0);
    var c = p.z;
    if (axis == 0) {
        c = p.x;
    } else if (axis == 1) {
        c = p.y;
    }
    let u = clamp(c, lo, hi);
    let denom = hi - lo;
    let t = select(0.0, (u - lo) / max(denom, 1e-20), denom > 0.0);
    let s = 1.0 + (k - 1.0) * t;
    let inv = 1.0 / max(s, 1e-4);
    if (axis == 0) {
        return vec3<f32>(p.x - u, p.y * inv, p.z * inv);
    } else if (axis == 1) {
        return vec3<f32>(p.x * inv, p.y - u, p.z * inv);
    }
    return vec3<f32>(p.x * inv, p.y * inv, p.z - u);
}

