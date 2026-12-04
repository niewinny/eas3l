// Per-primitive mirror transformation (bisect mode with optional smooth blend).
//
// Each primitive's mirror slot lives in the flat `primMirrorsFlat` SSBO,
// fetched chain-relative via `getMirrorEntry(idx)`; the fused VM
// (`texture_helpers.wgsl::vmWalk`) calls `applyPrimMirror` inside the
// OP_MIRROR opcode.

// Smooth absolute value: `smax(x, -x, k)`. When `k` is below the
// epsilon threshold this is exactly `abs(x)`; when `k > 0` the crease
// at x=0 becomes a smooth fillet of radius `k`.
fn smoothAbs(x: f32, k: f32) -> f32 {
    if (k < 0.0001) {
        return abs(x);
    }
    let h = clamp(0.5 - x / k, 0.0, 1.0);
    return mix(x, -x, h) + k * h * (1.0 - h);
}

// Apply per-primitive mirror bisect to position `p`. Uses the
// primitive's world-space origin + normalised basis stored in the
// `primMirrors` SSBO (sourced from `matrix_world` on the Blender side).
// `blendRadius > 0` produces a smooth fillet at the mirror plane
// instead of a hard crease — important for matcap shading continuity.
fn applyPrimMirror(primIdx: i32, p: vec3<f32>) -> vec3<f32> {
    let m = getMirrorEntry(primIdx);

    // No mirror — early exit so the OP_MIRROR opcode degrades to a
    // single SSBO read on chains without mirror modifiers.
    if (m.flags == 0) {
        return p;
    }

    // The SSBO stores vec4s (not vec3s) to dodge an SPIRV-Cross / Metal
    // vec3 alignment bug; recover the xyz here.
    let orig = m.origin.xyz;
    let aX = m.axisX.xyz;
    let aY = m.axisY.xyz;
    let aZ = m.axisZ.xyz;

    let rel = p - orig;
    var localP = vec3<f32>(dot(rel, aX), dot(rel, aY), dot(rel, aZ));

    let k = m.blendRadius;

    // Per-axis bisect: smoothAbs folds to the positive side; the flip
    // bits invert if the user wants the OTHER half to dominate.
    if ((m.flags & 1) != 0) {
        localP.x = smoothAbs(localP.x, k);
        if ((m.flipFlags & 1) != 0) {
            localP.x = -localP.x;
        }
    }
    if ((m.flags & 2) != 0) {
        localP.y = smoothAbs(localP.y, k);
        if ((m.flipFlags & 2) != 0) {
            localP.y = -localP.y;
        }
    }
    if ((m.flags & 4) != 0) {
        localP.z = smoothAbs(localP.z, k);
        if ((m.flipFlags & 4) != 0) {
            localP.z = -localP.z;
        }
    }

    return orig + aX * localP.x + aY * localP.y + aZ * localP.z;
}

// === Shared domain-fold helpers (OP_ARRAY / OP_TWIST / OP_BEND) ===========
//
// Single source for the point folds that BOTH chain walkers — the SDF VM
// (`texture_helpers.wgsl::evalInstructions`) and the colour walker
// (`material_blend.wgsl::evalChainColor`) — must apply IDENTICALLY: any
// divergence makes the colour walker pick a different folded point than
// the geometry and the surface shows colour from a primitive that doesn't
// own it (the array-blend-tear class of bug — the fix history shows these
// arms previously had to be patched in lockstep across both files).
// Byte-mirror of the CPU evaluator's OP_ARRAY (`domain_ops/array.rs`) /
// OP_TWIST / OP_BEND.

// [array-axis:begin] — the array fold (OP_ARRAY only)
// A copy of the content sits at every cell: `origin + j·offset` on a LINE
// array, the ring point at angle `j·2π/count` on a CIRCLE array. The fold
// maps the query point into the SOURCE copy's frame once per cell, so
// "evaluate copy j at p" is "evaluate the prim at pts[j]".
//
// Which copies matter at p depends on how far the content reaches from its
// cell, and there is one fold for each answer:
//
// * `applyArrayFold` — in its cell (no reach on the instruction, the
//   default): the content of a copy stays inside its own cell, half a
//   spacing either side of it on a line, half a sector either side on a
//   circle. Then the copy of any content point nearest to p is the one in
//   p's cell or in the neighbour p leans to, so those two are the whole hard
//   union. A blend adds ±w cells, w grown from the blend over the cell
//   spacing. All of them are evaluated. This is the path every array took
//   before copies were allowed to leave their cells, and it carries none of
//   the reach path's work: no bounds, no list beyond the window.
// * `applyArrayFoldReach` — reach known (stamped on the instruction's spare
//   lanes by scene::array_reach when the content does NOT stay in its
//   cell): the content lies inside a ball about the slot origin and inside
//   a slab across each of the slot's own directions, and its field is at
//   least `fidelity` times the distance to either, so `arrayCopyLowerBound`
//   bounds a copy's value before it is evaluated. The fold lists the six
//   nearest other copies with their bounds, nearest first; OP_EVAL_PRIM
//   evaluates only those whose bound is under min + blend.
//
// A tape the builder could not measure (hand-built, or with a point fold
// between the array and its prim) carries no reach and takes the first.
//
// Byte-mirror of sdf::evaluator::domain_ops::array (one function there; the
// two folds are its `known` arms).

// Array fold result: the point in the nearest copy's frame plus up to 6
// other copies for the symmetric merge at the next OP_EVAL_PRIM.
struct ArrayFold {
    folded: vec3<f32>,
    count: u32,
    pts: array<vec3<f32>, 6>,
}

// The same, with a lower bound on each listed copy's value.
struct ArrayReachFold {
    folded: vec3<f32>,
    count: u32,
    pts: array<vec3<f32>, 6>,
    lb: array<f32, 6>,
}

// A copy's value at q (the query point in the source copy's frame) is never
// below this: `fidelity` times the distance to the ball and to each slab
// outside them; inside all of them, no field is deeper than the shortest
// way out. `reach` = (ball radius, slab half width across e1, across e2,
// fidelity); e1 / e2 are the slot's slab directions (unit), a half width of
// 0 means no slab.
fn arrayCopyLowerBound(q: vec3<f32>, origin: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, reach: vec4<f32>) -> f32 {
    let rel = q - origin;
    var d = length(rel) - reach.x;
    if (reach.y > 0.0) { d = max(d, abs(dot(rel, e1)) - reach.y); }
    if (reach.z > 0.0) { d = max(d, abs(dot(rel, e2)) - reach.z); }
    return select(d, d * reach.w, d > 0.0);
}

// The query point in LINE cell `nIdx`. Mirrored repetition flips odd cells
// along the offset direction so the SDF is continuous at every cell
// boundary; tLocal is clamped to [-0.5, 0.5] so boundary cells (first/last)
// don't create phantom geometry outside the array range.
fn arrayLineCell(p2: vec3<f32>, offset: vec3<f32>, t: f32, nIdx: f32, isMirrored: bool) -> vec3<f32> {
    var pt = p2 - nIdx * offset;
    if (isMirrored && (nIdx - floor(nIdx / 2.0) * 2.0) > 0.5) {
        let tLocal = clamp(t - nIdx, -0.5, 0.5);
        pt = pt - 2.0 * tLocal * offset;
    }
    return pt;
}

// Fold `p2` to the nearest instance of an array whose copies stay in their
// cells (CIRCLE or LINE mode from the slot entry) and collect the window:
// the neighbour the point leans to, or ±w cells for a blend (`smoothK`, the
// inter-instance blend radius `ins.blend`).
fn applyArrayFold(slotIdx: i32, smoothK: f32, p2: vec3<f32>) -> ArrayFold {
    var r: ArrayFold;
    r.folded = p2;
    r.count = 0u;

    let ae = getMirrorEntry(slotIdx);
    let origin = ae.origin.xyz;
    let count = ae.flags;
    let smoothOn = smoothK > 0.0001;

    if (ae.flipFlags == 1 && count > 1) {
        // CIRCLE array: fold point to nearest sector in rotation plane.
        let rotAxis = ae.axisX.xyz;   // rotation axis (object local Z)
        let u       = ae.axisY.xyz;   // zero-angle direction (local X)
        let v       = ae.axisZ.xyz;   // bitangent (local Y)
        let radius = ae.blendRadius;

        let rel = p2 - origin;
        let h  = dot(rel, rotAxis);   // axial height
        let pu = dot(rel, u);          // in-plane u component
        let pv = dot(rel, v);          // in-plane v component

        var angle = atan2(pv, pu);
        // Wrap to [0, 2*PI)
        let TWO_PI = 6.28318530718;
        if (angle < 0.0) { angle = angle + TWO_PI; }

        let sa = TWO_PI / f32(count);  // sector angle
        var idx = floor(angle / sa + 0.5);
        idx = idx - floor(idx / f32(count)) * f32(count);       // wrap around (mod)

        // The point in the frame of the sector whose angle has cosine c and
        // sine s: rotate back in the (u,v) plane, then step in by the ring
        // radius.
        let nearAngle = idx * sa;
        let cosNear = cos(nearAngle);
        let sinNear = sin(nearAngle);
        r.folded = origin + (pu * cosNear + pv * sinNear - radius) * u
            + (-pu * sinNear + pv * cosNear) * v + h * rotAxis;

        // The side the point leans to comes first, so the list runs from the
        // nearest sector outwards. Sector angles come by the angle-sum rule
        // from one sine / cosine of the sector step.
        let frac = angle / sa - floor(angle / sa);
        let lean = select(-1.0, 1.0, frac < 0.5);
        let cosStep = cos(sa);
        let sinStep = sin(sa);

        if (smoothOn) {
            // ±w sectors, w from the blend over the chord between
            // neighbouring copies (all of it when the ring has no radius),
            // interleaved with the lean first. The first `count − 1` entries
            // of +1, −1, +2, −2, … are distinct sectors (a clash needs two
            // steps that add up to `count`).
            let chord = 2.0 * abs(radius) * sin(3.14159265359 / f32(count));
            var w: i32 = 3;
            if (chord > 1e-9) {
                w = clamp(i32(ceil(smoothK / chord + 0.5)), 1, 3);
            }
            let take = min(min(2 * w, count - 1), 6);
            var cWith = cosNear;
            var sWith = sinNear;
            var cAgainst = cosNear;
            var sAgainst = sinNear;
            for (var s: i32 = 0; s < take; s = s + 1) {
                var nc: f32;
                var ns: f32;
                if ((s % 2) == 0) {
                    nc = cWith * cosStep - sWith * (lean * sinStep);
                    ns = sWith * cosStep + cWith * (lean * sinStep);
                    cWith = nc;
                    sWith = ns;
                } else {
                    nc = cAgainst * cosStep - sAgainst * (-lean * sinStep);
                    ns = sAgainst * cosStep + cAgainst * (-lean * sinStep);
                    cAgainst = nc;
                    sAgainst = ns;
                }
                r.pts[r.count] = origin + (pu * nc + pv * ns - radius) * u
                    + (-pu * ns + pv * nc) * v + h * rotAxis;
                r.count = r.count + 1u;
            }
        } else {
            // Hard union: the one neighbour the point leans to.
            let nc = cosNear * cosStep - sinNear * (lean * sinStep);
            let ns = sinNear * cosStep + cosNear * (lean * sinStep);
            r.pts[0] = origin + (pu * nc + pv * ns - radius) * u
                + (-pu * ns + pv * nc) * v + h * rotAxis;
            r.count = 1u;
        }
    }
    else {
        // LINE array
        let offset = ae.axisX.xyz;
        let len2 = dot(offset, offset);
        let isMirrored = (ae.flipFlags == 2);
        if (len2 > 1e-8 && count > 1) {
            let t = dot(p2 - origin, offset) / len2;
            let last = f32(count - 1);
            let nearest = clamp(floor(t + 0.5), 0.0, last);
            r.folded = arrayLineCell(p2, offset, t, nearest, isMirrored);

            // The side the point leans to comes first; cells past either
            // end are stepped over.
            let lean = select(1.0, -1.0, fract(t + 0.5) < 0.5);
            if (smoothOn) {
                // ±w cells, w from the blend over the cell spacing —
                // crucially a SYMMETRIC set across cell boundaries near the
                // array ends.
                let tries = 2 * clamp(i32(ceil(smoothK / sqrt(len2) + 0.5)), 1, 3);
                for (var s: i32 = 0; s < tries; s = s + 1) {
                    let joff = f32(s / 2 + 1);
                    let nIdx = nearest + select(-lean, lean, (s % 2) == 0) * joff;
                    if (nIdx < 0.0 || nIdx > last) { continue; }
                    r.pts[r.count] = arrayLineCell(p2, offset, t, nIdx, isMirrored);
                    r.count = r.count + 1u;
                }
            } else {
                // Hard union: the one neighbour the point leans to.
                let nIdx = nearest + lean;
                if (nIdx >= 0.0 && nIdx <= last) {
                    r.pts[0] = arrayLineCell(p2, offset, t, nIdx, isMirrored);
                    r.count = 1u;
                }
            }
        }
    }
    return r;
}

// Fold `p2` to the nearest instance of an array whose copies leave their
// cells and list the six nearest other copies, nearest first, each with its
// lower bound. `reach` is the instruction's (aux1, profile, smoothR, aux2):
// ball, the two slabs, fidelity.
fn applyArrayFoldReach(slotIdx: i32, reach: vec4<f32>, p2: vec3<f32>) -> ArrayReachFold {
    var r: ArrayReachFold;
    r.folded = p2;
    r.count = 0u;

    let ae = getMirrorEntry(slotIdx);
    let origin = ae.origin.xyz;
    let count = ae.flags;

    if (ae.flipFlags == 1 && count > 1) {
        // CIRCLE array: fold point to nearest sector in rotation plane.
        let rotAxis = ae.axisX.xyz;   // rotation axis (object local Z)
        let u       = ae.axisY.xyz;   // zero-angle direction (local X)
        let v       = ae.axisZ.xyz;   // bitangent (local Y)
        let radius = ae.blendRadius;

        let rel = p2 - origin;
        let h  = dot(rel, rotAxis);   // axial height
        let pu = dot(rel, u);          // in-plane u component
        let pv = dot(rel, v);          // in-plane v component

        var angle = atan2(pv, pu);
        // Wrap to [0, 2*PI)
        let TWO_PI = 6.28318530718;
        if (angle < 0.0) { angle = angle + TWO_PI; }

        let sa = TWO_PI / f32(count);  // sector angle
        var idx = floor(angle / sa + 0.5);
        idx = idx - floor(idx / f32(count)) * f32(count);       // wrap around (mod)

        // The point in the frame of the sector whose angle has cosine c and
        // sine s: rotate back in the (u,v) plane, then step in by the ring
        // radius.
        let nearAngle = idx * sa;
        let cosNear = cos(nearAngle);
        let sinNear = sin(nearAngle);
        r.folded = origin + (pu * cosNear + pv * sinNear - radius) * u
            + (-pu * sinNear + pv * cosNear) * v + h * rotAxis;

        // The side the point leans to comes first, so the list runs from the
        // nearest sector outwards. Sector angles come by the angle-sum rule
        // from one sine / cosine of the sector step.
        let frac = angle / sa - floor(angle / sa);
        let lean = select(-1.0, 1.0, frac < 0.5);
        let cosStep = cos(sa);
        let sinStep = sin(sa);

        // [0] runs with the lean, [1] against it. The first `count − 1`
        // entries of +1, −1, +2, −2, … are distinct sectors (a clash needs
        // two steps that add up to `count`).
        let take = min(count - 1, 6);
        var runC = array<f32, 2>(cosNear, cosNear);
        var runS = array<f32, 2>(sinNear, sinNear);
        for (var s: i32 = 0; s < take; s = s + 1) {
            let side = s % 2;
            let dir = select(-lean, lean, side == 0);
            let c = runC[side];
            let sn = runS[side];
            let nc = c * cosStep - sn * (dir * sinStep);
            let ns = sn * cosStep + c * (dir * sinStep);
            runC[side] = nc;
            runS[side] = ns;
            let pt = origin + (pu * nc + pv * ns - radius) * u
                + (-pu * ns + pv * nc) * v + h * rotAxis;
            r.lb[r.count] = arrayCopyLowerBound(pt, origin, u, v, reach);
            r.pts[r.count] = pt;
            r.count = r.count + 1u;
        }
    }
    else {
        // LINE array
        let offset = ae.axisX.xyz;
        let len2 = dot(offset, offset);
        let isMirrored = (ae.flipFlags == 2);
        if (len2 > 1e-8 && count > 1) {
            let t = dot(p2 - origin, offset) / len2;
            let last = f32(count - 1);
            let nearest = clamp(floor(t + 0.5), 0.0, last);
            let spacing = sqrt(len2);
            let along = offset / spacing;
            r.folded = arrayLineCell(p2, offset, t, nearest, isMirrored);

            // The side the point leans to comes first: +1, −1, +2, −2, … from
            // the nearest cell is then nearest-first. Cells past either end
            // are stepped over, and at an array end all six lie on one side.
            let lean = select(1.0, -1.0, fract(t + 0.5) < 0.5);
            for (var s: i32 = 0; s < 12; s = s + 1) {
                if (r.count == 6u) { break; }
                let joff = f32(s / 2 + 1);
                let nIdx = nearest + select(-lean, lean, (s % 2) == 0) * joff;
                if (nIdx < 0.0 || nIdx > last) { continue; }
                let pt = arrayLineCell(p2, offset, t, nIdx, isMirrored);
                r.lb[r.count] = arrayCopyLowerBound(pt, origin, along, vec3<f32>(0.0), vec4<f32>(reach.x, reach.y, 0.0, reach.w));
                r.pts[r.count] = pt;
                r.count = r.count + 1u;
            }
        }
    }
    return r;
}
// [array-stack:begin] — stacked arrays (`PrimAxes::array_stack`)
// The bound on a listed copy that no reach measured: it never clears.
const ARRAY_LB_ALWAYS: f32 = -1.0e30;

// The fold of the OP_ARRAY `ins` at `q` by whichever path its lanes pick —
// the reach fold when the builder stamped one, the per-cell fold otherwise —
// with a bound on every listed copy (ARRAY_LB_ALWAYS without a reach). The
// neighbour merge runs an array deferred to its prim through it once per
// outer copy (see the VM's OP_ARRAY arm).
fn applyArrayFoldOf(ins: InstructionEntry, q: vec3<f32>) -> ArrayReachFold {
    if (ins.aux1 > 0.0 && ins.aux2 > 0.0) {
        return applyArrayFoldReach(
            ins.idx,
            vec4<f32>(ins.aux1, ins.profile, ins.smoothR, ins.aux2),
            q,
        );
    }
    let f = applyArrayFold(ins.idx, ins.blend, q);
    var r: ArrayReachFold;
    r.folded = f.folded;
    r.count = f.count;
    r.pts = f.pts;
    for (var i = 0u; i < 6u; i = i + 1u) {
        r.lb[i] = ARRAY_LB_ALWAYS;
    }
    return r;
}
// [array-stack:end]
// [array-axis:end] — the array fold

// Twist/bend/revolve/elongate a point: world -> deform-local, op fold, -> world.
// Pass the slot entry in (callers reuse it for the neighbour loop so the
// 80 B SSBO entry is read once per instruction, not once per point).
fn deformPoint(opType: i32, de: PrimMirrorEntry, p: vec3<f32>) -> vec3<f32> {
    let origin = de.origin.xyz;
    let axX = de.axisX.xyz;
    let axY = de.axisY.xyz;
    let axZ = de.axisZ.xyz;
    let rel = p - origin;
    var loc = vec3<f32>(dot(rel, axX), dot(rel, axY), dot(rel, axZ));
    if (opType == i32(OP_TWIST)) {
        loc = opTwist(loc, de.blendRadius, de.flags);
    } else if (opType == i32(OP_REVOLVE)) {
        loc = opRevolve(loc, de.blendRadius, de.flags);
    } else if (opType == i32(OP_ELONGATE)) {
        loc = opElongate(loc, de.blendRadius, de.flags, de.flipFlags, de.origin.w);
    } else {
        // BEND: flipFlags bit 0 = limits on — lower in the spare origin.w,
        // upper's f32 bits in the spare _pad5.
        loc = opBend(
            loc,
            de.blendRadius,
            de.flags,
            (de.flipFlags & 1) != 0,
            de.origin.w,
            bitcast<f32>(de._pad5),
        );
    }
    return origin + loc.x * axX + loc.y * axY + loc.z * axZ;
}

// Accumulated Lipschitz inverse for a twist/bend: read through either, a
// field changes faster than distance, by a ratio that grows with |k| times
// the distance from the deform axis; the ray marcher scales its steps by
// the inverse so it can't overshoot the deformed surface. `reach` is the
// content's largest distance from that axis, stamped on the op's aux1 by
// `easel_compile::deform_reach`. A twist then stretches by at most
// sqrt(1 + m^2/2 + m sqrt(1 + m^2/4)) and a bend by at most 1 + m, with
// m = |k| * reach (crates/easel/proofs/ChiselProofs/StepFactors.lean:
// twist_content_radius_step, bend_content_radius_step). With no reach (0:
// bounds not exact, a frame that is not orthonormal, a hand-built tape) the
// factor is the older 1 / (1 + |k|), safe only within about a unit of the
// axis. Byte-mirror of warps.rs deform_w.
// REVOLVE and untapered ELONGATE are exempt: the revolve fold (radial
// isometry + plane slice) and the elongate clamp subtraction are both
// 1-Lipschitz, so `w` passes through unchanged — their `blendRadius`
// holds a radial OFFSET / inserted LENGTH, not a gradient stretch. A
// TAPERED elongate (origin.w > 0, != 1) scales the cross-section along
// the window, so it takes a twist-style shrink: min(1, k) covers the
// shrinking-profile over-estimate, 1/(1+|k-1|) the axial blend coupling.
// A LIMITED bend keeps the bend's factor: its clamp only flattens the
// angle's axial slope outside the window (rigid there), never steepens it.
fn deformW(opType: i32, de: PrimMirrorEntry, reach: f32, prevW: f32) -> f32 {
    if (opType == i32(OP_REVOLVE) || opType == i32(OP_ELONGATE)) {
        var factor = 1.0;
        if (opType == i32(OP_ELONGATE) && de.blendRadius > 0.0 && de.origin.w > 0.0) {
            let k = de.origin.w;
            factor = min(1.0, k) / (1.0 + abs(k - 1.0));
        }
        return prevW * factor;
    }
    let k = abs(de.blendRadius);
    var lipschitzInv = 1.0 / (1.0 + k);
    if (reach > 0.0) {
        let m = k * reach;
        if (opType == i32(OP_TWIST)) {
            lipschitzInv = 1.0 / sqrt(1.0 + 0.5 * m * m + m * sqrt(1.0 + 0.25 * m * m));
        } else {
            lipschitzInv = 1.0 / (1.0 + m);
        }
    }
    return prevW * lipschitzInv;
}
