// SDF boolean operations (union, subtract, intersect, smooth/sharp/cubic/tight/chamfer variants)
// and solidify/emboss/twist/bend deformations.
//
// Function bodies follow the canonical SDF formulas from Inigo Quilez +
// Media Molecule's Dreams SIGGRAPH 2015 deck. Boolean op IDs come from
// the schema crate (`BOOL_OP_*` constants emitted into the preamble)
// so the wire format matches the CPU evaluator + Python addon
// byte-for-byte.

// --- Hard booleans -----------------------------------------------------------

fn opUnion(d1: f32, d2: f32) -> f32 {
    return min(d1, d2);
}

fn opSubtract(d1: f32, d2: f32) -> f32 {
    return max(d1, -d2);
}

fn opIntersect(d1: f32, d2: f32) -> f32 {
    return max(d1, d2);
}

// --- Smooth booleans (L2 — quadratic polynomial fillet) ---------------------

fn opSmoothUnion(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    return min(d1, d2) - h * h * k * 0.25;
}

// [array-axis:begin] — the array neighbour merge (OP_ARRAY only)
// Symmetric N-way smooth union over the first `n` entries of `vals`: the
// quadratic-regularised minimum, min over weights w on the simplex of
// w·v + (k/2)|w|² − k/2. Its weights are the projection of −v/k onto the
// simplex, w_i = max(tau − v_i, 0) / k with tau set so they sum to one.
//
// For two values it IS opSmoothUnion. For more it stays symmetric (the fold
// may relabel centre and neighbour at a bisector without a jump), C1 (the
// gradient is the weight vector — the `min − k/4·(Σh² − 1)` form this
// replaced creased wherever two values tied while a third was within k), a
// convex combination (1-Lipschitz in, 1-Lipschitz out) and bounded: N equal
// values drop k/2·(1 − 1/N), where the old form dropped k/4 for each.
//
// tau by Michelot's iteration, measured from the minimum: every value under
// the threshold is active, the threshold is (k + Σ active) / count, repeat
// until the count holds. Byte-mirror of booleans.rs op_smooth_union_n.
fn opSmoothUnionN(vals: array<f32, 7>, n: u32, k: f32) -> f32 {
    var v = vals; // local var copy: dynamic indexing needs a memory view
    var m = v[0];
    for (var i = 1u; i < n; i = i + 1u) {
        m = min(m, v[i]);
    }
    if (k < 0.0001 || n < 2u) { return m; }
    var thr = k;
    var countPrev = 0u;
    for (var r = 0u; r < n; r = r + 1u) {
        var sum = 0.0;
        var count = 0u;
        for (var i = 0u; i < n; i = i + 1u) {
            let u = v[i] - m;
            if (u < thr) {
                sum = sum + u;
                count = count + 1u;
            }
        }
        if (count == countPrev) { break; }
        countPrev = count;
        thr = (k + sum) / f32(count);
    }
    // The minimum alone: return it exactly.
    if (countPrev <= 1u) { return m; }
    var sq = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let w = max(thr - (v[i] - m), 0.0);
        sq = sq + w * w;
    }
    return m + (thr - 0.5 * k - sq / (2.0 * k));
}
// [array-axis:end] — the array neighbour merge

fn opSmoothSubtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    let h = max(k - abs(d1 + d2), 0.0) / k;
    return max(d1, -d2) + h * h * k * 0.25;
}

fn opSmoothIntersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    return max(d1, d2) + h * h * k * 0.25;
}

// --- Chamfer booleans (L1 — flat 45° bevel) ---------------------------------
// The `0.5` factor (vs. the geometrically correct INV_SQRT2 = 0.707...)
// trades a slightly different chamfer geometry for more stable gradients.

fn opChamferUnion(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    return min(min(d1, d2), (d1 + d2 - k) * 0.5);
}

fn opChamferSubtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    return max(max(d1, -d2), (d1 - d2 + k) * 0.5);
}

fn opChamferIntersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    return max(max(d1, d2), (d1 + d2 + k) * 0.5);
}

// --- smin/smax helpers used by smoothed chamfer + emboss --------------------
//
// These and the opSharp* trio below are MIX-FORM blends. Outside the band
// they must return an operand EXACTLY: the tape substitutes 1e10 for prims
// pruned by the per-tile/per-brick masks (texture_helpers.wgsl OP_EVAL_PRIM),
// and how a driver lowers mix() is not ours to pick — the lerp form
// x + t*(y-x) at t = 1 computes 1e10 + (d - 1e10), which cancels to 0 in f32
// and reads as a surface across every masked tile (floating bbox-face
// artifacts; llvmpipe's two-product FMix hid this from the headless gates).
// The band early-outs return what the exact mix returns at the clamp, so
// llvmpipe output is byte-identical — the sentinel just never reaches mix().

fn smax_bool(a: f32, b: f32, s: f32) -> f32 {
    if (s < 0.0001) { return max(a, b); }
    if (b - a >= s) { return b; }
    if (a - b >= s) { return a; }
    let h = clamp(0.5 + 0.5 * (b - a) / s, 0.0, 1.0);
    return mix(a, b, h) + s * h * (1.0 - h);
}

fn smin_bool(a: f32, b: f32, s: f32) -> f32 {
    if (s < 0.0001) { return min(a, b); }
    if (b - a >= s) { return a; }
    if (a - b >= s) { return b; }
    let h = clamp(0.5 + 0.5 * (b - a) / s, 0.0, 1.0);
    return mix(b, a, h) - s * h * (1.0 - h);
}

// --- Sharp booleans (L4-like supercircle blend) -----------------------------
// Same polynomial smin as smooth, but h remapped through smoothstep
// (h' = 3h² - 2h³) for tighter knees at the same peak displacement.

fn opSharpUnion(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    if (d2 - d1 >= k) { return d1; }
    if (d1 - d2 >= k) { return d2; }
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    return mix(d2, d1, hp) - k * hp * (1.0 - hp);
}

fn opSharpSubtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    if (d1 + d2 >= k) { return d1; }
    if (-(d1 + d2) >= k) { return -d2; }
    let h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    return mix(d1, -d2, hp) + k * hp * (1.0 - hp);
}

fn opSharpIntersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    if (d2 - d1 >= k) { return d2; }
    if (d1 - d2 >= k) { return d1; }
    let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
    let hp = h * h * (3.0 - 2.0 * h);
    return mix(d2, d1, hp) + k * hp * (1.0 - hp);
}

// --- Cubic (C2 continuous — smoother normals in the blend region) -----------

fn opCubicUnion(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    return min(d1, d2) - h * h * h * k / 6.0;
}

fn opCubicSubtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    let h = max(k - abs(d1 + d2), 0.0) / k;
    return max(d1, -d2) + h * h * h * k / 6.0;
}

fn opCubicIntersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    return max(d1, d2) + h * h * h * k / 6.0;
}

// --- Tight (degree-8 — matches L8 norm used by primitive rounding) ----------

fn opTightUnion(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    return min(d1, d2) - h8 * k * 0.0625;
}

fn opTightSubtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    let h = max(k - abs(d1 + d2), 0.0) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    return max(d1, -d2) + h8 * k * 0.0625;
}

fn opTightIntersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    let h = max(k - abs(d1 - d2), 0.0) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    return max(d1, d2) + h8 * k * 0.0625;
}

// --- Smoothed chamfer (rounds the sharp edges of an L1 chamfer) -------------

fn opSmoothChamferUnion(d1: f32, d2: f32, k: f32, smoothR: f32) -> f32 {
    if (k < 0.0001) { return min(d1, d2); }
    let chamfer = (d1 + d2 - k) * 0.5;
    let base = min(d1, d2);
    return smin_bool(base, chamfer, smoothR);
}

fn opSmoothChamferSubtract(d1: f32, d2: f32, k: f32, smoothR: f32) -> f32 {
    if (k < 0.0001) { return max(d1, -d2); }
    let chamfer = (d1 - d2 + k) * 0.5;
    let base = max(d1, -d2);
    return smax_bool(base, chamfer, smoothR);
}

fn opSmoothChamferIntersect(d1: f32, d2: f32, k: f32, smoothR: f32) -> f32 {
    if (k < 0.0001) { return max(d1, d2); }
    let chamfer = (d1 + d2 + k) * 0.5;
    let base = max(d1, d2);
    return smax_bool(base, chamfer, smoothR);
}

// --- Dispatch: profile-aware boolean ----------------------------------------
//
// `profile`: 0 = smooth (L2), 1 = chamfer (L1), 2 = sharp (L4-like),
//            3 = cubic, 4 = tight (L8). Caller passes the raw f32 (Python
// stores it as float because the UI lets the user blend between profiles).
//
// `smoothR`: extra rounding for chamfer edges only (profile 1).
fn applyBooleanWithProfile(d1: f32, d2: f32, op: i32, blend: f32, profile: f32, smoothR: f32) -> f32 {
    let opU = u32(op);
    // Hard ops — early return covers the common (non-smooth) case
    // without paying for the profile dispatch.
    if (opU == BOOL_OP_UNION) { return opUnion(d1, d2); }
    if (opU == BOOL_OP_SUBTRACT) { return opSubtract(d1, d2); }
    if (opU == BOOL_OP_INTERSECT) { return opIntersect(d1, d2); }

    // Smooth band — opIdx ∈ {0,1,2} for {union, subtract, intersect}.
    // The constants are guaranteed contiguous by the discriminant
    // golden test in armesher-schema, so shift-down works.
    let opIdx = i32(opU) - i32(BOOL_OP_SMOOTH_UNION);

    // [edge-profile-axis:begin]
    if (isEdgeProfile(profile)) {
        // One site for the three ops: union is min(d1, d2), subtract
        // -min(-d1, d2), intersect -min(-d1, -d2). The driver inlines the
        // profile at every site, and this function has many callers.
        let isUnion = opIdx == 0;
        let x = select(-d1, d1, isUnion);
        let y = select(-d2, d2, isUnion || opIdx == 1);
        let r = edgeProfileMin(x, y, blend, profile, smoothR);
        return select(-r, r, isUnion);
    }
    // [edge-profile-axis:end]

    let iProfile = i32(profile + 0.5);
    if (iProfile == 4) {
        if (opIdx == 0) { return opTightUnion(d1, d2, blend); }
        if (opIdx == 1) { return opTightSubtract(d1, d2, blend); }
        return opTightIntersect(d1, d2, blend);
    }
    if (iProfile == 3) {
        if (opIdx == 0) { return opCubicUnion(d1, d2, blend); }
        if (opIdx == 1) { return opCubicSubtract(d1, d2, blend); }
        return opCubicIntersect(d1, d2, blend);
    }
    if (iProfile == 2) {
        if (opIdx == 0) { return opSharpUnion(d1, d2, blend); }
        if (opIdx == 1) { return opSharpSubtract(d1, d2, blend); }
        return opSharpIntersect(d1, d2, blend);
    }
    if (iProfile == 1) {
        if (smoothR > 0.001) {
            if (opIdx == 0) { return opSmoothChamferUnion(d1, d2, blend, smoothR); }
            if (opIdx == 1) { return opSmoothChamferSubtract(d1, d2, blend, smoothR); }
            return opSmoothChamferIntersect(d1, d2, blend, smoothR);
        }
        if (opIdx == 0) { return opChamferUnion(d1, d2, blend); }
        if (opIdx == 1) { return opChamferSubtract(d1, d2, blend); }
        return opChamferIntersect(d1, d2, blend);
    }
    // default: SMOOTH (L2)
    if (opIdx == 0) { return opSmoothUnion(d1, d2, blend); }
    if (opIdx == 1) { return opSmoothSubtract(d1, d2, blend); }
    return opSmoothIntersect(d1, d2, blend);
}

// =============================================================================
// Solidify (Onion)
// =============================================================================

// Inward-only shell — outer surface at d=0, inner at d=-thickness. Keeps
// the bounding box unchanged (matches Blender's solidify with offset=-1).
fn opSolidify(d: f32, thickness: f32) -> f32 {
    return max(d, -(d + thickness));
}

// =============================================================================
// Emboss (positive strength) / Engrave (negative strength)
// =============================================================================
//
// Two independently profiled edges:
//   outer (where the feature meets the base): outerRadius/outerProfile/outerSmooth
//   inner (top of bump / floor of cut):       innerRadius/innerProfile/innerSmooth
//
// Both stages use smooth booleans on valid SDFs so the gradient stays
// ≤ 1 everywhere — sphere-tracing remains conservative.
fn opEmboss(
    dBase: f32, dTarget: f32, strength: f32,
    outerRadius: f32, outerProfile: i32, outerSmooth: f32,
    innerRadius: f32, innerProfile: i32, innerSmooth: f32
) -> f32 {
    let outerProfileF = f32(outerProfile);
    let innerProfileF = f32(innerProfile);

    // [edge-profile-axis:begin]
    // With edge profiles the two arms below share their two calls: every
    // call of the boolean is a profile site, and the sites multiply each
    // other's compile time (applyBooleanWithProfile). Same operands, same
    // operations, chosen by the sign.
    if (strength > 0.0 || strength < 0.0) {
        let raise = strength > 0.0;
        let dInner = applyBooleanWithProfile(
            select(dTarget, dBase - strength, raise),
            select(-(dBase + abs(strength)), dTarget, raise),
            i32(BOOL_OP_SMOOTH_INTERSECT),
            innerRadius, innerProfileF, innerSmooth);
        return applyBooleanWithProfile(
            dBase, dInner,
            select(i32(BOOL_OP_SMOOTH_SUBTRACT), i32(BOOL_OP_SMOOTH_UNION), raise),
            outerRadius, outerProfileF, outerSmooth);
    }
    // [edge-profile-axis:end]
    // [lean-edge-profile:begin]
    if (strength > 0.0) {
        // Emboss: union(base, raised). Inner corner = smooth_intersect(dBase - strength, dTarget).
        let dShape = applyBooleanWithProfile(
            dBase - strength, dTarget, i32(BOOL_OP_SMOOTH_INTERSECT),
            innerRadius, innerProfileF, innerSmooth);
        return applyBooleanWithProfile(
            dBase, dShape, i32(BOOL_OP_SMOOTH_UNION),
            outerRadius, outerProfileF, outerSmooth);
    } else if (strength < 0.0) {
        // Engrave: subtract depth-limited tool from base.
        let absS = abs(strength);
        let dTool = applyBooleanWithProfile(
            dTarget, -(dBase + absS), i32(BOOL_OP_SMOOTH_INTERSECT),
            innerRadius, innerProfileF, innerSmooth);
        return applyBooleanWithProfile(
            dBase, dTool, i32(BOOL_OP_SMOOTH_SUBTRACT),
            outerRadius, outerProfileF, outerSmooth);
    }
    // [lean-edge-profile:end]
    return dBase;
}

// [grad-walk:begin] — the SHADE walk's gradient channel (texture_helpers/vm.wgsl);
// only a RENDERED shade module carries it.
// =============================================================================
// Partial derivatives of applyBooleanWithProfile
// =============================================================================
//
// Every op and profile above is ONE min-type blend f(x, y) of the operands
// with their signs flipped: union = f(d1, d2), intersect = -f(-d1, -d2),
// subtract = -f(-d1, d2) (each profile's smooth/sharp/chamfer intersect and
// subtract is exactly that reflection of its union). f(x + c, y + c) =
// f(x, y) + c for all of them, so its two partials add up to 1 and one number,
// w = df/dx, carries both.
//
// `sminDual` returns (f, w). Its value follows the formulas above but not
// their exact rounding — the walk takes every distance it stores from
// applyBooleanWithProfile and uses this value only where a later partial
// needs an intermediate (the two emboss stages).
fn sminDual(x: f32, y: f32, k: f32, profile: f32, smoothR: f32) -> vec2<f32> {
    // [edge-profile-axis:begin]
    if (isEdgeProfile(profile)) { return edgeProfileMinDual(x, y, k, profile, smoothR); }
    // [edge-profile-axis:end]
    let xWins = x < y;
    let m = min(x, y);
    let wm = select(0.0, 1.0, xWins);
    if (k < 0.0001) {
        return vec2<f32>(m, wm);
    }
    let iProfile = i32(profile + 0.5);
    if (iProfile == 1) {
        // Chamfer: min(m, c), c the 45-degree plane; smoothed by smin_bool,
        // whose partial along its first argument is its blend factor h.
        let c = (x + y - k) * 0.5;
        if (smoothR > 0.001) {
            var u = 0.0;
            var f = c;
            if (c - m >= smoothR) {
                u = 1.0;
                f = m;
            } else if (m - c < smoothR) {
                u = clamp(0.5 + 0.5 * (c - m) / smoothR, 0.0, 1.0);
                f = mix(c, m, u) - smoothR * u * (1.0 - u);
            }
            return vec2<f32>(f, u * wm + (1.0 - u) * 0.5);
        }
        return select(vec2<f32>(m, wm), vec2<f32>(c, 0.5), c < m);
    }
    if (iProfile == 2) {
        // Sharp: the smoothstep-remapped polynomial smin.
        if (y - x >= k) { return vec2<f32>(x, 1.0); }
        if (x - y >= k) { return vec2<f32>(y, 0.0); }
        let h = clamp(0.5 + 0.5 * (y - x) / k, 0.0, 1.0);
        let hp = h * h * (3.0 - 2.0 * h);
        return vec2<f32>(mix(y, x, hp) - k * hp * (1.0 - hp),
            hp - 6.0 * h * (1.0 - h) * (hp - h));
    }
    // L2 / cubic / tight: min - k * P(h), h = max(k - |x - y|, 0) / k
    // (P = h^2/4, h^3/6, h^8/16): the smaller operand's partial is 1 - P'(h),
    // the larger one's P'(h).
    let h = max(k - abs(x - y), 0.0) / k;
    var drop = h * h * k * 0.25;
    var e = h * 0.5;
    if (iProfile == 4) {
        let h2 = h * h;
        let h4 = h2 * h2;
        drop = h4 * h4 * k * 0.0625;
        e = h4 * h2 * h * 0.5;
    } else if (iProfile == 3) {
        drop = h * h * h * k / 6.0;
        e = h * h * 0.5;
    }
    return vec2<f32>(m - drop, select(e, 1.0 - e, xWins));
}

// applyBooleanWithProfile's (value, d/d1, d/d2) — the op codes and profiles it
// takes, read the same way (hard codes ignore the blend; a smooth code past
// subtract is an intersect).
fn boolDual(d1: f32, d2: f32, op: i32, blend: f32, profile: f32, smoothR: f32) -> vec3<f32> {
    let opU = u32(op);
    var kind = 2;  // 0 union, 1 subtract, 2 intersect
    var k = blend;
    if (opU == BOOL_OP_UNION || opU == BOOL_OP_SUBTRACT || opU == BOOL_OP_INTERSECT) {
        k = 0.0;
        kind = select(select(2, 1, opU == BOOL_OP_SUBTRACT), 0, opU == BOOL_OP_UNION);
    } else {
        let opIdx = i32(opU) - i32(BOOL_OP_SMOOTH_UNION);
        kind = select(2, opIdx, opIdx == 0 || opIdx == 1);
    }
    let x = select(-d1, d1, kind == 0);
    let y = select(d2, -d2, kind == 2);
    let f = sminDual(x, y, k, profile, smoothR);
    let s = select(-1.0, 1.0, kind == 0);
    let sb = select(1.0, -1.0, kind == 1);
    return vec3<f32>(s * f.x, f.y, sb * (1.0 - f.y));
}
// [grad-walk:end]

