// SDF primitive distance functions

// Constants for chamfer plane normals
const INV_SQRT2: f32 = 0.70710678;  // 1/sqrt(2) - 2-face edge chamfer
const CHAMFER_CORNER: f32 = 0.54692159;  // 1/(2*sqrt(2)-1) - triangular corner chamfer

fn sdSphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

// Smooth minimum - blends two values taking the smaller, with smooth transition
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if (k < 0.0001) { return min(a, b); }
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Smooth maximum - blends two values taking the larger, with smooth transition
fn smax(a: f32, b: f32, k: f32) -> f32 {
    if (k < 0.0001) { return max(a, b); }
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(a, b, h) + k * h * (1.0 - h);
}

// 2D chamfer for orthogonal surfaces (90° angle, e.g., cylinder cap meets side)
// Uses boolean-style blend: max(max(e1, e2), (e1 + e2) * factor)
// For 90°: cosAngle=0, cosHalfAngle=sqrt(0.5), factor=0.5/sqrt(0.5)=INV_SQRT2
// dpos: exterior components (already max(q, 0))
// C: chamfer size (rounding), S: smooth radius for blending edges
fn sdRoundedChamfer2D(dpos: vec2<f32>, C: f32, S: f32) -> f32 {
    // Chamfer distance = (e1 + e2) * INV_SQRT2
    let chamferDist = (dpos.x + dpos.y) * INV_SQRT2;

    if (S < 0.001) {
        // Pure chamfer - hard max
        return max(max(dpos.x, dpos.y), chamferDist);
    }

    // When smooth >= half the chamfer size, transitions dominate so use pure round
    if (S >= C * 0.5) {
        return length(dpos);
    }

    // Smooth chamfer - blend edges with smax
    return smax(smax(dpos.x, dpos.y, S), chamferDist, S);
}

// [edge-profile-axis:begin]
// Translation-equivariant circular and terrace profiles. Non-negative partials
// sum to one, so combining conservative fields keeps sphere tracing safe.
fn isEdgeProfile(profile: f32) -> bool {
    return (profile >= 4.5 && profile < 13.5) || (profile >= 31.5 && profile < 63.5);
}

fn edgeSmin(a: f32, b: f32, s: f32) -> f32 {
    if (s < 0.0001) { return min(a, b); }
    if (b - a >= s) { return a; }
    if (a - b >= s) { return b; }
    return smin(a, b, s);
}

fn edgeSmax(a: f32, b: f32, s: f32) -> f32 {
    return -edgeSmin(-a, -b, s);
}

fn edgeInRoot(d: f32, power: i32) -> f32 {
    if (power == 2) {
        return (sqrt(max(2.0 - d * d, 0.0)) - d) * 0.5;
    }
    if (power == 4) {
        let d2 = d * d;
        return sqrt(max((sqrt(8.0 + 8.0 * d2 * d2) - 3.0 * d2) * 0.25, 0.0)) - d * 0.5;
    }
    var t = 1.0 - d;
    for (var i = 0; i < 5; i = i + 1) {
        let a = t + d;
        var tp = t * t;
        var ap = a * a;
        if (power == 8) {
            tp = tp * tp * tp * t;
            ap = ap * ap * ap * a;
        }
        t = t - (tp * t + ap * a - 1.0) / (f32(power) * (tp + ap));
    }
    return max(t, 0.0);
}

fn edgeInMin(x: f32, y: f32, k: f32, shape: i32, s: f32) -> f32 {
    let lo = min(x, y);
    let hi = max(x, y);
    let d = hi - lo;
    var raw = hi - k;
    if (shape == 13) {
        raw = (x + y - k) * 0.5;
    } else if (d < k) {
        var power = 8;
        if (shape == 9) { power = 2; }
        if (shape == 10) { power = 4; }
        if (shape == 11) { power = 3; }
        raw = lo - k * edgeInRoot(d / k, power);
    }
    return edgeSmin(lo, raw, s);
}

fn edgeStepTriangle(d: f32, h: f32, s: f32) -> f32 {
    var triangle = abs(d - floor(d / (2.0 * h)) * (2.0 * h) - h);
    if (s > 0.0) {
        if (triangle < s) {
            triangle = triangle * triangle / (2.0 * s) + s * 0.5;
        } else if (triangle > h - s) {
            let v = h - triangle;
            triangle = h - (v * v / (2.0 * s) + s * 0.5);
        }
    }
    return triangle;
}

fn edgeStepsMin(x: f32, y: f32, k: f32, shape: i32, smoothR: f32) -> f32 {
    let count = (shape - 32) / 2 + 1;
    let inward = ((shape - 32) & 1) != 0;
    let h = k / f32(2 * count + 1);
    var s = 0.0;
    if (inward) { s = clamp(smoothR, 0.0, h * 0.5); }
    let triangle = edgeStepTriangle(abs(x - y), h, s);
    var raw = (x + y - k + triangle) * 0.5;
    if (inward) { raw = (x + y - k - triangle) * 0.5; }
    return min(min(x, y), raw);
}

fn edgeProfileMin(x: f32, y: f32, k: f32, profile: f32, smoothR: f32) -> f32 {
    let lo = min(x, y);
    if (k < 0.0001) { return lo; }
    let hi = max(x, y);
    let s = clamp(smoothR, 0.0, k * 0.5);
    let shape = i32(profile + 0.5);
    if (shape >= 9 && shape <= 13) { return edgeInMin(x, y, k, shape, s); }
    if (shape >= 32 && shape <= 63) { return edgeStepsMin(x, y, k, shape, smoothR); }
    if (shape == 5) {
        let d = x - y;
        if (abs(d) >= k) { return lo; }
        let circular = min(lo, (x + y - 2.0 * k + sqrt(max(2.0 * k * k - d * d, 0.0))) * 0.5);
        let h = 1.0 - abs(d) / k;
        let soft = lo - k * h * h * h / 6.0;
        return mix(circular, soft, 2.0 * s / k);
    }
    if (shape == 6) {
        let d = x - y;
        var c = hi - k;
        if (abs(d) < k) {
            c = (x + y - sqrt(max(2.0 * k * k - d * d, 0.0))) * 0.5;
        }
        return edgeSmin(lo, c, s);
    }
    let smoothLo = edgeSmin(x, y, s);
    let smoothHi = edgeSmax(x, y, s);
    if (shape == 7) {
        return edgeSmin(smoothLo, edgeSmax(smoothHi - k, smoothLo - k * 0.5, s), s);
    }
    return edgeSmin(smoothLo, smoothHi - k, s);
}

fn edgeProfileMax(a: f32, b: f32, k: f32, profile: f32, smoothR: f32) -> f32 {
    return -edgeProfileMin(-a, -b, k, profile, smoothR);
}

// The pending profile. The driver inlines `edgeProfileMin` at every call
// site, and the sites multiply each other's compile time (the Robot's
// kernels took 52 s each with a site in every primitive, 2 s without the
// profiles). So a primitive does not evaluate its profile: it leaves the pairs
// here and returns, and `evalBasePrim` runs `edgeProfileResolve`, the one
// site, before it scales the distance. A primitive whose profile feeds a later
// stage names that stage in `edgePendThen`, and the resolve runs it with the
// same arithmetic the primitive had, in the same order.
var<private> edgePendN: i32;            // pairs to evaluate; 0 = nothing pending
var<private> edgePendA: vec3<f32>;      // pair i is (edgePendA[i], edgePendB[i])
var<private> edgePendB: vec3<f32>;
var<private> edgePendK: vec3<f32>;      // the pairs' (size, profile, smooth radius)
var<private> edgePendThen: i32;         // EDGE_THEN_* : what follows their maximum
var<private> edgePendScale: vec2<f32>;  // END: d = max((v * x) * y, floor)
var<private> edgePendFloor: f32;
var<private> edgePendCap: vec4<f32>;    // CAP, TRAP: (cap distance, cap size, profile, smooth)
var<private> edgePendSide: vec4<f32>;   // CAP: (side scale, out scale); TRAP: (interior, bevel, cap factor, lip)

const EDGE_THEN_END: i32 = 0;
const EDGE_THEN_CAP: i32 = 1;
const EDGE_THEN_TRAP: i32 = 2;
const EDGE_NO_FLOOR: f32 = -3.0e38;

// One pair whose profile is the primitive's distance but for two scales.
fn edgePendEnd(a: f32, b: f32, k: f32, profile: f32, smoothR: f32, scale: vec2<f32>) {
    edgePendN = 1;
    edgePendA = vec3<f32>(a, 0.0, 0.0);
    edgePendB = vec3<f32>(b, 0.0, 0.0);
    edgePendK = vec3<f32>(k, profile, smoothR);
    edgePendThen = EDGE_THEN_END;
    edgePendScale = scale;
    edgePendFloor = EDGE_NO_FLOOR;
}

// `n` pairs of one bevel, their maximum handed to the stage `then`.
fn edgePendPairs(n: i32, a: vec3<f32>, b: vec3<f32>, k: f32, profile: f32, smoothR: f32, stage: i32) {
    edgePendN = n;
    edgePendA = a;
    edgePendB = b;
    edgePendK = vec3<f32>(k, profile, smoothR);
    edgePendThen = stage;
    edgePendScale = vec2<f32>(1.0);
    edgePendFloor = EDGE_NO_FLOOR;
}

// The distance of the primitive that left a profile pending. Call it only
// with `edgePendN > 0`.
fn edgeProfileResolve() -> f32 {
    var d = 0.0;
    var v = EDGE_NO_FLOOR;
    var i = 0;
    // ONE loop, one pair a turn: a loop over the pairs inside a loop over
    // the stages is unrolled into a copy of the profile per pair.
    loop {
        if (edgePendN <= 0) { break; }
        v = max(v, edgeProfileMax(edgePendA[i], edgePendB[i], edgePendK.x, edgePendK.y, edgePendK.z));
        i = i + 1;
        if (i < edgePendN) { continue; }
        // The pairs' maximum is in: run the stage that asked for it.
        edgePendN = 0;
        i = 0;
        let pairsMax = v;
        v = EDGE_NO_FLOOR;
        if (edgePendThen == EDGE_THEN_END) {
            d = max((pairsMax * edgePendScale.x) * edgePendScale.y, edgePendFloor);
        }
        // [bevel-axis:begin]
        else {
            // The cap stage of a bevelled prism (CAP: Triangle, N-gon) or of
            // the Trapezoid (TRAP), on the profiled side.
            let cap = edgePendCap.y;
            var side = pairsMax * edgePendSide.x;
            var lip = edgePendSide.y;
            if (edgePendThen == EDGE_THEN_TRAP) {
                let ext2d = pairsMax - edgePendSide.x + edgePendSide.y;
                side = edgePendSide.x + ext2d - edgePendSide.y;
                lip = edgePendSide.w;
            }
            if (cap >= 0.0001 && isEdgeProfile(edgePendCap.z)) {
                edgePendEnd(side, edgePendCap.x, cap, edgePendCap.z, edgePendCap.w, vec2<f32>(lip, 1.0));
            } else if (edgePendThen == EDGE_THEN_TRAP) {
                let capPos = max(vec2<f32>(side + cap, edgePendCap.x + cap), vec2<f32>(0.0));
                let capInt = min(max(side + cap, edgePendCap.x + cap), 0.0);
                let capExt = lpNorm2D(capPos, edgePendCap.z, cap, edgePendCap.w, edgePendSide.z);
                d = (capInt + capExt - cap) * lip;
            } else {
                let ds = vec2<f32>(side + cap, edgePendCap.x + cap);
                d = (min(max(ds.x, ds.y), 0.0)
                    + capNorm2D(max(ds, vec2<f32>(0.0)), edgePendCap.z, cap, edgePendCap.w) - cap) * lip;
            }
        }
        // [bevel-axis:end]
    }
    return d;
}

// [grad-walk:begin]
// (value, partial on the first input). The partial on the second is 1-w.
fn edgeSminDual(a: f32, b: f32, s: f32) -> vec2<f32> {
    if (s < 0.0001) { return vec2<f32>(min(a, b), select(0.0, 1.0, a < b)); }
    if (b - a >= s) { return vec2<f32>(a, 1.0); }
    if (a - b >= s) { return vec2<f32>(b, 0.0); }
    let h = clamp(0.5 + 0.5 * (b - a) / s, 0.0, 1.0);
    return vec2<f32>(edgeSmin(a, b, s), h);
}

fn edgeProfileMinDual(x: f32, y: f32, k: f32, profile: f32, smoothR: f32) -> vec2<f32> {
    let lo = min(x, y);
    let hi = max(x, y);
    let wm = select(0.0, 1.0, x < y);
    if (k < 0.0001) { return vec2<f32>(lo, wm); }
    let s = clamp(smoothR, 0.0, k * 0.5);
    let shape = i32(profile + 0.5);
    let d = x - y;
    if (shape >= 9 && shape <= 13) {
        var raw = hi - k;
        var weight = 1.0 - wm;
        if (shape == 13) {
            raw = (x + y - k) * 0.5;
            weight = 0.5;
        } else if (abs(d) < k) {
            var power = 8;
            if (shape == 9) { power = 2; }
            if (shape == 10) { power = 4; }
            if (shape == 11) { power = 3; }
            let t = edgeInRoot(abs(d) / k, power);
            var a = t;
            var b = t;
            if (d > 0.0) { a = a + d / k; } else { b = b - d / k; }
            var ap = a;
            var bp = b;
            if (power == 3) { ap = a * a; bp = b * b; }
            if (power == 4) { ap = a * a * a; bp = b * b * b; }
            if (power == 8) {
                let a2 = a * a;
                let b2 = b * b;
                ap = a2 * a2 * a2 * a;
                bp = b2 * b2 * b2 * b;
            }
            raw = lo - k * t;
            weight = ap / (ap + bp);
        }
        let outer = edgeSminDual(lo, raw, s);
        return vec2<f32>(outer.x, outer.y * wm + (1.0 - outer.y) * weight);
    }
    if (shape >= 32 && shape <= 63) {
        let count = (shape - 32) / 2 + 1;
        let inward = ((shape - 32) & 1) != 0;
        let h = k / f32(2 * count + 1);
        var stepS = 0.0;
        if (inward) { stepS = clamp(smoothR, 0.0, h * 0.5); }
        let phase = abs(d) - floor(abs(d) / (2.0 * h)) * (2.0 * h) - h;
        let hard = abs(phase);
        var slope = select(-1.0, 1.0, phase >= 0.0);
        if (stepS > 0.0) {
            if (hard < stepS) { slope = slope * hard / stepS; }
            else if (hard > h - stepS) { slope = slope * (h - hard) / stepS; }
        }
        let triangle = edgeStepTriangle(abs(d), h, stepS);
        let direction = select(1.0, -1.0, inward);
        let raw = (x + y - k + direction * triangle) * 0.5;
        let weight = 0.5 + 0.5 * direction * slope * select(-1.0, 1.0, d >= 0.0);
        let outer = edgeSminDual(lo, raw, 0.0);
        return vec2<f32>(outer.x, outer.y * wm + (1.0 - outer.y) * weight);
    }
    if (shape == 5) {
        if (abs(d) >= k) { return vec2<f32>(lo, wm); }
        let root = sqrt(max(2.0 * k * k - d * d, 0.0));
        let wc = 0.5 - d / (2.0 * root);
        let h = 1.0 - abs(d) / k;
        let ws = select(h * h * 0.5, 1.0 - h * h * 0.5, x < y);
        return vec2<f32>(edgeProfileMin(x, y, k, profile, smoothR), mix(wc, ws, 2.0 * s / k));
    }
    var c = hi - k;
    var wc = 1.0 - wm;
    if (shape == 6 && abs(d) < k) {
        let root = sqrt(max(2.0 * k * k - d * d, 0.0));
        c = (x + y - root) * 0.5;
        wc = 0.5 + d / (2.0 * root);
    } else if (shape >= 7) {
        let low = edgeSminDual(x, y, s);
        let high = edgeSminDual(-x, -y, s);
        c = -high.x - k;
        wc = high.y;
        if (shape == 7) {
            let inner = edgeSminDual(-c, -(low.x - k * 0.5), s);
            c = -inner.x;
            wc = inner.y * wc + (1.0 - inner.y) * low.y;
        }
        let outer = edgeSminDual(low.x, c, s);
        return vec2<f32>(outer.x, outer.y * low.y + (1.0 - outer.y) * wc);
    }
    let outer = edgeSminDual(lo, c, s);
    return vec2<f32>(outer.x, outer.y * wm + (1.0 - outer.y) * wc);
}
// [grad-walk:end]
// [edge-profile-axis:end]

fn sdBox(p: vec3<f32>, b: vec3<f32>, rounding: f32, roundingType: f32, smoothRadius: f32) -> f32 {
    // roundingType: 0 = L2 (round), 1 = L1 (chamfer), 2 = L4 (sharp), 3 = L3 (cubic), 4 = L8 (circular)
    // smoothRadius: creates rounded transitions at chamfer edges

    // No rounding: standard box SDF (Lp norm irrelevant without rounding offset)
    if (rounding < 0.0001) {
        let q = abs(p) - b;
        let qpos = max(q, vec3<f32>(0.0));
        return min(max(q.x, max(q.y, q.z)), 0.0) + length(qpos);
    }

    // [edge-profile-axis:begin]
    if (isEdgeProfile(roundingType)) {
        // The pairs (x,y), (y,z), (z,x), their maximum the distance.
        let d = abs(p) - b;
        edgePendPairs(3, d, d.yzx, rounding, roundingType, smoothRadius, EDGE_THEN_END);
        return 0.0;
    }
    // [edge-profile-axis:end]
    let q = abs(p) - b + rounding;
    let interior = min(max(q.x, max(q.y, q.z)), 0.0);
    let qpos = max(q, vec3<f32>(0.0));

    // Sort components for exterior distance
    let a = min(min(qpos.x, qpos.y), qpos.z); // smallest
    let c = max(max(qpos.x, qpos.y), qpos.z); // largest
    let m = qpos.x + qpos.y + qpos.z - a - c; // middle

    if (roundingType > 3.5) {
        // Circular - L8 norm
        let x2 = qpos.x * qpos.x;
        let y2 = qpos.y * qpos.y;
        let z2 = qpos.z * qpos.z;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        let z4 = z2 * z2;
        return interior + sqrt(sqrt(sqrt(x4 * x4 + y4 * y4 + z4 * z4))) - rounding;
    }

    if (roundingType > 2.5) {
        // Cubic - L3 norm
        let x3 = qpos.x * qpos.x * qpos.x;
        let y3 = qpos.y * qpos.y * qpos.y;
        let z3 = qpos.z * qpos.z * qpos.z;
        return interior + pow(x3 + y3 + z3, 1.0 / 3.0) - rounding;
    }

    if (roundingType > 1.5) {
        // Sharp - L4 supercircle norm
        let x2 = qpos.x * qpos.x;
        let y2 = qpos.y * qpos.y;
        let z2 = qpos.z * qpos.z;
        return interior + sqrt(sqrt(x2 * x2 + y2 * y2 + z2 * z2)) - rounding;
    }

    if (roundingType < 0.5) {
        // Pure round - L2 norm
        return interior + length(qpos) - rounding;
    }

    // Chamfer mode - 26-face polytope: 6 faces + 12 edge bevels + 8 corner triangles.
    // Each edge gets a flat rectangular strip, corners get a triangle connecting 3 strips.
    //
    // 2-face edge: chamfer = (e1 + e2) * INV_SQRT2
    // 3-face corner: chamfer = (e1 + e2 + e3) * CHAMFER_CORNER

    let corner3 = (a + m + c) * CHAMFER_CORNER; // corner triangle plane

    if (smoothRadius < 0.001) {
        // Pure chamfer - hard max
        let edge2 = (c + m) * INV_SQRT2;
        return interior + max(c, max(edge2, corner3)) - rounding;
    }

    if (smoothRadius >= rounding * 0.5) {
        // Smooth dominates, use pure round
        return interior + length(qpos) - rounding;
    }

    // Smooth chamfer - blend individual edge planes for smooth triangle tips
    let exy = (qpos.x + qpos.y) * INV_SQRT2;
    let eyz = (qpos.y + qpos.z) * INV_SQRT2;
    let exz = (qpos.x + qpos.z) * INV_SQRT2;
    let edge2 = smax(exy, smax(eyz, exz, smoothRadius), smoothRadius);
    let exterior = smax(c, smax(edge2, corner3, smoothRadius), smoothRadius);

    return interior + exterior - rounding;
}

fn sdCylinder(p: vec3<f32>, r: f32, h: f32, rounding: f32, roundingType: f32, smoothRadius: f32) -> f32 {
    // roundingType: 0 = L2 (round), 1 = L1 (chamfer), 2 = L4 (sharp), 3 = L3 (cubic), 4 = L8 (circular)
    // smoothRadius: arc radius at chamfer transitions

    // No rounding: standard capped cylinder SDF (Lp norm irrelevant without rounding offset)
    if (rounding < 0.0001) {
        let d = abs(vec2<f32>(length(p.xy), p.z)) - vec2<f32>(r, h);
        let dpos = max(d, vec2<f32>(0.0));
        return min(max(d.x, d.y), 0.0) + length(dpos);
    }

    // [edge-profile-axis:begin]
    if (isEdgeProfile(roundingType)) {
        edgePendEnd(length(p.xy) - r, abs(p.z) - h, rounding, roundingType, smoothRadius, vec2<f32>(1.0));
        return 0.0;
    }
    // [edge-profile-axis:end]
    let d = abs(vec2<f32>(length(p.xy), p.z)) - vec2<f32>(r, h) + rounding;
    let interior = min(max(d.x, d.y), 0.0);
    let dpos = max(d, vec2<f32>(0.0));

    if (roundingType > 3.5) {
        // Circular - L8 norm (2D)
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return interior + sqrt(sqrt(sqrt(x4 * x4 + y4 * y4))) - rounding;
    }

    if (roundingType > 2.5) {
        // Cubic - L3 norm (2D)
        let x3 = dpos.x * dpos.x * dpos.x;
        let y3 = dpos.y * dpos.y * dpos.y;
        return interior + pow(x3 + y3, 1.0 / 3.0) - rounding;
    }

    if (roundingType > 1.5) {
        // Sharp - L4 supercircle norm (2D)
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        return interior + sqrt(sqrt(x2 * x2 + y2 * y2)) - rounding;
    }

    if (roundingType < 0.5) {
        // Pure round
        return interior + length(dpos) - rounding;
    }

    // Chamfer with optional smooth - use 2D rounded chamfer
    return interior + sdRoundedChamfer2D(dpos, rounding, smoothRadius) - rounding;
}

fn sdCappedCone(p: vec3<f32>, h: f32, r1: f32, r2: f32, rounding: f32, roundingType: f32, smoothRadius: f32) -> f32 {
    // Trapezoid-style approach: perpendicular distances to ORIGINAL cone faces.
    // Shrinks the frustum perpendicular to each face (not radially like IQ),
    // so the Lp surface stays inscribed within the original cone / bbox.

    let q = vec2<f32>(length(p.xy), p.z);

    // Guard against degenerate zero-height cone
    if (h < 0.001) {
        let rd = length(p.xy) - max(r1, r2);
        return max(rd, abs(p.z) - 0.001);
    }

    // No rounding: standard IQ capped cone SDF
    if (rounding < 0.0001) {
        let k1 = vec2<f32>(r2, h);
        let k2 = vec2<f32>(r2 - r1, 2.0 * h);
        let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
        let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
        let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
        return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
    }

    // Original cone geometry
    let k2orig = vec2<f32>(r2 - r1, 2.0 * h);
    let L = length(k2orig);
    let coneDir = k2orig / L;
    let coneN = vec2<f32>(coneDir.y, -coneDir.x);

    // Perpendicular signed distances to original faces (+ rounding offset)
    let dCone = dot(q - vec2<f32>(r1, -h), coneN) + rounding;
    let dCap = abs(q.y) - h + rounding;
    // [edge-profile-axis:begin]
    if (isEdgeProfile(roundingType)) {
        // (evalPrimitive sets the floor: the cone is clipped to its box.)
        edgePendEnd(dCone - rounding, dCap - rounding, rounding, roundingType, smoothRadius, vec2<f32>(1.0));
        return 0.0;
    }
    // [edge-profile-axis:end]

    // Interior (exact for convex polytope)
    let interior = min(max(dCone, dCap), 0.0);

    // Perpendicular-shrunk frustum: each face offset inward by rounding perpendicular to itself
    let hr = max(h - rounding, 0.001);
    let r1s = max(r1 - rounding * (L + r1 - r2) / (2.0 * h), 0.001);
    let r2s = max(r2 - rounding * (L + r2 - r1) / (2.0 * h), 0.0);

    // Closest point on shrunk frustum (IQ formula with perpendicular-shrunk radii)
    let k1 = vec2<f32>(r2s, hr);
    let k2 = vec2<f32>(r2s - r1s, 2.0 * hr);
    let ca = vec2<f32>(q.x - min(q.x, select(r2s, r1s, q.y < 0.0)), abs(q.y) - hr);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let d2min = min(dot(ca, ca), dot(cb, cb));

    var d: f32;

    // Interior: L2 distance (same for all rounding profiles)
    if (interior < 0.0) {
        d = -sqrt(d2min) - rounding;
    } else if (roundingType < 0.5) {
        // L2 round: Euclidean distance to shrunk frustum
        d = sqrt(d2min) - rounding;
    } else {
        // Exterior perpendicular face distances for Lp/chamfer
        let eCap = max(dCap, 0.0);
        let eCone = max(dCone, 0.0);

        if (roundingType > 3.5) {
            // Circular - L8 norm
            let x2 = eCap * eCap;
            let y2 = eCone * eCone;
            let x4 = x2 * x2;
            let y4 = y2 * y2;
            d = sqrt(sqrt(sqrt(x4 * x4 + y4 * y4))) - rounding;
        } else if (roundingType > 2.5) {
            // Cubic - L3 norm
            let x3 = eCap * eCap * eCap;
            let y3 = eCone * eCone * eCone;
            d = pow(x3 + y3, 1.0 / 3.0) - rounding;
        } else if (roundingType > 1.5) {
            // Sharp - L4 supercircle norm
            let x2 = eCap * eCap;
            let y2 = eCone * eCone;
            d = sqrt(sqrt(x2 * x2 + y2 * y2)) - rounding;
        } else {
            // Chamfer - angle-aware factor using original cone geometry
            let capN = select(vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0), q.y < 0.0);
            let cosAngle = dot(capN, coneN);
            let cosHalfAngle = sqrt((1.0 + cosAngle) * 0.5);
            let chamferFactor = 0.5 / max(cosHalfAngle, 0.001);

            let chamferDist = (eCap + eCone) * chamferFactor;

            if (smoothRadius < 0.001) {
                d = max(max(eCap, eCone), chamferDist);
            } else {
                d = smax(smax(eCap, eCone, smoothRadius), chamferDist, smoothRadius);
            }
            d = d - rounding;
        }
    }

    // Sharp tip: when cap=0, clip with raw cone to keep tip unrounded
    if (r2 < 0.001) {
        d = max(d, max(dCone, dCap) - rounding);
    }

    return d;
}

fn sdTorus(p: vec3<f32>, R: f32, r: f32) -> f32 {
    // Major radius on XZ plane (Y-up), spun around Y axis to match Blender mesh
    let q = vec2<f32>(length(p.xz) - R, p.y);
    return length(q) - r;
}

fn sdCapsule(p: vec3<f32>, r: f32, h: f32) -> f32 {
    // Capsule along Z axis with total height 2*h (excluding caps), radius r
    var pp = p;
    pp.z = pp.z - clamp(pp.z, -h, h);
    return length(pp) - r;
}

// [taper-axis:begin] — the Field's own Taper (`PrimAxes::taper`): a module
// whose session never committed a tapered PRISM / NGON / CURVE / TEXT carries
// none of it.
// The smallest a tapered shape's cross-section scales to (at a pointed top):
// the slice stays a hair wide, so the 2D distance can divide by it.
const TAPER_MIN_SCALE: f32 = 0.001;

// The cross-section scale of a shape with its own Taper at local height `z`:
// 1 at the bottom (-hz), 1 - taper at the top (+hz), linear between and held
// beyond (the caps), never below TAPER_MIN_SCALE. The profile scales round
// the prim's local origin (its bbox centre). Mirror of
// sdf::primitives::taper_slice.
fn taperSlice(taper: f32, z: f32, hz: f32) -> f32 {
    let h = clamp((z + hz) / max(2.0 * hz, 1e-6), 0.0, 1.0);
    return max(1.0 - taper * h, TAPER_MIN_SCALE);
}

// The Lipschitz correction of a tapered extrusion whose slice distance moves
// at most `m` per unit height: 1 / sqrt(1 + m^2/2 + m sqrt(1 + m^2/4)), the
// worst case of the cap norm over a gradient no longer orthogonal to the
// height's. Mirror of sdf::primitives::taper_lipschitz.
fn taperLipschitz(m: f32) -> f32 {
    return 1.0 / sqrt(1.0 + 0.5 * m * m + m * sqrt(1.0 + 0.25 * m * m));
}
// [taper-axis:end]

// [bevel-axis:begin] — the bevel family (`PrimAxes::bevel`): PRISM /
// TRAPEZOID / OBLONG and the two corner norms only they use. One formula per
// type, as before Chisel 6: the CPU's shared core (sdf::primitives::
// sd_bevel_family) computes the same arithmetic, but compiled here one Stage
// 2 for the family moved the driver's register strategy (80 registers and
// shared-memory arrays became 113-115 on the bevel-only march kernels, the
// march 1.7x slower). The own Taper sits in the two prism formulas.
// Lp norm for 2D exterior with arbitrary chamfer factor (for bevel at polygon corners).
// chamferFactor depends on the interior angle at the corner.
fn lpNorm2D(dpos: vec2<f32>, profile: f32, rounding: f32, sm: f32, chamferFactor: f32) -> f32 {
    if (profile > 3.5) {
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return sqrt(sqrt(sqrt(x4 * x4 + y4 * y4)));
    }
    if (profile > 2.5) {
        let x3 = dpos.x * dpos.x * dpos.x;
        let y3 = dpos.y * dpos.y * dpos.y;
        return pow(x3 + y3, 1.0 / 3.0);
    }
    if (profile > 1.5) {
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        return sqrt(sqrt(x2 * x2 + y2 * y2));
    }
    if (profile < 0.5) {
        return length(dpos);
    }
    // Chamfer with angle-dependent factor
    let chamferDist = (dpos.x + dpos.y) * chamferFactor;
    if (sm < 0.001) {
        return max(max(dpos.x, dpos.y), chamferDist);
    }
    // Saturate the seam smoothing at half the bevel: growing `sm` past it
    // freezes the shape (continuous) rather than popping to a skewed-L2
    // pseudo-round (only correct at 90-degree corners). Lockstep with the
    // CPU lp_norm_2d.
    let sEff = min(sm, rounding * 0.5);
    return smax(smax(dpos.x, dpos.y, sEff), chamferDist, sEff);
}

// Lp norm for 2D cap rounding (90° edges, reuses sdRoundedChamfer2D for chamfer).
fn capNorm2D(dpos: vec2<f32>, profile: f32, rounding: f32, sm: f32) -> f32 {
    if (profile > 3.5) {
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return sqrt(sqrt(sqrt(x4 * x4 + y4 * y4)));
    }
    if (profile > 2.5) {
        let x3 = dpos.x * dpos.x * dpos.x;
        let y3 = dpos.y * dpos.y * dpos.y;
        return pow(x3 + y3, 1.0 / 3.0);
    }
    if (profile > 1.5) {
        let x2 = dpos.x * dpos.x;
        let y2 = dpos.y * dpos.y;
        return sqrt(sqrt(x2 * x2 + y2 * y2));
    }
    if (profile < 0.5) {
        return length(dpos);
    }
    return sdRoundedChamfer2D(dpos, rounding, sm);
}

// Isosceles triangle prism with independent bevel (vertical edges) and cap rounding (top/bottom).
// Two-stage SDF: Stage 1 bevels polygon corners in 2D, Stage 2 rounds cap-to-side junction.
fn sdTriPrismBeveled(p: vec3<f32>, halfExt: vec3<f32>,
    bevel: f32, bevelProfile: f32, bevelSmooth: f32,
    capRounding: f32, capProfile: f32, capSmooth: f32, taper: f32) -> f32 {
    // halfExt.x = apex distance (X), halfExt.y = flat-edge half-width (Y)
    let ha = halfExt.x;   // distance from center to apex (X direction)
    let hb = halfExt.y;   // half-width of flat edge (Y direction)
    let hz = halfExt.z;
    // [taper-axis:begin]
    // The own Taper scales the profile toward the top: Stage 1 reads the
    // point in the slice's base frame and its distance is scaled back (the
    // Side Rounding scales with the profile; the Cap Rounding does not).
    let tz = taperSlice(taper, p.z, hz);
    let p2 = select(p.xy, p.xy / tz, taper > 0.0);
    // [taper-axis:end]
    // [lean-taper:begin]
    let p2 = p.xy;
    // [lean-taper:end]

    // v0=(-ha,0), v1=(+ha,+hb), v2=(+ha,-hb) — apex along -X, flat edge at +X
    // CCW outward normals: for edge dir (dx,dy), normal = (-dy, dx)/len
    let sideLen = sqrt(4.0 * ha * ha + hb * hb);
    let invSL = 1.0 / max(sideLen, 0.001);
    // v0→v1: dir=(2ha,hb), out=(-hb,2ha)/len
    let n0_v = vec2<f32>(-hb, 2.0 * ha) * invSL;   // top-left edge
    // v1→v2: dir=(0,-2hb), out=(1,0)
    let n1_v = vec2<f32>(1.0, 0.0);                  // right/flat edge
    // v2→v0: dir=(-2ha,hb), out=(-hb,-2ha)/len
    let n2_v = vec2<f32>(-hb, -2.0 * ha) * invSL;  // bottom-left edge

    // Perpendicular signed distances to original edges (positive = outside)
    let d0_raw = dot(p2 - vec2<f32>(-ha, 0.0), n0_v);   // ref v0
    let d1_raw = p2.x - ha;                          // flat edge at x=+ha
    let d2_raw = dot(p2 - vec2<f32>(-ha, 0.0), n2_v);   // ref v0

    let bev = max(bevel, 0.0);
    let d0 = d0_raw + bev;
    // [edge-profile-axis:begin]
    if (bev >= 0.0001 && isEdgeProfile(bevelProfile)) {
        // The three corners' pairs; their maximum is the raw side, which the
        // cap stage scales by the slice, caps and corrects (EDGE_THEN_CAP).
        // [taper-axis:begin]
        let sideScale = tz;
        let correction = taperLipschitz(taper * (2.0 * length(halfExt.xy) + 3.0 * bev) / max(2.0 * hz, 1e-6));
        // [taper-axis:end]
        // [lean-taper:begin]
        let sideScale = 1.0;
        let correction = 1.0;
        // [lean-taper:end]
        edgePendPairs(3, vec3<f32>(d0_raw, d1_raw, d2_raw), vec3<f32>(d1_raw, d2_raw, d0_raw),
            bev, bevelProfile, bevelSmooth, EDGE_THEN_CAP);
        edgePendCap = vec4<f32>(abs(p.z) - hz, max(capRounding, 0.0), capProfile, capSmooth);
        edgePendSide = vec4<f32>(sideScale, correction, 0.0, 0.0);
        return 0.0;
    }
    // [edge-profile-axis:end]
    let d1 = d1_raw + bev;
    let d2 = d2_raw + bev;

    let interior2d = min(max(d0, max(d1, d2)), 0.0);
    let e0 = max(d0, 0.0);
    let e1 = max(d1, 0.0);
    let e2 = max(d2, 0.0);

    // Precompute all 3 chamfer factors from angles between edge normals.
    // cf = 0.5 / cos(half_angle) scales the chamfer plane to meet adjacent
    // faces exactly. Capped at 2.0 to prevent blow-up when edges are nearly
    // parallel (cos → -1).
    let cos01 = dot(n0_v, n1_v);
    let cf01 = min(0.5 / max(sqrt((1.0 + cos01) * 0.5), 0.001), 2.0);
    let cos12 = dot(n1_v, n2_v);
    let cf12 = min(0.5 / max(sqrt((1.0 + cos12) * 0.5), 0.001), 2.0);
    let cos20 = dot(n2_v, n0_v);
    let cf20 = min(0.5 / max(sqrt((1.0 + cos20) * 0.5), 0.001), 2.0);

    // Bevel exterior distance — computed per profile type.
    var ext2d: f32;
    if (bevelProfile > 0.5 && bevelProfile < 1.5) {
        // Chamfer profile: use UNCLAMPED chamfer plane distances (d0+d1)*cf
        // instead of (max(d0,0)+max(d1,0))*cf.  Unclamped distances naturally
        // go negative in face regions (where one face distance is negative),
        // preventing chamfer bleed for corners with cf > 1.
        let ch01 = max((d0 + d1) * cf01, 0.0);
        let ch12 = max((d1 + d2) * cf12, 0.0);
        let ch20 = max((d2 + d0) * cf20, 0.0);

        if (bevelSmooth < 0.001) {
            ext2d = max(max(e0, max(e1, e2)), max(ch01, max(ch12, ch20)));
        } else if (bevelSmooth >= bev * 0.5) {
            // Full smooth → round fallback
            ext2d = max(length(vec2<f32>(e0, e1)), max(length(vec2<f32>(e1, e2)), length(vec2<f32>(e2, e0))));
        } else {
            let sm = bevelSmooth;
            let eMax = smax(smax(e0, e1, sm), e2, sm);
            let cMax = smax(smax(ch01, ch12, sm), ch20, sm);
            ext2d = smax(eMax, cMax, sm);
        }
    } else {
        // Non-chamfer profiles (round, squircle, etc.): max of all pairs.
        // For these profiles lpNorm2D(vec2(eA,0)) == eA, so no overestimation.
        let ext01 = lpNorm2D(vec2<f32>(e0, e1), bevelProfile, bev, bevelSmooth, cf01);
        let ext12 = lpNorm2D(vec2<f32>(e1, e2), bevelProfile, bev, bevelSmooth, cf12);
        let ext20 = lpNorm2D(vec2<f32>(e2, e0), bevelProfile, bev, bevelSmooth, cf20);
        ext2d = max(ext01, max(ext12, ext20));
    }

    // [taper-axis:begin]
    let d2d = (interior2d + ext2d - bev) * tz;
    // [taper-axis:end]
    // [lean-taper:begin]
    let d2d = interior2d + ext2d - bev;
    // [lean-taper:end]

    // Stage 2: Cap rounding (extrusion)
    let cap = max(capRounding, 0.0);
    let d2d_s = d2d + cap;
    let dz_s = abs(p.z) - hz + cap;

    let capInt = min(max(d2d_s, dz_s), 0.0);
    let capPos = max(vec2<f32>(d2d_s, dz_s), vec2<f32>(0.0));

    // Lip-1 correction: scale by 1/max_cf so the SDF is Lipschitz-1 at bevel
    // corners with cf > 1, preventing ray-march overshoot.
    let max_cf = max(cf01, max(cf12, cf20));
    let lip1 = 1.0 / max(1.0, max_cf);
    // [edge-profile-axis:begin]
    if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
        // [taper-axis:begin]
        let mT = taper * (2.0 * length(halfExt.xy) + 3.0 * bev) / max(2.0 * hz, 1e-6);
        let capScale = vec2<f32>(lip1, taperLipschitz(mT));
        // [taper-axis:end]
        // [lean-taper:begin]
        let capScale = vec2<f32>(lip1, 1.0);
        // [lean-taper:end]
        edgePendEnd(d2d, abs(p.z) - hz, cap, capProfile, capSmooth, capScale);
        return 0.0;
    }
    // [edge-profile-axis:end]
    // [taper-axis:begin]
    // The taper's Lipschitz correction: R = twice the triangle's half-diagonal
    // (the corner norms' weights add up to 2) plus the bevel's shift.
    let mT = taper * (2.0 * length(halfExt.xy) + 3.0 * bev) / max(2.0 * hz, 1e-6);
    return (capInt + capNorm2D(capPos, capProfile, cap, capSmooth) - cap)
        * (lip1 * taperLipschitz(mT));
    // [taper-axis:end]
    // [lean-taper:begin]
    return (capInt + capNorm2D(capPos, capProfile, cap, capSmooth) - cap) * lip1;
    // [lean-taper:end]
}

// Regular N-gon prism (N=4..8) with independent bevel and cap rounding.
// Uses sector folding to reduce N-gon to single edge + corner.
fn sdNgonPrism(p: vec3<f32>, sides: i32, circumRadius: f32, hz: f32,
    bevel: f32, bevelProfile: f32, bevelSmooth: f32,
    capRounding: f32, capProfile: f32, capSmooth: f32, taper: f32) -> f32 {
    // [taper-axis:begin]
    // The own Taper (see sdTriPrismBeveled): the fold reads the point in the
    // slice's base frame.
    let tz = taperSlice(taper, p.z, hz);
    let p2 = select(p.xy, p.xy / tz, taper > 0.0);
    let kT = taperLipschitz(
        taper * (2.0 * circumRadius + 3.0 * max(bevel, 0.0)) / max(2.0 * hz, 1e-6));
    // [taper-axis:end]
    // [lean-taper:begin]
    let p2 = p.xy;
    // [lean-taper:end]
    let PI = 3.14159265;
    let an = PI / f32(sides);
    // halfExt carries circumradius; derive inradius
    let circumR = circumRadius;
    let inR = circumR * cos(an);
    let edgeHalf = circumR * sin(an);

    // Sector fold — flat edge at +X, no offset needed
    var angle = atan2(p2.y, p2.x);
    let twoAn = 2.0 * an;
    angle = (angle + an) - twoAn * floor((angle + an) / twoAn) - an;
    let r = length(p2);
    let q = vec2<f32>(r * cos(angle), abs(r * sin(angle)));

    // Stage 1: 2D polygon with bevel
    let bev = max(bevel, 0.0);
    let inR_s = inR - bev;
    // [edge-profile-axis:begin]
    if (bev >= 0.0001 && isEdgeProfile(bevelProfile)) {
        // One pair is the raw side; the cap stage scales it by the slice,
        // caps and corrects it (EDGE_THEN_CAP).
        edgePendPairs(1, vec3<f32>(q.x - inR, 0.0, 0.0),
            vec3<f32>(q.x * cos(2.0 * an) + q.y * sin(2.0 * an) - inR, 0.0, 0.0),
            bev, bevelProfile, bevelSmooth, EDGE_THEN_CAP);
        edgePendCap = vec4<f32>(abs(p.z) - hz, max(capRounding, 0.0), capProfile, capSmooth);
        // [taper-axis:begin]
        edgePendSide = vec4<f32>(tz, kT, 0.0, 0.0);
        // [taper-axis:end]
        // [lean-taper:begin]
        edgePendSide = vec4<f32>(1.0, 1.0, 0.0, 0.0);
        // [lean-taper:end]
        return 0.0;
    }
    // [edge-profile-axis:end]
    let edgeHalf_s = max(inR_s * tan(an), 0.001);

    let dPerp = q.x - inR_s;
    let dLat = q.y - edgeHalf_s;

    let interior2d = min(max(dPerp, dLat), 0.0);

    if (bev < 0.001) {
        // No bevel: apply cap rounding per-face (using dPerp), then intersect
        // with lateral boundary (dLat) to keep vertical edges sharp.
        let cap = max(capRounding, 0.0);
        // [taper-axis:begin]
        let dp_s = dPerp * tz + cap;
        // [taper-axis:end]
        // [lean-taper:begin]
        let dp_s = dPerp + cap;
        // [lean-taper:end]
        let dz_s = abs(p.z) - hz + cap;
        // [edge-profile-axis:begin]
        if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
            // The face's cap profile, held above the lateral boundary.
            // [taper-axis:begin]
            edgePendEnd(dPerp * tz, abs(p.z) - hz, cap, capProfile, capSmooth, vec2<f32>(kT, 1.0));
            edgePendFloor = dLat * tz * kT;
            // [taper-axis:end]
            // [lean-taper:begin]
            edgePendEnd(dPerp, abs(p.z) - hz, cap, capProfile, capSmooth, vec2<f32>(1.0));
            edgePendFloor = dLat;
            // [lean-taper:end]
            return 0.0;
        }
        // [edge-profile-axis:end]
        let capInt = min(max(dp_s, dz_s), 0.0);
        let capPos = max(vec2<f32>(dp_s, dz_s), vec2<f32>(0.0));
        let faceCap = capInt + capNorm2D(capPos, capProfile, cap, capSmooth) - cap;
        // [taper-axis:begin]
        return max(faceCap * kT, dLat * tz * kT);
        // [taper-axis:end]
        // [lean-taper:begin]
        return max(faceCap, dLat);
        // [lean-taper:end]
    }

    // Bevel active: perpendicular distances to adjacent faces + Lp rounding
    let cos2an = cos(2.0 * an);
    let sin2an = sin(2.0 * an);
    let eFaceA = max(dPerp, 0.0);
    let eFaceB = max(dPerp * cos2an + dLat * sin2an, 0.0);
    let cf = 0.5 / max(cos(an), 0.001);
    let ext2d = lpNorm2D(vec2<f32>(eFaceA, eFaceB), bevelProfile, bev, bevelSmooth, cf);
    // [taper-axis:begin]
    let d2d = (interior2d + ext2d - bev) * tz;
    // [taper-axis:end]
    // [lean-taper:begin]
    let d2d = interior2d + ext2d - bev;
    // [lean-taper:end]
    let lip1 = 1.0 / max(1.0, 1.41421356 * cos(an));

    // Stage 2: Cap rounding
    let cap = max(capRounding, 0.0);
    let d2d_s = d2d + cap;
    let dz_s = abs(p.z) - hz + cap;

    let capInt = min(max(d2d_s, dz_s), 0.0);
    let capPos = max(vec2<f32>(d2d_s, dz_s), vec2<f32>(0.0));

    // [taper-axis:begin]
    // [edge-profile-axis:begin]
    if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
        edgePendEnd(d2d, abs(p.z) - hz, cap, capProfile, capSmooth, vec2<f32>(lip1 * kT, 1.0));
        return 0.0;
    }
    // [edge-profile-axis:end]
    return (capInt + capNorm2D(capPos, capProfile, cap, capSmooth) - cap) * (lip1 * kT);
    // [taper-axis:end]
    // [lean-taper:begin]
    // [edge-profile-axis:begin]
    if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
        edgePendEnd(d2d, abs(p.z) - hz, cap, capProfile, capSmooth, vec2<f32>(lip1, 1.0));
        return 0.0;
    }
    // [edge-profile-axis:end]
    return (capInt + capNorm2D(capPos, capProfile, cap, capSmooth) - cap) * lip1;
    // [lean-taper:end]
}

// Trapezoid (box frustum) with independent bevel (wall-to-wall corners) and cap rounding (wall-to-cap junctions).
// Two-stage SDF: Stage 1 bevels XY corners in 2D, Stage 2 rounds cap-to-wall junction.
fn sdTrapezoid(p: vec3<f32>, halfExt: vec3<f32>, cap_ratio: f32,
    bevel: f32, bevelProfile: f32, bevelSmooth: f32,
    capRounding: f32, capProfile: f32, capSmooth: f32) -> f32 {

    let bx = halfExt.x;
    let by = halfExt.y;
    let hz = halfExt.z;

    let tx = bx * cap_ratio;
    let ty = by * cap_ratio;

    let q = vec3<f32>(abs(p.x), abs(p.y), p.z);

    // Wall geometry
    let dx_wall = bx - tx;
    let dy_wall = by - ty;
    let dz_span = max(2.0 * hz, 0.0001);
    let len_x = max(sqrt(dx_wall * dx_wall + dz_span * dz_span), 0.0001);
    let len_y = max(sqrt(dy_wall * dy_wall + dz_span * dz_span), 0.0001);

    // Perpendicular signed distances to frustum walls (raw, no offset)
    let dx_raw = ((q.x - bx) * dz_span + (q.z + hz) * dx_wall) / len_x;
    let dy_raw = ((q.y - by) * dz_span + (q.z + hz) * dy_wall) / len_y;

    // ---- Stage 1: 2D Bevel (X-wall ∩ Y-wall corners) ----
    let bev = max(bevel, 0.0);
    let dx_b = dx_raw + bev;
    let dy_b = dy_raw + bev;

    let interior2d = min(max(dx_b, dy_b), 0.0);
    let ex = max(dx_b, 0.0);
    let ey = max(dy_b, 0.0);

    var ext2d: f32;
    // [edge-profile-axis:begin]
    if (bev >= 0.0001 && isEdgeProfile(bevelProfile)) {
        // The profiled corner feeds the cap stage (EDGE_THEN_TRAP), which
        // needs what Stage 2 below computes from the walls alone: the cap's
        // chamfer factor and the lip, the same expressions.
        let capSign = select(-1.0, 1.0, q.z >= 0.0);
        let factorXz = min(0.5 / max(sqrt((1.0 + capSign * dx_wall / len_x) * 0.5), 0.001), 2.0);
        let factorYz = min(0.5 / max(sqrt((1.0 + capSign * dy_wall / len_y) * 0.5), 0.001), 2.0);
        var capFactor: f32;
        if (ex > 0.0 && ey > 0.0) {
            capFactor = max(factorXz, factorYz);
        } else if (dx_raw < dy_raw) {
            capFactor = factorYz;
        } else {
            capFactor = factorXz;
        }
        let maxCos = max(dx_wall / len_x, dy_wall / len_y);
        edgePendPairs(1, vec3<f32>(dx_raw, 0.0, 0.0), vec3<f32>(dy_raw, 0.0, 0.0),
            bev, bevelProfile, bevelSmooth, EDGE_THEN_TRAP);
        edgePendCap = vec4<f32>(abs(q.z) - hz, max(capRounding, 0.0), capProfile, capSmooth);
        edgePendSide = vec4<f32>(interior2d, bev, capFactor,
            1.0 / sqrt(1.0 + maxCos * (1.41421356 + maxCos)));
        return 0.0;
    }
    // [edge-profile-axis:end]
    if (ex > 0.0 && ey > 0.0) {
        // At XY corner: apply bevel profile with angle-aware chamfer factor
        let cos_xy = dx_wall * dy_wall / (len_x * len_y);
        let cf_xy = min(0.5 / max(sqrt((1.0 + cos_xy) * 0.5), 0.001), 2.0);
        ext2d = lpNorm2D(vec2<f32>(ex, ey), bevelProfile, bev, bevelSmooth, cf_xy);
    } else {
        ext2d = max(ex, ey);
    }

    let d2d = interior2d + ext2d - bev;

    // ---- Stage 2: Cap Rounding (wall ∩ top/bottom cap) ----
    let cap = max(capRounding, 0.0);
    let dz = abs(q.z) - hz;
    let d2d_s = d2d + cap;
    let dz_s = dz + cap;

    let capInt = min(max(d2d_s, dz_s), 0.0);
    let capPos = max(vec2<f32>(d2d_s, dz_s), vec2<f32>(0.0));

    // Cap chamfer factor: angle-aware for slanted walls
    let cap_sign = select(-1.0, 1.0, q.z >= 0.0);
    let cos_xz = cap_sign * dx_wall / len_x;
    let cos_yz = cap_sign * dy_wall / len_y;
    let factor_xz = min(0.5 / max(sqrt((1.0 + cos_xz) * 0.5), 0.001), 2.0);
    let factor_yz = min(0.5 / max(sqrt((1.0 + cos_yz) * 0.5), 0.001), 2.0);

    var cap_factor: f32;
    if (ex > 0.0 && ey > 0.0) {
        cap_factor = max(factor_xz, factor_yz);
    } else if (dx_raw < dy_raw) {
        cap_factor = factor_yz;
    } else {
        cap_factor = factor_xz;
    }

    let capExt = lpNorm2D(capPos, capProfile, cap, capSmooth, cap_factor);

    // Lip-1: slanted walls make ∇d2d·∇dz ≠ 0, so naive Lp norms overestimate
    // at the wall-cap diagonal.  Worst-case |∇| = sqrt((1+2c)/2) where
    // c = max wall-cap cosine (top cap only; bottom is obtuse → safe).
    // lip1 bounds worst-case |∇| at the 3-way corner (wall-X ∩ wall-Y ∩ cap)
    // where bevel and cap gradients combine.  box→1, cap0.5→~0.84, pyramid→~0.74.
    let max_cos = max(dx_wall / len_x, dy_wall / len_y);
    let lip1 = 1.0 / sqrt(1.0 + max_cos * (1.41421356 + max_cos));
    // [edge-profile-axis:begin]
    if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
        edgePendEnd(d2d, dz, cap, capProfile, capSmooth, vec2<f32>(lip1, 1.0));
        return 0.0;
    }
    // [edge-profile-axis:end]
    return (capInt + capExt - cap) * lip1;
}

// Oblong: a rectangular box whose 4 vertical edges bevel-round seamlessly into a
// cylinder (square section) / stadium (rectangular) and STOP there, with
// independently rounded top/bottom caps. Equivalent to a trapezoid with no taper
// (cap_ratio = 1), bevel clamped to min(bx,by) and cap to hz. At bevel =
// min(bx,by) the corner arcs meet tangentially -> perfect circle/stadium (no
// seam); with cap = hz on a cube it collapses to a perfect sphere. Ports
// armesher_core::sd_oblong (byte-aligned via the shared sdTrapezoid tail).
fn sdOblong(p: vec3<f32>, b: vec3<f32>,
    bevel: f32, bevelProfile: f32, bevelSmooth: f32,
    capRounding: f32, capProfile: f32, capSmooth: f32) -> f32 {
    let bx = b.x;
    let by = b.y;
    let hz = b.z;
    let bev = clamp(bevel, 0.0, min(bx, by));
    let cap = clamp(capRounding, 0.0, hz);

    // Chamfer bevel: convex-polygon cross-section -> octagon at partial bevel
    // that closes to a diamond (square) / hexagon (rectangle) at max bevel.
    // Smooth Lp profiles keep using the trapezoid path (they already close).
    if (bevelProfile >= 0.5 && bevelProfile < 1.5) {
        let qx = abs(p.x);
        let qy = abs(p.y);
        let fx = qx - bx;
        let fy = qy - by;
        let cc = bx + by - bev; // corner chamfer-plane constant
        var d2d: f32;
        if (bevelSmooth < 1e-6) {
            d2d = max(max(fx, fy), (qx + qy - cc) * INV_SQRT2);
        } else {
            // Smooth-abs inside the chamfer term rounds the cap TIP (the two
            // chamfer planes meeting at the |x|/|y| crease) as one curve.
            let s = bevelSmooth;
            let ch = (smax(p.x, -p.x, s) + smax(p.y, -p.y, s) - cc) * INV_SQRT2;
            d2d = smax(smax(fx, fy, s), ch, s);
        }
        // Stage 2 cap rounding — matches the trapezoid box case (cf = INV_SQRT2).
        let dz = abs(p.z) - hz;
        // [edge-profile-axis:begin]
        if (cap >= 0.0001 && isEdgeProfile(capProfile)) {
            edgePendEnd(d2d, dz, cap, capProfile, capSmooth, vec2<f32>(1.0));
            return 0.0;
        }
        // [edge-profile-axis:end]
        let d2dS = d2d + cap;
        let dzS = dz + cap;
        let capInt = min(max(d2dS, dzS), 0.0);
        let dpx = max(d2dS, 0.0);
        let dpy = max(dzS, 0.0);
        let capExt = lpNorm2D(vec2<f32>(dpx, dpy), capProfile, cap, capSmooth, INV_SQRT2);
        return capInt + capExt - cap;
    }

    // Profile-based caps — round + sharp/cubic/circular keep their own
    // superellipse cross-section (a rectangle's fully beveled short end forms a
    // profile-shaped cap, not a forced circle). Chamfer keeps its diamond.
    return sdTrapezoid(p, b, 1.0,
        bev, bevelProfile, bevelSmooth,
        cap, capProfile, capSmooth);
}
// [bevel-axis:end]

