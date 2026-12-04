fn evalPrimitive(pType: i32, p: vec3<f32>, rounding: f32, roundingType: f32, chamferSmooth: f32,
    shapeParam: f32, halfExt: vec3<f32>,
    bevel: f32, bevelProfile: f32, bevelSmooth: f32, taper: f32) -> f32 {
    // halfExt = half-extents from local bounding box, defines shape dimensions
    // roundingType: 0 = L2 (round), 1 = L1 (chamfer), 2 = L4 (sharp), 3 = L3 (cubic), 4 = L8 (circular)
    // chamferSmooth: when chamfer mode, rounds the transitions where chamfer meets original faces

    let pTypeU = u32(pType);
    switch (pTypeU) {
        case PRIM_SPHERE: {
            // Sphere: use minimum extent as radius (no rounding needed)
            let r = min(min(halfExt.x, halfExt.y), halfExt.z);
            return sdSphere(p, r);
        }
        case PRIM_BOX: {
            return sdBox(p, halfExt, rounding, roundingType, chamferSmooth);
        }
        case PRIM_CYLINDER: {
            let r = min(halfExt.x, halfExt.y);
            return sdCylinder(p, r, halfExt.z, rounding, roundingType, chamferSmooth);
        }
        case PRIM_CONE: {
            let r = min(halfExt.x, halfExt.y);
            let topRadius = r * shapeParam;
            let d = sdCappedCone(p, halfExt.z, r, topRadius, rounding, roundingType, chamferSmooth);
            // Clip to bbox
            let bx = max(max(abs(p.x) - halfExt.x, abs(p.y) - halfExt.y), abs(p.z) - halfExt.z);
            // [edge-profile-axis:begin]
            // A cone whose profile is pending is clipped where it resolves.
            if (edgePendN > 0) {
                edgePendFloor = bx;
                return 0.0;
            }
            // [edge-profile-axis:end]
            return max(d, bx);
        }
        case PRIM_TORUS: {
            let maxXZ = min(halfExt.x, halfExt.z);
            let minorR = min(halfExt.y, maxXZ * 0.5);
            let majorR = maxXZ - minorR;
            return sdTorus(p, majorR, minorR);
        }
        case PRIM_CAPSULE: {
            let r = min(halfExt.x, halfExt.y);
            let h = max(halfExt.z - r, 0.0);
            return sdCapsule(p, r, h);
        }
        // [bevel-axis:begin] — the bevel family (`PrimAxes::bevel`): a module
        // whose session never committed (or mix-fielded) one of these carries
        // none of their SDFs.
        case PRIM_PRISM: {
            let sides = max(i32(shapeParam + 0.5), 3);
            if (sides == 3) {
                return sdTriPrismBeveled(p, halfExt,
                    bevel, bevelProfile, bevelSmooth,
                    rounding, roundingType, chamferSmooth, taper);
            }
            let cR = min(halfExt.x, halfExt.y);
            return sdNgonPrism(p, sides, cR, halfExt.z,
                bevel, bevelProfile, bevelSmooth,
                rounding, roundingType, chamferSmooth, taper);
        }
        case PRIM_TRAPEZOID: {
            return sdTrapezoid(p, halfExt, shapeParam,
                bevel, bevelProfile, bevelSmooth,
                rounding, roundingType, chamferSmooth);
        }
        case PRIM_OBLONG: {
            return sdOblong(p, halfExt,
                bevel, bevelProfile, bevelSmooth,
                rounding, roundingType, chamferSmooth);
        }
        // [bevel-axis:end]
        default: {
            return 1e10;
        }
    }
}

// [grad-walk:begin] — the SHADE walk's gradient channel (texture_helpers/vm.wgsl).
// The gradient of `evalPrimitive` at the local point `p`, as (g, 1), or w = 0
// where this channel has no rule (the bevel family, a rounded cone, an
// unknown type): the walk then takes finite differences. Each mirrors the
// branch structure of its SDF above, so it is the gradient of the very
// function that returned the distance — a crease picks the side the SDF's
// own min / max picks.

// Gradient of the Lp "norm" the rounded profiles use (L2, cubic L3, sharp L4,
// circular L8 by `roundingType`, the thresholds of sdBox / sdCylinder) at a
// vector of non-negative exterior components. The norms are homogeneous, so
// the gradient is the same for `v` scaled by its largest component — which
// keeps v^8 off the f32 floor for millimetre roundings.
fn lpNormGrad3(v: vec3<f32>, roundingType: f32) -> vec3<f32> {
    let vm = max(v.x, max(v.y, v.z));
    if (!(vm > 0.0)) {
        return vec3<f32>(0.0);
    }
    let u = v / vm;
    let u2 = u * u;
    if (roundingType > 3.5) {
        let u4 = u2 * u2;
        let s = dot(u4, u4);
        return u4 * u2 * u * (sqrt(sqrt(sqrt(s))) / s);
    }
    if (roundingType > 2.5) {
        let s = dot(u2, u);
        let n = pow(s, 1.0 / 3.0);
        return u2 / (n * n);
    }
    if (roundingType > 1.5) {
        let s = dot(u2, u2);
        return u2 * u * (sqrt(sqrt(s)) / s);
    }
    return u * inverseSqrt(dot(u, u));
}

// smax (primitives/analytic.wgsl) as (value, h): d/da = 1 - h, d/db = h.
fn smaxDual(a: f32, b: f32, k: f32) -> vec2<f32> {
    if (k < 0.0001) {
        return vec2<f32>(max(a, b), select(0.0, 1.0, b > a));
    }
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return vec2<f32>(mix(a, b, h) + k * h * (1.0 - h), h);
}

// The unit axis of the largest component (the first of equals).
fn argMaxAxis3(q: vec3<f32>) -> vec3<f32> {
    if (q.x >= q.y && q.x >= q.z) { return vec3<f32>(1.0, 0.0, 0.0); }
    if (q.y >= q.z) { return vec3<f32>(0.0, 1.0, 0.0); }
    return vec3<f32>(0.0, 0.0, 1.0);
}

// sdBox's 26-face chamfer at exterior components `v` (all > 0 where they
// count), its smoothed variant for 0.001 <= smoothRadius < rounding / 2.
fn sdBoxChamferGrad(v: vec3<f32>, smoothRadius: f32) -> vec3<f32> {
    let ec = argMaxAxis3(v);
    // The smallest component's axis (the last of equals), never the largest.
    var ea = vec3<f32>(0.0, 0.0, 1.0);
    if (v.x < v.y && v.x <= v.z) { ea = vec3<f32>(1.0, 0.0, 0.0); }
    else if (v.y <= v.z) { ea = vec3<f32>(0.0, 1.0, 0.0); }
    if (dot(ea, ec) > 0.5) { ea = ec.yzx; }
    let em = vec3<f32>(1.0) - ec - ea;
    let c = dot(v, ec);
    let m = dot(v, em);
    let a = dot(v, ea);
    let corner3 = (a + m + c) * CHAMFER_CORNER;
    let gCorner = vec3<f32>(CHAMFER_CORNER);
    if (smoothRadius < 0.001) {
        let edge2 = (c + m) * INV_SQRT2;
        if (c >= edge2 && c >= corner3) { return ec; }
        if (edge2 >= corner3) { return (ec + em) * INV_SQRT2; }
        return gCorner;
    }
    let s = smoothRadius;
    let exy = (v.x + v.y) * INV_SQRT2;
    let eyz = (v.y + v.z) * INV_SQRT2;
    let exz = (v.x + v.z) * INV_SQRT2;
    let i1 = smaxDual(eyz, exz, s);
    let g1 = mix(vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(1.0, 0.0, 1.0), i1.y) * INV_SQRT2;
    let i2 = smaxDual(exy, i1.x, s);
    let g2 = mix(vec3<f32>(1.0, 1.0, 0.0) * INV_SQRT2, g1, i2.y);
    let i3 = smaxDual(i2.x, corner3, s);
    let g3 = mix(g2, gCorner, i3.y);
    let i4 = smaxDual(c, i3.x, s);
    return mix(ec, g3, i4.y);
}

fn sdBoxGrad(p: vec3<f32>, b: vec3<f32>, rounding: f32, roundingType: f32, smoothRadius: f32) -> vec3<f32> {
    let sgn = select(vec3<f32>(-1.0), vec3<f32>(1.0), p >= vec3<f32>(0.0));
    let rounded = rounding >= 0.0001;
    let q = abs(p) - b + select(0.0, rounding, rounded);
    let qpos = max(q, vec3<f32>(0.0));
    if (!(max(qpos.x, max(qpos.y, qpos.z)) > 0.0)) {
        // Inside: the interior term, the nearest face.
        return sgn * argMaxAxis3(q);
    }
    // sdBox's profile order: L8, L3, L4, L2, else the chamfer; unrounded = L2.
    let t = select(0.0, roundingType, rounded);
    var g: vec3<f32>;
    if (!(t > 1.5) && !(t < 0.5) && smoothRadius < rounding * 0.5) {
        g = sdBoxChamferGrad(qpos, smoothRadius) * select(vec3<f32>(0.0), vec3<f32>(1.0), q > vec3<f32>(0.0));
    } else {
        g = lpNormGrad3(qpos, select(t, 0.0, !(t > 1.5)));
    }
    return sgn * g;
}

// sdRoundedChamfer2D's gradient at exterior components `v`.
fn roundedChamfer2DGrad(v: vec2<f32>, C: f32, S: f32) -> vec2<f32> {
    let chamferDist = (v.x + v.y) * INV_SQRT2;
    let gCh = vec2<f32>(INV_SQRT2);
    let mx = max(v.x, v.y);
    let gMx = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), v.x >= v.y);
    if (S < 0.001) {
        return select(gCh, gMx, mx >= chamferDist);
    }
    if (S >= C * 0.5) {
        return lpNormGrad3(vec3<f32>(v, 0.0), 0.0).xy;
    }
    let i1 = smaxDual(v.x, v.y, S);
    let g1 = vec2<f32>(1.0 - i1.y, i1.y);
    let i2 = smaxDual(i1.x, chamferDist, S);
    return mix(g1, gCh, i2.y);
}

// The cylinder (and every 2D (radial, axial) profile): `g2` is the gradient
// along (distance from the axis, |z|); the radial axis is undefined ON the
// axis, where a side wall's gradient cannot decide the normal anyway.
fn radialAxialGrad(p: vec3<f32>, g2: vec2<f32>) -> vec4<f32> {
    let r = length(p.xy);
    let sz = select(-1.0, 1.0, p.z >= 0.0);
    if (!(r > 1e-12)) {
        if (g2.x != 0.0) { return vec4<f32>(0.0); }
        return vec4<f32>(0.0, 0.0, g2.y * sz, 1.0);
    }
    return vec4<f32>(p.xy / r * g2.x, g2.y * sz, 1.0);
}

fn sdCylinderGrad(p: vec3<f32>, r: f32, h: f32, rounding: f32, roundingType: f32, smoothRadius: f32) -> vec4<f32> {
    let rounded = rounding >= 0.0001;
    let d = abs(vec2<f32>(length(p.xy), p.z)) - vec2<f32>(r, h) + select(0.0, rounding, rounded);
    let dpos = max(d, vec2<f32>(0.0));
    var g2: vec2<f32>;
    if (!(max(dpos.x, dpos.y) > 0.0)) {
        g2 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), d.x > d.y);
    } else {
        let t = select(0.0, roundingType, rounded);
        if (!(t > 1.5) && !(t < 0.5)) {
            g2 = roundedChamfer2DGrad(dpos, rounding, smoothRadius);
        } else {
            g2 = lpNormGrad3(vec3<f32>(dpos, 0.0), t).xy;
        }
    }
    return radialAxialGrad(p, g2);
}

// The unrounded IQ capped cone (sdCappedCone's `rounding < 0.0001` branch)
// clipped to its box as evalPrimitive clips it: the gradient of +-|v| for
// whichever of the cone's two closest-point vectors won — both are the offset
// to its 2D outline, so it is v / |v| in (radial, height), signed — or the
// box's face where the clip wins. Rounded cones and the zero-height guard have
// no rule.
fn sdCappedConeGrad(p: vec3<f32>, h: f32, r1: f32, r2: f32, rounding: f32,
    halfExt: vec3<f32>) -> vec4<f32> {
    if (h < 0.001 || rounding >= 0.0001) {
        return vec4<f32>(0.0);
    }
    let q = vec2<f32>(length(p.xy), p.z);
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    let da = dot(ca, ca);
    let db = dot(cb, cb);
    // ca's height component is |q.y| - h: back to q.y's sign.
    var v = vec2<f32>(ca.x, ca.y * select(-1.0, 1.0, q.y >= 0.0));
    var l2 = da;
    if (db < da) {
        v = cb;
        l2 = db;
    }
    if (!(l2 > 1e-24)) {
        return vec4<f32>(0.0);
    }
    let bq = abs(p) - halfExt;
    if (max(max(bq.x, bq.y), bq.z) > s * sqrt(l2)) {
        let sgn = select(vec3<f32>(-1.0), vec3<f32>(1.0), p >= vec3<f32>(0.0));
        return vec4<f32>(sgn * argMaxAxis3(bq), 1.0);
    }
    let g2 = s * v * inverseSqrt(l2);
    let r = q.x;
    if (!(r > 1e-12)) {
        if (g2.x != 0.0) { return vec4<f32>(0.0); }
        return vec4<f32>(0.0, 0.0, g2.y, 1.0);
    }
    return vec4<f32>(p.xy / r * g2.x, g2.y, 1.0);
}

fn evalPrimitiveGrad(pType: i32, p: vec3<f32>, rounding: f32, roundingType: f32, chamferSmooth: f32,
    shapeParam: f32, halfExt: vec3<f32>) -> vec4<f32> {
    // [edge-profile-axis:begin]
    if (rounding >= 0.0001 && isEdgeProfile(roundingType)) {
        return vec4<f32>(0.0);
    }
    // [edge-profile-axis:end]
    let pTypeU = u32(pType);
    switch (pTypeU) {
        case PRIM_SPHERE: {
            let l2 = dot(p, p);
            if (!(l2 > 1e-24)) { return vec4<f32>(0.0); }
            return vec4<f32>(p * inverseSqrt(l2), 1.0);
        }
        case PRIM_BOX: {
            return vec4<f32>(sdBoxGrad(p, halfExt, rounding, roundingType, chamferSmooth), 1.0);
        }
        case PRIM_CYLINDER: {
            let r = min(halfExt.x, halfExt.y);
            return sdCylinderGrad(p, r, halfExt.z, rounding, roundingType, chamferSmooth);
        }
        case PRIM_CONE: {
            let r = min(halfExt.x, halfExt.y);
            return sdCappedConeGrad(p, halfExt.z, r, r * shapeParam, rounding, halfExt);
        }
        case PRIM_TORUS: {
            let maxXZ = min(halfExt.x, halfExt.z);
            let minorR = min(halfExt.y, maxXZ * 0.5);
            let majorR = maxXZ - minorR;
            let rl = length(p.xz);
            let q = vec2<f32>(rl - majorR, p.y);
            let ql = length(q);
            if (!(rl > 1e-12) || !(ql > 1e-12)) { return vec4<f32>(0.0); }
            let radial = vec2<f32>(p.x, p.z) / rl * (q.x / ql);
            return vec4<f32>(radial.x, q.y / ql, radial.y, 1.0);
        }
        case PRIM_CAPSULE: {
            let r = min(halfExt.x, halfExt.y);
            let h = max(halfExt.z - r, 0.0);
            var pp = p;
            pp.z = pp.z - clamp(pp.z, -h, h);
            let l2 = dot(pp, pp);
            if (!(l2 > 1e-24)) { return vec4<f32>(0.0); }
            return vec4<f32>(pp * inverseSqrt(l2), 1.0);
        }
        default: {
            return vec4<f32>(0.0);
        }
    }
}
// [grad-walk:end]

// [analytic-normals:begin] — only `calcNormalFast` (the USE_ANALYTIC_NORMALS
// arm) calls these; a module with the const false carries none of them.
// Analytical normal functions for faster normal calculation on simple shapes.
// All return the raw (unnormalized) gradient of the SDF; caller normalizes.
// L2-profile only: L1/L3/L4/L8 profiles have different gradient shapes not
// handled here — caller must fall back to finite-diff in those cases.

fn sdSphereNormal(p: vec3<f32>) -> vec3<f32> {
    // length(p) - r → gradient = p / length(p)
    return normalize(p);
}

// Rounded L2 box gradient. Works for rounding >= 0:
//   d(p) = min(max(q.x, q.y, q.z), 0) + length(max(q, 0)) - rounding
//   where q = |p| - b + rounding
// Exterior / rounded-edge region: gradient is radial in the max(q, 0) fan.
// Interior / pure-face region: gradient picks the dominant axis.
fn sdBoxNormal_L2(p: vec3<f32>, b: vec3<f32>, rounding: f32) -> vec3<f32> {
    let s = sign(p);
    let q = abs(p) - b + rounding;
    let qpos = max(q, vec3<f32>(0.0));
    let qposLen2 = dot(qpos, qpos);
    if (qposLen2 > 1e-12) {
        return s * qpos * inverseSqrt(qposLen2);
    }
    let mask = step(q.yzx, q.xyz) * step(q.zxy, q.xyz);
    return s * mask;
}

// Rounded L2 cylinder gradient. Works for rounding >= 0:
//   d(p) = min(max(dr, dz), 0) + length(max(vec2(dr, dz), 0)) - rounding
//   where dr = length(p.xy) - r + rounding, dz = |p.z| - h + rounding
// Exterior: gradient blends radial + axial by Lp-norm weight.
// Interior: picks side wall or cap face whichever is "closer" in the
// signed sense.
fn sdCylinderNormal_L2(p: vec3<f32>, r: f32, h: f32, rounding: f32) -> vec3<f32> {
    let r2d = length(p.xy);
    let d = vec2<f32>(r2d - r, abs(p.z) - h) + rounding;
    let dpos = max(d, vec2<f32>(0.0));
    let radial = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(p.xy / r2d, 0.0), r2d > 1e-6);
    let axial = vec3<f32>(0.0, 0.0, sign(p.z));
    let dposLen2 = dot(dpos, dpos);
    if (dposLen2 > 1e-12) {
        let invLen = inverseSqrt(dposLen2);
        return radial * (dpos.x * invLen) + axial * (dpos.y * invLen);
    }
    return select(axial, radial, d.x > d.y);
}

// Evaluate analytical normal for primitive. Returns vec3(0) if the
// primitive type is not supported and caller should fall back to FD.
// Caller must have already verified L2 profile + no chamferSmooth, which
// this function assumes for box/cylinder.
fn evalPrimitiveNormal(pType: i32, p: vec3<f32>, halfExt: vec3<f32>, rounding: f32) -> vec3<f32> {
    let pTypeU = u32(pType);
    switch (pTypeU) {
        case PRIM_SPHERE: {
            return sdSphereNormal(p);
        }
        case PRIM_BOX: {
            return sdBoxNormal_L2(p, halfExt, rounding);
        }
        case PRIM_CYLINDER: {
            let r = min(halfExt.x, halfExt.y);
            return sdCylinderNormal_L2(p, r, halfExt.z, rounding);
        }
        case PRIM_TORUS: {
            // Torus SDF ignores the rounding param (uses minor radius as
            // the "rounding"), so gradient is closed-form regardless of
            // the user's rounding value.
            let maxXZ = min(halfExt.x, halfExt.z);
            let minorR = min(halfExt.y, maxXZ * 0.5);
            let majorR = maxXZ - minorR;
            let q = vec2<f32>(length(p.xz) - majorR, p.y);
            var n: vec3<f32>;
            n.y = q.y;
            let rLen = length(p.xz);
            if (rLen > 0.0001) {
                n.x = q.x * p.x / rLen;
                n.z = q.x * p.z / rLen;
            } else {
                n.x = 1.0;
                n.z = 0.0;
            }
            return normalize(n);
        }
        case PRIM_CAPSULE: {
            let r = min(halfExt.x, halfExt.y);
            let h = max(halfExt.z - r, 0.0);
            var cp = p;
            cp.z = cp.z - clamp(cp.z, -h, h);
            return normalize(cp);
        }
        default: {
            return vec3<f32>(0.0);
        }
    }
}
// [analytic-normals:end] — the analytic primitive normals
