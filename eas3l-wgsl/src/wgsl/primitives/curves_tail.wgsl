// [curve-axis:begin] — the curve family (`PrimAxes::curve`), as all of curves.wgsl.

// [grad-walk:begin] — the SHADE walk's gradient channel (texture_helpers/vm.wgsl):
// a curve-family SDF called with `wantGrad` leaves its gradient at the local
// point here, or `vmCurveGradBad` set where it has no rule.
var<private> vmCurveGrad: vec3<f32> = vec3<f32>(0.0);
var<private> vmCurveGradBad: bool = false;
// The outline walk's 2D gradient (`sdCurveFaces2D`).
var<private> vmCurveGrad2D: vec2<f32> = vec2<f32>(0.0);

// `v / |v|`, or zero for a zero vector (the caller marks that inexact).
fn vmUnit3(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0), v * inverseSqrt(l2), l2 > 1e-24);
}
// [grad-walk:end]

// The extruded outline (CURVE / NGON / TEXT) and the turned profile
// (CURVE_REVOLVE) are both the rounded-outline walk with a tail: `d2d` is
// `sdCurveFaces2D` at the prim's 2D point. `evalBasePrim` makes that ONE call
// for the family and hands the distance to the tail — a second call site
// would inline the walk a second time into every copy of `evalBasePrim`, and
// merely carried code costs the march (see curve_faces_single.wgsl).

// PRIM_CURVE / NGON / TEXT — the outline at `p.xy`, extruded along Z.
fn sdCurveFaces(d2d: f32, pz: f32, halfExt: vec3<f32>, rounding: f32, roundingType: f32,
    chamferSmooth: f32) -> f32 {
    if (d2d >= 1e29) { return 1e10; }
    // [edge-profile-axis:begin]
    // The cap's profile is left pending for `evalBasePrim` (analytic.wgsl).
    if (rounding >= 0.0001 && isEdgeProfile(roundingType)) {
        edgePendEnd(d2d, abs(pz) - halfExt.z, rounding, roundingType, chamferSmooth, vec2<f32>(1.0));
        return 0.0;
    }
    return extrude2DTail(d2d, pz, halfExt.z, rounding, roundingType, chamferSmooth);
    // [edge-profile-axis:end]
    // [lean-edge-profile:begin]
    return extrude2DWithRounding(d2d, pz, halfExt.z, rounding, roundingType, chamferSmooth);
    // [lean-edge-profile:end]
}

// [taper-axis:begin]
// PRIM_CURVE / NGON / TEXT with the Field's own Taper. A Scale (taper above
// 0): the walk's `d2d` was read in the slice's base frame (`taperSlice`
// scale `tz`, evalBasePrim); scale it back, extrude as `sdCurveFaces` does,
// and correct the field by `taperLipschitz` (the outline's radius about its
// centre is at most the half-diagonal of its box). A Draft (taper below 0:
// minus the tangent of its angle, a Text's or an Outline's; `tz` is 1): every
// wall moves in by that tangent per unit of height above the bottom, the
// field corrected by `taperLipschitz` of the tangent (the cap roll's rim
// asks for more than the walls' slope alone). Mirror of
// sdf::primitives::sd_curve_faces_tapered.
fn sdTaperedFacesTail(d2d: f32, tz: f32, pz: f32, halfExt: vec3<f32>, taper: f32,
    rounding: f32, roundingType: f32, chamferSmooth: f32) -> f32 {
    if (d2d >= 1e29) { return 1e10; }
    let draft = max(-taper, 0.0);
    let m = select(taper * length(halfExt.xy) / max(2.0 * halfExt.z, 1e-6), draft, taper < 0.0);
    let lift = clamp(pz + halfExt.z, 0.0, 2.0 * halfExt.z);
    // [edge-profile-axis:begin]
    if (rounding >= 0.0001 && isEdgeProfile(roundingType)) {
        edgePendEnd(d2d * tz + draft * lift, abs(pz) - halfExt.z, rounding, roundingType, chamferSmooth,
            vec2<f32>(taperLipschitz(m), 1.0));
        return 0.0;
    }
    return extrude2DTail(d2d * tz + draft * lift, pz, halfExt.z, rounding, roundingType,
        chamferSmooth) * taperLipschitz(m);
    // [edge-profile-axis:end]
    // [lean-edge-profile:begin]
    return extrude2DWithRounding(d2d * tz + draft * lift, pz, halfExt.z, rounding, roundingType,
        chamferSmooth) * taperLipschitz(m);
    // [lean-edge-profile:end]
}
// [taper-axis:end]

// ----------------------------------------------------------------------------
// PRIM_CURVE_REVOLVE — a 2D profile turned round the local Z axis: the SAME
// rows as PRIM_CURVE, read at (distance from the axis, height) =
// `(length(p.xy), p.z)`. `scene::curve::revolve_buffer` builds them — the
// profile as arcs and straight runs, closed round the FAR side of the axis
// where it closes along it — so a point inside the solid measures to the
// surface, never to the axis: turning a stretch of the axis sweeps no
// surface. 1-Lipschitz (the fold is, the walk is, the wedge planes are, and
// so is the rounding of the edges between them: see `roundMax`).
//
// `rounding` is the Lathe's Side Rounding: it rounds the edges a partial
// turn's cut makes — each flat cut face against the turned surface, and the
// edge the two faces share on the axis while they bound a convex wedge. It
// does nothing to the profile and nothing at a full turn; at 0 the field is
// bit for bit `max(profile, wedge)`.
// `notch` is the rounding of that edge PAST half a turn, where the faces meet
// in a notch (0 = sharp). The builder gives it — the prim's `chamferSmooth`
// slot, `scene::curve::revolve_notch_rounding` — because only a solid has an
// edge there: a profile that stays off the axis has none.
// Byte-mirror of armesher_core::sd_curve_revolve (pinned by vm_parity).
// ----------------------------------------------------------------------------

// The larger of two distances, with the edge between their surfaces rounded
// by `rho`: `max(a, b)` wherever they differ by `rho` or more, and in between
// the function whose zero set is the quarter circle of radius `rho` tangent
// to both surfaces. Its two partial derivatives are never negative and add
// up to 1, so for ANY two 1-Lipschitz fields it is 1-Lipschitz, whatever the
// angle between their gradients; and it is never below `max(a, b)`.
// Mirror of sdf::primitives::round_max.
fn roundMax(a: f32, b: f32, rho: f32) -> f32 {
    let s = a - b;
    if (abs(s) >= rho) {
        return max(a, b);
    }
    return 0.5 * (a + b) + rho - sqrt(0.5 * rho * rho - 0.25 * s * s);
}

fn sdCurveRevolve(d2d: f32, p: vec3<f32>, angle: f32, rounding: f32, notch: f32) -> f32 {
    // Zero sweep = no solid.  Without this, angle -> 0 leaves a
    // degenerate zero-thickness sheet that sphere-tracing grazes —
    // sparkles instead of a clean disappearance.
    if (angle < 1e-3 || d2d >= 1e29) {
        return 1e10;
    }

    if (angle >= 6.2831) {
        return d2d;
    }

    // Partial angle — ONE-SIDED lathe sweep: keep azimuth in [0, angle].
    // The sweep STARTS at the profile half-plane (azimuth 0 — where the
    // drawn curve lives) and opens toward prim +Y (= minus the profile
    // plane's normal; reversing the curve direction reverses the sweep
    // side).  Cut faces: start plane at azimuth 0 (dStart = -y) and end
    // plane at azimuth `angle`.  Convex wedge (angle <= 180°):
    // intersection of the half-spaces (max).  Reflex (angle > 180°):
    // their UNION (min) — max there shrinks the kept wedge back down
    // (270° rendered as 90°).  At exactly 180° both faces coincide, so
    // the branch switch is continuous.
    let sinA = sin(angle);
    let cosA = cos(angle);
    let dStart = -p.y;
    let dEnd = -p.x * sinA + p.y * cosA;
    let reflex = angle > 3.1415927;
    let dWedge = select(max(dStart, dEnd), min(dStart, dEnd), reflex);
    if (rounding <= 0.0) {
        return max(d2d, dWedge);
    }

    // Side rounding. REFLEX: the faces meet in a notch, and what is cut away
    // is a convex slot with its corner on the axis. Every rounding here
    // shrinks to nothing over the last 30 degrees before a full turn
    // (REVOLVE_SIDE_FADE), so a slot a hair wide leaves no groove to vanish
    // at the snap to full. The wedge is measured exactly here: behind the
    // notch, where neither face is nearer than the axis, `min` of the two
    // planes is the distance to a plane's extension through the solid, which
    // the rounding would take for a face; there the distance is to the axis
    // (`length(p.xy)`). With a `notch` rounding the slot's corner is rounded
    // (the slot moved in by a radius and grown back by it — the convex case
    // seen from the other side) and the solid is what that leaves: behind
    // the notch the distance is to the moved slot's corner, less the radius.
    // The radius mirrors the convex one: `notch` while the SLOT is a right
    // angle or wider, `notch * tan(slot / 2)` below.
    // CONVEX: the wedge is rounded along the axis first, exactly: beyond the
    // corner of the wedge moved in by its radius the distance is to that
    // corner. The radius is `rounding` from a right angle up and `rounding *
    // tan(angle / 2)` below it, so the fillet never reaches further along a
    // face than the rounding. The wedge's own frame (x along its bisector, y
    // across it, folded) is used UNNORMALISED — `cs` is the bisector scaled
    // by twice the larger of half the angle's sine and cosine, which puts
    // that corner at `2 * rounding` — so a sample outside the corner's reach
    // costs products, sums and one comparison, and only beyond the corner a
    // root and a division or two.
    var wedge = dWedge;
    var rho = rounding;
    if (reflex) {
        // Behind the notch: the cone about the kept side's bisector, in the
        // unnormalised frame of the convex branch — from the axis, or from
        // the corner of the slot moved in by the notch's radius, which sits
        // `2 * notch` down that frame's x.
        let far = cosA >= 0.0;
        let cs = select(vec2<f32>(min(sinA, 0.0), 1.0 - cosA), vec2<f32>(-(1.0 + cosA), -sinA), far);
        let fade = min((6.2831855 - angle) / 0.5235988, 1.0);
        let held = max(notch, 0.0) * fade;
        let x = p.x * cs.x + p.y * cs.y + 2.0 * held;
        let y = abs(p.y * cs.x - p.x * cs.y);
        if (x * cs.x + y * cs.y < 0.0) {
            if (held > 0.0) {
                // (Never a division by zero: `cs.x` is at most -1 where it divides.)
                let radius = select(held, held * cs.y / max(-cs.x, 1.0), far);
                wedge = radius - sqrt((x * x + y * y) / dot(cs, cs));
            } else {
                wedge = -length(p.xy);
            }
        }
        rho = rounding * fade;
    } else {
        // (`sinA` is never negative here but for the rounding of pi itself.)
        let acute = cosA >= 0.0;
        let cs = select(vec2<f32>(max(sinA, 0.0), 1.0 - cosA), vec2<f32>(1.0 + cosA, sinA), acute);
        let x = p.x * cs.x + p.y * cs.y - 2.0 * rounding;
        let y = abs(p.y * cs.x - p.x * cs.y);
        if (x * cs.x + y * cs.y < 0.0) {
            // (Never a division by zero: `cs.x` is at least 1 where it divides.)
            let radius = select(rounding, rounding * cs.y / max(cs.x, 1.0), acute);
            wedge = sqrt((x * x + y * y) / dot(cs, cs)) - radius;
        }
    }

    // The rims: the profile's gradient and a cut face's are square to each
    // other only ON the face, so the rounding is the one that is 1-Lipschitz
    // at any angle.
    return roundMax(d2d, wedge, rho);
}

// [grad-walk:begin] — the SHADE walk's gradient channel (texture_helpers/vm.wgsl).
// The two tails' gradients from the outline walk's (`g2`, the gradient of
// `d2d` in the walk's 2D point), as (g, 1) at the local point, or w = 0 where
// they have no rule.

// The extrude tail (extrude2DWithRounding): the 2D profile rule of the
// cylinder (eval.wgsl sdCylinderGrad) on (d2d + r, |z| - h + r).
fn sdCurveFacesGrad(d2d: f32, g2: vec2<f32>, pz: f32, halfExt: vec3<f32>, rounding: f32,
    roundingType: f32, chamferSmooth: f32) -> vec4<f32> {
    if (d2d >= 1e29) {
        return vec4<f32>(0.0);
    }
    // [edge-profile-axis:begin]
    if (rounding >= 0.0001 && isEdgeProfile(roundingType)) {
        let dual = edgeProfileMinDual(-d2d, -(abs(pz) - halfExt.z), rounding, roundingType, chamferSmooth);
        return vec4<f32>(g2 * dual.y, (1.0 - dual.y) * select(-1.0, 1.0, pz >= 0.0), 1.0);
    }
    // [edge-profile-axis:end]
    let dXy = d2d + rounding;
    let dZ = abs(pz) - halfExt.z + rounding;
    let dpos = max(vec2<f32>(dXy, dZ), vec2<f32>(0.0));
    var w: vec2<f32>;
    if (!(max(dpos.x, dpos.y) > 0.0)) {
        w = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), dXy > dZ);
    } else if (!(roundingType > 1.5) && !(roundingType < 0.5)) {
        w = roundedChamfer2DGrad(dpos, rounding, chamferSmooth);
    } else {
        w = lpNormGrad3(vec3<f32>(dpos, 0.0), roundingType).xy;
    }
    return vec4<f32>(g2 * w.x, w.y * select(-1.0, 1.0, pz >= 0.0), 1.0);
}

// The turned profile (sdCurveRevolve) at a full turn, or a partial one
// without Side Rounding (the larger of the profile and the wedge's planes);
// the rounded rims have no rule. `g2` is along (distance from the axis, z).
fn sdCurveRevolveGrad(d2d: f32, g2: vec2<f32>, p: vec3<f32>, angle: f32, rounding: f32) -> vec4<f32> {
    if (angle < 1e-3 || d2d >= 1e29) {
        return vec4<f32>(0.0);
    }
    let r = length(p.xy);
    var gProfile = vec3<f32>(0.0, 0.0, g2.y);
    if (r > 1e-12) {
        gProfile = vec3<f32>(p.xy / r * g2.x, g2.y);
    } else if (g2.x != 0.0) {
        return vec4<f32>(0.0);
    }
    if (angle >= 6.2831) {
        return vec4<f32>(gProfile, 1.0);
    }
    if (rounding > 0.0) {
        return vec4<f32>(0.0);
    }
    let sinA = sin(angle);
    let cosA = cos(angle);
    let dStart = -p.y;
    let dEnd = -p.x * sinA + p.y * cosA;
    let reflex = angle > 3.1415927;
    let startWins = select(dStart >= dEnd, dStart <= dEnd, reflex);
    let dWedge = select(max(dStart, dEnd), min(dStart, dEnd), reflex);
    let gWedge = select(vec3<f32>(-sinA, cosA, 0.0), vec3<f32>(0.0, -1.0, 0.0), startWins);
    return vec4<f32>(select(gWedge, gProfile, d2d >= dWedge), 1.0);
}
// [grad-walk:end]

// ----------------------------------------------------------------------------
// PRIM_CURVE_TUBE — the swept-sphere tube: the union of the spheres centred on
// the cubic-Bezier path with the path's radius, `min over t of |p - C(t)| -
// R(t)`. A min of sphere distances is the exact distance outside the tube and
// 1-Lipschitz everywhere, so the field carries no safety factor. Byte-mirror
// of armesher_core::sd_curve_tube (pinned by vm_parity).
//
// `scene::curve::tube` packs the rows (positions centred on the prim's
// bbox_center; radii relative, `radius` = tube_radius multiplies them here):
//   0                     (nPieces, nGroups, groupSize, rmax)    header
//   then 2 rows per group (lo.xyz, 0) (hi.xyz, 0)                group box
//     the FIRST group's lo row ends in the self-blend strength (0 = none;
//     negative on a loop, which has no end spheres); its hi row's spare
//     slot is the builder's note for whoever boxes the tube, not read here
//   then 5 rows per piece
//     +0 (P0.xyz, dev)    dev  = how far the piece strays from its chord
//     +1 (e.xyz,  rmax)   e    = P3 - P0; rmax = largest radius on the piece
//     +2 (c1.xyz, r0)     C(t) = P0 + t(c1 + t(c2 + t c3)), c3 = e - c1 - c2
//     +3 (c2.xyz, r1)     R(t) = r0 + t(r1 + t(r2 + t r3))
//     +4 (r2, r3, mark, rmin)   mark = varies + 2 * self-blend nodes
// Every piece is "tame" (it turns under 45 degrees and its control legs are
// alike), so its closest point is a few Newton steps from the chord
// projection — no seed scan.
// ----------------------------------------------------------------------------
const TUBE_GROUP_ROWS: i32 = 2;
const TUBE_PIECE_ROWS: i32 = 5;
// The builder's largest group (`group_size` clamps to 32).
const TUBE_MAX_GROUP: i32 = 32;
// A Newton step is taken only where the function is this convex relative to
// the squared speed.
const TUBE_CONVEX_MIN: f32 = 1e-4;
// The cone shift's slope clamp: past it the spheres nest and the minimum runs
// to the fat end.
const TUBE_SLOPE_MAX: f32 = 0.98;
// The self blend leaves ln N alone up to X0 — a straight run reads 0, the
// inside of a bend at three times the tube's radius 0.2 — eases in over
// RAMP, and from there follows it one for one. A crease is born reading
// about ln 1.65 (the flat valley of a bend just folding, at the builder's
// strength) and reads more as it deepens: always past the ramp, which is
// what cancels it whole.
const TUBE_BLEND_X0: f32 = 0.2;
const TUBE_BLEND_RAMP: f32 = 0.25;
// How round the corner is where a node's weight stops following its valley
// and takes a straight run's instead (as a share of a straight run's).
const TUBE_BLEND_FLAT: f32 = 0.2;
// A node this many of its own reaches above the nearest sphere adds nothing:
// its weight is exp(-x) - exp(-REACH), which runs out there without a step.
const TUBE_BLEND_REACH: f32 = 8.0;
// The blend lowers the field by at most CAP reaches. It is worked out within
// FAR reaches of the surface; beyond, the field is the plain walk less that
// most — eased in from NEAR — so a far sample never reads MORE than its
// distance to the blended surface (the bake prunes on that) and costs
// nothing extra.
const TUBE_BLEND_CAP: f32 = 1.0;
const TUBE_BLEND_NEAR: f32 = 1.5;
const TUBE_BLEND_FAR: f32 = 5.0;
// The builder's most nodes on one piece.
const TUBE_BLEND_NODES: i32 = 32;

fn _tubeOffset(q: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>, t: f32) -> vec3<f32> {
    return q - t * (c1 + t * (c2 + t * c3));
}

fn _tubeRadius(r: vec4<f32>, t: f32) -> f32 {
    return max(r.x + t * (r.y + t * (r.z + t * r.w)), 0.0);
}

fn _tubeValue(q: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>, r: vec4<f32>,
    radius: f32, t: f32) -> f32 {
    return length(_tubeOffset(q, c1, c2, c3, t)) - radius * _tubeRadius(r, t);
}

// Distance from p to the group box at rows `row` / `row + 1` (0 inside).
fn _tubeBoxDist(p: vec3<f32>, row: i32) -> f32 {
    let lo = getCurveVert(row).xyz;
    let hi = getCurveVert(row + 1).xyz;
    return length(max(max(lo - p, p - hi), vec3<f32>(0.0)));
}

// `|p - C(t)| - radius * R(t)` minimised over one tame piece. `q` is the
// sample relative to the piece's P0, `e` its chord, `t0` the chord
// projection. The two ends are candidates outright (and, where the radius
// varies, starts); the interior candidate takes a fixed number of clamped
// steps:
//   1. the closest point, Newton on the polynomial |q - C(t)|^2;
//   2. the cone shift — on a straight run with a linear radius the sphere
//      that touches q sits y + x m / sqrt(1 - m^2) along the path from C(t)
//      (y / x the sample's axial / radial offsets, m the radius slope);
//   3. against three interior seeds (far from a swelling piece the two can
//      sit in different valleys), then Newton on |q - C(t)| - radius R(t),
//      each step bounded by a halving stride and kept only if it lowers the
//      value.
//
// With the gradient channel it also leaves the gradient of the value it returns
// in `vmCurveGrad`: the unit offset from the winning sphere's centre C(t), at
// fixed t (the closest-point solve makes the value stationary in t, or t sits
// on an end).
// [grad-walk:begin]
fn _tubePiece(q: vec3<f32>, e: vec3<f32>, t0: f32, c1: vec3<f32>, c2: vec3<f32>,
    r: vec4<f32>, varies: bool, radius: f32, wantGrad: bool) -> f32 {
// [grad-walk:end]
// [lean-grad:begin]
fn _tubePiece(q: vec3<f32>, e: vec3<f32>, t0: f32, c1: vec3<f32>, c2: vec3<f32>,
    r: vec4<f32>, varies: bool, radius: f32) -> f32 {
// [lean-grad:end]
    let c3 = e - c1 - c2;
    var t = t0;
    // The closest point: one step more when the radius is constant — there
    // it IS the answer.
    let footSteps = select(3, 2, varies);
    for (var k: i32 = 0; k < footSteps; k = k + 1) {
        let d = _tubeOffset(q, c1, c2, c3, t);
        let v1 = c1 + t * (2.0 * c2 + 3.0 * t * c3);
        let v2 = 2.0 * c2 + 6.0 * t * c3;
        let vv = dot(v1, v1);
        let den = vv - dot(d, v2);
        if (den > TUBE_CONVEX_MIN * vv) {
            t = clamp(t + dot(d, v1) / den, 0.0, 1.0);
        }
    }
    let end0 = length(q) - radius * _tubeRadius(r, 0.0);
    let end1 = length(q - e) - radius * _tubeRadius(r, 1.0);
    if (!varies) {
        // [grad-walk:begin]
        if (wantGrad) {
            let mid = _tubeValue(q, c1, c2, c3, r, radius, t);
            var tw = t;
            if (min(end0, end1) < mid) {
                tw = select(1.0, 0.0, end0 <= end1);
            }
            vmCurveGrad = vmUnit3(_tubeOffset(q, c1, c2, c3, tw));
        }
        // [grad-walk:end]
        return min(_tubeValue(q, c1, c2, c3, r, radius, t), min(end0, end1));
    }
    var seed = 0.0;
    {
        let d0 = _tubeOffset(q, c1, c2, c3, t);
        let v0 = c1 + t * (2.0 * c2 + 3.0 * t * c3);
        let speed = sqrt(max(dot(v0, v0), 1e-24));
        let y = dot(d0, v0) / speed;
        let x = sqrt(max(dot(d0, d0) - y * y, 0.0));
        let m = clamp(radius * (r.y + t * (2.0 * r.z + 3.0 * t * r.w)) / speed,
            -TUBE_SLOPE_MAX, TUBE_SLOPE_MAX);
        t = clamp(t + (y + x * m / sqrt(1.0 - m * m)) / speed, 0.0, 1.0);
        // The best start of six: the cone-shifted closest point, three
        // interior seeds and the two ends (a minimum just inside an end is
        // nearer the end than any seed).
        seed = _tubeValue(q, c1, c2, c3, r, radius, t);
        for (var k: i32 = 1; k <= 3; k = k + 1) {
            let s = 0.25 * f32(k);
            let hs = _tubeValue(q, c1, c2, c3, r, radius, s);
            if (hs < seed) { seed = hs; t = s; }
        }
        if (end0 < seed) { seed = end0; t = 0.0; }
        if (end1 < seed) { seed = end1; t = 1.0; }
        var stride = 0.125;
        for (var k: i32 = 0; k < 3; k = k + 1) {
            let d = _tubeOffset(q, c1, c2, c3, t);
            let v1 = c1 + t * (2.0 * c2 + 3.0 * t * c3);
            let v2 = 2.0 * c2 + 6.0 * t * c3;
            let dist = max(length(d), 1e-12);
            let a = dot(d, v1);
            let vv = dot(v1, v1);
            let rd = r.y + t * (2.0 * r.z + 3.0 * t * r.w);
            let rdd = 2.0 * r.z + 6.0 * t * r.w;
            // h(t) = dist - radius * R(t); h1 = dist * h', h2 = dist * h''.
            let h1 = -a - radius * rd * dist;
            let h2 = vv - dot(d, v2) - a * a / (dist * dist) - radius * rdd * dist;
            var step = -stride;
            if (h2 > TUBE_CONVEX_MIN * vv) {
                step = clamp(-h1 / h2, -stride, stride);
            } else if (h1 < 0.0) {
                step = stride;
            }
            let next = clamp(t + step, 0.0, 1.0);
            let hn = _tubeValue(q, c1, c2, c3, r, radius, next);
            if (hn < seed) { seed = hn; t = next; }
            stride = stride * 0.5;
        }
    }
    // [grad-walk:begin]
    if (wantGrad) {
        vmCurveGrad = vmUnit3(_tubeOffset(q, c1, c2, c3, t));
    }
    // [grad-walk:end]
    return seed;
}

// How far the tube's smooth union with ITSELF lowers the exact value `best`
// at p (0 where one stretch of the path is plainly the nearest). N counts
// the separate stretches of the path that are nearly as close as the closest
// sphere:
//   N = sum over nodes of  sqrt(f'' / (2 pi k)) exp(-(f - best) / k) dt
//       f = dist - R,  k = strength * R,  f'' = its second derivative along
//       the piece at the node (the piece solve's h2 / dist)
// Along one stretch f is a valley best + f'' (t - t*)^2 / 2 and the sum is
// that bell's integral: 1 — except that f'' never counts for less than a
// straight run's, so a valley flatter than that (the inside of a bend) reads
// more than 1, more the nearer the bend is to folding. Two stretches that
// tie read at least 2, and an open end's sphere counts as one more. The
// field drops by k psi(ln N): the log-sum-exp smooth union of the stretches,
// in which the kink of `best` across a crease cancels. Nodes are midpoints
// in each marked piece's own parameter.
fn _tubeBlend(p: vec3<f32>, radius: f32, best: f32, signedStrength: f32, padAll: f32,
    nPieces: i32, nGroups: i32, groupSize: i32, groupBase: i32, pieceBase: i32) -> f32 {
    // The strength's sign says whether the path has ends (a loop has none).
    let open = signedStrength > 0.0;
    let strength = abs(signedStrength);
    let kMax = strength * padAll;
    if (kMax <= 0.0) { return 0.0; }
    let cap = TUBE_BLEND_CAP * kMax;
    let near = TUBE_BLEND_NEAR * kMax;
    let far = TUBE_BLEND_FAR * kMax;
    if (best >= far) { return cap; }
    let u = clamp((best - near) / (far - near), 0.0, 1.0);
    let floorDrop = cap * u * u * (3.0 - 2.0 * u);
    let reach = best + TUBE_BLEND_REACH * kMax;
    var sum = 0.0;
    var sumK = 0.0;
    for (var g: i32 = 0; g < nGroups && g < i32(MAX_CURVE_VERTS); g = g + 1) {
        if (_tubeBoxDist(p, groupBase + TUBE_GROUP_ROWS * g) - padAll > reach) {
            continue;
        }
        let first = g * groupSize;
        let last = min(first + groupSize, nPieces);
        for (var i: i32 = first; i < last && i < first + TUBE_MAX_GROUP; i = i + 1) {
            let b = pieceBase + TUBE_PIECE_ROWS * i;
            let a4 = getCurveVert(b + 4);
            let nodes = floor(0.5 * a4.z);
            if (nodes < 1.0) { continue; }
            let a0 = getCurveVert(b);
            let a1 = getCurveVert(b + 1);
            let q = p - a0.xyz;
            let e = a1.xyz;
            let t0 = clamp(dot(q, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            if (length(q - e * t0) - a0.w - radius * a1.w > reach) {
                continue;
            }
            let a2 = getCurveVert(b + 2);
            let a3 = getCurveVert(b + 3);
            let c1 = a2.xyz;
            let c2 = a3.xyz;
            let c3 = e - c1 - c2;
            let r = vec4<f32>(a2.w, a3.w, a4.x, a4.y);
            // An open path's two end spheres.
            if (open && (i == 0 || i + 1 == nPieces)) {
                var dEnd = q;
                var rel = r.x;
                if (i != 0) {
                    dEnd = q - e;
                    rel = r.x + r.y + r.z + r.w;
                }
                let radEnd = radius * max(rel, 0.0);
                let kEnd = strength * radEnd;
                if (kEnd > 1e-6 * kMax) {
                    let xEnd = (length(dEnd) - radEnd - best) / kEnd;
                    if (xEnd < TUBE_BLEND_REACH) {
                        let termEnd = exp(-xEnd) - exp(-TUBE_BLEND_REACH);
                        sum = sum + termEnd;
                        sumK = sumK + termEnd * kEnd;
                    }
                }
            }
            let count = min(i32(nodes), TUBE_BLEND_NODES);
            for (var m: i32 = 0; m < count; m = m + 1) {
                let t = (f32(m) + 0.5) / nodes;
                let d = _tubeOffset(q, c1, c2, c3, t);
                let rad = radius * _tubeRadius(r, t);
                let k = strength * rad;
                // Too thin to blend (a radius tapering to nothing), or out
                // of reach — most nodes are, and go on the squared distance.
                let dd = dot(d, d);
                let limit = best + rad + TUBE_BLEND_REACH * k;
                if (k <= 1e-6 * kMax || limit <= 0.0 || dd > limit * limit) { continue; }
                let dist = sqrt(dd);
                let x = (dist - rad - best) / k;
                let v1 = c1 + t * (2.0 * c2 + 3.0 * t * c3);
                let v2 = 2.0 * c2 + 6.0 * t * c3;
                // dist * f'' in the piece's parameter, as in the piece solve;
                // deep inside the tube the bell keeps the width it has at
                // half the radius.
                let along = dot(d, v1);
                let vv = dot(v1, v1);
                let wide = max(dist, 0.5 * rad);
                let rdd = 2.0 * r.z + 6.0 * t * r.w;
                let h2 = vv - dot(d, v2) - along * along / (wide * wide) - radius * rdd * wide;
                // The larger of the node's own valley and a straight run's
                // (vv), the corner between the two rounded off.
                let flat = TUBE_BLEND_FLAT * vv;
                let sharp = 0.5 * (h2 + vv + sqrt((h2 - vv) * (h2 - vv) + flat * flat));
                let term = sqrt(sharp / (6.283185307179586 * k * wide)) / nodes
                    * (exp(-x) - exp(-TUBE_BLEND_REACH));
                sum = sum + term;
                sumK = sumK + term * k;
            }
        }
    }
    if (sum <= 0.0) { return floorDrop; }
    let x = log(sum) - TUBE_BLEND_X0;
    var y = 0.0;
    if (x > TUBE_BLEND_RAMP) {
        y = x - 0.5 * TUBE_BLEND_RAMP;
    } else if (x > 0.0) {
        y = x * x / (2.0 * TUBE_BLEND_RAMP);
    }
    // [field-tape:begin]
    // The zero-y branch's mathematical result is already floorDrop. New
    // admitted tapes avoid an irrelevant possibly overflowing quotient
    // (Inf*0 would otherwise poison it after signed quadrature roundoff).
    if (fieldTapeOn && y == 0.0) { return floorDrop; }
    // [field-tape:end]
    return max(min(sumK / sum * y, cap), floorDrop);
}

// The walk visits the group whose box is nearest first, so the running best
// is already the neighbourhood's value when the other groups are tested.
// Inside a group a first sweep takes each piece's capsule UPPER bound and a
// second solves only the pieces whose capsule LOWER bound still beats it —
// one or two near a tube, whatever its length. Every bound is exact, so the
// result is the full minimum — lowered by _tubeBlend where the builder marked
// the tube as meeting itself (the first group row's spare slot).
//
// With the gradient channel (`wantGrad`) it leaves the gradient of the value
// it returns in `vmCurveGrad` — the winning piece's or capsule bound's — or
// `vmCurveGradBad` set where the tube's smooth union with itself lowers the
// value (no rule for the blend: finite differences take it).
// [grad-walk:begin]
fn sdCurveTube(p: vec3<f32>, radius: f32, vertStart: i32, vertCount: i32, wantGrad: bool) -> f32 {
    if (wantGrad) {
        vmCurveGrad = vec3<f32>(0.0);
        vmCurveGradBad = true;
    }
// [grad-walk:end]
// [lean-grad:begin]
fn sdCurveTube(p: vec3<f32>, radius: f32, vertStart: i32, vertCount: i32) -> f32 {
// [lean-grad:end]
    if (vertCount < 1 + TUBE_GROUP_ROWS + TUBE_PIECE_ROWS) { return 1e10; }
    let hdr = getCurveVert(vertStart);
    let nPieces = i32(hdr.x);
    let nGroups = i32(hdr.y);
    let groupSize = i32(hdr.z);
    let padAll = radius * hdr.w;
    let groupBase = vertStart + 1;
    let pieceBase = groupBase + TUBE_GROUP_ROWS * nGroups;
    if (nPieces < 1 || groupSize < 1
        || vertCount < 1 + TUBE_GROUP_ROWS * nGroups + TUBE_PIECE_ROWS * nPieces) {
        return 1e10;
    }

    var nearest: i32 = 0;
    var nearestD = 1e30;
    for (var g: i32 = 0; g < nGroups && g < i32(MAX_CURVE_VERTS); g = g + 1) {
        let d = _tubeBoxDist(p, groupBase + TUBE_GROUP_ROWS * g);
        if (d < nearestD) { nearestD = d; nearest = g; }
    }

    var best = 1e30;
    // [grad-walk:begin]
    var bestGrad = vec3<f32>(0.0);
    // [grad-walk:end]
    // nGroups + 1 turns: the nearest group, then every group in order (the
    // nearest one skipped the second time).
    for (var turn: i32 = 0; turn <= nGroups && turn <= i32(MAX_CURVE_VERTS); turn = turn + 1) {
        var g = turn - 1;
        if (turn == 0) {
            g = nearest;
        } else if (g == nearest
            || _tubeBoxDist(p, groupBase + TUBE_GROUP_ROWS * g) - padAll > best) {
            continue;
        }
        let first = g * groupSize;
        let last = min(first + groupSize, nPieces);
        for (var i: i32 = first; i < last && i < first + TUBE_MAX_GROUP; i = i + 1) {
            let b = pieceBase + TUBE_PIECE_ROWS * i;
            let a0 = getCurveVert(b);
            let e = getCurveVert(b + 1).xyz;
            let q = p - a0.xyz;
            let t0 = clamp(dot(q, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            // [grad-walk:begin]
            if (wantGrad) {
                // The capsule bound: the distance to the chord, plus constants.
                let ub = length(q - e * t0) + a0.w - radius * getCurveVert(b + 4).w;
                if (ub < best) { bestGrad = vmUnit3(q - e * t0); }
            }
            // [grad-walk:end]
            best = min(best, length(q - e * t0) + a0.w - radius * getCurveVert(b + 4).w);
        }
        for (var i: i32 = first; i < last && i < first + TUBE_MAX_GROUP; i = i + 1) {
            let b = pieceBase + TUBE_PIECE_ROWS * i;
            let a0 = getCurveVert(b);
            let a1 = getCurveVert(b + 1);
            let q = p - a0.xyz;
            let e = a1.xyz;
            let t0 = clamp(dot(q, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            if (length(q - e * t0) - a0.w - radius * a1.w > best) {
                continue;
            }
            let a2 = getCurveVert(b + 2);
            let a3 = getCurveVert(b + 3);
            let a4 = getCurveVert(b + 4);
            // The mark is varies + 2 * nodes.
            // [grad-walk:begin]
            let d = _tubePiece(q, e, t0, a2.xyz, a3.xyz, vec4<f32>(a2.w, a3.w, a4.x, a4.y),
                fract(0.5 * a4.z) > 0.25, radius, wantGrad);
            if (wantGrad && d < best) { bestGrad = vmCurveGrad; }
            // [grad-walk:end]
            // [lean-grad:begin]
            let d = _tubePiece(q, e, t0, a2.xyz, a3.xyz, vec4<f32>(a2.w, a3.w, a4.x, a4.y),
                fract(0.5 * a4.z) > 0.25, radius);
            // [lean-grad:end]
            best = min(best, d);
        }
    }
    let strength = getCurveVert(groupBase).w;
    // [grad-walk:begin]
    var blended = false;
    // [grad-walk:end]
    if (strength != 0.0) {
        // [grad-walk:begin]
        let drop = _tubeBlend(p, radius, best, strength, padAll, nPieces, nGroups,
            groupSize, groupBase, pieceBase);
        blended = drop != 0.0;
        best = best - drop;
        // [grad-walk:end]
        // [lean-grad:begin]
        best = best - _tubeBlend(p, radius, best, strength, padAll, nPieces, nGroups,
            groupSize, groupBase, pieceBase);
        // [lean-grad:end]
    }
    // [grad-walk:begin]
    if (wantGrad) {
        vmCurveGrad = bestGrad;
        vmCurveGradBad = blended || dot(bestGrad, bestGrad) < 0.25;
    }
    // [grad-walk:end]
    return best;
}

// ----------------------------------------------------------------------------
// PRIM_CURVE_RAIL — a closed section swept along a cubic-Bezier path: the
// UNION of the path's pieces, each the section carried along one piece and
// held between the two planes at its ends — the plane square to the path at a
// smooth joint, the bisector plane at a corner (a miter), a flat cap at an
// open path's end. Inside its planes a piece reads its plain section
// distance; past one, the larger of that and the distance to the plane.
// Neighbours share their plane, frame and section there, so the union has no
// sheet inside. Byte-mirror of armesher_core::sd_curve_rail (pinned by
// vm_parity); see that kernel's doc for why the value is scaled by `invLip`
// and bounded by the piece's tube.
//
// `scene::curve::rail` packs the rows (positions centred on the prim's
// bbox_center; scales and bounds relative, `radius` = tube_radius multiplies
// them here; twists in radians):
//   0                     (nPieces, nGroups, groupSize, boundMax)   header
//   1                     (nEdges, sides, invLip, centre)
//                         nEdges counts the edge ROWS: the straight edges,
//                         then two rows an arc (how many arcs: the fourth
//                         value of the first group's upper row)
//     sides is the lobe count, NEGATIVE without the mirror; centre the unit
//     section's distance at its own centre (negative: its depth)
//   then 1 row per edge   (a.xy, b.xy)   the unit section, one sector
//   then 2 rows per group (lo.xyz, 0) (hi.xyz, 0)                   group box
//   then 8 rows per piece
//     +0 (P0.xyz, dev)    dev  = how far the piece strays from its chord
//     +1 (e.xyz,  bound)  e    = P3 - P0; bound = the radius of the tube
//                         round the centre line that holds the piece
//     +2 (c1.xyz, s0)     C(t) = P0 + t(c1 + t(c2 + t c3)), c3 = e - c1 - c2
//     +3 (c2.xyz, s1)     S(t) = s0 + t(s1 + t(s2 + t s3))       the scale
//     +4 (s2, s3, w0, w1) W(t) = w0 + t(w1 + t(w2 + t w3))       the twist
//     +5 (w2, w3, ends, keep)  ends = start + 2 * end: 0 a joint, 1 a cap;
//                         keep = half the section's width when a point's
//                         scale moves the width alone (a Line), else 0
//     +6 (N0.xyz, 0)      the frame's normal at t = 0
//     +7 (h0.xy, h1.xy)   the joint plane's lean at the start / at the end
// ----------------------------------------------------------------------------
const RAIL_HEAD_ROWS: i32 = 2;
const RAIL_GROUP_ROWS: i32 = 2;
const RAIL_PIECE_ROWS: i32 = 8;
// The builder's largest group (`group_size` clamps to 32) and the most edges
// it packs for a sector (24 points of the line, run on into its neighbours:
// 74 — each of them a straight edge and, where the shape's rounding rounds
// its corner, an arc as well).
const RAIL_MAX_GROUP: i32 = 32;
const RAIL_MAX_EDGES: i32 = 160;
// A Newton step is taken only where the function is this convex relative to
// the squared speed (the tube's rule).
const RAIL_CONVEX_MIN: f32 = 1e-4;
// The thinnest a point's scale counts for.
const RAIL_SCALE_MIN: f32 = 1e-6;
// A miter sharper than this (the squared sine of half its turn: 60 degrees)
// has its tip cut square, RAIL_MITER_LIMIT section radii out from the corner.
const RAIL_MITER_SIN2: f32 = 0.75;
const RAIL_MITER_LIMIT: f32 = 2.0;
// How far off the surface the bounding tube's distance may take over from
// the scaled section, in piece bounds: the tube is `1 + RAIL_TUBE_PAD *
// (1 - invLip)` bounds wide (the CPU kernel's head says why).
const RAIL_TUBE_PAD: f32 = 0.25;
// Where the section starts handing over to the tube, in piece bounds: the
// tube's pad past the bound.
const RAIL_RAMP_FROM: f32 = 1.0 + RAIL_TUBE_PAD;
// [off-path-axis:begin] — a section off its path (`PrimAxes::off_path`): a
// module whose session never committed one carries none of it. It hands over
// under a ceiling (the CPU kernel's head says why): how much of the ceiling's
// last stretch, in piece bounds, is rounded into the tube's distance, and the
// width of the smooth min under it, as a share of what it mixes.
const RAIL_OFF_FOOT: f32 = 0.3;
const RAIL_OFF_BLEND: f32 = 0.25;
// [off-path-axis:end]

fn _railUnit(a: vec3<f32>) -> vec3<f32> {
    return a * (1.0 / max(length(a), 1e-12));
}

// How far `v` (from a point of a line) lies off that line, `dir` its unit
// direction: the length of what is left of `v` square to it (not the root of
// a difference of squares, which a point near the line cancels).
fn _railOffLine(v: vec3<f32>, dir: vec3<f32>) -> f32 {
    return length(v - dir * dot(v, dir));
}

// `normal` (square to the unit tangent `ta`) carried to the unit tangent
// `tb` by the rotation that takes one to the other.
fn _railCarry(normal: vec3<f32>, ta: vec3<f32>, tb: vec3<f32>) -> vec3<f32> {
    let k = dot(normal, tb) / max(1.0 + dot(ta, tb), 1e-6);
    return normal - k * (ta + tb);
}

// Signed distance to the unit section at `uv`, the section turned by `twist`.
// The sample is turned into the sector its angle falls in — with the mirror
// (sides > 0), folded across the lobe's axis too — and measured against the
// sector's edges; the sign is the parity of the edges the ray from the sample
// outward crosses (the origin's own ray starts along the sector's middle).
// The last 2 * nArcs rows are ARCS, two rows each: the chord (a.xy, b.xy) and
// (c.xy, r, 0), the minor arc from a to b round c. An arc's distance is the
// circle's between its two spokes and an end's past either; its crossings
// are its chord's, flipped for a sample in the lens between the two (the
// CPU kernel's `rail_section` says why). `slide` (the keep-height axis)
// narrows a section that keeps its height: in the section's own frame the
// sample's y becomes sign(y) * max(|y| + slide, 0), the sign of 0 being +.
fn _railSection(uv: vec2<f32>, twist: f32, sides: f32, edgeBase: i32, nEdges: i32,
    // [lean-keep-height:begin]
    nArcs: i32) -> f32 {
    // [lean-keep-height:end]
    // [keep-height-axis:begin]
    nArcs: i32, slide: f32) -> f32 {
    // [keep-height-axis:end]
    let mirror = sides > 0.0;
    let span = 6.283185307179586 / abs(sides);
    // [lean-keep-height:begin]
    let rr = dot(uv, uv);
    // [lean-keep-height:end]
    // [keep-height-axis:begin]
    var rr = dot(uv, uv);
    // [keep-height-axis:end]
    var phi = 0.0;
    if (rr > 1e-24) { phi = atan2(uv.y, uv.x) - twist; }
    var sector = floor(phi / span);
    if (mirror) { sector = floor(phi / span + 0.5); }
    let turn = twist + sector * span;
    let s = sin(turn);
    let c = cos(turn);
    let x = uv.x * c + uv.y * s;
    var y = uv.y * c - uv.x * s;
    // [keep-height-axis:begin]
    if (slide != 0.0) {
        // The parity ray runs from the centre through the sample where it
        // is now.
        y = select(-1.0, 1.0, y >= 0.0) * max(abs(y) + slide, 0.0);
        rr = x * x + y * y;
    }
    // [keep-height-axis:end]
    if (mirror) { y = abs(y); }
    var ray = vec2<f32>(x, y);
    if (rr <= 1e-24) {
        let mid = select(0.5 * span, 0.25 * span, mirror);
        ray = vec2<f32>(cos(mid), sin(mid));
    }
    let along = x * ray.x + y * ray.y;
    var best = 3.0e38;
    var inside = false;
    let nLines = max(nEdges - 2 * nArcs, 0);
    for (var k: i32 = 0; k < nLines + nArcs && k < RAIL_MAX_EDGES; k = k + 1) {
        let isArc = k >= nLines;
        let row = select(k, nLines + 2 * (k - nLines), isArc);
        let edge = getCurveVert(edgeBase + row);
        let a = edge.xy;
        let e = edge.zw - a;
        let pa = vec2<f32>(x, y) - a;
        if (isArc) {
            let arc = getCurveVert(edgeBase + row + 1);
            let v = vec2<f32>(x, y) - arc.xy;
            let u = a - arc.xy;
            let w = edge.zw - arc.xy;
            // Between the arc's two spokes the circle is the nearest of
            // it; past either, that end.
            let way = select(-1.0, 1.0, u.x * w.y - u.y * w.x >= 0.0);
            let vl = length(v);
            if (way * (u.x * v.y - u.y * v.x) >= 0.0 && way * (v.x * w.y - v.y * w.x) >= 0.0) {
                let dr = vl - arc.z;
                best = min(best, dr * dr);
            } else {
                let pb = vec2<f32>(x, y) - edge.zw;
                best = min(best, min(dot(pa, pa), dot(pb, pb)));
            }
            // The lens between the chord and the arc flips the side.
            if (vl < arc.z && (e.x * pa.y - e.y * pa.x) * (e.x * u.y - e.y * u.x) >= 0.0) {
                inside = !inside;
            }
        } else {
            let h = clamp(dot(pa, e) / max(dot(e, e), 1e-24), 0.0, 1.0);
            let d = pa - e * h;
            best = min(best, dot(d, d));
        }
        let sa = ray.x * a.y - ray.y * a.x;
        let sb = ray.x * edge.w - ray.y * edge.z;
        if ((sa > 0.0) != (sb > 0.0)) {
            let f = sa / (sa - sb);
            if ((a.x + f * e.x) * ray.x + (a.y + f * e.y) * ray.y > along) { inside = !inside; }
        }
    }
    let dist = sqrt(best);
    return select(dist, -dist, inside);
}

// A joint's plane at one end of a piece: `g` raised to the distance past it.
// `w` is the sample's distance past the end along the end's tangent, `uv` its
// place in the end's frame, `h` the plane's lean (zero at a smooth joint).
// Past the end on the piece's own side of a sharp miter the tip is cut
// square, `reach` out from the corner.
fn _railJoint(g: f32, w: f32, uv: vec2<f32>, h: vec2<f32>, reach: f32) -> f32 {
    let lean = uv.x * h.x + uv.y * h.y;
    let s2 = h.x * h.x + h.y * h.y;
    let c = sqrt(max(1.0 - s2, 0.0));
    var value = g;
    let past = w * c - lean;
    if (past > 0.0) { value = max(value, past); }
    if (s2 > RAIL_MITER_SIN2 && w > 0.0) {
        let s = sqrt(s2);
        value = max(value, w * s + lean / s * c - reach);
    }
    return value;
}

// One piece's value at the sample `q` (relative to the piece's P0; `e` its
// chord, `t0` the chord projection, `b` its first row, `bound` its tube's
// radius): the section at the closest point of the centre line, cut by the
// piece's two ends, scaled by `invLip` and bounded by the piece's tube, `fat`
// times its bound.
fn _railPiece(q: vec3<f32>, e: vec3<f32>, t0: f32, b: i32, bound: f32, radius: f32,
    rounding: f32, roundingType: f32, chamferSmooth: f32, sides: f32, invLip: f32,
    // [lean-off-path:begin]
    fat: f32, edgeBase: i32, nEdges: i32, nArcs: i32) -> f32 {
    // [lean-off-path:end]
    // [off-path-axis:begin] — `offPath`: the section lies off its path.
    fat: f32, edgeBase: i32, nEdges: i32, nArcs: i32, offPath: bool) -> f32 {
    // [off-path-axis:end]
    let a2 = getCurveVert(b + 2);
    let a3 = getCurveVert(b + 3);
    let c1 = a2.xyz;
    let c2 = a3.xyz;
    let c3 = e - c1 - c2;
    var t = t0;
    for (var k: i32 = 0; k < 3; k = k + 1) {
        let dk = q - t * (c1 + t * (c2 + t * c3));
        let v1k = c1 + t * (2.0 * c2 + 3.0 * t * c3);
        let v2k = 2.0 * c2 + 6.0 * t * c3;
        let vv = dot(v1k, v1k);
        let den = vv - dot(dk, v2k);
        if (den > RAIL_CONVEX_MIN * vv) {
            t = clamp(t + dot(dk, v1k) / den, 0.0, 1.0);
        }
    }
    let d = q - t * (c1 + t * (c2 + t * c3));
    let v1 = c1 + t * (2.0 * c2 + 3.0 * t * c3);
    let v2 = 2.0 * c2 + 6.0 * t * c3;
    let d1 = q - e;

    // Twice the piece's bound from its centre line and beyond, the section
    // is not read (see the last line): the value is the tube's, with the
    // piece's two ends as candidates — and past a flat cap the lid's.
    let tube = bound * fat;
    let far = min(dot(d, d), min(dot(q, q), dot(d1, d1)));

    // The two ends. `ends` is the start's kind plus twice the end's: 0 a
    // joint, 1 a flat cap. A cap holds the whole piece; a joint only cuts
    // what is past it.
    let a5 = getCurveVert(b + 5);
    let tng0 = _railUnit(c1);
    let ends = a5.z;
    let startCap = fract(0.5 * ends) > 0.25;
    let endCap = ends > 1.5;

    // Past a flat cap the tube's distance is short by a whole bound on the
    // axis: the lid. The piece lies behind the cap's plane and inside its
    // tube, so inside the cylinder round the end's tangent as wide as the
    // tube and what the centre line strays from that tangent (its control
    // points bound it). By the surface the lid reads as the section does,
    // scaled by `invLip`; from RAIL_TUBE_PAD bounds out it is the distance
    // less the tube's pad.
    var lid = -3.0e38;
    if (startCap) {
        let w = -dot(q, tng0);
        if (w > 0.0) {
            let stray = max(_railOffLine(e, tng0), _railOffLine((c2 + 2.0 * c1) / 3.0, tng0));
            lid = length(vec2<f32>(w, max(_railOffLine(q, tng0) - tube - stray, 0.0)));
        }
    }
    if (endCap) {
        let tngEnd = _railUnit(c1 + 2.0 * c2 + 3.0 * c3);
        let w = dot(d1, tngEnd);
        if (w > 0.0) {
            let stray = max(_railOffLine(e, tngEnd), _railOffLine(c1 / 3.0 - e, tngEnd));
            lid = max(lid, length(vec2<f32>(w, max(_railOffLine(d1, tngEnd) - tube - stray, 0.0))));
        }
    }
    lid = min(lid, max(lid * invLip, lid - (tube - bound)));
    let toLine = sqrt(far);
    let held = max(toLine - tube, lid);
    if (far >= 4.0 * bound * bound) {
        return held;
    }

    let a4 = getCurveVert(b + 4);
    let n0 = getCurveVert(b + 6).xyz;
    let lean = getCurveVert(b + 7);
    let tng = _railUnit(v1);
    let leaning0 = lean.x != 0.0 || lean.y != 0.0;
    let leaning1 = lean.z != 0.0 || lean.w != 0.0;
    var tng1 = tng;
    if (endCap || leaning1) {
        tng1 = _railUnit(c1 + 2.0 * c2 + 3.0 * c3);
    }
    let w0 = -dot(q, tng0);
    let w1 = dot(d1, tng1);

    // Past a smooth joint the sample is the neighbour's, which reads its
    // section with the scale and the twist carried on along the path. So
    // does this piece: `on` is how far past its end the sample's foot would
    // be on the piece's own cubic carried on — the Newton step the clamp
    // refused, with a bend's `1 - curvature * distance` in it as it is in
    // the neighbour's foot — held to the piece's bound along the path. Read
    // frozen at the end, a twisted rail's field had a crease along every
    // joint's plane.
    let vv = dot(v1, v1);
    let den = vv - dot(d, v2);
    var on = 0.0;
    if (den > RAIL_CONVEX_MIN * vv) {
        let reach = bound / max(sqrt(vv), 1e-12);
        let step = dot(d, v1) / den;
        if (!startCap && !leaning0 && t <= 0.0 && w0 > 0.0) { on = min(max(step, -reach), 0.0); }
        if (!endCap && !leaning1 && t >= 1.0 && w1 > 0.0) { on = max(min(step, reach), 0.0); }
    }

    // The frame at the foot, and the section there.
    let nrm = _railCarry(n0, tng0, tng);
    let bin = cross(tng, nrm);
    // [lean-keep-height:begin]
    let scale = radius * max(a2.w + t * (a3.w + t * (a4.x + t * a4.y))
        + on * (a3.w + t * (2.0 * a4.x + 3.0 * t * a4.y)), RAIL_SCALE_MIN);
    // [lean-keep-height:end]
    // [keep-height-axis:begin] — a section that keeps its height (`a5.w`,
    // half its width) is read at the tube radius, its width slid by the
    // scale; any other at the scale.
    let rel = max(a2.w + t * (a3.w + t * (a4.x + t * a4.y))
        + on * (a3.w + t * (2.0 * a4.x + 3.0 * t * a4.y)), RAIL_SCALE_MIN);
    let keep = a5.w;
    var scale = radius * rel;
    var slide = 0.0;
    if (keep > 0.0) {
        scale = radius;
        slide = keep * (1.0 - rel);
    }
    // [keep-height-axis:end]
    let twist = a4.z + t * (a4.w + t * (a5.x + t * a5.y))
        + on * (a4.w + t * (2.0 * a5.x + 3.0 * t * a5.y));
    // [lean-keep-height:begin]
    var g = scale * _railSection(vec2<f32>(dot(d, nrm), dot(d, bin)) / scale, twist, sides,
        edgeBase, nEdges, nArcs);
    // [lean-keep-height:end]
    // [keep-height-axis:begin]
    var g = scale * _railSection(vec2<f32>(dot(d, nrm), dot(d, bin)) / scale, twist, sides,
        edgeBase, nEdges, nArcs, slide);
    // [keep-height-axis:end]

    if (startCap || endCap) {
        // A cap's plane cuts a sample whose foot is short of that end only
        // from inside. The shared tail measures a slab |z| - h: the cap's
        // plane is its top face.
        var w = -3.0e38;
        if (startCap) { w = select(w0, min(w0, 0.0), t > 0.0); }
        if (endCap) { w = max(w, select(w1, min(w1, 0.0), t < 1.0)); }
        let h = 2.0 * bound;
        g = extrude2DWithRounding(g, max(w, -h) + h, h, rounding, roundingType, chamferSmooth);
    }
    if (!startCap) {
        if (leaning0) {
            let bin0 = cross(tng0, n0);
            // [lean-keep-height:begin]
            g = _railJoint(g, w0, vec2<f32>(dot(q, n0), dot(q, bin0)), lean.xy,
                RAIL_MITER_LIMIT * radius * max(a2.w, RAIL_SCALE_MIN));
            // [lean-keep-height:end]
            // [keep-height-axis:begin] — cut as far out as the section
            // reaches: a section radius at least when it keeps its height.
            let s0 = max(a2.w, RAIL_SCALE_MIN);
            g = _railJoint(g, w0, vec2<f32>(dot(q, n0), dot(q, bin0)), lean.xy,
                RAIL_MITER_LIMIT * radius * select(s0, max(s0, 1.0), keep > 0.0));
            // [keep-height-axis:end]
        } else if (t <= 0.0 && w0 > 0.0) {
            g = max(g, w0);
        }
    }
    if (!endCap) {
        if (leaning1) {
            let n1 = _railCarry(n0, tng0, tng1);
            let bin1 = cross(tng1, n1);
            // [lean-keep-height:begin]
            g = _railJoint(g, w1, vec2<f32>(dot(d1, n1), dot(d1, bin1)), lean.zw,
                RAIL_MITER_LIMIT * radius * max(a2.w + (a3.w + (a4.x + a4.y)), RAIL_SCALE_MIN));
            // [lean-keep-height:end]
            // [keep-height-axis:begin]
            let s1 = max(a2.w + (a3.w + (a4.x + a4.y)), RAIL_SCALE_MIN);
            g = _railJoint(g, w1, vec2<f32>(dot(d1, n1), dot(d1, bin1)), lean.zw,
                RAIL_MITER_LIMIT * radius * select(s1, max(s1, 1.0), keep > 0.0));
            // [keep-height-axis:end]
        } else if (t >= 1.0 && w1 > 0.0) {
            g = max(g, w1);
        }
    }
    // [off-path-axis:begin]
    // A section off its path hands over under the ceiling: the tube's
    // distance plus the smooth min of the section's excess over it and the
    // ceiling's, RAIL_OFF_BLEND of their sum wide; past a flat end the lid
    // holds it.
    if (offPath) {
        let tubeD = toLine - tube;
        let over = max(g * invLip - tubeD, 0.0);
        let left = 2.0 * bound - toLine;
        let foot = RAIL_OFF_FOOT * bound;
        var room = 2.0 * left - foot;
        if (left < foot) { room = left * left / foot; }
        let band = RAIL_OFF_BLEND * (over + room);
        let gap = abs(over - room);
        var soft = 0.0;
        if (gap < band) { soft = (band - gap) * (band - gap) / (4.0 * band); }
        return max(lid, tubeD + min(over, room) - soft);
    }
    // [off-path-axis:end]
    // The section hands over to the tube — or the lid — on a smooth ramp
    // from RAIL_RAMP_FROM bounds to two, where the two meet.
    return max(held, mix(g * invLip, held, smoothstep(RAIL_RAMP_FROM * bound, 2.0 * bound, toLine)));
}

// The walk is the tube's: the group whose box is nearest first, then inside a
// group each piece's capsule UPPER bound and a solve of only the pieces whose
// capsule LOWER bound still beats it. Both bounds hold for a piece's value as
// _railPiece returns it, so the result is the full minimum.
fn sdCurveRail(p: vec3<f32>, radius: f32, rounding: f32, roundingType: f32, chamferSmooth: f32,
    vertStart: i32, vertCount: i32) -> f32 {
    if (vertCount < RAIL_HEAD_ROWS + 1 + RAIL_GROUP_ROWS + RAIL_PIECE_ROWS) { return 1e10; }
    let hdr = getCurveVert(vertStart);
    let sec = getCurveVert(vertStart + 1);
    let nPieces = i32(hdr.x);
    let nGroups = i32(hdr.y);
    let groupSize = i32(hdr.z);
    let padAll = radius * hdr.w;
    let nEdges = i32(sec.x);
    let sides = sec.y;
    let invLip = sec.z;
    // How far a piece's value may read above its distance to the centre
    // line: how far OUTSIDE the section its own centre is.
    let slack = padAll * max(sec.w, 0.0);
    // [off-path-axis:begin]
    // Such a section's pieces hand over under the ceiling.
    let offPath = sec.w > 0.0;
    // [off-path-axis:end]
    // The tube a piece's value is held over, in bounds: what a piece and a
    // group are pruned on.
    let fat = 1.0 + RAIL_TUBE_PAD * max(1.0 - invLip, 0.0);
    let edgeBase = vertStart + RAIL_HEAD_ROWS;
    let groupBase = edgeBase + nEdges;
    let pieceBase = groupBase + RAIL_GROUP_ROWS * nGroups;
    if (nPieces < 1 || groupSize < 1 || nEdges < 1 || sides == 0.0
        || vertCount < RAIL_HEAD_ROWS + nEdges + RAIL_GROUP_ROWS * nGroups
            + RAIL_PIECE_ROWS * nPieces) {
        return 1e10;
    }
    // How many of the edges are arcs (two rows each, after the straight
    // ones): the fourth value of the first group's upper row.
    let nArcs = min(i32(max(getCurveVert(groupBase + 1).w, 0.0)), nEdges / 2);

    var nearest: i32 = 0;
    var nearestD = 1e30;
    for (var g: i32 = 0; g < nGroups && g < i32(MAX_CURVE_VERTS); g = g + 1) {
        let d = _tubeBoxDist(p, groupBase + RAIL_GROUP_ROWS * g);
        if (d < nearestD) { nearestD = d; nearest = g; }
    }

    var best = 1e30;
    // nGroups + 1 turns: the nearest group, then every group in order (the
    // nearest one skipped the second time).
    for (var turn: i32 = 0; turn <= nGroups && turn <= i32(MAX_CURVE_VERTS); turn = turn + 1) {
        var g = turn - 1;
        if (turn == 0) {
            g = nearest;
        } else if (g == nearest
            || _tubeBoxDist(p, groupBase + RAIL_GROUP_ROWS * g) - padAll * fat > best) {
            continue;
        }
        let first = g * groupSize;
        let last = min(first + groupSize, nPieces);
        for (var i: i32 = first; i < last && i < first + RAIL_MAX_GROUP; i = i + 1) {
            let b = pieceBase + RAIL_PIECE_ROWS * i;
            let a0 = getCurveVert(b);
            let e = getCurveVert(b + 1).xyz;
            let q = p - a0.xyz;
            let t0 = clamp(dot(q, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            best = min(best, length(q - e * t0) + a0.w + slack);
        }
        for (var i: i32 = first; i < last && i < first + RAIL_MAX_GROUP; i = i + 1) {
            let b = pieceBase + RAIL_PIECE_ROWS * i;
            let a0 = getCurveVert(b);
            let a1 = getCurveVert(b + 1);
            let q = p - a0.xyz;
            let e = a1.xyz;
            let t0 = clamp(dot(q, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            if (length(q - e * t0) - a0.w - radius * a1.w * fat > best) {
                continue;
            }
            // [lean-off-path:begin]
            best = min(best, _railPiece(q, e, t0, b, radius * a1.w, radius, rounding,
                roundingType, chamferSmooth, sides, invLip, fat, edgeBase, nEdges, nArcs));
            // [lean-off-path:end]
            // [off-path-axis:begin]
            best = min(best, _railPiece(q, e, t0, b, radius * a1.w, radius, rounding,
                roundingType, chamferSmooth, sides, invLip, fat, edgeBase, nEdges, nArcs,
                offPath));
            // [off-path-axis:end]
        }
    }
    return best;
}

// [curve-axis:end]
