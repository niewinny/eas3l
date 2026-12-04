// [profile-program:begin]
// Version1 rows come from an immutable ProfileRowsReceipt. These helpers
// require later range/domain/accuracy admission; they do not establish it.
// No extra field walk or resource binding is introduced.

fn vmProfileLength(v: vec2<f32>) -> f32 {
    let scale = max(abs(v.x), abs(v.y));
    // A nonzero subnormal divisor may flush AFTER a zero-only guard.
    // Query admission must charge this omitted tiny norm.
    if (scale < bitcast<f32>(0x00800000u)) { return 0.0; }
    let u = v / scale;
    return sqrt(u.x * u.x + u.y * u.y) * scale;
}

fn vmProfileCross(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// [sketch-vertex-cache:begin]
// Invalidated on each Boundary entry: base and vertex directory stay constant
// throughout that nonrecursive walk. Each fragment owns its own decoded value.
var<private> sketchVertexIndex: i32;
var<private> sketchVertexValue: vec2<f32>;
// [sketch-vertex-cache:end]
fn vmProfileVertex(base: i32, vertices: i32, index: i32) -> vec2<f32> {
    // [sketch-vertex-cache:begin]
    if (index == sketchVertexIndex) { return sketchVertexValue; }
    sketchVertexIndex = index;
    // [sketch-vertex-cache:end]
    let vertex = getCurveVert(base + vertices + index);
    // [sketch-vertex-cache:begin]
    if (vertex.x == 0.0) { sketchVertexValue = vertex.yz; }
    // [sketch-vertex-cache:end]
    if (vertex.x == 0.0) { return vertex.yz; }
    let arc = base + i32(vertex.y);
    let circle = getCurveVert(arc);
    let directions = getCurveVert(arc + 1);
    var direction = directions.xy;
    if (vertex.z != 0.0) { direction = directions.zw; }
    // This exact source order defines EVERY shared endpoint use. At least
    // one direction component is +/-1; never normalize an authored point.
    let squared = direction.x * direction.x + direction.y * direction.y;
    let norm = sqrt(squared);
    let product = circle.z * direction;
    let radial = product / norm;
    // [sketch-vertex-cache:begin]
    sketchVertexValue = circle.xy + radial;
    // [sketch-vertex-cache:end]
    return circle.xy + radial;
}

fn vmProfileLineDistance(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let delta = b - a;
    let scale = max(abs(delta.x), abs(delta.y));
    // Explicit join/connector vertices may coincide after arithmetic.
    // Admission separately proves the declared accuracy of that case.
    if (scale < bitcast<f32>(0x00800000u)) { return vmProfileLength(p - a); }
    let direction = delta / scale;
    let q = p - a;
    let projected = dot(q, direction) / dot(direction, direction);
    let along = clamp(projected, 0.0, scale);
    return vmProfileLength(q - along * direction);
}

fn vmProfileLineCrossing(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    let delta = b - a;
    let q = p - a;
    let ds = max(abs(delta.x), abs(delta.y));
    let qs = max(abs(q.x), abs(q.y));
    if (ds < bitcast<f32>(0x00800000u) || qs < bitcast<f32>(0x00800000u)) { return false; }
    let side = vmProfileCross(delta / ds, q / qs);
    if (a.y < b.y) { return side > 0.0; }
    return side < 0.0;
}

fn vmProfileArcDistance(
    p: vec2<f32>, circle: vec4<f32>, directions: vec4<f32>,
    a: vec2<f32>, b: vec2<f32>,
) -> f32 {
    let q = p - circle.xy;
    let endpoints = min(vmProfileLength(p - a), vmProfileLength(p - b));
    let scale = max(abs(q.x), abs(q.y));
    if (scale < bitcast<f32>(0x00800000u)) { return min(endpoints, circle.z); }
    let direction = q / scale;
    let afterStart = circle.w * vmProfileCross(directions.xy, direction);
    let beforeEnd = circle.w * vmProfileCross(direction, directions.zw);
    if (afterStart >= 0.0 && beforeEnd >= 0.0) {
        return min(endpoints, abs(vmProfileLength(q) - circle.z));
    }
    return endpoints;
}

fn vmProfileBoundary(base: i32, data: i32, p: vec2<f32>) -> f32 {
    // [sketch-vertex-cache:begin]
    sketchVertexIndex = -1;
    // [sketch-vertex-cache:end]
    let header = getCurveVert(base + data);
    let vertices = i32(getCurveVert(base + data + 1).y);
    // [profile-loop-cull:begin]
    let loopCullHeader = getCurveVert(base + data + 1);
    let loopCullBoxes = i32(loopCullHeader.w);
    var loopCullGuard = 0.0;
    // The power-of-two guard stays normal; unsafe ranges retain the old scan.
    // Keeping both coordinates and geometry below MAX/16 also keeps all
    // interval additions finite. The initial MAX nearest never skips.
    let loopCullLimit = bitcast<f32>(0x7f7fffffu) / 16.0;
    if (loopCullBoxes > 0 && abs(p.x) < loopCullLimit && abs(p.y) < loopCullLimit) {
        let magnitude = max(max(abs(p.x), abs(p.y)), loopCullHeader.z);
        let guard = magnitude * 0.000030517578125; // 256 * f32 epsilon.
        if (magnitude < loopCullLimit && guard >= bitcast<f32>(0x00800000u)) {
            loopCullGuard = guard;
        }
    }
    // [profile-loop-cull:end]
    // [sketch-display:begin]
    let sketchHeader = getCurveVert(base + data + 1);
    let sketchColourBase = i32(sketchHeader.z);
    let sketchBoxes = i32(sketchHeader.w);
    // [sketch-display:end]
    let loopDirectory = i32(header.z);
    let spanDirectory = i32(header.w);
    var nearest = bitcast<f32>(0x7f7fffffu);
    var winding = 0;
    for (var loopIndex = 0; loopIndex < i32(header.x); loopIndex = loopIndex + 1) {
        let loopRange = getCurveVert(base + loopDirectory + loopIndex);
        let first = i32(loopRange.x);
        let end = first + i32(loopRange.y);
        // [profile-loop-cull:begin]
        if (loopCullGuard > 0.0 && nearest < loopCullLimit) {
            let loopBox = getCurveVert(base + loopCullBoxes + loopIndex);
            let reach = nearest + loopCullGuard;
            // Y outside the padded endpoints makes every existing rising /
            // falling test false, so its winding contribution is EXACTLY zero.
            // Do not use X alone or a squared distance (inf >= inf can lie).
            if (p.y + reach < loopBox.y || p.y - reach > loopBox.w) {
                continue;
            }
        }
        // [profile-loop-cull:end]
        // [sketch-display:begin]
        // Nothing in this run can be nearer than what was found, and p is outside its box. Wholly
        // to the right of p its spans cross p's row by what its two ends say, elsewhere not at all.
        let sketchBox = getCurveVert(base + sketchBoxes + loopIndex);
        let sketchOutside = max(max(sketchBox.xy - p, p - sketchBox.zw), vec2<f32>(0.0));
        // A line on top may lie along the nearest one, a hair farther: a run holding it stays.
        var sketchReach = nearest;
        if (sketchAnyOnTop) { sketchReach = nearest + sketchTie(p); }
        if (dot(sketchOutside, sketchOutside) >= sketchReach * sketchReach
            && (p.x < sketchBox.x || p.x >= sketchBox.z
                || p.y < sketchBox.y || p.y >= sketchBox.w)) {
            if (p.x < sketchBox.x) {
                if (loopRange.z <= p.y && p.y < loopRange.w) { winding = winding + 1; }
                else if (loopRange.w <= p.y && p.y < loopRange.z) { winding = winding - 1; }
            }
            continue;
        }
        // [sketch-display:end]
        for (var span = first; span < end; span = span + 1) {
            let entry = getCurveVert(base + spanDirectory + span);
            let offset = i32(entry.y);
            let row = getCurveVert(base + offset);
            var endpoints = row.xy;
            if (entry.x != 0.0) {
                endpoints = getCurveVert(base + offset + 2).xy;
            }
            let a = vmProfileVertex(base, vertices, i32(endpoints.x));
            let b = vmProfileVertex(base, vertices, i32(endpoints.y));
            let rising = a.y <= p.y && p.y < b.y;
            let falling = b.y <= p.y && p.y < a.y;
            var crosses = false;
            if (entry.x == 0.0) {
                nearest = min(nearest, vmProfileLineDistance(p, a, b));
                if (rising || falling) {
                    crosses = vmProfileLineCrossing(p, a, b);
                }
            } else {
                let directions = getCurveVert(base + offset + 1);
                nearest = min(nearest, vmProfileArcDistance(p, row, directions, a, b));
                if (rising || falling) {
                    let branch = getCurveVert(base + offset + 2).z;
                    let h = (p.y - row.y) / row.z;
                    let root = row.z * sqrt(max(0.0, (1.0 - h) * (1.0 + h)));
                    crosses = row.x + branch * root > p.x;
                }
            }
            if (crosses) {
                if (rising) { winding = winding + 1; }
                else { winding = winding - 1; }
            }
            // [sketch-display:begin]
            // The nearest span takes the pixel. Where a line on top, a selected one, lies along
            // one that is not, the one on top takes it, so the selection shows.
            let sketchCandidate = sketchColourBase + span;
            var sketchCandidatePriority = 0;
            if (sketchAnyOnTop) { sketchCandidatePriority = sketchMarked(sketchCandidate); }
            var sketchTake = false;
            if (sketchAnyOnTop && sketchCandidatePriority != sketchPriority) {
                var own = 0.0;
                if (entry.x == 0.0) {
                    own = vmProfileLineDistance(p, a, b);
                } else {
                    own = vmProfileArcDistance(p, row, getCurveVert(base + offset + 1), a, b);
                }
                let tie = sketchTie(p);
                sketchTake = own < sketchNearest - tie || (own <= sketchNearest + tie && sketchCandidatePriority > sketchPriority);
                sketchNearest = min(sketchNearest, own);
                if (sketchTake) { sketchPriority = sketchCandidatePriority; }
            } else if (nearest < sketchNearest) {
                sketchNearest = nearest;
                sketchTake = true;
            }
            if (sketchTake) {
                sketchSpan = sketchCandidate;
                if (entry.x == 0.0) {
                    sketchNormal = vec2<f32>(a.y - b.y, b.x - a.x);
                } else {
                    sketchNormal = p - row.xy;
                }
            }
            // [sketch-display:end]
        }
    }
    if (winding != 0 || nearest == 0.0) { return -nearest; }
    return nearest;
}

fn vmProfileLeaf(base: i32, leaf: i32, p: vec2<f32>) -> f32 {
    let header = getCurveVert(base);
    let directory = getCurveVert(base + i32(header.z) + leaf);
    let data = i32(directory.y);
    if (directory.x == 3.0) { return vmProfileBoundary(base, data, p); }
    let row = getCurveVert(base + data);
    let q = p - row.xy;
    if (directory.x == 0.0) { return vmProfileLength(q) - row.z; }
    if (directory.x == 1.0) {
        let v = abs(q) - row.zw;
        return vmProfileLength(max(v, vec2<f32>(0.0))) + min(max(v.x, v.y), 0.0);
    }
    return dot(q, row.zw) / vmProfileLength(row.zw);
}

fn vmProfileSmoothMin(a: f32, b: f32, width: f32) -> f32 {
    if (width == 0.0) { return min(a, b); }
    // Every positive admitted encoded width is meaningful. No old 1e-4 floor.
    let h = max(width - abs(a - b), 0.0) / width;
    return min(a, b) - 0.25 * width * h * h;
}

fn vmProfileCombine(kind: i32, a: f32, b: f32, width: f32) -> f32 {
    switch kind {
        case 0: { return min(a, b); }
        case 1: { return max(a, -b); }
        case 2: { return max(a, b); }
        case 3: { return vmProfileSmoothMin(a, b, width); }
        case 4: { return -vmProfileSmoothMin(-a, b, width); }
        default: { return -vmProfileSmoothMin(-a, -b, width); }
    }
}

// [profile-lift:begin] — a solid's lift of the field: the VM's, never the sketch display's
// (`source::sketch_display` cuts it; that module has no shape helpers to shape a rim with).
// `profile`/`smoothR`: the rims' Chisel edge profile and its Smooth, from the lift
// instruction. Round (0) is the reference slab; any other is easel-sdf's
// `extrude_2d_with_rounding`, which curves.wgsl carries only with a curve shape.
fn vmProfileLift(base: i32, phi: f32, z: f32, profile: f32, smoothR: f32) -> f32 {
    let slab = getCurveVert(base + 1);
    if (profile != 0.0) {
        return vmProfileShapedRims(phi, z - slab.y - slab.x / 2.0, slab.x / 2.0, slab.z, profile, smoothR);
    }
    let a = phi + slab.z;
    let b = abs(z - slab.y - slab.x / 2.0) - slab.x / 2.0 + slab.z;
    return vmProfileLength(max(vec2<f32>(a, b), vec2<f32>(0.0)))
        + min(max(a, b), 0.0) - slab.z;
}

fn vmProfileShapedRims(d2d: f32, pz: f32, h: f32, rounding: f32, profile: f32, smoothR: f32) -> f32 {
    // [edge-profile-axis:begin]
    if (rounding >= 0.0001 && isEdgeProfile(profile)) {
        return edgeProfileMax(d2d, abs(pz) - h, rounding, profile, smoothR);
    }
    // [edge-profile-axis:end]
    let dXy = d2d + rounding;
    let dZ = abs(pz) - h + rounding;
    let interior = min(max(dXy, dZ), 0.0);
    let dpx = max(dXy, 0.0);
    let dpy = max(dZ, 0.0);
    if (profile > 3.5) {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return interior + sqrt(sqrt(sqrt(x4 * x4 + y4 * y4))) - rounding;
    }
    if (profile > 2.5) {
        return interior + pow(dpx * dpx * dpx + dpy * dpy * dpy, 1.0 / 3.0) - rounding;
    }
    if (profile > 1.5) {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return interior + sqrt(sqrt(x2 * x2 + y2 * y2)) - rounding;
    }
    return interior + sdRoundedChamfer2D(vec2<f32>(dpx, dpy), rounding, smoothR) - rounding;
}
// [profile-lift:end]
// [profile-program:end]
