// [box-taper-axis:begin]
// Box walls are tapered first; rounding reads their unit-normal distances.
// Round is an exact six-plane erosion followed by a sphere dilation. The
// remaining profiles retain Box's three-face algebra and a conservative
// continuous channel-Jacobian bound. No VM walk or per-scope state is added.

fn taperedBoxSliceDistance2(p: vec3<f32>, lo: vec2<f32>, hi: vec2<f32>,
    loSlope: vec2<f32>, hiSlope: vec2<f32>, z: f32) -> f32 {
    let lower = lo + loSlope * z;
    // Final-ULP crossings at a collapsed rectangle remain a point/segment.
    let upper = max(hi + hiSlope * z, lower);
    let delta = p - vec3<f32>(clamp(p.xy, lower, upper), z);
    return dot(delta, delta);
}

fn taperedBoxProfileChannels(d: vec3<f32>, r: f32, profile: f32, smoothR: f32) -> f32 {
    // [edge-profile-axis:begin]
    if (isEdgeProfile(profile)) {
        return max(edgeProfileMax(d.x, d.y, r, profile, smoothR),
            max(edgeProfileMax(d.y, d.z, r, profile, smoothR),
                edgeProfileMax(d.x, d.z, r, profile, smoothR)));
    }
    // [edge-profile-axis:end]
    let q = d + r;
    let interior = min(max(q.x, max(q.y, q.z)), 0.0);
    let e = max(q, vec3<f32>(0.0));
    if (profile > 3.5) {
        let e2 = e * e;
        let e4 = e2 * e2;
        return interior + sqrt(sqrt(sqrt(dot(e4, e4)))) - r;
    }
    if (profile > 2.5) {
        let e3 = e * e * e;
        return interior + pow(e3.x + e3.y + e3.z, 1.0 / 3.0) - r;
    }
    if (profile > 1.5) {
        let e2 = e * e;
        return interior + sqrt(sqrt(dot(e2, e2))) - r;
    }
    let a = min(e.x, min(e.y, e.z));
    let c = max(e.x, max(e.y, e.z));
    let m = e.x + e.y + e.z - a - c;
    let corner3 = (a + m + c) * CHAMFER_CORNER;
    if (smoothR < 0.001) {
        return interior + max(c, max((c + m) * INV_SQRT2, corner3)) - r;
    }
    if (smoothR >= r * 0.5) {
        return interior + length(e) - r;
    }
    let xy = (e.x + e.y) * INV_SQRT2;
    let yz = (e.y + e.z) * INV_SQRT2;
    let xz = (e.x + e.z) * INV_SQRT2;
    let edge2 = smax(xy, smax(yz, xz, smoothR), smoothR);
    let exterior = smax(c, smax(edge2, corner3, smoothR), smoothR);
    return interior + exterior - r;
}

// data = (s0,k,ox,oy), s(z)=s0+k*z. Coordinates are cyclic about axis:
// x=(axis+1)%3, y=(axis+2)%3, z=axis. The taper origin can lie off-center.
// Scale is positive throughout the original Box's axial interval.
fn sdTaperedBox(p: vec3<f32>, halfExt: vec3<f32>, rounding: f32,
    profile: f32, smoothR: f32, axis: i32, data: vec4<f32>) -> f32 {
    let s0 = data.x;
    let k = data.y;
    if (k == 0.0 && s0 == 1.0) {
        return sdBox(p, halfExt, rounding, profile, smoothR);
    }
    let zAxis = clamp(axis, 0, 2);
    let xAxis = (zAxis + 1) % 3;
    let yAxis = (zAxis + 2) % 3;
    let point = vec3<f32>(p[xAxis], p[yAxis], p[zAxis]);
    let h = vec3<f32>(halfExt[xAxis], halfExt[yAxis], halfExt[zAxis]);
    let origin = data.zw;
    let lo = origin * (1.0 - s0) - h.xy * s0;
    let hi = origin * (1.0 - s0) + h.xy * s0;
    let loSlope = (-h.xy - origin) * k;
    let hiSlope = (h.xy - origin) * k;
    let loLen = sqrt(vec2<f32>(1.0) + loSlope * loSlope);
    let hiLen = sqrt(vec2<f32>(1.0) + hiSlope * hiSlope);
    let pairRadius = 2.0 * h.xy / (loLen + hiLen);
    let qRadius = min(pairRadius.x, pairRadius.y);
    let inradius = min(h.z, qRadius * (s0 + abs(k) * h.z) / (1.0 + qRadius * abs(k)));
    var r = min(rounding, max(inradius, 0.0));
    if (rounding < 0.0001) { r = 0.0; }
    let side = max((lo + loSlope * point.z - point.xy) / loLen,
        (point.xy - hi - hiSlope * point.z) / hiLen);
    let d = vec3<f32>(side, abs(point.z) - h.z);
    if (rounding >= 0.0001 && profile >= 0.5) {
        // Gershgorin: the Gram-matrix row sums are <= 1+zx+zy. This tends
        // continuously to one as taper vanishes and does not move zeros.
        let axial = max(abs(loSlope) / loLen, abs(hiSlope) / hiLen);
        return taperedBoxProfileChannels(d, r, profile, smoothR)
            / sqrt(1.0 + axial.x + axial.y);
    }
    let inner = max(d.x, max(d.y, d.z)) + r;
    if (inner <= 0.0) { return inner - r; }

    let innerLo = lo + r * loLen;
    let innerHi = hi - r * hiLen;
    var lower = -h.z + r;
    var upper = h.z - r;
    let width = 2.0 * h.xy * s0 - r * (loLen + hiLen);
    let widthSlope = 2.0 * h.xy * k;
    for (var a = 0; a < 2; a = a + 1) {
        if (widthSlope[a] > 0.0) { lower = max(lower, -width[a] / widthSlope[a]); }
        else if (widthSlope[a] < 0.0) { upper = min(upper, -width[a] / widthSlope[a]); }
    }
    upper = max(upper, lower);
    var best = taperedBoxSliceDistance2(point, innerLo, innerHi, loSlope, hiSlope,
        clamp(point.z, lower, upper));
    let sx = vec3<f32>(0.0, loSlope.x, hiSlope.x);
    let sy = vec3<f32>(0.0, loSlope.y, hiSlope.y);
    let dx = vec3<f32>(0.0, point.x - innerLo.x, point.x - innerHi.x);
    let dy = vec3<f32>(0.0, point.y - innerLo.y, point.y - innerHi.y);
    // The closest slice point is left/inside/right on each transverse axis.
    // Evaluate all nine quadratic stationary states against the real slice.
    // Invalid-state candidates cannot undercut its true minimum.
    for (var ix = 0; ix < 3; ix = ix + 1) {
        for (var iy = 0; iy < 3; iy = iy + 1) {
            if (ix == 0 && iy == 0) { continue; }
            let z = clamp((point.z + sx[ix] * dx[ix] + sy[iy] * dy[iy])
                / (1.0 + sx[ix] * sx[ix] + sy[iy] * sy[iy]), lower, upper);
            best = min(best, taperedBoxSliceDistance2(point, innerLo, innerHi, loSlope, hiSlope, z));
        }
    }
    return sqrt(best) - r;
}
// [box-taper-axis:end]
