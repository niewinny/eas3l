// [curve-axis:begin] — the curve family (`PrimAxes::curve`), as all of curves.wgsl.
// ----------------------------------------------------------------------------
// The rounded-polygon walk, MULTI-contour arm (PRIM_TEXT) — composed in place
// of curve_faces_single.wgsl once the scene holds a text prim (the `text` prim
// axis, `shaders::PrimAxes`); CURVE / NGON then walk it too, as one contour.
// See the layout comment in curves.wgsl. Composed between curves.wgsl and
// curves_tail.wgsl (define before use).
// ----------------------------------------------------------------------------

// With the gradient channel (`wantGrad`) it also leaves the gradient of the
// value it returns in `vmCurveGrad2D` — the winning piece's: a face's normal
// (or the unit offset from its nearest end), an arc's radial direction, a
// blend corner's smax partials with its two attenuations' — signed as the
// value is (the confident sign, or the winding's).
// [grad-walk:begin]
fn sdCurveFaces2D(p: vec2<f32>, vertStart: i32, vertCount: i32, wantGrad: bool) -> f32 {
// [grad-walk:end]
// [lean-grad:begin]
fn sdCurveFaces2D(p: vec2<f32>, vertStart: i32, vertCount: i32) -> f32 {
// [lean-grad:end]
    if (vertCount < 4) { return 1e30; }
    let end = vertStart + vertCount;
    // The FIRST contour's validity is the single-contour contract (1e30 for a
    // malformed / empty buffer), unchanged.
    let n0 = i32(max(getCurveVert(vertStart).x, 0.0));
    if (n0 < 3 || (1 + 3 * n0) > vertCount || n0 > i32(MAX_CURVE_VERTS)) { return 1e30; }

    // Pass 1 — headers only: `upper` = min over the contours carrying a
    // bounding circle (hdr.w > 0) of |p - c| + r. Each such contour has a face
    // candidate no farther than that, so a contour whose circle lies entirely
    // beyond `upper` cannot win — nor flip the parity (p is outside it). Exact
    // for corner kinds 0/1 (all TEXT emits); the builder writes r = 0 (never
    // cull) for a contour carrying a plane-blend corner. Lockstep with the CPU
    // sd_curve_faces_2d. Data-driven trip counts under a static bound.
    var upper = 1e30;
    var cursor = vertStart;
    for (var ci = 0; ci < i32(MAX_CURVE_VERTS); ci = ci + 1) {
        if (cursor >= end) { break; }
        let hdr = getCurveVert(cursor);
        let n = i32(max(hdr.x, 0.0));
        if (n < 3 || cursor + 1 + 3 * n > end) { break; }
        if (hdr.w > 0.0) {
            upper = min(upper, length(p - hdr.yz) + hdr.w);
        }
        cursor = cursor + 1 + 3 * n;
    }

    // Pass 2 — the pieces. ONE nearest piece across every contour: the
    // nearest piece of any contour carries the sign (holes are packed
    // clockwise, so their pieces read "outside"). Piece i's face ends at the
    // NEXT row's Tprev, and that row is piece i+1's own first row: read once
    // and carried (the last piece wraps to the contour's row 0). A lone
    // contour walks exactly as the single-contour arm.
    var bestAbs = 1e30;
    var bestSigned = 0.0;
    var haveSigned = false;
    // [grad-walk:begin]
    // The gradients of `bestAbs` and of `bestSigned`.
    var gAbs = vec2<f32>(0.0);
    var gSigned = vec2<f32>(0.0);
    // [grad-walk:end]
    cursor = vertStart;
    for (var ci = 0; ci < i32(MAX_CURVE_VERTS); ci = ci + 1) {
        if (cursor >= end) { break; }
        let hdr = getCurveVert(cursor);
        let n = i32(max(hdr.x, 0.0));
        if (n < 3 || cursor + 1 + 3 * n > end) { break; }
        let next = cursor + 1 + 3 * n;
        if (hdr.w > 0.0 && length(p - hdr.yz) - hdr.w > upper) {
            cursor = next;
            continue;
        }

        var s0 = getCurveVert(cursor + 1);
        for (var i = 0; i < n; i = i + 1) {
            let base = cursor + 1 + 3 * i;
            let s1 = getCurveVert(base + 1);
            let s2 = getCurveVert(base + 2);
            let s0Next = getCurveVert(select(base + 3, cursor + 1, i + 1 == n));
            let tnext = s0.zw;
            let o = s1.xy;
            let r = s1.z;
            let s = s1.w;
            let amd = s2.xy;
            let cosHalf = s2.z;
            let cornerKind = s2.w;
            let tprevNext = s0Next.xy;

            // Straight face Tnext_i -> Tprev_{i+1} (clamped; degenerate -> point).
            let d = tprevNext - tnext;
            let l2 = dot(d, d);
            if (l2 > 1e-18) {
                let t = clamp(dot(p - tnext, d) / l2, 0.0, 1.0);
                let c = tnext + t * d;
                let dist = length(p - c);
                if (dist < bestAbs) {
                    bestAbs = dist;
                    // [grad-walk:begin]
                    if (wantGrad) { gAbs = (p - c) / max(dist, 1e-30); }
                    // [grad-walk:end]
                    if (t > 0.0 && t < 1.0) {
                        let nl = sqrt(l2);
                        bestSigned = dot(p - c, vec2<f32>(d.y / nl, -d.x / nl));
                        haveSigned = true;
                        // [grad-walk:begin]
                        if (wantGrad) { gSigned = vec2<f32>(d.y / nl, -d.x / nl); }
                        // [grad-walk:end]
                    } else {
                        haveSigned = false;
                    }
                }
            } else {
                let dist = length(p - tnext);
                if (dist < bestAbs) {
                    bestAbs = dist;
                    // [grad-walk:begin]
                    if (wantGrad) { gAbs = (p - tnext) / max(dist, 1e-30); }
                    // [grad-walk:end]
                    haveSigned = false;
                }
            }

            if (cornerKind > 2.5) {
                // PLANE-BLEND profile corner (kind 3/4/5 = sharp/soft/tight): ONE
                // analytic C1 smax fillet of the two edge planes, gated to the
                // corner's wedge. Gradient = convex mix of the two unit edge
                // normals -> exactly 1-Lipschitz at ANY angle; outside the blend
                // band the value EQUALS the edge planes (= the faces), so the
                // seam is exact. The blend width k is PRECOMPUTED by the builder
                // into this row's first slot (amd/cosHalf unused for this kind);
                // the wedge test is two cross products against na/nb — same
                // boundary rays, no sqrt. Reflex = the complement's convex
                // corner, negated by the reflex sign s. Lockstep with the CPU
                // sd_curve_faces_2d.
                if (r > 1e-9) {
                    let k = amd.x; // slot 3i+3.x = blend width for kind > 2.5
                    let tprev = s0.xy;
                    let na = (tprev - o) / r;
                    let nb = (tnext - o) / r;
                    let dv = p - o;
                    let w = na.x * nb.y - na.y * nb.x;
                    let c1 = na.x * dv.y - na.y * dv.x;
                    let c2 = dv.x * nb.y - dv.y * nb.x;
                    if (c1 * w >= 0.0 && c2 * w >= 0.0) {
                        let ea = dot(p - tprev, na);
                        let eb = dot(p - tnext, nb);
                        // Attenuated smax (lockstep with sd_curve_faces_2d): the
                        // smoothing delta `smax - max` (<= k/4) IS the fillet
                        // near the zero level, but it stays active along the
                        // whole bisector band at ANY depth — deep it inflates
                        // the field, and wherever still nonzero on the gate
                        // boundary it lands as a hard jump smooth booleans and
                        // the cap roll consume. Two attenuations, both exact-1
                        // over the zero level: depth (|max| in [k/2, 2k] fades
                        // to pure plane-max) and gate proximity (c1/c2 ARE the
                        // perpendicular ray distances; fade within 0.15k so the
                        // boundary value equals the outside face's plane value
                        // at every depth).
                        let m = max(ea, eb);
                        var delta = smax(ea, eb, k) - m;
                        // [edge-profile-axis:begin]
                        if (isEdgeProfile(cornerKind - 1.0)) {
                            delta = edgeProfileMax(ea, eb, k, cornerKind - 1.0, amd.y) - m;
                        }
                        // [edge-profile-axis:end]
                        var cv = s * (m + delta);
                        if (k > 1e-12) {
                            var plateau = 0.5;
                            // [edge-profile-axis:begin]
                            if (isEdgeProfile(cornerKind - 1.0)) { plateau = 1.25; }
                            // [edge-profile-axis:end]
                            let attenM = 1.0 - clamp((abs(m) / k - plateau) / 1.5, 0.0, 1.0);
                            let sw2 = select(-1.0, 1.0, w >= 0.0);
                            let bMin = min(c1 * sw2, c2 * sw2);
                            let attenB = clamp(bMin / (0.15 * k), 0.0, 1.0);
                            cv = s * (m + delta * attenM * attenB);
                        }
                        let cdist = abs(cv);
                        if (cdist < bestAbs) {
                            bestAbs = cdist;
                            // [grad-walk:begin]
                            if (wantGrad) {
                                // cv = s (m + delta attenM attenB): the smax's
                                // partials (h on eb), and the two attenuations'
                                // where their clamps are open.
                                var hk = smaxDual(ea, eb, k);
                                // [edge-profile-axis:begin]
                                if (isEdgeProfile(cornerKind - 1.0)) {
                                    let custom = edgeProfileMinDual(-ea, -eb, k, cornerKind - 1.0, amd.y);
                                    hk = vec2<f32>(-custom.x, 1.0 - custom.y);
                                }
                                // [edge-profile-axis:end]
                                let gm = select(nb, na, ea >= eb);
                                let gDelta = mix(na, nb, hk.y) - gm;
                                var gcv = s * (gm + gDelta);
                                if (k > 1e-12) {
                                    var plateauG = 0.5;
                                    // [edge-profile-axis:begin]
                                    if (isEdgeProfile(cornerKind - 1.0)) { plateauG = 1.25; }
                                    // [edge-profile-axis:end]
                                    let uM = (abs(m) / k - plateauG) / 1.5;
                                    let aM = 1.0 - clamp(uM, 0.0, 1.0);
                                    let gaM = select(vec2<f32>(0.0), -sign(m) / (1.5 * k) * gm,
                                        uM > 0.0 && uM < 1.0);
                                    let sw2g = select(-1.0, 1.0, w >= 0.0);
                                    let bMinG = min(c1 * sw2g, c2 * sw2g);
                                    let uB = bMinG / (0.15 * k);
                                    let aB = clamp(uB, 0.0, 1.0);
                                    let gbMin = sw2g * select(vec2<f32>(nb.y, -nb.x),
                                        vec2<f32>(-na.y, na.x), c1 * sw2g <= c2 * sw2g);
                                    let gaB = select(vec2<f32>(0.0), gbMin / (0.15 * k),
                                        uB > 0.0 && uB < 1.0);
                                    gcv = s * (gm + gDelta * aM * aB + delta * (gaM * aB + aM * gaB));
                                }
                                gAbs = select(-gcv, gcv, cv >= 0.0);
                                gSigned = gcv;
                            }
                            // [grad-walk:end]
                            // Same locality band as the arc: confident sign near
                            // the corner only; far field defers to winding.
                            if (cdist <= 2.0 * r) {
                                bestSigned = cv;
                                haveSigned = true;
                            } else {
                                haveSigned = false;
                            }
                        }
                    }
                }
            } else if (cornerKind > 0.5) {
                let dv = p - o;
                let ln = length(dv);
                if (ln > 1e-12 && dot(dv / ln, amd) >= cosHalf) {
                    let dist = abs(ln - r);
                    if (dist < bestAbs) {
                        bestAbs = dist;
                        // [grad-walk:begin]
                        if (wantGrad) {
                            gAbs = select(-dv, dv, ln >= r) / ln;
                            gSigned = s * dv / ln;
                        }
                        // [grad-walk:end]
                        // Band-guard: only trust the arc's confident sign within ~2r of
                        // the centre. A near-degenerate/runaway fillet (tiny r, wide
                        // wedge) otherwise yields s*(ln-r) ~ -ln, a phantom interior far
                        // from the curve -> smooth-union surface outside the chain bbox
                        // -> gaps. Far field defers to winding (correct +/- there).
                        if (ln <= 2.0 * r) {
                            bestSigned = s * (ln - r);
                            haveSigned = true;
                        } else {
                            haveSigned = false;
                        }
                    }
                }
            }
            s0 = s0Next;
        }

        cursor = next;
    }

    // Pass 3 — ONE parity, walked only when the nearest piece left the sign
    // open (a face interior, an in-wedge arc or blend sets it: near the
    // surface nearly always). The crossing count of the union of the 2N
    // tangent-point polygons is the even-odd fill; it skips the contours
    // pass 2 skipped (p lies outside a culled contour, so it flips nothing).
    // The flips commute, so each contour goes row by row: row v holds edges
    // 2v+1 and (with the previous row's Tnext, the last row's for v = 0) 2v.
    if (haveSigned) {
        // [grad-walk:begin]
        if (wantGrad) { vmCurveGrad2D = gSigned; }
        // [grad-walk:end]
        return bestSigned;
    }
    var sw = 1.0;
    cursor = vertStart;
    for (var ci = 0; ci < i32(MAX_CURVE_VERTS); ci = ci + 1) {
        if (cursor >= end) { break; }
        let hdr = getCurveVert(cursor);
        let n = i32(max(hdr.x, 0.0));
        if (n < 3 || cursor + 1 + 3 * n > end) { break; }
        let next = cursor + 1 + 3 * n;
        if (hdr.w > 0.0 && length(p - hdr.yz) - hdr.w > upper) {
            cursor = next;
            continue;
        }
        var tnextPrev = getCurveVert(cursor + 3 * n - 2).zw;
        for (var v = 0; v < n; v = v + 1) {
            let row = getCurveVert(cursor + 1 + 3 * v);
            if (_cfFlips(p, row.xy, tnextPrev)) { sw = -sw; }
            if (_cfFlips(p, row.zw, row.xy)) { sw = -sw; }
            tnextPrev = row.zw;
        }
        cursor = next;
    }
    // [grad-walk:begin]
    if (wantGrad) { vmCurveGrad2D = sw * gAbs; }
    // [grad-walk:end]
    return sw * bestAbs;
}
// [curve-axis:end]
