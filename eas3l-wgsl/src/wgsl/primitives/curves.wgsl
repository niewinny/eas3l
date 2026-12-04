// [curve-axis:begin] — the curve family (`PrimAxes::curve`): every function in this file serves a CURVE / NGON / TEXT / CURVE_REVOLVE / CURVE_TUBE / CURVE_RAIL prim; a module without one carries none of it.
// ----------------------------------------------------------------------------
// PRIM_CURVE (v3 depth profile) — a ROUNDED POLYGON: point-to-point straight
// faces joined by curvature-sized tangent arcs. Ports
// armesher_core::sd_curve_faces_2d for CPU/GPU parity. The curve-vert buffer is
// a header slot (vertexCount,0,0,0) then 3 slots per vertex i:
//   3i+1 = (Tprev_i.xy, Tnext_i.xy)            // tangent points
//   3i+2 = (O_i.xy, r_eff_i, reflexSign_i)     // arc centre / radius / +-1
//   3i+3 = corner-kind row, polymorphic on .w (cornerKind):
//          kinds 0 (sharp vertex) / 1 (round arc) pack (arcMidDir.xy, cosHalf, kind);
//          kinds 3/4/5 (plane-blend sharp/soft/tight) pack
//          (blendWidthK, 0, 0, kind) — the smoothing delta is
//          surface-attenuated at eval (see the blend branch).
// header  = (n, cx, cy, r): r = 0 -> no bounding circle (a lone CURVE / NGON
//           polygon); r > 0 -> the contour's circle for the exact skip below.
// MULTI-CONTOUR (PRIM_TEXT): several such polygons back to back, each with
// its own header; the walk loops over them with ONE parity and ONE nearest
// piece (holes packed clockwise carry the outside sign). A lone polygon is
// the degenerate case and evaluates identically.
// The blend kinds are ONE analytic C1 smax fillet of the two edge planes —
// 1-Lipschitz + seam-exact at any angle. Kind 2 (ex-chamfer) is never
// emitted: CHAMFER + its per-vertex smooth are LOWERED at build time
// (expand_corner_profiles in armesher-scene curve.rs) into a chord cut with
// round junction arcs.
// Magnitude = min over the
// straight face Tnext_i->Tprev_{i+1} (clamped), each round corner's
// in-wedge arc |len-r|, and each blend corner's in-wedge smax value. Sign: a
// face interior (CCW outward normal), an in-wedge arc (radial sign) or an
// in-wedge blend is confident; else the even-odd
// winding of the 2N tangent-point polygon. 1-Lipschitz, no inflation (sign decoupled from
// radius -> large fillets never punch holes).
// ----------------------------------------------------------------------------

// Z-extrude tail mirroring armesher_core::extrude_2d_with_rounding. NOTE: no
// `rounding < eps` early-out, so it stays
// byte-aligned with the CPU path across every rounding/profile combination.
// [edge-profile-axis:begin]
// With edge profiles the tail is its own function: an extruded outline leaves
// its profile pending (`sdCurveFaces`, curves_tail.wgsl) and calls the tail,
// so only the Rail's caps carry a profile site here.
fn extrude2DWithRounding(d2d: f32, pz: f32, h: f32, rounding: f32, roundingType: f32, chamferSmooth: f32) -> f32 {
    if (rounding >= 0.0001 && isEdgeProfile(roundingType)) {
        return edgeProfileMax(d2d, abs(pz) - h, rounding, roundingType, chamferSmooth);
    }
    return extrude2DTail(d2d, pz, h, rounding, roundingType, chamferSmooth);
}

fn extrude2DTail(d2d: f32, pz: f32, h: f32, rounding: f32, roundingType: f32, chamferSmooth: f32) -> f32 {
// [edge-profile-axis:end]
// [lean-edge-profile:begin]
fn extrude2DWithRounding(d2d: f32, pz: f32, h: f32, rounding: f32, roundingType: f32, chamferSmooth: f32) -> f32 {
// [lean-edge-profile:end]
    let dXy = d2d + rounding;
    let dZ = abs(pz) - h + rounding;
    let interior = min(max(dXy, dZ), 0.0);
    let dpx = max(dXy, 0.0);
    let dpy = max(dZ, 0.0);

    if (roundingType > 3.5) {
        // Circular - L8 norm (2D)
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        let x4 = x2 * x2;
        let y4 = y2 * y2;
        return interior + sqrt(sqrt(sqrt(x4 * x4 + y4 * y4))) - rounding;
    }
    if (roundingType > 2.5) {
        // Cubic - L3 norm (2D)
        let x3 = dpx * dpx * dpx;
        let y3 = dpy * dpy * dpy;
        return interior + pow(x3 + y3, 1.0 / 3.0) - rounding;
    }
    if (roundingType > 1.5) {
        let x2 = dpx * dpx;
        let y2 = dpy * dpy;
        return interior + sqrt(sqrt(x2 * x2 + y2 * y2)) - rounding;
    }
    if (roundingType < 0.5) {
        return interior + sqrt(dpx * dpx + dpy * dpy) - rounding;
    }
    return interior + sdRoundedChamfer2D(vec2<f32>(dpx, dpy), rounding, chamferSmooth) - rounding;
}

// One edge of the 2N tangent-point polygon (even k -> Tprev_{k/2}, odd k ->
// Tnext_{(k-1)/2}) in the even-odd winding test: true when the edge from
// a = T_k to b = T_{k-1} flips p's parity. Slot 3v+1 holds T_{2v} and
// T_{2v+1}, so one row read gives edge 2v+1 (Tnext_v -> Tprev_v) whole and
// edge 2v with the previous row's Tnext.
fn _cfFlips(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    let e = b - a;
    let w = p - a;
    let ca = p.y >= a.y;
    let cb = p.y < b.y;
    let cc = (e.x * w.y) > (e.y * w.x);
    return (ca && cb && cc) || (!ca && !cb && !cc);
}


// The rounded-polygon walk (`sdCurveFaces2D`) is composed next — see
// curve_faces_single.wgsl / curve_faces_multi.wgsl — then curves_tail.wgsl.
// [curve-axis:end]
