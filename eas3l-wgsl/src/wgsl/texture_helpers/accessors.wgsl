// Chain-data accessors + THE fused SDF instruction VM (`vmWalk`, below).
//
// All chain data lives in the flat scene-wide SSBOs at bindings 27-32
// (primMatricesFlat / primParamsFlat / modifiersFlat / instrDataFlat /
// primMirrorsFlat / polyVertsFlat) plus primMeta (binding 10, per-prim bbox +
// modifier range). Reads go through the flat-SSBO dispatchers
// (`getPrimParamEntry`, `getInstructionEntry`, …) emitted in the preamble
// (`shaders.rs::WGSL_DISPATCHERS`), which index off the per-chain
// `chain*Start` privates that `_loadChainGlobals` (solid_shade_common.wgsl)
// hydrates once per chain from ChainDrawData. There is no dense per-chain
// fallback — the flat SSBOs are the only data path.
//
// This file is composed into the SDF compute marcher by
// `shaders.rs::solid_compute_march_tile_source_wgsl` AND included directly by
// the `vm_parity.rs` compute harness, which drives `evalInstructions` /
// `evalOwnerAtHit` / `vmWalk(VM_SHADE)` against the CPU oracle — the VM body
// must stay in this file as plain WGSL text so that gate sees the same bytes
// the renderer compiles.

// Fetch primitive inverse matrix from UBO (fast path - no texture fetch)
//
// Bounds are CHAIN-TIGHT (numPrimitives, the per-chain count hydrated by
// `_loadChainGlobals`, not the scene-wide MAX_PRIMS): a corrupt tape index
// past the chain's own prims used to read a NEIGHBOURING chain's slot in the
// flat SSBO. Unreachable from compiler-produced tapes (idx < numPrimitives by
// construction), so in-range behaviour — and every pixel golden — is
// unchanged. Same for the getPrim* accessors below.
fn getPrimInvMatrix(idx: i32) -> mat4x4<f32> {
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) { return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    ); }
    return primMatricesFlat.matrices[chainPrimStart + u32(idx)];
}

// Fetch primitive type, rounding, minScale and shapeParam from UBO (fast path)
struct PrimParams {
    pType: i32,
    rounding: f32,
    minScale: f32,
    shapeParam: f32,
}
fn getPrimParams(idx: i32) -> PrimParams {
    var r: PrimParams;
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) { r.pType = i32(PRIM_SPHERE); r.rounding = 0.0; r.minScale = 1.0; r.shapeParam = 0.0; return r; }
    let e = getPrimParamEntry(idx);
    r.pType = e.pType;
    r.rounding = e.rounding;
    r.minScale = e.minScale;
    r.shapeParam = e.shapeParam;
    return r;
}

// Fetch half extents (local shape dimensions) from UBO
fn getPrimHalfExtents(idx: i32) -> vec3<f32> {
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) { return vec3<f32>(1.0); }
    return getPrimParamEntry(idx).halfExtents_profile.xyz;
}

// Fetch profile from UBO
// Returns 0.0 for smooth (L2/round), 1.0 for linear (L1/chamfer)
fn getPrimProfile(idx: i32) -> f32 {
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) { return 0.0; }
    return getPrimParamEntry(idx).halfExtents_profile.w;
}

// Fetch chamfer smooth value from UBO
// Used to round the sharp edges of chamfered primitives
fn getPrimChamferSmooth(idx: i32) -> f32 {
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) { return 0.0; }
    return getPrimParamEntry(idx).chamferSmooth;
}

// Fetch world-space bounding box for early culling.
// Chain-indexed via the per-chain primMeta SSBO (see shaders.rs).
struct PrimBBox {
    bboxMin: vec3<f32>,
    bboxMax: vec3<f32>,
    preinflated: bool,
}
fn getPrimBBox(idx: i32) -> PrimBBox {
    var r: PrimBBox;
    // Same idx guard as every sibling accessor (getPrimParams etc.) — this
    // one is indexed by the re-used _pad0 field of OP_BOOL_SCOPE, the most
    // drift-prone dword in the tape. A wrong bbox flips canSkip and silently
    // drops a whole subtree; fail to the safe answer instead.
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) {
        r.bboxMin = vec3<f32>(-1e30);
        r.bboxMax = vec3<f32>(1e30);
        r.preinflated = true;
        return r;
    }
    let bboxEntry = primMeta.entries[chainIdx].entries[idx];
    r.bboxMin = bboxEntry.bboxMin.xyz;
    r.bboxMax = bboxEntry.bboxMax.xyz;
    r.preinflated = bboxEntry.bboxMin.w > 0.5;
    return r;
}

// Evaluate base primitive (without modifiers or mirror) by index.
//
// HOT PATH: called per OP_EVAL_PRIM per march step (~30/pixel) plus the
// finite-difference normal taps. Previously it fetched the primitive's
// data through ~7 separate getPrim* helpers (getPrimParams,
// getPrimHalfExtents, getPrimProfile, getPrimChamferSmooth + the bevel
// reads), each of which re-loaded the 192 B chainDrawData entry (for
// prim_start/prim_count) AND a 64 B PrimParamEntry. naga does NOT CSE
// those reads across the separately-inlined helpers indexed by the
// `var<private> chainIdx`. We now read the chain entry ONCE
// (driving both the inverse-matrix and the param fetch) and the
// PrimParamEntry ONCE, then read every field from the local. Pure
// read-coalescing — byte-identical to the old per-helper path for an
// in-range idx, and warp-coherent (no new control flow / divergence).
//
// With the gradient channel (`wantGrad`, the SHADE walk's `vmGradOn`; a
// DISTANCE walk passes a literal false the driver folds) it also leaves the
// prim's gradient at `p` in `vmPrimGrad`, or `vmPrimGradBad` set where this
// prim has no rule — the distance it returns is the same either way.
// With edge profiles this body is `evalBasePrimPending`: a primitive may
// return with its profile pending (analytic.wgsl), and the `evalBasePrim`
// below it resolves that at the module's one profile site.
// [lean-edge-profile:begin]
fn evalBasePrim(
// [lean-edge-profile:end]
// [edge-profile-axis:begin]
fn evalBasePrimPending(
// [edge-profile-axis:end]
// [grad-walk:begin]
    idx: i32, p: vec3<f32>,
    // [box-taper-axis:begin]
    boxTaperAxis: i32, boxTaperData: vec4<f32>,
    // [box-taper-axis:end]
    wantGrad: bool) -> f32 {
    if (wantGrad) {
        vmPrimGrad = vec3<f32>(0.0);
        vmPrimGradBad = true;
    }
// [grad-walk:end]
// [lean-grad:begin]
    idx: i32, p: vec3<f32>,
    // [box-taper-axis:begin]
    boxTaperAxis: i32, boxTaperData: vec4<f32>,
    // [box-taper-axis:end]
    ) -> f32 {
// [lean-grad:end]
    if (idx < 0 || idx >= min(numPrimitives, i32(MAX_PRIMS))) {
        // Out of range (chain-tight, see getPrimInvMatrix): identity
        // transform + unit sphere, matching the defaults the old
        // bounds-checked helpers produced.
        return evalPrimitive(i32(PRIM_SPHERE), p, 0.0, 0.0, 0.0, 0.0, vec3<f32>(1.0), 0.0, 0.0, 0.0, 0.0);
    }
    // S1-extension: the sparse-layout base comes from the
    // `chainPrimStart` private `_loadChainGlobals` hydrated once per
    // chain — zero chainDrawData reads here. One slot index drives
    // both fetches; one PrimParamEntry load feeds every field below.
    let slot = chainPrimStart + u32(idx);
    let invMat = primMatricesFlat.matrices[slot];
    let e = primParamsFlat.entries[slot];
    let localP = (invMat * vec4<f32>(p, 1.0)).xyz;

    let pType = e.pType;
    let rounding = e.rounding;
    let minScale = e.minScale;
    let shapeParam = e.shapeParam;
    let halfExt = e.halfExtents_profile.xyz;
    let roundingType = e.halfExtents_profile.w;
    let chamferSmooth = e.chamferSmooth;

    // [box-taper-axis:begin]
    // A bare Box's first Taper constructs its sharp slanted faces here,
    // before the authored rounding. No second primitive/VM walk is needed.
    if (pType == i32(PRIM_BOX) && boxTaperAxis >= 1 && boxTaperAxis <= 3) {
        return sdTaperedBox(localP, halfExt, rounding, roundingType,
            chamferSmooth, boxTaperAxis - 1, boxTaperData) * minScale;
    }
    // [box-taper-axis:end]

    // PRIM_MESH — the baked signed-distance grid IS the SDF.
    // `curveVertStart` carries the resident pool slot the delta commit
    // resolved from the prim's grid hash. MESH_GRID_ENABLED is a compose
    // const (the mesh_grid pipeline-key axis): mesh-less compositions fold
    // this arm away entirely, so it costs nothing when unused.
    if (MESH_GRID_ENABLED && pType == i32(PRIM_MESH)) {
        return sampleMeshGrid(e.curveVertStart, localP) * minScale;
    }

    // [screw-axis:begin]
    if (pType == i32(PRIM_SCREW)) {
        return sdScrew(localP, halfExt, e.curveVertStart, e.curveVertCount) * minScale;
    }
    // [screw-axis:end]

    // [curve-axis:begin] — the curve family (`PrimAxes::curve`): a module
    // whose session never committed one of these prims carries no curve walk.
    // PRIM_CURVE — v3 depth profile: a rounded polygon (point-to-point tangent
    // faces + curvature-sized corner arcs, packed in `curveVerts`), extruded
    // along Z. See `sdCurveFaces`.
    // PRIM_NGON shares this exact path — a DIRECT rounded-polygon buffer (user
    // points + per-vertex radii) instead of a Bezier-derived one, but the same
    // (1+3N)x4 layout the walk reads. PRIM_TEXT packs MANY such polygons
    // back to back (one per glyph contour); the walk loops over them.
    // PRIM_CURVE_REVOLVE — a 2D profile turned round local Z: the same rows,
    // read at (distance from the axis, height). See `sdCurveRevolve`.
    // ONE call of the walk serves all four (see curves_tail.wgsl).
    if (pType == i32(PRIM_CURVE) || pType == i32(PRIM_NGON) || pType == i32(PRIM_TEXT)
        || pType == i32(PRIM_CURVE_REVOLVE)) {
        let turned = pType == i32(PRIM_CURVE_REVOLVE);
        // [taper-axis:begin]
        // The own Taper (NGON / CURVE / TEXT): a Scale (taper above 0) scales
        // each cross-section toward the top round the local origin, and the
        // ONE walk reads the point in the slice's base frame; a Draft (below
        // 0, a Text's or an Outline's) reads it as it is (`tz` 1) and moves
        // the walls in (`sdTaperedFacesTail`).
        let tapered = !turned && e.taper != 0.0;
        let tz = taperSlice(max(e.taper, 0.0), localP.z, halfExt.z);
        let at = select(select(localP.xy, vec2<f32>(length(localP.xy), localP.z), turned),
            localP.xy / tz, tapered);
        // [taper-axis:end]
        // [lean-taper:begin]
        let at = select(localP.xy, vec2<f32>(length(localP.xy), localP.z), turned);
        // [lean-taper:end]
        // [grad-walk:begin]
        let d2d = sdCurveFaces2D(at, e.curveVertStart, e.curveVertCount, wantGrad);
        // [taper-axis:begin]
        if (tapered) {
            // (No gradient rule: vmPrimGradBad stays set, the shade takes
            // finite differences.)
            return sdTaperedFacesTail(d2d, tz, localP.z, halfExt, e.taper,
                rounding, roundingType, chamferSmooth) * minScale;
        }
        // [taper-axis:end]
        if (turned) {
            let dTurned = sdCurveRevolve(d2d, localP, shapeParam, rounding, chamferSmooth);
            if (wantGrad) {
                let g = sdCurveRevolveGrad(d2d, vmCurveGrad2D, localP, shapeParam, rounding);
                if (g.w > 0.5) {
                    vmPrimGrad = vmLocalGradToWalk(invMat, g.xyz) * minScale;
                    vmPrimGradBad = false;
                }
            }
            return dTurned * minScale;
        }
        let dFaces = sdCurveFaces(d2d, localP.z, halfExt, rounding, roundingType, chamferSmooth);
        if (wantGrad) {
            let g = sdCurveFacesGrad(d2d, vmCurveGrad2D, localP.z, halfExt, rounding,
                roundingType, chamferSmooth);
            if (g.w > 0.5) {
                vmPrimGrad = vmLocalGradToWalk(invMat, g.xyz) * minScale;
                vmPrimGradBad = false;
            }
        }
        return dFaces * minScale;
        // [grad-walk:end]
        // [lean-grad:begin]
        let d2d = sdCurveFaces2D(at, e.curveVertStart, e.curveVertCount);
        // [taper-axis:begin]
        if (tapered) {
            return sdTaperedFacesTail(d2d, tz, localP.z, halfExt, e.taper,
                rounding, roundingType, chamferSmooth) * minScale;
        }
        // [taper-axis:end]
        if (turned) {
            // (`chamferSmooth` is a revolve's notch rounding, the builder's.)
            return sdCurveRevolve(d2d, localP, shapeParam, rounding, chamferSmooth) * minScale;
        }
        return sdCurveFaces(d2d, localP.z, halfExt, rounding, roundingType, chamferSmooth) * minScale;
        // [lean-grad:end]
    }

    // PRIM_CURVE_TUBE — the swept-sphere tube. `shapeParam` carries
    // tube_radius; the rows are the header + group boxes + pieces that
    // `sdCurveTube` walks.
    if (pType == i32(PRIM_CURVE_TUBE)) {
        // [grad-walk:begin]
        let dTube = sdCurveTube(localP, shapeParam, e.curveVertStart, e.curveVertCount, wantGrad);
        if (wantGrad && !vmCurveGradBad) {
            vmPrimGrad = vmLocalGradToWalk(invMat, vmCurveGrad) * minScale;
            vmPrimGradBad = false;
        }
        return dTube * minScale;
        // [grad-walk:end]
        // [lean-grad:begin]
        return sdCurveTube(localP, shapeParam, e.curveVertStart, e.curveVertCount) * minScale;
        // [lean-grad:end]
    }

    // PRIM_CURVE_RAIL — a closed section swept along a path. `shapeParam`
    // carries tube_radius (the section's outer radius); the rounding rounds
    // the rims of an open path's two flat ends. The rows are the header, the
    // section's edges, group boxes and pieces that `sdCurveRail` walks.
    if (pType == i32(PRIM_CURVE_RAIL)) {
        return sdCurveRail(localP, shapeParam, rounding, roundingType, chamferSmooth,
            e.curveVertStart, e.curveVertCount) * minScale;
    }
    // [curve-axis:end]

    // [grad-walk:begin]
    let dv = evalPrimitive(pType, localP, rounding, roundingType, chamferSmooth, shapeParam, halfExt, e.bevel, e.bevelProfile, e.bevelChamferSmooth, e.taper);
    if (wantGrad) {
        let gl = evalPrimitiveGrad(pType, localP, rounding, roundingType, chamferSmooth, shapeParam, halfExt);
        if (gl.w > 0.5) {
            vmPrimGrad = vmLocalGradToWalk(invMat, gl.xyz) * minScale;
            vmPrimGradBad = false;
        }
    }
    return dv * minScale;
    // [grad-walk:end]
    // [lean-grad:begin]
    return evalPrimitive(pType, localP, rounding, roundingType, chamferSmooth, shapeParam, halfExt, e.bevel, e.bevelProfile, e.bevelChamferSmooth, e.taper) * minScale;
    // [lean-grad:end]
}

// [edge-profile-axis:begin]
// The primitive's distance, its pending profile resolved: the body above
// scaled a placeholder, so the resolved distance takes the primitive's scale
// here. (A gradient the body left is the profile's own and stands.)
fn evalBasePrim(
// [grad-walk:begin]
    idx: i32, p: vec3<f32>,
    // [box-taper-axis:begin]
    boxTaperAxis: i32, boxTaperData: vec4<f32>,
    // [box-taper-axis:end]
    wantGrad: bool) -> f32 {
    let d = evalBasePrimPending(idx, p,
        // [box-taper-axis:begin]
        boxTaperAxis, boxTaperData,
        // [box-taper-axis:end]
        wantGrad);
// [grad-walk:end]
// [lean-grad:begin]
    idx: i32, p: vec3<f32>,
    // [box-taper-axis:begin]
    boxTaperAxis: i32, boxTaperData: vec4<f32>,
    // [box-taper-axis:end]
    ) -> f32 {
    let d = evalBasePrimPending(idx, p,
        // [box-taper-axis:begin]
        boxTaperAxis, boxTaperData,
        // [box-taper-axis:end]
        );
// [lean-grad:end]
    if (edgePendN <= 0) {
        return d;
    }
    return edgeProfileResolve() * primParamsFlat.entries[chainPrimStart + u32(idx)].minScale;
}
// [edge-profile-axis:end]

// ---------------------------------------------------------------------------
// Per-prim colour + blend for the SHADE walk (`getPrimColor` /
// `getPrimBlend`), from one of two sources — every module carries exactly one:
//
// * [color-direct] — the march-tile and shade modules, whose pipeline layouts
//   bind `materials` (7): the chain's row, read where the walk needs it. The
//   table arm hydrated all `numPrimitives` rows into private memory before
//   every shaded walk — a per-pixel loop and a private array the driver keeps
//   in local memory.
// * [color-table] — every module whose layout binds NO `materials` buffer
//   (wgpu requires every global a reachable function names in the layout,
//   and the VM walk names the colour source in its SHADE arm): the bake and
//   snapshot modules, which never shade, and the vm_parity compute harness,
//   which fills these tables from its own `colorIn` binding. The march-tile
//   and shade modules hydrated them from the same rows (`vmHydrateColors`,
//   material_blend.wgsl), so the two arms read the same value for every prim
//   index a tape names (`idx < numPrimitives`); both keep the out-of-range
//   guard. Both hold a row for every primitive a chain can have (MAX_PRIMS).
// [color-table:begin]
var<private> vmColorTable: array<vec3<f32>, MAX_PRIMS>;
var<private> vmBlendTable: array<f32, MAX_PRIMS>;
// [color-table:end]

// Lattice march-guard channel (GPU-march-only; the CPU VM is value-only,
// same posture as the dropped march factor — vm.rs OP_LATTICE doc).
// Written by the DISTANCE epilogue, consumed ONLY by marchOneRay:
// vmLastBias = the chainBias this walk subtracted (0.0 ⇔ no lattice op
//              with nonzero falloff touched the sample — every no-lattice
//              scene), making the reported d ONE-SIDED (a lower bound).
// vmStepCap  = min over lattice ops of the band-entry step cap
//              (w-scaled distance-past-shell + quarter-band margin);
//              1e30 = the sample sits outside no shell.
// Declared HERE (vmColorTable precedent), NOT in shaders.rs
// WGSL_PRIVATE_GLOBALS: vm_parity include_str!'s this file and must keep
// compiling standalone.
var<private> vmLastBias: f32 = 0.0;
var<private> vmStepCap: f32 = 1e30;

// Lattice factor — the PRODUCT of every OP_LATTICE warp factor crossed
// by THIS invocation's most recent walk (reset to 1.0 at every vmWalk
// entry; 1.0 = the walk crossed no lattice arm). The measured field slope
// is w-compressed by this factor. GPU-only bookkeeping: the screen-normal
// refinement that read it has been removed, so no shipped kernel reads it
// now. The vm_parity harness does, and the field tape scopes it per field.
// A reader takes the value the last walk left, NEVER via a dedicated tap
// (one more map() call site re-inlines the whole VM-walk tree: the NVIDIA
// driver-compile stall class).
// res.d is untouched — no CPU twin, parity holds.
var<private> vmLatticeW: f32 = 1.0;

// [grad-walk:begin] — the SHADE walk's gradient channel (vm.wgsl), carried
// only by a RENDERED shade module. The caller sets the two switches before a
// SHADE walk: `vmGradOn` = also work out the gradient of the distance,
// `vmColourOn` = also run the colour stack (a finite-difference tap wants
// neither, only `res.d`). The walk answers in `vmGradBad`: true when some op
// or prim on the path that decides the distance has no gradient rule here,
// and the caller must take finite differences instead.
// `evalBasePrim` hands its prim's gradient to the walk the same way
// (`vmPrimGrad`, `vmPrimGradBad`). Declared here, not in WGSL_PRIVATE_GLOBALS,
// for the vm_parity harness (vmLatticeW precedent).
var<private> vmGradOn: bool = false;
var<private> vmColourOn: bool = true;
var<private> vmGradBad: bool = false;
var<private> vmPrimGrad: vec3<f32> = vec3<f32>(0.0);
var<private> vmPrimGradBad: bool = false;

// The gradient of `f(M * p + c)` from the gradient `g` of `f` at the local
// point: the transpose of M's linear part.
fn vmLocalGradToWalk(invMat: mat4x4<f32>, g: vec3<f32>) -> vec3<f32> {
    return transpose(mat3x3<f32>(invMat[0].xyz, invMat[1].xyz, invMat[2].xyz)) * g;
}
// [grad-walk:end]

// Bake-only FFD channel. 0 = MARCH, byte-identical to every shipped frame —
// the value the march kernels, the classify/free passes, the edge refine and
// vm_parity's harness all leave in place, because none of them writes it.
// Written ONLY by compute_hierarchy_bake / compute_brick_bake, and read only
// behind the compose-time `FFD_EXACT_C`, which is false in every march-side
// composition so the whole arm const-folds away there.
//
// Two channels rather than one flag: the bake also needs to say HOW converged
// is converged, and the natural scale is its own voxel — a quantity that does
// not exist inside `ffdWarp` (the cage knows its band, not the grid it is being
// sampled onto). `conv_tol = 1e-3 * cage.band` is the cage-relative tolerance
// the sheet selection already uses; the exit takes the MIN of the two so it can
// only ever tighten, never disarm that test.
//
// Declared HERE, not in shaders.rs WGSL_PRIVATE_GLOBALS: this file must keep
// compiling standalone (vm_parity include_str!'s it), and — the stronger
// reason — `ffdWarp` is reached from the march, classify, free, edge-refine
// AND both bake modules, so it must not encode a per-chain policy read. The
// bake kernels set this; the kernel itself only obeys.
var<private> vmFfdMode: i32 = 0;   // bit flags, FFD_MODE_* below
var<private> vmFfdTol: f32 = 0.0;  // voxel-scaled exit tolerance; 0 = off
// Bake-only mode bits for `vmFfdMode`. Declared HERE, not in booleans/ffd.wgsl
// beside their reader: the bake kernels write them behind `FFD_EXACT_C`, and a
// lattice-free module is composed without ffd.wgsl (`PrimAxes::lattice`) while
// its bake entry still has to resolve the name.
const FFD_MODE_BAKE: i32 = 1;      // the bake-exact arm is armed

fn getPrimColor(idx: i32) -> vec3<f32> {
    if (idx < 0 || idx >= i32(MAX_PRIMS)) { return vec3<f32>(0.8); }
    // [color-table:begin]
    return vmColorTable[idx];
    // [color-table:end]
    // [color-direct:begin]
    return materials.entries[chainIdx].prims[idx].rgb;
    // [color-direct:end]
}

fn getPrimBlend(idx: i32) -> f32 {
    if (idx < 0 || idx >= i32(MAX_PRIMS)) { return 0.0; }
    // [color-table:begin]
    return vmBlendTable[idx];
    // [color-table:end]
    // [color-direct:begin]
    return materials.entries[chainIdx].prims[idx].w;
    // [color-direct:end]
}

// Per-op colour interpolant matched to the SDF blend factor. Every boolean —
// union, subtract, intersect — uses the *same* h its smin/smax produces, so the
// colour seam always lands exactly on the geometric seam. Convention: h = 0 ⇒ A
// wins (caller mixes to cA), h = 1 ⇒ B wins (caller mixes to cB). IQ standard
// form per op (matches the distance routines in booleans.wgsl). One h, both
// fields — every operand's material participates in the blend the way standard
// SDF renderers (IQ, MagicaCSG, Womp, Tooll3) do it.
fn blendH(a: f32, b: f32, k: f32, op: i32) -> f32 {
    if (k < 0.0001) {
        if (op == i32(BOOL_OP_UNION)     || op == i32(BOOL_OP_SMOOTH_UNION))     { return select(1.0, 0.0, a < b); }     // hard union
        if (op == i32(BOOL_OP_SUBTRACT)  || op == i32(BOOL_OP_SMOOTH_SUBTRACT))  { return select(0.0, 1.0, -b > a); }     // hard subtract
        return select(0.0, 1.0, b > a);                                                                                    // hard intersect
    }
    if (op == i32(BOOL_OP_UNION)     || op == i32(BOOL_OP_SMOOTH_UNION))     { return clamp(0.5 + 0.5 * (a - b) / k, 0.0, 1.0); }
    if (op == i32(BOOL_OP_SUBTRACT)  || op == i32(BOOL_OP_SMOOTH_SUBTRACT))  { return clamp(0.5 - 0.5 * (a + b) / k, 0.0, 1.0); }
    return clamp(0.5 - 0.5 * (a - b) / k, 0.0, 1.0);
}

