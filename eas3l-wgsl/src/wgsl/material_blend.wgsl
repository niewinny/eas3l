// Per-primitive SDF colour evaluation, locked in step with the SDF
// register VM in ``texture_helpers.wgsl``.  Composed AFTER that file so
// ``InstructionEntry``, ``MAX_EVAL_REGISTERS``, ``MAX_INSTRUCTIONS``,
// ``instrCount``, ``instrData``, ``primMirrors``, ``applyPrimMirror``,
// ``evalBasePrim`` and the OP_* constants are visible.
//
// Why a lockstep walker?
// ---------------------
// The previous implementation (``evalAutoBlend``) computed a softmax
// over all primitives at the hit point using a per-prim "Color Blend"
// k.  It was decoupled from the SDF stack VM, so:
//
//   * the colour seam slid off the geometric seam whenever the
//     per-prim k didn't match the modifier ``blend_radius``,
//   * deep interior pixels saw multiple prims with similar |d|, the
//     softmax stayed non-trivial for all of them, and the result was
//     a flat average ("muddy clay") instead of a clean colour,
//   * cutters (Difference / Intersect targets) tinted the carved
//     surface because their colour leaked into the softmax,
//   * order-of-evaluation in chained smins was invisible — different
//     CSG topologies that produced identical SDFs gave different
//     colours.
//
// The standard fix used by IQ, MagicaCSG, Womp, Clayxels, Tooll3 /
// RayTK, and Dreams is to walk a colour stack alongside the distance
// stack.  Each binary smooth op pops two ``(d, col)`` pairs and
// pushes one ``(d', mix(colA, colB, h))`` where ``h`` is the same
// blend factor the SDF op produced.  Subtract / Intersect preserve
// the source colour because the cutter is, by definition, not the
// surface that wins.  Operands that carry NO material — the bisect
// fence and the carve target (a live object sitting in the pocket it
// carves) — never enter the mix at all: the cut face keeps the base
// object's colour (OP_BISECT and OP_CARVE copy the base register
// through in SHADE mode).
//
// Cost: one extra full chain walk per shaded fragment.  We only call
// this at hit time (after the raymarch found a surface), so the hot
// ``evalInstructions`` map() loop pays nothing.

// [color-table:begin] — the table arm's hydration (see the colour sources in
// texture_helpers/accessors.wgsl); production modules read the `materials`
// rows directly and carry neither this nor its call below.
// Hydrate the VM's private per-prim colour + blend tables from the `materials`
// SSBO (binding 7). Called once per shaded chain, just before the SHADE walk.
fn vmHydrateColors() {
    let n = min(numPrimitives, i32(MAX_PRIMS));
    for (var i: i32 = 0; i < n; i = i + 1) {
        let row = materials.entries[chainIdx].prims[i];
        vmColorTable[i] = row.rgb;
        vmBlendTable[i] = row.w;
    }
}
// [color-table:end]

// Walk the chain instruction stream and produce the surface colour at p.
// SHADE arm of the single fused SDF VM (`vmWalk` in texture_helpers.wgsl):
// the colour stack walks the SAME loop body as the DISTANCE/OWNER channels,
// so the colour seam always lands exactly on the geometric seam by
// construction. `getPrimColor`/`getPrimBlend`/`blendH` live in
// texture_helpers.wgsl alongside the VM body (single source of the walk),
// sourcing leaf colours from the chain's `materials` rows.
fn evalChainColor(p: vec3<f32>) -> vec3<f32> {
    // [color-table:begin]
    vmHydrateColors();
    // [color-table:end]
    return vmWalk(p, VM_SHADE).color;
}

// Evaluate the field distance for the Mix Shader overlay. The field is
// always EXTERNAL: the slot's one producer, `resident_delta::
// pack_chain_material_bytes`, packs it from `ChainIR.mix` (`scene::ir::
// MixField` carries the field object's inverse matrix and shape, never an
// in-chain prim index) as flag 2.0, or leaves the slot zeroed (flag 0, which
// the caller skips). The old flag-1.0 "in-chain field" arm could not be
// reached, yet it inlined a whole `evalPrimWithMirror` (modifier loop, mirror
// folds, `evalBasePrim` with every curve walk) into every rendered kernel, so
// it is gone: any flag below the external one reads as "no field".
fn evalMixField(e: MaterialEntry, p: vec3<f32>) -> f32 {
    if (e.color_alpha.a < 1.5) {
        return 1e10;
    }

    // External field — matrix packed in color3/stops/preOp/_pad1
    let invMat = mat4x4<f32>(e.color3_stops, e.stopPositions, e.preOp, e._pad1);
    let localP = (invMat * vec4<f32>(p, 1.0)).xyz;
    let pType = i32(e.fieldParams.y + 0.5);
    let rounding = e.fieldParams.z;
    let minScale = e.fieldParams.w;
    let shapeParam = e.color2_mode.w;
    let halfExt = e.mixRange.yzw;
    return evalPrimitive(pType, localP, rounding, 0.0, 0.0, shapeParam, halfExt, 0.0, 0.0, 0.0, 0.0) * minScale;
}

// Chain material: lockstep colour + optional Mix Shader field overlay.
// Mix data packed in the table's own `mix` entry, after every primitive's row
// (see `evalMixField`), so a chain of any size keeps its overlay:
//   color_alpha.a = 2.0 (external field; 0 = no overlay)
//   color2_mode.rgb = Shader B colour, color2_mode.w = field shape param
//   mixRange.x = smoothness, mixRange.yzw = field half-extents
//   fieldParams = (-1, field prim type, rounding, min scale)
// The field's inverse matrix fills the remaining four vec4s.
// [grad-walk:begin] — split in two for the gradient walk, which takes the
// colour from a walk of its own (normals.wgsl `shadeNormalAndMaterial`) and
// then lays the overlay on it.
fn evalChainMaterial(p: vec3<f32>) -> vec3<f32> {
    return applyMixOverlay(p, evalChainColor(p));
}

// The Mix Shader overlay on the lockstep colour `base` at the chain-local
// point `p` — evalChainMaterial's second half.
fn applyMixOverlay(p: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
    var color = base;
// [grad-walk:end]
// [lean-grad:begin]
fn evalChainMaterial(p: vec3<f32>) -> vec3<f32> {
    var color = evalChainColor(p);
// [lean-grad:end]

    let mixEntry: MaterialEntry = materials.entries[chainIdx].mix;
    if (mixEntry.color_alpha.a > 0.5) {
        let d = evalMixField(mixEntry, p);
        if (d < 1e9) {
            let mixColor = mixEntry.color2_mode.rgb;
            let hw = max(mixEntry.mixRange.x, 0.001);
            // Reversed ramp: 1 inside (d < -hw), 0 outside (d > hw).
            // Written as `1 - smoothstep(-hw, hw, d)`, NOT
            // `smoothstep(hw, -hw, d)`: GLSL.std.450 SmoothStep (the
            // Vulkan/SPIR-V lowering) and MSL both define edge0 >= edge1
            // as UNDEFINED, so the descending form was a per-backend
            // coin toss for the whole Mix Shader overlay.
            let factor = 1.0 - smoothstep(-hw, hw, d);
            color = mix(color, mixColor, vec3<f32>(factor));
        }
    }

    return color;
}
