// ===========================================================================
// THE SINGLE SDF VM.
//
// One tape walker — `vmWalk(p, mode)` — replaces the three hand-locked v3
// walkers (`evalInstructions` DISTANCE, `evalOwnerAtHit` OWNER,
// `material_blend.wgsl::evalChainColor` SHADE). The loop body handles every
// opcode ONCE; wherever the three v3 walkers differed, a branch on the
// compile-time-resolvable `mode` (one of VM_DISTANCE / VM_SHADE / VM_OWNER)
// selects the per-mode arm. Each public entry point below calls `vmWalk` with
// a LITERAL mode, so when the driver inlines the call it constant-propagates
// `mode` and dead-code-eliminates the other modes' arms + register files —
// DISTANCE keeps the minimal footprint (sdfReg+wReg + the ptStack point stack
// only; cReg/kReg + ownReg/ownLP/ownSgn fold away). naga itself neither
// inlines nor folds: the SPIR-V carries one `vmWalk` with every mode's arms.
//
// Composition mechanism (D6): plain `#include` + the literal mode argument
// at each wrapper call site. A single raw-WGSL body in this file is the ONE
// source of truth — vm_parity.rs includes THIS file directly and drives
// `evalInstructions` / `evalOwnerAtHit`, so the body must live here as text
// (NOT as a shaders.rs-substituted template, which vm_parity would never see).
// Approach (b) per the task brief: VM_MODE is a function parameter, NOT a
// shaders.rs-injected module const — the frozen vm_parity gate (direct
// `include_str!` of texture_helpers.wgsl, calls the wrappers by name) makes
// (a) impractical without editing the gate. The driver's inline-then-const-
// fold of the literal mode argument gives the same DCE the const-injection
// (a) would.
//
// Lipschitz handling (DISTANCE/SHADE).  Twist/bend make the underlying
// primitive's SDF non-1-Lipschitz in world space.  We need the marcher to
// take safe (under-estimating) steps WITHOUT shifting the zero-isosurface —
// the host-side mesher (``armesher-core::evaluator``) doesn't apply any
// Lipschitz correction, so any per-operand shrink at OP_EVAL_PRIM distorts
// smooth-blend / emboss / solidify zones and produces a different surface
// than convert.  Carry the Lipschitz inverse in a parallel ``wReg[]`` register
// file instead: each OP_EVAL_PRIM stores the unshrunk distance and the current
// scope's ``ptStack[].w``; booleans/emboss combine distances with their
// normal formulas and propagate the most conservative ``w`` (``min``); only
// the final returned distance is multiplied by the chain's accumulated ``w``,
// so the marcher steps safely while the surface shape matches the mesher to
// floating-point parity.
// ===========================================================================

// [infill-axis:begin]
// Global gradient bound, including nonuniform frequency and sheared inverse
// frames. |df/dphase_i| <= 2 for Gyroid/Diamond and <= 1 for Schwarz P.
// The nominal gradient defines approximate wall/offset lengths independently
// of this conservative march bound. No additional source/VM evaluation.
fn tpmsInfill(source: f32, p: vec3<f32>, e: PrimMirrorEntry,
              wall: f32, shell: f32, offset: f32) -> f32 {
    let ax = e.axisX.xyz; let ay = e.axisY.xyz; let az = e.axisZ.xyz;
    let q = p - e.origin.xyz;
    let phase = vec3<f32>(dot(q, ax), dot(q, ay), dot(q, az));
    let sn = sin(phase); let cs = cos(phase);
    var f = sn.x * cs.y + sn.y * cs.z + sn.z * cs.x;
    if (e.flags == 1) {
        f = sn.x * sn.y * sn.z + sn.x * cs.y * cs.z
            + cs.x * sn.y * cs.z + cs.x * cs.y * sn.z;
    } else if (e.flags == 2) {
        f = cs.x + cs.y + cs.z;
    }
    let sumLength = length(ax) + length(ay) + length(az);
    var pattern = 1.0e10;
    if (sumLength > 1.0e-12 && sumLength < 3.0e37) {
        let nominal = 0.8660254037844386 * sqrt(dot(ax,ax) + dot(ay,ay) + dot(az,az));
        let g = f - offset * nominal;
        let bound = select(2.0, 1.0, e.flags == 2) * sumLength;
        if (e.flipFlags == 1) { pattern = -g / bound; }
        else if (e.flipFlags == 2) { pattern = g / bound; }
        else if (wall > 0.0) { pattern = (abs(g) - 0.5 * wall * nominal) / bound; }
    }
    // Explicit shell-off branch avoids leaving a zero-thickness ghost skin
    // over every empty host cell. Every result is >= the source field.
    if (shell > 0.0) { return max(source, min(pattern, -source - shell)); }
    return max(source, pattern);
}
// [infill-axis:end]

// VM_MODE selector (passed as a literal at each wrapper call site).
const VM_DISTANCE: u32 = 0u;  // march hot path: d only
const VM_SHADE: u32    = 1u;  // settle hit: d + color (assoc-smin-ready)
const VM_OWNER: u32    = 2u;  // picking / analytic-normal owner: d + owner

// The fused VM result. DISTANCE consumes `.d`; SHADE consumes `.d`+`.color`;
// OWNER consumes the owner fields. Unused fields DCE away per mode.
struct VMResult {
    d: f32,             // signed distance (Lipschitz-w applied, DISTANCE/SHADE)
    color: vec3<f32>,   // material colour (SHADE)
    // [grad-walk:begin]
    grad: vec3<f32>,    // gradient of d at p (SHADE with vmGradOn; see vmGradBad)
    // [grad-walk:end]
    found: bool,        // owner well-defined (OWNER)
    ownerIdx: i32,      // surface-owning prim index (OWNER)
    ownerLocalP: vec3<f32>, // owner local (post-fold, pre-invMat) point (OWNER)
    ownerSign: f32,     // subtract/solidify sign flip (OWNER)
    // [field-frame:begin]
    // [analytic-normals:begin]
    ownerFrame: mat3x3<f32>, // actual cumulative encoded occurrence rotation
    // [analytic-normals:end]
    // [field-frame:end]
    seamDist: f32,      // Q11 lower bound on world distance to a seam (OWNER)
}

// OwnerAtHit — kept as the public OWNER return shape (solid_shade_common.wgsl
// (calcNormalFast) + vm_parity.rs read `.found` / `.ownerIdx` / `.ownerLocalP`
// / `.ownerSign`).
struct OwnerAtHit {
    found: bool,
    ownerIdx: i32,
    ownerLocalP: vec3<f32>,
    ownerSign: f32,
    // [field-frame:begin]
    // [analytic-normals:begin]
    ownerFrame: mat3x3<f32>,
    // [analytic-normals:end]
    // [field-frame:end]
    // Q11 — min over the walked boolean ops of max(|a|,|b|): a LOWER bound
    // on the world distance to that op's seam curve (a seam needs BOTH
    // operands at zero, so reaching it costs at least the larger operand
    // distance). 1e10 when the tape has no boolean ops. Valid on the bail
    // path too (partial min up to the bail op).
    seamDist: f32,
}

// [grad-walk:begin] — whether this walk computes the colour stack: a SHADE
// walk whose caller left `vmColourOn` set (a finite-difference tap clears
// it). The gradient-free module tests `mode == VM_SHADE` in its place.
fn vmColourWalk(mode: u32) -> bool {
    return mode == VM_SHADE && vmColourOn;
}
// [grad-walk:end]

// [grad-walk:begin] — the gradient channel's per-register / per-level marks
// (bit i = register or point-stack level i; both files hold at most 16).
fn vmBit(mask: u32, i: i32) -> bool {
    return ((mask >> u32(i)) & 1u) != 0u;
}

fn vmSetBit(mask: u32, i: i32, on: bool) -> u32 {
    let b = 1u << u32(i);
    return select(mask & ~b, mask | b, on);
}

fn vmCopyBit(mask: u32, src: i32, dst: i32) -> u32 {
    return vmSetBit(mask, dst, vmBit(mask, src));
}

// A combine's result is inexact when an operand that moves it (a partial that
// is not zero) is.
fn vmBadMix(mask: u32, ra: i32, wa: f32, rb: i32, wb: f32) -> bool {
    return (wa != 0.0 && vmBit(mask, ra)) || (wb != 0.0 && vmBit(mask, rb));
}
// [grad-walk:end]

// One op sat out, in the high bits of vmWalk's ptTop. Above any point stack depth
// (MAX_POINT_STACK is 16), and MAX_INSTRUCTIONS of them still fit an i32.
const VM_SIT_OUT_ONE: i32 = 4096;

fn vmWalk(p: vec3<f32>, mode: u32) -> VMResult {
    var res: VMResult;
    res.d = 1e10;
    res.color = vec3<f32>(0.8);
    res.found = false;
    res.ownerIdx = -1;
    res.ownerLocalP = vec3<f32>(0.0);
    res.ownerSign = 1.0;
    res.seamDist = 1e10;
    // [grad-walk:begin]
    res.grad = vec3<f32>(0.0);
    // [grad-walk:end]

    // SHADE/DISTANCE fast outs that evalChainColor had as early returns. Kept
    // here so the SHADE wrapper is a pure pass-through. (DISTANCE/OWNER never
    // took these — guarded by mode so the geometry walk is unchanged.) A
    // gradient or a finite-difference tap needs the walk itself.
    if (mode == VM_SHADE
        // [grad-walk:begin]
        && vmColourOn && !vmGradOn
        // [grad-walk:end]
    ) {
        if (numPrimitives <= 0) { res.color = vec3<f32>(0.8); return res; }
        if (numPrimitives == 1) { res.color = getPrimColor(0); return res; }
    }
    // [microbench:begin] — every counter of this walk sits in such a region;
    // the renderer cuts them from a wheel built without the feature.
    // The mode the microbench counters file this walk under: a SHADE walk
    // with its colour off is a finite-difference tap, which the counters have
    // always called a DISTANCE walk.
    // [grad-walk:begin]
    var countMode = mode;
    if (mode == VM_SHADE && !vmColourOn) { countMode = VM_DISTANCE; }
    // [grad-walk:end]
    // Phase SDF-chain-4A engagement. Count actual masked VM invocations, not
    // wrapper calls: brick normals that never fall back to the tape contribute
    // zero, while the four analytic FD probes contribute four.
    if (ENABLE_MICROBENCH) {
        // [grad-walk:begin]
        if (countMode == VM_DISTANCE && winnerMaskWalkKind == 1u) {
        // [grad-walk:end]
        // [lean-grad:begin]
        if (mode == VM_DISTANCE && winnerMaskWalkKind == 1u) {
        // [lean-grad:end]
            atomicAdd(&microbench.winner_normal_masked_walks, 1u);
            if (marchSkipSlot >= 0) {
                atomicAdd(&microbench.winner_normal_skip_walks, 1u);
            }
        }
        // [grad-walk:begin]
        if (countMode == VM_SHADE && winnerMaskWalkKind == 2u) {
        // [grad-walk:end]
        // [lean-grad:begin]
        if (mode == VM_SHADE && winnerMaskWalkKind == 2u) {
        // [lean-grad:end]
            atomicAdd(&microbench.winner_material_masked_walks, 1u);
            if (marchSkipSlot >= 0) {
                atomicAdd(&microbench.winner_material_skip_walks, 1u);
            }
        }
    }
    // [microbench:end]

    // Distance + Lipschitz REGISTER FILES. Each
    // value-producing op writes `reg[ins.dst]`; combines read `reg[ins.src_a]` /
    // `reg[ins.src_b]`. The Sethi-Ullman compiler bounds the live peak to the
    // boolean tree's Strahler number, so MAX_EVAL_REGISTERS never overflows
    // for a legal chain — the old MAX_EVAL_STACK_GPU=8 stack (whose silent
    // clip corrupted deep nests) is gone. C3 register ladder:
    // MAX_EVAL_REGISTERS / MAX_POINT_STACK are PER-PIPELINE-RUNG consts
    // (4/8/16, emitted by shaders.rs::wgsl_variant_consts; hard cap 16 = the
    // CPU value). The renderer only binds this module compiled at a rung
    // >= the scene's compiled register/point peak, so a smaller rung is pure
    // dead scratch capacity removed — measured −5.4%…−32.1% frame time,
    // pixel-identical.
    var sdfReg: array<f32, MAX_EVAL_REGISTERS>;
    // [lipschitz-w:begin] — the Lipschitz inverse: `wReg` and the point
    // stack's `.w`. Only a warp op or a lattice moves it off 1.0, so a module
    // with neither (`PrimAxes::warp` and `PrimAxes::lattice` false) carries
    // none of it: its point stack is plain vec3 (the [lean-w] lines) and its
    // epilogue drops the `* 1.0`, which is exact for every value.
    var wReg: array<f32, MAX_EVAL_REGISTERS>;
    // [lipschitz-w:end]
    // The point stack stays a STACK — folded only by real scopes + BOOL_SCOPE,
    // so its depth tracks scope nesting (shallow), not boolean nesting.
    // [lipschitz-w:begin]
    var ptStack: array<vec4<f32>, MAX_POINT_STACK>;
    // [lipschitz-w:end]
    // [lean-w:begin]
    var ptStack: array<vec3<f32>, MAX_POINT_STACK>;
    // [lean-w:end]
    var ptTop: i32 = 0;
    // [lipschitz-w:begin]
    ptStack[0] = vec4<f32>(p, 1.0);
    // [lipschitz-w:end]
    // [lean-w:begin]
    ptStack[0] = p;
    // [lean-w:end]
    // The register the LAST value-producing op wrote — the chain root's value
    // (NOT necessarily reg[0] once Sethi-Ullman emits a heavier target before
    // its source). `produced` gates the empty-tape fallback.
    var resultReg: i32 = 0;
    var produced: bool = false;
    // [field-frame:begin]
    var frameSafetyReg: array<f32, MAX_EVAL_REGISTERS>;
    var frameSafetyStack: array<f32, MAX_POINT_STACK>;
    frameSafetyStack[0] = 1.0;
    // [field-frame:end]
    // [field-lattice:begin]
    // Already-consumed residual, band-entry cap, lattice factor. The scalar
    // residual is never subtracted again; the other channels survive joins.
    var fieldMetaReg: array<vec2<f32>, MAX_EVAL_REGISTERS>;
    // [field-frame:begin]
    var fieldBiasReg: array<f32, MAX_EVAL_REGISTERS>;
    var fieldParentMeta: array<vec3<f32>, MAX_POINT_STACK>;
    // [field-frame:end]
    var fieldPointLattice: array<f32, MAX_POINT_STACK>;
    fieldPointLattice[0] = 1.0;
    // [field-lattice:end]
    // Summed FFD Newton residuals (factor-weighted) of every lattice warp
    // this walk crossed — subtracted once in the DISTANCE epilogue.
    var chainBias: f32 = 0.0;
    // Min over lattice ops of the band-entry step cap (march-only).
    var stepCap: f32 = 1e30;
    // Per-walk lattice factor product (see the vmLatticeW decl).
    vmLatticeW = 1.0;

    // SHADE colour register files (DCE'd in DISTANCE/OWNER).
    var cReg: array<vec3<f32>, MAX_EVAL_REGISTERS>;
    var kReg: array<f32, MAX_EVAL_REGISTERS>;

    // [grad-walk:begin] — the SHADE walk's GRADIENT channel: the shading
    // normal from the walk that also computes the colour, instead of four
    // more walks for a finite difference (solid_shade_common/normals.wgsl
    // `shadeNormalAndMaterial`). Each value op writes the gradient of its
    // distance next to it — the prim's own (`evalBasePrim`), then the chain
    // rule through every combine (`boolDual` partials). An op this channel
    // has no rule for marks its register INEXACT (`gBad`, a bit per
    // register), and the mark travels only along partials that are not zero:
    // a boolean's loser leaves it behind. A point op (mirror, array, the
    // warps, the lattice) marks the point-stack level it moved (`ptBad`), so
    // every prim evaluated under it is inexact. The walk's own verdict is
    // `vmGradBad`; an inexact walk shades by finite differences as before.
    // Runtime-gated by `vmGradOn`; a DISTANCE walk folds all of it away.
    var gReg: array<vec3<f32>, MAX_EVAL_REGISTERS>;
    var gBad: u32 = 0u;
    var ptBad: u32 = 0u;
    let gradOn = mode == VM_SHADE && vmGradOn;
    // [grad-walk:end]

    // [analytic-normals:begin] — the OWNER walk's state and every OWNER arm
    // below: its only kernel caller is `evalOwnerAtHit` (the analytic-normal
    // arm, `shaders::ANALYTIC_NORMALS_AXIS`), so a module composed without it
    // never walks in OWNER mode and carries none of them. Each arm is the
    // `mode == VM_OWNER` side of a branch; where it had an `else`, that else
    // block is what remains.
    // OWNER tracking register files (DCE'd in DISTANCE/SHADE).
    var ownReg: array<i32, MAX_EVAL_REGISTERS>;
    var ownLP: array<vec3<f32>, MAX_EVAL_REGISTERS>;
    var ownSgn: array<f32, MAX_EVAL_REGISTERS>;
    // [field-frame:begin]
    var ownOccurrence: array<i32, MAX_EVAL_REGISTERS>;
    // [field-frame:end]
    // creaseEps drives OWNER's crease/blend bail bands. Same source as the v3
    // evalOwnerAtHit (frame renderParams.x * 3).
    let creaseEps = {{EASEL_OWNER_CREASE_TOLERANCE}};
    // OWNER bails (returns found=false) on any unsupported op / non-L2 profile
    // / crease band / blend band / stack underflow. We model the v3 walker's
    // mid-loop `return result;` as: set ownerBail + break. DISTANCE/SHADE keep
    // running through those same opcodes (the bail is mode-gated).
    var ownerBail: bool = false;
    // Q11 seam-distance tracker (OWNER only; DCE'd with the owner files).
    var seamDist: f32 = 1e10;
    // [analytic-normals:end]

    // [array-axis:begin] — the array neighbour state. An array-free module
    // (`PrimAxes::array` false) carries none of it: no neighbour points, no
    // second `evalBasePrim` per OP_EVAL_PRIM, no OP_ARRAY arm.
    // Array neighbor state (DISTANCE/SHADE): the other copies an array fold
    // listed (up to 6, nearest first — byte-mirror of the CPU evaluator's
    // MAX_ARRAY_NEIGHBORS), kept until the next OP_EVAL_PRIM merges the ones
    // that matter with the nearest copy SYMMETRICALLY (opSmoothUnionN): a
    // candidate set that changed at a cell bisector would tear the field
    // there. On the reach path only (`arrayReach`, an OP_ARRAY that carries
    // its content's reach) `arrayNeighborLb` bounds each listed copy's value
    // from below; an array whose copies stay in their cells never writes or
    // reads it (see the merge).
    var arrayNeighborCount: u32 = 0u;
    var arrayNeighborPts: array<vec3<f32>, 6>;
    var arrayNeighborSmooth: f32 = 0.0;
    var arrayReach: bool = false;
    var arrayNeighborLb: array<f32, 6>;
    // [array-stack:begin]
    // Arrays stack (`PrimAxes::array_stack`): the instruction index of an
    // OP_ARRAY deferred to the prim right after it — it found an outer
    // array's copies listed, and the merge folds each of them through it as
    // well as the centre — or -1. The list stays the outer array's.
    var arrayInner: i32 = -1;
    // [array-stack:end]
    // [array-axis:end]

    // DISTANCE precomputes the loop bound; OWNER/SHADE used the inline `i <
    // instrCount && i < MAX_INSTRUCTIONS` guard. `min(...)` is equivalent and
    // lets all three modes share one bound expression.
    let loopN: i32 = min(instrCount, i32(MAX_INSTRUCTIONS));
    for (var k: i32 = 0; k < loopN; k = k + 1) {
        // A lane whose scope test passed sits out the ops it may skip
        // (OP_BOOL_SCOPE below), counted in ptTop's high bits.
        if (ptTop >= VM_SIT_OUT_ONE) {
            ptTop = ptTop - VM_SIT_OUT_ONE;
            continue;
        }
        // Bake tape skip — the brick bake pre-computes a per-brick
        // skip mask (masked leaf evals + their collapsed union/subtract
        // joins) and the walk drops those ops with one bit test. Every
        // non-bake composition injects the `return false` stub, which the
        // driver folds away once it inlines it.
        // [field-tape:begin]
        if (!fieldTapeOn && bakeTapeSkip(k)) {
        // [field-tape:end]
        // [lean-field-tape:begin]
        if (bakeTapeSkip(k)) {
        // [lean-field-tape:end]
            continue;
        }
        // [microbench:begin]
        // Microbench: count every fetched/executed tape slot
        // (DISTANCE only — skip-bit loop tops above are intentionally not
        // counted, and the v3 owner/color walks had no counter).
        if (ENABLE_MICROBENCH) {
            // [grad-walk:begin]
            if (countMode == VM_DISTANCE) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_DISTANCE) {
            // [lean-grad:end]
                atomicAdd(&microbench.instr_evals, 1u);
            // [grad-walk:begin]
            } else if (countMode == VM_SHADE) {
            // [grad-walk:end]
            // [lean-grad:begin]
            } else if (mode == VM_SHADE) {
            // [lean-grad:end]
                atomicAdd(&microbench.shade_instr_evals, 1u);
            }
        }
        // [microbench:end]
        let i: i32 = k;
        let ins = getInstructionEntry(i);
        // [profile-program:begin]
        if (ins.op_type == i32(OP_PROFILE_LEAF)) {
            let entry = getPrimParamEntry(ins.idx);
            let local = (getPrimInvMatrix(ins.idx) * vec4<f32>(ptStack[ptTop].xyz, 1.0)).xyz;
            // A revolved owner reads its program at (radius, height).
            var planar = local.xy;
            if (ins.aux1 != 0.0) { planar = vec2<f32>(vmProfileLength(local.xz), local.y); }
            sdfReg[ins.dst] = vmProfileLeaf(entry.curveVertStart, ins._pad0, planar);
            // Phi is local and unscaled. Only its final lift publishes Solid
            // factor, correction, material, owner and gradient metadata.
            continue;
        }
        if (ins.op_type == i32(OP_PROFILE_COMBINE)) {
            let a = sdfReg[ins.src_a];
            let b = sdfReg[ins.src_b];
            sdfReg[ins.dst] = vmProfileCombine(ins.idx, a, b, ins.blend);
            continue;
        }
        if (ins.op_type == i32(OP_PROFILE_LIFT)) {
            let entry = getPrimParamEntry(ins.idx);
            let local = (getPrimInvMatrix(ins.idx) * vec4<f32>(ptStack[ptTop].xyz, 1.0)).xyz;
            let phi = sdfReg[ins.src_a];
            let dst = ins.dst;
            if (ins.aux1 != 0.0) {
                sdfReg[dst] = phi * entry.minScale;
            } else {
                sdfReg[dst] = vmProfileLift(entry.curveVertStart, phi, local.z, ins.profile, ins.smoothR)
                    * entry.minScale;
            }
            // [lipschitz-w:begin]
            wReg[dst] = ptStack[ptTop].w;
            // [lipschitz-w:end]
            // [field-frame:begin]
            frameSafetyReg[dst] = frameSafetyStack[ptTop];
            // [field-frame:end]
            // [field-lattice:begin]
            fieldMetaReg[dst] = vec2<f32>(stepCap, vmLatticeW);
            // [field-frame:begin]
            fieldBiasReg[dst] = 0.0;
            // [field-frame:end]
            // [field-lattice:end]
            // [grad-walk:begin]
            if (gradOn) {
                gReg[dst] = vec3<f32>(0.0);
                gBad = vmSetBit(gBad, dst, true);
            }
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                cReg[dst] = getPrimColor(ins.idx);
                kReg[dst] = getPrimBlend(ins.idx);
            }
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                ownReg[dst] = ins.idx;
                ownLP[dst] = local;
                ownSgn[dst] = 1.0;
                // [field-frame:begin]
                ownOccurrence[dst] = i;
                // [field-frame:end]
            }
            // [analytic-normals:end]
            resultReg = dst;
            produced = true;
            continue;
        }
        // [profile-program:end]
        // [field-frame:begin]
        if (ins.op_type == i32(OP_FRAME_ENTER)) {
            let entry = getMirrorEntry(ins.idx);
            let rotation = vmFieldRotation(entry);
            let childPoint = transpose(rotation) * (ptStack[ptTop].xyz - entry.origin.xyz);
            let next = ptTop + 1;
            frameSafetyStack[next] = vmFieldSafetyProduct(frameSafetyStack[ptTop], vmFieldFrameSafety(entry));
            // [field-lattice:begin]
            fieldParentMeta[next] = vec3<f32>(chainBias, stepCap, vmLatticeW);
            chainBias = 0.0;
            stepCap = 1e30;
            vmLatticeW = 1.0;
            fieldPointLattice[next] = 1.0;
            // [field-lattice:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = vmCopyBit(ptBad, ptTop, next); }
            // [grad-walk:end]
            ptTop = next;
            // [lipschitz-w:begin]
            ptStack[ptTop] = vec4<f32>(childPoint, 1.0);
            // [lipschitz-w:end]
            // [lean-w:begin]
            ptStack[ptTop] = childPoint;
            // [lean-w:end]
            continue;
        }
        if (ins.op_type == i32(OP_FRAME_EXIT)) {
            let source = ins.src_a;
            let dst = ins.dst;
            let raw = sdfReg[source];
            // [lipschitz-w:begin]
            let childW = wReg[source];
            let outputW = ptStack[ptTop - 1].w * childW;
            // [lipschitz-w:end]
            // [lean-w:begin]
            let childW = 1.0;
            // [lean-w:end]
            var value = raw;
            if (chainBias != 0.0) { value = raw - chainBias / childW; }
            // [field-lattice:begin]
            let parent = fieldParentMeta[ptTop];
            let child = fieldMetaReg[source];
            let parentW = ptStack[ptTop - 1].w;
            fieldBiasReg[dst] = parentW * (fieldBiasReg[source] + chainBias);
            fieldMetaReg[dst] = vec2<f32>(
                min(parent.y, parentW * min(child.x, stepCap)),
                parent.z * min(child.y, vmLatticeW));
            chainBias = parent.x;
            stepCap = parent.y;
            vmLatticeW = parent.z;
            fieldPointLattice[ptTop - 1] = parent.z;
            // [field-lattice:end]
            frameSafetyReg[dst] = frameSafetyReg[source];
            // [grad-walk:begin]
            if (gradOn) {
                gReg[dst] = vmFieldRotation(getMirrorEntry(ins.idx)) * gReg[source];
                gBad = vmCopyBit(gBad, source, dst);
            }
            // [grad-walk:end]
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                ownReg[dst] = ownReg[source];
                ownLP[dst] = ownLP[source];
                ownSgn[dst] = ownSgn[source];
                ownOccurrence[dst] = ownOccurrence[source];
            }
            // [analytic-normals:end]
            cReg[dst] = cReg[source];
            kReg[dst] = kReg[source];
            ptTop = ptTop - 1;
            sdfReg[dst] = value;
            // [lipschitz-w:begin]
            wReg[dst] = outputW;
            // [lipschitz-w:end]
            resultReg = dst;
            produced = true;
            continue;
        }
        // [field-frame:end]
        // [field-union-n:begin]
        if (ins.op_type == i32(OP_SMOOTH_UNION_N)) {
            let count = u32(ins.idx);
            var values: array<f32, 16>;
            // [lipschitz-w:begin]
            var factor = 1.0;
            // [lipschitz-w:end]
            // [field-frame:begin]
            var safety = 1.0;
            // [field-frame:end]
            // [field-lattice:begin]
            var metadata = vec2<f32>(1e30, 1.0);
            // [field-frame:begin]
            var consumed = 0.0;
            // [field-frame:end]
            // [field-lattice:end]
            var reach = 0.0;
            for (var n = 0u; n < count; n = n + 1u) {
                let source = vmFieldSelector(ins, n);
                values[n] = sdfReg[source];
                reach = max(reach, kReg[source]);
                // [lipschitz-w:begin]
                factor = min(factor, wReg[source]);
                // [lipschitz-w:end]
                // [field-frame:begin]
                safety = min(safety, frameSafetyReg[source]);
                // [field-frame:end]
                // [field-lattice:begin]
                let child = fieldMetaReg[source];
                metadata = min(metadata, child);
                // [field-frame:begin]
                consumed = max(consumed, fieldBiasReg[source]);
                // [field-frame:end]
                // [field-lattice:end]
            }
            let projection = vmFieldProject(values, count, ins.blend);
            let selected = vmFieldSelector(ins, projection.first);
            var color = cReg[selected];
            // [grad-walk:begin]
            var gradient = vec3<f32>(0.0);
            var badGradient = false;
            if (gradOn) { gradient = gReg[selected]; badGradient = vmBit(gBad, selected); }
            // [grad-walk:end]
            // [grad-walk:begin]
            let needWeights = vmColourWalk(mode) || gradOn;
            // [grad-walk:end]
            // [lean-grad:begin]
            let needWeights = mode == VM_SHADE;
            // [lean-grad:end]
            if (projection.active_count > 1u && needWeights) {
                color = vec3<f32>(0.0);
                // [grad-walk:begin]
                gradient = vec3<f32>(0.0);
                badGradient = false;
                // [grad-walk:end]
                for (var n = 0u; n < count; n = n + 1u) {
                    let weight = max(projection.threshold - (values[n] - projection.minimum), 0.0) / ins.blend;
                    if (weight > 0.0) {
                        let source = vmFieldSelector(ins, n);
                        color = color + weight * cReg[source];
                        // [grad-walk:begin]
                        if (gradOn) {
                            gradient = gradient + weight * gReg[source];
                            badGradient = badGradient || vmBit(gBad, source);
                        }
                        // [grad-walk:end]
                    }
                }
            }
            // All selected scalar/color/gradient/metadata inputs are consumed
            // before this first destination write, including src=dst aliases.
            let dst = ins.dst;
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                if (projection.active_count > 1u) { ownerBail = true; break; }
                ownReg[dst] = ownReg[selected];
                ownLP[dst] = ownLP[selected];
                ownSgn[dst] = ownSgn[selected];
                // [field-frame:begin]
                ownOccurrence[dst] = ownOccurrence[selected];
                // [field-frame:end]
            }
            // [analytic-normals:end]
            sdfReg[dst] = projection.value;
            cReg[dst] = color;
            kReg[dst] = reach;
            // [grad-walk:begin]
            if (gradOn) { gReg[dst] = gradient; gBad = vmSetBit(gBad, dst, badGradient); }
            // [grad-walk:end]
            // [lipschitz-w:begin]
            wReg[dst] = factor;
            // [lipschitz-w:end]
            // [field-frame:begin]
            frameSafetyReg[dst] = safety;
            // [field-frame:end]
            // [field-lattice:begin]
            fieldMetaReg[dst] = metadata;
            // [field-frame:begin]
            fieldBiasReg[dst] = consumed;
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = dst;
            produced = true;
            continue;
        }
        // [field-union-n:end]
        if (ins.op_type == i32(OP_PUSH_POINT)) {
            // OWNER (v3): point-stack ops don't affect owner tracking; with no
            // fold ops permitted it bails before reaching any, so ptStack is
            // unused there. DISTANCE/SHADE push the point.
            ptTop = min(ptTop + 1, i32(MAX_POINT_STACK) - 1);
            ptStack[ptTop] = ptStack[ptTop - 1];
            // [field-lattice:begin]
            fieldPointLattice[ptTop - 1] = vmLatticeW;
            fieldPointLattice[ptTop] = vmLatticeW;
            // [field-lattice:end]
            // [field-frame:begin]
            frameSafetyStack[ptTop] = frameSafetyStack[ptTop - 1];
            // [field-frame:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = vmCopyBit(ptBad, ptTop - 1, ptTop); }
            // [grad-walk:end]
        }
        else if (ins.op_type == i32(OP_POP_POINT)) {
            ptTop = max(ptTop - 1, 0);
            // [field-lattice:begin]
            if (fieldTapeOn) { vmLatticeW = fieldPointLattice[ptTop]; }
            // [field-lattice:end]
        }
        else if (ins.op_type == i32(OP_MIRROR)) {
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            // [lipschitz-w:begin]
            let prevW = ptStack[ptTop].w;
            ptStack[ptTop] = vec4<f32>(applyPrimMirror(ins.idx, ptStack[ptTop].xyz), prevW);
            // [lipschitz-w:end]
            // [lean-w:begin]
            ptStack[ptTop] = applyPrimMirror(ins.idx, ptStack[ptTop].xyz);
            // [lean-w:end]
            // [array-axis:begin]
            for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                arrayNeighborPts[ni] = applyPrimMirror(ins.idx, arrayNeighborPts[ni]);
            }
            // [array-axis:end]
        }
        else if (ins.op_type == i32(OP_EVAL_PRIM)) {
            let dst = ins.dst;
            // Per-tile prim
            // pruning. `activePrimMask` is the 32-bit per-(tile, chain)
            // bitmask the caller set before invoking the VM; `0xFFFFFFFF`
            // (default) preserves canonical behaviour. Bit = idx >>
            // primMaskShift (group granularity — exact per-prim for chains
            // <= 32 prims, 2^shift prims per bit above; no more 32-prim
            // cliff). min() guards the WGSL shift-mod-32 wrap for a corrupt
            // out-of-range tape idx.
            //
            // The per-chain instruction live mask
            // (`ChainDrawData.instr_live_mask_lo/hi`) is not consulted: every
            // producer writes all ones and `chain_finalize` refuses anything
            // else, and with all ones its DISTANCE-only test was true for
            // every instruction — the mask, its select, shift and compares
            // were per-eval work and live registers for a constant.
            let isActive: bool =
                // [field-tape:begin]
                fieldTapeOn ||
                // [field-tape:end]
                ((activePrimMask >> min(u32(ins.idx) >> primMaskShift, 31u)) & 1u) != 0u;
            var d: f32;
            if (isActive) {
                // [microbench:begin]
                // Count live OP_EVAL_PRIM instructions after every mask/live
                // proof. Unlike instr_evals, this exposes Phase 4A's savings.
                if (ENABLE_MICROBENCH) {
                    // [grad-walk:begin]
                    if (countMode == VM_DISTANCE) {
                    // [grad-walk:end]
                    // [lean-grad:begin]
                    if (mode == VM_DISTANCE) {
                    // [lean-grad:end]
                        atomicAdd(&microbench.distance_prim_evals, 1u);
                    // [grad-walk:begin]
                    } else if (countMode == VM_SHADE) {
                    // [grad-walk:end]
                    // [lean-grad:begin]
                    } else if (mode == VM_SHADE) {
                    // [lean-grad:end]
                        atomicAdd(&microbench.shade_prim_evals, 1u);
                    }
                }
                // [microbench:end]
                // OWNER evaluates the bare prim at the world point `p` (v3
                // passed `p` directly — no array/fold support). DISTANCE/
                // SHADE evaluate at the (possibly folded) current point and
                // merge array neighbours.
                // [field-frame:begin]
                let evalP = ptStack[ptTop].xyz;
                // [field-frame:end]
                // [lean-field-frame:begin]
                let evalP = select(ptStack[ptTop].xyz, p, mode == VM_OWNER);
                // [lean-field-frame:end]
                // [grad-walk:begin]
                d = evalBasePrim(ins.idx, evalP,
                    // [box-taper-axis:begin]
                    ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                    // [box-taper-axis:end]
                    gradOn);
                if (gradOn) {
                    gReg[dst] = vmPrimGrad;
                    gBad = vmSetBit(gBad, dst, vmPrimGradBad || vmBit(ptBad, ptTop));
                }
                // [grad-walk:end]
                // [lean-grad:begin]
                d = evalBasePrim(ins.idx, evalP,
                    // [box-taper-axis:begin]
                    ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                    // [box-taper-axis:end]
                    );
                // [lean-grad:end]
                // [array-axis:begin] — the neighbour merge
                // [array-single:begin]
                if (mode != VM_OWNER && arrayNeighborCount > 0u) {
                    // ONE neighbour loop for both merges: evalBasePrim inlines
                    // the whole prim switch (the curve walks included) at every
                    // call site, in every VM copy of every kernel, so the
                    // smooth and the hard merge share the walk and choose per
                    // value.
                    //
                    // A copy whose lower bound already clears `min + k` is
                    // left alone: its value is at least that, and nothing at or
                    // past `min + k` changes a union or its blend
                    // (opSmoothUnionN gives such a value zero weight). The
                    // running minimum only falls, so a copy that could be
                    // skipped once stays skippable — the result is the merge
                    // of every listed copy. Without a reach no bound clears
                    // anything and all of them are evaluated.
                    //
                    // Smooth: the evaluated copies merge in ONE symmetric N-way
                    // smin (pairwise smin is non-associative, so chaining it
                    // tears at cell bisectors where the fold relabels centre vs
                    // neighbour). Hard: a running min. `cands` is written only
                    // on the smooth path, so the hard path gains no stores.
                    // Byte-mirror of domain_ops/array.rs array_merge.
                    let smoothN = arrayNeighborSmooth > 0.0001;
                    let kN = select(0.0, arrayNeighborSmooth, smoothN);
                    var cands: array<f32, 7>;
                    var candCount = 1u;
                    if (smoothN) {
                        cands[0] = d;
                    }
                    for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                        if (arrayReach && arrayNeighborLb[ni] >= d + kN) { continue; }
                        // [grad-walk:begin]
                        let dn = evalBasePrim(ins.idx, arrayNeighborPts[ni],
                            // [box-taper-axis:begin]
                            ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                            // [box-taper-axis:end]
                            false);
                        // [grad-walk:end]
                        // [lean-grad:begin]
                        let dn = evalBasePrim(ins.idx, arrayNeighborPts[ni],
                            // [box-taper-axis:begin]
                            ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                            // [box-taper-axis:end]
                            );
                        // [lean-grad:end]
                        d = min(d, dn);
                        if (smoothN) {
                            cands[candCount] = dn;
                            candCount = candCount + 1u;
                        }
                    }
                    if (smoothN) {
                        d = opSmoothUnionN(cands, candCount, arrayNeighborSmooth);
                    }
                    arrayNeighborCount = 0u;
                }
                // [array-single:end]
                // [array-stack:begin]
                if (mode != VM_OWNER && (arrayNeighborCount > 0u || arrayInner >= 0)) {
                    // The single-array merge above, by groups, with ONE
                    // neighbour loop still (evalBasePrim inlines the whole prim
                    // switch at every call site): each group of copies merges
                    // with the inner blend, then the groups with the outer
                    // one. One array is one group, the listed copies: the
                    // single-array merge value for value.
                    //
                    // Stacked (`arrayInner`, an array deferred to this prim):
                    // the list holds the outer array's copies. Group 0 is the
                    // inner array's window around the centre (folded again
                    // from the level below, the point the deferred array
                    // received), group g the inner array's fold of the g-th
                    // outer copy, its nearest copy first and every copy
                    // bounded by the outer copy's bound where that is
                    // stronger. A copy is left alone past
                    // `min + kOut + 1.5·kIn` (domain_ops/array.rs array_merge
                    // says why that changes nothing). Byte-mirror of
                    // array_merge.
                    let stacked = arrayInner >= 0;
                    var innerIns: InstructionEntry;
                    if (stacked) {
                        innerIns = getInstructionEntry(arrayInner);
                    }
                    let kRaw = select(arrayNeighborSmooth, innerIns.blend, stacked);
                    let kIn = select(0.0, kRaw, kRaw > 0.0001);
                    let kOut = select(0.0, arrayNeighborSmooth, stacked && arrayNeighborSmooth > 0.0001);
                    let clear = select(kIn, kOut + 1.5 * kIn, stacked);
                    let blended = kIn > 0.0 || kOut > 0.0;
                    let dCentre = d;
                    let groupsN = select(1u, arrayNeighborCount + 1u, stacked);
                    var merged: array<f32, 7>;
                    var groups = 0u;
                    for (var g = 0u; g < groupsN; g = g + 1u) {
                        var f: ArrayReachFold;
                        var bound = ARRAY_LB_ALWAYS;
                        var own = 0u;
                        if (stacked) {
                            var q = ptStack[ptTop - 1].xyz;
                            if (g > 0u) {
                                q = arrayNeighborPts[g - 1u];
                                if (arrayReach) {
                                    bound = arrayNeighborLb[g - 1u];
                                }
                                own = 1u;
                            }
                            f = applyArrayFoldOf(innerIns, q);
                        } else {
                            f.count = arrayNeighborCount;
                            f.pts = arrayNeighborPts;
                            for (var i = 0u; i < 6u; i = i + 1u) {
                                f.lb[i] = select(ARRAY_LB_ALWAYS, arrayNeighborLb[i], arrayReach);
                            }
                        }
                        var cands: array<f32, 7>;
                        var n = 0u;
                        if (g == 0u) {
                            cands[0] = dCentre;
                            n = 1u;
                        }
                        for (var c = 0u; c < f.count + own; c = c + 1u) {
                            var pt = f.folded;
                            var lb = bound;
                            if (c >= own) {
                                pt = f.pts[c - own];
                                lb = max(bound, f.lb[c - own]);
                            }
                            if (lb >= d + clear) { continue; }
                            // [grad-walk:begin]
                            let dn = evalBasePrim(ins.idx, pt,
                                // [box-taper-axis:begin]
                                ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                                // [box-taper-axis:end]
                                false);
                            // [grad-walk:end]
                            // [lean-grad:begin]
                            let dn = evalBasePrim(ins.idx, pt,
                                // [box-taper-axis:begin]
                                ins._pad0, vec4<f32>(ins.blend, ins.profile, ins.smoothR, ins.aux1),
                                // [box-taper-axis:end]
                                );
                            // [lean-grad:end]
                            d = min(d, dn);
                            if (blended) {
                                cands[n] = dn;
                                n = n + 1u;
                            }
                        }
                        if (blended && n > 0u) {
                            merged[groups] = opSmoothUnionN(cands, n, kIn);
                            groups = groups + 1u;
                        }
                    }
                    if (blended) {
                        d = opSmoothUnionN(merged, groups, kOut);
                    }
                    arrayNeighborCount = 0u;
                    arrayInner = -1;
                }
                // [array-stack:end]
                // [array-axis:end] — the neighbour merge
            } else {
                // Pruned by the per-tile prim mask: substitute a large
                // constant so the surrounding `min`/`max` boolean ops discard
                // this primitive without us paying for the analytical eval.
                // Same value the CPU-side envelope cull uses. Clearing the
                // array-neighbor state keeps the state-machine in sync with
                // the eager path.
                d = 1.0e10;
                // [array-axis:begin]
                arrayNeighborCount = 0u;
                // [array-stack:begin]
                arrayInner = -1;
                // [array-stack:end]
                // [array-axis:end]
                // [grad-walk:begin]
                if (gradOn) {
                    gReg[dst] = vec3<f32>(0.0);
                    gBad = vmSetBit(gBad, dst, false);
                }
                // [grad-walk:end]
            }
            sdfReg[dst] = d;
            // [field-frame:begin]
            frameSafetyReg[dst] = frameSafetyStack[ptTop];
            // [field-frame:end]
            // [field-lattice:begin]
            fieldMetaReg[dst] = vec2<f32>(stepCap, vmLatticeW);
            // [field-frame:begin]
            fieldBiasReg[dst] = 0.0;
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = dst;
            produced = true;
            // [lipschitz-w:begin]
            // Carry the current scope's Lipschitz inverse (set by the most
            // recent OP_TWIST/OP_BEND, 1.0 outside any deform). Combine
            // boolean/emboss propagates via min(); the chain's final
            // accumulated w is applied once at the bottom of the walk.
            wReg[dst] = ptStack[ptTop].w;
            // [lipschitz-w:end]
            // [grad-walk:begin]
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                cReg[dst] = getPrimColor(ins.idx);
                kReg[dst] = getPrimBlend(ins.idx);
            }
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                // OWNER tracks the local (pre-fold) point for the analytic
                // gradient; it never folds, so the world point IS the local-
                // matrix input (matches v3 evalOwnerAtHit's
                // `getPrimInvMatrix`). Hydrated HERE, inside the OWNER arm,
                // so DISTANCE/SHADE structurally never pay the 64 B inverse-
                // matrix load + ~16 FMA per EVAL_PRIM (previously hoisted
                // above this branch and left for the driver to DCE).
                let ownInvMat = getPrimInvMatrix(ins.idx);
                ownReg[dst] = ins.idx;
                // [field-frame:begin]
                ownLP[dst] = (ownInvMat * vec4<f32>(ptStack[ptTop].xyz, 1.0)).xyz;
                ownOccurrence[dst] = i;
                // [field-frame:end]
                // [lean-field-frame:begin]
                ownLP[dst] = (ownInvMat * vec4<f32>(p, 1.0)).xyz;
                // [lean-field-frame:end]
                ownSgn[dst] = 1.0;
            }
            // [analytic-normals:end]
        }
        else if (ins.op_type == i32(OP_HARD_BOOLEAN)) {
            // Register operands: a = src_a, b = src_b, dst = dst
            // (== src_a). The owner walk writes its result into dst too.
            let ra = ins.src_a; let rb = ins.src_b; let rd = ins.dst;
            let a = sdfReg[ra];
            let b = sdfReg[rb];
            // [lipschitz-w:begin]
            let wB = wReg[rb];
            // [lipschitz-w:end]
            let op = ins.idx;
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                let ao = ownReg[ra]; let alp = ownLP[ra]; let asg = ownSgn[ra];
                let bo = ownReg[rb]; let blp = ownLP[rb]; let bs = ownSgn[rb];
                // [field-frame:begin]
                let aoOccurrence = ownOccurrence[ra];
                let boOccurrence = ownOccurrence[rb];
                // [field-frame:end]
                // Q11 — before any bail so a bailing op still contributes.
                seamDist = min(seamDist, max(abs(a), abs(b)));
                if (u32(op) == BOOL_OP_UNION) {
                    // union: min(a, b). Crease when a ≈ b.
                    if (abs(a - b) < creaseEps) { ownerBail = true; break; }
                    if (b < a) { sdfReg[rd] = b; ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else       { sdfReg[rd] = a; ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                } else if (u32(op) == BOOL_OP_SUBTRACT) {
                    // subtract: max(a, -b). Crease when a ≈ -b.
                    if (abs(a + b) < creaseEps) { ownerBail = true; break; }
                    if (-b > a) { sdfReg[rd] = -b; ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = -bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else        { sdfReg[rd] = a;  ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                } else /* BOOL_OP_INTERSECT */ {
                    // intersect: max(a, b). Crease when a ≈ b.
                    if (abs(a - b) < creaseEps) { ownerBail = true; break; }
                    if (b > a) { sdfReg[rd] = b; ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else       { sdfReg[rd] = a; ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                }
            } else
            // [analytic-normals:end]
            {
                // DISTANCE / SHADE geometry op.
                let cB = cReg[rb]; let kB = kReg[rb];
                let cA = cReg[ra]; let kA = kReg[ra];
                // [lipschitz-w:begin]
                let wA = wReg[ra];
                // [lipschitz-w:end]
                if (u32(op) == BOOL_OP_UNION)          { sdfReg[rd] = min(a, b); }
                else if (u32(op) == BOOL_OP_SUBTRACT)  { sdfReg[rd] = max(a, -b); }
                else /* BOOL_OP_INTERSECT */           { sdfReg[rd] = max(a, b); }
                // [grad-walk:begin]
                if (gradOn) {
                    // The three arms above, read as they read the code.
                    let hardOp = select(
                        select(i32(BOOL_OP_INTERSECT), i32(BOOL_OP_SUBTRACT), u32(op) == BOOL_OP_SUBTRACT),
                        i32(BOOL_OP_UNION), u32(op) == BOOL_OP_UNION);
                    let wv = boolDual(a, b, hardOp, 0.0, 0.0, 0.0);
                    gBad = vmSetBit(gBad, rd, vmBadMix(gBad, ra, wv.y, rb, wv.z));
                    gReg[rd] = wv.y * gReg[ra] + wv.z * gReg[rb];
                }
                // [grad-walk:end]
                // [lipschitz-w:begin]
                wReg[rd] = min(wA, wB);
                // [lipschitz-w:end]
                // [grad-walk:begin]
                if (vmColourWalk(mode)) {
                // [grad-walk:end]
                // [lean-grad:begin]
                if (mode == VM_SHADE) {
                // [lean-grad:end]
                    if (ins.aux1 < 0.0) {
                        // Material Blend < 0 = the CARVE marker (a carve
                        // compiles to this plain opcode when its offset is
                        // 0): the target carries no material, so the carved
                        // face keeps the base colour + reach. A Boolean's
                        // Material Blend is RNA-clamped ≥ 0 and never lands
                        // here.
                        cReg[rd] = cA;
                        kReg[rd] = kA;
                    } else {
                        // Hard SDF op. Immediate colour seam = min(kA, kB) —
                        // both operands must agree to blend (one at 0 → hard).
                        let kCol = min(kA, kB);
                        let h = blendH(a, b, kCol, op);
                        cReg[rd] = mix(cA, cB, vec3<f32>(h));
                        // Inherited k = max(kA, kB) so a future neighbour can
                        // still blend with the looser side of this pair.
                        kReg[rd] = max(kA, kB);
                    }
                }
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyReg[rb]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            let fieldB = fieldMetaReg[rb];
            fieldMetaReg[rd] = min(fieldA, fieldB);
            // [field-frame:begin]
            fieldBiasReg[rd] = max(fieldBiasReg[ra], fieldBiasReg[rb]);
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_BOOLEAN)) {
            // OWNER non-L2-profile bail (v3 ordering preserved).
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                let iProfile = i32(ins.profile + 0.5);
                if (iProfile != 0) { ownerBail = true; break; }
            }
            // [analytic-normals:end]
            let ra = ins.src_a; let rb = ins.src_b; let rd = ins.dst;
            let a = sdfReg[ra];
            let b = sdfReg[rb];
            // [lipschitz-w:begin]
            let wB = wReg[rb];
            // [lipschitz-w:end]
            let op = ins.idx;
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                let ao = ownReg[ra]; let alp = ownLP[ra]; let asg = ownSgn[ra];
                let bo = ownReg[rb]; let blp = ownLP[rb]; let bs = ownSgn[rb];
                // [field-frame:begin]
                let aoOccurrence = ownOccurrence[ra];
                let boOccurrence = ownOccurrence[rb];
                // [field-frame:end]
                // Q11 — before any bail so a bailing op still contributes.
                seamDist = min(seamDist, max(abs(a), abs(b)));
                let k = ins.blend;
                // Inline L2 smooth-min/max (from booleans.wgsl's
                // opSmoothUnion family) to avoid dragging
                // applyBooleanWithProfile's 15-case switch into the
                // analytic owner walk's compile — that duplication is
                // what made the driver stall on first paint. `ins.idx`
                // holds a smooth-op value; the owner walk supports only
                // the three primary smooth ops (matching the post-
                // to_hard() trio of the dispatch above) — every other
                // smooth code falls through to the intersect arm (a
                // characterized v3 quirk vm_parity.rs LOCKS).
                if (u32(op) == BOOL_OP_UNION) {
                    // smooth union: min(a, b) - h^2 * k * 0.25
                    if (k > 0.0001 && abs(a - b) < k) { ownerBail = true; break; }
                    let h = max(k - abs(a - b), 0.0) / max(k, 1e-6);
                    sdfReg[rd] = min(a, b) - h * h * k * 0.25;
                    if (b < a) { ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else       { ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                } else if (u32(op) == BOOL_OP_SUBTRACT) {
                    // smooth subtract: max(a, -b) + h^2 * k * 0.25
                    if (k > 0.0001 && abs(a + b) < k) { ownerBail = true; break; }
                    let h = max(k - abs(a + b), 0.0) / max(k, 1e-6);
                    sdfReg[rd] = max(a, -b) + h * h * k * 0.25;
                    if (-b > a) { ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = -bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else        { ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                } else /* BOOL_OP_INTERSECT (and every smooth-op fallthrough) */ {
                    // smooth intersect: max(a, b) + h^2 * k * 0.25
                    if (k > 0.0001 && abs(a - b) < k) { ownerBail = true; break; }
                    let h = max(k - abs(a - b), 0.0) / max(k, 1e-6);
                    sdfReg[rd] = max(a, b) + h * h * k * 0.25;
                    if (b > a) { ownReg[rd] = bo; ownLP[rd] = blp; ownSgn[rd] = bs;
                        // [field-frame:begin]
                        ownOccurrence[rd] = boOccurrence;
                        // [field-frame:end]
                    }
                    else       { ownReg[rd] = ao; ownLP[rd] = alp; ownSgn[rd] = asg;
                        // [field-frame:begin]
                        ownOccurrence[rd] = aoOccurrence;
                        // [field-frame:end]
                    }
                }
            } else
            // [analytic-normals:end]
            {
                // DISTANCE / SHADE geometry op — defer to the full
                // profile-aware routine so every profile / chamfer-smooth
                // combination is honoured byte-for-byte.
                let cB = cReg[rb]; let kB = kReg[rb];
                let cA = cReg[ra]; let kA = kReg[ra];
                // [lipschitz-w:begin]
                let wA = wReg[ra];
                // [lipschitz-w:end]
                sdfReg[rd] = applyBooleanWithProfile(
                    a, b, op, ins.blend, ins.profile, ins.smoothR);
                // [grad-walk:begin]
                if (gradOn) {
                    let wv = boolDual(a, b, op, ins.blend, ins.profile, ins.smoothR);
                    gBad = vmSetBit(gBad, rd, vmBadMix(gBad, ra, wv.y, rb, wv.z));
                    gReg[rd] = wv.y * gReg[ra] + wv.z * gReg[rb];
                }
                // [grad-walk:end]
                // [lipschitz-w:begin]
                wReg[rd] = min(wA, wB);
                // [lipschitz-w:end]
                // [grad-walk:begin]
                if (vmColourWalk(mode)) {
                // [grad-walk:end]
                // [lean-grad:begin]
                if (mode == VM_SHADE) {
                // [lean-grad:end]
                    if (ins.aux1 < 0.0) {
                        // Material Blend < 0 = the CARVE marker (a smooth
                        // carve compiles to this plain opcode when its offset
                        // is 0): the target carries no material, so the
                        // carved face keeps the base colour + reach.
                        cReg[rd] = cA;
                        kReg[rd] = kA;
                    } else {
                        // Immediate colour seam = max of (geometric blend ×
                        // Material Blend) and min(kA, kB). Per-shader pair
                        // contributes only when both materials agree.
                        let kCol = max(ins.blend * ins.aux1, min(kA, kB));
                        let h = blendH(a, b, kCol, op);
                        cReg[rd] = mix(cA, cB, vec3<f32>(h));
                        kReg[rd] = max(kA, kB);
                    }
                }
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyReg[rb]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            let fieldB = fieldMetaReg[rb];
            fieldMetaReg[rd] = min(fieldA, fieldB);
            // [field-frame:begin]
            fieldBiasReg[rd] = max(fieldBiasReg[ra], fieldBiasReg[rb]);
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_SOLIDIFY)) {
            // Unary: dst == src_a (the operand's register, in place).
            let ra = ins.src_a; let rd = ins.dst;
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                // Shell: max(d, -(d+t)). Outer surface at d=0, inner at d=-t.
                // Normal flips sign on the inner surface; crease at d=-t/2.
                let origD = sdfReg[ra];
                let thickness = ins.blend;
                let crease = -thickness * 0.5;
                // Near the crease, two surfaces coincide and normal is
                // discontinuous — let FD blur it.
                if (thickness > 0.0001 && abs(origD - crease) < thickness * 0.1) { ownerBail = true; break; }
                var sg = ownSgn[ra];
                if (origD < crease) { sg = -sg; }
                sdfReg[rd] = opSolidify(origD, thickness);
                ownReg[rd] = ownReg[ra];
                // [field-frame:begin]
                ownOccurrence[rd] = ownOccurrence[ra];
                // [field-frame:end]
                ownLP[rd] = ownLP[ra];
                ownSgn[rd] = sg;
            } else
            // [analytic-normals:end]
            {
                // [grad-walk:begin]
                if (gradOn) {
                    // max(d, -(d + t)): the inner wall's gradient is reversed.
                    let d0 = sdfReg[ra];
                    gReg[rd] = select(-gReg[ra], gReg[ra], d0 >= -(d0 + ins.blend));
                    gBad = vmCopyBit(gBad, ra, rd);
                }
                // [grad-walk:end]
                sdfReg[rd] = opSolidify(sdfReg[ra], ins.blend);
                // w / colour inherit the operand — solidify is unary and the
                // shell keeps the operand's Lipschitz scale + material.
                // [lipschitz-w:begin]
                wReg[rd] = wReg[ra];
                // [lipschitz-w:end]
                // [grad-walk:begin]
                if (vmColourWalk(mode)) {
                // [grad-walk:end]
                // [lean-grad:begin]
                if (mode == VM_SHADE) {
                // [lean-grad:end]
                    cReg[rd] = cReg[ra];
                    kReg[rd] = kReg[ra];
                }
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyStack[ptTop]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            fieldMetaReg[rd] = min(fieldA, vec2<f32>(stepCap, vmLatticeW));
            // [field-frame:begin]
            fieldBiasReg[rd] = fieldBiasReg[ra];
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        // [infill-axis:begin]
        else if (ins.op_type == i32(OP_INFILL)) {
            let ra = ins.src_a; let rd = ins.dst;
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            let source = sdfReg[ra];
            sdfReg[rd] = tpmsInfill(source, ptStack[ptTop].xyz,
                getMirrorEntry(ins.idx), ins.blend, ins.profile, ins.smoothR);
            // [lipschitz-w:begin]
            wReg[rd] = min(wReg[ra], ptStack[ptTop].w);
            // [lipschitz-w:end]
            // [grad-walk:begin]
            if (gradOn) { gBad = vmSetBit(gBad, rd, true); }
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                cReg[rd] = cReg[ra];
                kReg[rd] = kReg[ra];
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyStack[ptTop]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            fieldMetaReg[rd] = min(fieldA, vec2<f32>(stepCap, vmLatticeW));
            // [field-frame:begin]
            fieldBiasReg[rd] = fieldBiasReg[ra];
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        // [infill-axis:end]
        // [cut-axis:begin] — the cut family (`PrimAxes::cut`): OP_BISECT,
        // OP_POLYLINE_BISECT, OP_EMBOSS and OP_CARVE. A module whose session
        // never committed one carries none of their arms.
        else if (ins.op_type == i32(OP_BISECT)) {
            // Unary planar cut: intersect the accumulated field with the
            // half-space whose frame rides the slot table (origin + axisZ
            // normal; flipFlags bit 0 keeps the other side). Evaluated at the
            // CURRENT (possibly folded) walk point so stack order composes
            // with scopes exactly as the modifier stack reads. Routed through
            // applyBooleanWithProfile → inherits every blend profile AND the
            // prune-sentinel band-guards (booleans.wgsl:85-95).
            let ra = ins.src_a; let rd = ins.dst;
            let be = getMirrorEntry(ins.idx);
            var bn = be.axisZ.xyz;
            if ((be.flipFlags & 1) != 0) { bn = -bn; }
            let a = sdfReg[ra];
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                // The cut face / blend band has no prim to attribute → bail
                // there (FD normals take over); outside it the base operand
                // wins EXACTLY (h = 0 ⇒ result == a), so owner passes through.
                // [field-frame:begin]
                let dpw = dot(ptStack[ptTop].xyz - be.origin.xyz, bn);
                // [field-frame:end]
                // [lean-field-frame:begin]
                let dpw = dot(p - be.origin.xyz, bn);
                // [lean-field-frame:end]
                if (dpw > a - max(ins.blend, creaseEps)) { ownerBail = true; break; }
                sdfReg[rd] = a;
                ownReg[rd] = ownReg[ra];
                // [field-frame:begin]
                ownOccurrence[rd] = ownOccurrence[ra];
                // [field-frame:end]
                ownLP[rd] = ownLP[ra];
                ownSgn[rd] = ownSgn[ra];
            } else
            // [analytic-normals:end]
            {
                let dp = dot(ptStack[ptTop].xyz - be.origin.xyz, bn);
                if (ins.blend < 0.0001) {
                    sdfReg[rd] = max(a, dp);
                } else {
                    sdfReg[rd] = applyBooleanWithProfile(
                        a, dp, i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.blend, ins.profile, ins.smoothR);
                }
                // [grad-walk:begin]
                if (gradOn) {
                    // The plane's gradient is its normal — at the walk's
                    // point, so exact only where no point op moved it.
                    let wv = boolDual(a, dp, i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.blend, ins.profile, ins.smoothR);
                    gBad = vmSetBit(gBad, rd,
                        (wv.y != 0.0 && vmBit(gBad, ra)) || (wv.z != 0.0 && vmBit(ptBad, ptTop)));
                    gReg[rd] = wv.y * gReg[ra] + wv.z * bn;
                }
                // [grad-walk:end]
                // Unary: w / colour inherit the operand (the plane has no
                // material — the cut face keeps the base object's colour).
                // [lipschitz-w:begin]
                wReg[rd] = wReg[ra];
                // [lipschitz-w:end]
                // [grad-walk:begin]
                if (vmColourWalk(mode)) {
                // [grad-walk:end]
                // [lean-grad:begin]
                if (mode == VM_SHADE) {
                // [lean-grad:end]
                    cReg[rd] = cReg[ra];
                    kReg[rd] = kReg[ra];
                }
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyStack[ptTop]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            fieldMetaReg[rd] = min(fieldA, vec2<f32>(stepCap, vmLatticeW));
            // [field-frame:begin]
            fieldBiasReg[rd] = fieldBiasReg[ra];
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_POLYLINE_BISECT)) {
            // Unary fence cut: fold the contiguous slot run idx.._pad0 left
            // to right (each slot's origin + axisZ half-space; flags bit 0 →
            // min/intersect with the fold so far, else max/union — the drawn
            // corner's convexity), then (smooth-)intersect the fence with the
            // operand. Same owner/colour semantics as OP_BISECT; the fence is
            // 1-Lipschitz (a (smooth) min/max fold of planes), so w inherits
            // unchanged. Per-corner rounding rides the slot's spare fields
            // (see the opcode doc): blendRadius = corner radius, flipFlags
            // bits 0-7 = profile class, bits 8+ = chamfer smooth ×4096. The
            // kept-side flip is baked into normals + fold flags upstream.
            let ra = ins.src_a; let rd = ins.dst;
            let count = ins._pad0;
            let a = sdfReg[ra];
            var evalP = ptStack[ptTop].xyz;
            // [lean-field-frame:begin]
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                // Owner mode reads the unfolded world point — mirrors
                // OP_BISECT (scopes bail owner mode before folding).
                evalP = p;
            }
            // [analytic-normals:end]
            // [lean-field-frame:end]
            var fence = 0.0;
            var haveFence = false;
            // [grad-walk:begin]
            var gFence = vec3<f32>(0.0);
            // [grad-walk:end]
            for (var k: i32 = 0; k < count; k = k + 1) {
                let be = getMirrorEntry(ins.idx + k);
                let dp = dot(evalP - be.origin.xyz, be.axisZ.xyz);
                if (!haveFence) {
                    fence = dp;
                    // [grad-walk:begin]
                    gFence = be.axisZ.xyz;
                    // [grad-walk:end]
                } else {
                    let isMin = (be.flags & 1) != 0;
                    let cr = be.blendRadius;
                    // [grad-walk:begin]
                    if (gradOn) {
                        let wv = boolDual(fence, dp,
                            select(i32(BOOL_OP_SMOOTH_INTERSECT), i32(BOOL_OP_SMOOTH_UNION), isMin),
                            cr, f32(be.flipFlags & 0xff), f32(be.flipFlags >> 8u) / 4096.0);
                        gFence = wv.y * gFence + wv.z * be.axisZ.xyz;
                    }
                    // [grad-walk:end]
                    if (cr < 0.0001) {
                        if (isMin) { fence = min(fence, dp); }
                        else       { fence = max(fence, dp); }
                    } else {
                        let cProfile = f32(be.flipFlags & 0xff);
                        let cSmooth = f32(be.flipFlags >> 8u) / 4096.0;
                        var cOp = i32(BOOL_OP_SMOOTH_INTERSECT);
                        if (isMin) { cOp = i32(BOOL_OP_SMOOTH_UNION); }
                        fence = applyBooleanWithProfile(fence, dp, cOp, cr, cProfile, cSmooth);
                    }
                }
                haveFence = true;
            }
            // [analytic-normals:begin]
            if (mode == VM_OWNER) {
                // Cut face / blend band has no prim to attribute → bail there
                // (FD normals take over); outside it the base operand wins
                // exactly, so owner passes through — mirrors OP_BISECT.
                if (haveFence && fence > a - max(ins.blend, creaseEps)) { ownerBail = true; break; }
                sdfReg[rd] = a;
                ownReg[rd] = ownReg[ra];
                // [field-frame:begin]
                ownOccurrence[rd] = ownOccurrence[ra];
                // [field-frame:end]
                ownLP[rd] = ownLP[ra];
                ownSgn[rd] = ownSgn[ra];
            } else
            // [analytic-normals:end]
            {
                if (!haveFence) {
                    sdfReg[rd] = a;
                } else if (ins.blend < 0.0001) {
                    sdfReg[rd] = max(a, fence);
                } else {
                    sdfReg[rd] = applyBooleanWithProfile(
                        a, fence, i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.blend, ins.profile, ins.smoothR);
                }
                // [grad-walk:begin]
                if (gradOn && haveFence) {
                    let wv = boolDual(a, fence, i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.blend, ins.profile, ins.smoothR);
                    gBad = vmSetBit(gBad, rd,
                        (wv.y != 0.0 && vmBit(gBad, ra)) || (wv.z != 0.0 && vmBit(ptBad, ptTop)));
                    gReg[rd] = wv.y * gReg[ra] + wv.z * gFence;
                }
                // [grad-walk:end]
                // Unary: w / colour inherit the operand (the fence has no
                // material — the cut face keeps the base object's colour).
                // [lipschitz-w:begin]
                wReg[rd] = wReg[ra];
                // [lipschitz-w:end]
                // [grad-walk:begin]
                if (vmColourWalk(mode)) {
                // [grad-walk:end]
                // [lean-grad:begin]
                if (mode == VM_SHADE) {
                // [lean-grad:end]
                    cReg[rd] = cReg[ra];
                    kReg[rd] = kReg[ra];
                }
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyStack[ptTop]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            fieldMetaReg[rd] = min(fieldA, vec2<f32>(stepCap, vmLatticeW));
            // [field-frame:begin]
            fieldBiasReg[rd] = fieldBiasReg[ra];
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_EMBOSS)) {
            // OWNER (v3): emboss is unsupported analytically → bail.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            let ra = ins.src_a; let rb = ins.src_b; let rd = ins.dst;
            let a = sdfReg[ra];
            let b = sdfReg[rb];
            // [lipschitz-w:begin]
            let wA = wReg[ra]; let wB = wReg[rb];
            // [lipschitz-w:end]
            let cA = cReg[ra]; let kA = kReg[ra];
            let cB = cReg[rb]; let kB = kReg[rb];
            sdfReg[rd] = opEmboss(
                a, b, ins.blend,
                ins.profile, ins.idx,   ins.smoothR,  // outer
                ins.aux1,    ins._pad0, ins.aux2);    // inner
            // [grad-walk:begin]
            if (gradOn) {
                // opEmboss's two stages, each by its partials: the inner one
                // shapes the tool (depth-limited), the outer one joins it.
                var wa = 1.0;
                var wb = 0.0;
                if (ins.blend > 0.0) {
                    let inner = boolDual(a - ins.blend, b, i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.aux1, f32(ins._pad0), ins.aux2);
                    let outer = boolDual(a, inner.x, i32(BOOL_OP_SMOOTH_UNION),
                        ins.profile, f32(ins.idx), ins.smoothR);
                    wa = outer.y + outer.z * inner.y;
                    wb = outer.z * inner.z;
                } else if (ins.blend < 0.0) {
                    let inner = boolDual(b, -(a + abs(ins.blend)), i32(BOOL_OP_SMOOTH_INTERSECT),
                        ins.aux1, f32(ins._pad0), ins.aux2);
                    let outer = boolDual(a, inner.x, i32(BOOL_OP_SMOOTH_SUBTRACT),
                        ins.profile, f32(ins.idx), ins.smoothR);
                    wa = outer.y - outer.z * inner.z;
                    wb = outer.z * inner.y;
                }
                gBad = vmSetBit(gBad, rd, vmBadMix(gBad, ra, wa, rb, wb));
                gReg[rd] = wa * gReg[ra] + wb * gReg[rb];
            }
            // [grad-walk:end]
            // [lipschitz-w:begin]
            wReg[rd] = min(wA, wB);
            // [lipschitz-w:end]
            // [grad-walk:begin]
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                // Lockstep colour. ins.blend is the SIGNED STRENGTH, not a
                // radius; ins.profile is the OUTER RADIUS. The inner stage
                // needs no colour mix of its own: both its operands carry
                // the tool's single material.
                var h = 0.0;  // strength == 0: distance arm is a no-op (dBase)
                if (ins.blend != 0.0 && (ins._pad6 & 1) == 0) {
                    // The feature's EDGE keeps the BASE colour; the tool's
                    // paints only the part the depth limit shapes — an
                    // engrave's floor, an emboss's top. u < 0 is where that
                    // limit, not the tool's own surface, wins the inner
                    // stage. That stage rounds the corner over |u| < inner
                    // (a smoothed chamfer over a further 2 * smooth) and
                    // the fillet is edge too, so the seam sits where it
                    // lands on the floor / top. Soft only by the per-prim
                    // pair, and only INWARD.
                    var inner = 0.0;
                    if (ins.aux1 >= 0.0001) {
                        inner = ins.aux1;
                        if (ins._pad0 == 1 && ins.aux2 > 0.001) {
                            inner = inner + 2.0 * ins.aux2;
                        }
                    }
                    // The limit is a - strength for an emboss, -(a +
                    // strength) for an engrave; u = tool - limit.
                    let u = b + abs(ins.blend) + select(a, -a, ins.blend > 0.0);
                    let w = min(kA, kB);
                    if (w < 0.0001) {
                        h = select(0.0, 1.0, u < -inner);
                    } else {
                        h = clamp((-inner - u) / w, 0.0, 1.0);
                    }
                } else if (ins.blend != 0.0) {
                    // EMBOSS_EDGE_TOOL_COLOUR: the edge takes the tool's
                    // colour too. Reproduce the OUTER stage exactly —
                    // recompute the inner-stage operand the outer boolean
                    // consumed (dShape / depth-limited dTool), NOT the raw
                    // target — and mix through its blend factor. Colour
                    // band = outer radius, widened by the per-prim pair.
                    let kCol = max(ins.profile, min(kA, kB));
                    if (ins.blend > 0.0) {
                        // Emboss outer stage = smooth_union(a, dShape).
                        let dShape = applyBooleanWithProfile(
                            a - ins.blend, b, i32(BOOL_OP_SMOOTH_INTERSECT),
                            ins.aux1, f32(ins._pad0), ins.aux2);
                        h = blendH(a, dShape, kCol, i32(BOOL_OP_UNION));
                    } else {
                        // Engrave outer stage = smooth_subtract(a, dTool).
                        let dTool = applyBooleanWithProfile(
                            b, -(a + abs(ins.blend)), i32(BOOL_OP_SMOOTH_INTERSECT),
                            ins.aux1, f32(ins._pad0), ins.aux2);
                        h = blendH(a, dTool, kCol, i32(BOOL_OP_SUBTRACT));
                    }
                }
                cReg[rd] = mix(cA, cB, vec3<f32>(h));
                kReg[rd] = max(kA, kB);
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyReg[rb]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            let fieldB = fieldMetaReg[rb];
            fieldMetaReg[rd] = min(fieldA, fieldB);
            // [field-frame:begin]
            fieldBiasReg[rd] = max(fieldBiasReg[ra], fieldBiasReg[rb]);
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_CARVE)) {
            // Carving boolean (nonzero offset). OWNER: bail (emboss
            // precedent) — one opcode carries hard AND smooth codes, and
            // neither existing owner arm's semantics transfer to the
            // shifted operand; FD normals take over.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            let ra = ins.src_a; let rb = ins.src_b; let rd = ins.dst;
            let a = sdfReg[ra];
            // The target field shifted by the constant offset (aux2). A
            // constant shift stays 1-Lipschitz, so w folds like a boolean.
            let b = sdfReg[rb] - ins.aux2;
            // [lipschitz-w:begin]
            let wA = wReg[ra]; let wB = wReg[rb];
            // [lipschitz-w:end]
            sdfReg[rd] = applyBooleanWithProfile(
                a, b, ins.idx, ins.blend, ins.profile, ins.smoothR);
            // [grad-walk:begin]
            if (gradOn) {
                // The constant offset moves no gradient.
                let wv = boolDual(a, b, ins.idx, ins.blend, ins.profile, ins.smoothR);
                gBad = vmSetBit(gBad, rd, vmBadMix(gBad, ra, wv.y, rb, wv.z));
                gReg[rd] = wv.y * gReg[ra] + wv.z * gReg[rb];
            }
            // [grad-walk:end]
            // [lipschitz-w:begin]
            wReg[rd] = min(wA, wB);
            // [lipschitz-w:end]
            // [grad-walk:begin]
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                // Colour: the carve TARGET carries no material here. Unlike
                // a boolean cutter (hidden; its colour paints the face it
                // carves), a carve target stays a live object of its own
                // sitting in the pocket it carves — so the pocket walls and
                // their fillet keep the BASE object's colour and blend
                // reach (the OP_BISECT fence rule), whatever BooleanOp code
                // or offset sign the opcode carries. Distance still
                // consumes the shifted target (above); only the colour
                // stack ignores it. Unconditional: a carve marshals
                // Material Blend = -1 (the marker the plain boolean arms
                // honour at offset 0), but this opcode never reads aux1.
                cReg[rd] = cReg[ra];
                kReg[rd] = kReg[ra];
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyReg[rb]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            let fieldB = fieldMetaReg[rb];
            fieldMetaReg[rd] = min(fieldA, fieldB);
            // [field-frame:begin]
            fieldBiasReg[rd] = max(fieldBiasReg[ra], fieldBiasReg[rb]);
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        // [cut-axis:end] — the cut family
        else if (ins.op_type == i32(OP_BOOL_SCOPE)) {
            // OWNER (v3): bool_scope is unsupported analytically → bail.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // The node proof already established
            // that every cutter in this primitive group loses throughout the
            // complete stored 9^3 sample cube. The strict CPU tape recognizer
            // proves this is one leaf bracket, so leave the point stack
            // untouched and jump over EVAL + POP + JOIN in one iteration.
            // Non-hierarchy compositions receive a const-folding false stub.
            // Short-circuit scope for subtract operations on leaf targets.
            // When the source SDF (already on stack) is far enough from the
            // target, the subtract cannot affect the result — skip the entire
            // target evaluation scope (EVAL_PRIM + POP_POINT + BOOLEAN).
            // Target bbox now comes from the chain-indexed ``primMeta`` SSBO,
            // so the optimisation is safe across chains in the unified draw.
            // The `idx == 3` and target bounds guards make malformed offsets
            // fail open. The authoritative CPU recognizer proves the rest of
            // the exact four-slot bracket before it publishes any group bit.
            var canSkip: bool = ins.idx == 3 && hierarchyScopeSkip(ins._pad0);

            if (!canSkip) {
                let a = sdfReg[ins.src_a];  // source distance, from src_a register
                let threshold = ins.blend + 2.0 * ins.smoothR;  // blend_radius + 2*chamfer_smooth (conservative for all profiles)

                if (a > threshold && a > 0.0) {
                    // Source point is outside the source surface and beyond
                    // the blend influence radius.  Check target bbox to
                    // confirm the target primitive cannot reach this point.
                    let targetPrimIdx = ins._pad0;
                    let bb = getPrimBBox(targetPrimIdx);
                    let bMin = bb.bboxMin;
                    let bMax = bb.bboxMax;
                    // Source-built expression regions already include this
                    // op's fidelity-aware path window. Legacy metadata keeps
                    // w=0 and receives the historical scalar inflation.
                    let pad = select(threshold, 0.0, bb.preinflated);
                    let padMin = bMin - vec3<f32>(pad);
                    let padMax = bMax + vec3<f32>(pad);
                    let cp = ptStack[ptTop].xyz;
                    let outsideBBox = any(cp < padMin) || any(cp > padMax);
                    canSkip = outsideBBox;
                }
            }

            // [microbench:begin]
            // Microbench: bool_scope_checked / bool_scope_skipped
            // atomicAdd sites (DISTANCE only — the v3 colour walk had none).
            // The const `ENABLE_MICROBENCH` is emitted by
            // `easel_schema::wgsl_preamble()`.
            if (mode == VM_DISTANCE && ENABLE_MICROBENCH) {
                atomicAdd(&microbench.bool_scope_checked, 1u);
                if (canSkip) { atomicAdd(&microbench.bool_scope_skipped, 1u); }
            }
            // [microbench:end]

            if (canSkip) {
                // Skip the target eval scope (EVAL_PRIM(s) + POP_POINT +
                // BOOLEAN), with the stacks left balanced — matching the CPU
                // evaluator (evaluator.rs OP_BOOL_SCOPE). `ins.idx` is a
                // full-tape offset.
                //
                // This lane stays on `k` and sits those ops out instead of
                // jumping ahead. A warp's 32 lanes run in lockstep, and nearly
                // every scope skips for nearly every lane, but rarely for all
                // of them: one lane that does not skip would leave the others
                // at a different tape position for the rest of the walk, so
                // every later iteration would run one opcode arm per position,
                // one after another. Staying together costs an empty iteration
                // per op sat out and took 23-43 % off the march and the shade of
                // the engine blocks. The count rides in ptTop's high bits, which
                // no arm sees, because a live register of its own is what lifts
                // the lean shade kernel a register tier (2026-10-14).
                //
                // clamp(..., 0, loopN): ins.idx is raw tape data. The compiler
                // always emits 0 <= idx < loopN - k (saturating_sub), so the
                // clamp never binds on a real tape; a count past the end still
                // ends the walk with nothing left to read the stack.
                ptTop = ptTop + clamp(ins.idx, 0, loopN) * VM_SIT_OUT_ONE;
            } else {
                // Fall through: behave exactly like OP_PUSH_POINT
                ptTop = min(ptTop + 1, i32(MAX_POINT_STACK) - 1);
                ptStack[ptTop] = ptStack[ptTop - 1];
                // [field-frame:begin]
                // No framed tape carries this op, but a framed chain elsewhere in the
                // session composes this arm for ordinary chains. Their epilogue multiplies
                // by this slot, which starts at zero. Lattice bookkeeping is framed-only.
                frameSafetyStack[ptTop] = frameSafetyStack[ptTop - 1];
                // [field-frame:end]
                // [grad-walk:begin]
                if (gradOn) { ptBad = vmCopyBit(ptBad, ptTop - 1, ptTop); }
                // [grad-walk:end]
            }
        }
        // [array-axis:begin] — the OP_ARRAY arm
        else if (ins.op_type == i32(OP_ARRAY)) {
            // OWNER (v3): array fold is unsupported analytically → bail.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            // Domain repetition — shared fold (mirror.wgsl::applyArrayFold).
            // Folds the point to the nearest instance and lists the other
            // copies for the symmetric merge at the next OP_EVAL_PRIM. The
            // instruction's spare lanes carry how far the content reaches
            // from the slot origin when it does not stay in its own cell
            // (ball in aux1, the slabs in profile / smoothR, fidelity in
            // aux2; zero = it does, or the builder could not tell).
            // [array-stack:begin]
            // Arrays stack: an outer array's copies are listed, this array's
            // point push came just before it and its prim comes next. It is
            // deferred to that prim: the centre folds to its nearest copy
            // here, the outer copies stay listed, and the neighbour merge
            // folds each of them through this array too (`arrayInner`; the
            // level below keeps the point this array received). Anything
            // else and the array takes the list over, as one array does.
            // Byte-mirror of domain_ops/array.rs `stacks_here`.
            if (arrayNeighborCount > 0u && ptTop > 0 && k > 0 && k + 1 < loopN
                && getInstructionEntry(k + 1).op_type == i32(OP_EVAL_PRIM)
                && getInstructionEntry(k - 1).op_type == i32(OP_PUSH_POINT)) {
                arrayInner = k;
                let centre = applyArrayFoldOf(ins, ptStack[ptTop].xyz).folded;
                // [lipschitz-w:begin]
                ptStack[ptTop] = vec4<f32>(centre, ptStack[ptTop].w);
                // [lipschitz-w:end]
                // [lean-w:begin]
                ptStack[ptTop] = centre;
                // [lean-w:end]
            } else {
            // [array-stack:end]
            arrayNeighborSmooth = ins.blend;
            arrayReach = ins.aux1 > 0.0 && ins.aux2 > 0.0;
            var arrayFolded: vec3<f32>;
            if (arrayReach) {
                let af = applyArrayFoldReach(
                    ins.idx,
                    vec4<f32>(ins.aux1, ins.profile, ins.smoothR, ins.aux2),
                    ptStack[ptTop].xyz,
                );
                arrayFolded = af.folded;
                arrayNeighborPts = af.pts;
                arrayNeighborLb = af.lb;
                arrayNeighborCount = af.count;
            } else {
                let af = applyArrayFold(ins.idx, arrayNeighborSmooth, ptStack[ptTop].xyz);
                arrayFolded = af.folded;
                arrayNeighborPts = af.pts;
                arrayNeighborCount = af.count;
            }
            // [lipschitz-w:begin]
            ptStack[ptTop] = vec4<f32>(arrayFolded, ptStack[ptTop].w);
            // [lipschitz-w:end]
            // [lean-w:begin]
            ptStack[ptTop] = arrayFolded;
            // [lean-w:end]
            // [array-stack:begin]
            }
            // [array-stack:end]
        }
        // [array-axis:end] — the OP_ARRAY arm
        // [warp-axis:begin] — the warp family (`PrimAxes::warp`): OP_LOFT,
        // OP_LOFT_COLLAPSE, OP_SWEEP_CAP and OP_CURVE_SWEEP here, the deform
        // ops below. A module whose session never committed one carries none
        // of their arms.
        else if (ins.op_type == i32(OP_LOFT)) {
            // Surface-to-surface loft: mix the two elongate-bracketed operand
            // registers along the straight line between their slot origins.
            // The slots keep independent local-Z frames (+Z from Profile A,
            // -Z into Profile B), so neither axis defines the mix weight.
            // The mix is not 1-Lipschitz: wReg takes the fixed 0.7 shrink.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            let ra = ins.src_a; let rb = ins.src_b; let rd = ins.dst;
            let deA = getMirrorEntry(ins.idx);
            let deB = getMirrorEntry(ins._pad0);
            let seg = deB.origin.xyz - deA.origin.xyz;
            let rel = ptStack[ptTop].xyz - deA.origin.xyz;
            let denom = max(dot(seg, seg), 1e-18);
            let cdot = dot(rel, seg);
            let t = clamp(cdot / denom, 0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let a = sdfReg[ra];
            let b = sdfReg[rb];
            // End caps: the collapses drop the axial coordinate, so bound
            // the connector by the chord's end planes (the union with the
            // real profiles hides the seam). f32 mirror of the CPU arm.
            let l = sqrt(denom);
            let u = cdot / l;
            let cap = max(-u, u - l);
            sdfReg[rd] = max(mix(a, b, s), cap);
            wReg[rd] = min(wReg[ra], wReg[rb]) * 0.7;
            // [grad-walk:begin]
            if (gradOn) { gBad = vmSetBit(gBad, rd, true); }
            // [grad-walk:end]
            // [grad-walk:begin]
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                cReg[rd] = mix(cReg[ra], cReg[rb], vec3<f32>(s));
                kReg[rd] = max(kReg[ra], kReg[rb]);
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyReg[rb]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            let fieldB = fieldMetaReg[rb];
            fieldMetaReg[rd] = min(fieldA, fieldB);
            // [field-frame:begin]
            fieldBiasReg[rd] = max(fieldBiasReg[ra], fieldBiasReg[rb]);
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_LOFT_COLLAPSE)) {
            // Loft section collapse (booleans.wgsl::loftCollapse). A point
            // op like the deform family: OWNER bails, array neighbours ride.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            let deA = getMirrorEntry(ins.idx);
            let deB = getMirrorEntry(ins._pad0);
            let endB = ins.aux1 > 0.5;
            ptStack[ptTop] = vec4<f32>(
                loftCollapse(ptStack[ptTop].xyz, deA, deB, endB),
                ptStack[ptTop].w,
            );
            // [array-axis:begin]
            for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                arrayNeighborPts[ni] = loftCollapse(arrayNeighborPts[ni], deA, deB, endB);
            }
            // [array-axis:end]
        }
        else if (ins.op_type == i32(OP_SWEEP_CAP)) {
            // Sweep end-cap edge BEVEL (idx = fence start, _pad0 = node
            // count): cut the extended side wall at each ROUNDED end
            // plane through the PROFILED smooth-intersect family — the
            // end node packs radius in origin.w and class bits 0-7 /
            // chamfer-smooth x4096 bits 8+ in flags (the polyline-fence
            // convention). f32 byte-mirror of evaluator.rs
            // sweep_cap_bevel. Unary and 1-Lipschitz: w/colour inherit
            // the operand. OWNER mode never reaches here (the sweep
            // scope bailed), but bail defensively for safety.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            let ra = ins.src_a; let rd = ins.dst;
            var dv = sdfReg[ra];
            let count = ins._pad0;
            if (count >= 2) {
                let evalP = ptStack[ptTop].xyz;
                let e0 = getMirrorEntry(ins.idx);
                let e1 = getMirrorEntry(ins.idx + count - 1);
                if (e0.origin.w > 1e-9) {
                    let dp = dot(e0.origin.xyz - evalP, e0.axisZ.xyz);
                    if (e0.origin.w < 1e-4) {
                        dv = max(dv, dp);
                    } else {
                        dv = applyBooleanWithProfile(
                            dv, dp, i32(BOOL_OP_SMOOTH_INTERSECT),
                            e0.origin.w,
                            f32(e0.flags & 0xff),
                            f32(e0.flags >> 8u) / 4096.0);
                    }
                }
                if (e1.origin.w > 1e-9) {
                    let dp = dot(evalP - e1.origin.xyz, e1.axisZ.xyz);
                    if (e1.origin.w < 1e-4) {
                        dv = max(dv, dp);
                    } else {
                        dv = applyBooleanWithProfile(
                            dv, dp, i32(BOOL_OP_SMOOTH_INTERSECT),
                            e1.origin.w,
                            f32(e1.flags & 0xff),
                            f32(e1.flags >> 8u) / 4096.0);
                    }
                }
            }
            sdfReg[rd] = dv;
            wReg[rd] = wReg[ra];
            // [grad-walk:begin]
            if (gradOn) { gBad = vmSetBit(gBad, rd, true); }
            // [grad-walk:end]
            // [grad-walk:begin]
            if (vmColourWalk(mode)) {
            // [grad-walk:end]
            // [lean-grad:begin]
            if (mode == VM_SHADE) {
            // [lean-grad:end]
                cReg[rd] = cReg[ra];
                kReg[rd] = kReg[ra];
            }
            // [field-frame:begin]
            frameSafetyReg[rd] = min(frameSafetyReg[ra], frameSafetyStack[ptTop]);
            // [field-frame:end]
            // [field-lattice:begin]
            let fieldA = fieldMetaReg[ra];
            fieldMetaReg[rd] = min(fieldA, vec2<f32>(stepCap, vmLatticeW));
            // [field-frame:begin]
            fieldBiasReg[rd] = fieldBiasReg[ra];
            // [field-frame:end]
            // [field-lattice:end]
            resultReg = rd;
            produced = true;
        }
        else if (ins.op_type == i32(OP_CURVE_SWEEP)) {
            // CAD path sweep (booleans.wgsl::curveSweep — idx = home slot,
            // _pad0 = fence run start, aux1 = node count). A point op like
            // the deform family: OWNER bails, array neighbours ride. The
            // nearest run can change discontinuously where the path passes
            // itself. Retain the legacy scalar factor (also used by lattice
            // residuals); the terminal straight-path Box camera march
            // separately bounds its actual progress at these switches.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            let home = getMirrorEntry(ins.idx);
            let fenceStart = ins._pad0;
            let count = i32(ins.aux1);
            ptStack[ptTop] = vec4<f32>(
                curveSweep(ptStack[ptTop].xyz, home, fenceStart, count),
                ptStack[ptTop].w * 0.7,
            );
            // [array-axis:begin]
            for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                arrayNeighborPts[ni] =
                    curveSweep(arrayNeighborPts[ni], home, fenceStart, count);
            }
            // [array-axis:end]
        }
        // [warp-axis:end]
        // [lattice-axis:begin] — the OP_LATTICE arm. A lattice-free module
        // (`PrimAxes::lattice` false) is composed without it, so `ffdWarp` is
        // never called there and `chainBias` / `stepCap` / `vmLatticeW` keep
        // their initial values: the epilogue exports 0 bias and a 1e30 cap,
        // exactly what every lattice-free tape produced with the arm present.
        else if (ins.op_type == i32(OP_LATTICE)) {
            // Lattice / FFD cage warp (booleans.wgsl::ffdWarp — idx = head
            // slot, _pad0 = payload run start, aux1 = control POINT
            // count). A point op like the deform family: OWNER bails,
            // array neighbours ride with min-factor sharing. The kernel
            // returns its exact per-sample factor (1 outside cage + band)
            // — never chain-global — plus the Newton residual |W(x) - p|,
            // which folds into `chainBias` scaled by the factor
            // accumulated ABOVE this op: any distance under this scope is
            // exact at W(x), a point `resid` away from the queried p, so
            // one epilogue subtraction (triangle inequality) keeps a
            // stalled inverse from ever overshooting the march.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            let head = getMirrorEntry(ins.idx);
            let payloadStart = ins._pad0;
            let count = i32(ins.aux1);
            let warped = ffdWarp(ptStack[ptTop].xyz, head, payloadStart, count);
            var warpW = warped.factor;
            var warpRes = warped.resid;
            // [array-axis:begin]
            for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                let nw = ffdWarp(arrayNeighborPts[ni], head, payloadStart, count);
                arrayNeighborPts[ni] = nw.pos;
                warpW = min(warpW, nw.factor);
                warpRes = max(warpRes, nw.resid);
                stepCap = min(stepCap, ptStack[ptTop].w * nw.stepCap);
            }
            // [array-axis:end]
            // Lattice factor bookkeeping (see vmLatticeW decl): stacked
            // lattice ops multiply, matching their effect on the slope.
            vmLatticeW = vmLatticeW * warpW;
            // [field-lattice:begin]
            fieldPointLattice[ptTop] = vmLatticeW;
            // [field-lattice:end]
            chainBias = chainBias + ptStack[ptTop].w * warpRes;
            stepCap = min(stepCap, ptStack[ptTop].w * warped.stepCap);
            ptStack[ptTop] = vec4<f32>(
                warped.pos,
                ptStack[ptTop].w * warpW,
            );
        }
        // [lattice-axis:end] — the OP_LATTICE arm
        // [taper-modifier-axis:begin]
        else if (ins.op_type == i32(OP_TAPER)) {
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            // [box-taper-axis:begin]
            if (ins.aux1 <= 0.5) {
            // [box-taper-axis:end]
                let de = getMirrorEntry(ins.idx);
                ptStack[ptTop] = vec4<f32>(
                    taperModifierPoint(de, ptStack[ptTop].xyz),
                    taperModifierW(de, ptStack[ptTop].w),
                );
                // [array-axis:begin]
                for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                    arrayNeighborPts[ni] = taperModifierPoint(de, arrayNeighborPts[ni]);
                }
                // [array-axis:end]
            // [box-taper-axis:begin]
            }
            // [box-taper-axis:end]
        }
        // [taper-modifier-axis:end]
        // [warp-axis:begin] — the deform ops (`PrimAxes::warp`).
        else if (ins.op_type == i32(OP_TWIST) || ins.op_type == i32(OP_BEND)
                 || ins.op_type == i32(OP_REVOLVE) || ins.op_type == i32(OP_ELONGATE)) {
            // OWNER (v3): deform is unsupported analytically → bail.
            // [analytic-normals:begin]
            if (mode == VM_OWNER) { ownerBail = true; break; }
            // [analytic-normals:end]
            // Domain deformation — shared fold (mirror.wgsl::deformPoint /
            // deformW). One slot-entry read serves the centre point and every
            // array neighbour.
            // [grad-walk:begin]
            if (gradOn) { ptBad = ptBad | (1u << u32(ptTop)); }
            // [grad-walk:end]
            let de = getMirrorEntry(ins.idx);
            ptStack[ptTop] = vec4<f32>(
                deformPoint(ins.op_type, de, ptStack[ptTop].xyz),
                deformW(ins.op_type, de, ins.aux1, ptStack[ptTop].w),
            );
            // [array-axis:begin]
            for (var ni = 0u; ni < arrayNeighborCount; ni = ni + 1u) {
                arrayNeighborPts[ni] = deformPoint(ins.op_type, de, arrayNeighborPts[ni]);
            }
            // [array-axis:end]
        }
        // [warp-axis:end]
    }

    // The chain root's value lives in the register the LAST value-producing op
    // wrote (`resultReg`) — NOT necessarily reg[0] once Sethi-Ullman emits a
    // heavier target subtree before its source. `produced` gates the empty tape.

    // [field-lattice:begin]
    if (produced && fieldTapeOn) {
        let completed = fieldMetaReg[resultReg];
        stepCap = min(stepCap, completed.x);
        vmLatticeW = min(vmLatticeW, completed.y);
    }
    // [field-lattice:end]

    // OWNER epilogue: a bail (any unsupported op / crease / blend) returns
    // found=false; otherwise the chain root's owner wins.
    // [analytic-normals:begin]
    if (mode == VM_OWNER) {
        res.seamDist = seamDist;
        if (ownerBail || !produced) {
            res.found = false;
            res.ownerIdx = -1;
            return res;
        }
        res.ownerIdx = ownReg[resultReg];
        res.ownerLocalP = ownLP[resultReg];
        res.ownerSign = ownSgn[resultReg];
        // [field-frame:begin]
        res.ownerFrame = vmFieldOwnerFrame(ownOccurrence[resultReg]);
        // [field-frame:end]
        res.found = res.ownerIdx >= 0;
        return res;
    }
    // [analytic-normals:end]

    // SHADE epilogue: the chain root's colour (or default 0.8 when empty).
    if (mode == VM_SHADE) {
        // [grad-walk:begin]
        if (vmColourWalk(mode)) {
            res.color = select(getPrimColor(0), cReg[resultReg], produced);
        }
        // [grad-walk:end]
        // [lean-grad:begin]
        res.color = select(getPrimColor(0), cReg[resultReg], produced);
        // [lean-grad:end]
        // [grad-walk:begin]
        // A SHADE walk also answers the distance — a finite-difference tap
        // reads it — exactly as the DISTANCE epilogue below computes it, and
        // the gradient with its verdict.
        if (!produced) {
            res.d = 1e10;
        } else {
            // [lipschitz-w:begin]
            res.d = sdfReg[resultReg] * wReg[resultReg] - chainBias;
            // [lipschitz-w:end]
            // [lean-w:begin]
            res.d = sdfReg[resultReg] - chainBias;
            // [lean-w:end]
        }
        if (gradOn) {
            // A zero gradient (a sample ON a piece's end, where the distance
            // has no direction) is no normal either: the taps take it.
            res.grad = gReg[resultReg];
            // [field-frame:begin]
            res.grad = res.grad * frameSafetyReg[resultReg];
            // [field-frame:end]
            vmGradBad = !produced || vmBit(gBad, resultReg) || !(dot(res.grad, res.grad) > 1e-20);
        }
        // [grad-walk:end]
        // [field-frame:begin]
        if (produced) { res.d = res.d * frameSafetyReg[resultReg]; }
        // [field-frame:end]
        return res;
    }

    // DISTANCE epilogue. Apply the chain's accumulated Lipschitz inverse
    // exactly once, at the very end. ``sdfReg[resultReg]`` is the unshrunk
    // distance (zero-isosurface matches the mesher); multiplying by
    // ``wReg[resultReg]`` ≤ 1 produces a safe under-estimate the sphere tracer
    // can step by without overshooting deformed surfaces. ``chainBias``
    // (accumulated FFD Newton residuals, factor-weighted) subtracts once
    // here: every eval under a warp scope shares the warped point and all
    // the boolean folds are jointly 1-Lipschitz, so the subtraction
    // lower-bounds the true field — zero on every walk that crossed no
    // stalled lattice inverse.
    if (!produced) {
        res.d = 1e10;
        vmLastBias = 0.0;
        vmStepCap = 1e30;
        return res;
    }
    // March guard export — does NOT change res.d, so the CPU twin and the
    // vm_parity gate are untouched (the march loop has no CPU twin).
    vmLastBias = chainBias;
    vmStepCap = stepCap;
    // [field-lattice:begin]
    // [field-frame:begin]
    vmLastBias = vmLastBias + fieldBiasReg[resultReg];
    // [field-frame:end]
    // [field-lattice:end]
    // [field-frame:begin]
    vmLastBias = vmLastBias * frameSafetyReg[resultReg];
    vmStepCap = vmStepCap * frameSafetyReg[resultReg];
    // [field-frame:end]
    // [lipschitz-w:begin]
    res.d = sdfReg[resultReg] * wReg[resultReg] - chainBias;
    // [lipschitz-w:end]
    // [lean-w:begin]
    res.d = sdfReg[resultReg] - chainBias;
    // [lean-w:end]
    // [field-frame:begin]
    res.d = res.d * frameSafetyReg[resultReg];
    // [field-frame:end]
    return res;
}

// Thin public wrappers — one literal mode each, so the driver, inlining each
// call, folds the dead mode arms (keeping DISTANCE at the v3 register
// footprint; naga itself neither inlines nor folds). These are the SAME
// symbols the call sites + the frozen vm_parity.rs gate invoke by name.

fn evalInstructions(p: vec3<f32>) -> f32 {
    return vmWalk(p, VM_DISTANCE).d;
}

// [analytic-normals:begin] — the OWNER walk's only kernel caller is
// `calcNormalFast` (USE_ANALYTIC_NORMALS); vm_parity calls it directly.
fn evalOwnerAtHit(p: vec3<f32>) -> OwnerAtHit {
    let r = vmWalk(p, VM_OWNER);
    var o: OwnerAtHit;
    o.found = r.found;
    o.ownerIdx = r.ownerIdx;
    o.ownerLocalP = r.ownerLocalP;
    o.ownerSign = r.ownerSign;
    // [field-frame:begin]
    o.ownerFrame = r.ownerFrame;
    // [field-frame:end]
    o.seamDist = r.seamDist;
    return o;
}
// [analytic-normals:end] — evalOwnerAtHit
