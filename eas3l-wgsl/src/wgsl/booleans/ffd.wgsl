// ============================================================================
// Lattice (FFD cage) domain warp — see `Opcode::Lattice`. f32 byte-mirror
// of domain_ops.rs `op_ffd_warp` (same constants, same loop order, same
// FIXED 4-iteration Newton — parity is a rounding question, never a
// control-flow one). Named ffd*, not lattice*: "lattice" alone already
// means the brick/voxel grid everywhere in the renderer.
//
// The whole file is one `PrimAxes::lattice` region: a module composed for a
// lattice-free session carries none of it (`shaders::strip_lattice_regions`),
// because the VM's OP_LATTICE arm — its only caller — is stripped with it.
// Nothing outside the lattice regions may reference a name declared here;
// `FFD_MODE_BAKE`, which the bake kernels write, lives beside `vmFfdMode` in
// texture_helpers/accessors.wgsl for that reason.
// ============================================================================
// [lattice-axis:begin] — booleans/ffd.wgsl, the whole cage warp

struct FfdBasis {
    w: vec4<f32>,
    d: vec4<f32>,
}

// Per-axis interpolation weights + d/dt, matching Blender's
// key_curve_position_weights families (wire codes follow Blender's
// KeyInterpolationType numbering: 0 = LINEAR, 1 = CARDINAL (fc = 0.71),
// 2 = BSPLINE, 3 = CATMULL_ROM (fc = 0.5)). All four families sum to
// exactly 1 (partition of unity), so DISPLACEMENT interpolation is
// exactly zero on an at-rest cage.
fn ffdBasis(interp: u32, t: f32) -> FfdBasis {
    let t2 = t * t;
    let t3 = t2 * t;
    var r: FfdBasis;
    if (interp == 0u) {
        r.w = vec4<f32>(0.0, 1.0 - t, t, 0.0);
        r.d = vec4<f32>(0.0, -1.0, 1.0, 0.0);
        return r;
    }
    if (interp == 2u) {
        r.w = vec4<f32>(
            -t3 / 6.0 + 0.5 * t2 - 0.5 * t + 1.0 / 6.0,
            0.5 * t3 - t2 + 2.0 / 3.0,
            -0.5 * t3 + 0.5 * t2 + 0.5 * t + 1.0 / 6.0,
            t3 / 6.0,
        );
        r.d = vec4<f32>(
            -0.5 * t2 + t - 0.5,
            1.5 * t2 - 2.0 * t,
            -1.5 * t2 + t + 0.5,
            0.5 * t2,
        );
        return r;
    }
    let fc = select(0.5, 0.71, interp == 1u);
    r.w = vec4<f32>(
        -fc * t3 + 2.0 * fc * t2 - fc * t,
        (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
        (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
        fc * t3 - fc * t2,
    );
    r.d = vec4<f32>(
        -3.0 * fc * t2 + 4.0 * fc * t - fc,
        3.0 * (2.0 - fc) * t2 + 2.0 * (fc - 3.0) * t,
        3.0 * (fc - 2.0) * t2 + 2.0 * (3.0 - 2.0 * fc) * t + fc,
        3.0 * fc * t2 - 2.0 * fc * t,
    );
    return r;
}

struct FfdTaps {
    idx: vec4<i32>,
    w: vec4<f32>,
    d: vec4<f32>,
}

// One axis of the tensor gather: tap indices (clamped like Blender's
// lattice deform), weights and d/d(grid coord). A 1-point axis pins its
// single tap with weight 1 and zero derivative. The span fraction is
// CLAMPED to [0, 1] (constant extension of the FACE displacement,
// derivative zero, byte-mirror of ffd_axis_taps): an unclamped t
// extrapolates the cubic basis, blowing up band samples and any Newton
// iterate that overshot a face.
fn ffdAxisTaps(n: i32, c: f32, interp: u32) -> FfdTaps {
    var r: FfdTaps;
    if (n <= 1) {
        r.idx = vec4<i32>(0, 0, 0, 0);
        r.w = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        r.d = vec4<f32>(0.0);
        return r;
    }
    let span_max = f32(n - 2);
    let i0f = clamp(floor(c), 0.0, span_max);
    let t_raw = c - i0f;
    let t = clamp(t_raw, 0.0, 1.0);
    let i0 = i32(i0f);
    r.idx = vec4<i32>(max(i0 - 1, 0), i0, min(i0 + 1, n - 1), min(i0 + 2, n - 1));
    let b = ffdBasis(interp, t);
    r.w = b.w;
    r.d = select(vec4<f32>(0.0), b.d, t_raw == t);
    return r;
}

// Decoded lattice head (see `ScopeKind::Lattice`): `rows` are the
// INVERSE-matrix rows of the cage frame (world -> cage coords in
// [-0.5, 0.5]), `len` the world length of one cage unit per axis,
// `band` the falloff width (= 2x max control displacement by the
// marshal-time band law — nothing can move further than half the band,
// which keeps the blended map a diffeomorphism AND the band-exterior
// early-out exact).
struct FfdCage {
    origin: vec3<f32>,
    row0: vec3<f32>,
    row1: vec3<f32>,
    row2: vec3<f32>,
    len: vec3<f32>,
    n: vec3<i32>,
    interp: vec3<u32>,
    band: f32,
    // World->cage-metric Lipschitz bound of the unit rows (>= 1; 1 for
    // orthogonal frames). See ffdDecode; consumed by the band-entry cap.
    metricL: f32,
    payloadStart: i32,
    valid: bool,
}

fn ffdDecode(head: PrimMirrorEntry, payloadStart: i32, count: i32) -> FfdCage {
    var c: FfdCage;
    c.valid = false;
    let f = u32(head.flags);
    let n = vec3<i32>(i32(f & 0xffu), i32((f >> 8u) & 0xffu), i32((f >> 16u) & 0xffu));
    if (n.x == 0 || n.y == 0 || n.z == 0 || n.x * n.y * n.z != count) {
        return c;
    }
    let ff = u32(head.flipFlags);
    c.interp = vec3<u32>(ff & 0x3u, (ff >> 2u) & 0x3u, (ff >> 4u) & 0x3u);
    c.origin = head.origin.xyz;
    c.row0 = head.axisX.xyz;
    c.row1 = head.axisY.xyz;
    c.row2 = head.axisZ.xyz;
    let r0 = dot(c.row0, c.row0);
    let r1 = dot(c.row1, c.row1);
    let r2 = dot(c.row2, c.row2);
    if (r0 < 1e-24 || r1 < 1e-24 || r2 < 1e-24) {
        return c;
    }
    c.len = vec3<f32>(1.0 / sqrt(r0), 1.0 / sqrt(r1), 1.0 / sqrt(r2));
    // World->cage-metric Lipschitz bound of the UNIT-row bundle: one world
    // unit along any ray advances the per-axis over-metric by at most
    // metricL (Hoelder sqrt(L1*Linf); exactly 1 for orthogonal frames,
    // > 1 under owner shear). The band-entry step cap divides by it so a
    // sheared cage cannot over-permit the entry step. GPU-only (the CPU
    // twin carries no step-cap channel).
    let u0 = abs(c.row0 * c.len.x);
    let u1 = abs(c.row1 * c.len.y);
    let u2 = abs(c.row2 * c.len.z);
    let colSum = u0 + u1 + u2;
    let l1 = max(colSum.x, max(colSum.y, colSum.z));
    let linf = max(u0.x + u0.y + u0.z, max(u1.x + u1.y + u1.z, u2.x + u2.y + u2.z));
    c.metricL = max(sqrt(l1 * linf), 1.0);
    c.n = n;
    c.band = max(head.blendRadius, 0.0);
    c.payloadStart = payloadStart;
    c.valid = true;
    return c;
}

// World displacement of control point (i, j, k) — 4 points per payload
// entry in the origin/axis xyz lanes.
fn ffdDisp(c: FfdCage, i: i32, j: i32, k: i32) -> vec3<f32> {
    let idx = i + j * c.n.x + k * c.n.x * c.n.y;
    let e = getMirrorEntry(c.payloadStart + idx / 4);
    let lane = idx % 4;
    if (lane == 0) {
        return e.origin.xyz;
    } else if (lane == 1) {
        return e.axisX.xyz;
    } else if (lane == 2) {
        return e.axisY.xyz;
    }
    return e.axisZ.xyz;
}

fn ffdCageCoords(c: FfdCage, x: vec3<f32>) -> vec3<f32> {
    let rel = x - c.origin;
    return vec3<f32>(dot(rel, c.row0), dot(rel, c.row1), dot(rel, c.row2));
}

struct FfdFalloff {
    lambda: f32,
    grad: vec3<f32>,
}

// Falloff weight and world gradient at cage coords `cc`: 1 inside the
// cage, smoothstepped to exactly 0 at world distance `band` outside.
// C1 everywhere (zero slope at both ends).
fn ffdFalloff(c: FfdCage, cc: vec3<f32>) -> FfdFalloff {
    var r: FfdFalloff;
    r.grad = vec3<f32>(0.0);
    var d2 = 0.0;
    var o = vec3<f32>(0.0);
    for (var a = 0; a < 3; a = a + 1) {
        let over = max(abs(cc[a]) - 0.5, 0.0) * c.len[a];
        o[a] = select(over, -over, cc[a] < 0.0);
        d2 = d2 + over * over;
    }
    if (d2 <= 0.0) {
        r.lambda = 1.0;
        return r;
    }
    if (c.band <= 0.0) {
        r.lambda = 0.0;
        return r;
    }
    let d = sqrt(d2);
    if (d >= c.band) {
        r.lambda = 0.0;
        return r;
    }
    let q = d / c.band;
    r.lambda = 1.0 - q * q * (3.0 - 2.0 * q);
    let dl_dd = -(6.0 * q - 6.0 * q * q) / c.band;
    let f0 = dl_dd * o.x * c.len.x / d;
    let f1 = dl_dd * o.y * c.len.y / d;
    let f2 = dl_dd * o.z * c.len.z / d;
    r.grad = f0 * c.row0 + f1 * c.row1 + f2 * c.row2;
    return r;
}

struct FfdForward {
    w: vec3<f32>,
    jac: mat3x3<f32>, // columns = d/dx_c (matches the row-major mirror below)
}

// The blended forward map `W(x) = x + lambda(x) * sum B * D` and its
// Jacobian `I + disp (outer) grad-lambda + lambda * J_disp`. Loop order
// and accumulation sequence byte-mirror domain_ops.rs `ffd_disp_jac`.
fn ffdForward(c: FfdCage, x: vec3<f32>) -> FfdForward {
    var r: FfdForward;
    let cc = ffdCageCoords(c, x);
    let fo = ffdFalloff(c, cc);
    if (fo.lambda <= 0.0) {
        r.w = x;
        r.jac = mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        return r;
    }
    let grid = vec3<f32>(
        (cc.x + 0.5) * f32(c.n.x - 1),
        (cc.y + 0.5) * f32(c.n.y - 1),
        (cc.z + 0.5) * f32(c.n.z - 1),
    );
    let tu = ffdAxisTaps(c.n.x, grid.x, c.interp.x);
    let tv = ffdAxisTaps(c.n.y, grid.y, c.interp.y);
    let tw = ffdAxisTaps(c.n.z, grid.z, c.interp.z);
    let su = f32(max(c.n.x, 2) - 1);
    let sv = f32(max(c.n.y, 2) - 1);
    let sw = f32(max(c.n.z, 2) - 1);
    var disp = vec3<f32>(0.0);
    var g0 = vec3<f32>(0.0); // d(disp)/d(grid_u)
    var g1 = vec3<f32>(0.0);
    var g2 = vec3<f32>(0.0);
    for (var ku = 0; ku < 4; ku = ku + 1) {
        for (var kv = 0; kv < 4; kv = kv + 1) {
            let wuv = tu.w[ku] * tv.w[kv];
            let duv = tu.d[ku] * tv.w[kv];
            let udv = tu.w[ku] * tv.d[kv];
            for (var kw = 0; kw < 4; kw = kw + 1) {
                let d = ffdDisp(c, tu.idx[ku], tv.idx[kv], tw.idx[kw]);
                let w = wuv * tw.w[kw];
                let gu = duv * tw.w[kw];
                let gv = udv * tw.w[kw];
                let gw = wuv * tw.d[kw];
                disp = disp + w * d;
                g0 = g0 + gu * d;
                g1 = g1 + gv * d;
                g2 = g2 + gw * d;
            }
        }
    }
    r.w = x + fo.lambda * disp;
    // jac[row][col] = disp[row]*dl[col] + lambda*(su*g0[row]*row0[col] + ...)
    // + identity. mat3x3 is column-major: build per column.
    var jc: array<vec3<f32>, 3>;
    for (var col = 0; col < 3; col = col + 1) {
        let jd = su * g0 * c.row0[col] + sv * g1 * c.row1[col] + sw * g2 * c.row2[col];
        jc[col] = disp * fo.grad[col] + fo.lambda * jd;
    }
    jc[0].x = jc[0].x + 1.0;
    jc[1].y = jc[1].y + 1.0;
    jc[2].z = jc[2].z + 1.0;
    r.jac = mat3x3<f32>(jc[0], jc[1], jc[2]);
    return r;
}

fn ffdDet(m: mat3x3<f32>) -> f32 {
    // Hand-rolled (same operation order as domain_ops.rs mat3_det, which
    // indexes [row][col]; mat3x3 here is column-major so m[c][r]).
    return m[0][0] * (m[1][1] * m[2][2] - m[2][1] * m[1][2])
        - m[1][0] * (m[0][1] * m[2][2] - m[2][1] * m[0][2])
        + m[2][0] * (m[0][1] * m[1][2] - m[1][1] * m[0][2]);
}

// March-factor floor on a fold-over cage — mirror of FFD_FACTOR_FLOOR.
const FFD_FACTOR_FLOOR: f32 = 0.05;

// Fixed OUTER Newton iteration count — mirror of FFD_NEWTON_ITERS. The
// backtracking step choice inside an iteration branches on residual
// comparisons both twins evaluate in the same order (the det-guard
// divergence class, knife-edge ties only).
const FFD_NEWTON_ITERS: i32 = 6;

// `W(x)` alone — the cheap half of ffdForward for backtracking
// candidates and seed scoring: the SAME disp taps in the SAME order,
// with the gradient accumulators and Jacobian assembly removed (disp's
// ops are untouched, so the value is bit-identical to ffdForward's w —
// pinned by the CPU twin's forward_pos_bitwise test). Mirror of
// forward_pos. [prior doc:]
// candidates and seed scoring. Byte-mirror of forward_pos.
fn ffdForwardPos(c: FfdCage, x: vec3<f32>) -> vec3<f32> {
    let cc = ffdCageCoords(c, x);
    let fo = ffdFalloff(c, cc);
    if (fo.lambda <= 0.0) {
        return x;
    }
    let grid = vec3<f32>(
        (cc.x + 0.5) * f32(c.n.x - 1),
        (cc.y + 0.5) * f32(c.n.y - 1),
        (cc.z + 0.5) * f32(c.n.z - 1),
    );
    let tu = ffdAxisTaps(c.n.x, grid.x, c.interp.x);
    let tv = ffdAxisTaps(c.n.y, grid.y, c.interp.y);
    let tw = ffdAxisTaps(c.n.z, grid.z, c.interp.z);
    var disp = vec3<f32>(0.0);
    for (var ku = 0; ku < 4; ku = ku + 1) {
        for (var kv = 0; kv < 4; kv = kv + 1) {
            let wuv = tu.w[ku] * tv.w[kv];
            for (var kw = 0; kw < 4; kw = kw + 1) {
                let d = ffdDisp(c, tu.idx[ku], tv.idx[kv], tw.idx[kw]);
                let w = wuv * tw.w[kw];
                disp = disp + w * d;
            }
        }
    }
    return x + fo.lambda * disp;
}

struct FfdInv3 {
    ok: bool,
    m: mat3x3<f32>,
}

// Adjugate/det inverse — row-major mirror of the CPU `mat3_inverse`
// (m[col][row] here). The 1e-4 gate is not epsilon: f32 det noise is ~1e-6 for
// O(1) Jacobians, so a smaller one never fires and near-folds shimmer through
// huge cofactor inverses.
//
// Shared by the iteration below and the bake-only re-evaluation after it, so
// the two can never drift into different arithmetic — the same reason the CPU
// twin has one `mat3_inverse` rather than two copies.
fn ffdInverse3(m: mat3x3<f32>) -> FfdInv3 {
    var r: FfdInv3;
    let det = ffdDet(m);
    if (abs(det) < 1e-4) {
        r.ok = false;
        r.m = mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        return r;
    }
    let inv_det = 1.0 / det;
    var ic: array<vec3<f32>, 3>;
    // inv[row][col] in the mirror = ic[col][row] here.
    ic[0] = vec3<f32>(
        (m[1][1] * m[2][2] - m[2][1] * m[1][2]) * inv_det,
        (m[2][1] * m[0][2] - m[0][1] * m[2][2]) * inv_det,
        (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * inv_det,
    );
    ic[1] = vec3<f32>(
        (m[2][0] * m[1][2] - m[1][0] * m[2][2]) * inv_det,
        (m[0][0] * m[2][2] - m[2][0] * m[0][2]) * inv_det,
        (m[1][0] * m[0][2] - m[0][0] * m[1][2]) * inv_det,
    );
    ic[2] = vec3<f32>(
        (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * inv_det,
        (m[2][0] * m[0][1] - m[0][0] * m[2][1]) * inv_det,
        (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * inv_det,
    );
    r.ok = true;
    r.m = mat3x3<f32>(ic[0], ic[1], ic[2]);
    return r;
}

struct FfdRun {
    x: vec3<f32>,
    e: f32,
    haveInv: bool,
    inv: mat3x3<f32>,
}

// One damped Newton run from `seed`: fixed outer count, backtracking
// step scales 1 / 0.5 / 0.25 (first improvement wins; none -> the
// iterate stays put). Byte-mirror of op_ffd_warp's `run` closure.
fn ffdNewtonRun(cage: FfdCage, p: vec3<f32>, seed: vec3<f32>) -> FfdRun {
    var r: FfdRun;
    r.x = seed;
    // Seed residual folded with iteration 0's forward eval: r.x == seed
    // there, so this is the SAME pure-function call — bit-identical.
    var fw = ffdForward(cage, seed);
    r.e = length(fw.w - p);
    r.haveInv = false;
    r.inv = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    for (var it = 0; it < FFD_NEWTON_ITERS; it = it + 1) {
        if (it > 0) {
            fw = ffdForward(cage, r.x);
        }
        let e = fw.w - p;
        let iv = ffdInverse3(fw.jac);
        if (!iv.ok) {
            r.haveInv = false;
            break;
        }
        r.inv = iv.m;
        r.haveInv = true;
        let dx = vec3<f32>(
            r.inv[0][0] * e.x + r.inv[1][0] * e.y + r.inv[2][0] * e.z,
            r.inv[0][1] * e.x + r.inv[1][1] * e.y + r.inv[2][1] * e.z,
            r.inv[0][2] * e.x + r.inv[1][2] * e.y + r.inv[2][2] * e.z,
        );
        var improved = false;
        for (var bt = 0; bt < 3; bt = bt + 1) {
            var s = 1.0;
            if (bt == 1) { s = 0.5; }
            if (bt == 2) { s = 0.25; }
            let xs = r.x - s * dx;
            let es = length(ffdForwardPos(cage, xs) - p);
            if (es < r.e) {
                r.x = xs;
                r.e = es;
                improved = true;
                break;
            }
        }
        if (!improved) {
            // Stall fixed point: r.x unchanged means the next iteration
            // recomputes fw/det/inv/dx bit-for-bit (pure functions of
            // unchanged inputs; the singular path broke above before
            // backtracking) and rejects the same three candidates.
            // r.haveInv/r.inv were assigned for THIS iterate, so breaking
            // returns state bit-identical to running the remaining
            // iterations. Mirror of op_ffd_warp's stall-break.
            break;
        }
        // BAKE ONLY — stop once the iterate is converged to the bake's own
        // scale. The march never gets here (`FFD_EXACT_C` is false in every
        // march-side composition, so the whole test const-folds out) and
        // neither does vm_parity's harness, which never writes the channel —
        // so the fixed iteration count that keeps the CPU and GPU twins in
        // lockstep is untouched on the path those twins are compared on.
        //
        // The MIN is load-bearing. `vmFfdTol` alone is a voxel-scaled number
        // and can be looser than the cage-relative `conv_tol` the sheet
        // selection tests below use; exiting above that would leave `a_conv`
        // false, drop the selection into its near-tie branch and disarm the
        // caustic flip fold. Taking the min can only tighten.
        if (FFD_EXACT_C && (vmFfdMode & FFD_MODE_BAKE) != 0 && vmFfdTol > 0.0) {
            if (r.e <= min(vmFfdTol, 1e-3 * cage.band)) {
                break;
            }
        }
    }
    // BAKE ONLY — re-evaluate the Jacobian AT the iterate being returned.
    //
    // `r.inv` above is the inverse at the point the iteration STARTED from:
    // it is assigned before backtracking moves `r.x`, so by the time the run
    // returns it is one step stale. `ffdWarp` turns it into the Hoelder march
    // factor, which multiplies the value the bake stores — so at bake time the
    // staleness is baked into the number rather than merely into one frame's
    // step length. One extra forward eval per warped voxel buys the factor that
    // actually belongs to the preimage being stored.
    //
    // Deliberately not done on the march: it is a whole extra `ffdForward` per
    // sample for a step-length refinement the marcher re-derives next step
    // anyway.
    if (FFD_EXACT_C && (vmFfdMode & FFD_MODE_BAKE) != 0 && r.haveInv) {
        let fin = ffdInverse3(ffdForward(cage, r.x).jac);
        r.haveInv = fin.ok;
        r.inv = fin.m;
    }
    return r;
}

struct FfdWarpOut {
    pos: vec3<f32>,
    factor: f32,
    resid: f32,
    // March-only band-entry step cap: distance past the shell + 0.25*band
    // for outside-band samples (band > 0); 1e30 otherwise. GPU-only like
    // the march factor on the CPU twin — never feeds the value channel.
    stepCap: f32,
}

// Lattice inverse warp — byte-mirror of op_ffd_warp: damped fixed-count
// Newton run from TWO seeds (the sample, and the REST position of the
// control whose deformed position lands nearest p — the control grid as
// a coarse global inverse table; this is what makes strong bends work,
// see the CPU twin's doc). The winner is the converged run deepest in
// the cage. Returns the preimage, the Hoelder march factor
// min(1, 1/sqrt(|Jinv|_1 * |Jinv|_inf)), and the residual |W(x) - p| of
// the returned iterate — the walker folds the residual into a chain
// bias subtracted once in the DISTANCE epilogue, so a stalled inverse
// marches conservatively instead of tunneling.
fn ffdWarp(p: vec3<f32>, head: PrimMirrorEntry, payloadStart: i32, count: i32) -> FfdWarpOut {
    var out: FfdWarpOut;
    out.pos = p;
    out.factor = 1.0;
    out.resid = 0.0;
    out.stepCap = 1e30;
    let cage = ffdDecode(head, payloadStart, count);
    if (!cage.valid) {
        return out;
    }
    // Exact early-out: the band law (with the basis CLAMPED outside the
    // cage, so the displacement bound holds globally) keeps every moved
    // point inside cage + band — a sample at falloff 0 is its own
    // preimage.
    let p_c = ffdCageCoords(cage, p);
    let fo0 = ffdFalloff(cage, p_c);
    if (fo0.lambda <= 0.0) {
        // Band-entry step cap: a step launched from out here by the exact
        // identity d can overshoot compressed clearance inside the shell
        // by up to half the band. Cap the marcher's step at shell entry +
        // a quarter band: the falloff is C1 with ZERO slope at the band
        // edge, so the first in-band sample sees O(depth^2) displacement
        // and a still-honest local factor. band == 0 (at-rest cage) keeps
        // 1e30 — the exact-identity pin stays step-identical.
        if (cage.band > 0.0) {
            var d2b = 0.0;
            for (var a = 0; a < 3; a = a + 1) {
                let over = max(abs(p_c[a]) - 0.5, 0.0) * cage.len[a];
                d2b = d2b + over * over;
            }
            // Divide by the frame's world->metric Lipschitz bound: the
            // over-metric distance can overstate world distance to the
            // shell by up to metricL under owner shear — undivided, the
            // cap over-permits the entry step and the band-entry
            // overshoot rip returns on sheared-cage chains. Orthogonal
            // frames keep metricL == 1 (bit-exact old cap).
            out.stepCap = (max(sqrt(d2b) - cage.band, 0.0) + 0.25 * cage.band) / cage.metricL;
        }
        return out;
    }

    // A positive production d_max below a quarter cell proves the global
    // seed cannot be selected.  Skip its all-controls argmin entirely for
    // mild cages; zero/malformed legacy heads retain the safe scan.
    let unit0 = cage.row0 * cage.len.x;
    let unit1 = cage.row1 * cage.len.y;
    let unit2 = cage.row2 * cage.len.z;
    var cell_min = 1e30;
    if (cage.n.x > 1) { cell_min = min(cell_min, cage.len.x / f32(cage.n.x - 1)); }
    if (cage.n.y > 1) { cell_min = min(cell_min, cage.len.y / f32(cage.n.y - 1)); }
    if (cage.n.z > 1) { cell_min = min(cell_min, cage.len.z / f32(cage.n.z - 1)); }
    if (cell_min >= 1e30) {
        cell_min = min(cage.len.x, min(cage.len.y, cage.len.z));
    }
    let definitelyMild = head.origin.w > 0.0 && head.origin.w < 0.25 * cell_min;

    // Global seed: rest position of the control whose DEFORMED position
    // lands nearest p, measured per cage axis in world units.
    var best_m = 1e30;
    var best_d = vec3<f32>(0.0);
    var best_rd = vec3<f32>(0.0);
    if (!definitelyMild) {
        for (var k = 0; k < cage.n.z; k = k + 1) {
            for (var j = 0; j < cage.n.y; j = j + 1) {
                for (var i = 0; i < cage.n.x; i = i + 1) {
                    var cc = vec3<f32>(0.0);
                    if (cage.n.x > 1) { cc.x = f32(i) / f32(cage.n.x - 1) - 0.5; }
                    if (cage.n.y > 1) { cc.y = f32(j) / f32(cage.n.y - 1) - 0.5; }
                    if (cage.n.z > 1) { cc.z = f32(k) / f32(cage.n.z - 1) - 0.5; }
                    let rd = (cc - p_c) * cage.len;
                    let d = ffdDisp(cage, i, j, k);
                    let ev = vec3<f32>(
                        rd.x + dot(unit0, d),
                        rd.y + dot(unit1, d),
                        rd.z + dot(unit2, d),
                    );
                    let m = dot(ev, ev);
                    if (m < best_m) {
                        best_m = m;
                        best_d = d;
                        best_rd = rd;
                    }
                }
            }
        }
    }
    let seed_b = p + best_rd.x * unit0 + best_rd.y * unit1 + best_rd.z * unit2;

    // The plain seed always runs; the global seed only when its control
    // displacement is meaningful against the cell (deterministic
    // threshold — mild cages keep the single-run cost).
    let ra = ffdNewtonRun(cage, p, p);
    let run_b = !definitelyMild && length(best_d) >= 0.25 * cell_min;
    var rb: FfdRun;
    rb.x = p;
    rb.e = 1e30;
    rb.haveInv = false;
    if (run_b) {
        rb = ffdNewtonRun(cage, p, seed_b);
    }

    // Sheet selection — mirror of the CPU twin: prefer a CONVERGED run;
    // both converged -> the sheet deeper in the cage (higher falloff);
    // ties keep the plain run.
    let conv_tol = 1e-3 * cage.band;
    let a_conv = ra.e < conv_tol;
    let b_conv = rb.e < conv_tol;
    var pick_b = false;
    if (a_conv && b_conv) {
        let la = ffdFalloff(cage, ffdCageCoords(cage, ra.x)).lambda;
        let lb = ffdFalloff(cage, ffdCageCoords(cage, rb.x)).lambda;
        pick_b = lb > la;
    } else if (a_conv || b_conv) {
        pick_b = b_conv;
    } else {
        pick_b = rb.e < ra.e;
    }
    var win = ra;
    if (pick_b) { win = rb; }
    // Sheet-flip ambiguity (the caustic double image): both runs CONVERGED
    // but to preimages farther apart than seed noise — the picked field
    // can jump sheets as p slides, a cliff with ~zero Newton residual and
    // so zero bias protection. The rest-space chain field is 1-Lipschitz,
    // so the other sheet's value is within |xa - xb| of the picked one:
    // fold that gap into the REPORTED residual (capped at the full band —
    // two converged preimages of one p sit within disp(xa) + disp(xb) <=
    // band; larger is a chain-global crush by another name). The
    // 0.05*cell gate keeps ordinary converged samples bit-untouched.
    // f32 byte-mirror of op_ffd_warp's fold.
    var resid = win.e;
    if (a_conv && b_conv) {
        let flipDist = length(ra.x - rb.x);
        if (flipDist > 0.05 * cell_min) {
            resid = max(resid, min(flipDist, cage.band));
        }
    }

    if (!(abs(win.x.x) < 1e30 && abs(win.x.y) < 1e30 && abs(win.x.z) < 1e30)
        || !(win.e < 1e30)) {
        // Magnitude bound: catches NaN (comparison false) AND runaway
        // iterates, and survives fast-math backends. Residual = half the
        // band (the displacement bound) so the march creeps through the
        // garbage instead of trusting it.
        out.factor = FFD_FACTOR_FLOOR;
        out.resid = 0.5 * cage.band;
        return out;
    }
    var factor = FFD_FACTOR_FLOOR;
    if (win.haveInv) {
        // Hoelder bound: rows/cols of the ROW-MAJOR inverse; inv here is
        // column-major so row r = (inv[0][r], inv[1][r], inv[2][r]).
        var col_sum = vec3<f32>(0.0);
        var row_max = 0.0;
        for (var rr = 0; rr < 3; rr = rr + 1) {
            let row = vec3<f32>(abs(win.inv[0][rr]), abs(win.inv[1][rr]), abs(win.inv[2][rr]));
            row_max = max(row_max, row.x + row.y + row.z);
            col_sum = col_sum + row;
        }
        let col_max = max(col_sum.x, max(col_sum.y, col_sum.z));
        factor = clamp(1.0 / sqrt(row_max * col_max), FFD_FACTOR_FLOOR, 1.0);
    }
    out.pos = win.x;
    out.factor = factor;
    out.resid = resid;
    return out;
}
// [lattice-axis:end] — booleans/ffd.wgsl
