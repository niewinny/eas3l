//! The FFD cage: decode, basis, falloff, forward map and its Jacobian, and
//! the warp entry points (`op_ffd_warp` / `op_ffd_warp_full`).
//!
//! The f64 bodies are BYTE-MIRRORS of the WGSL (`texture_helpers/` /
//! `booleans/`), pinned by `renderer/tests/vm_parity.rs`: move, never reflow.

use super::*;

// ============================================================================
// Lattice (FFD cage) domain warp — see `Opcode::Lattice`.
//
// Named `ffd_*`/`cage_*` deliberately: "lattice" alone already means the
// brick/voxel grid everywhere in the renderer.
// ============================================================================

/// Per-axis interpolation weights + d/dt for the 4-tap window, matching
/// Blender's `key_curve_position_weights` families (wire codes follow
/// Blender's KeyInterpolationType numbering: 0 = LINEAR, 1 = CARDINAL
/// (fc = 0.71), 2 = BSPLINE, 3 = CATMULL_ROM (fc = 0.5)). The cardinal
/// family is `w0 = -fc t3 + 2fc t2 - fc t`, `w1 = (2-fc) t3 + (fc-3) t2 + 1`,
/// `w2 = (fc-2) t3 + (3-2fc) t2 + fc t`, `w3 = fc t3 - fc t2`; all four
/// families sum to exactly 1 for every t (partition of unity), so the
/// DISPLACEMENT interpolation below is exactly zero on an at-rest cage.
pub(super) fn ffd_basis(interp: u32, t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    match interp {
        0 => ([0.0, 1.0 - t, t, 0.0], [0.0, -1.0, 1.0, 0.0]),
        2 => (
            [
                -t3 / 6.0 + 0.5 * t2 - 0.5 * t + 1.0 / 6.0,
                0.5 * t3 - t2 + 2.0 / 3.0,
                -0.5 * t3 + 0.5 * t2 + 0.5 * t + 1.0 / 6.0,
                t3 / 6.0,
            ],
            [
                -0.5 * t2 + t - 0.5,
                1.5 * t2 - 2.0 * t,
                -1.5 * t2 + t + 0.5,
                0.5 * t2,
            ],
        ),
        code => {
            let fc = if code == 1 { 0.71 } else { 0.5 };
            (
                [
                    -fc * t3 + 2.0 * fc * t2 - fc * t,
                    (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                    (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                    fc * t3 - fc * t2,
                ],
                [
                    -3.0 * fc * t2 + 4.0 * fc * t - fc,
                    3.0 * (2.0 - fc) * t2 + 2.0 * (fc - 3.0) * t,
                    3.0 * (fc - 2.0) * t2 + 2.0 * (3.0 - 2.0 * fc) * t + fc,
                    3.0 * fc * t2 - 2.0 * fc * t,
                ],
            )
        }
    }
}

/// One axis of the tensor gather: tap indices (clamped like Blender's
/// lattice deform), weights and d/d(cage coord). A 1-point axis pins its
/// single tap with weight 1 and zero derivative.
fn ffd_axis_taps(n: usize, c: f64, interp: u32) -> ([usize; 4], [f64; 4], [f64; 4]) {
    if n <= 1 {
        return ([0, 0, 0, 0], [0.0, 1.0, 0.0, 0.0], [0.0; 4]);
    }
    // Continuous grid coordinate over [0, n-1]; the tap window extends one
    // point past each side of the containing span, indices clamped to the
    // grid (Blender's boundary behaviour). The span fraction `t` is
    // CLAMPED to [0, 1] as well: a sample outside the cage (the falloff
    // band, or a Newton iterate that overshot a face) samples the FACE
    // displacement — constant extension, derivative zero. An unclamped t
    // extrapolates the basis polynomials (cubic in t), so band samples a
    // few cage-units out saw displacements of 1000x the controls and
    // Newton iterates that crossed a face rocketed off instead of being
    // pulled back (measured: every >=60-degree bend diverged).
    let span_max = (n - 2) as f64;
    let i0 = c.floor().clamp(0.0, span_max);
    let t_raw = c - i0;
    let t = t_raw.clamp(0.0, 1.0);
    let i0 = i0 as usize;
    let idx = [
        i0.saturating_sub(1),
        i0,
        (i0 + 1).min(n - 1),
        (i0 + 2).min(n - 1),
    ];
    let (w, d) = ffd_basis(interp, t);
    let d = if t_raw == t { d } else { [0.0; 4] };
    (idx, w, d)
}

/// The lattice head + payload, decoded. `axes` on the HEAD entry are the
/// INVERSE-matrix rows of the cage frame (world -> cage-local, dotting a
/// world vector with row j gives cage coord j in [-0.5, 0.5] across the
/// cage), so a scaled/rotated lattice object needs no orthonormality.
pub(super) struct FfdCage<'a> {
    pub(super) origin: [f64; 3],
    pub(super) rows: [[f64; 3]; 3],
    /// World length of one cage unit per axis (1/|row|), for band math.
    pub(super) len: [f64; 3],
    pub(super) n: [usize; 3],
    pub(super) interp: [u32; 3],
    /// Falloff band width, world units (= 2x the max control displacement
    /// by the marshal-time band law, which keeps the blended map a
    /// diffeomorphism: nothing can move further than half the band).
    pub(super) band: f64,
    pub(super) payload: &'a [PrimitiveMirror],
}

impl<'a> FfdCage<'a> {
    pub(super) fn decode(
        head: &'a PrimitiveMirror,
        payload: &'a [PrimitiveMirror],
        count: usize,
    ) -> Option<Self> {
        let n = [
            (head.flags & 0xff) as usize,
            ((head.flags >> 8) & 0xff) as usize,
            ((head.flags >> 16) & 0xff) as usize,
        ];
        if n[0] == 0 || n[1] == 0 || n[2] == 0 || n[0] * n[1] * n[2] != count {
            return None;
        }
        if payload.len() * 4 < count {
            return None;
        }
        let interp = [
            head.flip_flags & 0x3,
            (head.flip_flags >> 2) & 0x3,
            (head.flip_flags >> 4) & 0x3,
        ];
        let rows = head.axes;
        let mut len = [0.0; 3];
        for a in 0..3 {
            let r2 = rows[a][0] * rows[a][0] + rows[a][1] * rows[a][1] + rows[a][2] * rows[a][2];
            if r2 < 1e-24 {
                return None;
            }
            len[a] = 1.0 / r2.sqrt();
        }
        Some(Self {
            origin: head.origin,
            rows,
            len,
            n,
            interp,
            band: head.blend_radius.max(0.0),
            payload,
        })
    }

    /// World displacement of control point (i, j, k) — packed 4 points per
    /// payload entry in the origin/axis xyz lanes.
    pub(super) fn disp(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let idx = i + j * self.n[0] + k * self.n[0] * self.n[1];
        let e = &self.payload[idx / 4];
        match idx % 4 {
            0 => e.origin,
            1 => e.axes[0],
            2 => e.axes[1],
            _ => e.axes[2],
        }
    }

    pub(super) fn cage_coords(&self, x: [f64; 3]) -> [f64; 3] {
        let rel = [
            x[0] - self.origin[0],
            x[1] - self.origin[1],
            x[2] - self.origin[2],
        ];
        [
            rel[0] * self.rows[0][0] + rel[1] * self.rows[0][1] + rel[2] * self.rows[0][2],
            rel[0] * self.rows[1][0] + rel[1] * self.rows[1][1] + rel[2] * self.rows[1][2],
            rel[0] * self.rows[2][0] + rel[1] * self.rows[2][1] + rel[2] * self.rows[2][2],
        ]
    }

    /// Falloff weight and its world gradient at cage coords `c`: 1 deep
    /// inside the cage, smoothstepped to exactly 0 at world distance
    /// `band` outside it. C1 everywhere (smoothstep has zero slope at
    /// both ends, so the cage face and the band edge are crease-free).
    pub(super) fn falloff(&self, c: [f64; 3]) -> (f64, [f64; 3]) {
        let mut d2 = 0.0;
        let mut o = [0.0; 3];
        for a in 0..3 {
            let over = (c[a].abs() - 0.5).max(0.0) * self.len[a];
            o[a] = if c[a] < 0.0 { -over } else { over };
            d2 += over * over;
        }
        if d2 <= 0.0 {
            return (1.0, [0.0; 3]);
        }
        if self.band <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let d = d2.sqrt();
        if d >= self.band {
            return (0.0, [0.0; 3]);
        }
        let q = d / self.band;
        let lambda = 1.0 - q * q * (3.0 - 2.0 * q);
        // dlambda/dd = -(6q - 6q^2)/band; dd/dx = sum (o_a/d) * unit-row_a.
        let dl_dd = -(6.0 * q - 6.0 * q * q) / self.band;
        let mut grad = [0.0; 3];
        for a in 0..3 {
            // o_a already carries len_a; unit row = row * len_a, so the
            // combined per-axis factor is o_a * len_a / d.
            let f = dl_dd * o[a] * self.len[a] / d;
            grad[0] += f * self.rows[a][0];
            grad[1] += f * self.rows[a][1];
            grad[2] += f * self.rows[a][2];
        }
        (lambda, grad)
    }

    /// Raw FFD displacement `sum B(c) * D[ijk]` and its world Jacobian
    /// (3x3, rows = world components, columns = d/dx_c) at cage coords `c`.
    pub(super) fn ffd_disp_jac(&self, c: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
        let grid = [
            (c[0] + 0.5) * (self.n[0] - 1) as f64,
            (c[1] + 0.5) * (self.n[1] - 1) as f64,
            (c[2] + 0.5) * (self.n[2] - 1) as f64,
        ];
        let (iu, wu, du) = ffd_axis_taps(self.n[0], grid[0], self.interp[0]);
        let (iv, wv, dv) = ffd_axis_taps(self.n[1], grid[1], self.interp[1]);
        let (iw, ww, dw) = ffd_axis_taps(self.n[2], grid[2], self.interp[2]);
        // d(grid_a)/dx = (n_a - 1) * row_a.
        let su = (self.n[0].max(2) - 1) as f64;
        let sv = (self.n[1].max(2) - 1) as f64;
        let sw = (self.n[2].max(2) - 1) as f64;
        let mut disp = [0.0; 3];
        // Accumulate d(disp)/d(grid) per axis, then chain through the rows.
        let mut g = [[0.0; 3]; 3]; // g[axis][world component]
        for (ku, &pu) in iu.iter().enumerate() {
            for (kv, &pv) in iv.iter().enumerate() {
                let wuv = wu[ku] * wv[kv];
                let duv = du[ku] * wv[kv];
                let udv = wu[ku] * dv[kv];
                for (kw, &pw) in iw.iter().enumerate() {
                    let d = self.disp(pu, pv, pw);
                    let w = wuv * ww[kw];
                    let gu = duv * ww[kw];
                    let gv = udv * ww[kw];
                    let gw = wuv * dw[kw];
                    for r in 0..3 {
                        disp[r] += w * d[r];
                        g[0][r] += gu * d[r];
                        g[1][r] += gv * d[r];
                        g[2][r] += gw * d[r];
                    }
                }
            }
        }
        let mut jac = [[0.0; 3]; 3];
        for r in 0..3 {
            for cc in 0..3 {
                jac[r][cc] = su * g[0][r] * self.rows[0][cc]
                    + sv * g[1][r] * self.rows[1][cc]
                    + sw * g[2][r] * self.rows[2][cc];
            }
        }
        (disp, jac)
    }

    /// Displacement alone — ffd_disp_jac's tap loop with the gradient
    /// accumulators removed. Every op feeding `disp` is identical in kind
    /// and order, so the result is bit-equal to `ffd_disp_jac(c).0`
    /// (pinned by `forward_pos_bitwise`). WGSL twin: ffdForwardPos.
    pub(super) fn ffd_disp(&self, c: [f64; 3]) -> [f64; 3] {
        let grid = [
            (c[0] + 0.5) * (self.n[0] - 1) as f64,
            (c[1] + 0.5) * (self.n[1] - 1) as f64,
            (c[2] + 0.5) * (self.n[2] - 1) as f64,
        ];
        let (iu, wu, _du) = ffd_axis_taps(self.n[0], grid[0], self.interp[0]);
        let (iv, wv, _dv) = ffd_axis_taps(self.n[1], grid[1], self.interp[1]);
        let (iw, ww, _dw) = ffd_axis_taps(self.n[2], grid[2], self.interp[2]);
        let mut disp = [0.0; 3];
        for (ku, &pu) in iu.iter().enumerate() {
            for (kv, &pv) in iv.iter().enumerate() {
                let wuv = wu[ku] * wv[kv];
                for (kw, &pw) in iw.iter().enumerate() {
                    let d = self.disp(pu, pv, pw);
                    let w = wuv * ww[kw];
                    for r in 0..3 {
                        disp[r] += w * d[r];
                    }
                }
            }
        }
        disp
    }

    /// The blended forward map `W(x) = x + lambda(x) * ffd_disp(x)` and its
    /// Jacobian `I + disp (x) grad-lambda + lambda * J_disp`.
    pub(super) fn forward(&self, x: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
        let c = self.cage_coords(x);
        let (lambda, dl) = self.falloff(c);
        if lambda <= 0.0 {
            return (x, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
        let (disp, jd) = self.ffd_disp_jac(c);
        let w = [
            x[0] + lambda * disp[0],
            x[1] + lambda * disp[1],
            x[2] + lambda * disp[2],
        ];
        let mut jac = [[0.0; 3]; 3];
        for r in 0..3 {
            for cc in 0..3 {
                jac[r][cc] = disp[r] * dl[cc] + lambda * jd[r][cc];
            }
            jac[r][r] += 1.0;
        }
        (w, jac)
    }

    /// `W(x)` alone — the cheap half of `forward` for backtracking
    /// candidates and seed scoring (no Jacobian accumulation).
    pub(super) fn forward_pos(&self, x: [f64; 3]) -> [f64; 3] {
        let c = self.cage_coords(x);
        let (lambda, _) = self.falloff(c);
        if lambda <= 0.0 {
            return x;
        }
        let disp = self.ffd_disp(c);
        [
            x[0] + lambda * disp[0],
            x[1] + lambda * disp[1],
            x[2] + lambda * disp[2],
        ]
    }

    /// World rest position of control (i, j, k) MINUS `p`, approximated in
    /// per-axis world units (cage-coord delta scaled by the axis length —
    /// exact for orthogonal cage frames, a fine seed metric for skewed
    /// ones). Used by the global-seed argmin, so no `rows` inverse is
    /// needed anywhere.
    pub(super) fn rest_delta(&self, p_c: [f64; 3], i: usize, j: usize, k: usize) -> [f64; 3] {
        let c = [
            if self.n[0] > 1 {
                i as f64 / (self.n[0] - 1) as f64 - 0.5
            } else {
                0.0
            },
            if self.n[1] > 1 {
                j as f64 / (self.n[1] - 1) as f64 - 0.5
            } else {
                0.0
            },
            if self.n[2] > 1 {
                k as f64 / (self.n[2] - 1) as f64 - 0.5
            } else {
                0.0
            },
        ];
        [
            (c[0] - p_c[0]) * self.len[0],
            (c[1] - p_c[1]) * self.len[1],
            (c[2] - p_c[2]) * self.len[2],
        ]
    }
}

pub(super) fn mat3_det(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Adjugate / det. Returns `None` on a (near-)singular Jacobian —
/// fold-over cage. The threshold is 1e-4, NOT machine epsilon: the f32
/// GPU twin's det carries ~1e-6 cancellation noise for O(1)-normalized
/// Jacobians, so a 1e-12 gate never fires there and near-folds bounce
/// through cofactor inverses of ~1e7 until the magnitude guard catches
/// them (sample-to-sample shimmer). 1e-4 trips on both twins at the
/// same deformations. Sane cages sit at det ~ 1 (J = I + bounded terms
/// under the band law), so the gate is far from live geometry.
pub(super) fn mat3_inverse(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = mat3_det(m);
    if det.abs() < 1e-4 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut inv = [[0.0; 3]; 3];
    inv[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
    inv[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
    inv[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;
    inv[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det;
    inv[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
    inv[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;
    inv[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
    inv[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
    inv[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;
    Some(inv)
}

/// Fixed OUTER Newton iteration count for the FFD inverse. Fixed — NEVER
/// data-dependent — so the f32 GPU twin walks the same outer loop and
/// CPU/GPU parity stays a rounding question. (The backtracking step
/// choice INSIDE an iteration branches on residual comparisons; both
/// twins evaluate the same comparisons in the same order, so divergence
/// is confined to knife-edge ties — the det-guard class.)
pub(super) const FFD_NEWTON_ITERS: usize = 6;

/// Backtracking step scales tried per iteration, first improvement wins;
/// if none improves the iterate stays put (a stalled sample: the
/// returned residual keeps the march honest via VM_DISTANCE bias).
pub(super) const FFD_BACKTRACK: [f64; 3] = [1.0, 0.5, 0.25];

/// March-factor floor when the Jacobian is singular (fold-over cage):
/// small enough to march the garbage region safely, large enough not to
/// freeze the ray.
pub(super) const FFD_FACTOR_FLOOR: f64 = 0.05;

pub(in crate::evaluator) fn op_ffd_warp(
    p: [f64; 3],
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
) -> ([f64; 3], f64, f64) {
    let (x, factor, e_rep, _) = op_ffd_warp_full(p, head, payload, count);
    (x, factor, e_rep)
}

/// [`op_ffd_warp`] plus the TRUE final iterate error as the fourth
/// element. The third element (the REPORTED residual) folds the
/// sheet-flip ambiguity gap on top of the iterate error — protection,
/// not convergence — so tests that pin Newton convergence quality must
/// read the fourth element, and everything that feeds the march/mesher
/// bias must keep reading the third.
pub(super) fn op_ffd_warp_full(
    p: [f64; 3],
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
) -> ([f64; 3], f64, f64, f64) {
    let Some(cage) = FfdCage::decode(head, payload, count) else {
        return (p, 1.0, 0.0, 0.0);
    };

    // Exact early-out: the band law (band = 2 x max displacement, with
    // the basis CLAMPED outside the cage so the bound holds globally)
    // keeps every moved point inside cage + band, so a sample at falloff
    // 0 is its own preimage.
    let p_c = cage.cage_coords(p);
    let (lambda, _) = cage.falloff(p_c);
    if lambda <= 0.0 {
        return (p, 1.0, 0.0, 0.0);
    }

    // The second (global) seed is only eligible when a control can move
    // by at least a quarter cell.  The production head already carries a
    // conservative global d_max, so a positive bound below that threshold
    // proves the expensive all-controls argmin cannot be used.  A zero or
    // malformed bound deliberately falls back to the scan: hand-built
    // fixtures and old payloads must stay safe.
    let mut cell_min = f64::INFINITY;
    for a in 0..3 {
        if cage.n[a] > 1 {
            cell_min = cell_min.min(cage.len[a] / (cage.n[a] - 1) as f64);
        }
    }
    if !cell_min.is_finite() {
        cell_min = cage.len[0].min(cage.len[1]).min(cage.len[2]);
    }
    let definitely_mild =
        head.taper.is_finite() && head.taper > 0.0 && head.taper < 0.25 * cell_min;

    // Global seed: the REST position of the control whose DEFORMED
    // position lands nearest p — the control grid is a free coarse
    // inverse table, and seeding at the rest point (rather than
    // p - D*, which carries the deformed-frame offset in the WRONG
    // orientation under strong rotation) starts within half a cell of
    // the true interior preimage. Distances are measured per cage axis
    // in world units (unit_a . D is the world displacement along axis
    // a; exact for orthogonal frames, a fine seed metric for skewed
    // ones).
    let mut best_d = [0.0f64; 3];
    let mut best_rd = [0.0f64; 3];
    let mut best_m = f64::INFINITY;
    if !definitely_mild {
        for k in 0..cage.n[2] {
            for j in 0..cage.n[1] {
                for i in 0..cage.n[0] {
                    let rd = cage.rest_delta(p_c, i, j, k);
                    let d = cage.disp(i, j, k);
                    let mut m = 0.0;
                    for a in 0..3 {
                        let ua = [
                            cage.rows[a][0] * cage.len[a],
                            cage.rows[a][1] * cage.len[a],
                            cage.rows[a][2] * cage.len[a],
                        ];
                        let e = rd[a] + ua[0] * d[0] + ua[1] * d[1] + ua[2] * d[2];
                        m += e * e;
                    }
                    if m < best_m {
                        best_m = m;
                        best_d = d;
                        best_rd = rd;
                    }
                }
            }
        }
    }
    let mut seed_b = p;
    for a in 0..3 {
        let ua = [
            cage.rows[a][0] * cage.len[a],
            cage.rows[a][1] * cage.len[a],
            cage.rows[a][2] * cage.len[a],
        ];
        seed_b[0] += best_rd[a] * ua[0];
        seed_b[1] += best_rd[a] * ua[1];
        seed_b[2] += best_rd[a] * ua[2];
    }

    let err_at = |x: [f64; 3]| -> f64 {
        let w = cage.forward_pos(x);
        ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2)).sqrt()
    };
    // One damped Newton run from a seed: fixed outer count, backtracking
    // step; returns the final iterate, its residual and the last
    // Jacobian inverse (None on singular / never-computed).
    let run = |seed: [f64; 3]| -> ([f64; 3], f64, Option<[[f64; 3]; 3]>) {
        let mut x = seed;
        // Seed residual folded with iteration 0's forward eval: x == seed
        // there, and forward(x).0 is bit-equal to forward_pos(x) (pinned
        // by forward_pos_bitwise), so this is the same value err_at gave.
        // Mirror of ffdNewtonRun's fold.
        let (mut w, mut jac) = cage.forward(seed);
        let mut e_now =
            ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2)).sqrt();
        let mut last_inv: Option<[[f64; 3]; 3]> = None;
        for it in 0..FFD_NEWTON_ITERS {
            if it > 0 {
                let f = cage.forward(x);
                w = f.0;
                jac = f.1;
            }
            let e = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
            let Some(inv) = mat3_inverse(&jac) else {
                last_inv = None;
                break;
            };
            last_inv = Some(inv);
            let dx = [
                inv[0][0] * e[0] + inv[0][1] * e[1] + inv[0][2] * e[2],
                inv[1][0] * e[0] + inv[1][1] * e[1] + inv[1][2] * e[2],
                inv[2][0] * e[0] + inv[2][1] * e[1] + inv[2][2] * e[2],
            ];
            let mut improved = false;
            for &s in &FFD_BACKTRACK {
                let xs = [x[0] - s * dx[0], x[1] - s * dx[1], x[2] - s * dx[2]];
                let es = err_at(xs);
                if es < e_now {
                    x = xs;
                    e_now = es;
                    improved = true;
                    break;
                }
            }
            if !improved {
                // Stall fixed point: x unchanged → the next iteration
                // recomputes the same (w, jac, inv, dx) bit-for-bit and
                // rejects the same candidates; iterating on is the
                // identity on (x, e_now, last_inv). Mirror of
                // ffdNewtonRun's stall-break.
                break;
            }
        }
        (x, e_now, last_inv)
    };

    // The plain seed always runs. The global seed runs only when its
    // displacement is meaningful against the control cell (deterministic
    // threshold — mild cages keep the single-run cost, and there the
    // plain seed's basin is the right one anyway).
    let (xa, ea, inv_a) = run(p);
    let d_len = (best_d[0] * best_d[0] + best_d[1] * best_d[1] + best_d[2] * best_d[2]).sqrt();
    let run_b = !definitely_mild && d_len >= 0.25 * cell_min;
    let (xb, eb, inv_b) = if run_b {
        run(seed_b)
    } else {
        (p, f64::INFINITY, None)
    };

    // Sheet selection: a strong warp can give one sample SEVERAL exact
    // preimages (the falloff band's faded map overlaps the interior
    // map's image). Prefer a CONVERGED run; when both converge, prefer
    // the sheet deeper in the cage (higher falloff) — that is the sheet
    // carrying the deformed surface, and skipping the band-side sheet
    // only drops its phantom caustic copy. Ties keep the plain run.
    let conv_tol = 1e-3 * cage.band;
    let a_conv = ea < conv_tol;
    let b_conv = eb < conv_tol;
    let pick_b = if a_conv && b_conv {
        let (la, _) = cage.falloff(cage.cage_coords(xa));
        let (lb, _) = cage.falloff(cage.cage_coords(xb));
        lb > la
    } else if a_conv || b_conv {
        b_conv
    } else {
        eb < ea
    };
    let (x, e_now, last_inv) = if pick_b {
        (xb, eb, inv_b)
    } else {
        (xa, ea, inv_a)
    };
    // Sheet-flip ambiguity (the caustic double image): both runs CONVERGED
    // but to preimages farther apart than seed noise — the picked field can
    // jump sheets as p slides, a cliff with ~zero Newton residual and so
    // zero bias protection. The rest-space chain field is 1-Lipschitz, so
    // the other sheet's value is within |xa - xb| of the picked one: fold
    // that gap into the REPORTED residual so the cliff carries triangle-
    // inequality protection on the mesher exactly as on the march. Cap at
    // the full band (two converged preimages of one p satisfy
    // |xa - xb| <= disp(xa) + disp(xb) <= band); anything larger is a
    // chain-global crush by another name. The 0.05*cell gate keeps
    // ordinary converged samples (and the at-rest exact-identity pin)
    // bit-untouched. e_now (the true iterate error) still drives the
    // magnitude guard below. f64 twin of ffdWarp's fold.
    let mut e_rep = e_now;
    if a_conv && b_conv {
        let fd =
            ((xa[0] - xb[0]).powi(2) + (xa[1] - xb[1]).powi(2) + (xa[2] - xb[2]).powi(2)).sqrt();
        if fd > 0.05 * cell_min {
            e_rep = e_rep.max(fd.min(cage.band));
        }
    }

    // Magnitude bound instead of is_finite(): catches NaN (comparison
    // false) AND runaway-but-finite iterates, and survives fast-math on
    // the GPU twin — byte-mirror of ffdWarp's guard. Residual = half the
    // band (= the displacement bound): the largest error the map can
    // carry, so the march creeps through the garbage instead of trusting
    // it.
    if !(x[0].abs() < 1e30 && x[1].abs() < 1e30 && x[2].abs() < 1e30 && e_now < 1e30) {
        return (p, FFD_FACTOR_FLOOR, 0.5 * cage.band, 0.5 * cage.band);
    }
    let factor = match last_inv {
        Some(inv) => {
            // Hölder bound sigma_max(J^-1) <= sqrt(||.||_1 * ||.||_inf):
            // conservative for the march AND exactly 1 on an identity
            // Jacobian, so undisplaced regions keep full steps (a
            // Frobenius bound is sqrt(3)x loose at identity — the
            // over-crush class; measured by the
            // at-rest pin below).
            let mut col = [0.0_f64; 3];
            let mut row_max = 0.0_f64;
            for row in &inv {
                let mut r = 0.0;
                for (cc, v) in row.iter().enumerate() {
                    r += v.abs();
                    col[cc] += v.abs();
                }
                row_max = row_max.max(r);
            }
            let col_max = col[0].max(col[1]).max(col[2]);
            (1.0 / (row_max * col_max).sqrt()).clamp(FFD_FACTOR_FLOOR, 1.0)
        }
        None => FFD_FACTOR_FLOOR,
    };
    (x, factor, e_rep, e_now)
}
