//! FFD injectivity: the fold margin, the drag clamp and the sampled probe the
//! authoring and bake sides consult.

use super::cage::{ffd_basis, mat3_det, FfdCage};
use super::*;

/// Lattice (FFD cage) inverse warp — the CPU half of `OP_LATTICE`.
///
/// Returns `(preimage, march factor, residual)`:
/// - the preimage of `p` under the cage's blended forward deformation,
///   found by fixed-count damped Newton run from TWO seeds — the sample
///   itself, and the REST position of the control whose deformed
///   position lands nearest `p` (the control grid is a free coarse
///   inverse table). The winner is the converged run deepest in the
///   cage. The global seed is what makes strong bends work: bends of
///   60 degrees and up swing the surface's image into the falloff band
///   of OTHER material, where the faded band map forms a second
///   solution sheet — Newton seeded at `p` lands on that sheet (or a
///   residual local minimum between sheets) and the visible surface
///   evaluates as empty space. The rest-position seed starts within
///   half a cell of the true interior preimage instead (measured:
///   on-surface stalls on a 60-degree B-spline bend went 26% -> 0.2%,
///   and the seed beats `p - D*`, whose deformed-frame offset points
///   the wrong way under strong rotation).
/// - the per-sample march factor
///   `min(1, 1 / sqrt(||J^-1||_1 * ||J^-1||_inf))` — the Hölder bound on
///   the largest inverse singular value: conservative for the march,
///   exactly 1.0 on an identity Jacobian and outside cage + band.
/// - the residual `|W(x) - p|` of the RETURNED iterate. Any distance
///   evaluated at `x` is exact at `W(x)`, a point `residual` away from
///   `p`, so `VM_DISTANCE` subtracts the accumulated residual once at
///   the epilogue (triangle inequality) and a non-converged inverse can
///   never overshoot the march — stall pockets go conservative instead
///   of tunneling.
///
/// f64 byte-mirror of `ffdWarp` in the WGSL kernels;
/// `renderer/tests/vm_parity.rs` pins the correspondence.
///
/// `payload` are the contiguous slot entries after the head carrying the
/// evaluator-space DISPLACEMENTS of the `count` control points (4 per entry:
/// origin, axis_x, axis_y, axis_z xyz lanes; `co_deform - co` mapped
/// through the lattice object's world matrix). Interpolating
/// displacements (not positions) is exactly Blender's lattice mechanism
/// and makes an at-rest cage the identity everywhere by construction —
/// no linear-precision or boundary caveats.
/// What a cage does to orientation, sampled over its own support.
///
/// An FFD is only invertible while its forward map stays orientation
/// preserving. Once `det J` reaches zero the map FOLDS: two rest points share
/// an image, `W^-1` becomes multi-valued, and an SDF written as `f(W^-1(x))`
/// has no definition there — the renderer's Newton solve picks a sheet per
/// sample and the field degenerates to noise. That is not a bug the sampler
/// can fix; it is a property of the cage.
///
/// So this reports the worst determinant found rather than a yes/no: the
/// authoring side can steer away from the cliff before reaching it, and the
/// bake side can pick a strategy knowing how much room it has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FfdInjectivity {
    /// Smallest `det J` over the sampled support. `1.0` is the identity; `> 0`
    /// means every sampled point is orientation preserving.
    pub min_det: f64,
    /// The world point where `min_det` was attained — what a UI would point at.
    pub min_at: [f64; 3],
    /// How many points were evaluated (sampling is bounded, see the `budget`).
    pub samples: usize,
}

impl FfdInjectivity {
    /// The map turns space inside out somewhere in its support.
    #[must_use]
    pub fn folded(&self) -> bool {
        self.min_det <= 0.0
    }
}

/// Certified bound on `‖J_disp‖` over the cage interior, as a fraction of 1 —
/// the authoring guard. `< 1` PROVES the interior cannot fold.
///
/// A clamp may trust this and not a metric of neighbour differences, which is
/// UNSOUND. The counterexample: give the cage a curl-like field — x-displacement
/// varying along w, y along u, z along v — and the Jacobian picks up three
/// OFF-DIAGONAL terms whose product drives `det(I + A) = 1 + abc` negative while
/// every individual neighbour difference stays small. Measured on the DEFAULT
/// b-spline family: it folds at 1.10 cells with `min_det = -0.29`, and the worst
/// neighbour difference read 0.434 of its limit. A per-axis scalar cannot see a
/// determinant.
///
/// `det(I + A) > 0` whenever `‖A‖ < 1`: then `I + tA` is nonsingular for every
/// `t` in `[0,1]`, so `det(I + tA)` is continuous, never zero and 1 at `t = 0`.
/// So the guard IS that norm. Bounded per cell using only that cell's 4-tap
/// control window, so a local edit is judged locally.
///
/// Interior only: the shell's blend term is held by the marshal's
/// `band = 2 * d_max` law and is not something authoring controls.
#[must_use]
pub fn ffd_cage_fold_margin(
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
) -> Option<f64> {
    let cage = FfdCage::decode(head, payload, count)?;
    Some(ffd_interior_jacobian_bound_with(
        &cage,
        usize::MAX,
        [0.0; 3],
    ))
}

/// The authoring ceiling on [`ffd_cage_fold_margin`].
///
/// CALIBRATED, not the proven value, and the distinction matters. `bound < 1`
/// PROVES no fold, but the bound is a worst-case norm and a real cage sits far
/// under its own worst case: measured against every shape that actually folds
/// (`fold_bound_at_measured_folds`), the bound reads 6.75 to 22.90 AT the fold —
///
/// | shape | linear | cardinal | bspline | catmull |
/// |-------|--------|----------|---------|---------|
/// | lone  |  6.75  |  13.43   |  15.47  |  11.43  |
/// | curl  | 10.39  |  22.90   |   8.57  |  21.92  |
///
/// so clamping at 1.0 would hold a b-spline lone pull to 0.22 cells where it
/// folds at 3.44. That is a tool nobody can sculpt with, and shipping it would
/// repeat the coarse-drag mistake in the other direction.
///
/// 5.0 is the smallest measured fold (6.75) with a 0.75 safety factor, the same
/// discipline the retired per-family table used. It catches every fold in the
/// corpus INCLUDING the curl field that the per-axis metric misses entirely,
/// while leaving a b-spline lone pull ~1.1 cells of travel.
///
/// Being calibrated rather than proven, it is a strictly better PREDICTOR than
/// the old scalar — it reads the whole Jacobian — but it is not a certificate. A
/// whole-support bound of the same form does not close on real cages: the
/// marshal's band law already puts the shell's blend term at 0.75, so `‖A‖ < 1`
/// holds only on mild cages (written, measured and removed
/// unused). Nothing may license a single-seed inverse on this number.
pub const FFD_FOLD_MARGIN_LIMIT: f64 = 5.0;

/// The largest `‖lambda * J_disp‖` any interior point can see, bounded per cell,
/// with one control's displacement optionally replaced (`moved == usize::MAX`
/// for none). The override is the drag clamp's inner loop: it prices a candidate
/// without rebuilding the payload.
fn ffd_interior_jacobian_bound_with(cage: &FfdCage, moved: usize, moved_d: [f64; 3]) -> f64 {
    let mut lb = [1.0f64; 3];
    let mut ld = [0.0f64; 3];
    for a in 0..3 {
        let (v, d) = ffd_basis_bounds(cage.interp[a]);
        lb[a] = v;
        ld[a] = d;
    }
    let cells = [
        cage.n[0].saturating_sub(1).max(1),
        cage.n[1].saturating_sub(1).max(1),
        cage.n[2].saturating_sub(1).max(1),
    ];
    let mut worst = 0.0f64;
    for ck in 0..cells[2] {
        for cj in 0..cells[1] {
            for ci in 0..cells[0] {
                let mut d_2 = 0.0f64;
                for k in 0..4 {
                    for j in 0..4 {
                        for i in 0..4 {
                            let pu = (ci + i).saturating_sub(1).min(cage.n[0] - 1);
                            let pv = (cj + j).saturating_sub(1).min(cage.n[1] - 1);
                            let pw = (ck + k).saturating_sub(1).min(cage.n[2] - 1);
                            let flat = pu + pv * cage.n[0] + pw * cage.n[0] * cage.n[1];
                            let d = if flat == moved {
                                moved_d
                            } else {
                                cage.disp(pu, pv, pw)
                            };
                            d_2 = d_2.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                        }
                    }
                }
                let mut acc = 0.0f64;
                for a in 0..3 {
                    let mut prod = ld[a];
                    for b in 0..3 {
                        if b != a {
                            prod *= lb[b];
                        }
                    }
                    let cell = cage.len[a] / (cage.n[a].max(2) - 1) as f64;
                    if cell > 0.0 {
                        acc += prod * d_2 / cell;
                    }
                }
                worst = worst.max(acc);
            }
        }
    }
    worst
}

/// The largest fraction `t` of a control-point drag that keeps the cage's
/// [`ffd_cage_fold_margin`] under [`FFD_FOLD_MARGIN_LIMIT`] — the authoring-side
/// clamp.
///
/// `moved` is the flat control index (u-fastest, the marshal's packing) and
/// `d_start` / `d_end` are that control's WORLD displacement at the drag's start
/// and under the cursor. The payload's own lane for `moved` is IGNORED, so the
/// caller may pass the cage marshalled at any point in the drag; every other
/// control is read from the payload as usual.
///
/// Returned in the SEGMENT's parameter, so a caller holding owner-LOCAL offsets
/// can apply it directly: the marshal maps local offsets to world through a
/// fixed 3x3, `t` rides through that linear map unchanged, and the clamp is
/// therefore exact under an arbitrarily sheared or non-uniformly scaled owner —
/// which computing the bound in local space would not be.
///
/// AN ALREADY-FOLDED CAGE IS REPAIRED, NOT FROZEN AND NOT WAVED THROUGH. A saved
/// scene, or a cage pushed over by an interp switch (a B-spline tolerates about
/// four times the pull of a Catmull-Rom), starts outside the feasible set, where
/// a limit-based `t` would be 0 for every drag: the control would be unmovable,
/// which reads as a hang. So the bound relaxes to whatever the cage already is
/// and the clamp becomes MONOTONE — a drag may improve the bound or hold it,
/// never worsen it. Returning `1.0` on an infeasible
/// start instead would make one enum click a permanent bypass of the clamp for
/// every subsequent drag on that cage.
///
/// `None` for a cage that does not decode, a `moved` outside the grid, or
/// non-finite endpoints — the caller must treat that as "do not clamp", never as
/// "clamp to zero".
#[must_use]
pub fn ffd_drag_clamp_t(
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
    moved: usize,
    d_start: [f64; 3],
    d_end: [f64; 3],
) -> Option<f64> {
    let cage = FfdCage::decode(head, payload, count)?;
    if moved >= count || d_start.iter().chain(d_end.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    let at = |t: f64| {
        let d = [
            d_start[0] + t * (d_end[0] - d_start[0]),
            d_start[1] + t * (d_end[1] - d_start[1]),
            d_start[2] + t * (d_end[2] - d_start[2]),
        ];
        ffd_interior_jacobian_bound_with(&cage, moved, d)
    };
    // An already-unsafe cage (an old file, or one pushed over by an interp
    // switch) relaxes to what it already is, so the control stays movable and a
    // drag can only improve or hold the bound — never worsen it. Freezing reads
    // as a hang; letting it through would make one enum click a permanent bypass.
    let limit = FFD_FOLD_MARGIN_LIMIT.max(at(0.0));
    if at(1.0) <= limit {
        return Some(1.0);
    }
    // Bisection is SOUND here, not a guess: the bound is a max over cells of
    // sums of ‖D‖ terms and ‖d(t)‖ is the norm of an affine function, hence
    // convex; a max of convex functions is convex, so `{t : bound(t) <= limit}`
    // is an interval containing the feasible start and this finds its right
    // endpoint. 40 halvings land well inside f32 authoring precision.
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if at(mid) <= limit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// Bernstein-hull bounds for one interpolation family: `(max sum|B_i|, max
/// sum|B'_i|)` over a span.
///
/// Derived FROM [`ffd_basis`] rather than tabulated beside it, so the two cannot
/// drift: each `B_i` is a cubic, so four samples determine it exactly, and the
/// Bernstein convex-hull property then bounds it by its own coefficients — no
/// sampling of the maximum, which would only ever give a LOWER estimate and is
/// exactly the "estimate the bound from the samples it bounds" mistake this
/// function exists to avoid.
fn ffd_basis_bounds(interp: u32) -> (f64, f64) {
    // Cubic through t = 0, 1/3, 2/3, 1 -> monomial coefficients.
    let cubic_coeffs = |y: [f64; 4]| {
        [
            y[0],
            (-11.0 * y[0] + 18.0 * y[1] - 9.0 * y[2] + 2.0 * y[3]) / 2.0,
            (18.0 * y[0] - 45.0 * y[1] + 36.0 * y[2] - 9.0 * y[3]) / 2.0,
            (-9.0 * y[0] + 27.0 * y[1] - 27.0 * y[2] + 9.0 * y[3]) / 2.0,
        ]
    };
    let cubic_hull = |c: [f64; 4]| {
        let b = [
            c[0],
            c[0] + c[1] / 3.0,
            c[0] + 2.0 * c[1] / 3.0 + c[2] / 3.0,
            c[0] + c[1] + c[2] + c[3],
        ];
        b.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    };

    // `max_t SUM_i |B_i(t)|` over a span, by Bernstein hulls on K sub-intervals.
    //
    // One hull over the whole span is not enough: `SUM_i |B_i|` is only a single
    // polynomial where every tap keeps its sign, and the DERIVATIVES change sign
    // inside the span for every family here. Subdividing fixes that — on a short
    // enough piece each tap is single-signed, the signed sum is one polynomial
    // again, and its hull is tight. Each piece's hull is a rigorous bound there,
    // so the max over pieces is a rigorous bound overall, for any K.
    let piecewise_abs_sum = |samples: &dyn Fn(f64) -> [f64; 4], cubic: bool| -> f64 {
        const K: usize = 16;
        let mut worst = 0.0f64;
        for piece in 0..K {
            let u = piece as f64 / K as f64;
            let v = (piece + 1) as f64 / K as f64;
            let h = v - u;
            // Per-tap Bernstein coefficients on [u, v].
            let mut coeffs = [[0.0f64; 4]; 4];
            for (idx, s) in [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0].iter().enumerate() {
                if cubic {
                    let y = samples(u + h * s);
                    for i in 0..4 {
                        coeffs[i][idx] = y[i];
                    }
                } else if idx < 3 {
                    let y = samples(u + h * (idx as f64 * 0.5));
                    for i in 0..4 {
                        coeffs[i][idx] = y[i];
                    }
                }
            }
            let mut acc = [0.0f64; 4];
            let mut fallback = 0.0f64;
            for i in 0..4 {
                let b = if cubic {
                    let c = cubic_coeffs([coeffs[i][0], coeffs[i][1], coeffs[i][2], coeffs[i][3]]);
                    [
                        c[0],
                        c[0] + c[1] / 3.0,
                        c[0] + 2.0 * c[1] / 3.0 + c[2] / 3.0,
                        c[0] + c[1] + c[2] + c[3],
                    ]
                } else {
                    // Quadratic from three samples on the piece.
                    let (y0, y1, y2) = (coeffs[i][0], coeffs[i][1], coeffs[i][2]);
                    [y0, 2.0 * y1 - 0.5 * (y0 + y2), y2, y2]
                };
                let n = if cubic { 4 } else { 3 };
                let pos = b[..n].iter().all(|v| *v >= 0.0);
                let neg = b[..n].iter().all(|v| *v <= 0.0);
                if pos || neg {
                    let s = if pos { 1.0 } else { -1.0 };
                    for k in 0..n {
                        acc[k] += s * b[k];
                    }
                } else {
                    fallback += b[..n].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                }
            }
            let n = if cubic { 4 } else { 3 };
            let hull = acc[..n].iter().fold(0.0f64, |m, v| m.max(v.abs())) + fallback;
            worst = worst.max(hull);
        }
        worst
    };
    let _ = cubic_hull;
    let vals = |t: f64| ffd_basis(interp, t).0;
    let ders = |t: f64| ffd_basis(interp, t).1;
    (
        piecewise_abs_sum(&vals, true),
        piecewise_abs_sum(&ders, false),
    )
}

/// Sampled cost ceiling for [`ffd_cage_injectivity`]. A 8^3 cage at a fine
/// per-cell rate is ~10^6 points; this keeps an interactive caller bounded by
/// coarsening the rate instead of refusing to answer.
pub(super) const FFD_INJECTIVITY_BUDGET: usize = 120_000;

/// Sample `det J` of the cage's forward map over the cage box PLUS its falloff
/// band, and report the worst value found. `None` for a cage that does not
/// decode, or whose frame is singular.
///
/// The band is included deliberately: inside the cage `lambda == 1` and
/// `grad lambda == 0`, so `J = I + J_disp`; in the band the blend contributes
/// an extra `disp (x) grad-lambda` term that can drive the determinant down on
/// its own. Sampling only the box would miss folds that live in the shell.
///
/// This is a SAMPLED bound, not a proof: a fold narrower than the sample
/// spacing can hide between points. `per_cell` sets the rate (samples per cage
/// cell per axis); 4 is a reasonable interactive default and catches the
/// single-control-pulled-far case that motivated this. Callers that need
/// certainty should treat a small positive `min_det` as suspect, not safe.
#[must_use]
pub fn ffd_cage_injectivity(
    head: &PrimitiveMirror,
    payload: &[PrimitiveMirror],
    count: usize,
    per_cell: usize,
) -> Option<FfdInjectivity> {
    let cage = FfdCage::decode(head, payload, count)?;
    // Cage coords -> world. `rows` is the world->cage frame; invert it here
    // rather than assuming an orthogonal frame, because a non-uniformly scaled
    // owner shears it. Scaled epsilon: `mat3_inverse`'s absolute 1e-4 guard is
    // tuned for Jacobians near identity and would reject a large cage, whose
    // frame determinant is 1/(sx*sy*sz).
    let r = cage.rows;
    let det_r = mat3_det(&r);
    let scale = r
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    if !det_r.is_finite() || det_r.abs() <= 1e-12 * (scale * scale * scale).max(1e-12) {
        return None;
    }
    let inv_det = 1.0 / det_r;
    let mut to_world = [[0.0f64; 3]; 3];
    for c in 0..3 {
        let a = (c + 1) % 3;
        let b = (c + 2) % 3;
        for rr in 0..3 {
            let s = (rr + 1) % 3;
            let t = (rr + 2) % 3;
            // adjugate transpose -> inverse
            to_world[rr][c] = (r[a][s] * r[b][t] - r[a][t] * r[b][s]) * inv_det;
        }
    }

    // Sample the box plus the band, in cage units. `len[a]` is the world size
    // of one cage unit on that axis, so the band converts straight over.
    let mut half = [0.5f64; 3];
    for a in 0..3 {
        if cage.band > 0.0 && cage.len[a] > 0.0 {
            half[a] += cage.band / cage.len[a];
        }
    }
    let mut steps = [1usize; 3];
    for a in 0..3 {
        let cells = cage.n[a].saturating_sub(1).max(1);
        let over_cage = (per_cell.max(1) * cells) as f64;
        steps[a] = ((over_cage * (2.0 * half[a])).ceil() as usize).clamp(2, 512);
    }
    // Coarsen uniformly rather than refuse, so an 8^3 cage still answers.
    while steps[0].saturating_mul(steps[1]).saturating_mul(steps[2]) > FFD_INJECTIVITY_BUDGET {
        let a = (0..3).max_by_key(|&i| steps[i]).unwrap_or(0);
        if steps[a] <= 2 {
            break;
        }
        steps[a] = (steps[a] / 2).max(2);
    }

    let mut min_det = f64::INFINITY;
    let mut min_at = [0.0f64; 3];
    let mut samples = 0usize;
    for iz in 0..steps[2] {
        for iy in 0..steps[1] {
            for ix in 0..steps[0] {
                let idx = [ix, iy, iz];
                let mut c = [0.0f64; 3];
                for a in 0..3 {
                    let t = idx[a] as f64 / (steps[a] - 1) as f64;
                    c[a] = -half[a] + 2.0 * half[a] * t;
                }
                let mut x = cage.origin;
                for a in 0..3 {
                    for rr in 0..3 {
                        x[rr] += to_world[rr][a] * c[a];
                    }
                }
                let (_, jac) = cage.forward(x);
                let d = mat3_det(&jac);
                samples += 1;
                if d < min_det {
                    min_det = d;
                    min_at = x;
                }
            }
        }
    }
    if samples == 0 || !min_det.is_finite() {
        return None;
    }
    Some(FfdInjectivity {
        min_det,
        min_at,
        samples,
    })
}
