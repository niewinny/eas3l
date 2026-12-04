//! `OP_ARRAY` — domain repetition: the fold to the nearest copy and the
//! list of other copies the next `OP_EVAL_PRIM` may have to evaluate.
//!
//! f64 byte-mirror of `mirror.wgsl::applyArrayFold` / `applyArrayFoldReach`
//! (two functions there so the kernel's per-cell path carries none of the
//! reach path's work; one here, they are its `known` arms) and of the
//! neighbour merge in `vm.wgsl`'s `OP_EVAL_PRIM`; `renderer/tests/vm_parity.rs` pins
//! the correspondence, so an edit here lands in both.
//!
//! A copy of the content sits at every cell: `origin + j·offset` on a LINE
//! array, the ring point at angle `j·2π/count` on a CIRCLE array. The fold
//! maps the query point into the SOURCE copy's frame once per cell, so
//! "evaluate copy `j` at `p`" is "evaluate the prim at `pts[j]`".
//!
//! Which copies matter at `p` depends on how far the content reaches from
//! its cell. Two modes:
//!
//! * **In its cell** (no reach on the instruction — the default): the
//!   content of a copy stays inside its own cell, the slab half a spacing
//!   either side of it on a line, the wedge half a sector either side on a
//!   circle. Then the copy of any content point nearest to `p` is the one
//!   in `p`'s cell or in the neighbour `p` leans to, so those two are the
//!   whole hard union, everywhere. A blend adds `±w` cells, `w` grown from
//!   the blend over the cell spacing. All of them are evaluated: this is the
//!   cheap path, and the one every array took before copies were allowed to
//!   leave their cells.
//! * **Reach known** ([`ArrayReach::known`], stamped on the instruction by
//!   `eas3l_compile::array_reach` when the content does NOT stay in its cell —
//!   copies that overlap, lean across the array direction or reach over a
//!   circle's pivot): the content lies inside a ball about the slot origin
//!   and inside a slab across each of the slot's own directions, and its
//!   field is at least `fidelity` times the distance to either. That makes
//!   [`copy_lower_bound`] a lower bound on a copy's value before it is
//!   evaluated. The fold lists the six nearest other copies with their
//!   bounds, nearest first, and the merge evaluates only those whose bound
//!   is under `min + blend` — the ones that can change a union or its
//!   blend. The result is the field of every listed copy, whichever were
//!   skipped.
//!
//! A tape the builder could not measure (hand-built, or with a point fold
//! between the array and its prim) carries no reach and takes the first
//! path, as it always did.
//!
//! **Arrays stack.** A shape with two Array modifiers compiles to
//! `PUSH, OP_ARRAY (outer), PUSH, OP_ARRAY (inner), OP_EVAL_PRIM`, the last
//! modifier first. Every copy the outer array lists carries a whole copy of
//! the inner one. So an `OP_ARRAY` that finds an outer array's copies listed
//! with its prim next is deferred to that prim ([`stacks_here`]): it folds
//! only the centre, the outer copies stay listed, and the merge folds each
//! of them through it too ([`array_merge`] with a [`StackedArray`]) — the
//! inner array's window around every listed outer copy, merged inside each
//! with the inner array's blend and across them with the outer one's, as
//! the modifiers apply them. An inner array that took the list over instead
//! dropped the outer array's copies: cut off where they left their cell,
//! and never blended. Anything else between the two arrays and the inner one
//! still takes the list over.

use super::*;

/// Bound that never lets the merge skip a copy (no reach on the instruction).
pub(in crate::evaluator) const ARRAY_LB_ALWAYS: f64 = -1.0e30;

/// How far an array's content reaches from the slot origin — the four
/// lanes `eas3l_compile::array_reach` stamps on the `OP_ARRAY` instruction.
#[derive(Clone, Copy)]
pub(in crate::evaluator) struct ArrayReach {
    /// Radius of the ball about the slot origin that holds the content
    /// (`aux1`; 0 = no reach: the content stays in its cell).
    pub ball: f64,
    /// Half width of the slab that holds it across each slot direction —
    /// the offset direction of a LINE array; `u` (radial) and `v`
    /// (tangential) of a CIRCLE array (`profile`, `smooth`; 0 = no slab).
    pub slab: [f64; 2],
    /// Field value per unit of distance outside those bounds (`aux2`).
    pub fidelity: f64,
}

impl ArrayReach {
    pub(in crate::evaluator) fn of(ins: &Instruction) -> Self {
        Self {
            ball: ins.aux1,
            slab: [ins.profile, ins.smooth],
            fidelity: ins.aux2,
        }
    }

    #[inline]
    pub(in crate::evaluator) fn known(&self) -> bool {
        self.ball > 0.0 && self.fidelity > 0.0
    }
}

/// One array fold: the nearest copy's point plus the other candidates.
pub(in crate::evaluator) struct ArrayFold {
    /// The query point in the nearest copy's frame.
    pub folded: [f64; 3],
    pub count: usize,
    /// The query point in each listed copy's frame, nearest copy first.
    pub pts: [[f64; 3]; MAX_ARRAY_NEIGHBORS],
    /// Lower bound on each listed copy's value ([`ARRAY_LB_ALWAYS`] without
    /// a reach).
    pub lb: [f64; MAX_ARRAY_NEIGHBORS],
}

/// A copy's value at `q` (the query point in the source copy's frame) is
/// never below this: `fidelity` times the distance to the ball and to each
/// slab outside them; inside all of them, no field is deeper than the
/// shortest way out. `dirs` are the slot's slab directions (unit, or zero
/// for none).
#[inline]
fn copy_lower_bound(
    q: &[f64; 3],
    origin: &[f64; 3],
    dirs: &[[f64; 3]; 2],
    reach: &ArrayReach,
) -> f64 {
    let rel = [q[0] - origin[0], q[1] - origin[1], q[2] - origin[2]];
    let mut d = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt() - reach.ball;
    for (dir, &half) in dirs.iter().zip(&reach.slab) {
        if half > 0.0 {
            d = d.max((rel[0] * dir[0] + rel[1] * dir[1] + rel[2] * dir[2]).abs() - half);
        }
    }
    if d > 0.0 {
        d * reach.fidelity
    } else {
        d
    }
}

/// Blend window half-width for content that stays in its cell: the blend
/// over the cell spacing, plus half a cell for a copy that fills its own
/// cell, capped at ±3 (all of it when the cells have no width).
#[inline]
fn cell_window(smooth_k: f64, spacing: f64) -> usize {
    if spacing > 1e-9 {
        ((smooth_k / spacing + 0.5).ceil() as i64).clamp(1, 3) as usize
    } else {
        3
    }
}

pub(in crate::evaluator) fn array_fold(
    ae: &PrimitiveMirror,
    smooth_k: f64,
    reach: &ArrayReach,
    p: [f64; 3],
) -> ArrayFold {
    let mut out = ArrayFold {
        folded: p,
        count: 0,
        pts: [[0.0; 3]; MAX_ARRAY_NEIGHBORS],
        lb: [ARRAY_LB_ALWAYS; MAX_ARRAY_NEIGHBORS],
    };
    let origin = &ae.origin;
    let count = ae.flags as i32;
    let known = reach.known();
    let smooth = smooth_k > eas3l_schema::booleans::HARD_BLEND_FLOOR_F64;

    if ae.flip_flags == 1 && count > 1 {
        // CIRCLE array: fold to the nearest sector in the rotation plane.
        let rot_axis = &ae.axes[0]; // rotation axis (local Z)
        let u = &ae.axes[1]; // zero-angle direction (local X)
        let v = &ae.axes[2]; // bitangent (local Y)
        let radius = ae.blend_radius;
        let dirs = [*u, *v];

        let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
        let h = rel[0] * rot_axis[0] + rel[1] * rot_axis[1] + rel[2] * rot_axis[2];
        let pu = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2];
        let pv = rel[0] * v[0] + rel[1] * v[1] + rel[2] * v[2];

        let two_pi = std::f64::consts::TAU;
        let mut angle = pv.atan2(pu);
        if angle < 0.0 {
            angle += two_pi;
        }
        let sa = two_pi / count as f64;
        let mut idx = (angle / sa + 0.5).floor();
        idx = ((idx % count as f64) + count as f64) % count as f64;

        // The point in the frame of the sector whose angle has this
        // cosine / sine: rotate back, then step in by the ring radius.
        let fold_sector = |cos_a: f64, sin_a: f64| -> [f64; 3] {
            let new_u = pu * cos_a + pv * sin_a - radius;
            let new_v = -pu * sin_a + pv * cos_a;
            [
                origin[0] + new_u * u[0] + new_v * v[0] + h * rot_axis[0],
                origin[1] + new_u * u[1] + new_v * v[1] + h * rot_axis[1],
                origin[2] + new_u * u[2] + new_v * v[2] + h * rot_axis[2],
            ]
        };

        let (sin_near, cos_near) = (idx * sa).sin_cos();
        out.folded = fold_sector(cos_near, sin_near);

        // The side the point leans to comes first, so the list runs from
        // the nearest sector outwards.
        let frac = angle / sa - (angle / sa).floor();
        let lean = if frac < 0.5 { 1.0 } else { -1.0 };
        // A known reach lists up to the cap. In its cell: the closer
        // neighbour, or ±w sectors for a blend, w from the blend over the
        // chord between neighbouring copies.
        let others = (count - 1) as usize;
        let take = if known {
            others.min(MAX_ARRAY_NEIGHBORS)
        } else if smooth {
            let chord = 2.0 * radius.abs() * (std::f64::consts::PI / count as f64).sin();
            (2 * cell_window(smooth_k, chord))
                .min(others)
                .min(MAX_ARRAY_NEIGHBORS)
        } else {
            1
        };

        // Sector angles by the angle-sum rule from one sine / cosine of the
        // sector step: [0] runs with the lean, [1] against it. The first
        // `count − 1` entries of +1, −1, +2, −2, … are distinct sectors
        // (a clash needs two steps that add up to `count`).
        let (sin_step, cos_step) = sa.sin_cos();
        let mut run = [[cos_near, sin_near]; 2];
        for s in 0..take {
            let side = s % 2;
            let dir = if side == 0 { lean } else { -lean };
            let [c, sn] = run[side];
            let next = [
                c * cos_step - sn * (dir * sin_step),
                sn * cos_step + c * (dir * sin_step),
            ];
            run[side] = next;
            let pt = fold_sector(next[0], next[1]);
            if known {
                out.lb[out.count] = copy_lower_bound(&pt, origin, &dirs, reach);
            }
            out.pts[out.count] = pt;
            out.count += 1;
        }
    } else {
        // LINE array
        let offset = &ae.axes[0];
        let len2 = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
        let is_mirrored = ae.flip_flags == 2;
        if len2 > 1e-8 && count > 1 {
            let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
            let t = (rel[0] * offset[0] + rel[1] * offset[1] + rel[2] * offset[2]) / len2;
            let last = (count - 1) as f64;
            let nearest = (t + 0.5).floor().max(0.0).min(last);
            let spacing = len2.sqrt();
            // One slab only: across the offset direction.
            let dirs = [
                [
                    offset[0] / spacing,
                    offset[1] / spacing,
                    offset[2] / spacing,
                ],
                [0.0; 3],
            ];
            let reach = &ArrayReach {
                slab: [reach.slab[0], 0.0],
                ..*reach
            };

            // Fold to cell `n_idx`, mirroring odd cells if needed. Mirrored
            // repetition flips odd cells along the offset direction so the
            // SDF is continuous at cell boundaries; t_local is clamped to
            // [-0.5, 0.5] so boundary cells don't create phantom geometry
            // outside the array range.
            let fold_cell = |n_idx: f64| -> [f64; 3] {
                let mut np = [
                    p[0] - n_idx * offset[0],
                    p[1] - n_idx * offset[1],
                    p[2] - n_idx * offset[2],
                ];
                if is_mirrored && (n_idx as i64) % 2 != 0 {
                    let nt = (t - n_idx).clamp(-0.5, 0.5);
                    np[0] -= 2.0 * nt * offset[0];
                    np[1] -= 2.0 * nt * offset[1];
                    np[2] -= 2.0 * nt * offset[2];
                }
                np
            };

            out.folded = fold_cell(nearest);

            // The side the point leans to comes first: +1, −1, +2, −2, …
            // from the nearest cell is then nearest-first, and cells past
            // either end are stepped over.
            let frac = (t + 0.5) - (t + 0.5).floor();
            let lean = if frac < 0.5 { -1.0 } else { 1.0 };
            // (cells to list, steps to try). A known reach lists up to the
            // cap, and at an array end all of them lie on one side. In its
            // cell: the closer neighbour, or ±w cells for a blend —
            // crucially a SYMMETRIC set across cell boundaries near the
            // array ends.
            let (take, tries) = if known {
                (MAX_ARRAY_NEIGHBORS, 2 * MAX_ARRAY_NEIGHBORS)
            } else if smooth {
                (MAX_ARRAY_NEIGHBORS, 2 * cell_window(smooth_k, spacing))
            } else {
                (1, 1)
            };
            for s in 0..tries {
                if out.count == take {
                    break;
                }
                let joff = (s / 2 + 1) as f64;
                let n_idx = if s % 2 == 0 {
                    nearest + lean * joff
                } else {
                    nearest - lean * joff
                };
                if n_idx < 0.0 || n_idx > last {
                    continue;
                }
                let pt = fold_cell(n_idx);
                if known {
                    out.lb[out.count] = copy_lower_bound(&pt, origin, &dirs, reach);
                }
                out.pts[out.count] = pt;
                out.count += 1;
            }
        }
    }
    out
}

/// The array state the VM carries from `OP_ARRAY` to the next
/// `OP_EVAL_PRIM` (and through any point fold in between).
pub(in crate::evaluator) struct ArrayNeighbors {
    pub count: usize,
    pub pts: [[f64; 3]; MAX_ARRAY_NEIGHBORS],
    pub lb: [f64; MAX_ARRAY_NEIGHBORS],
    /// The array carries its content's reach: the merge may read `lb`
    /// (`arrayReach` in the kernel).
    pub reach: bool,
    /// Blend radius between the copies (0 = hard union).
    pub smooth: f64,
    /// The tape index of an `OP_ARRAY` deferred to the next prim
    /// ([`stacks_here`]; `arrayInner` in the kernel). The list then stays the
    /// outer array's.
    pub inner: Option<usize>,
}

impl ArrayNeighbors {
    pub(in crate::evaluator) fn none() -> Self {
        Self {
            count: 0,
            pts: [[0.0; 3]; MAX_ARRAY_NEIGHBORS],
            lb: [ARRAY_LB_ALWAYS; MAX_ARRAY_NEIGHBORS],
            reach: false,
            smooth: 0.0,
            inner: None,
        }
    }
}

/// Whether the `OP_ARRAY` at `tape[at]` is deferred to its prim: an outer
/// array's copies are listed, its own point push came just before it (so
/// the level below keeps the point it receives) and the prim comes next.
/// Byte-mirror of the WGSL `[array-stack]` OP_ARRAY arm.
pub(in crate::evaluator) fn stacks_here(
    arr: &ArrayNeighbors,
    tape: &[Instruction],
    at: usize,
    pt_top: usize,
) -> bool {
    arr.count > 0
        && pt_top > 0
        && at > 0
        && tape.get(at + 1).is_some_and(|next| next.op == OP_EVAL_PRIM)
        && tape[at - 1].op == OP_PUSH_POINT
}

/// An array deferred to its prim ([`stacks_here`]): its slot, blend and
/// reach, and the point it received (the level below the prim's).
pub(in crate::evaluator) struct StackedArray<'a> {
    pub mirror: &'a PrimitiveMirror,
    pub smooth: f64,
    pub reach: ArrayReach,
    pub centre: [f64; 3],
}

/// Merge the nearest copy's value `d` with the listed copies of an array
/// fold, evaluating the ones that can matter.
///
/// A copy whose lower bound already clears `min + k` is left alone: its
/// value is at least that, and nothing at or past `min + k` changes a union
/// or its blend (`op_smooth_union_n` gives such a value zero weight). The
/// running minimum only falls, so a copy that could be skipped once stays
/// skippable — the result is the merge of every listed copy. Without a
/// reach no bound clears anything and all of them are evaluated.
///
/// With `stack`, the list is the outer array's and `stack` the array
/// deferred to this prim. The copies come in groups: group 0 is the
/// deferred array's window around the centre, group g its fold of the g-th
/// listed outer copy — the copy it lands on first, then its window, each
/// bounded by the outer copy's bound where that is stronger. Each group
/// merges with the inner blend, then the groups with the outer one. A copy
/// is left alone past `min + k_out + 1.5·k_in`: its group's own merge
/// ignores it once it clears that group's minimum by `k_in`, and a group
/// whose minimum is further than `k_out + k_in` above the overall one
/// merges to at least `k_out` above it (an N-way blend drops under its
/// minimum by less than `k_in / 2`), which the outer merge ignores — with
/// that copy or without it. Without `stack` the one group is the listed
/// copies: the single-array merge, value for value.
#[inline]
pub(in crate::evaluator) fn array_merge(
    d: f64,
    fold: &ArrayNeighbors,
    stack: Option<&StackedArray<'_>>,
    mut eval: impl FnMut([f64; 3]) -> f64,
) -> f64 {
    let k_raw = stack.map_or(fold.smooth, |s| s.smooth);
    let k_in = if k_raw > eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        k_raw
    } else {
        0.0
    };
    let k_out = if stack.is_some() && fold.smooth > eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        fold.smooth
    } else {
        0.0
    };
    let clear = if stack.is_some() {
        k_out + 1.5 * k_in
    } else {
        k_in
    };
    let blended = k_in > 0.0 || k_out > 0.0;
    let groups_n = if stack.is_some() { fold.count + 1 } else { 1 };
    let mut merged = [0.0f64; MAX_ARRAY_NEIGHBORS + 1];
    let mut groups = 0usize;
    let mut m = d;
    for g in 0..groups_n {
        // The group's copies: its own (a stacked outer copy's) first, then
        // the window, each with its bound.
        let mut copies = [([0.0f64; 3], ARRAY_LB_ALWAYS); MAX_ARRAY_NEIGHBORS + 1];
        let mut n_copies = 0usize;
        if let Some(s) = stack {
            let (q, bound) = if g == 0 {
                (s.centre, ARRAY_LB_ALWAYS)
            } else {
                let o = g - 1;
                let lb = if fold.reach {
                    fold.lb[o]
                } else {
                    ARRAY_LB_ALWAYS
                };
                (fold.pts[o], lb)
            };
            let f = array_fold(s.mirror, s.smooth, &s.reach, q);
            if g > 0 {
                copies[0] = (f.folded, bound);
                n_copies = 1;
            }
            for i in 0..f.count {
                copies[n_copies] = (f.pts[i], bound.max(f.lb[i]));
                n_copies += 1;
            }
        } else {
            for i in 0..fold.count {
                let lb = if fold.reach {
                    fold.lb[i]
                } else {
                    ARRAY_LB_ALWAYS
                };
                copies[i] = (fold.pts[i], lb);
            }
            n_copies = fold.count;
        }
        let mut cands = [0.0f64; MAX_ARRAY_NEIGHBORS + 1];
        let mut n = 0usize;
        if g == 0 {
            cands[0] = d;
            n = 1;
        }
        for &(pt, lb) in &copies[..n_copies] {
            if lb >= m + clear {
                continue;
            }
            let dn = eval(pt);
            m = m.min(dn);
            cands[n] = dn;
            n += 1;
        }
        if blended && n > 0 {
            merged[groups] = op_smooth_union_n(&cands[..n], k_in);
            groups += 1;
        }
    }
    if blended {
        op_smooth_union_n(&merged[..groups], k_out)
    } else {
        m
    }
}
