//! Domain-warp and sweep operators — the f64 CPU half of the domain ops the
//! register VM dispatches (`OP_ARRAY` / `OP_TWIST` / `OP_BEND` /
//! `OP_REVOLVE` / `OP_ELONGATE` / `OP_LOFT` / `OP_SWEEP_CAP` and the curve
//! sweep).
//!
//! Extracted verbatim from `evaluator/mod.rs`. The block was self-contained: its only
//! dependencies outside itself are `PrimitiveMirror`, `apply_boolean_with_profile`
//! and `eas3l_schema::booleans::*`, and its only outside consumer is `run_vm`. The
//! tests that exercise it moved with it.
//!
//! These bodies are f64 BYTE-MIRRORS of the GPU implementations in
//! `texture_helpers/` / `booleans/` — `renderer/tests/vm_parity.rs` pins
//! the correspondence, so edits here must land in both. The move itself changed
//! no line of math.
//!
//! Split on its seams: `array` (the array fold and its neighbour merge, added with
//! the reach-aware candidate list), `warps` (twist / bend / revolve /
//! elongate), `sweep` (loft and
//! the curve sweep), `cage` (the FFD cage and the warp entry points) and
//! `fold_guard` (the fold margin and drag clamp). This file is the
//! facade: the evaluator's `use domain_ops::*` and the crate-public FFD
//! surface resolve here, unchanged.

use super::*;

mod array;
mod cage;
mod fold_guard;
mod sweep;
mod warps;

pub(in crate::evaluator) use array::{
    array_fold, array_merge, stacks_here, ArrayNeighbors, ArrayReach, StackedArray,
};
pub(in crate::evaluator) use cage::op_ffd_warp;
pub use fold_guard::{
    ffd_cage_fold_margin, ffd_cage_injectivity, ffd_drag_clamp_t, FfdInjectivity,
    FFD_FOLD_MARGIN_LIMIT,
};
pub(in crate::evaluator) use sweep::{op_curve_sweep, op_loft_collapse, sweep_cap_bevel};
pub(in crate::evaluator) use warps::{
    deform_w, op_bend, op_elongate, op_revolve, op_taper, op_twist, taper_w,
};

#[cfg(test)]
mod tests;
