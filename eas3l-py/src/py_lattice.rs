//! FFD cage authoring guards exposed to Python.
//!
//! The addon can author a cage that FOLDS — once `det J` reaches zero the
//! forward map stops being injective, `W^-1` becomes multi-valued, and an SDF
//! written as `f(W^-1(x))` has no definition there. That is a property of the
//! cage, not of the sampler, so the only place it can be prevented is the
//! authoring side. These three bindings are that side's view of the same math
//! the kernels use.
//!
//! ALL THREE TAKE THE MARSHALLED CAGE, not the RNA. `entries` is
//! `[head] + payload` exactly as `engine/chain_build.py::_extract_lattice_cage`
//! builds it, converted by [`extract_instruction_mirrors`] — the same converter
//! the evaluator path already uses. Deriving the cage frame a second time here
//! would put a copy of the marshal's inverse-row/size math on the guard path,
//! where it could drift from the one the renderer actually sees; going through
//! the marshal means the guard judges the exact bytes that will be rendered.

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::py_types::extract_instruction_mirrors;
use eas3l_sdf::evaluator::{ffd_cage_fold_margin, ffd_cage_injectivity, ffd_drag_clamp_t};

/// Convert `[head] + payload` and check it is non-empty. Kept as one Vec — the
/// callers borrow `split_first` from it rather than copying the head out, so
/// the payload slice is never reallocated.
fn cage_mirrors(
    entries: &Bound<'_, PyList>,
) -> PyResult<Vec<eas3l_sdf::evaluator::PrimitiveMirror>> {
    let mirrors = extract_instruction_mirrors(entries)?;
    if mirrors.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "lattice cage entries must start with the head entry",
        ));
    }
    Ok(mirrors)
}

/// Certified bound on the cage's interior Jacobian, as a fraction of 1:
/// `< 1.0` PROVES the interior cannot fold.
///
/// This is the guard. A worst-neighbour difference is not: a curl-like field
/// slips straight past it (measured: 0.434 of the limit on a cage with
/// `min_det = -0.29`).
#[pyfunction]
pub fn lattice_fold_margin(entries: &Bound<'_, PyList>, count: usize) -> PyResult<Option<f64>> {
    let m = cage_mirrors(entries)?;
    let (head, payload) = m.split_first().expect("checked non-empty");
    Ok(ffd_cage_fold_margin(head, payload, count))
}

/// The largest fraction of a control drag that keeps the cage inside its fold
/// limit — `1.0` when the whole drag is safe.
///
/// `moved` is the flat control index (u-fastest, the marshal's packing);
/// `d_start` and `d_end` are that control's WORLD displacement at the drag's
/// start and under the cursor. The entry lane for `moved` is ignored, so the
/// caller may pass the cage marshalled at any point during the drag — including
/// after writing the candidate value, which is what lets an at-rest cage (which
/// marshals to nothing) be guarded from its very first tick.
///
/// The result is a fraction of the SEGMENT, so a caller holding owner-local
/// offsets can apply it directly: `t` rides unchanged through the marshal's
/// local->world 3x3, which makes the clamp exact under a sheared or
/// non-uniformly scaled owner.
#[pyfunction]
pub fn lattice_drag_clamp(
    entries: &Bound<'_, PyList>,
    count: usize,
    moved: usize,
    d_start: [f64; 3],
    d_end: [f64; 3],
) -> PyResult<Option<f64>> {
    let m = cage_mirrors(entries)?;
    let (head, payload) = m.split_first().expect("checked non-empty");
    Ok(ffd_drag_clamp_t(
        head, payload, count, moved, d_start, d_end,
    ))
}

/// Sample `det J` over the cage box plus its falloff band and report the worst
/// value found, as `(min_det, (x, y, z), samples)`.
///
/// The ground truth the fold margin was calibrated against, and far more
/// expensive — for a settle or an explicit check, never a drag tick. `min_det`
/// at or below zero means the map turns space inside out somewhere in its
/// support. A SAMPLED bound, not a proof: a fold narrower than the sample
/// spacing can hide between points, so a small positive `min_det` is suspect
/// rather than safe.
#[pyfunction]
#[pyo3(signature = (entries, count, per_cell = 4))]
pub fn lattice_cage_probe(
    entries: &Bound<'_, PyList>,
    count: usize,
    per_cell: usize,
) -> PyResult<Option<(f64, (f64, f64, f64), usize)>> {
    let m = cage_mirrors(entries)?;
    let (head, payload) = m.split_first().expect("checked non-empty");
    Ok(
        ffd_cage_injectivity(head, payload, count, per_cell).map(|v| {
            (
                v.min_det,
                (v.min_at[0], v.min_at[1], v.min_at[2]),
                v.samples,
            )
        }),
    )
}
