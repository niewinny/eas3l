//! `eas3l_native.sketch`: the sketch kernel's typed Python classes.
//!
//! Kinds, modes and statuses are plain strings that Rust validates; the
//! tuples here give their names in declaration order (menus iterate them).
use eas3l_kernel::sketch::{
    interaction::{DrawingKind, DrawingMethod, SnapKind, POLYGON_SIDES},
    solver::SolveStatus,
};
use eas3l_model::sketch::{ConstraintKind, ConstraintMode, ConstraintProvenance, OperationKind};
use eas3l_sdf::field2::DistanceGuarantee;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyTuple};
use serde::Serialize;

/// The serde names of `values`, in order.
fn names<T: Serialize>(values: &[T]) -> Vec<String> {
    values
        .iter()
        .map(|value| match serde_json::to_value(value) {
            Ok(serde_json::Value::String(name)) => name,
            other => unreachable!("a unit variant serializes to its name, not {other:?}"),
        })
        .collect()
}

/// Every variant of `$kind` in declaration order. The match is exhaustive, so
/// a new variant fails to compile until it is listed.
macro_rules! all_of {
    ($kind:ident: $($variant:ident),+ $(,)?) => {{
        fn _listed(value: $kind) {
            match value {
                $($kind::$variant => {})+
            }
        }
        [$($kind::$variant),+]
    }};
}

pub(crate) fn constraint_kinds() -> Vec<String> {
    names(&all_of!(ConstraintKind:
        FixedPoint, Coincident, Horizontal, Vertical, PointOnLine, PointOnSegment,
        PointOnCircle, PointOnArc, Parallel, Perpendicular, Collinear, Distance, Length,
        HorizontalDistance, VerticalDistance, SignedOffset, Angle, Radius, Diameter,
        EqualLength, EqualRadius, Midpoint, Concentric, Tangent,
    ))
}

pub(crate) fn solve_statuses() -> Vec<String> {
    names(&all_of!(SolveStatus:
        Underconstrained, FullyConstrained, Redundant, Inconsistent, NoConvergence,
        InvalidGeometry, BranchViolation, BlockedByConstraints, CapacityExceeded,
    ))
}

fn register_kinds(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let tuple = |values: Vec<String>| PyTuple::new(py, values);
    let operations = all_of!(OperationKind:
        Circle, Path, Pick, Left, Right, Union, Intersection, Difference,
        SmoothUnion, SmoothIntersection, SmoothDifference,
    );
    module.add("CONSTRAINT_KINDS", tuple(constraint_kinds())?)?;
    module.add(
        "CONSTRAINT_MODES",
        tuple(names(&all_of!(ConstraintMode: Driving, Reference)))?,
    )?;
    module.add(
        "CONSTRAINT_PROVENANCES",
        tuple(names(
            &all_of!(ConstraintProvenance: Explicit, Inferred, Intrinsic),
        ))?,
    )?;
    module.add("OPERATION_KINDS", tuple(names(&operations))?)?;
    let leaf: Vec<_> = operations.iter().copied().filter(|k| k.is_leaf()).collect();
    let smooth: Vec<_> = operations
        .iter()
        .copied()
        .filter(|k| k.is_smooth())
        .collect();
    module.add("LEAF_OPERATION_KINDS", PyFrozenSet::new(py, names(&leaf))?)?;
    module.add(
        "SMOOTH_OPERATION_KINDS",
        PyFrozenSet::new(py, names(&smooth))?,
    )?;
    module.add(
        "SNAP_KINDS",
        tuple(names(&all_of!(SnapKind:
            Point, Center, Midpoint, Segment, Support, Arc, Circle, Extension,
            Intersection, Grid, Tangent, Guide, Perpendicular,
        )))?,
    )?;
    let drawings = all_of!(DrawingKind: Line, Rectangle, Circle, Arc, Polygon);
    module.add("DRAWING_KINDS", tuple(names(&drawings))?)?;
    // Each kind's methods, the one a session takes by default first.
    let methods = PyDict::new(py);
    for (kind, name) in drawings.iter().zip(names(&drawings)) {
        methods.set_item(name, tuple(names(DrawingMethod::of(*kind)))?)?;
    }
    module.add("DRAWING_METHODS", methods)?;
    // The fewest and the most sides a polygon has, both included.
    module.add(
        "POLYGON_SIDES",
        PyTuple::new(py, [*POLYGON_SIDES.start(), *POLYGON_SIDES.end()])?,
    )?;
    module.add("SOLVE_STATUSES", tuple(solve_statuses())?)?;
    module.add(
        "DISTANCE_GUARANTEES",
        tuple(names(&all_of!(DistanceGuarantee:
            ExactDistance, DistanceBound, ImplicitOnly,
        )))?,
    )?;
    Ok(())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let module = PyModule::new(py, "eas3l_native.sketch")?;
    register_kinds(&module)?;
    crate::py_sketch_errors::register(&module)?;
    crate::py_sketch_geometry::register(&module)?;
    crate::py_sketch_records::register(&module)?;
    crate::py_sketch_document::register(&module)?;
    crate::py_sketch_solver::register(&module)?;
    crate::py_sketch_compiled::register(&module)?;
    crate::py_sketch_interaction::register(&module)?;
    crate::py_sketch_session::register(&module)?;
    parent.add("sketch", &module)?;
    // `import eas3l_native.sketch` and `from eas3l_native.sketch import X` find
    // an extension's submodule only under its dotted name.
    py.import("sys")?
        .getattr("modules")?
        .set_item("eas3l_native.sketch", &module)?;
    Ok(())
}
