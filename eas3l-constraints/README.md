# Eas3l numerical constraints

`eas3l-constraints` solves a dense nonlinear system described through callbacks. A
caller supplies normalized residual rows, their analytic Jacobian, opaque row-group
tokens and optional guards. The crate restores the hard rows, moves scalar targets
inside the Jacobian nullspace and reports rank, local degrees of freedom, redundant
and conflicting groups.

It depends on `nalgebra` and `std` only. It knows no units, entities, saved models,
geometry, compilation, rendering, Python or Blender.
`tests/dependency_graph.rs` checks that boundary against the manifest and lockfile.

`eas3l-sketch` is the one client today. It keeps the entity and equation mapping,
forward-AD jet, relation kinds, tolerance scaling, branch and domain guards, units,
saved-data validation, report schema and document reconstruction. The saved
constraint records stay in `eas3l-model`, which has no solver dependency. The
`eas3l_native.sketch.Constraint` is the sketch's constraint record in Python and
does not expose this crate.

## Use

Implement `EquationSystem`, then call `solve`:

```rust
let outcome = solve(&system, &initial, &targets, &options)?;
if let Some(x) = outcome.candidate.admitted() {
    // every hard row and guard admits x
}
```

`examples/sum_constraint.rs` is a complete client: `x + y = 10` and `z = 2` from
`(4, 6, 2)`, asking for `x = 7`, gives `(7, 3, 2)`, rank two, one degree of freedom.

Each residual row is divided by its own tolerance, so magnitude one is exactly in
tolerance. Coordinates and target metrics are the caller's: `Targets::new` takes the
scale that turns a coordinate error into caller units, and the tolerance a target
error must reach. Norm groups may have any size; a two-member group is one point's
`hypot`.

## What a result means

`NumericOutcome::candidate` is `Admitted` only for `Underconstrained`,
`FullyConstrained` and `Redundant`. Every other status leaves a `Diagnostic`
candidate for measurements and reports. It must not be published as a solution.

`SolveError` means the solve could not run to its end and no candidate exists:
invalid options or targets, a refused budget, a callback that broke its declared
layout, nonfinite callback data or the callback's own failure.

Rank, redundancy and conflicts are local to the returned candidate. They do not
establish global nonlinear inconsistency, uniqueness or a minimum conflict set.
A group is redundant when it adds no rank to the groups before it, so which of two
equivalent groups is named depends on row order. Declaring `affine_hard_equations`
lets a failure report as `Inconsistent`; otherwise only a full-rank failure does.

Guards are not penalties. `trial_check` refuses a candidate during restoration and
target trials; `final_check` runs once on an admitted residual. A nonfinite trial is
refused by the core even with no guard, so a system is linearized at nonfinite
coordinates only when the caller's own `initial` holds them, and such a start is
never admitted.

## The numerical path

| Rule | Value |
| --- | --- |
| Restoration stops at normalized residual | `0.25` (`RESTORATION_RESIDUAL`) |
| Final admission and conflicts at normalized residual | `1` (`ADMISSION_RESIDUAL`) |
| Hard rank cutoff | `rank_tolerance * max(rows, columns) * largest singular value` |
| Target least-squares cutoff | `rank_tolerance * largest singular value`, with no dimension factor |
| Step limit | `max(4 * norm(x), 1)` |

The restoration line search tries the full step, then 23 halvings. It needs a `1e-5 * step fraction`
relative drop in the squared residual, or the restoration threshold.

The target line search tries the full step, then 19 halvings, restoring each trial for at most
`min(25, max_iterations)` iterations. It needs a cost drop of `max(1e-12 * baseline, 1e-25)`. The target
loop ends at full rank, a step of at most `1e-13`, no accepted trial, or a target error within tolerance.

Two known costs: `rank_solve` allocates the projector even for a rank-only call, and
redundancy diagnostics run one SVD per row group. Change either only with timing
evidence.

## Resources

`SolveOptions::budget` is an optional `SolveBudget` of variables and rows. A layout
past it returns `CapacityError` before any dense buffer exists and before any
equation or guard callback runs. Dense sizes that no allocation could address are
refused even without a budget; the arithmetic is checked.

A budget bounds the size of the system, not its running time. A system near a large
budget can still take very long: one SVD per group for redundancy, and iteration
limits that remain the caller's. `eas3l-sketch` adds its own forward-AD cost on top
and supplies its budget as `solver::SOLVER_BUDGET`: 4096 variables and 8192 rows.
