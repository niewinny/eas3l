# Machine-checked proofs

Lean 4 checks inequalities behind the renderer's march steps, culling decisions and bounds. Each
theorem's statement gives its assumptions. The axiom audit records what its conclusion relies on.

The proofs model formulas and control flow from Rust and WGSL using real arithmetic. Each file's
header names the implementation and its assumptions. Rust and GPU regressions check that the
implementation still follows the model at representative inputs, including floating-point boundaries.
`Prune.lean` models Chisel's hierarchy bake
shader. `SmoothJoin.lean` uses its join contracts to prove properties of Eas3l's smooth booleans.

## What is proven

| File | Proven | Code it speaks for |
|---|---|---|
| `Basic.lean` | Minimum, maximum, negation, offset and a non-stretching point map keep a field 1-Lipschitz. A step of the field's value, or of any lower estimate, cannot cross the surface. A raw field times `w` is a safe step when `w` times the stretch is at most 1 | `lipschitz.rs`, the VM's `wReg` epilogue |
| `Scale.lean` | `s · F(M⁻¹(p − t))` is 1-Lipschitz when `s` is at most the least stretch of `M`. The shortest column is not the least stretch: an earlier shear bug as a counterexample | `transform.rs` (`field_scale`) |
| `SmoothUnion.lean` | The N-way smooth union's value is the least blend over all weights. It moves no faster than its inputs, is never above any input and at most `k/2 · (1 − 1/N)` below the least | `booleans.rs` (`op_smooth_union_n`) |
| `Projection.lean` | Starting at the blend width, the implemented threshold loop returns normalized weights within its budget of N passes, including its equal-count exit. The returned scalar obeys the drop bound, with equality for identical inputs. | `booleans.rs` (`union_n_projection`, `union_n_value`), `ops.wgsl` (`opSmoothUnionN`), `field_tape.wgsl` (`vmFieldProject`) |
| `Prune.lean` | The bake prune is exact: with the walk's two tests and its slack bookkeeping, leaving out the members it finds losing changes no value within the node radius. The node radius `4·√3` voxels | `hierarchy_bake_prune.wgsl` |
| `SmoothJoin.lean` | The L2 smooth Union and Difference meet the prune's join contracts with the blend as window. The L2 drop is at most `k/4` | `booleans.rs` (`op_smooth_union`, `op_smooth_subtract`), `eas3l-schema` `booleans.rs` |
| `Warp.lean` | `taper_lipschitz` undoes the worst stretch of the cap stage: the bound holds and is reached. Twist stretches by at most `√(1 + m²/2 + m·√(1 + m²/4))` with `m = |k|·r`, and Bend by at most `1 + |k|·r`, `r` being the distance from the axis. Counterexamples to the tapered Elongate's and the Loft's factors | `mirror.wgsl` (`deformW`), `warps.wgsl`, `vm.wgsl` (`OP_LOFT`), `primitives.rs` |
| `StepFactors.lean` | One safe factor per modifier, from a length the compiler can bound: Twist `taper_lipschitz(|k|·R)`, Bend `1/(1 + |k|·R)`, tapered Elongate `min(1,k) · taper_lipschitz(|k − 1|·R / (len·min(1,k)))`, Loft `1/(1 + 1.5·D/l)`. `R` is the content's largest distance from the axis, `D` the most the two loft operands differ | `mirror.wgsl` (`deformW`), `warps.wgsl` (`opElongate`), `vm.wgsl` (`OP_LOFT`) |
| `Folds.lean` | Revolve, an untapered Elongate and the mirror's hard and smooth folds never spread two points apart, so they need no step factor | `warps.wgsl` (`opRevolve`, `opElongate`), `mirror.wgsl` (`smoothAbs`, `deformW`) |
| `Sweep.lean` | The path Sweep's point map never spreads two points apart along a run or around a mitered corner, inside or outside it, so no step factor is needed there. Where a path comes near itself the map tears and no fixed factor is safe. A factor that is: any `w` with `w·(D + R) ≤ D − Rs`, `D` the tear's distance from the path, `R` the profile's reach from the path and `Rs` the solid's | `warps.wgsl` (`curveSweep`), `vm.wgsl` (`OP_CURVE_SWEEP`), `sweep.rs` (`op_curve_sweep`) |
| `SweepBranches.lean` | For nearest-entity selection, an entity whose distance at the sample exceeds the minimum by `g` can first win at least `g/2` away. Combining that with a lower distance bound for each branch gives an outside or inside step, including ties where the chosen field jumps. | `sweep.rs` (`op_curve_sweep`), `warps.wgsl` (`curveSweep`) |
| `SweepBox.lean` | A Box face satisfies the compiler's slope bound through the transverse frame and a clamped natural cap. The minimum of the three signed miter planes bounds the distance to leave their shared wedge. | `eas3l-compile/src/sweep.rs` (`is_guarded_sweep_box`), `solid_shade_common/march.wgsl` |
| `Profiles.lean` | The chamfer, smoothed chamfer, sharp, cubic and tight (degree 8) Unions meet the prune's join contract: they move no faster than their inputs, never exceed the hard minimum, and return the first input outside their window (`k`; `k + 2r` for the smoothed chamfer). Their drops below the minimum are at most `k/2`, `k/2 + r/4`, `k/4`, `k/6` and `k/16`. `smin` is the quadratic smooth Union. The kernel family's and the chamfer's Difference meet the subtract contract | `booleans.rs` (`eas3l-sdf`: the `op_*_union` and `op_*_subtract` forms), `math_helpers.rs` (`smin`), `booleans.rs` (`eas3l-schema`: `smooth_union_drop_bound`, `smooth_boolean_influence_bound`) |
| `TaperModifier.lean` | The Taper modifier's factor `min(1, 1 − amount) / (1 + |amount|·radius/width)` is a safe step for every sample: its map (scale inside the source cylinder, a radial shift outside) spreads points apart by at most the inverse of that | `warps.wgsl` (`taperModifierPoint`, `taperModifierW`), `admission.rs` (`OP_TAPER`) |
| `FrameSafety.lean` | A child frame whose stored axes are not exactly square stretches distances by at most the square root of the largest absolute row sum of the axes' Gram matrix, so the frame-safety factor `1/√bound` is a safe step; nested frames multiply | `field_tape.wgsl` (`vmFieldFrameSafety`, `vmFieldSafetyProduct`), `vm.wgsl` (`OP_FRAME_ENTER`) |
| `Gyroid.lean` | The Gyroid's phase gradient has squared length at most 3 and reaches 3 at the origin. For world covectors with Gram matrix absolute row sums bounded by `B`, the field changes by at most `√(3B)` times the distance between samples. Substituting the sharp unit-frame divisor into a smooth union changes its sign at a concrete point. | `evaluator/infill.rs` (`infill_field`), `vm.wgsl` (`tpmsInfill`), `booleans.rs` (`op_smooth_union`) |
| `Audit.lean` | Prints the axioms under each headline theorem. Expect `propext`, `Classical.choice`, `Quot.sound`; `sorryAx` would mean a skipped proof | |

## What the proofs found, and where the code stands

- **Gyroid infill has a sharper gradient bound.** In a unit orthogonal frame the sharp bound is
  `√3`. Both evaluators use 6 to scale the authored field. At `(π/2, 0, 0)`, blending that field
  with a second field of value `1/8` at width 1 puts the sample inside. Using `√3` as the divisor
  puts it outside. The Rust test `gyroid_scalar_keeps_the_smooth_union_surface` checks both signs
  with the production blend. Any use of the sharper bound for marching needs to preserve the
  scalar consumed by later operations.
- **Twist and Bend shrank the step by `1/(1 + |k|)`, safe only near the axis. Fixed.** `k` is in radians per
  unit length, so the stretch depends on `|k|` times the distance `r` from the axis. The old factor is proven
  safe within `(2 + |k|)/(1 + |k|)` units of a twist axis (between 1 and 2 units) and one unit of a bend axis;
  `twist_shipped_step_overshoots` and `bend_shipped_step_overshoots` are surface points inside its step, 3
  units out at `k = 1`. Close to the axis it was more cautious than needed (at `k = 10`, `r = 0.05` the stretch
  is at most 1.28 and the step was divided by 11). Now the compiler stamps the content's largest distance `R`
  from the deform axis on the op (`eas3l-compile/src/deform_reach.rs`) and `deformW` uses the proven
  `taper_lipschitz(|k|·R)` for a twist and `1/(1 + |k|·R)` for a bend, limits included.
  `eas3l-compile/tests/deform_reach.rs` walks march steps on the CPU kernel: none reaches the solid
  with the proven factor, and the old factor steps through, for both warps. As a picture: a plate 8 wide and
  0.05 thick, twisted 1 radian per unit about its centre, drew with broken edges on the old factor and draws
  whole on the new one. The old factor remains where `R`
  is unknown: bounds that are not exact, a frame that is not orthonormal (a sheared parent), a hand-built
  tape. No speed is claimed.
- **A tapered Elongate shrinks the step by `min(1, k)/(1 + |k - 1|)`. Not fixed: retired from the UI.** Its
  axial shear is `|k - 1|` times the ratio of the point's distance from the axis to the window length, which
  the factor ignores. `elongate_shipped_step_overshoots`: taper 1/2, a wall 6 window lengths out. The safe
  factor is in `StepFactors.lean`, for the window `[0, len]`. Only tests and hand-built tapes emit this op.
- **The Loft shrinks the step by a fixed `0.7`. Not fixed: retired from the UI.** The mix adds the operands'
  difference times the weight's slope, up to `1.5/l` for a chord of length `l`, so no fixed factor covers
  every pair of profiles. `loft_shipped_step_overshoots`: profiles differing by twice the chord length. The
  safe factor `1/(1 + 1.5·D/l)` is in `StepFactors.lean`; the compiler has no bound `D` to feed it.
- **The Taper modifier's factor holds.** `taperModifierW` already carries the two lengths the other factors
  left out, the source radius and the window width, and `taper_modifier_step` proves it safe wherever the
  content is. `eas3l-compile/tests/taper_modifier_steps.rs` walks march steps on the CPU kernel with
  the window and radius the compiler resolves: none reaches the solid at five taper amounts, and a full step
  does. The factor is the plain sum bound; the shear bound of `Warp.lean` would allow a slightly longer step.
- **Path Sweep needs a separate march bound where the nearest run changes.** The kernel regression
  carries an offset Box along two parallel runs two units apart. The old factor of `0.7` permits
  steps into the other run. At a natural endpoint two samples just `2e−7` apart even have opposite
  signs. A fixed positive multiplier cannot handle every such switch. Ordinary miter corners and
  rounded-corner scans are covered separately in `eas3l-kernel/tests/sweep_steps.rs`.
  For a terminal, plain Box on an eligible open polyline of straight segments, the renderer also
  bounds the step by how far it could travel before another branch wins and reaches the opposite
  sign. It uses the signed field for hits, including a change of sign across an actual seam.
  Empty portions of a seam can be traversed. Rounded paths, other profiles and outer field
  operations still use the existing marching heuristic. The shader's finite hit threshold and
  floating-point arithmetic are covered by the depth regression in `viewport_depth_readback.rs`.
- **Smooth arrays use the drop bound for the merge they evaluate.** The largest field drop occurs
  when all inputs tie. With seven candidates it is `3k/7` in real arithmetic. The previous array
  bound reserved `1.5k`. At the exact encoded blend floor the complete-field instruction blends
  and the folded array takes the hard minimum. The compiler follows each comparison and adds a
  floating-point allowance when propagating smooth output bounds. The neighbor search keeps its
  separate `2k` influence window.

## Not covered

- The join contracts for the extended profiles (spherical, shoulder, steps), and the sharp and smoothed-chamfer
  Difference and Intersection formulas.
- The primitives' own 1-Lipschitz claims (`lipschitz.rs`), array folds, bounding boxes, brick certificates.
- That the compiler's bounds really contain the content (`R` is read off them); sheared Twist and Bend
  frames; the Elongate's other window modes; the Box Taper and a Taper on a frame that is not square; where a
  given Sweep path's tears are, and a Sweep on a sheared owner; the lattice factor (its inverse is a Newton solve).
- Anything in f32: cushions, sentinels, subnormals, FMA. The parity gates stay the evidence there.

## Build

`lean-toolchain` pins Lean, and `lake-manifest.json` pins the Mathlib revision and its dependencies.
From this folder, with [elan](https://github.com/leanprover/elan) installed:

```bash
lake exe cache get   # the prebuilt Mathlib for the pinned revision
lake build           # every module, Audit.lean included
```

The build prints the axioms under each headline theorem. Expect `propext`, `Classical.choice` and
`Quot.sound` only; `sorryAx` would mean a skipped proof.

## Adding a proof

- Copy the formula from the code and name the file and function in the header.
- State the theorem in plain terms a reader can check against the code; add its line to `Audit.lean`.
- Say what the file leaves out. A proof about a model is only as good as the model's match to the code.
