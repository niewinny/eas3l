import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap
import Mathlib.Tactic.Abel
import ChiselProofs.Basic

/-!
# The field scale of a transformed shape

A shape's local field `F` is read in world space as `s · F(M⁻¹ p)`, where `M`
is the shape's world transform and `s` is `min_scale`. The renderer needs
that product to stay 1-Lipschitz. This file proves the rule (`s` must be at
most the LEAST STRETCH of `M`: `s · |v| ≤ |M v|` for every `v`) and replays
an earlier shear bug, where `s` was the shortest matrix column.

Code: `eas3l-compile/src/transform.rs` (`field_scale`),
`eas3l-compile/src/ir.rs` (`min_scale`).
-/

namespace Chisel

/-- **The scale rule, general form.** `g` is the world-to-local map. If going
back to world space stretches every distance by at least `s`
(`s · dist (g p) (g q) ≤ dist p q`), then `s · F(g p)` is 1-Lipschitz. -/
theorem OneLip.scale_comp {E E' : Type*} [PseudoMetricSpace E] [PseudoMetricSpace E']
    {F : E' → ℝ} (hF : OneLip F) {g : E → E'} {s : ℝ} (hs : 0 ≤ s)
    (hg : ∀ p q, s * dist (g p) (g q) ≤ dist p q) :
    OneLip (fun p => s * F (g p)) := by
  intro p q
  have h1 : |F (g p) - F (g q)| ≤ dist (g p) (g q) := hF (g p) (g q)
  have e : s * F (g p) - s * F (g q) = s * (F (g p) - F (g q)) := by ring
  rw [e, abs_mul, abs_of_nonneg hs]
  exact (mul_le_mul_of_nonneg_left h1 hs).trans (hg p q)

/-- **The scale rule for a transform.** `M` is the linear part of the world
transform and `t` its translation. If `s · |v| ≤ |M v|` for every `v` (so `s`
is at most the least singular value), the world field `s · F(M⁻¹ (p − t))` is
1-Lipschitz. -/
theorem OneLip.world_field {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {F : V → ℝ} (hF : OneLip F) (M : V ≃L[ℝ] V) (t : V) {s : ℝ} (hs : 0 ≤ s)
    (hM : ∀ v, s * ‖v‖ ≤ ‖M v‖) :
    OneLip (fun p => s * F (M.symm (p - t))) := by
  refine hF.scale_comp hs ?_
  intro p q
  have h := hM (M.symm (p - t) - M.symm (q - t))
  have e : M (M.symm (p - t) - M.symm (q - t)) = p - q := by
    rw [map_sub, ContinuousLinearEquiv.apply_symm_apply,
      ContinuousLinearEquiv.apply_symm_apply]
    abel
  rw [e] at h
  rw [dist_eq_norm, dist_eq_norm]
  exact h

/-! ## The shear bug

A child turned 45° inside a parent scaled `(1, 1/4)`. Kept rational by leaving
out the `1/√2` of the turn, which scales every length below alike:
`M = [[1, −1], [1/4, 1/4]]`. -/

/-- The sheared transform `M (x, y) = (x − y, x/4 + y/4)`. -/
noncomputable def shearM (v : ℝ × ℝ) : ℝ × ℝ := (v.1 - v.2, v.1 / 4 + v.2 / 4)

/-- Both columns of `shearM` have squared length `17/16`. -/
theorem shearM_columns :
    (shearM (1, 0)).1 ^ 2 + (shearM (1, 0)).2 ^ 2 = 17 / 16 ∧
    (shearM (0, 1)).1 ^ 2 + (shearM (0, 1)).2 ^ 2 = 17 / 16 := by
  constructor <;> norm_num [shearM]

/-- **The shortest column is not the least stretch.** If it were, every vector
would keep at least `17/16` of its squared length; `(1, 1)` keeps `1/8` of it.
So the column length is not a valid `s` for `OneLip.world_field`, and a field
scaled by it reads too far. -/
theorem shortest_column_is_not_least_stretch :
    ¬ ∀ v : ℝ × ℝ, (17 / 16 : ℝ) * (v.1 ^ 2 + v.2 ^ 2) ≤ (shearM v).1 ^ 2 + (shearM v).2 ^ 2 := by
  intro h
  have h1 := h (1, 1)
  norm_num [shearM] at h1

/-- What does hold: every vector keeps at least `1/8` of its squared length,
the square of the least singular value `√2/4` that `field_scale` now returns. -/
theorem shearM_least_stretch (v : ℝ × ℝ) :
    (1 / 8 : ℝ) * (v.1 ^ 2 + v.2 ^ 2) ≤ (shearM v).1 ^ 2 + (shearM v).2 ^ 2 := by
  simp only [shearM]
  nlinarith [sq_nonneg (v.1 - v.2)]

/-- And `1/8` is exact: `(1, 1)` keeps no more. -/
theorem shearM_least_stretch_attained :
    (shearM (1, 1)).1 ^ 2 + (shearM (1, 1)).2 ^ 2 = (1 / 8 : ℝ) * ((1 : ℝ) ^ 2 + (1 : ℝ) ^ 2) := by
  norm_num [shearM]

end Chisel
