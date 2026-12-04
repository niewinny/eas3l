import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Real.Sqrt
import ChiselProofs.SweepBranches

/-!
# Box planes and miter wedges in the path Sweep's march guard

`is_guarded_sweep_box` checks rows of the primitive inverse composed with the
Sweep home basis. In the march shader a row reads two orthogonal transverse
coordinates and one axial coordinate. The latter is zero along a run or a
one-sided linear coordinate at a natural cap. The `max` of the three signed
Box planes and the `min` of the miter's three half-spaces then use the
`OneLip.max` and `OneLip.min` rules. The following estimates concern real
geometry. The shader's numerical tolerances and hit threshold are exercised
in the renderer's depth tests.
-/

namespace Chisel.SweepBox

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem transverse_norm {X Y : E} (hx : ‖X‖ = 1) (hy : ‖Y‖ = 1)
    (hxy : inner ℝ X Y = 0) (u v : ℝ) :
    ‖u • X + v • Y‖ = Real.sqrt (u ^ 2 + v ^ 2) := by
  have squared : ‖u • X + v • Y‖ ^ 2 = u ^ 2 + v ^ 2 := by
    simp [norm_add_sq_real, norm_smul, real_inner_smul_left, real_inner_smul_right,
      hx, hy, hxy, Real.norm_eq_abs, sq_abs]
  rw [← squared, Real.sqrt_sq (norm_nonneg _)]

private theorem plane_diff (axis p q : E) :
    |inner ℝ p axis - inner ℝ q axis| ≤ ‖axis‖ * dist p q := by
  rw [← inner_sub_left, dist_eq_norm, mul_comm]
  exact abs_real_inner_le_norm _ _

/-- Keep just the positive or negative axial excess at the natural endpoint. -/
noncomputable def cap (positive : Bool) (axial : ℝ) : ℝ :=
  if positive then max axial 0 else min axial 0

theorem natural_cap_bound (positive : Bool) (Z : E) (offset : ℝ) (p q : E) :
    |cap positive (inner ℝ p Z - offset) - cap positive (inner ℝ q Z - offset)| ≤
    ‖Z‖ * dist p q := by
  have h : |(inner ℝ p Z - offset) - (inner ℝ q Z - offset)| ≤ ‖Z‖ * dist p q := by
    simpa only [sub_sub_sub_cancel_right] using plane_diff Z p q
  cases positive
  · apply (abs_min_sub_min_le_max _ 0 _ 0).trans
    apply max_le h
    simpa only [sub_self, abs_zero] using mul_nonneg (norm_nonneg Z) (dist_nonneg (x := p) (y := q))
  · exact (abs_max_sub_max_le_abs _ _ 0).trans h

/-- A signed Box face read through one packed row. The compiler bounds
`gain * (hypot(u,v) + |w| * K)` for each row, with the encoded end-axis norm
bounding the natural cap's slope. Constant offsets cancel between samples. -/
theorem box_face_oneLip {X Y : E} (hx : ‖X‖ = 1) (hy : ‖Y‖ = 1) (hxy : inner ℝ X Y = 0)
    {axial : E → ℝ} {K gain : ℝ} (ha : ∀ p q, |axial p - axial q| ≤ K * dist p q)
    (hg : 0 ≤ gain) (u v w c halfSize : ℝ)
    (bound : gain * (Real.sqrt (u ^ 2 + v ^ 2) + |w| * K) ≤ 1) :
    OneLip (fun p => gain * (|inner ℝ p (u • X + v • Y) + w * axial p + c| - halfSize)) := by
  intro p q
  let axis := u • X + v • Y
  let row (s : E) := inner ℝ s axis + w * axial s + c
  change |gain * (|row p| - halfSize) - gain * (|row q| - halfSize)| ≤ dist p q
  have hrow : |row p - row q| ≤ (Real.sqrt (u ^ 2 + v ^ 2) + |w| * K) * dist p q := by
    have diff : row p - row q = (inner ℝ p axis - inner ℝ q axis) + w * (axial p - axial q) := by
      dsimp [row]
      ring
    rw [diff, add_mul, mul_assoc]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · simpa only [axis, transverse_norm hx hy hxy] using plane_diff axis p q
    · rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (ha p q) (abs_nonneg _)
  rw [← mul_sub, sub_sub_sub_cancel_right, abs_mul, abs_of_nonneg hg]
  calc
    _ ≤ gain * ((Real.sqrt (u ^ 2 + v ^ 2) + |w| * K) * dist p q) :=
      mul_le_mul_of_nonneg_left ((abs_abs_sub_abs_le _ _).trans hrow) hg
    _ = (gain * (Real.sqrt (u ^ 2 + v ^ 2) + |w| * K)) * dist p q := (mul_assoc ..).symm
    _ ≤ dist p q := by simpa using mul_le_mul_of_nonneg_right bound (dist_nonneg (x := p) (y := q))

/-- A directly selected run must leave at least one of the three half-spaces
defining the wrong side of a snapped miter. Their minimum bounds that travel. -/
theorem wedge_clearance {M : Type*} [PseudoMetricSpace M] {a b c : M → ℝ}
    (ha : OneLip a) (hb : OneLip b) (hc : OneLip c)
    (p q : M) (h : a q ≤ 0 ∨ b q ≤ 0 ∨ c q ≤ 0) :
    min (min (a p) (b p)) (c p) ≤ dist p q := by
  rcases h with h | h | h
  · exact (min_le_left _ _).trans ((min_le_left _ _).trans (by linarith [(ha.bounds p q).1]))
  · exact (min_le_left _ _).trans ((min_le_right _ _).trans (by linarith [(hb.bounds p q).1]))
  · exact (min_le_right _ _).trans (by linarith [(hc.bounds p q).1])

end Chisel.SweepBox
