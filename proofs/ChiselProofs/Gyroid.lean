import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import ChiselProofs.FrameSafety
import ChiselProofs.SmoothJoin

/-!
# The Gyroid infill gradient

The Gyroid in `eas3l-sdf/src/evaluator/infill.rs` and `tpmsInfill` in
`eas3l-wgsl/src/wgsl/texture_helpers/vm.wgsl` uses three affine phases.
Their covectors pull the phase gradient back into world space. The world
bound holds for sheared as well as orthogonal covectors.

The scalar used in a smooth boolean also controls its zero surface. The
last theorem checks two normalizations at the same sample and blend.
All derivatives and comparisons here are over the reals.
-/

namespace Chisel.Gyroid

open Real

noncomputable def gyroid (x y z : ℝ) : ℝ :=
  sin x * cos y + sin y * cos z + sin z * cos x

private theorem partial_x (x y z : ℝ) :
    deriv (fun t => gyroid t y z) x = cos x * cos y - sin z * sin x := by
  have h := (((Real.hasDerivAt_sin x).mul_const (cos y)).add_const (sin y * cos z)).add
    ((Real.hasDerivAt_cos x).const_mul (sin z))
  calc
    _ = cos x * cos y + sin z * (-sin x) := h.deriv
    _ = _ := by ring

private theorem partial_y (x y z : ℝ) :
    deriv (fun t => gyroid x t z) y = cos y * cos z - sin x * sin y := by
  have h := (((Real.hasDerivAt_cos y).const_mul (sin x)).add
    ((Real.hasDerivAt_sin y).mul_const (cos z))).add_const (sin z * cos x)
  calc
    _ = sin x * (-sin y) + cos y * cos z := h.deriv
    _ = _ := by ring

private theorem partial_z (x y z : ℝ) :
    deriv (fun t => gyroid x y t) z = cos z * cos x - sin y * sin z := by
  have h := (((Real.hasDerivAt_cos z).const_mul (sin y)).const_add (sin x * cos y)).add
    ((Real.hasDerivAt_sin z).mul_const (cos x))
  calc
    _ = sin y * (-sin z) + cos z * cos x := h.deriv
    _ = _ := by ring

noncomputable def phaseGradientSq (x y z : ℝ) : ℝ :=
  (deriv (fun t => gyroid t y z) x)^2 + (deriv (fun t => gyroid x t z) y)^2 +
    (deriv (fun t => gyroid x y t) z)^2

private theorem component_bound (a b c d : ℝ) (unit : a^2 + b^2 = 1) :
    (a*c - b*d)^2 ≤ c^2 + d^2 := by
  calc
    (a*c - b*d)^2 ≤ (a*c - b*d)^2 + (b*c + a*d)^2 := le_add_of_nonneg_right (sq_nonneg _)
    _ = (a^2 + b^2) * (c^2 + d^2) := by ring
    _ = c^2 + d^2 := by rw [unit, one_mul]

theorem gyroid_phase_gradient_sq_le_three (x y z : ℝ) : phaseGradientSq x y z ≤ 3 := by
  rw [phaseGradientSq, partial_x, partial_y, partial_z]
  have hx := component_bound (cos x) (sin x) (cos y) (sin z) (Real.cos_sq_add_sin_sq x)
  have hy := component_bound (cos y) (sin y) (cos z) (sin x) (Real.cos_sq_add_sin_sq y)
  have hz := component_bound (cos z) (sin z) (cos x) (sin y) (Real.cos_sq_add_sin_sq z)
  linarith [Real.cos_sq_add_sin_sq x, Real.cos_sq_add_sin_sq y, Real.cos_sq_add_sin_sq z]

theorem gyroid_phase_gradient_sq_at_origin : phaseGradientSq 0 0 0 = 3 := by
  rw [phaseGradientSq, partial_x, partial_y, partial_z]
  norm_num

/-- The three phase partials combined with their world covectors have squared
norm at most three times the largest absolute row sum of the Gram matrix. -/
theorem world_gradient_sq_le {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (X Y Z : E) (x y z : ℝ) {B : ℝ} (hB : 0 ≤ B)
    (h1 : |inner ℝ X X| + |inner ℝ X Y| + |inner ℝ X Z| ≤ B)
    (h2 : |inner ℝ X Y| + |inner ℝ Y Y| + |inner ℝ Y Z| ≤ B)
    (h3 : |inner ℝ X Z| + |inner ℝ Y Z| + |inner ℝ Z Z| ≤ B) :
    ‖deriv (fun t => gyroid t y z) x • X + deriv (fun t => gyroid x t z) y • Y +
      deriv (fun t => gyroid x y t) z • Z‖ ^ 2 ≤ B * 3 :=
  (frame_synthesis_le h1 h2 h3 _ _ _).trans
    (mul_le_mul_of_nonneg_left (gyroid_phase_gradient_sq_le_three x y z) hB)

private theorem along_deriv {x y z : ℝ → ℝ} {dx dy dz t : ℝ}
    (hx : HasDerivAt x dx t) (hy : HasDerivAt y dy t) (hz : HasDerivAt z dz t) :
    HasDerivAt (fun s => gyroid (x s) (y s) (z s))
      (deriv (fun a => gyroid a (y t) (z t)) (x t) * dx +
       deriv (fun b => gyroid (x t) b (z t)) (y t) * dy +
       deriv (fun c => gyroid (x t) (y t) c) (z t) * dz) t := by
  rw [partial_x, partial_y, partial_z]
  convert (((hx.sin.mul hy.cos).add (hy.sin.mul hz.cos)).add (hz.sin.mul hx.cos)) using 1 <;>
    first | rfl | ring

/-- The unnormalized pattern at two world samples differs by at most
`√(3B)` times their separation. The samples are relative to the frame origin. -/
theorem world_lipschitz {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (X Y Z : E) {B : ℝ} (hB : 0 ≤ B)
    (h1 : |inner ℝ X X| + |inner ℝ X Y| + |inner ℝ X Z| ≤ B)
    (h2 : |inner ℝ X Y| + |inner ℝ Y Y| + |inner ℝ Y Z| ≤ B)
    (h3 : |inner ℝ X Z| + |inner ℝ Y Z| + |inner ℝ Z Z| ≤ B) (p q : E) :
    |gyroid (inner ℝ p X) (inner ℝ p Y) (inner ℝ p Z) -
     gyroid (inner ℝ q X) (inner ℝ q Y) (inner ℝ q Z)| ≤ sqrt (B * 3) * ‖p - q‖ := by
  let phase (axis : E) (t : ℝ) := inner ℝ q axis + t * inner ℝ (p - q) axis
  have dphase (axis : E) (t : ℝ) : HasDerivAt (phase axis) (inner ℝ (p - q) axis) t := by
    simpa [phase] using
      (((hasDerivAt_id t).mul_const (inner ℝ (p - q) axis)).const_add (inner ℝ q axis))
  let gradient (t : ℝ) :=
    deriv (fun a => gyroid a (phase Y t) (phase Z t)) (phase X t) • X +
    deriv (fun b => gyroid (phase X t) b (phase Z t)) (phase Y t) • Y +
    deriv (fun c => gyroid (phase X t) (phase Y t) c) (phase Z t) • Z
  have slope (t : ℝ) : HasDerivAt (fun s => gyroid (phase X s) (phase Y s) (phase Z s))
      (inner ℝ (p - q) (gradient t)) t := by
    simpa only [gradient, inner_add_right, real_inner_smul_right] using
      along_deriv (dphase X t) (dphase Y t) (dphase Z t)
  have bound (t : ℝ) : ‖inner ℝ (p - q) (gradient t)‖ ≤ ‖p - q‖ * sqrt (B * 3) :=
    (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left
      (Real.le_sqrt_of_sq_le (world_gradient_sq_le X Y Z (phase X t) (phase Y t) (phase Z t)
        hB h1 h2 h3)) (norm_nonneg _))
  have estimate := norm_image_sub_le_of_norm_deriv_le_segment_01'
    (fun t _ => (slope t).hasDerivWithinAt) (fun t _ => bound t)
  have start (axis : E) : phase axis 0 = inner ℝ q axis := by simp [phase]
  have finish (axis : E) : phase axis 1 = inner ℝ p axis := by
    simp only [phase, one_mul, inner_sub_left]
    ring
  rw [mul_comm]
  simpa only [Real.norm_eq_abs, finish, start] using estimate

/-- At unit frequency the filled positive pattern has value 1/6 at
`(π/2, 0, 0)`. Substituting the sharp divisor changes the sign after a
width-one L2 smooth union with another field of value 1/8. -/
theorem sharper_scalar_changes_smooth_union :
    smoothUnion2 1 (gyroid (π / 2) 0 0 / 6) (1 / 8) < 0 ∧
    0 < smoothUnion2 1 (gyroid (π / 2) 0 0 / sqrt 3) (1 / 8) := by
  have hv : gyroid (π / 2) 0 0 = 1 := by simp [gyroid]
  rw [hv]
  constructor
  · norm_num [smoothUnion2, min_def, max_def, abs_of_nonneg]
  · have hs : 0 < sqrt (3 : ℝ) := by positivity
    have hs2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
    have hlo : (1 : ℝ) / 2 ≤ 1 / sqrt 3 := (le_div_iff₀ hs).2 (by nlinarith)
    have hhi : (1 : ℝ) / sqrt 3 ≤ 1 := (div_le_iff₀ hs).2 (by nlinarith)
    have hn : 0 ≤ 1 - (1 / sqrt 3 - 1 / 8) := by linarith
    rw [smoothUnion2, min_eq_right (by linarith), abs_of_nonneg (by linarith), max_eq_left hn]
    have hb : (1 - (1 / sqrt 3 - 1 / 8)) ^ 2 ≤ (5 / 8 : ℝ) ^ 2 :=
      pow_le_pow_left₀ hn (by linarith) 2
    nlinarith

end Chisel.Gyroid
