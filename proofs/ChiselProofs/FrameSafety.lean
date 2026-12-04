import Mathlib.Analysis.InnerProductSpace.Basic
import ChiselProofs.StepFactors

/-!
# The frame-safety factor

`OP_FRAME_ENTER` reads a field in a child frame: the child point is the three
dot products of `p − origin` with the stored axes. The axes are quantized, so
they may be slightly off unit length and off square, and the map can stretch.
`vmFieldFrameSafety` answers with a factor `1/√bound`, where `bound` is the
largest absolute row sum of the axes' Gram matrix (their dot products with each
other), and never less than 1.

This file proves the rule: the child points of two samples are at most
`√bound` times as far apart as the samples, so a field that never changes
faster than distance in the child frame, times `1/√bound`, is a safe step.
Nested frames multiply their factors, which is what `vmFieldSafetyProduct`
does.

Not covered: f32 (the code widens `bound` by `16·2⁻²³` and steps the factor
one float down), the shortcut that returns 1 for an exact signed permutation,
the lattice factor (its inverse is a Newton solve).

Code: `eas3l-wgsl/src/wgsl/texture_helpers/field_tape.wgsl`
(`vmFieldFrameSafety`, `vmFieldSafetyProduct`),
`eas3l-wgsl/src/wgsl/texture_helpers/vm.wgsl` (`OP_FRAME_ENTER`, the
epilogues).
-/

namespace Chisel

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- One off-diagonal term of a quadratic form against the squares it joins. -/
theorem cross_term_le (g x y : ℝ) : 2 * g * x * y ≤ |g| * (x ^ 2 + y ^ 2) := by
  rcases le_total 0 g with h | h
  · rw [abs_of_nonneg h]
    nlinarith [mul_nonneg h (sq_nonneg (x - y))]
  · rw [abs_of_nonpos h]
    nlinarith [mul_nonneg (neg_nonneg.mpr h) (sq_nonneg (x + y))]

/-- **A symmetric 3 × 3 form is at most its largest absolute row sum times the
squared length.** -/
theorem gram_form_le {g₁₁ g₁₂ g₁₃ g₂₂ g₂₃ g₃₃ B : ℝ} (h1 : |g₁₁| + |g₁₂| + |g₁₃| ≤ B)
    (h2 : |g₁₂| + |g₂₂| + |g₂₃| ≤ B) (h3 : |g₁₃| + |g₂₃| + |g₃₃| ≤ B) (a b c : ℝ) :
    g₁₁ * a ^ 2 + g₂₂ * b ^ 2 + g₃₃ * c ^ 2 + 2 * g₁₂ * a * b + 2 * g₁₃ * a * c
        + 2 * g₂₃ * b * c
      ≤ B * (a ^ 2 + b ^ 2 + c ^ 2) := by
  have d1 := mul_le_mul_of_nonneg_right (le_abs_self g₁₁) (sq_nonneg a)
  have d2 := mul_le_mul_of_nonneg_right (le_abs_self g₂₂) (sq_nonneg b)
  have d3 := mul_le_mul_of_nonneg_right (le_abs_self g₃₃) (sq_nonneg c)
  have c1 := cross_term_le g₁₂ a b
  have c2 := cross_term_le g₁₃ a c
  have c3 := cross_term_le g₂₃ b c
  have r1 := mul_le_mul_of_nonneg_right h1 (sq_nonneg a)
  have r2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg b)
  have r3 := mul_le_mul_of_nonneg_right h3 (sq_nonneg c)
  linarith

/-- A point built from three axes with coordinates `(a, b, c)` is at most
`√B` times as long as the coordinates, `B` bounding the Gram row sums. -/
theorem frame_synthesis_le {X Y Z : E} {B : ℝ}
    (h1 : |inner ℝ X X| + |inner ℝ X Y| + |inner ℝ X Z| ≤ B)
    (h2 : |inner ℝ X Y| + |inner ℝ Y Y| + |inner ℝ Y Z| ≤ B)
    (h3 : |inner ℝ X Z| + |inner ℝ Y Z| + |inner ℝ Z Z| ≤ B) (a b c : ℝ) :
    ‖a • X + b • Y + c • Z‖ ^ 2 ≤ B * (a ^ 2 + b ^ 2 + c ^ 2) := by
  have hYX : inner ℝ Y X = inner ℝ X Y := real_inner_comm X Y
  have hZX : inner ℝ Z X = inner ℝ X Z := real_inner_comm X Z
  have hZY : inner ℝ Z Y = inner ℝ Y Z := real_inner_comm Y Z
  have e : ‖a • X + b • Y + c • Z‖ ^ 2
      = inner ℝ X X * a ^ 2 + inner ℝ Y Y * b ^ 2 + inner ℝ Z Z * c ^ 2
        + 2 * inner ℝ X Y * a * b + 2 * inner ℝ X Z * a * c + 2 * inner ℝ Y Z * b * c := by
    rw [← real_inner_self_eq_norm_sq]
    simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right,
      hYX, hZX, hZY]
    ring
  rw [e]
  exact gram_form_le h1 h2 h3 a b c

/-- **The child point's stretch.** The three dot products of `p` with the axes,
squared and summed, are at most `B·‖p‖²`. -/
theorem frame_analysis_le {X Y Z : E} {B : ℝ} (hB : 0 ≤ B)
    (h1 : |inner ℝ X X| + |inner ℝ X Y| + |inner ℝ X Z| ≤ B)
    (h2 : |inner ℝ X Y| + |inner ℝ Y Y| + |inner ℝ Y Z| ≤ B)
    (h3 : |inner ℝ X Z| + |inner ℝ Y Z| + |inner ℝ Z Z| ≤ B) (p : E) :
    inner ℝ p X ^ 2 + inner ℝ p Y ^ 2 + inner ℝ p Z ^ 2 ≤ B * ‖p‖ ^ 2 := by
  have hN0 : 0 ≤ inner ℝ p X ^ 2 + inner ℝ p Y ^ 2 + inner ℝ p Z ^ 2 := by positivity
  have hsyn := frame_synthesis_le h1 h2 h3 (inner ℝ p X) (inner ℝ p Y) (inner ℝ p Z)
  have hN : inner ℝ p X ^ 2 + inner ℝ p Y ^ 2 + inner ℝ p Z ^ 2
      = inner ℝ p (inner ℝ p X • X + inner ℝ p Y • Y + inner ℝ p Z • Z) := by
    simp only [inner_add_right, real_inner_smul_right]
    ring
  have cs := real_inner_le_norm p (inner ℝ p X • X + inner ℝ p Y • Y + inner ℝ p Z • Z)
  rw [← hN] at cs
  have hw0 := norm_nonneg (inner ℝ p X • X + inner ℝ p Y • Y + inner ℝ p Z • Z)
  have hp0 := norm_nonneg p
  have hsq := mul_self_le_mul_self hN0 cs
  by_contra hcon
  rw [not_le] at hcon
  have hpos : 0 < inner ℝ p X ^ 2 + inner ℝ p Y ^ 2 + inner ℝ p Z ^ 2 :=
    lt_of_le_of_lt (mul_nonneg hB (sq_nonneg ‖p‖)) hcon
  have h4 := mul_le_mul_of_nonneg_left hsyn (sq_nonneg ‖p‖)
  have h5 := mul_lt_mul_of_pos_right hcon hpos
  nlinarith

/-- The child point of `OP_FRAME_ENTER`, relative to the frame's origin: the
dot products with the three axes. -/
noncomputable def childPoint (X Y Z p : E) : ℝ × ℝ × ℝ := (inner ℝ p X, inner ℝ p Y, inner ℝ p Z)

/-- **The frame-safety factor is safe.** `F` reads the child frame and never
changes faster than distance there. With `bound` at least every Gram row sum,
a step of `1/√bound · F(child p)` from any sample outside stays outside. -/
theorem frame_safety_step {F : ℝ × ℝ × ℝ → ℝ}
    (hF : ∀ u v, (F u - F v) ^ 2 ≤ (u.1 - v.1) ^ 2 + (u.2.1 - v.2.1) ^ 2 + (u.2.2 - v.2.2) ^ 2)
    {X Y Z : E} {B : ℝ} (hB : 0 < B)
    (h1 : |inner ℝ X X| + |inner ℝ X Y| + |inner ℝ X Z| ≤ B)
    (h2 : |inner ℝ X Y| + |inner ℝ Y Y| + |inner ℝ Y Z| ≤ B)
    (h3 : |inner ℝ X Z| + |inner ℝ Y Z| + |inner ℝ Z Z| ≤ B) (p q : E)
    (hq : Real.sqrt (‖p - q‖ ^ 2) < 1 / Real.sqrt B * F (childPoint X Y Z p)) :
    0 < F (childPoint X Y Z q) := by
  have h := hF (childPoint X Y Z p) (childPoint X Y Z q)
  have ha := frame_analysis_le hB.le h1 h2 h3 (p - q)
  simp only [inner_sub_left] at ha
  simp only [childPoint] at h
  exact pos_of_stretch hB (h.trans ha) hq

/-- The largest row sum, floored at 1 as in the code, bounds every row sum. -/
theorem frame_bound_ge (r₁ r₂ r₃ : ℝ) :
    r₁ ≤ max 1 (max r₁ (max r₂ r₃)) ∧ r₂ ≤ max 1 (max r₁ (max r₂ r₃))
      ∧ r₃ ≤ max 1 (max r₁ (max r₂ r₃)) ∧ 0 < max 1 (max r₁ (max r₂ r₃)) :=
  ⟨(le_max_left _ _).trans (le_max_right _ _),
    ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _),
    ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _),
    lt_of_lt_of_le one_pos (le_max_left _ _)⟩

/-- Nested frames: stretches multiply, so their factors do. -/
theorem nested_stretch {d₀ d₁ d₂ B₁ B₂ : ℝ} (hB₂ : 0 ≤ B₂) (h1 : d₁ ≤ B₁ * d₀) (h2 : d₂ ≤ B₂ * d₁) :
    d₂ ≤ B₂ * B₁ * d₀ := by
  have := mul_le_mul_of_nonneg_left h1 hB₂
  linarith

end Chisel
