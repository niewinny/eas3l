import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic.Linarith

/-!
# Fields that never change faster than distance

Everything the renderer skips, culls or steps over rests on one property of a
distance field `f`: between any two points it changes by no more than the
distance between them (`|f p − f q| ≤ dist p q`, "1-Lipschitz"). This file
states that property in plain terms and proves the rules that keep it:
minimum, maximum, negation, moving the point without stretching distances,
and the sphere-tracing step itself.

Code: `eas3l-compile/src/lipschitz.rs` (module header),
`eas3l-wgsl/src/wgsl/texture_helpers/vm.wgsl` (the DISTANCE epilogue).
-/

namespace Chisel

variable {E : Type*} [PseudoMetricSpace E]

/-- `f` never changes faster than distance: `|f p − f q| ≤ dist p q`. -/
def OneLip (f : E → ℝ) : Prop := ∀ p q, |f p - f q| ≤ dist p q

/-- Our plain definition is Mathlib's `LipschitzWith 1`. -/
theorem oneLip_iff_lipschitzWith (f : E → ℝ) : OneLip f ↔ LipschitzWith 1 f := by
  rw [lipschitzWith_iff_dist_le_mul]
  simp only [OneLip, Real.dist_eq, NNReal.coe_one, one_mul]

namespace OneLip

variable {f g : E → ℝ}

/-- The two one-sided forms of the definition. -/
theorem bounds (hf : OneLip f) (p q : E) :
    f p - dist p q ≤ f q ∧ f q ≤ f p + dist p q := by
  have h := abs_le.mp (hf p q)
  constructor <;> linarith [h.1, h.2]

/-- Union: the minimum of two such fields is one. -/
theorem min (hf : OneLip f) (hg : OneLip g) : OneLip (fun p => min (f p) (g p)) := by
  intro p q
  show |Min.min (f p) (g p) - Min.min (f q) (g q)| ≤ dist p q
  obtain ⟨f1, f2⟩ := hf.bounds p q
  obtain ⟨g1, g2⟩ := hg.bounds p q
  rw [abs_le]
  rcases le_total (f p) (g p) with h | h <;>
  rcases le_total (f q) (g q) with h' | h' <;>
  simp only [min_eq_left, min_eq_right, h, h'] <;>
  constructor <;> linarith

/-- Intersection: the maximum of two such fields is one. -/
theorem max (hf : OneLip f) (hg : OneLip g) : OneLip (fun p => max (f p) (g p)) := by
  intro p q
  show |Max.max (f p) (g p) - Max.max (f q) (g q)| ≤ dist p q
  obtain ⟨f1, f2⟩ := hf.bounds p q
  obtain ⟨g1, g2⟩ := hg.bounds p q
  rw [abs_le]
  rcases le_total (f p) (g p) with h | h <;>
  rcases le_total (f q) (g q) with h' | h' <;>
  simp only [max_eq_left, max_eq_right, h, h'] <;>
  constructor <;> linarith

/-- Inside out: the negated field is one (a Difference is `max a (−b)`). -/
theorem neg (hf : OneLip f) : OneLip (fun p => -f p) := by
  intro p q
  have h := hf p q
  have e : -f p - -f q = -(f p - f q) := by ring
  rw [e, abs_neg]
  exact h

/-- Offsetting a field (rounding, Solidify's shell) keeps it. -/
theorem sub_const (hf : OneLip f) (c : ℝ) : OneLip (fun p => f p - c) := by
  intro p q
  have h := hf p q
  have e : f p - c - (f q - c) = f p - f q := by ring
  rw [e]
  exact h

/-- Reading the field through a map that never stretches distances (a move, a
turn, a mirror fold) keeps it. -/
theorem comp {E' : Type*} [PseudoMetricSpace E'] {F : E' → ℝ} (hF : OneLip F)
    {m : E → E'} (hm : ∀ p q, dist (m p) (m q) ≤ dist p q) :
    OneLip (fun p => F (m p)) := by
  intro p q
  exact (hF (m p) (m q)).trans (hm p q)

/-- **Sphere tracing is safe.** Outside the surface (`0 < f p`), every point
closer to `p` than the field's value is still outside: a step of `f p` cannot
cross the surface. -/
theorem pos_within_step (hf : OneLip f) {p q : E} (hq : dist p q < f p) : 0 < f q := by
  have h := (hf.bounds p q).1
  linarith

/-- The same with any lower estimate `d ≤ f p` as the step, which is what the
renderer has after its shrink factors and biases. -/
theorem pos_within_lower_step (hf : OneLip f) {p q : E} {d : ℝ} (hd : d ≤ f p)
    (hq : dist p q < d) : 0 < f q :=
  hf.pos_within_step (lt_of_lt_of_le hq hd)

end OneLip

/-- **The shrink factor `w`.** If the raw field changes at most `L` times
faster than distance near `p`, a step of `w · f p` is safe whenever
`w · L ≤ 1`. This is the contract behind `wReg` in the VM: carry `w`, multiply
once at the end. -/
theorem pos_within_scaled_step {f : E → ℝ} {p q : E} {L w : ℝ}
    (hL : |f p - f q| ≤ L * dist p q) (hw : 0 ≤ w) (hwL : w * L ≤ 1)
    (hq : dist p q < w * f p) : 0 < f q := by
  have hd : 0 ≤ dist p q := dist_nonneg
  have h1 : f p - f q ≤ L * dist p q := (abs_le.mp hL).2
  have h2 : w * (f p - f q) ≤ w * (L * dist p q) := mul_le_mul_of_nonneg_left h1 hw
  have h3 : w * (L * dist p q) ≤ dist p q := by
    have := mul_le_mul_of_nonneg_right hwL hd
    linarith
  have h4 : 0 < w * f q := by nlinarith
  by_contra hneg
  have hle : f q ≤ 0 := not_lt.mp hneg
  have : w * f q ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hw hle
  linarith

end Chisel
