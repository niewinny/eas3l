import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.SplitIfs
import ChiselProofs.Basic

/-!
# The N-way smooth union

`op_smooth_union_n` merges the values of N array copies as

    m + (τ − k/2 − Σ max(τ − (vᵢ − m), 0)² / (2k))

where `m` is the least value and Michelot's loop picks the threshold `τ` so
that the weights `wᵢ = max(τ − (vᵢ − m), 0) / k` sum to one. The comment there
claims the result is the least blend `Σ wᵢ·vᵢ + (k/2)·(Σ wᵢ² − 1)` over all
weights, hence 1-Lipschitz, never above the minimum and never more than
`k/2 · (1 − 1/N)` below it. This file proves those claims from the one fact
the loop has to deliver: the weights sum to one.

`ChiselProofs.Projection` proves that the finite loop delivers such a `τ`,
including the early exit when counts agree. Both files use real arithmetic.

Code: `eas3l-sdf/src/booleans.rs` (`op_smooth_union_n`,
`union_n_projection`, `union_n_value`); WGSL twin `booleans/ops.wgsl`.
-/

namespace Chisel

open Finset

variable {ι : Type*} [Fintype ι]

/-- Blend weights: none negative, summing to one. -/
def IsWeights (w : ι → ℝ) : Prop := (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1

/-- A weighted average moves by at most `δ` when every input does. -/
theorem weighted_le {w a b : ι → ℝ} {δ : ℝ} (hw : IsWeights w) (hab : ∀ i, a i ≤ b i + δ) :
    ∑ i, w i * a i ≤ ∑ i, w i * b i + δ := by
  have h1 : ∑ i, w i * a i ≤ ∑ i, (w i * b i + w i * δ) := by
    apply Finset.sum_le_sum
    intro i _
    have := mul_le_mul_of_nonneg_left (hab i) (hw.1 i)
    linarith
  have h2 : ∑ i, (w i * b i + w i * δ) = ∑ i, w i * b i + δ := by
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, hw.2, one_mul]
  linarith

/-- A weighted average is at least any lower bound of its inputs. -/
theorem le_weighted {w v : ι → ℝ} {m : ℝ} (hw : IsWeights w) (hm : ∀ i, m ≤ v i) :
    m ≤ ∑ i, w i * v i := by
  have h1 : ∑ i, w i * m ≤ ∑ i, w i * v i := by
    apply Finset.sum_le_sum
    intro i _
    exact mul_le_mul_of_nonneg_left (hm i) (hw.1 i)
  rw [← Finset.sum_mul, hw.2, one_mul] at h1
  exact h1

/-! ## Any least-blend merge is safe -/

/-- `g` is, at every input, the least over all weights of the weighted average
plus a cost `c w` that depends on the weights alone, and the least is reached. -/
structure IsBlendEnvelope (c : (ι → ℝ) → ℝ) (g : (ι → ℝ) → ℝ) : Prop where
  le : ∀ v w, IsWeights w → g v ≤ ∑ i, w i * v i + c w
  attained : ∀ v, ∃ w, IsWeights w ∧ g v = ∑ i, w i * v i + c w

/-- Such a merge moves by at most `δ` when every input does. -/
theorem IsBlendEnvelope.nonexpansive {c g : (ι → ℝ) → ℝ} (h : IsBlendEnvelope c g)
    {v v' : ι → ℝ} {δ : ℝ} (hv : ∀ i, |v i - v' i| ≤ δ) : |g v - g v'| ≤ δ := by
  have key : ∀ a b : ι → ℝ, (∀ i, a i ≤ b i + δ) → g a ≤ g b + δ := by
    intro a b hab
    obtain ⟨w, hw, hgb⟩ := h.attained b
    have h1 := h.le a w hw
    have h2 := weighted_le hw hab
    linarith
  rw [abs_le]
  constructor
  · have := key v' v (fun i => by have := (abs_le.mp (hv i)).1; linarith)
    linarith
  · have := key v v' (fun i => by have := (abs_le.mp (hv i)).2; linarith)
    linarith

/-- **Merging 1-Lipschitz fields through a least-blend merge gives a
1-Lipschitz field.** -/
theorem IsBlendEnvelope.oneLip {E : Type*} [PseudoMetricSpace E] {c g : (ι → ℝ) → ℝ}
    (h : IsBlendEnvelope c g) {d : ι → E → ℝ} (hd : ∀ i, OneLip (d i)) :
    OneLip (fun p => g (fun i => d i p)) := by
  intro p q
  exact h.nonexpansive (fun i => hd i p q)

/-! ## The code's formula -/

/-- The blend cost of the quadratic smooth union: `(k/2)·(Σ wᵢ² − 1)`. -/
noncomputable def unionCost (k : ℝ) (w : ι → ℝ) : ℝ := k / 2 * (∑ i, w i ^ 2 - 1)

/-- `union_n_value`: `m + (τ − k/2 − Σ max(τ − (vᵢ − m), 0)² / (2k))`. -/
noncomputable def unionNValue (k m τ : ℝ) (v : ι → ℝ) : ℝ :=
  m + (τ - k / 2 - (∑ i, (max (τ - (v i - m)) 0) ^ 2) / (2 * k))

/-- The weights the code's threshold stands for. -/
noncomputable def unionNWeights (k m τ : ℝ) (v : ι → ℝ) (i : ι) : ℝ :=
  max (τ - (v i - m)) 0 / k

theorem unionNWeights_isWeights {k m τ : ℝ} (hk : 0 < k) {v : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) : IsWeights (unionNWeights k m τ v) := by
  constructor
  · intro i
    exact div_nonneg (le_max_right _ _) hk.le
  · simp only [unionNWeights]
    rw [← Finset.sum_div, hτ, div_self hk.ne']

/-- One input's share: with `a = max(τ − u, 0)` the active weight solves
`a·(a − (τ − u)) = 0`. -/
theorem active_weight (τ u : ℝ) :
    max (τ - u) 0 * (max (τ - u) 0 - (τ - u)) = 0 := by
  rcases le_total (τ - u) 0 with h | h
  · rw [max_eq_right h]; ring
  · rw [max_eq_left h]; ring

/-- **The code's value is the blend of its own weights.** -/
theorem unionNValue_eq {k m τ : ℝ} (hk : 0 < k) {v : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) :
    unionNValue k m τ v =
      ∑ i, unionNWeights k m τ v i * v i + unionCost k (unionNWeights k m τ v) := by
  have hav : ∑ i, max (τ - (v i - m)) 0 * v i
      = (m + τ) * k - ∑ i, (max (τ - (v i - m)) 0) ^ 2 := by
    have : ∀ i, max (τ - (v i - m)) 0 * v i
        = (m + τ) * max (τ - (v i - m)) 0 - (max (τ - (v i - m)) 0) ^ 2 := by
      intro i
      have h := active_weight τ (v i - m)
      linear_combination h
    rw [Finset.sum_congr rfl (fun i _ => this i), Finset.sum_sub_distrib,
      ← Finset.mul_sum, hτ]
  have h1 : ∑ i, unionNWeights k m τ v i * v i
      = (∑ i, max (τ - (v i - m)) 0 * v i) / k := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    simp only [unionNWeights]
    ring
  have h2 : ∑ i, unionNWeights k m τ v i ^ 2
      = (∑ i, (max (τ - (v i - m)) 0) ^ 2) / k ^ 2 := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    simp only [unionNWeights]
    ring
  simp only [unionNValue, unionCost]
  rw [h1, h2, hav]
  field_simp
  ring

/-- One input's part of the optimality argument: among shares `x ≥ 0`, the
code's share `w` makes `x·v + (k/2)·x² − (m + τ)·x` least. -/
theorem share_optimal {k u τ w x : ℝ} (hk : 0 < k) (hx : 0 ≤ x)
    (hc : w * (u - τ + k * w) = 0) (hge : 0 ≤ u - τ + k * w) :
    w * u + k / 2 * w ^ 2 - τ * w ≤ x * u + k / 2 * x ^ 2 - τ * x := by
  nlinarith [mul_nonneg hx hge, mul_nonneg hk.le (sq_nonneg (x - w))]

/-- **The code's value is the least blend.** No other weights give less. -/
theorem unionNValue_le {k m τ : ℝ} (hk : 0 < k) {v : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) {w' : ι → ℝ} (hw' : IsWeights w') :
    unionNValue k m τ v ≤ ∑ i, w' i * v i + unionCost k w' := by
  rw [unionNValue_eq hk hτ]
  have hw := unionNWeights_isWeights (v := v) hk hτ
  have hterm : ∀ i,
      unionNWeights k m τ v i * (v i - m) + k / 2 * unionNWeights k m τ v i ^ 2
        - τ * unionNWeights k m τ v i
      ≤ w' i * (v i - m) + k / 2 * w' i ^ 2 - τ * w' i := by
    intro i
    have hkw : k * unionNWeights k m τ v i = max (τ - (v i - m)) 0 := by
      simp only [unionNWeights]
      field_simp
    apply share_optimal hk (hw'.1 i)
    · have h := active_weight τ (v i - m)
      have e : unionNWeights k m τ v i * ((v i - m) - τ + k * unionNWeights k m τ v i)
          = (max (τ - (v i - m)) 0 * (max (τ - (v i - m)) 0 - (τ - (v i - m)))) / k := by
        rw [hkw]
        simp only [unionNWeights]
        ring
      rw [e, h, zero_div]
    · rw [hkw]
      have := le_max_left (τ - (v i - m)) 0
      linarith
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hterm i)
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    mul_sub, Finset.sum_sub_distrib] at hsum
  have e1 : ∑ i, unionNWeights k m τ v i * m = m := by
    rw [← Finset.sum_mul, hw.2, one_mul]
  have e2 : ∑ i, w' i * m = m := by
    rw [← Finset.sum_mul, hw'.2, one_mul]
  rw [e1, e2, hw.2, hw'.2] at hsum
  simp only [unionCost]
  linarith

/-- **N-way smooth union moves no faster than its inputs.** Two inputs, each
with a threshold whose weights sum to one: if every value differs by at most
`δ`, the merged values differ by at most `δ`. -/
theorem unionNValue_nonexpansive {k m m' τ τ' δ : ℝ} (hk : 0 < k) {v v' : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) (hτ' : ∑ i, max (τ' - (v' i - m')) 0 = k)
    (hδ : ∀ i, |v i - v' i| ≤ δ) :
    |unionNValue k m τ v - unionNValue k m' τ' v'| ≤ δ := by
  have hw := unionNWeights_isWeights (v := v) hk hτ
  have hw' := unionNWeights_isWeights (v := v') hk hτ'
  rw [abs_le]
  constructor
  · have h1 := unionNValue_le hk hτ' hw
    rw [unionNValue_eq hk hτ]
    have h2 := weighted_le hw (a := v') (b := v) (δ := δ)
      (fun i => by have := (abs_le.mp (hδ i)).1; linarith)
    linarith
  · have h1 := unionNValue_le hk hτ hw'
    rw [unionNValue_eq hk hτ']
    have h2 := weighted_le hw' (a := v) (b := v') (δ := δ)
      (fun i => by have := (abs_le.mp (hδ i)).2; linarith)
    linarith

/-- **The merge of 1-Lipschitz fields is 1-Lipschitz**, for the code's formula,
given at every point a threshold whose weights sum to one. -/
theorem unionN_oneLip {E : Type*} [PseudoMetricSpace E] {k : ℝ} (hk : 0 < k)
    {d : ι → E → ℝ} (hd : ∀ i, OneLip (d i)) (m τ : E → ℝ)
    (hτ : ∀ p, ∑ i, max (τ p - (d i p - m p)) 0 = k) :
    OneLip (fun p => unionNValue k (m p) (τ p) (fun i => d i p)) := by
  intro p q
  exact unionNValue_nonexpansive hk (hτ p) (hτ q) (fun i => hd i p q)

/-- **Never above any input**: the merge is at most the minimum. -/
theorem unionNValue_le_input {k m τ : ℝ} (hk : 0 < k) {v : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) (j : ι) : unionNValue k m τ v ≤ v j := by
  classical
  have hw : IsWeights (fun i : ι => if i = j then (1 : ℝ) else 0) := by
    constructor
    · intro i
      show (0 : ℝ) ≤ if i = j then 1 else 0
      split_ifs <;> norm_num
    · simp
  have h := unionNValue_le hk hτ hw
  have e1 : ∑ i, (if i = j then (1 : ℝ) else 0) * v i = v j := by simp
  have e2 : ∑ i, (if i = j then (1 : ℝ) else 0) ^ 2 = 1 := by simp
  simp only [unionCost] at h
  rw [e1, e2] at h
  linarith

/-- **Bounded drop**: with `m` at most every input, the merge is at most
`k/2 · (1 − 1/N)` below `m`. For two inputs that is the familiar `k/4`. -/
theorem unionNValue_ge [Nonempty ι] {k m τ m₀ : ℝ} (hk : 0 < k) {v : ι → ℝ}
    (hτ : ∑ i, max (τ - (v i - m)) 0 = k) (hm : ∀ i, m₀ ≤ v i) :
    m₀ - k / 2 * (1 - 1 / (Fintype.card ι : ℝ)) ≤ unionNValue k m τ v := by
  have hw := unionNWeights_isWeights (v := v) hk hτ
  rw [unionNValue_eq hk hτ]
  have h1 := le_weighted hw hm
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h2 : (1 : ℝ) ≤ Fintype.card ι * ∑ i, unionNWeights k m τ v i ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := unionNWeights k m τ v)
    rw [hw.2, Finset.card_univ] at this
    simpa using this
  have h3 : 1 / (Fintype.card ι : ℝ) ≤ ∑ i, unionNWeights k m τ v i ^ 2 := by
    rw [div_le_iff₀ hN]
    linarith
  simp only [unionCost]
  nlinarith

end Chisel
