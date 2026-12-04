import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import ChiselProofs.SmoothUnion
import ChiselProofs.Prune

/-!
# The default smooth Union and Difference meet the prune's join contracts

`Prune.lean` proves the bake prune exact for any join that meets
`IsUnionJoin` / `IsSubtractJoin`. This file shows the contracts are not empty:
the shipped quadratic (L2) smooth Union and smooth Difference meet them, with
the blend `k` as the window. It also proves the L2 drop bound `k/4` that
`smooth_union_drop_bound` returns.

The other profiles (chamfer, cubic, degree-8, the extended ones) are not
covered here.

Code: `eas3l-sdf/src/booleans.rs` (`op_smooth_union`,
`op_smooth_subtract`), `eas3l-schema/src/booleans.rs`
(`smooth_union_drop_bound`, `smooth_boolean_influence_bound`).
-/

namespace Chisel

open Chisel.Prune

/-- `op_smooth_union`: `min a b − h²·k/4` with `h = max(k − |a − b|, 0)/k`. -/
noncomputable def smoothUnion2 (k a b : ℝ) : ℝ :=
  min a b - (max (k - |a - b|) 0 / k) ^ 2 * k * (1 / 4)

/-- `op_smooth_subtract`: `max a (−b) + h²·k/4` with `h = max(k − |a + b|, 0)/k`. -/
noncomputable def smoothSubtract2 (k a b : ℝ) : ℝ :=
  max a (-b) + (max (k - |a + b|) 0 / k) ^ 2 * k * (1 / 4)

/-- The two-value smooth union is the N-way formula at N = 2: some threshold
`τ` gives weights summing to one and the same value. -/
theorem smoothUnion2_cert {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    ∃ τ : ℝ, max (τ - a) 0 + max (τ - b) 0 = k ∧
      smoothUnion2 k a b
        = τ - k / 2 - ((max (τ - a) 0) ^ 2 + (max (τ - b) 0) ^ 2) / (2 * k) := by
  have hk' : k ≠ 0 := hk.ne'
  rcases le_total a b with hab | hab
  · have e3 : |a - b| = b - a := by
      rw [abs_of_nonpos (by linarith)]
      ring
    rcases le_total k (b - a) with hd | hd
    · have e1 : max (a + k - a) 0 = k := by
        rw [max_eq_left (by linarith)]
        ring
      have e2 : max (a + k - b) 0 = 0 := max_eq_right (by linarith)
      have e4 : max (k - (b - a)) 0 = 0 := max_eq_right (by linarith)
      refine ⟨a + k, ?_, ?_⟩
      · rw [e1, e2]
        ring
      · simp only [smoothUnion2]
        rw [e3, e4, min_eq_left hab, e1, e2]
        field_simp
        ring
    · have e1 : max ((a + b + k) / 2 - a) 0 = (b - a + k) / 2 := by
        rw [max_eq_left (by linarith)]
        ring
      have e2 : max ((a + b + k) / 2 - b) 0 = (a - b + k) / 2 := by
        rw [max_eq_left (by linarith)]
        ring
      have e4 : max (k - (b - a)) 0 = k - (b - a) := max_eq_left (by linarith)
      refine ⟨(a + b + k) / 2, ?_, ?_⟩
      · rw [e1, e2]
        ring
      · simp only [smoothUnion2]
        rw [e3, e4, min_eq_left hab, e1, e2]
        field_simp
        ring
  · have e3 : |a - b| = a - b := abs_of_nonneg (by linarith)
    rcases le_total k (a - b) with hd | hd
    · have e1 : max (b + k - a) 0 = 0 := max_eq_right (by linarith)
      have e2 : max (b + k - b) 0 = k := by
        rw [max_eq_left (by linarith)]
        ring
      have e4 : max (k - (a - b)) 0 = 0 := max_eq_right (by linarith)
      refine ⟨b + k, ?_, ?_⟩
      · rw [e1, e2]
        ring
      · simp only [smoothUnion2]
        rw [e3, e4, min_eq_right hab, e1, e2]
        field_simp
        ring
    · have e1 : max ((a + b + k) / 2 - a) 0 = (b - a + k) / 2 := by
        rw [max_eq_left (by linarith)]
        ring
      have e2 : max ((a + b + k) / 2 - b) 0 = (a - b + k) / 2 := by
        rw [max_eq_left (by linarith)]
        ring
      have e4 : max (k - (a - b)) 0 = k - (a - b) := max_eq_left (by linarith)
      refine ⟨(a + b + k) / 2, ?_, ?_⟩
      · rw [e1, e2]
        ring
      · simp only [smoothUnion2]
        rw [e3, e4, min_eq_right hab, e1, e2]
        field_simp
        ring

/-- The same certificate, phrased for the N-way theorems over two inputs. -/
theorem smoothUnion2_eq_unionN {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    ∃ τ : ℝ, (∑ i : Fin 2, max (τ - (![a, b] i - 0)) 0 = k) ∧
      smoothUnion2 k a b = unionNValue k 0 τ ![a, b] := by
  obtain ⟨τ, h1, h2⟩ := smoothUnion2_cert hk a b
  refine ⟨τ, ?_, ?_⟩
  · simpa [Fin.sum_univ_two] using h1
  · rw [h2]
    simp [unionNValue, Fin.sum_univ_two]

/-- **The smooth union moves no faster than its inputs.** -/
theorem smoothUnion2_nonexp {k : ℝ} (hk : 0 < k) (a a' b b' δ : ℝ)
    (ha : |a - a'| ≤ δ) (hb : |b - b'| ≤ δ) :
    |smoothUnion2 k a b - smoothUnion2 k a' b'| ≤ δ := by
  obtain ⟨τ, hτ, hv⟩ := smoothUnion2_eq_unionN hk a b
  obtain ⟨τ', hτ', hv'⟩ := smoothUnion2_eq_unionN hk a' b'
  rw [hv, hv']
  refine unionNValue_nonexpansive hk hτ hτ' ?_
  intro i
  fin_cases i
  · simpa using ha
  · simpa using hb

/-- The blend fraction `h` lies between 0 and 1. -/
theorem blend_fraction_bounds {k : ℝ} (hk : 0 < k) (x : ℝ) :
    0 ≤ max (k - |x|) 0 / k ∧ max (k - |x|) 0 / k ≤ 1 := by
  constructor
  · exact div_nonneg (le_max_right _ _) hk.le
  · rw [div_le_one hk]
    exact max_le (by linarith [abs_nonneg x]) hk.le

/-- It never exceeds the hard minimum. -/
theorem smoothUnion2_le_min {k : ℝ} (hk : 0 < k) (a b : ℝ) : smoothUnion2 k a b ≤ min a b := by
  have h0 : 0 ≤ (max (k - |a - b|) 0 / k) ^ 2 := sq_nonneg _
  have := mul_nonneg h0 hk.le
  simp only [smoothUnion2]
  linarith

/-- **The L2 drop bound `k/4`** (`smooth_union_drop_bound`, profile L2). -/
theorem smoothUnion2_drop {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    min a b - k / 4 ≤ smoothUnion2 k a b := by
  obtain ⟨h0, h1⟩ := blend_fraction_bounds hk (a - b)
  have h2 : (max (k - |a - b|) 0 / k) ^ 2 ≤ 1 := by nlinarith
  have h3 := mul_le_mul_of_nonneg_right h2 hk.le
  simp only [smoothUnion2]
  linarith

/-- Outside the window (`member − acc > k`) it returns the accumulator. -/
theorem smoothUnion2_window {k : ℝ} (hk : 0 < k) (a b : ℝ) (h : k < b - a) :
    smoothUnion2 k a b = a := by
  have e3 : |a - b| = b - a := by
    rw [abs_of_nonpos (by linarith)]
    ring
  have e4 : max (k - (b - a)) 0 = 0 := max_eq_right (by linarith)
  simp only [smoothUnion2]
  rw [e3, e4, min_eq_left (by linarith)]
  simp

/-- **The shipped smooth Union meets the prune's union contract** with the
blend `k` as its window. -/
theorem isUnionJoin_smoothUnion2 {k : ℝ} (hk : 0 < k) : IsUnionJoin k (smoothUnion2 k) where
  nonexp := fun a a' b b' δ ha hb => smoothUnion2_nonexp hk a a' b b' δ ha hb
  le_min := smoothUnion2_le_min hk
  drop := fun a b => by
    have := smoothUnion2_drop hk a b
    linarith
  window := fun a b h => smoothUnion2_window hk a b h

/-- A wider window is a weaker contract: the walk may use `blend + 2·smoothR`. -/
theorem Prune.IsUnionJoin.mono {s s' : ℝ} {J : ℝ → ℝ → ℝ} (h : IsUnionJoin s J) (hs : s ≤ s') :
    IsUnionJoin s' J where
  nonexp := h.nonexp
  le_min := h.le_min
  drop := fun a b => by
    have := h.drop a b
    linarith
  window := fun a b hw => h.window a b (by linarith)

/-- A union-family join turned inside out is a subtract-family join. -/
theorem Prune.IsUnionJoin.toSubtract {s : ℝ} {J : ℝ → ℝ → ℝ} (h : IsUnionJoin s J) :
    IsSubtractJoin s (fun a b => -J (-a) b) where
  nonexp := by
    intro a a' b b' δ ha hb
    have ha' : |(-a) - (-a')| ≤ δ := by
      have e : (-a) - (-a') = -(a - a') := by ring
      rw [e, abs_neg]
      exact ha
    have h1 := h.nonexp (-a) (-a') b b' δ ha' hb
    show |(-J (-a) b) - (-J (-a') b')| ≤ δ
    have e : (-J (-a) b) - (-J (-a') b') = -(J (-a) b - J (-a') b') := by ring
    rw [e, abs_neg]
    exact h1
  ge_max := by
    intro a b
    have h1 := h.le_min (-a) b
    show max a (-b) ≤ -J (-a) b
    rcases le_total (-a) b with hab | hab
    · rw [min_eq_left hab] at h1
      rw [max_eq_left (by linarith)]
      linarith
    · rw [min_eq_right hab] at h1
      rw [max_eq_right (by linarith)]
      linarith
  bump := by
    intro a b
    have h1 := h.drop (-a) b
    show -J (-a) b ≤ max a (-b) + s
    rcases le_total (-a) b with hab | hab
    · rw [min_eq_left hab] at h1
      rw [max_eq_left (by linarith)]
      linarith
    · rw [min_eq_right hab] at h1
      rw [max_eq_right (by linarith)]
      linarith
  window := by
    intro a b hw
    have h1 := h.window (-a) b (by linarith)
    show -J (-a) b = a
    rw [h1]
    ring

/-- The shipped smooth Difference is the smooth Union turned inside out. -/
theorem smoothSubtract2_eq (k a b : ℝ) : smoothSubtract2 k a b = -smoothUnion2 k (-a) b := by
  have e1 : |(-a) - b| = |a + b| := by
    have e : (-a) - b = -(a + b) := by ring
    rw [e, abs_neg]
  have e2 : min (-a) b = -max a (-b) := by
    rcases le_total a (-b) with h | h
    · rw [max_eq_right h, min_eq_right (by linarith)]
      ring
    · rw [max_eq_left h, min_eq_left (by linarith)]
  simp only [smoothSubtract2, smoothUnion2]
  rw [e1, e2]
  ring

/-- **The shipped smooth Difference meets the prune's subtract contract.** -/
theorem isSubtractJoin_smoothSubtract2 {k : ℝ} (hk : 0 < k) :
    IsSubtractJoin k (smoothSubtract2 k) := by
  have e : smoothSubtract2 k = fun a b => -smoothUnion2 k (-a) b := by
    funext a b
    exact smoothSubtract2_eq k a b
  rw [e]
  exact (isUnionJoin_smoothUnion2 hk).toSubtract

end Chisel
