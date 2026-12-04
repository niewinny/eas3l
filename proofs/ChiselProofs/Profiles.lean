import ChiselProofs.SmoothJoin
import ChiselProofs.StepFactors

/-!
# The blend profiles

`SmoothJoin.lean` shows that the default quadratic (L2) smooth Union meets the
bake prune's join contract. This file does the same for the other built-in
profiles of `apply_boolean_with_profile`: chamfer, chamfer with a smoothed
edge, sharp, cubic and tight (degree 8). For each it proves

* the join moves no faster than its inputs, so a blend of two distance fields
  is still a field that never changes faster than distance;
* it never exceeds the hard minimum and drops below it by at most the amount
  `smooth_union_drop_bound` returns: `k/2` chamfer, `k/2 + r/4` smoothed
  chamfer, `k/4` sharp, `k/6` cubic, `k/16` tight;
* outside its window it returns the first input untouched: `k`, and `k + 2r`
  for the smoothed chamfer, the value of `smooth_boolean_influence_bound`.

Sharp, cubic and tight, like the quadratic, are `min a b − k·φ(h)` with
`h = max(k − |a − b|, 0)/k`. One theorem covers every such kernel `φ` that
starts at 0, rises, and rises no faster than `h` on `[0, 1]`.

The Difference of each profile is its Union turned inside out
(`Prune.IsUnionJoin.toSubtract`); the kernel family's and the chamfer's
Difference formulas are checked against that here.

The Intersection of each profile is its Union turned inside out in both
inputs (`intersect_of_union`); the kernel family's and the chamfer's
Intersection formulas are checked against that.

Not covered: f32 and the 1e10 sentinel guards, the extended profiles
(spherical, shoulder, steps), the sharp and smoothed-chamfer Difference and
Intersection formulas.

Code: `eas3l-sdf/src/booleans.rs` (`op_chamfer_union`,
`op_smooth_chamfer_union`, `op_sharp_union`, `op_cubic_union`,
`op_tight_union` and their `_subtract` forms), `eas3l-sdf/src/math_helpers.rs`
(`smin`), `eas3l-schema/src/booleans.rs` (`smooth_union_drop_bound`,
`smooth_boolean_influence_bound`).
-/

namespace Chisel

open Chisel.Prune

/-! ## Joins that rise with their inputs -/

/-- A join that rises with each input, and moves by exactly `δ` when both
inputs move by `δ`, never moves by more than its inputs do. -/
theorem nonexp_of_mono_shift {J : ℝ → ℝ → ℝ}
    (hmono : ∀ a a' b b', a ≤ a' → b ≤ b' → J a b ≤ J a' b')
    (hshift : ∀ a b δ, J (a + δ) (b + δ) = J a b + δ) (a a' b b' δ : ℝ)
    (ha : |a - a'| ≤ δ) (hb : |b - b'| ≤ δ) : |J a b - J a' b'| ≤ δ := by
  obtain ⟨ha1, ha2⟩ := abs_le.mp ha
  obtain ⟨hb1, hb2⟩ := abs_le.mp hb
  have h1 : J a b ≤ J (a' + δ) (b' + δ) := hmono _ _ _ _ (by linarith) (by linarith)
  have h2 : J a' b' ≤ J (a + δ) (b + δ) := hmono _ _ _ _ (by linarith) (by linarith)
  rw [hshift] at h1 h2
  rw [abs_le]
  constructor <;> linarith

/-! ## The kernel family: `min a b − k·φ(h)` -/

/-- The blend fraction `h = max(k − d, 0)/k` of two inputs `d` apart. -/
noncomputable def blendFrac (k d : ℝ) : ℝ := max (k - d) 0 / k

/-- A profile of the family `min a b − k·φ(h)`. -/
noncomputable def kernelUnion (φ : ℝ → ℝ) (k a b : ℝ) : ℝ :=
  min a b - k * φ (blendFrac k |a - b|)

/-- What the theorem needs from a kernel on `[0, 1]`: it starts at 0, rises,
rises no faster than `h`, and ends at most 1. -/
structure IsBlendKernel (φ : ℝ → ℝ) : Prop where
  zero : φ 0 = 0
  mono : ∀ x y, 0 ≤ x → x ≤ y → y ≤ 1 → φ x ≤ φ y
  lip : ∀ x y, 0 ≤ x → x ≤ y → y ≤ 1 → φ y - φ x ≤ y - x
  le_one : φ 1 ≤ 1

theorem blendFrac_mem {k d : ℝ} (hk : 0 < k) (hd : 0 ≤ d) :
    0 ≤ blendFrac k d ∧ blendFrac k d ≤ 1 := by
  constructor
  · exact div_nonneg (le_max_right _ _) hk.le
  · rw [blendFrac, div_le_one hk]
    exact max_le (by linarith) hk.le

theorem blendFrac_anti {k d d' : ℝ} (hk : 0 < k) (h : d ≤ d') :
    blendFrac k d' ≤ blendFrac k d := by
  unfold blendFrac
  rw [div_le_iff₀ hk, div_mul_cancel₀ _ hk.ne']
  exact max_le_max (by linarith) le_rfl

theorem blendFrac_lip {k d d' : ℝ} (hk : 0 < k) (h : d ≤ d') :
    k * (blendFrac k d - blendFrac k d') ≤ d' - d := by
  have e : k * (blendFrac k d - blendFrac k d') = max (k - d) 0 - max (k - d') 0 := by
    unfold blendFrac
    rw [mul_sub, mul_div_cancel₀ _ hk.ne', mul_div_cancel₀ _ hk.ne']
  rw [e]
  rcases le_total (k - d) 0 with h1 | h1
  · rw [max_eq_right h1, max_eq_right (by linarith)]
    linarith
  · rw [max_eq_left h1]
    rcases le_total (k - d') 0 with h2 | h2
    · rw [max_eq_right h2]
      linarith
    · rw [max_eq_left h2]
      linarith

/-- Further apart, the blend takes less. -/
theorem kernel_anti {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k d d' : ℝ} (hk : 0 < k) (hd : 0 ≤ d)
    (h : d ≤ d') : k * φ (blendFrac k d') ≤ k * φ (blendFrac k d) := by
  obtain ⟨_, h1⟩ := blendFrac_mem hk hd
  obtain ⟨h0', _⟩ := blendFrac_mem hk (hd.trans h)
  exact mul_le_mul_of_nonneg_left (hφ.mono _ _ h0' (blendFrac_anti hk h) h1) hk.le

/-- And it takes less by no more than the inputs moved apart. -/
theorem kernel_lip {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k d d' : ℝ} (hk : 0 < k) (hd : 0 ≤ d)
    (h : d ≤ d') : k * φ (blendFrac k d) - k * φ (blendFrac k d') ≤ d' - d := by
  obtain ⟨_, h1⟩ := blendFrac_mem hk hd
  obtain ⟨h0', _⟩ := blendFrac_mem hk (hd.trans h)
  have l := hφ.lip _ _ h0' (blendFrac_anti hk h) h1
  have l2 := mul_le_mul_of_nonneg_left l hk.le
  have l3 := blendFrac_lip hk h
  linarith

theorem kernelUnion_comm (φ : ℝ → ℝ) (k a b : ℝ) :
    kernelUnion φ k a b = kernelUnion φ k b a := by
  simp only [kernelUnion, min_comm a b, abs_sub_comm a b]

theorem kernelUnion_shift (φ : ℝ → ℝ) (k a b δ : ℝ) :
    kernelUnion φ k (a + δ) (b + δ) = kernelUnion φ k a b + δ := by
  have e : a + δ - (b + δ) = a - b := by ring
  simp only [kernelUnion, e, min_add_add_right]
  ring

/-- The join rises with its first input. -/
theorem kernelUnion_mono_left {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k : ℝ} (hk : 0 < k)
    {a a' : ℝ} (b : ℝ) (h : a ≤ a') : kernelUnion φ k a b ≤ kernelUnion φ k a' b := by
  have below : ∀ x y : ℝ, x ≤ y → y ≤ b → kernelUnion φ k x b ≤ kernelUnion φ k y b := by
    intro x y hxy hyb
    have e1 : |x - b| = b - x := by
      rw [abs_of_nonpos (by linarith)]
      ring
    have e2 : |y - b| = b - y := by
      rw [abs_of_nonpos (by linarith)]
      ring
    simp only [kernelUnion, e1, e2, min_eq_left (hxy.trans hyb), min_eq_left hyb]
    have := kernel_lip hφ hk (by linarith : (0 : ℝ) ≤ b - y) (by linarith : b - y ≤ b - x)
    linarith
  have above : ∀ x y : ℝ, b ≤ x → x ≤ y → kernelUnion φ k x b ≤ kernelUnion φ k y b := by
    intro x y hbx hxy
    have e1 : |x - b| = x - b := abs_of_nonneg (by linarith)
    have e2 : |y - b| = y - b := abs_of_nonneg (by linarith)
    simp only [kernelUnion, e1, e2, min_eq_right hbx, min_eq_right (hbx.trans hxy)]
    have := kernel_anti hφ hk (by linarith : (0 : ℝ) ≤ x - b) (by linarith : x - b ≤ y - b)
    linarith
  rcases le_total a' b with h1 | h1
  · exact below a a' h h1
  · rcases le_total b a with h2 | h2
    · exact above a a' h2 h
    · exact (below a b h2 le_rfl).trans (above b a' le_rfl h1)

/-- The most a kernel profile drops below the hard minimum: `k·φ(1)`. -/
theorem kernelUnion_drop {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    min a b - k * φ 1 ≤ kernelUnion φ k a b := by
  obtain ⟨h0, h1⟩ := blendFrac_mem hk (abs_nonneg (a - b))
  have h2 := mul_le_mul_of_nonneg_left (hφ.mono _ 1 h0 h1 le_rfl) hk.le
  simp only [kernelUnion]
  linarith

/-- **Every kernel profile meets the prune's union contract**, with the blend
`k` as its window. -/
theorem isUnionJoin_kernel {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k : ℝ} (hk : 0 < k) :
    IsUnionJoin k (kernelUnion φ k) where
  nonexp := nonexp_of_mono_shift
    (fun a a' b b' ha hb => (kernelUnion_mono_left hφ hk b ha).trans (by
      rw [kernelUnion_comm φ k a' b, kernelUnion_comm φ k a' b']
      exact kernelUnion_mono_left hφ hk a' hb))
    (kernelUnion_shift φ k)
  le_min := fun a b => by
    obtain ⟨h0, h1⟩ := blendFrac_mem hk (abs_nonneg (a - b))
    have h2 := hφ.mono 0 _ le_rfl h0 h1
    rw [hφ.zero] at h2
    have := mul_nonneg hk.le h2
    simp only [kernelUnion]
    linarith
  drop := fun a b => by
    have h1 := kernelUnion_drop hφ hk a b
    have h2 := mul_le_mul_of_nonneg_left hφ.le_one hk.le
    linarith
  window := fun a b h => by
    have e3 : |a - b| = b - a := by
      rw [abs_of_nonpos (by linarith)]
      ring
    have e4 : blendFrac k (b - a) = 0 := by
      unfold blendFrac
      rw [max_eq_right (by linarith), zero_div]
    simp only [kernelUnion, e3, e4, hφ.zero, min_eq_left (by linarith : a ≤ b)]
    ring

/-- The kernel family's Difference: `max a (−b) + k·φ(h)`, `h` from `|a + b|`. -/
noncomputable def kernelSubtract (φ : ℝ → ℝ) (k a b : ℝ) : ℝ :=
  max a (-b) + k * φ (blendFrac k |a + b|)

/-- It is the Union turned inside out, so it meets the subtract contract. -/
theorem kernelSubtract_eq (φ : ℝ → ℝ) (k a b : ℝ) :
    kernelSubtract φ k a b = -kernelUnion φ k (-a) b := by
  have e1 : |(-a) - b| = |a + b| := by
    have e : (-a) - b = -(a + b) := by ring
    rw [e, abs_neg]
  have e2 : min (-a) b = -max a (-b) := by
    rcases le_total a (-b) with h | h
    · rw [max_eq_right h, min_eq_right (by linarith)]
      ring
    · rw [max_eq_left h, min_eq_left (by linarith)]
  simp only [kernelSubtract, kernelUnion]
  rw [e1, e2]
  ring

theorem isSubtractJoin_kernel {φ : ℝ → ℝ} (hφ : IsBlendKernel φ) {k : ℝ} (hk : 0 < k) :
    IsSubtractJoin k (kernelSubtract φ k) := by
  have e : kernelSubtract φ k = fun a b => -kernelUnion φ k (-a) b := by
    funext a b
    exact kernelSubtract_eq φ k a b
  rw [e]
  exact (isUnionJoin_kernel hφ hk).toSubtract

/-! ## Quadratic, cubic and tight -/

theorem isBlendKernel_quad : IsBlendKernel (fun x => x ^ 2 / 4) where
  zero := by norm_num
  mono := fun x y hx hxy _ => by
    show x ^ 2 / 4 ≤ y ^ 2 / 4
    have := pow_le_pow_left₀ hx hxy 2
    linarith
  lip := fun x y _ hxy hy => by
    show y ^ 2 / 4 - x ^ 2 / 4 ≤ y - x
    nlinarith [mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0 : ℝ) ≤ 2 - (x + y))]
  le_one := by norm_num

/-- The quadratic kernel is `op_smooth_union`, so this file and
`SmoothJoin.lean` speak about the same function. -/
theorem kernelUnion_quad (k a b : ℝ) :
    kernelUnion (fun x => x ^ 2 / 4) k a b = smoothUnion2 k a b := by
  simp only [kernelUnion, blendFrac, smoothUnion2]
  ring

/-- `op_cubic_union`: `min a b − h³·k/6`. -/
noncomputable def cubicUnion (k a b : ℝ) : ℝ := min a b - (max (k - |a - b|) 0 / k) ^ 3 * k / 6

/-- `op_tight_union`: `min a b − h⁸·k/16`. -/
noncomputable def tightUnion (k a b : ℝ) : ℝ :=
  min a b - (max (k - |a - b|) 0 / k) ^ 8 * k * (1 / 16)

theorem isBlendKernel_cubic : IsBlendKernel (fun x => x ^ 3 / 6) where
  zero := by norm_num
  mono := fun x y hx hxy _ => by
    show x ^ 3 / 6 ≤ y ^ 3 / 6
    have := pow_le_pow_left₀ hx hxy 3
    linarith
  lip := fun x y hx hxy hy => by
    show y ^ 3 / 6 - x ^ 3 / 6 ≤ y - x
    have hy0 : 0 ≤ y := hx.trans hxy
    have hx1 : x ≤ 1 := hxy.trans hy
    have h1 : y ^ 2 ≤ 1 := by nlinarith [mul_nonneg hy0 (sub_nonneg.mpr hy)]
    have h2 : x ^ 2 ≤ 1 := by nlinarith [mul_nonneg hx (sub_nonneg.mpr hx1)]
    have h3 : x * y ≤ 1 := by nlinarith [mul_nonneg hx (sub_nonneg.mpr hy)]
    nlinarith [mul_nonneg (sub_nonneg.mpr hxy)
      (by linarith : (0 : ℝ) ≤ 3 - (y ^ 2 + x * y + x ^ 2))]
  le_one := by norm_num

theorem sq_sub_sq_le {x y : ℝ} (hxy : x ≤ y) (hy : y ≤ 1) :
    y ^ 2 - x ^ 2 ≤ 2 * (y - x) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0 : ℝ) ≤ 2 - (x + y))]

theorem sq_le_one_of_mem {y : ℝ} (hy0 : 0 ≤ y) (hy : y ≤ 1) : y ^ 2 ≤ 1 := by
  nlinarith [mul_nonneg hy0 (sub_nonneg.mpr hy)]

theorem isBlendKernel_tight : IsBlendKernel (fun x => x ^ 8 / 16) where
  zero := by norm_num
  mono := fun x y hx hxy _ => by
    show x ^ 8 / 16 ≤ y ^ 8 / 16
    have := pow_le_pow_left₀ hx hxy 8
    linarith
  lip := fun x y hx hxy hy => by
    show y ^ 8 / 16 - x ^ 8 / 16 ≤ y - x
    have hy0 : 0 ≤ y := hx.trans hxy
    have a1 := sq_sub_sq_le hxy hy
    have x2 : 0 ≤ x ^ 2 := sq_nonneg x
    have xy2 : x ^ 2 ≤ y ^ 2 := pow_le_pow_left₀ hx hxy 2
    have y2 : y ^ 2 ≤ 1 := sq_le_one_of_mem hy0 hy
    have a2 := sq_sub_sq_le xy2 y2
    have xy4 : (x ^ 2) ^ 2 ≤ (y ^ 2) ^ 2 := pow_le_pow_left₀ x2 xy2 2
    have y4 : (y ^ 2) ^ 2 ≤ 1 := sq_le_one_of_mem (x2.trans xy2) y2
    have a3 := sq_sub_sq_le xy4 y4
    have e : y ^ 8 - x ^ 8 = ((y ^ 2) ^ 2) ^ 2 - ((x ^ 2) ^ 2) ^ 2 := by ring
    linarith
  le_one := by norm_num

theorem cubicUnion_eq (k a b : ℝ) :
    cubicUnion k a b = kernelUnion (fun x => x ^ 3 / 6) k a b := by
  simp only [cubicUnion, kernelUnion, blendFrac]
  ring

theorem tightUnion_eq (k a b : ℝ) :
    tightUnion k a b = kernelUnion (fun x => x ^ 8 / 16) k a b := by
  simp only [tightUnion, kernelUnion, blendFrac]
  ring

/-- **The cubic Union meets the prune's union contract.** -/
theorem isUnionJoin_cubicUnion {k : ℝ} (hk : 0 < k) : IsUnionJoin k (cubicUnion k) := by
  have e : cubicUnion k = kernelUnion (fun x => x ^ 3 / 6) k := by
    funext a b
    exact cubicUnion_eq k a b
  rw [e]
  exact isUnionJoin_kernel isBlendKernel_cubic hk

/-- **The cubic drop bound `k/6`** (`smooth_union_drop_bound`). -/
theorem cubicUnion_drop {k : ℝ} (hk : 0 < k) (a b : ℝ) : min a b - k / 6 ≤ cubicUnion k a b := by
  have h : min a b - k * ((1 : ℝ) ^ 3 / 6) ≤ kernelUnion (fun x => x ^ 3 / 6) k a b :=
    kernelUnion_drop isBlendKernel_cubic hk a b
  have e : k * ((1 : ℝ) ^ 3 / 6) = k / 6 := by ring
  rw [e] at h
  rw [cubicUnion_eq]
  exact h

/-- **The tight Union meets the prune's union contract.** -/
theorem isUnionJoin_tightUnion {k : ℝ} (hk : 0 < k) : IsUnionJoin k (tightUnion k) := by
  have e : tightUnion k = kernelUnion (fun x => x ^ 8 / 16) k := by
    funext a b
    exact tightUnion_eq k a b
  rw [e]
  exact isUnionJoin_kernel isBlendKernel_tight hk

/-- **The tight drop bound `k/16`** (`smooth_union_drop_bound`). -/
theorem tightUnion_drop {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    min a b - k / 16 ≤ tightUnion k a b := by
  have h : min a b - k * ((1 : ℝ) ^ 8 / 16) ≤ kernelUnion (fun x => x ^ 8 / 16) k a b :=
    kernelUnion_drop isBlendKernel_tight hk a b
  have e : k * ((1 : ℝ) ^ 8 / 16) = k / 16 := by ring
  rw [e] at h
  rw [tightUnion_eq]
  exact h

/-! ## Sharp -/

/-- `op_sharp_union`: outside the window the nearer input; inside it
`mix(b, a, hp) − k·hp·(1 − hp)` with `hp` the smoothstep of
`h = clamp(1/2 + (b − a)/(2k), 0, 1)`. -/
noncomputable def sharpUnion (k a b : ℝ) : ℝ :=
  if k ≤ b - a then a
  else if k ≤ a - b then b
  else
    b * (1 - smoothstep (windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / k)))
      + a * smoothstep (windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / k))
      - k * smoothstep (windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / k))
        * (1 - smoothstep (windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / k)))

/-- The sharp profile's kernel: `σ·(x − σ)` with `σ = smoothstep(x/2)`. -/
noncomputable def sharpKernel (x : ℝ) : ℝ := (12 * x ^ 3 - 13 * x ^ 4 + 6 * x ^ 5 - x ^ 6) / 16

/-- Inside the window the clamp does nothing. -/
theorem clamp_inside {r a b : ℝ} (hr : 0 < r) (h1 : b - a < r) (h2 : a - b < r) :
    windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / r) = 1 / 2 + 1 / 2 * (b - a) / r := by
  have e : 1 / 2 + 1 / 2 * (b - a) / r = 1 / 2 + (b - a) / r / 2 := by ring
  have u : (b - a) / r < 1 := by
    rw [div_lt_one hr]
    exact h1
  have l : -1 < (b - a) / r := by
    rw [lt_div_iff₀ hr]
    linarith
  simp only [windowClamp]
  rw [min_eq_left (by rw [e]; linarith), max_eq_right (by rw [e]; linarith)]

/-- **`op_sharp_union` is the kernel profile of `sharpKernel`.** -/
theorem sharpUnion_eq {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    sharpUnion k a b = kernelUnion sharpKernel k a b := by
  have hk' : k ≠ 0 := hk.ne'
  unfold sharpUnion
  split_ifs with h1 h2
  · have e3 : |a - b| = b - a := by
      rw [abs_of_nonpos (by linarith)]
      ring
    have e4 : blendFrac k (b - a) = 0 := by
      unfold blendFrac
      rw [max_eq_right (by linarith), zero_div]
    simp only [kernelUnion, e3, e4, min_eq_left (by linarith : a ≤ b)]
    simp [sharpKernel]
  · have e3 : |a - b| = a - b := abs_of_nonneg (by linarith)
    have e4 : blendFrac k (a - b) = 0 := by
      unfold blendFrac
      rw [max_eq_right (by linarith), zero_div]
    simp only [kernelUnion, e3, e4, min_eq_right (by linarith : b ≤ a)]
    simp [sharpKernel]
  · rw [not_le] at h1 h2
    rw [clamp_inside hk h1 h2]
    rcases le_total a b with hab | hab
    · have e3 : |a - b| = b - a := by
        rw [abs_of_nonpos (by linarith)]
        ring
      have e4 : blendFrac k (b - a) = (k - (b - a)) / k := by
        unfold blendFrac
        rw [max_eq_left (by linarith)]
      simp only [kernelUnion, e3, e4, min_eq_left hab, smoothstep, sharpKernel]
      field_simp
      ring
    · have e3 : |a - b| = a - b := abs_of_nonneg (by linarith)
      have e4 : blendFrac k (a - b) = (k - (a - b)) / k := by
        unfold blendFrac
        rw [max_eq_left (by linarith)]
      simp only [kernelUnion, e3, e4, min_eq_right hab, smoothstep, sharpKernel]
      field_simp
      ring

theorem sharpKernel_hasDerivAt (x : ℝ) :
    HasDerivAt sharpKernel ((36 * x ^ 2 - 52 * x ^ 3 + 30 * x ^ 4 - 6 * x ^ 5) / 16) x := by
  have h := ((((hasDerivAt_pow 3 x).const_mul 12).sub ((hasDerivAt_pow 4 x).const_mul 13)).add
    ((hasDerivAt_pow 5 x).const_mul 6)).sub (hasDerivAt_pow 6 x)
  have h2 := (h.div_const 16).congr_deriv
    (show _ = (36 * x ^ 2 - 52 * x ^ 3 + 30 * x ^ 4 - 6 * x ^ 5) / 16 by
      norm_num
      ring)
  exact h2

/-- The kernel's slope is `x²·(4 + (1 − x)·(3(x − 2)² + 2))/8`, never negative
on `[0, 1]`. -/
theorem sharpKernel_monotoneOn : MonotoneOn sharpKernel (Set.Icc 0 1) := by
  apply monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
  · exact fun x _ => (sharpKernel_hasDerivAt x).continuousAt.continuousWithinAt
  · exact fun x _ => (sharpKernel_hasDerivAt x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    obtain ⟨h0, h1⟩ := hx
    rw [(sharpKernel_hasDerivAt x).deriv]
    have e : (36 * x ^ 2 - 52 * x ^ 3 + 30 * x ^ 4 - 6 * x ^ 5) / 16
        = x ^ 2 * (4 + (1 - x) * (3 * (x - 2) ^ 2 + 2)) / 8 := by ring
    rw [e]
    have p : 0 ≤ (1 - x) * (3 * (x - 2) ^ 2 + 2) :=
      mul_nonneg (by linarith) (by nlinarith [sq_nonneg (x - 2)])
    exact div_nonneg (mul_nonneg (sq_nonneg x) (by linarith)) (by norm_num)

/-- `x − sharpKernel x` has slope
`(4 + (1 − x)·(3 + (1 − x)²·(1 + 6x − 3x²)))/8`, never negative on `[0, 1]`:
the kernel rises no faster than `x`. -/
theorem sub_sharpKernel_monotoneOn : MonotoneOn (fun x => x - sharpKernel x) (Set.Icc 0 1) := by
  have hd : ∀ x : ℝ, HasDerivAt (fun x => x - sharpKernel x)
      (1 - (36 * x ^ 2 - 52 * x ^ 3 + 30 * x ^ 4 - 6 * x ^ 5) / 16) x :=
    fun x => (hasDerivAt_id' x).sub (sharpKernel_hasDerivAt x)
  apply monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
  · exact fun x _ => (hd x).continuousAt.continuousWithinAt
  · exact fun x _ => (hd x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    obtain ⟨h0, h1⟩ := hx
    rw [(hd x).deriv]
    have e : 1 - (36 * x ^ 2 - 52 * x ^ 3 + 30 * x ^ 4 - 6 * x ^ 5) / 16
        = (4 + (1 - x) * (3 + (1 - x) ^ 2 * (1 + 6 * x - 3 * x ^ 2))) / 8 := by ring
    rw [e]
    have q : 0 ≤ 1 + 6 * x - 3 * x ^ 2 := by nlinarith [mul_nonneg h0.le (sub_nonneg.mpr h1.le)]
    have p : 0 ≤ (1 - x) * (3 + (1 - x) ^ 2 * (1 + 6 * x - 3 * x ^ 2)) :=
      mul_nonneg (by linarith) (by nlinarith [mul_nonneg (sq_nonneg (1 - x)) q])
    exact div_nonneg (by linarith) (by norm_num)

theorem isBlendKernel_sharp : IsBlendKernel sharpKernel where
  zero := by simp [sharpKernel]
  mono := fun x y hx hxy hy =>
    sharpKernel_monotoneOn ⟨hx, hxy.trans hy⟩ ⟨hx.trans hxy, hy⟩ hxy
  lip := fun x y hx hxy hy => by
    have h := sub_sharpKernel_monotoneOn ⟨hx, hxy.trans hy⟩ ⟨hx.trans hxy, hy⟩ hxy
    have h' : x - sharpKernel x ≤ y - sharpKernel y := h
    linarith
  le_one := by
    simp only [sharpKernel]
    norm_num

/-- **The sharp Union meets the prune's union contract.** -/
theorem isUnionJoin_sharpUnion {k : ℝ} (hk : 0 < k) : IsUnionJoin k (sharpUnion k) := by
  have e : sharpUnion k = kernelUnion sharpKernel k := by
    funext a b
    exact sharpUnion_eq hk a b
  rw [e]
  exact isUnionJoin_kernel isBlendKernel_sharp hk

/-- **The sharp drop bound `k/4`** (`smooth_union_drop_bound`). -/
theorem sharpUnion_drop {k : ℝ} (hk : 0 < k) (a b : ℝ) : min a b - k / 4 ≤ sharpUnion k a b := by
  have h := kernelUnion_drop isBlendKernel_sharp hk a b
  have e : sharpKernel 1 = 1 / 4 := by
    simp only [sharpKernel]
    norm_num
  rw [e] at h
  rw [sharpUnion_eq hk]
  linarith

/-! ## Chamfer -/

/-- `op_chamfer_union`: the two faces and the 45 degree bevel between them. -/
noncomputable def chamferUnion (k a b : ℝ) : ℝ := min (min a b) ((a + b - k) * (1 / 2))

/-- `op_chamfer_subtract`. -/
noncomputable def chamferSubtract (k a b : ℝ) : ℝ := max (max a (-b)) ((a - b + k) * (1 / 2))

theorem chamferUnion_mono (k : ℝ) (a a' b b' : ℝ) (ha : a ≤ a') (hb : b ≤ b') :
    chamferUnion k a b ≤ chamferUnion k a' b' :=
  min_le_min (min_le_min ha hb) (by linarith)

theorem chamferUnion_shift (k a b δ : ℝ) :
    chamferUnion k (a + δ) (b + δ) = chamferUnion k a b + δ := by
  have e : (a + δ + (b + δ) - k) * (1 / 2) = (a + b - k) * (1 / 2) + δ := by ring
  simp only [chamferUnion, e, min_add_add_right]

/-- **The chamfer drop bound `k/2`** (`smooth_union_drop_bound`). -/
theorem chamferUnion_drop {k : ℝ} (hk : 0 < k) (a b : ℝ) :
    min a b - k / 2 ≤ chamferUnion k a b := by
  refine le_min (by linarith) ?_
  rcases le_total a b with h | h
  · rw [min_eq_left h]
    linarith
  · rw [min_eq_right h]
    linarith

/-- **The chamfer Union meets the prune's union contract.** -/
theorem isUnionJoin_chamferUnion {k : ℝ} (hk : 0 < k) : IsUnionJoin k (chamferUnion k) where
  nonexp := nonexp_of_mono_shift (chamferUnion_mono k) (chamferUnion_shift k)
  le_min := fun a b => min_le_left _ _
  drop := fun a b => by
    have := chamferUnion_drop hk a b
    linarith
  window := fun a b h => by
    simp only [chamferUnion]
    rw [min_eq_left (by linarith : a ≤ b), min_eq_left (by linarith)]

/-- The chamfer Difference is the chamfer Union turned inside out. -/
theorem chamferSubtract_eq (k a b : ℝ) : chamferSubtract k a b = -chamferUnion k (-a) b := by
  simp only [chamferSubtract, chamferUnion]
  rw [← max_neg_neg, ← max_neg_neg, neg_neg]
  congr 1
  ring

theorem isSubtractJoin_chamferSubtract {k : ℝ} (hk : 0 < k) :
    IsSubtractJoin k (chamferSubtract k) := by
  have e : chamferSubtract k = fun a b => -chamferUnion k (-a) b := by
    funext a b
    exact chamferSubtract_eq k a b
  rw [e]
  exact (isUnionJoin_chamferUnion hk).toSubtract

/-! ## Chamfer with a smoothed edge -/

/-- `smin(a, b, r)` of `math_helpers.rs`: outside the band the smaller input,
inside it `mix(b, a, h) − r·h·(1 − h)`. -/
noncomputable def sminPoly (r a b : ℝ) : ℝ :=
  if r ≤ b - a then a
  else if r ≤ a - b then b
  else
    b * (1 - windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / r))
      + a * windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / r)
      - r * windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / r)
        * (1 - windowClamp 1 (1 / 2 + 1 / 2 * (b - a) / r))

/-- **`smin` is the quadratic smooth Union**, written another way. -/
theorem sminPoly_eq {r : ℝ} (hr : 0 < r) (a b : ℝ) : sminPoly r a b = smoothUnion2 r a b := by
  have hr' : r ≠ 0 := hr.ne'
  unfold sminPoly
  split_ifs with h1 h2
  · have e3 : |a - b| = b - a := by
      rw [abs_of_nonpos (by linarith)]
      ring
    simp only [smoothUnion2, e3]
    rw [max_eq_right (by linarith), min_eq_left (by linarith)]
    simp
  · have e3 : |a - b| = a - b := abs_of_nonneg (by linarith)
    simp only [smoothUnion2, e3]
    rw [max_eq_right (by linarith), min_eq_right (by linarith)]
    simp
  · rw [not_le] at h1 h2
    rw [clamp_inside hr h1 h2]
    rcases le_total a b with hab | hab
    · have e3 : |a - b| = b - a := by
        rw [abs_of_nonpos (by linarith)]
        ring
      simp only [smoothUnion2, e3]
      rw [max_eq_left (by linarith), min_eq_left hab]
      field_simp
      ring
    · have e3 : |a - b| = a - b := abs_of_nonneg (by linarith)
      simp only [smoothUnion2, e3]
      rw [max_eq_left (by linarith), min_eq_right hab]
      field_simp
      ring

/-- `op_smooth_chamfer_union`: the faces and the bevel joined by `smin`. -/
noncomputable def smoothChamferUnion (k r a b : ℝ) : ℝ :=
  sminPoly r (min a b) ((a + b - k) * (1 / 2))

/-- **The smoothed chamfer drop bound `k/2 + r/4`** (`smooth_union_drop_bound`). -/
theorem smoothChamferUnion_drop {k r : ℝ} (hk : 0 < k) (hr : 0 < r) (a b : ℝ) :
    min a b - (k / 2 + r / 4) ≤ smoothChamferUnion k r a b := by
  have h1 := smoothUnion2_drop hr (min a b) ((a + b - k) * (1 / 2))
  have h2 : min a b - k / 2 ≤ min (min a b) ((a + b - k) * (1 / 2)) := chamferUnion_drop hk a b
  simp only [smoothChamferUnion, sminPoly_eq hr]
  linarith

/-- **The smoothed chamfer Union meets the prune's union contract** with the
window `k + 2r`, the value of `smooth_boolean_influence_bound`. -/
theorem isUnionJoin_smoothChamferUnion {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    IsUnionJoin (k + 2 * r) (smoothChamferUnion k r) where
  nonexp := fun a a' b b' δ ha hb => by
    simp only [smoothChamferUnion, sminPoly_eq hr]
    refine (isUnionJoin_smoothUnion2 hr).nonexp _ _ _ _ δ (isUnionJoin_min.nonexp a a' b b' δ ha hb) ?_
    obtain ⟨ha1, ha2⟩ := abs_le.mp ha
    obtain ⟨hb1, hb2⟩ := abs_le.mp hb
    rw [abs_le]
    constructor <;> linarith
  le_min := fun a b => by
    simp only [smoothChamferUnion, sminPoly_eq hr]
    exact ((isUnionJoin_smoothUnion2 hr).le_min _ _).trans (min_le_left _ _)
  drop := fun a b => by
    have := smoothChamferUnion_drop hk hr a b
    linarith
  window := fun a b h => by
    simp only [smoothChamferUnion, sminPoly_eq hr]
    rw [min_eq_left (by linarith : a ≤ b)]
    exact (isUnionJoin_smoothUnion2 hr).window a _ (by linarith)

/-! ## Intersections -/

/-- **A Union turned inside out in both inputs is an Intersection.** It moves
no faster than its inputs and lies between the hard maximum and that plus the
window. -/
theorem intersect_of_union {s : ℝ} {J : ℝ → ℝ → ℝ} (h : IsUnionJoin s J) (a a' b b' δ : ℝ)
    (ha : |a - a'| ≤ δ) (hb : |b - b'| ≤ δ) :
    |(-J (-a) (-b)) - (-J (-a') (-b'))| ≤ δ ∧ max a b ≤ -J (-a) (-b)
      ∧ -J (-a) (-b) ≤ max a b + s := by
  have ha' : |(-a) - (-a')| ≤ δ := by
    have e : (-a) - (-a') = -(a - a') := by ring
    rw [e, abs_neg]
    exact ha
  have hb' : |(-b) - (-b')| ≤ δ := by
    have e : (-b) - (-b') = -(b - b') := by ring
    rw [e, abs_neg]
    exact hb
  have h1 := h.nonexp (-a) (-a') (-b) (-b') δ ha' hb'
  have h2 := h.le_min (-a) (-b)
  have h3 := h.drop (-a) (-b)
  rw [min_neg_neg] at h2 h3
  refine ⟨?_, by linarith, by linarith⟩
  have e : (-J (-a) (-b)) - (-J (-a') (-b')) = -(J (-a) (-b) - J (-a') (-b')) := by ring
  rw [e, abs_neg]
  exact h1

/-- The kernel family's Intersection: `max a b + k·φ(h)`, `h` from `|a − b|`. -/
noncomputable def kernelIntersect (φ : ℝ → ℝ) (k a b : ℝ) : ℝ :=
  max a b + k * φ (blendFrac k |a - b|)

theorem kernelIntersect_eq (φ : ℝ → ℝ) (k a b : ℝ) :
    kernelIntersect φ k a b = -kernelUnion φ k (-a) (-b) := by
  have e1 : |(-a) - (-b)| = |a - b| := by
    have e : (-a) - (-b) = -(a - b) := by ring
    rw [e, abs_neg]
  simp only [kernelIntersect, kernelUnion]
  rw [e1, min_neg_neg]
  ring

/-- `op_chamfer_intersect`. -/
noncomputable def chamferIntersect (k a b : ℝ) : ℝ := max (max a b) ((a + b + k) * (1 / 2))

theorem chamferIntersect_eq (k a b : ℝ) :
    chamferIntersect k a b = -chamferUnion k (-a) (-b) := by
  simp only [chamferIntersect, chamferUnion]
  rw [← max_neg_neg, ← max_neg_neg, neg_neg, neg_neg]
  congr 1
  ring

end Chisel
