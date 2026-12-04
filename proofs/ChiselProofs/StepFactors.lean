import Mathlib.Tactic.Abel
import Mathlib.Tactic.SplitIfs
import ChiselProofs.Warp

/-!
# Safe step factors for Twist, Bend, tapered Elongate and Loft

`Warp.lean` shows the shipped factors overshoot. This file proves what is
safe instead, in the form a fix can use: ONE factor per modifier, built from
a length the compiler can bound.

* Twist: `taper_lipschitz(|k|·R)`, `R` = the content's largest distance from
  the twist axis (`twist_content_radius_step`).
* Bend: `1/(1 + |k|·R)`, `R` measured in the bend plane
  (`bend_content_radius_step`).
* Tapered Elongate: `min(1,k) · taper_lipschitz(|k − 1|·R / (len·min(1,k)))`,
  `R` = the modified content's largest distance from the axis, `len` the
  window length (`elongate_content_radius_step`).
* Loft: `1/(1 + 1.5·D/l)`, `D` = the most the two operand fields differ, `l`
  the chord length (`loft_safe_step`).

"Content" means every point where the field is not positive. Twist and Bend
keep a point's distance from the axis, so `R` can be read off the content
before the modifier, the way `resolve_taper_bounds` does for the Taper
modifier.

Twist and Bend use these factors since the step-factor fix: the compiler
stamps `R` on the op (`eas3l_compile::deform_reach`) and `deformW` reads it.
The tapered Elongate and the Loft are retired from the UI and still carry
their old factors.

Not covered: f32, how the compiler bounds `R` and `D`, sheared frames, the
elongate's other window modes (the proof is for `[0, len]`) and its `1e-4`
scale floor.

Code: `eas3l-wgsl/src/wgsl/mirror.wgsl` (`deformW`),
`booleans/warps.wgsl` (`opElongate`), `texture_helpers/vm.wgsl` (`OP_LOFT`).
-/

namespace Chisel

/-! ## From a stretch bound to a safe step -/

/-- If two field values differ by at most `√S` times a distance `√d`, then a
step shorter than `fp/√S` cannot reach a value that is not positive. -/
theorem pos_of_stretch {S d fp fq : ℝ} (hS : 0 < S) (h : (fp - fq) ^ 2 ≤ S * d)
    (hq : Real.sqrt d < 1 / Real.sqrt S * fp) : 0 < fq := by
  have hσ : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS
  have h3 : |fp - fq| ≤ Real.sqrt (S * d) := Real.abs_le_sqrt h
  rw [Real.sqrt_mul hS.le] at h3
  have h4 : fp - fq ≤ Real.sqrt S * Real.sqrt d := (le_abs_self _).trans h3
  have h5 : Real.sqrt S * Real.sqrt d < Real.sqrt S * (1 / Real.sqrt S * fp) :=
    mul_lt_mul_of_pos_left hq hσ
  have h6 : Real.sqrt S * (1 / Real.sqrt S * fp) = fp := by field_simp
  linarith

/-! ## Twist -/

/-- A twist keeps every point's distance from the axis. -/
theorem twist_radius (k : ℝ) (p : ℂ × ℝ) : ‖(twist k p).1‖ = ‖p.1‖ := by
  simp only [twist]
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]

/-- **One factor for the whole twisted shape.** If the content lies within `R`
of the twist axis, then from any sample `p` outside the twisted shape, at any
distance from the axis, a step of `taper_lipschitz(|k|·R) · F(twist p)` stays
outside. -/
theorem twist_content_radius_step {F : ℂ × ℝ → ℝ} (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b)
    {R : ℝ} (hR0 : 0 ≤ R) (hR : ∀ a, F a ≤ 0 → ‖a.1‖ ≤ R) (k : ℝ) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q) < taperLipschitz (|k| * R) * F (twist k p)) :
    0 < F (twist k q) := by
  by_contra hneg
  rw [not_lt] at hneg
  have hr : ‖q.1‖ ≤ R := by
    have h := hR (twist k q) hneg
    rwa [twist_radius] at h
  have hm : 0 ≤ |k| * R := mul_nonneg (abs_nonneg k) hR0
  have hS : 0 < stretch2 (|k| * R) := lt_of_lt_of_le one_pos (one_le_stretch2 hm)
  have h1 := twist_dist2_le k p q hr
  have h2 := hF (twist k p) (twist k q)
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt (stretch2 (|k| * R)) * F (twist k p) := hq
  have hpos := pos_of_stretch hS (h2.trans h1) hq'
  linarith

/-- **And from inside.** A sample inside the twisted shape is itself within `R`
of the axis, so the same factor holds there: every point closer than
`taper_lipschitz(|k|·R) · |F(twist p)|` is inside too. With the theorem above,
the shrunk field never exceeds the distance to the surface, on either side. -/
theorem twist_content_radius_step_inside {F : ℂ × ℝ → ℝ}
    (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b) {R : ℝ} (hR0 : 0 ≤ R)
    (hR : ∀ a, F a ≤ 0 → ‖a.1‖ ≤ R) (k : ℝ) (p q : ℂ × ℝ) (hp : F (twist k p) ≤ 0)
    (hq : Real.sqrt (dist2 p q) < taperLipschitz (|k| * R) * (-F (twist k p))) :
    F (twist k q) < 0 := by
  have hr : ‖p.1‖ ≤ R := by
    have h := hR (twist k p) hp
    rwa [twist_radius] at h
  have hm : 0 ≤ |k| * R := mul_nonneg (abs_nonneg k) hR0
  have hS : 0 < stretch2 (|k| * R) := lt_of_lt_of_le one_pos (one_le_stretch2 hm)
  have hsym : dist2 q p = dist2 p q := by
    simp only [dist2]
    rw [norm_sub_rev]
    ring
  have h1 := twist_dist2_le k q p hr
  rw [hsym] at h1
  have h2 := hF (twist k q) (twist k p)
  have h3 : (-F (twist k p) - -F (twist k q)) ^ 2 ≤ stretch2 (|k| * R) * dist2 p q := by
    have e : (-F (twist k p) - -F (twist k q)) ^ 2
        = (F (twist k q) - F (twist k p)) ^ 2 := by ring
    rw [e]
    exact h2.trans h1
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt (stretch2 (|k| * R)) * (-F (twist k p)) := hq
  have hpos := pos_of_stretch hS h3 hq'
  linarith

/-! ## Bend -/

/-- A bend keeps every point's distance from the bend axis. -/
theorem bend_radius (k : ℝ) (w : ℂ) : ‖bend k w‖ = ‖w‖ := by
  simp only [bend]
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]

/-- The bend in space: the bend plane as one complex number, the third
coordinate untouched. -/
noncomputable def bend3 (k : ℝ) (p : ℂ × ℝ) : ℂ × ℝ := (bend k p.1, p.2)

/-- The bend's stretch in space: at most `1 + |k|·r`, `r` the distance of one
of the two points from the bend axis. -/
theorem bend3_dist2_le (k : ℝ) (p q : ℂ × ℝ) {r : ℝ} (hr : ‖q.1‖ ≤ r) :
    dist2 (bend3 k p) (bend3 k q) ≤ (1 + |k| * r) ^ 2 * dist2 p q := by
  have hk := abs_nonneg k
  have hr0 : 0 ≤ r := (norm_nonneg _).trans hr
  have hkr : |k| * ‖q.1‖ ≤ |k| * r := mul_le_mul_of_nonneg_left hr hk
  have hn := norm_nonneg (p.1 - q.1)
  have h1 := bend_norm_le k p.1 q.1
  have h2 : ‖bend k p.1 - bend k q.1‖ ≤ (1 + |k| * r) * ‖p.1 - q.1‖ := by
    have := mul_le_mul_of_nonneg_right hkr hn
    linarith
  have h3 : ‖bend k p.1 - bend k q.1‖ ^ 2 ≤ ((1 + |k| * r) * ‖p.1 - q.1‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) h2 2
  rw [mul_pow] at h3
  have hL2 : 1 ≤ (1 + |k| * r) ^ 2 := by nlinarith [mul_nonneg hk hr0]
  have h4 := mul_nonneg (sub_nonneg.mpr hL2) (sq_nonneg (p.2 - q.2))
  have e1 : (bend3 k p).1 - (bend3 k q).1 = bend k p.1 - bend k q.1 := rfl
  have e2 : (bend3 k p).2 - (bend3 k q).2 = p.2 - q.2 := rfl
  simp only [dist2]
  rw [e1, e2]
  linarith

/-- **One factor for the whole bent shape.** If the content lies within `R` of
the bend axis, a step of `F(bend p) / (1 + |k|·R)` from any sample outside the
bent shape stays outside. -/
theorem bend_content_radius_step {F : ℂ × ℝ → ℝ} (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b)
    {R : ℝ} (hR0 : 0 ≤ R) (hR : ∀ a, F a ≤ 0 → ‖a.1‖ ≤ R) (k : ℝ) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q) < 1 / (1 + |k| * R) * F (bend3 k p)) :
    0 < F (bend3 k q) := by
  by_contra hneg
  rw [not_lt] at hneg
  have hr : ‖q.1‖ ≤ R := by
    have h := hR (bend3 k q) hneg
    have e : ‖(bend3 k q).1‖ = ‖q.1‖ := bend_radius k q.1
    rwa [e] at h
  have hL : 0 < 1 + |k| * R := by nlinarith [mul_nonneg (abs_nonneg k) hR0]
  have hS : 0 < (1 + |k| * R) ^ 2 := pow_pos hL 2
  have h1 := bend3_dist2_le k p q hr
  have h2 := hF (bend3 k p) (bend3 k q)
  have hsq : Real.sqrt ((1 + |k| * R) ^ 2) = 1 + |k| * R := Real.sqrt_sq hL.le
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt ((1 + |k| * R) ^ 2) * F (bend3 k p) := by
    rw [hsq]
    exact hq
  have hpos := pos_of_stretch hS (h2.trans h1) hq'
  linarith

/-! ## Bend with limits

With limits on, `opBend` reads its angle from the axial coordinate clamped to
`[lo, hi]` (`bendReach`). Clamping never spreads two values apart, so the same
bound and the same factor hold. -/

/-- `opBend` with limits: `w ↦ e^{i·k·clamp(Re w, lo, hi)}·w`. -/
noncomputable def bendLimited (k lo hi : ℝ) (w : ℂ) : ℂ :=
  Complex.exp (((k * min (max w.re lo) hi : ℝ) : ℂ) * Complex.I) * w

/-- A limited bend keeps every point's distance from the bend axis. -/
theorem bendLimited_radius (k lo hi : ℝ) (w : ℂ) : ‖bendLimited k lo hi w‖ = ‖w‖ := by
  simp only [bendLimited]
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]

/-- The limited bend's stretch is at most `1 + |k|·r`, as the unlimited one's. -/
theorem bendLimited_norm_le (k lo hi : ℝ) (w w' : ℂ) :
    ‖bendLimited k lo hi w - bendLimited k lo hi w'‖ ≤ (1 + |k| * ‖w'‖) * ‖w - w'‖ := by
  have h1 := rot_sub_le (k * min (max w.re lo) hi) (k * min (max w'.re lo) hi) w w'
  have hclamp : |min (max w.re lo) hi - min (max w'.re lo) hi| ≤ |w.re - w'.re| := by
    have a := abs_min_sub_min_le_max (max w.re lo) hi (max w'.re lo) hi
    have b := abs_max_sub_max_le_abs w.re w'.re lo
    have e : max |max w.re lo - max w'.re lo| |hi - hi| = |max w.re lo - max w'.re lo| := by
      rw [sub_self, abs_zero]
      exact max_eq_left (abs_nonneg _)
    rw [e] at a
    exact a.trans b
  have h2 : |k * min (max w.re lo) hi - k * min (max w'.re lo) hi| ≤ |k| * ‖w - w'‖ := by
    rw [← mul_sub, abs_mul]
    have h := Complex.abs_re_le_norm (w - w')
    rw [Complex.sub_re] at h
    exact mul_le_mul_of_nonneg_left (hclamp.trans h) (abs_nonneg k)
  have h3 := mul_le_mul_of_nonneg_right h2 (norm_nonneg w')
  simp only [bendLimited]
  linarith

/-- The limited bend in space. -/
noncomputable def bendLimited3 (k lo hi : ℝ) (p : ℂ × ℝ) : ℂ × ℝ :=
  (bendLimited k lo hi p.1, p.2)

/-- **One factor for the whole shape under a limited bend**: the same
`1/(1 + |k|·R)` as without limits. -/
theorem bendLimited_content_radius_step {F : ℂ × ℝ → ℝ}
    (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b) {R : ℝ} (hR0 : 0 ≤ R)
    (hR : ∀ a, F a ≤ 0 → ‖a.1‖ ≤ R) (k lo hi : ℝ) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q) < 1 / (1 + |k| * R) * F (bendLimited3 k lo hi p)) :
    0 < F (bendLimited3 k lo hi q) := by
  by_contra hneg
  rw [not_lt] at hneg
  have hr : ‖q.1‖ ≤ R := by
    have h := hR (bendLimited3 k lo hi q) hneg
    have e : ‖(bendLimited3 k lo hi q).1‖ = ‖q.1‖ := bendLimited_radius k lo hi q.1
    rwa [e] at h
  have hk := abs_nonneg k
  have hkr : |k| * ‖q.1‖ ≤ |k| * R := mul_le_mul_of_nonneg_left hr hk
  have hn := norm_nonneg (p.1 - q.1)
  have hL : 0 < 1 + |k| * R := by nlinarith [mul_nonneg hk hR0]
  have h1 := bendLimited_norm_le k lo hi p.1 q.1
  have h2 : ‖bendLimited k lo hi p.1 - bendLimited k lo hi q.1‖
      ≤ (1 + |k| * R) * ‖p.1 - q.1‖ := by
    have := mul_le_mul_of_nonneg_right hkr hn
    linarith
  have h3 := pow_le_pow_left₀ (norm_nonneg _) h2 2
  rw [mul_pow] at h3
  have hL2 : 1 ≤ (1 + |k| * R) ^ 2 := by nlinarith [mul_nonneg hk hR0]
  have h4 := mul_nonneg (sub_nonneg.mpr hL2) (sq_nonneg (p.2 - q.2))
  have hd : dist2 (bendLimited3 k lo hi p) (bendLimited3 k lo hi q)
      ≤ (1 + |k| * R) ^ 2 * dist2 p q := by
    have e1 : (bendLimited3 k lo hi p).1 - (bendLimited3 k lo hi q).1
        = bendLimited k lo hi p.1 - bendLimited k lo hi q.1 := rfl
    have e2 : (bendLimited3 k lo hi p).2 - (bendLimited3 k lo hi q).2 = p.2 - q.2 := rfl
    simp only [dist2]
    rw [e1, e2]
    linarith
  have hS : 0 < (1 + |k| * R) ^ 2 := pow_pos hL 2
  have hF2 := hF (bendLimited3 k lo hi p) (bendLimited3 k lo hi q)
  have hsq : Real.sqrt ((1 + |k| * R) ^ 2) = 1 + |k| * R := Real.sqrt_sq hL.le
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt ((1 + |k| * R) ^ 2) * F (bendLimited3 k lo hi p) := by
    rw [hsq]
    exact hq
  have hpos := pos_of_stretch hS (hF2.trans hd) hq'
  linarith

/-! ## Tapered Elongate -/

/-- The axial coordinate clamped into the window `[0, len]`. -/
noncomputable def windowClamp (len z : ℝ) : ℝ := max 0 (min z len)

theorem windowClamp_mem {len : ℝ} (hlen : 0 ≤ len) (z : ℝ) :
    0 ≤ windowClamp len z ∧ windowClamp len z ≤ len :=
  ⟨le_max_left _ _, max_le hlen (min_le_right _ _)⟩

/-- Clamping never spreads two values apart, and neither does the part the
clamp leaves over. -/
theorem windowClamp_lip {len : ℝ} (hlen : 0 ≤ len) (z z' : ℝ) :
    |windowClamp len z - windowClamp len z'| ≤ |z - z'| ∧
    |(z - windowClamp len z) - (z' - windowClamp len z')| ≤ |z - z'| := by
  have h1 := le_abs_self (z - z')
  have h2 : -|z - z'| ≤ z - z' := by
    have h := le_abs_self (-(z - z'))
    rw [abs_neg] at h
    linarith
  simp only [windowClamp, min_def, max_def]
  constructor
  · rw [abs_le]
    split_ifs <;> constructor <;> linarith
  · rw [abs_le]
    split_ifs <;> constructor <;> linarith

/-- The cross-section's scale at axial coordinate `z`: `1 + (k − 1)·u/len`. -/
noncomputable def elongateScale (len k z : ℝ) : ℝ :=
  1 + (k - 1) * (windowClamp len z / len)

/-- The scale never drops below `min(1, k)`. -/
theorem elongateScale_ge {len k : ℝ} (hlen : 0 < len) (z : ℝ) :
    min 1 k ≤ elongateScale len k z := by
  obtain ⟨h0, h1⟩ := windowClamp_mem hlen.le z
  have ht0 : 0 ≤ windowClamp len z / len := div_nonneg h0 hlen.le
  have ht1 : windowClamp len z / len ≤ 1 := (div_le_one hlen).mpr h1
  simp only [elongateScale]
  rcases le_total 1 k with h | h
  · rw [min_eq_left h]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) ht0]
  · rw [min_eq_right h]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr ht1)]

/-- The scale changes by at most `|k − 1|/len` per unit along the axis. -/
theorem elongateScale_sub_le {len k : ℝ} (hlen : 0 < len) (z z' : ℝ) :
    |elongateScale len k z - elongateScale len k z'| ≤ |k - 1| / len * |z - z'| := by
  have h := (windowClamp_lip hlen.le z z').1
  have e : elongateScale len k z - elongateScale len k z'
      = (k - 1) / len * (windowClamp len z - windowClamp len z') := by
    simp only [elongateScale]
    ring
  rw [e, abs_mul, abs_div, abs_of_pos hlen]
  exact mul_le_mul_of_nonneg_left h (div_nonneg (abs_nonneg _) hlen.le)

/-- Two cross-sections divided by scales `sp` and `sq`, both at least `σ`, the
scales differing by at most `c·b`, the second point within `r` of the axis. -/
theorem scaled_sub_le {σ sp sq r c b : ℝ} (hσ : 0 < σ) (hsp : σ ≤ sp) (hsq : σ ≤ sq)
    (hdiff : |sp - sq| ≤ c * b) (hc : 0 ≤ c) (hb : 0 ≤ b) (w w' : ℂ) (hr : ‖w'‖ ≤ r) :
    ‖(1 / sp) • w - (1 / sq) • w'‖ ≤ 1 / σ * (‖w - w'‖ + c * r / σ * b) := by
  have hsp0 : 0 < sp := lt_of_lt_of_le hσ hsp
  have hsq0 : 0 < sq := lt_of_lt_of_le hσ hsq
  have hnum : 0 ≤ c * b := mul_nonneg hc hb
  have e : (1 / sp) • w - (1 / sq) • w' = (1 / sp) • (w - w') + (1 / sp - 1 / sq) • w' := by
    rw [smul_sub, sub_smul]
    abel
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_pos (one_div_pos.mpr hsp0)]
  have h1 : 1 / sp ≤ 1 / σ := one_div_le_one_div_of_le hσ hsp
  have h2 : |1 / sp - 1 / sq| ≤ c * b / σ ^ 2 := by
    have e2 : 1 / sp - 1 / sq = (sq - sp) / (sp * sq) := by
      field_simp
    rw [e2, abs_div, abs_of_pos (mul_pos hsp0 hsq0), abs_sub_comm,
      div_le_div_iff₀ (mul_pos hsp0 hsq0) (pow_pos hσ 2)]
    have hden : σ ^ 2 ≤ sp * sq := by nlinarith
    exact mul_le_mul hdiff hden (pow_pos hσ 2).le hnum
  have h3 : 1 / sp * ‖w - w'‖ ≤ 1 / σ * ‖w - w'‖ :=
    mul_le_mul_of_nonneg_right h1 (norm_nonneg _)
  have h4 : |1 / sp - 1 / sq| * ‖w'‖ ≤ c * b / σ ^ 2 * r :=
    mul_le_mul h2 hr (norm_nonneg _) (div_nonneg hnum (pow_pos hσ 2).le)
  have e3 : 1 / σ * (‖w - w'‖ + c * r / σ * b)
      = 1 / σ * ‖w - w'‖ + c * b / σ ^ 2 * r := by
    field_simp
  rw [e3]
  linarith

/-- `opElongate` with the window `[0, len]`: the cross-section `p.1` divides by
the scale, and the axial coordinate keeps what the clamp leaves over. -/
noncomputable def elongate3 (len k : ℝ) (p : ℂ × ℝ) : ℂ × ℝ :=
  ((1 / elongateScale len k p.2) • p.1, p.2 - windowClamp len p.2)

/-- **The tapered Elongate's stretch.** With one of the two points within `r`
of the axis, images are at most `(1/σ)·√(stretch2 m)` times as far apart,
where `σ = min(1, k)` and `m = |k − 1|·r / (len·σ)`. -/
theorem elongate3_dist2_le {len k : ℝ} (hlen : 0 < len) (hk : 0 < k) (p q : ℂ × ℝ) {r : ℝ}
    (hr : ‖q.1‖ ≤ r) :
    dist2 (elongate3 len k p) (elongate3 len k q)
      ≤ (1 / min 1 k) ^ 2 * stretch2 (|k - 1| / len * r / min 1 k) * dist2 p q := by
  have hσ : 0 < min 1 k := lt_min one_pos hk
  have hσ1 : min 1 k ≤ 1 := min_le_left _ _
  have hr0 : 0 ≤ r := (norm_nonneg _).trans hr
  have hc : 0 ≤ |k - 1| / len := div_nonneg (abs_nonneg _) hlen.le
  have hb : 0 ≤ |p.2 - q.2| := abs_nonneg _
  have hm : 0 ≤ |k - 1| / len * r / min 1 k := div_nonneg (mul_nonneg hc hr0) hσ.le
  have h1 := scaled_sub_le hσ (elongateScale_ge hlen p.2) (elongateScale_ge hlen q.2)
    (elongateScale_sub_le hlen p.2 q.2) hc hb p.1 q.1 hr
  have h2 := (windowClamp_lip hlen.le p.2 q.2).2
  have h3 := shear_le hm ‖p.1 - q.1‖ |p.2 - q.2|
  rw [sq_abs] at h3
  have h4 : ‖(elongate3 len k p).1 - (elongate3 len k q).1‖ ^ 2
      ≤ (1 / min 1 k * (‖p.1 - q.1‖ + |k - 1| / len * r / min 1 k * |p.2 - q.2|)) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) h1 2
  rw [mul_pow] at h4
  have h5 : ((elongate3 len k p).2 - (elongate3 len k q).2) ^ 2 ≤ (p.2 - q.2) ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg _) h2 2
    rw [sq_abs, sq_abs] at h
    exact h
  have hinv : 1 ≤ 1 / min 1 k := by
    rw [le_div_iff₀ hσ]
    linarith
  have hinv2 : 1 ≤ (1 / min 1 k) ^ 2 := by nlinarith
  have h6 := mul_le_mul_of_nonneg_left h3 (sq_nonneg (1 / min 1 k))
  have h7 := mul_nonneg (sub_nonneg.mpr hinv2) (sq_nonneg (p.2 - q.2))
  simp only [dist2]
  nlinarith

/-- **One factor for the whole tapered Elongate.** If the modified content
lies within `R` of the axis, a step of
`min(1,k) · taper_lipschitz(|k − 1|·R / (len·min(1,k))) · F(elongate p)` from
any sample outside stays outside. -/
theorem elongate_content_radius_step {F : ℂ × ℝ → ℝ}
    (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b) {len k R : ℝ} (hlen : 0 < len) (hk : 0 < k)
    (hR0 : 0 ≤ R) (hR : ∀ x, F (elongate3 len k x) ≤ 0 → ‖x.1‖ ≤ R) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q)
      < min 1 k * taperLipschitz (|k - 1| / len * R / min 1 k) * F (elongate3 len k p)) :
    0 < F (elongate3 len k q) := by
  by_contra hneg
  rw [not_lt] at hneg
  have hr : ‖q.1‖ ≤ R := hR q hneg
  have hσ : 0 < min 1 k := lt_min one_pos hk
  have hm : 0 ≤ |k - 1| / len * R / min 1 k :=
    div_nonneg (mul_nonneg (div_nonneg (abs_nonneg _) hlen.le) hR0) hσ.le
  have hS0 : 0 < stretch2 (|k - 1| / len * R / min 1 k) :=
    lt_of_lt_of_le one_pos (one_le_stretch2 hm)
  have hI : 0 < (1 / min 1 k) ^ 2 := pow_pos (one_div_pos.mpr hσ) 2
  have hS : 0 < (1 / min 1 k) ^ 2 * stretch2 (|k - 1| / len * R / min 1 k) := mul_pos hI hS0
  have h1 := elongate3_dist2_le hlen hk p q hr
  have h2 := hF (elongate3 len k p) (elongate3 len k q)
  have hroot : 0 < Real.sqrt (stretch2 (|k - 1| / len * R / min 1 k)) := Real.sqrt_pos.mpr hS0
  have hsqrt : Real.sqrt ((1 / min 1 k) ^ 2 * stretch2 (|k - 1| / len * R / min 1 k))
      = 1 / min 1 k * Real.sqrt (stretch2 (|k - 1| / len * R / min 1 k)) := by
    rw [Real.sqrt_mul hI.le, Real.sqrt_sq (one_div_pos.mpr hσ).le]
  have e : 1 / (1 / min 1 k * Real.sqrt (stretch2 (|k - 1| / len * R / min 1 k)))
      = min 1 k * taperLipschitz (|k - 1| / len * R / min 1 k) := by
    simp only [taperLipschitz]
    field_simp
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt ((1 / min 1 k) ^ 2 * stretch2 (|k - 1| / len * R / min 1 k))
        * F (elongate3 len k p) := by
    rw [hsqrt, e]
    exact hq
  have hpos := pos_of_stretch hS (h2.trans h1) hq'
  linarith

/-! ## Loft -/

/-- The smoothstep weight changes at most `3/2` times as fast as its input. -/
theorem smoothstep_lip {t t' : ℝ} (ht : 0 ≤ t ∧ t ≤ 1) (ht' : 0 ≤ t' ∧ t' ≤ 1) :
    |smoothstep t - smoothstep t'| ≤ 3 / 2 * |t - t'| := by
  have e : smoothstep t - smoothstep t'
      = (t - t') * (3 * (t + t') - 2 * (t ^ 2 + t * t' + t' ^ 2)) := by
    simp only [smoothstep]
    ring
  have hf1 : 3 * (t + t') - 2 * (t ^ 2 + t * t' + t' ^ 2) ≤ 3 / 2 := by
    nlinarith [sq_nonneg (t + t' - 1), sq_nonneg (t - 1 / 2), sq_nonneg (t' - 1 / 2)]
  have hf0 : 0 ≤ 3 * (t + t') - 2 * (t ^ 2 + t * t' + t' ^ 2) := by
    nlinarith [mul_nonneg ht.1 (by linarith [ht.2, ht'.2] : (0 : ℝ) ≤ 3 - 2 * t - t'),
      mul_nonneg ht'.1 (by linarith [ht.2, ht'.2] : (0 : ℝ) ≤ 3 - 2 * t' - t)]
  rw [e, abs_mul, abs_of_nonneg hf0, mul_comm]
  exact mul_le_mul_of_nonneg_right hf1 (abs_nonneg _)

/-- The smoothstep weight stays between 0 and 1. -/
theorem smoothstep_mem {t : ℝ} (ht : 0 ≤ t ∧ t ≤ 1) :
    0 ≤ smoothstep t ∧ smoothstep t ≤ 1 := by
  simp only [smoothstep]
  constructor
  · nlinarith [mul_nonneg (mul_nonneg ht.1 ht.1) (by linarith [ht.2] : (0 : ℝ) ≤ 3 - 2 * t)]
  · nlinarith [mul_nonneg
      (mul_nonneg (by linarith [ht.2] : (0 : ℝ) ≤ 1 - t) (by linarith [ht.2] : (0 : ℝ) ≤ 1 - t))
      (by linarith [ht.1] : (0 : ℝ) ≤ 1 + 2 * t)]

section Loft

variable {E : Type*} [PseudoMetricSpace E]

/-- The loft's weight at `p`: smoothstep of the chord position `u p / l`,
clamped to `[0, 1]`. -/
noncomputable def loftWeight (u : E → ℝ) (l : ℝ) (p : E) : ℝ :=
  smoothstep (windowClamp 1 (u p / l))

/-- `OP_LOFT`: the operand fields `a` and `b` mixed by the weight, capped by
the chord's end planes. `u` is the position along the chord. -/
noncomputable def loftField (a b u : E → ℝ) (l : ℝ) (p : E) : ℝ :=
  max ((1 - loftWeight u l p) * a p + loftWeight u l p * b p) (max (-(u p)) (u p - l))

omit [PseudoMetricSpace E] in
theorem loftWeight_mem (u : E → ℝ) (l : ℝ) (p : E) :
    0 ≤ loftWeight u l p ∧ loftWeight u l p ≤ 1 :=
  smoothstep_mem (windowClamp_mem zero_le_one _)

/-- The weight changes by at most `1.5/l` per unit of distance. -/
theorem loftWeight_lip {u : E → ℝ} (hu : OneLip u) {l : ℝ} (hl : 0 < l) (p q : E) :
    |loftWeight u l p - loftWeight u l q| ≤ 3 / 2 / l * dist p q := by
  have hc := (windowClamp_lip (len := 1) zero_le_one (u p / l) (u q / l)).1
  have hs := smoothstep_lip (windowClamp_mem (len := 1) zero_le_one (u p / l))
    (windowClamp_mem (len := 1) zero_le_one (u q / l))
  have hdiv : |u p / l - u q / l| ≤ dist p q / l := by
    rw [← sub_div, abs_div, abs_of_pos hl, div_le_div_iff_of_pos_right hl]
    exact hu p q
  have hs' : |loftWeight u l p - loftWeight u l q|
      ≤ 3 / 2 * |windowClamp 1 (u p / l) - windowClamp 1 (u q / l)| := hs
  have e : 3 / 2 / l * dist p q = 3 / 2 * (dist p q / l) := by ring
  rw [e]
  linarith

/-- **The loft's stretch.** If the operands differ by at most `D` at one of
the two points, the loft field changes by at most `(1 + 1.5·D/l)` times the
distance between them. -/
theorem loftField_lip {a b u : E → ℝ} (ha : OneLip a) (hb : OneLip b) (hu : OneLip u)
    {l D : ℝ} (hl : 0 < l) (hD0 : 0 ≤ D) (p q : E) (hD : |b q - a q| ≤ D) :
    |loftField a b u l p - loftField a b u l q| ≤ (1 + 3 / 2 * D / l) * dist p q := by
  have hd : 0 ≤ dist p q := dist_nonneg
  obtain ⟨hw0, hw1⟩ := loftWeight_mem u l p
  have hw := loftWeight_lip hu hl p q
  obtain ⟨a1, a2⟩ := abs_le.mp (ha p q)
  obtain ⟨b1, b2⟩ := abs_le.mp (hb p q)
  have hscale : 0 ≤ 3 / 2 / l * dist p q :=
    mul_nonneg (div_nonneg (by norm_num) hl.le) hd
  have t2 : |(loftWeight u l p - loftWeight u l q) * (b q - a q)|
      ≤ 3 / 2 / l * dist p q * D := by
    rw [abs_mul]
    exact mul_le_mul hw hD (abs_nonneg _) hscale
  obtain ⟨t2l, t2u⟩ := abs_le.mp t2
  have x1 := mul_le_mul_of_nonneg_left a1 (sub_nonneg.mpr hw1)
  have x2 := mul_le_mul_of_nonneg_left a2 (sub_nonneg.mpr hw1)
  have y1 := mul_le_mul_of_nonneg_left b1 hw0
  have y2 := mul_le_mul_of_nonneg_left b2 hw0
  have hmix : |((1 - loftWeight u l p) * a p + loftWeight u l p * b p)
      - ((1 - loftWeight u l q) * a q + loftWeight u l q * b q)|
      ≤ (1 + 3 / 2 * D / l) * dist p q := by
    have e : ((1 - loftWeight u l p) * a p + loftWeight u l p * b p)
        - ((1 - loftWeight u l q) * a q + loftWeight u l q * b q)
        = (1 - loftWeight u l p) * (a p - a q) + loftWeight u l p * (b p - b q)
          + (loftWeight u l p - loftWeight u l q) * (b q - a q) := by
      ring
    have e' : (1 + 3 / 2 * D / l) * dist p q = dist p q + 3 / 2 / l * dist p q * D := by
      ring
    rw [e, e', abs_le]
    constructor <;> linarith
  have hcap : |max (-(u p)) (u p - l) - max (-(u q)) (u q - l)| ≤ dist p q := by
    refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le ?_ ?_)
    · have e : -(u p) - -(u q) = -(u p - u q) := by ring
      rw [e, abs_neg]
      exact hu p q
    · have e : u p - l - (u q - l) = u p - u q := by ring
      rw [e]
      exact hu p q
  have hL : dist p q ≤ (1 + 3 / 2 * D / l) * dist p q := by
    have := mul_nonneg (div_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 2) hD0) hl.le) hd
    linarith
  simp only [loftField]
  exact (abs_max_sub_max_le_max _ _ _ _).trans (max_le hmix (hcap.trans hL))

/-- **A safe loft factor.** If the two operand fields never differ by more
than `D`, a step of `loft(p) / (1 + 1.5·D/l)` from a sample outside stays
outside. -/
theorem loft_safe_step {a b u : E → ℝ} (ha : OneLip a) (hb : OneLip b) (hu : OneLip u)
    {l D : ℝ} (hl : 0 < l) (hD0 : 0 ≤ D) (hD : ∀ x, |b x - a x| ≤ D) (p q : E)
    (hq : (1 + 3 / 2 * D / l) * dist p q < loftField a b u l p) :
    0 < loftField a b u l q := by
  have h := (abs_le.mp (loftField_lip ha hb hu hl hD0 p q (hD q))).2
  linarith

end Loft

end Chisel
