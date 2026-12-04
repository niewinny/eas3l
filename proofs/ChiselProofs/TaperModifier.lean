import ChiselProofs.StepFactors

/-!
# The Taper modifier

`taperModifierPoint` scales the cross-section along a window of the axis:
`scale = 1 − amount·t` with `t = clamp((z − z₀)/width, 0, 1)`. Inside the
source cylinder (`r ≤ scale·radius`) the cross-section divides by the scale;
outside it the point moves radially by `(1 − scale)·radius`, which meets the
inside branch at the cylinder. `taperModifierW` shrinks the step by

    min(1, 1 − amount) / (1 + |amount|·radius/width).

This file proves that factor safe for every sample, with no condition on where
the content is: images of two points are at most
`(1 + |amount|·radius/width) / min(1, 1 − amount)` times as far apart.

Unlike Twist and Bend, this factor already carries the two lengths that
matter, the radius and the window width, so it holds everywhere.

Not covered: f32, that `radius` and the window are resolved from the content
(`resolve_taper_bounds`), a frame that is not square, the box Taper
(`aux1 > 0.5`), whether a tighter factor exists (the shear bound of `Warp.lean`
would give one).

Code: `eas3l-wgsl/src/wgsl/booleans/warps.wgsl` (`taperModifierPoint`,
`taperModifierW`), `eas3l-wgsl/src/admission.rs` (`OP_TAPER`).
-/

namespace Chisel

/-! ## A map that moves points along their rays -/

/-- Two points of the plane scaled by `c₁` and `c₂`, both between 0 and `L`.
If the scaled radii differ by at most `L` times the radii, the scaled points
are at most `L` times as far apart. -/
theorem radial_sub_le {L c₁ c₂ : ℝ} (w w' : ℂ) (hc₁ : 0 ≤ c₁) (hc₂ : 0 ≤ c₂) (hL₁ : c₁ ≤ L)
    (hL₂ : c₂ ≤ L) (hh : |c₁ * ‖w‖ - c₂ * ‖w'‖| ≤ L * |‖w‖ - ‖w'‖|) :
    ‖c₁ • w - c₂ • w'‖ ≤ L * ‖w - w'‖ := by
  have hL0 : 0 ≤ L := hc₁.trans hL₁
  have e1 : ‖w‖ ^ 2 = w.re * w.re + w.im * w.im := by
    rw [Complex.sq_norm, Complex.normSq_apply]
  have e2 : ‖w'‖ ^ 2 = w'.re * w'.re + w'.im * w'.im := by
    rw [Complex.sq_norm, Complex.normSq_apply]
  have hD : ‖w - w'‖ ^ 2
      = (w.re - w'.re) * (w.re - w'.re) + (w.im - w'.im) * (w.im - w'.im) := by
    rw [Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im]
  have hA : ‖c₁ • w - c₂ • w'‖ ^ 2
      = (c₁ * w.re - c₂ * w'.re) * (c₁ * w.re - c₂ * w'.re)
        + (c₁ * w.im - c₂ * w'.im) * (c₁ * w.im - c₂ * w'.im) := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.sub_im, Complex.smul_re, Complex.smul_im, smul_eq_mul]
  have key : ‖c₁ • w - c₂ • w'‖ ^ 2
      = (c₁ * ‖w‖ - c₂ * ‖w'‖) ^ 2 + c₁ * c₂ * (‖w - w'‖ ^ 2 - (‖w‖ - ‖w'‖) ^ 2) := by
    rw [hA, hD]
    linear_combination (c₁ * c₂ - c₁ ^ 2) * e1 + (c₁ * c₂ - c₂ ^ 2) * e2
  have t1 : (c₁ * ‖w‖ - c₂ * ‖w'‖) ^ 2 ≤ L ^ 2 * (‖w‖ - ‖w'‖) ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg _) hh 2
    rw [sq_abs, mul_pow, sq_abs] at h
    exact h
  have t2 : c₁ * c₂ ≤ L ^ 2 := by
    have := mul_le_mul hL₁ hL₂ hc₂ hL0
    nlinarith
  have t3 : 0 ≤ ‖w - w'‖ ^ 2 - (‖w‖ - ‖w'‖) ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg _) (abs_norm_sub_norm_le w w') 2
    rw [sq_abs] at h
    linarith
  have t4 := mul_le_mul_of_nonneg_right t2 t3
  have hsq : ‖c₁ • w - c₂ • w'‖ ^ 2 ≤ (L * ‖w - w'‖) ^ 2 := by
    rw [key, mul_pow]
    linarith
  by_contra hcon
  rw [not_le] at hcon
  have := mul_self_lt_mul_self (mul_nonneg hL0 (norm_nonneg (w - w'))) hcon
  linarith

/-! ## The scale along the axis -/

/-- `scale = 1 − amount·t`, `t = clamp((z − z₀)/width, 0, 1)`. -/
noncomputable def taperScale (z₀ W a z : ℝ) : ℝ := 1 - a * windowClamp 1 ((z - z₀) / W)

/-- The scale never drops below `min(1, 1 − amount)`. -/
theorem taperScale_ge (z₀ W a z : ℝ) : min 1 (1 - a) ≤ taperScale z₀ W a z := by
  obtain ⟨h0, h1⟩ := windowClamp_mem (zero_le_one : (0 : ℝ) ≤ 1) ((z - z₀) / W)
  simp only [taperScale]
  rcases le_total 0 a with h | h
  · rw [min_eq_right (by linarith)]
    nlinarith [mul_nonneg h (sub_nonneg.mpr h1)]
  · rw [min_eq_left (by linarith)]
    nlinarith [mul_nonneg (neg_nonneg.mpr h) h0]

/-- It changes by at most `|amount|/width` per unit along the axis. -/
theorem taperScale_sub_le {z₀ W a : ℝ} (hW : 0 < W) (z z' : ℝ) :
    |taperScale z₀ W a z - taperScale z₀ W a z'| ≤ |a| / W * |z - z'| := by
  have h := (windowClamp_lip (zero_le_one : (0 : ℝ) ≤ 1) ((z - z₀) / W) ((z' - z₀) / W)).1
  have e0 : (z - z₀) / W - (z' - z₀) / W = (z - z') / W := by ring
  rw [e0, abs_div, abs_of_pos hW] at h
  have e : taperScale z₀ W a z - taperScale z₀ W a z'
      = -a * (windowClamp 1 ((z - z₀) / W) - windowClamp 1 ((z' - z₀) / W)) := by
    simp only [taperScale]
    ring
  rw [e, abs_mul, abs_neg]
  have h2 := mul_le_mul_of_nonneg_left h (abs_nonneg a)
  have e2 : |a| * (|z - z'| / W) = |a| / W * |z - z'| := by ring
  linarith

/-! ## The radial factor -/

/-- `inv` of `taperModifierPoint`: `1/scale` inside the source cylinder,
`1 + (1 − scale)·radius/r` outside it. -/
noncomputable def taperInv (R s r : ℝ) : ℝ := if s * R < r then 1 + (1 - s) * R / r else 1 / s

/-- The radius it sends `r` to: `r/scale` inside, `r + (1 − scale)·radius`
outside. -/
theorem taperInv_mul {R s r : ℝ} (hR : 0 ≤ R) (hs : 0 < s) :
    taperInv R s r * r = if s * R < r then r + (1 - s) * R else r / s := by
  unfold taperInv
  split_ifs with h
  · have hr0 : r ≠ 0 := (lt_of_le_of_lt (mul_nonneg hs.le hR) h).ne'
    rw [add_mul, one_mul, div_mul_cancel₀ _ hr0]
  · ring

/-- The factor lies between 0 and `1/m`, `m` a lower bound of the scale. -/
theorem taperInv_mem {R s r m : ℝ} (hR : 0 ≤ R) (hm : 0 < m) (hm1 : m ≤ 1) (hs : m ≤ s) :
    0 ≤ taperInv R s r ∧ taperInv R s r ≤ 1 / m := by
  have hs0 : 0 < s := lt_of_lt_of_le hm hs
  have hinv : 1 / s ≤ 1 / m := one_div_le_one_div_of_le hm hs
  have hm' : 1 ≤ 1 / m := by
    rw [le_div_iff₀ hm]
    linarith
  unfold taperInv
  split_ifs with h
  · have hr0 : 0 < r := lt_of_le_of_lt (mul_nonneg hs0.le hR) h
    have hq0 : 0 ≤ R / r := div_nonneg hR hr0.le
    have hsq : s * (R / r) < 1 := by
      rw [← mul_div_assoc, div_lt_one hr0]
      exact h
    have e : 1 + (1 - s) * R / r = 1 + (1 - s) * (R / r) := by ring
    rw [e]
    constructor
    · linarith
    · rcases le_total s 1 with hs1 | hs1
      · have hle : 1 + (1 - s) * (R / r) ≤ 1 / s := by
          rw [le_div_iff₀ hs0]
          nlinarith [mul_nonneg (sub_nonneg.mpr hs1) (sub_nonneg.mpr hsq.le)]
        linarith
      · have hle : (1 - s) * (R / r) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (by linarith) hq0
        linarith
  · exact ⟨(one_div_pos.mpr hs0).le, hinv⟩

/-- At one scale, the radius it sends `r` to moves at most `1/m` times as fast
as `r`. -/
theorem taperRadial_lip {R s m : ℝ} (hR : 0 ≤ R) (hm : 0 < m) (hm1 : m ≤ 1) (hs : m ≤ s)
    (r r' : ℝ) : |taperInv R s r * r - taperInv R s r' * r'| ≤ 1 / m * |r - r'| := by
  have hs0 : 0 < s := lt_of_lt_of_le hm hs
  have hinv : 1 / s ≤ 1 / m := one_div_le_one_div_of_le hm hs
  have hm' : 1 ≤ 1 / m := by
    rw [le_div_iff₀ hm]
    linarith
  rw [taperInv_mul hR hs0, taperInv_mul hR hs0]
  split_ifs with h1 h2 h2
  · have e : r + (1 - s) * R - (r' + (1 - s) * R) = r - r' := by ring
    rw [e]
    have := mul_le_mul_of_nonneg_right hm' (abs_nonneg (r - r'))
    linarith
  · rw [not_lt] at h2
    have hA : 0 ≤ r - s * R := by linarith
    have hB : 0 ≤ s * R - r' := by linarith
    have e : r + (1 - s) * R - r' / s = (r - s * R) + 1 / s * (s * R - r') := by
      field_simp
      ring
    have b1 := mul_le_mul_of_nonneg_right hm' hA
    have b2 := mul_le_mul_of_nonneg_right hinv hB
    have hpos : 0 ≤ 1 / s * (s * R - r') := mul_nonneg (one_div_pos.mpr hs0).le hB
    rw [e, abs_of_nonneg (by linarith), abs_of_nonneg (by linarith : (0 : ℝ) ≤ r - r')]
    linarith
  · rw [not_lt] at h1
    have hA : 0 ≤ r' - s * R := by linarith
    have hB : 0 ≤ s * R - r := by linarith
    have e : r / s - (r' + (1 - s) * R) = -((r' - s * R) + 1 / s * (s * R - r)) := by
      field_simp
      ring
    have b1 := mul_le_mul_of_nonneg_right hm' hA
    have b2 := mul_le_mul_of_nonneg_right hinv hB
    have hpos : 0 ≤ 1 / s * (s * R - r) := mul_nonneg (one_div_pos.mpr hs0).le hB
    rw [e, abs_neg, abs_of_nonneg (by linarith), abs_of_nonpos (by linarith : r - r' ≤ 0)]
    linarith
  · have e : r / s - r' / s = 1 / s * (r - r') := by ring
    rw [e, abs_mul, abs_of_pos (one_div_pos.mpr hs0)]
    exact mul_le_mul_of_nonneg_right hinv (abs_nonneg _)

/-- At one radius, two scales `s ≤ s'` send it to radii at most
`radius/m · (s' − s)` apart. -/
theorem taperRadial_scale_lip_of_le {R m s s' r : ℝ} (hR : 0 ≤ R) (hm : 0 < m) (hm1 : m ≤ 1)
    (hs : m ≤ s) (hss : s ≤ s') (hr : 0 ≤ r) :
    |taperInv R s r * r - taperInv R s' r * r| ≤ R / m * (s' - s) := by
  have hs0 : 0 < s := lt_of_lt_of_le hm hs
  have hs0' : 0 < s' := lt_of_lt_of_le hs0 hss
  have hinv' : 1 / s' ≤ 1 / m := one_div_le_one_div_of_le hm (hs.trans hss)
  have hm' : 1 ≤ 1 / m := by
    rw [le_div_iff₀ hm]
    linarith
  have hd : 0 ≤ s' - s := by linarith
  have hRR : s * R ≤ s' * R := mul_le_mul_of_nonneg_right hss hR
  have target : R / m * (s' - s) = 1 / m * (R * (s' - s)) := by ring
  rw [taperInv_mul hR hs0, taperInv_mul hR hs0', target]
  split_ifs with h1 h2 h2
  · have e : r + (1 - s) * R - (r + (1 - s') * R) = R * (s' - s) := by ring
    have hx : 0 ≤ R * (s' - s) := mul_nonneg hR hd
    rw [e, abs_of_nonneg hx]
    have := mul_le_mul_of_nonneg_right hm' hx
    linarith
  · rw [not_lt] at h2
    have hA : 0 ≤ r - s * R := by linarith
    have hB : 0 ≤ s' * R - r := by linarith
    have e : r + (1 - s) * R - r / s' = (r - s * R) + 1 / s' * (s' * R - r) := by
      field_simp
      ring
    have b1 := mul_le_mul_of_nonneg_right hm' hA
    have b2 := mul_le_mul_of_nonneg_right hinv' hB
    have hpos : 0 ≤ 1 / s' * (s' * R - r) := mul_nonneg (one_div_pos.mpr hs0').le hB
    rw [e, abs_of_nonneg (by linarith)]
    have e2 : 1 / m * (R * (s' - s)) = 1 / m * (r - s * R) + 1 / m * (s' * R - r) := by ring
    rw [e2]
    linarith
  · exfalso
    rw [not_lt] at h1
    linarith
  · rw [not_lt] at h1
    have hrs : r / s ≤ R := by
      rw [div_le_iff₀ hs0]
      linarith
    have hrs0 : 0 ≤ r / s := div_nonneg hr hs0.le
    have hX : 0 ≤ (s' - s) * (1 / s') := mul_nonneg hd (one_div_pos.mpr hs0').le
    have e : r / s - r / s' = r / s * ((s' - s) * (1 / s')) := by
      field_simp
    have b1 := mul_le_mul_of_nonneg_right hrs hX
    have b2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hinv' hd) hR
    rw [e, abs_of_nonneg (mul_nonneg hrs0 hX)]
    have e2 : 1 / m * (R * (s' - s)) = R * ((s' - s) * (1 / m)) := by ring
    rw [e2]
    linarith

theorem taperRadial_scale_lip {R m s s' r : ℝ} (hR : 0 ≤ R) (hm : 0 < m) (hm1 : m ≤ 1)
    (hs : m ≤ s) (hs' : m ≤ s') (hr : 0 ≤ r) :
    |taperInv R s r * r - taperInv R s' r * r| ≤ R / m * |s - s'| := by
  rcases le_total s s' with h | h
  · rw [abs_sub_comm s s', abs_of_nonneg (sub_nonneg.mpr h)]
    exact taperRadial_scale_lip_of_le hR hm hm1 hs h hr
  · rw [abs_sub_comm (taperInv R s r * r), abs_of_nonneg (sub_nonneg.mpr h)]
    exact taperRadial_scale_lip_of_le hR hm hm1 hs' h hr

/-- Two cross-section points, each scaled by its own factor. -/
theorem taperPlanar_sub_le {R m s s' : ℝ} (hR : 0 ≤ R) (hm : 0 < m) (hm1 : m ≤ 1) (hs : m ≤ s)
    (hs' : m ≤ s') (w w' : ℂ) :
    ‖taperInv R s ‖w‖ • w - taperInv R s' ‖w'‖ • w'‖ ≤ 1 / m * (‖w - w'‖ + R * |s - s'|) := by
  have e : taperInv R s ‖w‖ • w - taperInv R s' ‖w'‖ • w'
      = (taperInv R s ‖w‖ • w - taperInv R s ‖w'‖ • w')
        + (taperInv R s ‖w'‖ - taperInv R s' ‖w'‖) • w' := by
    rw [sub_smul]
    abel
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have a1 := radial_sub_le w w' (taperInv_mem hR hm hm1 hs).1 (taperInv_mem hR hm hm1 hs).1
    (taperInv_mem hR hm hm1 hs).2 (taperInv_mem hR hm hm1 hs).2
    (taperRadial_lip hR hm hm1 hs ‖w‖ ‖w'‖)
  have a2 : ‖(taperInv R s ‖w'‖ - taperInv R s' ‖w'‖) • w'‖ ≤ R / m * |s - s'| := by
    rw [norm_smul, Real.norm_eq_abs]
    have h := taperRadial_scale_lip hR hm hm1 hs hs' (norm_nonneg w')
    have e2 : taperInv R s ‖w'‖ * ‖w'‖ - taperInv R s' ‖w'‖ * ‖w'‖
        = (taperInv R s ‖w'‖ - taperInv R s' ‖w'‖) * ‖w'‖ := by ring
    rw [e2, abs_mul, abs_of_nonneg (norm_nonneg w')] at h
    exact h
  have e3 : 1 / m * (‖w - w'‖ + R * |s - s'|) = 1 / m * ‖w - w'‖ + R / m * |s - s'| := by ring
  rw [e3]
  linarith

/-! ## The whole map and its factor -/

/-- From a bound on the cross-section's move to a bound on the whole move. -/
theorem taper_combine {i x y c N : ℝ} (hi : 1 ≤ i) (hc : 0 ≤ c) (hN0 : 0 ≤ N)
    (hN : N ≤ i * (x + c * y)) : N ^ 2 + y ^ 2 ≤ ((1 + c) * i) ^ 2 * (x ^ 2 + y ^ 2) := by
  have hN2 := pow_le_pow_left₀ hN0 hN 2
  rw [mul_pow] at hN2
  have hi2 : 1 ≤ i ^ 2 := by nlinarith
  have cs : (x + c * y) ^ 2 ≤ (1 + c) * (x ^ 2 + c * y ^ 2) := by
    nlinarith [mul_nonneg hc (sq_nonneg (x - y))]
  have step := mul_le_mul_of_nonneg_left cs (sq_nonneg i)
  have hK : 0 ≤ (1 + c) * (c * x ^ 2 + y ^ 2) :=
    mul_nonneg (by linarith) (by nlinarith [mul_nonneg hc (sq_nonneg x), sq_nonneg y])
  have hKy : y ^ 2 ≤ (1 + c) * (c * x ^ 2 + y ^ 2) := by
    nlinarith [mul_nonneg hc (sq_nonneg x), mul_nonneg hc (sq_nonneg y),
      mul_nonneg hc (mul_nonneg hc (sq_nonneg x))]
  have hiK := mul_le_mul_of_nonneg_right hi2 hK
  have e : ((1 + c) * i) ^ 2 * (x ^ 2 + y ^ 2)
      = i ^ 2 * ((1 + c) * (x ^ 2 + c * y ^ 2)) + i ^ 2 * ((1 + c) * (c * x ^ 2 + y ^ 2)) := by
    ring
  rw [e]
  linarith

/-- `taperModifierPoint` in the slot's frame: the cross-section `p.1` scaled by
`inv`, the axial coordinate `p.2` kept. -/
noncomputable def taperMod (z₀ W a R : ℝ) (p : ℂ × ℝ) : ℂ × ℝ :=
  (taperInv R (taperScale z₀ W a p.2) ‖p.1‖ • p.1, p.2)

/-- **The Taper modifier's stretch.** Images are at most
`(1 + |amount|·radius/width) / min(1, 1 − amount)` times as far apart. -/
theorem taperMod_dist2_le {z₀ W a R : ℝ} (hW : 0 < W) (ha : a < 1) (hR : 0 ≤ R)
    (p q : ℂ × ℝ) :
    dist2 (taperMod z₀ W a R p) (taperMod z₀ W a R q)
      ≤ ((1 + |a| * R / W) * (1 / min 1 (1 - a))) ^ 2 * dist2 p q := by
  have hm : 0 < min 1 (1 - a) := lt_min one_pos (by linarith)
  have hm1 : min 1 (1 - a) ≤ 1 := min_le_left _ _
  have hi : 1 ≤ 1 / min 1 (1 - a) := by
    rw [le_div_iff₀ hm]
    linarith
  have hc : 0 ≤ |a| * R / W := div_nonneg (mul_nonneg (abs_nonneg a) hR) hW.le
  have h1 := taperPlanar_sub_le hR hm hm1 (taperScale_ge z₀ W a p.2) (taperScale_ge z₀ W a q.2)
    p.1 q.1
  have h2 := taperScale_sub_le (z₀ := z₀) (a := a) hW p.2 q.2
  have h3 : ‖(taperMod z₀ W a R p).1 - (taperMod z₀ W a R q).1‖
      ≤ 1 / min 1 (1 - a) * (‖p.1 - q.1‖ + |a| * R / W * |p.2 - q.2|) := by
    show ‖taperInv R (taperScale z₀ W a p.2) ‖p.1‖ • p.1
        - taperInv R (taperScale z₀ W a q.2) ‖q.1‖ • q.1‖ ≤ _
    refine h1.trans ?_
    have h4 := mul_le_mul_of_nonneg_left h2 hR
    have e : R * (|a| / W * |p.2 - q.2|) = |a| * R / W * |p.2 - q.2| := by ring
    rw [e] at h4
    exact mul_le_mul_of_nonneg_left (by linarith) (one_div_pos.mpr hm).le
  have h5 := taper_combine hi hc (norm_nonneg _) h3
  rw [sq_abs] at h5
  simp only [dist2]
  exact h5

/-- **The Taper modifier's factor is safe.** A step of
`min(1, 1 − amount) / (1 + |amount|·radius/width) · F(taper p)` from any sample
outside stays outside, wherever the content is. -/
theorem taper_modifier_step {F : ℂ × ℝ → ℝ} (hF : ∀ x y, (F x - F y) ^ 2 ≤ dist2 x y)
    {z₀ W a R : ℝ} (hW : 0 < W) (ha : a < 1) (hR : 0 ≤ R) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q)
      < min 1 (1 - a) / (1 + |a| * R / W) * F (taperMod z₀ W a R p)) :
    0 < F (taperMod z₀ W a R q) := by
  have hm : 0 < min 1 (1 - a) := lt_min one_pos (by linarith)
  have hc : 0 ≤ |a| * R / W := div_nonneg (mul_nonneg (abs_nonneg a) hR) hW.le
  have hL : 0 < (1 + |a| * R / W) * (1 / min 1 (1 - a)) :=
    mul_pos (by linarith) (one_div_pos.mpr hm)
  have hS : 0 < ((1 + |a| * R / W) * (1 / min 1 (1 - a))) ^ 2 := pow_pos hL 2
  have h := (hF (taperMod z₀ W a R p) (taperMod z₀ W a R q)).trans
    (taperMod_dist2_le (z₀ := z₀) hW ha hR p q)
  have e : 1 / Real.sqrt (((1 + |a| * R / W) * (1 / min 1 (1 - a))) ^ 2)
      = min 1 (1 - a) / (1 + |a| * R / W) := by
    rw [Real.sqrt_sq hL.le]
    field_simp
  have hq' : Real.sqrt (dist2 p q)
      < 1 / Real.sqrt (((1 + |a| * R / W) * (1 / min 1 (1 - a))) ^ 2)
        * F (taperMod z₀ W a R p) := by
    rw [e]
    exact hq
  exact pos_of_stretch hS h hq'

end Chisel
