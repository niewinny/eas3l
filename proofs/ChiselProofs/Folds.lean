import ChiselProofs.StepFactors

/-!
# Maps that need no step factor

`deformW` passes `w` through unchanged for Revolve and for an untapered
Elongate, and the bake prune treats a mirror fold as non-stretching. The code
comments give the reasons ("radial isometry + plane slice", "per-axis clamp
subtraction is non-expansive", "abs/smoothAbs, both 1-Lipschitz"). This file
proves them.

Not covered: f32, sheared frames (the prune checks a mirror's frame at run
time), the Elongate's other window modes.

Code: `eas3l-wgsl/src/wgsl/booleans/warps.wgsl` (`opRevolve`,
`opElongate`), `eas3l-wgsl/src/wgsl/mirror.wgsl` (`smoothAbs`,
`applyPrimMirror`, `deformW`).
-/

namespace Chisel

/-! ## Revolve -/

/-- `opRevolve` about Z, as a point of the profile plane: the distance from
the axis less the offset `c`, and the axial coordinate. -/
noncomputable def revolve (c : ℝ) (p : ℂ × ℝ) : ℝ × ℝ := (‖p.1‖ - c, p.2)

/-- **Revolve never spreads two points apart**, so the revolved field needs no
step factor. -/
theorem revolve_dist2_le (c : ℝ) (p q : ℂ × ℝ) :
    ((revolve c p).1 - (revolve c q).1) ^ 2 + ((revolve c p).2 - (revolve c q).2) ^ 2
      ≤ dist2 p q := by
  have h := abs_norm_sub_norm_le p.1 q.1
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs] at h2
  simp only [revolve, dist2]
  nlinarith

/-! ## Untapered Elongate -/

/-- `opElongate` without taper, window `[0, len]`: the cross-section is kept
and the axial coordinate loses its clamped part. -/
noncomputable def elongatePlain (len : ℝ) (p : ℂ × ℝ) : ℂ × ℝ :=
  (p.1, p.2 - windowClamp len p.2)

/-- **An untapered Elongate never spreads two points apart.** -/
theorem elongatePlain_dist2_le {len : ℝ} (hlen : 0 ≤ len) (p q : ℂ × ℝ) :
    dist2 (elongatePlain len p) (elongatePlain len q) ≤ dist2 p q := by
  have h := (windowClamp_lip hlen p.2 q.2).2
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs, sq_abs] at h2
  simp only [dist2, elongatePlain]
  linarith

/-! ## The mirror's smooth fold -/

/-- `smoothAbs(x, k)`: `mix(x, −x, h) + k·h·(1 − h)` with
`h = clamp(1/2 − x/k, 0, 1)`. -/
noncomputable def smoothAbs (k x : ℝ) : ℝ :=
  x * (1 - 2 * windowClamp 1 (1 / 2 - x / k))
    + k * windowClamp 1 (1 / 2 - x / k) * (1 - windowClamp 1 (1 / 2 - x / k))

/-- Right of the fillet the fold is `x`. -/
theorem smoothAbs_right {k x : ℝ} (hk : 0 < k) (hx : k / 2 ≤ x) : smoothAbs k x = x := by
  have h1 : 1 / 2 ≤ x / k := by
    rw [le_div_iff₀ hk]
    linarith
  have hc : windowClamp 1 (1 / 2 - x / k) = 0 := by
    simp only [windowClamp]
    rw [min_eq_left (by linarith), max_eq_left (by linarith)]
  simp only [smoothAbs, hc]
  ring

/-- Left of the fillet the fold is `−x`. -/
theorem smoothAbs_left {k x : ℝ} (hk : 0 < k) (hx : x ≤ -(k / 2)) : smoothAbs k x = -x := by
  have h1 : x / k ≤ -(1 / 2) := by
    rw [div_le_iff₀ hk]
    linarith
  have hc : windowClamp 1 (1 / 2 - x / k) = 1 := by
    simp only [windowClamp]
    rw [min_eq_right (by linarith), max_eq_right (by norm_num)]
  simp only [smoothAbs, hc]
  ring

/-- Inside the fillet the fold is the parabola `x²/k + k/4`. -/
theorem smoothAbs_mid {k x : ℝ} (hk : 0 < k) (h1 : -(k / 2) ≤ x) (h2 : x ≤ k / 2) :
    smoothAbs k x = x ^ 2 / k + k / 4 := by
  have a1 : x / k ≤ 1 / 2 := by
    rw [div_le_iff₀ hk]
    linarith
  have a2 : -(1 / 2) ≤ x / k := by
    rw [le_div_iff₀ hk]
    linarith
  have hc : windowClamp 1 (1 / 2 - x / k) = 1 / 2 - x / k := by
    simp only [windowClamp]
    rw [min_eq_left (by linarith), max_eq_right (by linarith)]
  simp only [smoothAbs, hc]
  field_simp
  ring

/-- Facts about the parabola on the fillet: it lies above `|x|` and below `k/2`. -/
theorem fillet_bounds {k x : ℝ} (hk : 0 < k) (h1 : -(k / 2) ≤ x) (h2 : x ≤ k / 2) :
    x ≤ x ^ 2 / k + k / 4 ∧ -x ≤ x ^ 2 / k + k / 4 ∧ x ^ 2 / k + k / 4 ≤ k / 2 := by
  have e1 : x ^ 2 / k + k / 4 - x = (x - k / 2) ^ 2 / k := by
    field_simp
    ring
  have e2 : x ^ 2 / k + k / 4 + x = (x + k / 2) ^ 2 / k := by
    field_simp
    ring
  have p1 : 0 ≤ (x - k / 2) ^ 2 / k := div_nonneg (sq_nonneg _) hk.le
  have p2 : 0 ≤ (x + k / 2) ^ 2 / k := div_nonneg (sq_nonneg _) hk.le
  have p3 : x ^ 2 / k ≤ k / 4 := by
    rw [div_le_iff₀ hk]
    nlinarith [mul_nonneg (sub_nonneg.mpr h2) (by linarith : (0 : ℝ) ≤ x + k / 2)]
  refine ⟨by linarith, by linarith, by linarith⟩

/-- Two points on the fillet: the parabola rises no faster than `x`. -/
theorem fillet_slope {k x y : ℝ} (hk : 0 < k) (hx1 : -(k / 2) ≤ x) (hxy : x ≤ y)
    (hy2 : y ≤ k / 2) :
    |(x ^ 2 / k + k / 4) - (y ^ 2 / k + k / 4)| ≤ y - x := by
  have e : (x ^ 2 / k + k / 4) - (y ^ 2 / k + k / 4) = (x - y) * (x + y) / k := by
    field_simp
    ring
  rw [e, abs_le]
  constructor
  · rw [le_div_iff₀ hk]
    nlinarith [mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0 : ℝ) ≤ k - (x + y))]
  · rw [div_le_iff₀ hk]
    nlinarith [mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0 : ℝ) ≤ k + (x + y))]

/-- The fold for two ordered inputs. -/
theorem smoothAbs_lip_of_le {k x y : ℝ} (hk : 0 < k) (hxy : x ≤ y) :
    |smoothAbs k x - smoothAbs k y| ≤ y - x := by
  rcases le_total x (-(k / 2)) with hxL | hxL
  · rw [smoothAbs_left hk hxL]
    rcases le_total y (-(k / 2)) with hyL | hyL
    · rw [smoothAbs_left hk hyL, abs_le]
      constructor <;> linarith
    · rcases le_total y (k / 2) with hyM | hyR
      · rw [smoothAbs_mid hk hyL hyM, abs_le]
        obtain ⟨b1, b2, b3⟩ := fillet_bounds hk hyL hyM
        constructor <;> linarith
      · rw [smoothAbs_right hk hyR, abs_le]
        constructor <;> linarith
  · rcases le_total x (k / 2) with hxM | hxR
    · rw [smoothAbs_mid hk hxL hxM]
      obtain ⟨a1, a2, a3⟩ := fillet_bounds hk hxL hxM
      rcases le_total y (k / 2) with hyM | hyR
      · rw [smoothAbs_mid hk (hxL.trans hxy) hyM]
        exact fillet_slope hk hxL hxy hyM
      · rw [smoothAbs_right hk hyR, abs_le]
        constructor <;> linarith
    · rw [smoothAbs_right hk hxR, smoothAbs_right hk (hxR.trans hxy), abs_le]
      constructor <;> linarith

/-- **The mirror's smooth fold never spreads two values apart.** -/
theorem smoothAbs_lip {k : ℝ} (hk : 0 < k) (x y : ℝ) :
    |smoothAbs k x - smoothAbs k y| ≤ |x - y| := by
  rcases le_total x y with h | h
  · have := smoothAbs_lip_of_le hk h
    rw [abs_sub_comm x y, abs_of_nonneg (sub_nonneg.mpr h)]
    exact this
  · have := smoothAbs_lip_of_le hk h
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr h)]
    exact this

/-- The hard fold `|x|` never spreads two values apart either. -/
theorem abs_fold_lip (x y : ℝ) : |abs x - abs y| ≤ |x - y| :=
  abs_abs_sub_abs_le_abs_sub x y

end Chisel
