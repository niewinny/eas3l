import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import ChiselProofs.Basic

/-!
# Step factors for Twist, Bend and the tapered extrusion

A warp reads a shape's field at a moved point, which stretches the field: it
can change faster than distance. The VM carries a shrink factor `w` and
multiplies the field by it once, so the marcher's step stays safe. For that
`w` times the warp's stretch must be at most 1 (`pos_within_scaled_step`).

Shipped factors (`deformW` in `mirror.wgsl`, `taper_lipschitz` in
`primitives.rs`):

* tapered extrusion: `1/√(1 + m²/2 + m·√(1 + m²/4))`. Proven exact below.
* Twist and Bend: `1/(1 + |k|)`, with `k` in radians per unit length.

What this file finds for Twist and Bend: the stretch is not `1 + |k|`. It
depends on `|k|` TIMES THE DISTANCE `r` FROM THE AXIS. For Twist it is exactly
the taper's formula at `m = |k|·r`. So the shipped factor

* is safe only within `(2 + |k|)/(1 + |k|)` units of the twist axis (between 1
  and 2 units), and one unit of the bend axis;
* provably overshoots beyond: `twist_shipped_step_overshoots` is a concrete
  surface point inside the shipped step;
* is shorter than it has to be close to the axis, where the stretch is near 1.

`twist_safe_step` gives the factor that is safe at every radius.

Code: `eas3l-wgsl/src/wgsl/mirror.wgsl` (`deformW`, `deformPoint`),
`booleans/warps.wgsl` (`opTwist`, `opBend`), Rust twins in
`eas3l-sdf/src/evaluator/domain_ops/warps.rs`,
`eas3l-sdf/src/primitives.rs` (`taper_lipschitz`).
-/

namespace Chisel

/-! ## The shear stretch -/

/-- The largest squared stretch of the shear `(a, b) ↦ (a + m·b, b)`:
`1 + m²/2 + m·√(1 + m²/4)`. -/
noncomputable def stretch2 (m : ℝ) : ℝ := 1 + m ^ 2 / 2 + m * Real.sqrt (1 + m ^ 2 / 4)

/-- `taper_lipschitz(m)` as written in `primitives.rs`. -/
noncomputable def taperLipschitz (m : ℝ) : ℝ := 1 / Real.sqrt (stretch2 m)

/-- The square root in `stretch2`, with the two facts the algebra needs. -/
theorem stretch2_root (m : ℝ) :
    ∃ s : ℝ, 1 ≤ s ∧ s ^ 2 = 1 + m ^ 2 / 4 ∧ stretch2 m = 1 + m ^ 2 / 2 + m * s := by
  refine ⟨Real.sqrt (1 + m ^ 2 / 4), ?_, Real.sq_sqrt (by positivity), rfl⟩
  have h0 : 0 ≤ Real.sqrt (1 + m ^ 2 / 4) := Real.sqrt_nonneg _
  have h2 : Real.sqrt (1 + m ^ 2 / 4) ^ 2 = 1 + m ^ 2 / 4 := Real.sq_sqrt (by positivity)
  by_contra h
  rw [not_le] at h
  nlinarith [sq_nonneg m]

/-- **No vector is stretched by more.** -/
theorem shear_le {m : ℝ} (hm : 0 ≤ m) (a b : ℝ) :
    (a + m * b) ^ 2 + b ^ 2 ≤ stretch2 m * (a ^ 2 + b ^ 2) := by
  obtain ⟨s, hs1, hs2, hst⟩ := stretch2_root m
  rw [hst]
  have hP : 0 < s + m / 2 := by linarith
  have hid : (s + m / 2) * ((s + m / 2) * a ^ 2 - 2 * a * b + (s - m / 2) * b ^ 2)
      = ((s + m / 2) * a - b) ^ 2 := by
    linear_combination (b ^ 2) * hs2
  have hbr : 0 ≤ (s + m / 2) * a ^ 2 - 2 * a * b + (s - m / 2) * b ^ 2 := by
    by_contra hneg
    rw [not_le] at hneg
    have h1 := mul_neg_of_pos_of_neg hP hneg
    rw [hid] at h1
    linarith [sq_nonneg ((s + m / 2) * a - b)]
  nlinarith [mul_nonneg hm hbr]

/-- **And one vector is stretched by exactly that much**, so the bound cannot
be improved. -/
theorem shear_attained (m : ℝ) :
    ∃ a b : ℝ, 0 < a ^ 2 + b ^ 2 ∧ (a + m * b) ^ 2 + b ^ 2 = stretch2 m * (a ^ 2 + b ^ 2) := by
  obtain ⟨s, hs1, hs2, hst⟩ := stretch2_root m
  refine ⟨1, s + m / 2, by positivity, ?_⟩
  rw [hst]
  linear_combination (-(m * (s + m / 2))) * hs2

theorem one_le_stretch2 {m : ℝ} (hm : 0 ≤ m) : 1 ≤ stretch2 m := by
  obtain ⟨s, hs1, hs2, hst⟩ := stretch2_root m
  rw [hst]
  nlinarith [mul_nonneg hm (by linarith : (0 : ℝ) ≤ s), sq_nonneg m]

/-- The simple cap: the stretch is at most `1 + m`. -/
theorem stretch2_le_sq {m : ℝ} (hm : 0 ≤ m) : stretch2 m ≤ (1 + m) ^ 2 := by
  obtain ⟨s, hs1, hs2, hst⟩ := stretch2_root m
  rw [hst]
  have hs : s ≤ 1 + m / 2 := by
    by_contra h
    rw [not_le] at h
    nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hs hm]

/-- More shear, more stretch. -/
theorem stretch2_mono {m n : ℝ} (hm : 0 ≤ m) (hmn : m ≤ n) : stretch2 m ≤ stretch2 n := by
  have h1 : Real.sqrt (1 + m ^ 2 / 4) ≤ Real.sqrt (1 + n ^ 2 / 4) :=
    Real.sqrt_le_sqrt (by nlinarith)
  have h0 : 0 ≤ Real.sqrt (1 + m ^ 2 / 4) := Real.sqrt_nonneg _
  have h2 : m * Real.sqrt (1 + m ^ 2 / 4) ≤ n * Real.sqrt (1 + n ^ 2 / 4) :=
    mul_le_mul hmn h1 h0 (hm.trans hmn)
  simp only [stretch2]
  nlinarith

/-- The shear at which the stretch is exactly `σ`: `m = σ − 1/σ`. -/
theorem stretch2_at {σ : ℝ} (hσ : 1 ≤ σ) : stretch2 (σ - 1 / σ) = σ ^ 2 := by
  have hσ0 : 0 < σ := by linarith
  have e : 1 + (σ - 1 / σ) ^ 2 / 4 = ((σ + 1 / σ) / 2) ^ 2 := by
    field_simp
    ring
  have h : Real.sqrt (1 + (σ - 1 / σ) ^ 2 / 4) = (σ + 1 / σ) / 2 := by
    rw [e]
    exact Real.sqrt_sq (by positivity)
  simp only [stretch2, h]
  field_simp
  ring

/-! ## The tapered extrusion -/

/-- **The comment at `taper_lipschitz` is right.** The slice distance has a unit
in-plane gradient and an axial slope `m'` of size at most `m`; the cap stage
mixes it with the height distance by a unit pair `(a, b)`. The mixed gradient
`(a, a·m' + b)` is never longer than `√(stretch2 m)`. -/
theorem taper_stage_bound {m m' : ℝ} (hm' : |m'| ≤ m) (a b : ℝ) :
    a ^ 2 + (a * m' + b) ^ 2 ≤ stretch2 m * (a ^ 2 + b ^ 2) := by
  have hmono : stretch2 |m'| ≤ stretch2 m := stretch2_mono (abs_nonneg _) hm'
  have hab : 0 ≤ a ^ 2 + b ^ 2 := by positivity
  have key : a ^ 2 + (a * m' + b) ^ 2 ≤ stretch2 |m'| * (a ^ 2 + b ^ 2) := by
    rcases le_total 0 m' with h | h
    · rw [abs_of_nonneg h]
      have := shear_le h b a
      nlinarith
    · rw [abs_of_nonpos h]
      have := shear_le (neg_nonneg.mpr h) b (-a)
      nlinarith
  exact key.trans (mul_le_mul_of_nonneg_right hmono hab)

/-- So `taper_lipschitz(m)` times that gradient has length at most 1. -/
theorem taperLipschitz_sq_mul {m : ℝ} (hm : 0 ≤ m) :
    taperLipschitz m ^ 2 * stretch2 m = 1 := by
  have h1 : 0 < stretch2 m := lt_of_lt_of_le one_pos (one_le_stretch2 hm)
  simp only [taperLipschitz]
  rw [div_pow, one_pow, Real.sq_sqrt h1.le]
  field_simp

/-! ## Twist -/

/-- `opTwist` about Z, with the XY plane written as one complex number:
`(x + iy, z) ↦ (e^{i·k·z}·(x + iy), z)`. -/
noncomputable def twist (k : ℝ) (p : ℂ × ℝ) : ℂ × ℝ :=
  (Complex.exp (((k * p.2 : ℝ) : ℂ) * Complex.I) * p.1, p.2)

/-- Squared distance between two points of space written that way. -/
noncomputable def dist2 (p q : ℂ × ℝ) : ℝ := ‖p.1 - q.1‖ ^ 2 + (p.2 - q.2) ^ 2

/-- `twist` in coordinates is the shader's `opTwist`. -/
theorem twist_coords (k x y z : ℝ) :
    twist k (⟨x, y⟩, z) =
      (⟨Real.cos (k * z) * x - Real.sin (k * z) * y,
        Real.sin (k * z) * x + Real.cos (k * z) * y⟩, z) := by
  simp only [twist]
  refine Prod.ext ?_ rfl
  apply Complex.ext
  · simp only [Complex.mul_re, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im]
  · simp only [Complex.mul_im, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im]
    ring

/-- `dist2` in coordinates is the squared Euclidean distance. -/
theorem dist2_coords (x y z x' y' z' : ℝ) :
    dist2 (⟨x, y⟩, z) (⟨x', y'⟩, z') = (x - x') ^ 2 + (y - y') ^ 2 + (z - z') ^ 2 := by
  simp only [dist2, Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im]
  ring

/-- Two turns by different angles: the results differ by at most the points'
difference plus the angle difference times the second point's radius. -/
theorem rot_sub_le (a b : ℝ) (w w' : ℂ) :
    ‖Complex.exp ((a : ℂ) * Complex.I) * w - Complex.exp ((b : ℂ) * Complex.I) * w'‖
      ≤ ‖w - w'‖ + |a - b| * ‖w'‖ := by
  have h : ‖Complex.exp ((a : ℂ) * Complex.I) - Complex.exp ((b : ℂ) * Complex.I)‖
      ≤ |a - b| := by
    have e1 : (a : ℂ) * Complex.I
        = (b : ℂ) * Complex.I + Complex.I * ((a - b : ℝ) : ℂ) := by
      push_cast
      ring
    have e2 : Complex.exp ((a : ℂ) * Complex.I) - Complex.exp ((b : ℂ) * Complex.I)
        = Complex.exp ((b : ℂ) * Complex.I)
          * (Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1) := by
      rw [mul_sub, mul_one, ← Complex.exp_add, ← e1]
    rw [e2, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
    have h3 := Real.norm_exp_I_mul_ofReal_sub_one_le (x := a - b)
    rwa [Real.norm_eq_abs] at h3
  have e : Complex.exp ((a : ℂ) * Complex.I) * w - Complex.exp ((b : ℂ) * Complex.I) * w'
      = Complex.exp ((a : ℂ) * Complex.I) * (w - w')
        + (Complex.exp ((a : ℂ) * Complex.I) - Complex.exp ((b : ℂ) * Complex.I)) * w' := by
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
  have := mul_le_mul_of_nonneg_right h (norm_nonneg w')
  linarith

/-- **The twist's stretch.** If one of the two points is within `r` of the
twist axis, their twisted images are at most `√(stretch2 (|k|·r))` times as
far apart as they were. -/
theorem twist_dist2_le (k : ℝ) (p q : ℂ × ℝ) {r : ℝ} (hr : ‖q.1‖ ≤ r) :
    dist2 (twist k p) (twist k q) ≤ stretch2 (|k| * r) * dist2 p q := by
  have hr0 : 0 ≤ r := (norm_nonneg _).trans hr
  have hm : 0 ≤ |k| * r := mul_nonneg (abs_nonneg k) hr0
  have h1 := rot_sub_le (k * p.2) (k * q.2) p.1 q.1
  have h2 : |k * p.2 - k * q.2| * ‖q.1‖ ≤ |k| * r * |p.2 - q.2| := by
    rw [← mul_sub, abs_mul]
    calc |k| * |p.2 - q.2| * ‖q.1‖ ≤ |k| * |p.2 - q.2| * r :=
          mul_le_mul_of_nonneg_left hr (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      _ = |k| * r * |p.2 - q.2| := by ring
  have h3 : ‖(twist k p).1 - (twist k q).1‖ ≤ ‖p.1 - q.1‖ + |k| * r * |p.2 - q.2| := by
    simp only [twist]
    linarith
  have h4 : ‖(twist k p).1 - (twist k q).1‖ ^ 2
      ≤ (‖p.1 - q.1‖ + |k| * r * |p.2 - q.2|) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) h3 2
  have h5 := shear_le hm ‖p.1 - q.1‖ |p.2 - q.2|
  rw [sq_abs] at h5
  have e : (twist k p).2 - (twist k q).2 = p.2 - q.2 := rfl
  simp only [dist2]
  rw [e]
  linarith

/-- **Where the shipped factor is safe.** Within `(2 + |k|)/(1 + |k|)` units of
the axis the twist stretches by at most `1 + |k|`, which `1/(1 + |k|)` undoes. -/
theorem twist_shipped_factor_sound (k : ℝ) (p q : ℂ × ℝ)
    (hr : ‖q.1‖ ≤ (2 + |k|) / (1 + |k|)) :
    dist2 (twist k p) (twist k q) ≤ (1 + |k|) ^ 2 * dist2 p q := by
  have h := twist_dist2_le k p q hr
  have hk : 0 ≤ |k| := abs_nonneg k
  have e : |k| * ((2 + |k|) / (1 + |k|)) = (1 + |k|) - 1 / (1 + |k|) := by
    field_simp
    ring
  rw [e, stretch2_at (by linarith)] at h
  exact h

/-- The half-space `y ≥ 0` under a twist, as the VM evaluates it: the plane's
field read at the twisted point. -/
noncomputable def twistedPlane (k : ℝ) (p : ℂ × ℝ) : ℝ := (twist k p).1.im

/-- The plane's own field is 1-Lipschitz. -/
theorem plane_oneLip (a b : ℂ × ℝ) : (a.1.im - b.1.im) ^ 2 ≤ dist2 a b := by
  have h := Complex.abs_im_le_norm (a.1 - b.1)
  rw [Complex.sub_im] at h
  have h1 : |a.1.im - b.1.im| ^ 2 ≤ ‖a.1 - b.1‖ ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs] at h1
  simp only [dist2]
  nlinarith [sq_nonneg (a.2 - b.2)]

/-- Three units out on the X axis, the twisted plane reads `3·sin z`. -/
theorem twistedPlane_three (z : ℝ) : twistedPlane 1 ((3 : ℂ), z) = 3 * Real.sin z := by
  have e : ((3 : ℂ), z) = ((⟨3, 0⟩ : ℂ), z) := by
    refine Prod.ext ?_ rfl
    apply Complex.ext <;> simp
  rw [twistedPlane, e, twist_coords]
  simp
  ring

/-- **The shipped twist step overshoots.** Half-space `y ≥ 0`, twisted by 1
radian per unit about Z. The point `(3, 0, 0)` is on the surface. The sample
`(3, 0, 1)` is exactly one unit from it, yet the raw field there, times the
shipped factor `1/(1 + |k|) = 1/2`, is more than 1: the marcher steps past a
surface point. -/
theorem twist_shipped_step_overshoots :
    twistedPlane 1 ((3 : ℂ), 0) = 0 ∧
    dist2 ((3 : ℂ), 1) ((3 : ℂ), 0) = 1 ∧
    1 < twistedPlane 1 ((3 : ℂ), 1) / (1 + |(1 : ℝ)|) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [twistedPlane_three]
    simp
  · simp [dist2]
  · rw [twistedPlane_three, abs_one, lt_div_iff₀ (by norm_num)]
    have h := Real.sin_gt_sub_cube (x := 1) one_pos
    norm_num at h
    linarith

/-- **A twist factor that is safe at every radius.** Let `F` be a 1-Lipschitz
field and `p` a sample outside the twisted surface, at distance `‖p.1‖` from
the twist axis. Any point closer to `p` than
`taper_lipschitz(|k|·‖p.1‖) · F(twist p)` is still outside. The factor needs
the sample's own radius only, not the shape's. -/
theorem twist_safe_step {F : ℂ × ℝ → ℝ} (hF : ∀ a b, (F a - F b) ^ 2 ≤ dist2 a b)
    (k : ℝ) (p q : ℂ × ℝ)
    (hq : Real.sqrt (dist2 p q) < taperLipschitz (|k| * ‖p.1‖) * F (twist k p)) :
    0 < F (twist k q) := by
  have hm : 0 ≤ |k| * ‖p.1‖ := mul_nonneg (abs_nonneg k) (norm_nonneg _)
  have hS1 : 1 ≤ stretch2 (|k| * ‖p.1‖) := one_le_stretch2 hm
  have hS0 : 0 < stretch2 (|k| * ‖p.1‖) := lt_of_lt_of_le one_pos hS1
  have hσ : 0 < Real.sqrt (stretch2 (|k| * ‖p.1‖)) := Real.sqrt_pos.mpr hS0
  have hsym : dist2 q p = dist2 p q := by
    simp only [dist2]
    rw [norm_sub_rev]
    ring
  have h1 := twist_dist2_le k q p (le_refl ‖p.1‖)
  rw [hsym] at h1
  have h2 := hF (twist k q) (twist k p)
  have h3 : |F (twist k q) - F (twist k p)|
      ≤ Real.sqrt (stretch2 (|k| * ‖p.1‖) * dist2 p q) :=
    Real.abs_le_sqrt (h2.trans h1)
  rw [Real.sqrt_mul hS0.le] at h3
  have h4 : F (twist k p) - F (twist k q)
      ≤ Real.sqrt (stretch2 (|k| * ‖p.1‖)) * Real.sqrt (dist2 p q) := by
    have := (abs_le.mp h3).1
    linarith
  have h5 : Real.sqrt (stretch2 (|k| * ‖p.1‖)) * Real.sqrt (dist2 p q)
      < Real.sqrt (stretch2 (|k| * ‖p.1‖))
        * (taperLipschitz (|k| * ‖p.1‖) * F (twist k p)) :=
    mul_lt_mul_of_pos_left hq hσ
  have h6 : Real.sqrt (stretch2 (|k| * ‖p.1‖))
      * (taperLipschitz (|k| * ‖p.1‖) * F (twist k p)) = F (twist k p) := by
    simp only [taperLipschitz]
    field_simp
  linarith

/-! ## Bend -/

/-- `opBend` along X toward Y, with the XY plane as one complex number: the
turn angle reads the X coordinate, `w ↦ e^{i·k·Re w}·w`. Z is untouched. -/
noncomputable def bend (k : ℝ) (w : ℂ) : ℂ :=
  Complex.exp (((k * w.re : ℝ) : ℂ) * Complex.I) * w

/-- **The bend's stretch** is at most `1 + |k|·r`, with `r` the distance of
one of the two points from the bend's axis. The shipped `1/(1 + |k|)` undoes
that within one unit of the axis only. -/
theorem bend_norm_le (k : ℝ) (w w' : ℂ) :
    ‖bend k w - bend k w'‖ ≤ (1 + |k| * ‖w'‖) * ‖w - w'‖ := by
  have h1 := rot_sub_le (k * w.re) (k * w'.re) w w'
  have h2 : |k * w.re - k * w'.re| ≤ |k| * ‖w - w'‖ := by
    rw [← mul_sub, abs_mul]
    have h := Complex.abs_re_le_norm (w - w')
    rw [Complex.sub_re] at h
    exact mul_le_mul_of_nonneg_left h (abs_nonneg k)
  have h3 := mul_le_mul_of_nonneg_right h2 (norm_nonneg w')
  simp only [bend]
  linarith

/-- The half-plane `x ≥ 0` under a bend, as the VM evaluates it. -/
noncomputable def bentPlane (k : ℝ) (w : ℂ) : ℝ := (bend k w).re

/-- The bent plane in coordinates: `x·cos(k·x) − y·sin(k·x)`. -/
theorem bentPlane_coords (k x y : ℝ) :
    bentPlane k ⟨x, y⟩ = Real.cos (k * x) * x - Real.sin (k * x) * y := by
  simp only [bentPlane, bend, Complex.mul_re, Complex.exp_ofReal_mul_I_re,
    Complex.exp_ofReal_mul_I_im]

/-- **The shipped bend step overshoots.** Half-plane `x ≥ 0`, bent by 1 radian
per unit. The point `(0, −3)` is on the surface, 3 units from the bend axis.
The sample `(1/2, −3)` is half a unit from it, yet the raw field there times
the shipped factor `1/(1 + |k|) = 1/2` is more than `1/2`. -/
theorem bend_shipped_step_overshoots :
    bentPlane 1 ⟨0, -3⟩ = 0 ∧
    (1 / 2 : ℝ) < bentPlane 1 ⟨1 / 2, -3⟩ / (1 + |(1 : ℝ)|) := by
  constructor
  · rw [bentPlane_coords]
    simp
  · rw [bentPlane_coords, abs_one, lt_div_iff₀ (by norm_num)]
    have h1 := Real.sin_gt_sub_cube (x := 1 / 2) (by norm_num)
    have h2 := Real.one_sub_sq_div_two_le_cos (x := 1 / 2)
    norm_num at h1 h2 ⊢
    nlinarith

/-! ## Tapered Elongate

`deformW` gives a tapered Elongate the factor `min(1, k)/(1 + |k − 1|)`. The
map's axial shear is `|k − 1|` times the RATIO of the point's distance from
the axis to the window length, which the factor ignores. -/

/-- `opElongate` with the window `[0, len]`, written for one perpendicular
coordinate `x` and the axial `z`: with `u = clamp(z, 0, len)` the cross-section
divides by `s = 1 + (k − 1)·u/len` and the axis keeps `z − u`. -/
noncomputable def elongate (len k : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (p.1 / (1 + (k - 1) * (max 0 (min p.2 len) / len)), p.2 - max 0 (min p.2 len))

/-- The half-space `x ≤ 1` under that Elongate, as the VM evaluates it. -/
noncomputable def taperedWall (len k : ℝ) (p : ℝ × ℝ) : ℝ := (elongate len k p).1 - 1

/-- **The shipped tapered-Elongate step overshoots.** Window length `1/10`,
taper `1/2`, a wall 6 window lengths from the axis. `(3/5, 2/25)` is on the
surface. The sample `(3/5, 1/10)` is `1/50` from it along the axis, yet the raw
field there times the shipped factor `1/3` is `1/15`. -/
theorem elongate_shipped_step_overshoots :
    taperedWall (1 / 10) (1 / 2) (3 / 5, 2 / 25) = 0 ∧
    (1 / 10 : ℝ) - 2 / 25 <
      taperedWall (1 / 10) (1 / 2) (3 / 5, 1 / 10)
        * (min 1 (1 / 2 : ℝ) / (1 + |(1 / 2 : ℝ) - 1|)) := by
  have habs : |(1 / 2 : ℝ) - 1| = 1 / 2 := by
    rw [abs_of_nonpos (by norm_num)]
    norm_num
  have hmin : min (1 : ℝ) (1 / 2) = 1 / 2 := min_eq_right (by norm_num)
  have h1 : min (2 / 25 : ℝ) (1 / 10) = 2 / 25 := min_eq_left (by norm_num)
  have h2 : max (0 : ℝ) (2 / 25) = 2 / 25 := max_eq_right (by norm_num)
  have h3 : min (1 / 10 : ℝ) (1 / 10) = 1 / 10 := min_self _
  have h4 : max (0 : ℝ) (1 / 10) = 1 / 10 := max_eq_right (by norm_num)
  constructor
  · simp only [taperedWall, elongate, h1, h2]
    norm_num
  · simp only [taperedWall, elongate, h3, h4, habs, hmin]
    norm_num

/-! ## Loft

`OP_LOFT` mixes two operand fields by a smoothstep of the position along the
chord between them and shrinks the step by a fixed `0.7`. The mix adds the
operands' DIFFERENCE times the weight's slope (up to `1.5/l`) to the gradient,
so no fixed factor covers every pair of profiles. -/

/-- The loft's blend weight. -/
noncomputable def smoothstep (t : ℝ) : ℝ := t * t * (3 - 2 * t)

/-- `OP_LOFT` between the half-spaces `y ≤ 0` and `y ≤ D`, along a chord of
length `l` on the X axis: `mix(a, b, s)` with `a = y`, `b = y − D` and
`s = smoothstep(clamp(x/l, 0, 1))`, capped by the chord's end planes. -/
noncomputable def loftRamp (D l : ℝ) (p : ℝ × ℝ) : ℝ :=
  max ((1 - smoothstep (max 0 (min (p.1 / l) 1))) * p.2
        + smoothstep (max 0 (min (p.1 / l) 1)) * (p.2 - D))
      (max (-p.1) (p.1 - l))

/-- **The loft's fixed `0.7` overshoots** when the profiles differ by twice
the chord length. `(1/2, 1)` is on the surface. The sample `(1/4, 1)` is `1/4`
from it, yet the raw field there times `0.7` is `77/160`. -/
theorem loft_shipped_step_overshoots :
    loftRamp 2 1 (1 / 2, 1) = 0 ∧
    (1 / 2 : ℝ) - 1 / 4 < loftRamp 2 1 (1 / 4, 1) * (7 / 10) := by
  have a1 : min ((1 / 2 : ℝ) / 1) 1 = 1 / 2 := by
    rw [min_eq_left (by norm_num)]
    norm_num
  have a2 : max (0 : ℝ) (1 / 2) = 1 / 2 := max_eq_right (by norm_num)
  have b1 : min ((1 / 4 : ℝ) / 1) 1 = 1 / 4 := by
    rw [min_eq_left (by norm_num)]
    norm_num
  have b2 : max (0 : ℝ) (1 / 4) = 1 / 4 := max_eq_right (by norm_num)
  constructor
  · simp only [loftRamp, smoothstep, a1, a2]
    norm_num
  · simp only [loftRamp, smoothstep, b1, b2]
    norm_num

end Chisel
