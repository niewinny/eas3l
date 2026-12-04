import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.LinearCombination
import ChiselProofs.Folds

/-!
# The path Sweep

`curveSweep` finds the path point nearest to the sample, reads the sample's
two section coordinates in that point's frame and puts them back in the home
frame. The VM then shrinks the step by a fixed `0.7`, with the comment that
the closest-point map "tears at concave path corners".

This file proves three things about that map.

* Along one straight run, and around one sharp corner with its miter plane,
  the map never spreads two points apart. A corner does not tear, as long as
  the outgoing run's frame is the mirror image of the incoming run's in the
  miter plane (the turn that carries one tangent onto the other). No factor is
  needed there.
* Where the path passes itself, the map does tear: the nearer pass changes and
  the section coordinate jumps. With a profile carried to one side of the path
  the swept field jumps too, and `0.7` times it steps through the neighbouring
  pass. No fixed factor is safe there.
* A factor that is safe at a tear, from two lengths: how far the tear is from
  the path, and how far the profile reaches from the path. The fixed `0.7` is
  that factor when the tear is at least `17/3` reaches away.

Arcs and the caps of an open path are the Revolve and the plain Elongate of
`Folds.lean`. The preparation carries each run's frame to the next by the
smallest turn between the two tangents, which on a section frame is the mirror
image used here; `eas3l-kernel/tests/sweep_steps.rs` checks that, the
corner results and the tear on the CPU kernel.

Not covered: f32, how the closest run is searched, a sheared owner (home axes
that are not square), where a given path's tears are.

Code: `eas3l-wgsl/src/wgsl/booleans/warps.wgsl` (`curveSweep`),
`eas3l-wgsl/src/wgsl/texture_helpers/vm.wgsl` (`OP_CURVE_SWEEP`),
`eas3l-sdf/src/evaluator/domain_ops/sweep.rs` (`op_curve_sweep`).
-/

namespace Chisel

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## One straight run -/

/-- The section coordinates `(q·x, q·y)` of `q` in a run's frame, as a point of
the plane. `curveSweep` drops the coordinate along the run. -/
noncomputable def sectionMap (x y q : E) : ℂ := ⟨inner ℝ q x, inner ℝ q y⟩

theorem sectionMap_sub (x y p q : E) :
    sectionMap x y p - sectionMap x y q = sectionMap x y (p - q) := by
  apply Complex.ext <;> simp [sectionMap, inner_sub_left]

theorem sectionMap_norm_sq (x y q : E) :
    ‖sectionMap x y q‖ ^ 2 = inner ℝ q x ^ 2 + inner ℝ q y ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply]
  simp only [sectionMap]
  ring

/-- Two coordinates in a frame of unit, square axes are no longer than the
vector. -/
theorem frame_coords_le {x y : E} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hxy : inner ℝ x y = 0)
    (q : E) : inner ℝ q x ^ 2 + inner ℝ q y ^ 2 ≤ ‖q‖ ^ 2 := by
  have hxx : inner ℝ x x = 1 := by rw [real_inner_self_eq_norm_sq, hx]; norm_num
  have hyy : inner ℝ y y = 1 := by rw [real_inner_self_eq_norm_sq, hy]; norm_num
  have hyx : inner ℝ y x = 0 := (real_inner_comm x y).trans hxy
  have hxq : inner ℝ x q = inner ℝ q x := real_inner_comm q x
  have hyq : inner ℝ y q = inner ℝ q y := real_inner_comm q y
  have hqq : inner ℝ q q = ‖q‖ ^ 2 := real_inner_self_eq_norm_sq q
  have key : 0 ≤ inner ℝ (q - inner ℝ q x • x - inner ℝ q y • y)
      (q - inner ℝ q x • x - inner ℝ q y • y) := real_inner_self_nonneg
  simp only [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    hxx, hyy, hxy, hyx, hxq, hyq, hqq] at key
  linarith

/-- **A straight run never spreads two points apart.** -/
theorem sectionMap_dist_le {x y : E} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hxy : inner ℝ x y = 0)
    (p q : E) : dist (sectionMap x y p) (sectionMap x y q) ≤ dist p q := by
  rw [dist_eq_norm, dist_eq_norm, sectionMap_sub]
  have h := frame_coords_le hx hy hxy (p - q)
  rw [← sectionMap_norm_sq] at h
  by_contra hcon
  rw [not_le] at hcon
  have := mul_self_lt_mul_self (norm_nonneg (p - q)) hcon
  linarith

/-! ## A sharp corner and its miter plane -/

/-- The mirror image of `x` in the plane through the corner with normal `n`. -/
noncomputable def mirrorIn (n x : E) : E := x - (2 * inner ℝ x n / inner ℝ n n) • n

/-- A point of the miter plane has the same coordinate along an axis and along
its mirror image. -/
theorem miter_plane_agree (n x q : E) (hq : inner ℝ q n = 0) :
    inner ℝ q (mirrorIn n x) = inner ℝ q x := by
  simp [mirrorIn, inner_sub_right, real_inner_smul_right, hq]

/-- Mirroring keeps lengths and angles. -/
theorem mirrorIn_inner (n x y : E) (hn : n ≠ 0) :
    inner ℝ (mirrorIn n x) (mirrorIn n y) = inner ℝ x y := by
  have hN : inner ℝ n n ≠ 0 := fun h => hn (inner_self_eq_zero.mp h)
  have hny : inner ℝ n y = inner ℝ y n := real_inner_comm y n
  simp only [mirrorIn, inner_sub_left, inner_sub_right, real_inner_smul_left,
    real_inner_smul_right, hny]
  field_simp
  ring

theorem mirrorIn_norm (n x : E) (hn : n ≠ 0) : ‖mirrorIn n x‖ = ‖x‖ := by
  have h := mirrorIn_inner n x x hn
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h
  rw [← Real.sqrt_sq (norm_nonneg (mirrorIn n x)), h, Real.sqrt_sq (norm_nonneg x)]

/-- The miter plane's normal is the sum of the two tangents, and mirroring in
it turns the incoming tangent into the outgoing one, reversed. -/
theorem mirrorIn_tangent {t₁ t₂ : E} (h1 : ‖t₁‖ = 1) (h2 : ‖t₂‖ = 1) (hne : t₁ + t₂ ≠ 0) :
    mirrorIn (t₁ + t₂) t₁ = -t₂ := by
  have hN : inner ℝ (t₁ + t₂) (t₁ + t₂) ≠ 0 := fun h => hne (inner_self_eq_zero.mp h)
  have e1 : inner ℝ t₁ (t₁ + t₂) = 1 + inner ℝ t₁ t₂ := by
    rw [inner_add_right, real_inner_self_eq_norm_sq, h1]
    norm_num
  have e2 : inner ℝ (t₁ + t₂) (t₁ + t₂) = 2 * (1 + inner ℝ t₁ t₂) := by
    rw [inner_add_left, inner_add_right, inner_add_right, real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq, h1, h2, real_inner_comm t₁ t₂]
    ring
  have hc : 2 * inner ℝ t₁ (t₁ + t₂) / inner ℝ (t₁ + t₂) (t₁ + t₂) = 1 := by
    rw [e2] at hN
    rw [e1, e2]
    exact div_self hN
  simp only [mirrorIn, hc, one_smul]
  abel

/-- So an axis square to the incoming run mirrors to an axis square to the
outgoing run: the mirrored frame is a section frame of the outgoing run. -/
theorem mirrorIn_frame {t₁ t₂ x : E} (h1 : ‖t₁‖ = 1) (h2 : ‖t₂‖ = 1) (hne : t₁ + t₂ ≠ 0)
    (hx : inner ℝ x t₁ = 0) : inner ℝ (mirrorIn (t₁ + t₂) x) t₂ = 0 := by
  have h := mirrorIn_inner (t₁ + t₂) x t₁ hne
  rw [mirrorIn_tangent h1 h2 hne, inner_neg_right, hx] at h
  linarith

/-- Two maps that never spread points apart and agree on a plane, one used on
each side of it, never spread points apart either: the straight line between
two points on opposite sides crosses the plane. -/
theorem glue_at_plane {M : Type*} [PseudoMetricSpace M] (n : E) (f g : E → M)
    (hf : ∀ p q, dist (f p) (f q) ≤ dist p q) (hg : ∀ p q, dist (g p) (g q) ≤ dist p q)
    (hplane : ∀ q, inner ℝ q n = 0 → f q = g q) (p q : E) :
    dist (if 0 < inner ℝ p n then g p else f p) (if 0 < inner ℝ q n then g q else f q)
      ≤ dist p q := by
  have seg : ∀ p q : E, 0 < inner ℝ p n → inner ℝ q n ≤ 0 → dist (g p) (f q) ≤ dist p q := by
    intro p q hp hq
    have hab : 0 < inner ℝ p n - inner ℝ q n := by linarith
    obtain ⟨t, ht⟩ : ∃ t : ℝ, t = inner ℝ p n / (inner ℝ p n - inner ℝ q n) := ⟨_, rfl⟩
    have ht0 : 0 ≤ t := by rw [ht]; exact div_nonneg hp.le hab.le
    have ht1 : t ≤ 1 := by rw [ht, div_le_one hab]; linarith
    have htab : t * (inner ℝ p n - inner ℝ q n) = inner ℝ p n := by
      rw [ht]
      exact div_mul_cancel₀ _ hab.ne'
    have hmn : inner ℝ (p + t • (q - p)) n = 0 := by
      rw [inner_add_left, real_inner_smul_left, inner_sub_left]
      linear_combination -htab
    have d1 : dist p (p + t • (q - p)) = t * ‖q - p‖ := by
      rw [dist_eq_norm]
      have e : p - (p + t • (q - p)) = -(t • (q - p)) := by abel
      rw [e, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht0]
    have d2 : dist (p + t • (q - p)) q = (1 - t) * ‖q - p‖ := by
      rw [dist_eq_norm]
      have e : p + t • (q - p) - q = -((1 - t) • (q - p)) := by
        rw [sub_smul, one_smul]
        abel
      rw [e, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
    calc dist (g p) (f q)
        ≤ dist (g p) (g (p + t • (q - p))) + dist (g (p + t • (q - p))) (f q) :=
          dist_triangle _ _ _
      _ = dist (g p) (g (p + t • (q - p))) + dist (f (p + t • (q - p))) (f q) := by
          rw [hplane _ hmn]
      _ ≤ dist p (p + t • (q - p)) + dist (p + t • (q - p)) q := add_le_add (hg _ _) (hf _ _)
      _ = dist p q := by
          rw [d1, d2, dist_comm p q, dist_eq_norm]
          ring
  by_cases hp : 0 < inner ℝ p n <;> by_cases hq : 0 < inner ℝ q n
  · simp only [hp, hq, ↓reduceIte]
    exact hg p q
  · simp only [hp, hq, ↓reduceIte]
    exact seg p q hp (not_lt.mp hq)
  · simp only [hp, hq, ↓reduceIte]
    rw [dist_comm, dist_comm p q]
    exact seg q p hq (not_lt.mp hp)
  · simp only [hp, hq, ↓reduceIte]
    exact hf p q

/-- `curveSweep` around one sharp corner, the point taken relative to the
corner: the outgoing run's section coordinates past the miter plane
(`dot(p − c, bisector) > 0`), the incoming run's before it. The outgoing frame
is the incoming one mirrored in that plane. -/
noncomputable def miterMap (n x y q : E) : ℂ :=
  if 0 < inner ℝ q n then sectionMap (mirrorIn n x) (mirrorIn n y) q else sectionMap x y q

/-- **A mitered corner never spreads two points apart**: the sweep does not
tear there, on the inside of the corner or on the outside. -/
theorem miterMap_dist_le {n x y : E} (hn : n ≠ 0) (hx : ‖x‖ = 1) (hy : ‖y‖ = 1)
    (hxy : inner ℝ x y = 0) (p q : E) :
    dist (miterMap n x y p) (miterMap n x y q) ≤ dist p q := by
  have hx2 : ‖mirrorIn n x‖ = 1 := by rw [mirrorIn_norm n x hn, hx]
  have hy2 : ‖mirrorIn n y‖ = 1 := by rw [mirrorIn_norm n y hn, hy]
  have hxy2 : inner ℝ (mirrorIn n x) (mirrorIn n y) = 0 := by rw [mirrorIn_inner n x y hn, hxy]
  have hplane : ∀ q, inner ℝ q n = 0 →
      sectionMap x y q = sectionMap (mirrorIn n x) (mirrorIn n y) q := by
    intro q hq
    simp only [sectionMap, miter_plane_agree n _ q hq]
  exact glue_at_plane n (sectionMap x y) (sectionMap (mirrorIn n x) (mirrorIn n y))
    (sectionMap_dist_le hx hy hxy) (sectionMap_dist_le hx2 hy2 hxy2) hplane p q

/-- So a profile swept round a mitered corner is stepped safely with no
factor at all. -/
theorem miter_field_oneLip {F : ℂ → ℝ} (hF : OneLip F) {n x y : E} (hn : n ≠ 0)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hxy : inner ℝ x y = 0) :
    OneLip (fun q => F (miterMap n x y q)) :=
  hF.comp (miterMap_dist_le hn hx hy hxy)

/-! ## Where the path passes itself -/

/-- Two passes of one path running the same way, `g` apart, seen in the plane
across them: the first through `0`, the second through `−g`, the path's left
being the positive real direction. A sample reads the nearer pass
(`curveSweep`'s `bestD2`), so its section coordinate jumps by `g` half way. -/
noncomputable def twoPass (g : ℝ) (p : ℂ) : ℂ := if -(g / 2) ≤ p.re then p else p + g

/-- A round rod of radius `ρ` carried `e` to the left of the path. -/
noncomputable def rodField (e ρ : ℝ) (s : ℂ) : ℝ := ‖s - e‖ - ρ

/-- The swept field of that rod along the two passes. -/
noncomputable def sweptRod (g e ρ : ℝ) (p : ℂ) : ℝ := rodField e ρ (twoPass g p)

theorem twoPass_ofReal (g y : ℝ) :
    twoPass g (y : ℂ) = if -(g / 2) ≤ y then (y : ℂ) else ((y + g : ℝ) : ℂ) := by
  simp only [twoPass, Complex.ofReal_re, Complex.ofReal_add]

theorem rodField_ofReal (e ρ u : ℝ) : rodField e ρ (u : ℂ) = |u - e| - ρ := by
  simp only [rodField]
  rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]

theorem sweptRod_ofReal (g e ρ y : ℝ) :
    sweptRod g e ρ (y : ℂ) = if -(g / 2) ≤ y then |y - e| - ρ else |y + g - e| - ρ := by
  simp only [sweptRod, twoPass_ofReal]
  split_ifs <;> rw [rodField_ofReal]

/-- **The fixed `0.7` steps through the neighbouring pass.** Passes 2 apart, a
rod of radius 0.3 carried 0.6 to the left: the two rods stay 0.8 apart and
neither reaches the half-way line. A sample on that line reads 1.3 from the
first pass, so its step is 0.91, and the second pass's rod is 0.1 away. -/
theorem sweep_shipped_step_overshoots :
    ∃ p s : ℂ, 0 < sweptRod 2 (3 / 5) (3 / 10) p ∧ sweptRod 2 (3 / 5) (3 / 10) s ≤ 0 ∧
      dist p s < 0.7 * sweptRod 2 (3 / 5) (3 / 10) p := by
  have a1 : |(-1 : ℝ) - 3 / 5| = 8 / 5 := by
    rw [abs_of_nonpos (by norm_num)]
    norm_num
  have a2 : |(-11 / 10 : ℝ) + 2 - 3 / 5| = 3 / 10 := by
    rw [abs_of_nonneg (by norm_num)]
    norm_num
  have a3 : |(-1 : ℝ) - -11 / 10| = 1 / 10 := by
    rw [abs_of_nonneg (by norm_num)]
    norm_num
  have v1 : sweptRod 2 (3 / 5) (3 / 10) ((-1 : ℝ) : ℂ) = 13 / 10 := by
    rw [sweptRod_ofReal]
    split_ifs with h
    · rw [a1]
      norm_num
    · exact absurd (by norm_num) h
  have v2 : sweptRod 2 (3 / 5) (3 / 10) ((-11 / 10 : ℝ) : ℂ) = 0 := by
    rw [sweptRod_ofReal]
    split_ifs with h
    · exact absurd h (by norm_num)
    · rw [a2]
      norm_num
  refine ⟨((-1 : ℝ) : ℂ), ((-11 / 10 : ℝ) : ℂ), ?_, ?_, ?_⟩
  · rw [v1]
    norm_num
  · rw [v2]
  · rw [v1, dist_eq_norm, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, a3]
    norm_num

/-- **No fixed factor is safe where the path passes itself.** For every factor
`w` there is a rod, well clear of the half-way line, whose swept field times
`w` steps into the neighbouring pass. -/
theorem sweep_no_fixed_factor {w : ℝ} (hw0 : 0 < w) (hw1 : w ≤ 1) :
    ∃ (e : ℝ) (p s : ℂ), 0 < e ∧ e + 1 / 4 < 1 ∧ 0 < sweptRod 2 e (1 / 4) p ∧
      sweptRod 2 e (1 / 4) s ≤ 0 ∧ dist p s < w * sweptRod 2 e (1 / 4) p := by
  have v1 : sweptRod 2 (3 / 4 - w / 2) (1 / 4) ((-1 : ℝ) : ℂ) = 3 / 2 - w / 2 := by
    rw [sweptRod_ofReal]
    split_ifs with h
    · rw [abs_of_nonpos (by linarith)]
      ring
    · exact absurd (by norm_num) h
  have v2 : sweptRod 2 (3 / 4 - w / 2) (1 / 4) ((-1 - w / 2 : ℝ) : ℂ) = 0 := by
    rw [sweptRod_ofReal]
    split_ifs with h
    · exfalso
      linarith
    · rw [abs_of_nonneg (by linarith)]
      ring
  refine ⟨3 / 4 - w / 2, ((-1 : ℝ) : ℂ), ((-1 - w / 2 : ℝ) : ℂ), by linarith, by linarith,
    ?_, ?_, ?_⟩
  · rw [v1]
    linarith
  · rw [v2]
  · rw [v1, dist_eq_norm, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by linarith)]
    have hww : w * w ≤ w := by
      have := mul_le_mul_of_nonneg_left hw1 hw0.le
      linarith
    linarith

/-! ## A factor that is safe at a tear -/

/-- A profile field read anywhere is at most the point's distance from the home
origin plus the profile's reach `R` from it. The swept sample's home point is
no further from the home origin than the sample is from the path, so the swept
field is at most the sample's distance from the path plus `R`, tear or not. -/
theorem profile_field_le {M : Type*} [PseudoMetricSpace M] {F : M → ℝ} (hF : OneLip F)
    {o a y : M} {R : ℝ} (ha : F a ≤ 0) (hR : dist a o ≤ R) : F y ≤ dist y o + R := by
  have h := (hF.bounds a y).2
  have t := dist_triangle a o y
  rw [dist_comm o y] at t
  linarith

/-- Outside a sharp corner the mitered solid reaches further from the path
than the profile does. A point `q`, taken from the corner, that reads the
outgoing run there (its nearest path point is the corner and it is past the
miter plane) has `‖q‖²·(1 + t₁·t₂)/2` at most its section radius squared. For a
turn `θ` that is `‖q‖·cos(θ/2) ≤` section radius: the miter's tip is
`R / cos(θ/2)` from the path. -/
theorem miter_tip_reach {t₁ t₂ q : E} (h1 : ‖t₁‖ = 1) (h2 : ‖t₂‖ = 1)
    (hq2 : inner ℝ q t₂ ≤ 0) (hq : 0 ≤ inner ℝ q (t₁ + t₂)) :
    ‖q‖ ^ 2 * ((1 + inner ℝ t₁ t₂) / 2) ≤ ‖q‖ ^ 2 - inner ℝ q t₂ ^ 2 := by
  have cs := abs_real_inner_le_norm q (t₁ - t₂)
  have cs2 := pow_le_pow_left₀ (abs_nonneg _) cs 2
  rw [sq_abs, mul_pow, norm_sub_sq_real, h1, h2, inner_sub_right] at cs2
  rw [inner_add_right] at hq
  nlinarith [mul_nonneg hq (by linarith : (0 : ℝ) ≤ inner ℝ q t₁ - 3 * inner ℝ q t₂)]

/-- **The step factor a tear allows.** A sample `p`, a point `s` of the solid
and the last tear `τ` the straight line from `p` to `s` crosses, `D` from the
path. The swept field at `p` is at most `p`'s distance from the path plus the
profile's reach `R` (`profile_field_le`), so at most `dist p τ + D + R`. Past
the tear the map never spreads points apart, and the solid stays within `Rs`
of the path, so `s` is at least `D − Rs` from the tear. `Rs` is `R` along runs,
arcs and end caps and `R / cos(θ/2)` at the outside of a sharp corner
(`miter_tip_reach`). Then any factor `w` with `w·(D + R) ≤ D − Rs` gives a step
that stops short of `s`. -/
theorem tear_safe_step {M : Type*} [PseudoMetricSpace M] {p τ s : M} {G D R Rs w : ℝ}
    (hbetween : dist p τ + dist τ s ≤ dist p s) (hnear : G ≤ dist p τ + (D + R))
    (hfar : D - Rs ≤ dist τ s) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (hw : w * (D + R) ≤ D - Rs) :
    w * G ≤ dist p s := by
  have h1 : w * G ≤ w * dist p τ + w * (D + R) := by
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left hnear hw0
  have h2 : w * dist p τ ≤ dist p τ := by
    have := mul_le_mul_of_nonneg_right hw1 (dist_nonneg (x := p) (y := τ))
    linarith
  linarith

/-- The fixed `0.7` is such a factor when the tear is at least `17/3` profile
reaches from the path and no sharp corner's outside faces it. -/
theorem sweep_fixed_factor_range {D R : ℝ} (h : 17 / 3 * R ≤ D) :
    (0.7 : ℝ) * (D + R) ≤ D - R := by
  have e : (0.7 : ℝ) = 7 / 10 := by norm_num
  rw [e]
  linarith

/-- **When the shipped `0.7` is safe**: every tear at least `17/3` profile
reaches from the path. -/
theorem sweep_shipped_factor_sound {M : Type*} [PseudoMetricSpace M] {p τ s : M} {G D R : ℝ}
    (hbetween : dist p τ + dist τ s ≤ dist p s) (hnear : G ≤ dist p τ + (D + R))
    (hfar : D - R ≤ dist τ s) (hD : 17 / 3 * R ≤ D) : (0.7 : ℝ) * G ≤ dist p s :=
  tear_safe_step hbetween hnear hfar (by norm_num) (by norm_num) (sweep_fixed_factor_range hD)

end Chisel
