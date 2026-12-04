import Mathlib.Data.Finset.Lattice.Fold
import ChiselProofs.Basic

/-!
# March bounds for a field selected by its nearest path entity

`op_curve_sweep` in `eas3l-sdf/src/evaluator/domain_ops/sweep.rs` and
`curveSweep` in `booleans/warps.wgsl` select one path entity at a sample.
Changing entities can change the field discontinuously. Here each site's
distance changes by at most the distance travelled, and ties can select
either nearest entity. A bound for each entity's field can be combined
with the distance required for that entity to win. An endpoint allowed to
win within a tolerance consumes that tolerance from the distance gap.
These hypotheses must
be checked for the actual path geometry and any outer field operations.
-/

namespace Chisel.SweepBranches

variable {E ι : Type*} [PseudoMetricSpace E]

/-- An endpoint snap may select a site up to `δ` farther than the nearest
one. Only the distance gap in excess of that tolerance must have closed. -/
theorem half_gap_with_slack {a b : E → ℝ} (ha : OneLip a) (hb : OneLip b)
    {δ : ℝ} (p q : E) (hwins : a q ≤ b q + δ) :
    (a p - b p - δ) / 2 ≤ dist p q := by
  linarith [(ha.bounds p q).1, (hb.bounds p q).2]

/-- At a point where `a` wins against `b`, a positive gap between their
distances at the query has closed at a rate of at most two. -/
theorem half_gap_le {a b : E → ℝ} (ha : OneLip a) (hb : OneLip b) (p q : E)
    (hwins : a q ≤ b q) : (a p - b p) / 2 ≤ dist p q := by
  simpa using half_gap_with_slack ha hb (δ := 0) p q (by simpa using hwins)

variable [Fintype ι] [Nonempty ι]

/-- Lower estimate for the distance to the target set. At the current
sample each site supplies both a field bound and a gap to the nearest site. -/
noncomputable def step (site bound : ι → E → ℝ) (nearest : E → ι) (p : E) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty
    (fun i => max (bound i p) ((site i p - site (nearest p) p) / 2))

/-- It suffices that the bound of the site selected at the target is sound.
This also admits geometric enclosures of an individual branch's solid. -/
theorem step_le {site bound : ι → E → ℝ} {nearest : E → ι}
    (hd : ∀ i, OneLip (site i)) (hwins : ∀ x i, site (nearest x) x ≤ site i x)
    (p q : E) (hbound : bound (nearest q) p ≤ dist p q) :
    step site bound nearest p ≤ dist p q := by
  exact (Finset.inf'_le _ (Finset.mem_univ (nearest q))).trans
    (max_le hbound (half_gap_le (hd _) (hd _) p q (hwins q (nearest p))))

/-- An outside step stops before any sample whose selected field is nonpositive. -/
theorem outside_step {site field : ι → E → ℝ} {nearest : E → ι}
    (hd : ∀ i, OneLip (site i)) (hf : ∀ i, OneLip (field i))
    (hwins : ∀ x i, site (nearest x) x ≤ site i x)
    (p q : E) (hq : field (nearest q) q ≤ 0) : step site field nearest p ≤ dist p q := by
  apply step_le hd hwins
  linarith [((hf (nearest q)).bounds p q).1]

/-- Negating each branch field gives the corresponding bound from inside. -/
theorem inside_step {site field : ι → E → ℝ} {nearest : E → ι}
    (hd : ∀ i, OneLip (site i)) (hf : ∀ i, OneLip (field i))
    (hwins : ∀ x i, site (nearest x) x ≤ site i x)
    (p q : E) (hq : 0 ≤ field (nearest q) q) :
    step site (fun i x => -field i x) nearest p ≤ dist p q :=
  outside_step hd (fun i => (hf i).neg) hwins p q (neg_nonpos.mpr hq)

end Chisel.SweepBranches
