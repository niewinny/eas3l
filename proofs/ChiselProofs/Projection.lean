import ChiselProofs.SmoothUnion

/-!
# The finite Michelot iteration used by the N-way smooth union

`union_n_projection` in `eas3l-sdf/src/booleans.rs` and `opSmoothUnionN`
in `booleans/ops.wgsl` start at the positive blend width, use a strict test
against the current threshold, and stop on equal counts or after N rounds.
The pointwise model here uses real arithmetic.
-/

namespace Chisel.Projection
open Finset
variable {ι : Type*} [Fintype ι]

noncomputable def active (u : ι → ℝ) (t : ℝ) : Finset ι :=
  univ.filter (fun i => u i < t)

noncomputable def threshold (u : ι → ℝ) (k : ℝ) (s : Finset ι) : ℝ :=
  (k + ∑ i ∈ s, u i) / s.card

noncomputable def mass (u : ι → ℝ) (t : ℝ) : ℝ :=
  ∑ i, max (t - u i) 0

/-- The returned pair is the code's `(thr, count_prev)`. -/
noncomputable def loop (u : ι → ℝ) (k : ℝ) : ℕ → ℝ → ℕ → ℝ × ℕ
  | 0, t, previous => (t, previous)
  | rounds + 1, t, previous =>
    let s := active u t
    if s.card = previous then (t, previous)
    else loop u k rounds (threshold u k s) s.card

private theorem mass_active (u : ι → ℝ) (t : ℝ) :
    mass u t = ∑ i ∈ active u t, (t - u i) := by
  classical
  unfold mass active
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : u i < t
  · simp [h, max_eq_left (sub_nonneg.mpr h.le)]
  · simp [h, max_eq_right (sub_nonpos.mpr (le_of_not_gt h))]

private theorem partial_le_mass (u : ι → ℝ) (s : Finset ι) (t : ℝ) :
    ∑ i ∈ s, (t - u i) ≤ mass u t := by
  classical
  calc
    _ ≤ ∑ i ∈ s, max (t - u i) 0 := sum_le_sum (fun i _ => le_max_left _ _)
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun _ _ _ => le_max_right _ _)

omit [Fintype ι] in
private theorem balanced (u : ι → ℝ) (k : ℝ) {s : Finset ι} (hs : s.Nonempty) :
    ∑ i ∈ s, (threshold u k s - u i) = k := by
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul]
  unfold threshold
  have hn : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  field_simp
  ring

private theorem lower_threshold {u : ι → ℝ} {k t : ℝ} (hs : (active u t).Nonempty)
    (hm : k ≤ mass u t) : threshold u k (active u t) ≤ t := by
  rw [mass_active, sum_sub_distrib, sum_const, nsmul_eq_mul] at hm
  have hn : 0 < ((active u t).card : ℝ) := by exact_mod_cast hs.card_pos
  rw [threshold, div_le_iff₀ hn]
  linarith

private theorem active_mono (u : ι → ℝ) {a b : ℝ} (hab : a ≤ b) :
    active u a ⊆ active u b := by
  intro i hi
  exact mem_filter.mpr ⟨mem_univ _, (mem_filter.mp hi).2.trans_le hab⟩

private theorem active_nonempty {u : ι → ℝ} {t : ℝ} (hz : ∃ i, u i = 0) (ht : 0 < t) :
    (active u t).Nonempty := by
  obtain ⟨i, hi⟩ := hz
  exact ⟨i, mem_filter.mpr ⟨mem_univ _, hi ▸ ht⟩⟩

/-- After one update the old active set balances exactly at the new threshold.
If the next strict active set has the same size it is the same set. Otherwise
it is smaller and there is another round available. With no rounds left it
must be the singleton minimum. -/
private theorem finish {u : ι → ℝ} {k : ℝ} (hk : 0 < k) (hu : ∀ i, 0 ≤ u i)
    (hz : ∃ i, u i = 0) (rounds : ℕ) :
    ∀ (s : Finset ι), s.Nonempty → active u (threshold u k s) ⊆ s →
      s.card ≤ rounds + 1 →
      let result := loop u k rounds (threshold u k s) s.card
      mass u result.1 = k ∧ (active u result.1).card = result.2 := by
  induction rounds with
  | zero =>
    intro s hs sub limit
    have ht : 0 < threshold u k s :=
      div_pos (add_pos_of_pos_of_nonneg hk (sum_nonneg (fun i _ => hu i))) (by exact_mod_cast hs.card_pos)
    have hpos := (active_nonempty hz ht).card_pos
    have heq := Finset.eq_of_subset_of_card_le sub (by omega)
    simp only [loop]
    rw [mass_active, heq]
    exact ⟨balanced u k hs, rfl⟩
  | succ rounds ih =>
    intro s hs sub limit
    have ht : 0 < threshold u k s :=
      div_pos (add_pos_of_pos_of_nonneg hk (sum_nonneg (fun i _ => hu i))) (by exact_mod_cast hs.card_pos)
    have ha := active_nonempty hz ht
    simp only [loop]
    split
    next h =>
      have heq := Finset.eq_of_subset_of_card_le sub h.ge
      rw [mass_active, heq]
      exact ⟨balanced u k hs, rfl⟩
    next h =>
      apply ih _ ha
      · apply active_mono
        apply lower_threshold ha
        exact (balanced u k hs).symm.le.trans (partial_le_mass u s _)
      · have := Finset.card_le_card sub
        omega

/-- For the actual iteration budget N, both exit paths deliver mass k and
the correct count for the minimum-only shortcut. -/
theorem loop_normalizes {k : ℝ} {u : ι → ℝ} (hk : 0 < k) (hu : ∀ i, 0 ≤ u i)
    (hz : ∃ i, u i = 0) :
    let result := loop u k (Fintype.card ι) k 0
    mass u result.1 = k ∧ (active u result.1).card = result.2 := by
  classical
  have ha := active_nonempty hz hk
  have hn : 0 < Fintype.card ι := by
    obtain ⟨i, _⟩ := hz
    exact Fintype.card_pos_iff.mpr ⟨i⟩
  cases hcard : Fintype.card ι with
  | zero => omega
  | succ n =>
    simp only [loop, ha.card_pos.ne', ↓reduceIte]
    apply finish hk hu hz n _ ha
    · apply active_mono
      apply lower_threshold ha
      obtain ⟨i, hi⟩ := hz
      simpa [hi] using partial_le_mass u {i} k
    · simpa [hcard] using (Finset.card_le_univ (active u k))

/-- The smooth branch starts with offsets from an attained minimum. -/
noncomputable def project (k m : ℝ) (v : ι → ℝ) : ℝ × ℕ :=
  loop (fun i => v i - m) k (Fintype.card ι) k 0

private theorem project_spec {k m : ℝ} {v : ι → ℝ} (hk : 0 < k)
    (hm : ∀ i, m ≤ v i) (attained : ∃ i, v i = m) :
    mass (fun i => v i - m) (project k m v).1 = k ∧
      (active (fun i => v i - m) (project k m v).1).card = (project k m v).2 :=
  loop_normalizes hk (fun i => sub_nonneg.mpr (hm i))
    (attained.imp (fun _ eq => sub_eq_zero.mpr eq))

theorem projection_weights {k m : ℝ} {v : ι → ℝ} (hk : 0 < k)
    (hm : ∀ i, m ≤ v i) (attained : ∃ i, v i = m) :
    IsWeights (unionNWeights k m (project k m v).1 v) :=
  unionNWeights_isWeights hk (project_spec hk hm attained).1

/-- The scalar the CPU and GPU return after projection. When only the minimum
is active they preserve that operand exactly. -/
noncomputable def value (k m : ℝ) (v : ι → ℝ) : ℝ :=
  let result := project k m v
  if result.2 ≤ 1 then m else unionNValue k m result.1 v

private theorem singleton_value {k m t : ℝ} {v : ι → ℝ} (hk : 0 < k)
    (hm : ∀ i, m ≤ v i) (attained : ∃ i, v i = m)
    (hmass : mass (fun i => v i - m) t = k) (hc : (active (fun i => v i - m) t).card ≤ 1) :
    unionNValue k m t v = m := by
  classical
  obtain ⟨j, hj⟩ := attained
  have ht : 0 < t := by
    by_contra! hn
    have zero : ∀ i, max (t - (v i - m)) 0 = 0 :=
      fun i => max_eq_right (by linarith [hm i])
    simp [mass, zero] at hmass
    linarith
  have hjmem : j ∈ active (fun i => v i - m) t := mem_filter.mpr ⟨mem_univ _, by simpa [hj]⟩
  have other (i : ι) (hij : i ≠ j) : max (t - (v i - m)) 0 = 0 := by
    apply max_eq_right
    by_contra! h
    have himem : i ∈ active (fun i => v i - m) t := mem_filter.mpr ⟨mem_univ _, by linarith⟩
    exact hij ((Finset.card_le_one.mp hc) i himem j hjmem)
  have ht' : t = k := by
    unfold mass at hmass
    rw [Finset.sum_eq_single j (fun i _ h => other i h) (by simp)] at hmass
    simpa [hj, max_eq_left ht.le] using hmass
  unfold unionNValue
  rw [Finset.sum_eq_single j (fun i _ h => by simp [other i h]) (by simp)]
  rw [hj, sub_self, sub_zero, max_eq_left ht.le, ht']
  field_simp
  ring

theorem value_eq {k m : ℝ} {v : ι → ℝ} (hk : 0 < k) (hm : ∀ i, m ≤ v i)
    (attained : ∃ i, v i = m) : value k m v = unionNValue k m (project k m v).1 v := by
  have h := project_spec hk hm attained
  simp only [value]
  split
  next hc => exact (singleton_value hk hm attained h.1 (h.2.le.trans hc)).symm
  next => rfl

/-- The displacement of the implemented finite loop, including its minimum-only
shortcut, is at most k/2·(1−1/N). -/
theorem projection_drop [Nonempty ι] {k m : ℝ} {v : ι → ℝ} (hk : 0 < k)
    (hm : ∀ i, m ≤ v i) (attained : ∃ i, v i = m) :
    m - k / 2 * (1 - 1 / (Fintype.card ι : ℝ)) ≤ value k m v := by
  rw [value_eq hk hm attained]
  exact unionNValue_ge hk (project_spec hk hm attained).1 hm

/-- Coincident inputs attain the bound for every finite nonempty array. -/
theorem projection_equal_inputs [Nonempty ι] {k : ℝ} (hk : 0 < k) (m : ℝ) :
    value k m (fun _ : ι => m) = m - k / 2 * (1 - 1 / (Fintype.card ι : ℝ)) := by
  classical
  have hm : ∀ _ : ι, m ≤ m := fun _ => le_rfl
  have hit : ∃ _ : ι, m = m := ⟨Classical.arbitrary _, rfl⟩
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  let t := (project k m (fun _ : ι => m)).1
  have h : (Fintype.card ι : ℝ) * max t 0 = k := by
    simpa [mass, nsmul_eq_mul, t] using (project_spec hk hm hit).1
  have ht : 0 < t := by
    by_contra! hz
    rw [max_eq_right hz, mul_zero] at h
    linarith
  rw [max_eq_left ht.le] at h
  have et : t = k / (Fintype.card ι : ℝ) := (eq_div_iff hn.ne').mpr (by linarith)
  rw [value_eq hk hm hit]
  change m + (t - k / 2 - (∑ _ : ι, max (t - (m - m)) 0 ^ 2) / (2*k)) = _
  simp only [sub_self, sub_zero, max_eq_left ht.le, sum_const, card_univ, nsmul_eq_mul]
  rw [et]
  field_simp
  ring

/-- The scalar returned by the finite loop preserves the 1-Lipschitz property. -/
theorem projection_oneLip {E : Type*} [PseudoMetricSpace E] {k : ℝ} (hk : 0 < k)
    {d : ι → E → ℝ} (hd : ∀ i, OneLip (d i)) (m : E → ℝ)
    (hm : ∀ p i, m p ≤ d i p) (hit : ∀ p, ∃ i, d i p = m p) :
    OneLip (fun p => value k (m p) (fun i => d i p)) := by
  have eq (p : E) := value_eq hk (hm p) (hit p)
  simp only [eq]
  exact unionN_oneLip hk hd m _ (fun p => (project_spec hk (hm p) (hit p)).1)

end Chisel.Projection
