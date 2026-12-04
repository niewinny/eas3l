import Mathlib.Analysis.Real.Sqrt
import ChiselProofs.Basic

/-!
# The hierarchy bake prune

Before baking a node, `hierarchyPreparePrune` walks the chain's fold ONCE at
the node centre `c` and masks every member whose join provably cannot change
any stored sample of the node. Its header states the rule:

    union-family j:    d_j(c) − acc_hi(c) > 2R + s_j  ⇒  j never wins the min
    subtract-family j: d_j(c) + acc_lo(c) > 2R + s_j  ⇒  −d_j never wins the max

This file models that walk (`hardAcc`, `slackUp`, `slackDown`, the two tests,
the two updates) and proves the conclusion: at every point within `R` of the
centre, the fold with the masked members left out equals the full fold,
exactly. It also lists what the proof needs from each join.

Modelled: members with 1-Lipschitz fields (mirror folds are part of the
member's field), hard and smooth Union and Difference joins, any subset of the
losing members masked. Not modelled: f32 rounding (the code adds a cushion on
top of the margin used here), the tape decoding, the per-profile proof that a
smooth join meets `IsUnionJoin` / `IsSubtractJoin`.

Code: `chis3l-renderer/src/shaders/wgsl/hierarchy_bake_prune.wgsl`.
-/

namespace Chisel.Prune

open Chisel

variable {E : Type*} [PseudoMetricSpace E]

/-! ## What the walk needs from a join -/

/-- A union-family join `J acc member` with smooth window `s`. -/
structure IsUnionJoin (s : ℝ) (J : ℝ → ℝ → ℝ) : Prop where
  /-- It moves by at most `δ` when both inputs do. -/
  nonexp : ∀ a a' b b' δ, |a - a'| ≤ δ → |b - b'| ≤ δ → |J a b - J a' b'| ≤ δ
  /-- It never exceeds the hard minimum. -/
  le_min : ∀ a b, J a b ≤ min a b
  /-- It drops at most `s` below the hard minimum. -/
  drop : ∀ a b, min a b - s ≤ J a b
  /-- Outside its window it returns the accumulator untouched. -/
  window : ∀ a b, s < b - a → J a b = a

/-- A subtract-family join `J acc member` with smooth window `s`. -/
structure IsSubtractJoin (s : ℝ) (J : ℝ → ℝ → ℝ) : Prop where
  /-- It moves by at most `δ` when both inputs do. -/
  nonexp : ∀ a a' b b' δ, |a - a'| ≤ δ → |b - b'| ≤ δ → |J a b - J a' b'| ≤ δ
  /-- It never falls below the hard maximum. -/
  ge_max : ∀ a b, max a (-b) ≤ J a b
  /-- It rises at most `s` above the hard maximum. -/
  bump : ∀ a b, J a b ≤ max a (-b) + s
  /-- Outside its window it returns the accumulator untouched. -/
  window : ∀ a b, s < a + b → J a b = a

/-- The hard Union `min a b` is a union-family join with no window. -/
theorem isUnionJoin_min : IsUnionJoin 0 (fun a b => min a b) where
  nonexp := by
    intro a a' b b' δ ha hb
    show |min a b - min a' b'| ≤ δ
    obtain ⟨ha1, ha2⟩ := abs_le.mp ha
    obtain ⟨hb1, hb2⟩ := abs_le.mp hb
    rw [abs_le]
    rcases le_total a b with h | h <;>
    rcases le_total a' b' with h' | h' <;>
    simp only [min_eq_left, min_eq_right, h, h'] <;>
    constructor <;> linarith
  le_min := fun a b => le_refl _
  drop := fun a b => by
    show min a b - 0 ≤ min a b
    linarith
  window := fun a b h => by
    show min a b = a
    exact min_eq_left (by linarith)

/-- The hard Difference `max a (−b)` is a subtract-family join with no window. -/
theorem isSubtractJoin_max : IsSubtractJoin 0 (fun a b => max a (-b)) where
  nonexp := by
    intro a a' b b' δ ha hb
    show |max a (-b) - max a' (-b')| ≤ δ
    obtain ⟨ha1, ha2⟩ := abs_le.mp ha
    obtain ⟨hb1, hb2⟩ := abs_le.mp hb
    rw [abs_le]
    rcases le_total a (-b) with h | h <;>
    rcases le_total a' (-b') with h' | h' <;>
    simp only [max_eq_left, max_eq_right, h, h'] <;>
    constructor <;> linarith
  ge_max := fun a b => le_refl _
  bump := fun a b => by
    show max a (-b) ≤ max a (-b) + 0
    linarith
  window := fun a b h => by
    show max a (-b) = a
    exact max_eq_left (by linarith)

/-! ## The chain and the walk -/

/-- The two join families the walk accepts. -/
inductive Kind
  | union
  | subtract

/-- One member of the fold: its field, its join, and the numbers the walk
reads off the join instruction. -/
structure Member (E : Type*) where
  /-- The member's own field (its mirror folds included). -/
  field : E → ℝ
  /-- Union family or subtract family. -/
  kind : Kind
  /-- The join's smooth window and slack, `blend + 2·smoothR`; 0 for a hard join. -/
  s : ℝ
  /-- The margin the walk's test adds to `2R`: at least `s`. -/
  margin : ℝ
  /-- The join itself: `join acc member`. -/
  join : ℝ → ℝ → ℝ

/-- What the proof assumes of a member. -/
structure Member.Valid (m : Member E) : Prop where
  lip : OneLip m.field
  s_nonneg : 0 ≤ m.s
  s_le : m.s ≤ m.margin
  union_ok : m.kind = Kind.union → IsUnionJoin m.s m.join
  subtract_ok : m.kind = Kind.subtract → IsSubtractJoin m.s m.join

/-- The walk's running state at the node centre. -/
structure St where
  /-- `hardAcc`: the hard fold of the true centre values. -/
  H : ℝ
  /-- `slackUp`: how far smooth Differences may have raised the real accumulator. -/
  up : ℝ
  /-- `slackDown`: how far smooth Unions may have lowered it. -/
  dn : ℝ

/-- The walk's verdict for one member (`loses` in the shader). -/
def loses (R : ℝ) (st : St) (m : Member E) (c : E) : Prop :=
  match m.kind with
  | Kind.union => m.field c - (st.H + st.up) > 2 * R + m.margin
  | Kind.subtract => m.field c + (st.H - st.dn) > 2 * R + m.margin

/-- The walk's update after one member. -/
def St.next (st : St) (m : Member E) (c : E) : St :=
  match m.kind with
  | Kind.union => ⟨min st.H (m.field c), st.up, st.dn + m.s⟩
  | Kind.subtract => ⟨max st.H (-(m.field c)), st.up + m.s, st.dn⟩

/-- The full fold at `p`: every member joined onto the accumulator `a`. The
flag beside each member is ignored. -/
def fullAt (p : E) : List (Member E × Bool) → ℝ → ℝ
  | [], a => a
  | (m, _) :: ms, a => fullAt p ms (m.join a (m.field p))

/-- The pruned fold at `p`: a flagged member is left out. -/
def prunedAt (p : E) : List (Member E × Bool) → ℝ → ℝ
  | [], a => a
  | (m, b) :: ms, a => prunedAt p ms (if b then a else m.join a (m.field p))

/-- The flags are the walk's: a member is flagged only where the walk, in the
state it had on reaching that member, found it losing. -/
def Sound (R : ℝ) (c : E) : St → List (Member E × Bool) → Prop
  | _, [] => True
  | st, (m, b) :: ms => (b = true → loses R st m c) ∧ Sound R c (st.next m c) ms

/-! ## The proof -/

/-- Joining a member keeps the accumulator 1-Lipschitz. -/
theorem join_oneLip {m : Member E} (hm : m.Valid) {A : E → ℝ} (hA : OneLip A) :
    OneLip (fun p => m.join (A p) (m.field p)) := by
  intro p q
  cases hk : m.kind with
  | union => exact (hm.union_ok hk).nonexp _ _ _ _ _ (hA p q) (hm.lip p q)
  | subtract => exact (hm.subtract_ok hk).nonexp _ _ _ _ _ (hA p q) (hm.lip p q)

/-- The walk's bracket holds after each member: the real accumulator at the
centre stays between `hardAcc − slackDown` and `hardAcc + slackUp`. -/
theorem bracket_next {m : Member E} (hm : m.Valid) {st : St} {a : ℝ} (c : E)
    (hup : 0 ≤ st.up) (hdn : 0 ≤ st.dn) (hlo : st.H - st.dn ≤ a) (hhi : a ≤ st.H + st.up) :
    (st.next m c).H - (st.next m c).dn ≤ m.join a (m.field c) ∧
    m.join a (m.field c) ≤ (st.next m c).H + (st.next m c).up ∧
    0 ≤ (st.next m c).up ∧ 0 ≤ (st.next m c).dn := by
  have hs := hm.s_nonneg
  cases hk : m.kind with
  | union =>
    have hj := hm.union_ok hk
    have h1 := hj.le_min a (m.field c)
    have h2 := hj.drop a (m.field c)
    have h3 : min st.H (m.field c) - st.dn ≤ min a (m.field c) := by
      rcases le_total a (m.field c) with h | h <;>
      rcases le_total st.H (m.field c) with h' | h' <;>
      simp only [min_eq_left, min_eq_right, h, h'] <;> linarith
    have h4 : min a (m.field c) ≤ min st.H (m.field c) + st.up := by
      rcases le_total a (m.field c) with h | h <;>
      rcases le_total st.H (m.field c) with h' | h' <;>
      simp only [min_eq_left, min_eq_right, h, h'] <;> linarith
    simp only [St.next, hk]
    refine ⟨by linarith, by linarith, hup, by linarith⟩
  | subtract =>
    have hj := hm.subtract_ok hk
    have h1 := hj.ge_max a (m.field c)
    have h2 := hj.bump a (m.field c)
    have h3 : max st.H (-(m.field c)) - st.dn ≤ max a (-(m.field c)) := by
      rcases le_total a (-(m.field c)) with h | h <;>
      rcases le_total st.H (-(m.field c)) with h' | h' <;>
      simp only [max_eq_left, max_eq_right, h, h'] <;> linarith
    have h4 : max a (-(m.field c)) ≤ max st.H (-(m.field c)) + st.up := by
      rcases le_total a (-(m.field c)) with h | h <;>
      rcases le_total st.H (-(m.field c)) with h' | h' <;>
      simp only [max_eq_left, max_eq_right, h, h'] <;> linarith
    simp only [St.next, hk]
    refine ⟨by linarith, by linarith, by linarith, hdn⟩

/-- **One losing member.** If the walk finds the member losing at the centre,
its join leaves the accumulator untouched at every point within `R`. -/
theorem loses_join_eq {m : Member E} (hm : m.Valid) {st : St} {A : E → ℝ} (hA : OneLip A)
    {R : ℝ} {c p : E} (hlo : st.H - st.dn ≤ A c) (hhi : A c ≤ st.H + st.up)
    (hl : loses R st m c) (hp : dist p c ≤ R) :
    m.join (A p) (m.field p) = A p := by
  obtain ⟨a1, a2⟩ := hA.bounds c p
  obtain ⟨f1, f2⟩ := hm.lip.bounds c p
  have hd : dist c p ≤ R := by rw [dist_comm]; exact hp
  have hsm := hm.s_le
  cases hk : m.kind with
  | union =>
    simp only [loses, hk] at hl
    exact (hm.union_ok hk).window _ _ (by linarith)
  | subtract =>
    simp only [loses, hk] at hl
    exact (hm.subtract_ok hk).window _ _ (by linarith)

/-- The induction behind `prune_is_exact`, for any accumulator the walk's
bracket holds for. -/
theorem prunedAt_eq_fullAt_aux (R : ℝ) (c : E) :
    ∀ (ms : List (Member E × Bool)) (st : St) (A : E → ℝ),
      (∀ mb ∈ ms, mb.1.Valid) → OneLip A → 0 ≤ st.up → 0 ≤ st.dn →
      st.H - st.dn ≤ A c → A c ≤ st.H + st.up → Sound R c st ms →
      ∀ p, dist p c ≤ R → prunedAt p ms (A p) = fullAt p ms (A p) := by
  intro ms
  induction ms with
  | nil =>
    intro st A _ _ _ _ _ _ _ p _
    rfl
  | cons mb ms ih =>
    obtain ⟨m, b⟩ := mb
    intro st A hv hA hup hdn hlo hhi hs p hp
    have hm : m.Valid := hv (m, b) (by simp)
    have hv' : ∀ mb ∈ ms, mb.1.Valid := fun mb h => hv mb (by simp [h])
    have hs2 : (b = true → loses R st m c) ∧ Sound R c (st.next m c) ms := hs
    obtain ⟨hb, hs'⟩ := hs2
    have hB : OneLip (fun q => m.join (A q) (m.field q)) := join_oneLip hm hA
    obtain ⟨hlo', hhi', hup', hdn'⟩ := bracket_next hm c hup hdn hlo hhi
    have key : prunedAt p ms (m.join (A p) (m.field p))
        = fullAt p ms (m.join (A p) (m.field p)) :=
      ih (st.next m c) (fun q => m.join (A q) (m.field q)) hv' hB hup' hdn' hlo' hhi' hs' p hp
    cases b with
    | false => exact key
    | true =>
      have e := loses_join_eq hm hA hlo hhi (hb rfl) hp
      show prunedAt p ms (A p) = fullAt p ms (m.join (A p) (m.field p))
      rw [e] at key ⊢
      exact key

/-- **The bake prune is exact.** Take a chain whose seed and members are
1-Lipschitz and whose joins meet the join contracts. Let the walk run at the
node centre `c` from the seed's value with no slack, and mask any of the
members it finds losing. Then at every point within `R` of the centre the
pruned fold equals the full fold. -/
theorem prune_is_exact (R : ℝ) (c : E) (seed : E → ℝ) (ms : List (Member E × Bool))
    (hseed : OneLip seed) (hvalid : ∀ mb ∈ ms, mb.1.Valid)
    (hsound : Sound R c ⟨seed c, 0, 0⟩ ms) (p : E) (hp : dist p c ≤ R) :
    prunedAt p ms (seed p) = fullAt p ms (seed p) :=
  prunedAt_eq_fullAt_aux R c ms ⟨seed c, 0, 0⟩ seed hvalid hseed le_rfl le_rfl
    (by simp) (by simp) hsound p hp

/-! ## The node radius -/

/-- Stored samples span `[0.5, 8.5]` voxels on each axis about the centre at
`4.5`, so each is within 4 voxels of it per axis and within `4·√3` voxels in
all. The shader inflates that by 5 % before using it as `R`. -/
theorem node_radius {x y z v : ℝ} (hx : |x| ≤ 4 * v) (hy : |y| ≤ 4 * v) (hz : |z| ≤ 4 * v) :
    Real.sqrt (x ^ 2 + y ^ 2 + z ^ 2) ≤ 4 * Real.sqrt 3 * v := by
  have hv : 0 ≤ v := by
    have := (abs_nonneg x).trans hx
    linarith
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hs : 0 ≤ Real.sqrt 3 := Real.sqrt_nonneg 3
  have hx2 : x ^ 2 ≤ (4 * v) ^ 2 := sq_le_sq' (by linarith [(abs_le.mp hx).1]) (abs_le.mp hx).2
  have hy2 : y ^ 2 ≤ (4 * v) ^ 2 := sq_le_sq' (by linarith [(abs_le.mp hy).1]) (abs_le.mp hy).2
  have hz2 : z ^ 2 ≤ (4 * v) ^ 2 := sq_le_sq' (by linarith [(abs_le.mp hz).1]) (abs_le.mp hz).2
  rw [Real.sqrt_le_iff]
  constructor
  · positivity
  · have e : (4 * Real.sqrt 3 * v) ^ 2 = 48 * v ^ 2 := by
      rw [mul_pow, mul_pow, h3]
      ring
    rw [e]
    nlinarith

end Chisel.Prune
