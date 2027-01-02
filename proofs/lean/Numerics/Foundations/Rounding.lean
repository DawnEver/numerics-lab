import Mathlib

/-!
# The standard floating-point model: round-to-nearest binary64 as a relative perturbation

Shared definitions only: this module binds no kernel.

Model covered: one IEEE-754 binary64 operation in round-to-nearest, whose exact real result `x` lies in the NORMAL
range (or is `0`), returns `fl(x) = x (1 + delta)` with `|delta| <= u = 2^-53`. `IsRounded x y` says `y` is such a
rounding of `x`; `RelErr eta x y` says `y = x (1 + theta)` with `|theta| <= eta`, the accumulated bound after several
roundings.

Abstracted: overflow, underflow and subnormals (gradual underflow breaks the relative model), NaN and infinity,
directed rounding modes, fused multiply-add, and the exactness of special cases, which this model over-approximates.

A difference has no relative bound under cancellation, so `rounded_sub_abs` bounds it absolutely and
`pos_iff_of_abs_sub_lt` turns that bound into a sign margin.
-/

namespace Numerics.Foundations.Rounding

/-- The unit roundoff of binary64 round-to-nearest: `u = 2^-53`. -/
noncomputable def unitRoundoff : ℝ := 1 / 2 ^ 53

/-- `y = x (1 + theta)` with `|theta| <= eta`: `y` is `x` up to relative error `eta`. -/
def RelErr (eta x y : ℝ) : Prop := ∃ θ : ℝ, |θ| ≤ eta ∧ y = x * (1 + θ)

/-- `y` is one round-to-nearest binary64 rounding of the normal-range real `x`. -/
def IsRounded (x y : ℝ) : Prop := RelErr unitRoundoff x y

theorem unitRoundoff_pos : 0 < unitRoundoff := by unfold unitRoundoff; positivity

/-- Composition: errors `eta1` then `eta2` give `eta1 + eta2 + eta1 eta2`. -/
theorem relErr_comp {eta1 eta2 x y z : ℝ} (h1 : RelErr eta1 x y) (h2 : RelErr eta2 y z) :
    RelErr (eta1 + eta2 + eta1 * eta2) x z := by
  obtain ⟨t1, ht1, rfl⟩ := h1
  obtain ⟨t2, ht2, rfl⟩ := h2
  refine ⟨t1 + t2 + t1 * t2, ?_, by ring⟩
  have hm : |t1 * t2| ≤ eta1 * eta2 := by
    rw [abs_mul]; exact mul_le_mul ht1 ht2 (abs_nonneg _) ((abs_nonneg _).trans ht1)
  calc |t1 + t2 + t1 * t2| ≤ |t1 + t2| + |t1 * t2| := abs_add_le _ _
    _ ≤ |t1| + |t2| + |t1 * t2| := by gcongr; exact abs_add_le _ _
    _ ≤ eta1 + eta2 + eta1 * eta2 := by linarith

/-- Positivity survives a relative error below one. -/
theorem relErr_pos {eta x y : ℝ} (heta : eta < 1) (hx : 0 < x) (h : RelErr eta x y) : 0 < y := by
  obtain ⟨t, ht, rfl⟩ := h
  have := (abs_le.mp ht).1
  have h1 : 0 < 1 + t := by linarith
  exact mul_pos hx h1

/-- Negativity survives a relative error below one. -/
theorem relErr_neg {eta x y : ℝ} (heta : eta < 1) (hx : x < 0) (h : RelErr eta x y) : y < 0 := by
  obtain ⟨t, ht, rfl⟩ := h
  have := (abs_le.mp ht).1
  have h1 : 0 < 1 + t := by linarith
  exact mul_neg_of_neg_of_pos hx h1

/-- The absolute error: `|y - x| <= eta |x|`. -/
theorem relErr_abs_sub {eta x y : ℝ} (h : RelErr eta x y) : |y - x| ≤ eta * |x| := by
  obtain ⟨t, ht, rfl⟩ := h
  have : x * (1 + t) - x = x * t := by ring
  rw [this, abs_mul, mul_comm eta]
  exact mul_le_mul_of_nonneg_left ht (abs_nonneg _)

/-- A sum of nonnegative terms each perturbed by at most `eta` is perturbed by at most `eta` (no cancellation). -/
theorem relErr_add_nonneg {eta a b a' b' : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h1 : RelErr eta a a')
    (h2 : RelErr eta b b') : RelErr eta (a + b) (a' + b') := by
  obtain ⟨t1, ht1, rfl⟩ := h1
  obtain ⟨t2, ht2, rfl⟩ := h2
  have heta : 0 ≤ eta := (abs_nonneg _).trans ht1
  obtain ⟨l1, u1⟩ := abs_le.mp ht1
  obtain ⟨l2, u2⟩ := abs_le.mp ht2
  rcases (add_nonneg ha hb).eq_or_lt with hab | hab
  · have ha0 : a = 0 := by linarith
    have hb0 : b = 0 := by linarith
    subst ha0; subst hb0
    exact ⟨0, by simpa using heta, by ring⟩
  · refine ⟨(a * t1 + b * t2) / (a + b), ?_, ?_⟩
    · rw [abs_le]
      constructor
      · rw [le_div_iff₀ hab]; nlinarith [mul_le_mul_of_nonneg_left l1 ha, mul_le_mul_of_nonneg_left l2 hb]
      · rw [div_le_iff₀ hab]; nlinarith [mul_le_mul_of_nonneg_left u1 ha, mul_le_mul_of_nonneg_left u2 hb]
    · field_simp
      ring

/-- The coded `fl(a' + b')` of nonnegative perturbed terms: relative error `eta + u + eta u`. -/
theorem isRounded_sum_nonneg {eta a b a' b' s : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h1 : RelErr eta a a')
    (h2 : RelErr eta b b') (hs : IsRounded (a' + b') s) :
    RelErr (eta + unitRoundoff + eta * unitRoundoff) (a + b) s :=
  relErr_comp (relErr_add_nonneg ha hb h1 h2) hs

/-- A rounded difference of two perturbed operands: the absolute error (cancellation breaks the relative one). -/
theorem rounded_sub_abs {e1 e2 p q p' q' y : ℝ} (hp : RelErr e1 p p') (hq : RelErr e2 q q')
    (hy : IsRounded (p' - q') y) :
    |y - (p - q)| ≤ (1 + unitRoundoff) * (e1 * |p| + e2 * |q|) + unitRoundoff * |p - q| := by
  have hu := unitRoundoff_pos
  obtain ⟨a1, a2⟩ := abs_le.mp (relErr_abs_sub hp)
  obtain ⟨b1, b2⟩ := abs_le.mp (relErr_abs_sub hq)
  have hl := neg_abs_le (p - q)
  have hr := le_abs_self (p - q)
  have h4 : |p' - q'| ≤ |p - q| + (e1 * |p| + e2 * |q|) := by
    rw [abs_le]
    constructor <;> linarith
  have h5 : |y - (p' - q')| ≤ unitRoundoff * (|p - q| + (e1 * |p| + e2 * |q|)) :=
    (relErr_abs_sub hy).trans (mul_le_mul_of_nonneg_left h4 hu.le)
  obtain ⟨c1, c2⟩ := abs_le.mp h5
  rw [abs_le]
  constructor
  · nlinarith [c1, a1, b2]
  · nlinarith [c2, a2, b1]

/-- An absolute error below the exact magnitude keeps the sign test. -/
theorem pos_iff_of_abs_sub_lt {y D : ℝ} (h : |y - D| < |D|) : 0 < y ↔ 0 < D := by
  obtain ⟨h1, h2⟩ := abs_lt.mp h
  constructor
  · intro hy
    by_contra hD
    have habs : |D| = -D := abs_of_nonpos (not_lt.mp hD)
    linarith
  · intro hD
    have habs : |D| = D := abs_of_pos hD
    linarith

end Numerics.Foundations.Rounding
