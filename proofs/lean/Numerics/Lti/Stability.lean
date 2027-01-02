import Mathlib
import Numerics.Foundations.Rounding

/-!
# Routh-Hurwitz in binary64, orders 2 and 3: sound when it says stable, conservative within rounding of the boundary

Bound kernel:
- `crates/numerics/src/lti/stability.rs`: `routh_hurwitz`, `RouthHurwitz::stable`, `scale`, `ldexp`, `table`

What is coded, on descending coefficients `a` normalized to a positive leading one:
* `scale`: `s_k = a_k w^(n-k) / c`, computed as `ldexp(a_k, (n - k) log_w - top)` with `w = 2^log_w`, `c = 2^top`;
  `ldexp` is the stepped product `x *= 2^step`.
* `table` of the scaled coefficients. Order 2: `[s0, s1, s2]`, no arithmetic. Order 3: `[s0, s1, e, s3]` with
  `e = fl(fl(s1 s2) - fl(s0 s3))` (the division by `1.0` is exact). A zero pivot records `0` in the next row and
  stops: `s1 = 0` gives `[s0, 0, 0]`, `e = 0` gives `[s0, s1, 0, 0]`. Modeled as `column2`, `column3`.
* `violated_index` is the first entry `<= 0`, `stable` iff there is none, `margin` the minimum entry. Modeled as
  `violatedIndex`, `margin`; the fold's start `+inf` is the identity of `min`, so the fold starts at the head.

Assumed: a product by a power of two is exact (true while it stays in the normal range; `scale` refuses a result
that is `0` or not finite, but not a subnormal one), and no operation of `e` under- or overflows.

Proved:
* `margin_pos_iff`, `violatedIndex_none_iff`: `margin > 0` iff `violated_index` is `None` iff every entry is positive.
* `ldexpSteps_eq`, `ldexp_eq_scaled`, `stable2_scale_iff`, `stable3_scale_iff`: the scaling carries no rounding and
  leaves the exact verdict unchanged, for every `w, c > 0` (so for whatever integers the logarithms pick).
* `bareiss_sign_row_scale`: a positive scaling of the two rows an entry is built from keeps its sign.
* `stable3_roots`: the exact order-3 verdict puts every complex root in the open left half-plane.
* `column2_verdict`: order 2 is judged exactly. `column3_verdict`: the order-3 verdict is the sign test of `e`.
* `entry2Coded_pos_iff_of_opposite`: without cancellation (`s1 s2 >= 0 >= s0 s3`) the sign of `e` is exact.
* `cancellation_breaks_relErr`: with cancellation no relative bound holds; `entry2Coded_error` is the absolute one.
* `column3_verdict_of_gap`: if `(1 + u) u (|s1 s2| + |s0 s3|) < (1 - u) |s1 s2 - s0 s3|`, the verdict is exact.
* `stable3_sound_of_monotone`: for any monotone rounding with `fl 0 = 0` (round-to-nearest is one), a positive `e`
  implies a positive exact entry: at order 3 `stable` is never wrong, with no gap condition.
* `strictly_hurwitz_with_margin_zero`: the converse is FALSE. `[1, 1 + 2^-52, 1 + 2^-52, 1 + 2^-51]`, all binary64
  numbers, has every root in the open left half-plane (`s1 s2 - s0 s3 = 2^-104 > 0`), but `fl(s1 s2) = 1 + 2^-51`,
  so `e = 0`, the column is `[1, 1 + 2^-52, 0, 0]`, `margin = 0` and `violated_index = Some(2)`. Hence `margin <= 0`
  means unstable, marginal, OR stable within rounding of the boundary.

Not proved: orders `>= 4`, whose later entries use computed pivots and a rounded division, so the monotone argument
does not apply; that `scale` picks `w = c = 1` on the counterexample (read from the code, both logarithms round to
`0`, and asserted by the Rust test `a_stable_cubic_within_rounding_of_the_boundary_reads_margin_zero`).
-/

noncomputable section

namespace Numerics.Lti.Stability

open Numerics.Foundations.Rounding

/-! ## The verdict read off a first column -/

/-- `violated_index`: the first entry `<= 0`. -/
def violatedIndex (column : List ℝ) : Option ℕ := column.findIdx? (fun v => decide (v ≤ 0))

/-- `margin`: the minimum entry of a nonempty column. -/
def margin (head : ℝ) (tail : List ℝ) : ℝ := tail.foldl min head

theorem violatedIndex_none_iff (column : List ℝ) : violatedIndex column = none ↔ ∀ v ∈ column, 0 < v := by
  simp [violatedIndex, List.findIdx?_eq_none_iff]

theorem margin_pos_iff (head : ℝ) (tail : List ℝ) : 0 < margin head tail ↔ ∀ v ∈ head :: tail, 0 < v := by
  induction tail generalizing head with
  | nil => simp [margin]
  | cons x rest ih =>
    have h := ih (min head x)
    simp only [margin, List.foldl_cons, List.mem_cons, forall_eq_or_imp, lt_min_iff] at h ⊢
    rw [h, and_assoc]

/-! ## The power-of-two scaling -/

/-- `ldexp`: the stepped product `x *= 2^step`, one factor per step, in exact arithmetic. -/
def ldexpSteps : ℝ → List ℤ → ℝ
  | x, [] => x
  | x, s :: rest => ldexpSteps (x * (2 : ℝ) ^ s) rest

theorem ldexpSteps_eq (steps : List ℤ) (x : ℝ) : ldexpSteps x steps = x * (2 : ℝ) ^ steps.sum := by
  induction steps generalizing x with
  | nil => simp [ldexpSteps]
  | cons s rest ih =>
    show ldexpSteps (x * (2 : ℝ) ^ s) rest = x * (2 : ℝ) ^ (s :: rest).sum
    rw [ih, List.sum_cons, zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
    ring

/-- `scale`'s coefficient: `a_k w^(n-k) / c`. -/
def scaled (w c : ℝ) (n k : ℕ) (a : ℝ) : ℝ := a * w ^ (n - k) / c

/-- `ldexp(a_k, (n - k) log_w - top)` is the scaled coefficient with `w = 2^log_w`, `c = 2^top`. -/
theorem ldexp_eq_scaled (a : ℝ) (lw top : ℤ) (n k : ℕ) :
    a * (2 : ℝ) ^ (lw * ((n - k : ℕ) : ℤ) - top) = scaled ((2 : ℝ) ^ lw) ((2 : ℝ) ^ top) n k a := by
  unfold scaled
  rw [zpow_sub₀ (by norm_num : (2 : ℝ) ≠ 0), zpow_mul, zpow_natCast]
  ring

/-- Helper (reals): a positive factor keeps the sign test. -/
theorem pos_mul_iff {f x : ℝ} (hf : 0 < f) : 0 < f * x ↔ 0 < x := by
  constructor
  · intro h
    by_contra hx
    nlinarith [mul_nonneg hf.le (neg_nonneg.mpr (not_lt.mp hx))]
  · exact mul_pos hf

theorem scaled_pos_iff {w c : ℝ} (hw : 0 < w) (hc : 0 < c) (n k : ℕ) (a : ℝ) : 0 < scaled w c n k a ↔ 0 < a := by
  have hf : 0 < w ^ (n - k) / c := by positivity
  have e : scaled w c n k a = w ^ (n - k) / c * a := by
    unfold scaled
    ring
  rw [e]
  exact pos_mul_iff hf

/-! ## The table, orders 2 and 3 -/

/-- One Bareiss-Routh entry: `(prev[0] prev2[j+1] - prev2[0] prev[j+1]) / divisor`, `prev = (p0, p1)`,
`prev2 = (q0, q1)`. -/
def bareiss (p0 p1 q0 q1 divisor : ℝ) : ℝ := (p0 * q1 - q0 * p1) / divisor

/-- Entry 2 of order 3: `prev = [a1, a3]`, `prev2 = [a0, a2]`, `divisor = 1`. -/
def entry2 (a0 a1 a2 a3 : ℝ) : ℝ := bareiss a1 a3 a0 a2 1

theorem entry2_eq (a0 a1 a2 a3 : ℝ) : entry2 a0 a1 a2 a3 = a1 * a2 - a0 * a3 := by
  unfold entry2 bareiss
  rw [div_one]

/-- A positive scaling of each of the two rows multiplies the entry by the product of the factors. -/
theorem bareiss_row_scale (l m p0 p1 q0 q1 divisor : ℝ) :
    bareiss (l * p0) (l * p1) (m * q0) (m * q1) divisor = l * m * bareiss p0 p1 q0 q1 divisor := by
  unfold bareiss
  ring

/-- The first-column SIGN is invariant under a positive row scaling. -/
theorem bareiss_sign_row_scale {l m : ℝ} (hl : 0 < l) (hm : 0 < m) (p0 p1 q0 q1 divisor : ℝ) :
    0 < bareiss (l * p0) (l * p1) (m * q0) (m * q1) divisor ↔ 0 < bareiss p0 p1 q0 q1 divisor := by
  rw [bareiss_row_scale]
  exact pos_mul_iff (mul_pos hl hm)

/-- The order-2 verdict: every first-column entry `[a0, a1, a2]` positive. -/
def Stable2 (a0 a1 a2 : ℝ) : Prop := 0 < a0 ∧ 0 < a1 ∧ 0 < a2

/-- The order-3 verdict: every first-column entry `[a0, a1, entry2, a3]` positive (a zero pivot records `0`, which
fails the same test). -/
def Stable3 (a0 a1 a2 a3 : ℝ) : Prop := 0 < a0 ∧ 0 < a1 ∧ 0 < entry2 a0 a1 a2 a3 ∧ 0 < a3

/-- Order 2: the scaled verdict is the original one, with zero roundings (the column is the coefficients). -/
theorem stable2_scale_iff {w c : ℝ} (hw : 0 < w) (hc : 0 < c) (a0 a1 a2 : ℝ) :
    Stable2 (scaled w c 2 0 a0) (scaled w c 2 1 a1) (scaled w c 2 2 a2) ↔ Stable2 a0 a1 a2 := by
  constructor
  · rintro ⟨h0, h1, h2⟩
    exact ⟨(scaled_pos_iff hw hc 2 0 a0).mp h0, (scaled_pos_iff hw hc 2 1 a1).mp h1,
      (scaled_pos_iff hw hc 2 2 a2).mp h2⟩
  · rintro ⟨h0, h1, h2⟩
    exact ⟨(scaled_pos_iff hw hc 2 0 a0).mpr h0, (scaled_pos_iff hw hc 2 1 a1).mpr h1,
      (scaled_pos_iff hw hc 2 2 a2).mpr h2⟩

theorem entry2_scaled (w c a0 a1 a2 a3 : ℝ) :
    entry2 (scaled w c 3 0 a0) (scaled w c 3 1 a1) (scaled w c 3 2 a2) (scaled w c 3 3 a3)
      = w ^ 3 / c ^ 2 * entry2 a0 a1 a2 a3 := by
  rw [entry2_eq, entry2_eq]
  show a1 * w ^ 2 / c * (a2 * w ^ 1 / c) - a0 * w ^ 3 / c * (a3 * w ^ 0 / c)
    = w ^ 3 / c ^ 2 * (a1 * a2 - a0 * a3)
  ring

/-- Order 3: the scaled verdict is the original one (exact arithmetic on the scaled coefficients). -/
theorem stable3_scale_iff {w c : ℝ} (hw : 0 < w) (hc : 0 < c) (a0 a1 a2 a3 : ℝ) :
    Stable3 (scaled w c 3 0 a0) (scaled w c 3 1 a1) (scaled w c 3 2 a2) (scaled w c 3 3 a3)
      ↔ Stable3 a0 a1 a2 a3 := by
  have hf : 0 < w ^ 3 / c ^ 2 := by positivity
  have he := entry2_scaled w c a0 a1 a2 a3
  constructor
  · rintro ⟨h0, h1, h2, h3⟩
    rw [he] at h2
    exact ⟨(scaled_pos_iff hw hc 3 0 a0).mp h0, (scaled_pos_iff hw hc 3 1 a1).mp h1, (pos_mul_iff hf).mp h2,
      (scaled_pos_iff hw hc 3 3 a3).mp h3⟩
  · rintro ⟨h0, h1, h2, h3⟩
    have h2' := (pos_mul_iff hf).mpr h2
    rw [← he] at h2'
    exact ⟨(scaled_pos_iff hw hc 3 0 a0).mpr h0, (scaled_pos_iff hw hc 3 1 a1).mpr h1, h2',
      (scaled_pos_iff hw hc 3 3 a3).mpr h3⟩

/-! ## The sign of a computed entry -/

/-- Helper (relative model): within `eta < 1` the test `> 0` is exact. -/
theorem relErr_pos_iff {eta x y : ℝ} (heta : eta < 1) (h : RelErr eta x y) : 0 < y ↔ 0 < x := by
  constructor
  · intro hy
    by_contra hx
    rcases (not_lt.mp hx).lt_or_eq with hlt | hx0
    · linarith [relErr_neg heta hlt h]
    · obtain ⟨t, -, hyt⟩ := h
      rw [hyt, hx0, zero_mul] at hy
      exact lt_irrefl 0 hy
  · intro hx
    exact relErr_pos heta hx h

/-- Entry 2 of order 3 as coded: `fl(fl(s1 s2) - fl(s0 s3))`, roundings `d1`, `d2`, `d3`. -/
def entry2Coded (s0 s1 s2 s3 d1 d2 d3 : ℝ) : ℝ := (s1 * s2 * (1 + d1) - s0 * s3 * (1 + d2)) * (1 + d3)

/-- No cancellation (`s1 s2 >= 0 >= s0 s3`): entry 2 is within `(1 + u)^2 - 1`, two roundings per path. -/
theorem entry2Coded_relErr_of_opposite {s0 s1 s2 s3 d1 d2 d3 : ℝ} (h1 : |d1| ≤ unitRoundoff)
    (h2 : |d2| ≤ unitRoundoff) (h3 : |d3| ≤ unitRoundoff) (hp : 0 ≤ s1 * s2) (hq : s0 * s3 ≤ 0) :
    RelErr ((1 + unitRoundoff) ^ 2 - 1) (entry2 s0 s1 s2 s3) (entry2Coded s0 s1 s2 s3 d1 d2 d3) := by
  have ha : RelErr unitRoundoff (s1 * s2) (s1 * s2 * (1 + d1)) := ⟨d1, h1, rfl⟩
  have hb : RelErr unitRoundoff (-(s0 * s3)) (-(s0 * s3 * (1 + d2))) := ⟨d2, h2, by ring⟩
  have hs : IsRounded (s1 * s2 * (1 + d1) + -(s0 * s3 * (1 + d2)))
      ((s1 * s2 * (1 + d1) + -(s0 * s3 * (1 + d2))) * (1 + d3)) := ⟨d3, h3, rfl⟩
  have hsum := isRounded_sum_nonneg hp (by linarith : (0 : ℝ) ≤ -(s0 * s3)) ha hb hs
  obtain ⟨t, ht, hy⟩ := hsum
  have heta : (1 + unitRoundoff) ^ 2 - 1 = unitRoundoff + unitRoundoff + unitRoundoff * unitRoundoff := by ring
  refine ⟨t, by rw [heta]; exact ht, ?_⟩
  have e1 : entry2Coded s0 s1 s2 s3 d1 d2 d3
      = (s1 * s2 * (1 + d1) + -(s0 * s3 * (1 + d2))) * (1 + d3) := by
    unfold entry2Coded
    ring
  have e2 : (s1 * s2 + -(s0 * s3)) * (1 + t) = entry2 s0 s1 s2 s3 * (1 + t) := by
    rw [entry2_eq]
    ring
  rw [e1, hy, e2]

theorem eta2_lt_one : (1 + unitRoundoff) ^ 2 - 1 < 1 := by
  unfold unitRoundoff
  norm_num

/-- No cancellation: the coded sign test of entry 2 is exact. -/
theorem entry2Coded_pos_iff_of_opposite {s0 s1 s2 s3 d1 d2 d3 : ℝ} (h1 : |d1| ≤ unitRoundoff)
    (h2 : |d2| ≤ unitRoundoff) (h3 : |d3| ≤ unitRoundoff) (hp : 0 ≤ s1 * s2) (hq : s0 * s3 ≤ 0) :
    0 < entry2Coded s0 s1 s2 s3 d1 d2 d3 ↔ 0 < entry2 s0 s1 s2 s3 :=
  relErr_pos_iff eta2_lt_one (entry2Coded_relErr_of_opposite h1 h2 h3 hp hq)

/-- Cancellation: no relative bound holds. The exact entry is `0` at `s = (1, 1, 1, 1)` while the model's coded one
(roundings `u`, `0`, `0`) is positive, so `RelErr eta` fails for every `eta`. -/
theorem cancellation_breaks_relErr :
    entry2 1 1 1 1 = 0 ∧ 0 < entry2Coded 1 1 1 1 unitRoundoff 0 0 ∧
      ∀ eta : ℝ, ¬ RelErr eta (entry2 1 1 1 1) (entry2Coded 1 1 1 1 unitRoundoff 0 0) := by
  have h0 : entry2 1 1 1 1 = 0 := by
    rw [entry2_eq]
    norm_num
  have hc : entry2Coded 1 1 1 1 unitRoundoff 0 0 = unitRoundoff := by
    unfold entry2Coded
    ring
  refine ⟨h0, by rw [hc]; exact unitRoundoff_pos, ?_⟩
  intro eta h
  obtain ⟨t, -, hy⟩ := h
  rw [h0, zero_mul, hc] at hy
  exact unitRoundoff_pos.ne' hy

/-- The coded entry 2 is within `(1 + u) u (|s1 s2| + |s0 s3|) + u |exact|` of the exact one. -/
theorem entry2Coded_error {s0 s1 s2 s3 d1 d2 d3 : ℝ} (h1 : |d1| ≤ unitRoundoff) (h2 : |d2| ≤ unitRoundoff)
    (h3 : |d3| ≤ unitRoundoff) :
    |entry2Coded s0 s1 s2 s3 d1 d2 d3 - entry2 s0 s1 s2 s3|
      ≤ (1 + unitRoundoff) * (unitRoundoff * |s1 * s2| + unitRoundoff * |s0 * s3|)
        + unitRoundoff * |entry2 s0 s1 s2 s3| := by
  have hp : RelErr unitRoundoff (s1 * s2) (s1 * s2 * (1 + d1)) := ⟨d1, h1, rfl⟩
  have hq : RelErr unitRoundoff (s0 * s3) (s0 * s3 * (1 + d2)) := ⟨d2, h2, rfl⟩
  have hy : IsRounded (s1 * s2 * (1 + d1) - s0 * s3 * (1 + d2)) (entry2Coded s0 s1 s2 s3 d1 d2 d3) :=
    ⟨d3, h3, rfl⟩
  rw [entry2_eq]
  exact rounded_sub_abs hp hq hy

/-- The sign margin: when the rounding of the two products is below the exact difference, the coded sign test of
entry 2 is exact. -/
theorem entry2Coded_sign {s0 s1 s2 s3 d1 d2 d3 : ℝ} (h1 : |d1| ≤ unitRoundoff) (h2 : |d2| ≤ unitRoundoff)
    (h3 : |d3| ≤ unitRoundoff)
    (hm : (1 + unitRoundoff) * (unitRoundoff * |s1 * s2| + unitRoundoff * |s0 * s3|)
      < (1 - unitRoundoff) * |entry2 s0 s1 s2 s3|) :
    0 < entry2Coded s0 s1 s2 s3 d1 d2 d3 ↔ 0 < entry2 s0 s1 s2 s3 := by
  have he := entry2Coded_error (s0 := s0) (s1 := s1) (s2 := s2) (s3 := s3) h1 h2 h3
  exact pos_iff_of_abs_sub_lt (lt_of_le_of_lt he (by nlinarith [hm]))

/-- With a MONOTONE rounding that fixes `0`, a positive coded entry 2 implies a positive exact one: the order-3
`stable` verdict needs no margin to be sound. -/
theorem stable3_sound_of_monotone {fl : ℝ → ℝ} (hmono : Monotone fl) (h0 : fl 0 = 0) {s0 s1 s2 s3 : ℝ}
    (hs0 : 0 < s0) (hs1 : 0 < s1) (hs3 : 0 < s3) (h : 0 < fl (fl (s1 * s2) - fl (s0 * s3))) :
    Stable3 s0 s1 s2 s3 := by
  refine ⟨hs0, hs1, ?_, hs3⟩
  rw [entry2_eq]
  by_contra hn
  have hle : s1 * s2 ≤ s0 * s3 := by linarith [not_lt.mp hn]
  have ha : fl (s1 * s2) ≤ fl (s0 * s3) := hmono hle
  have hb : fl (fl (s1 * s2) - fl (s0 * s3)) ≤ fl 0 := hmono (by linarith)
  rw [h0] at hb
  linarith

/-! ## The roots -/

/-- The order-3 criterion, sufficiency: a positive exact column puts every root in the open left half-plane. -/
theorem stable3_roots {a0 a1 a2 a3 : ℝ} (h : Stable3 a0 a1 a2 a3) (z : ℂ)
    (hz : (a0 : ℂ) * z ^ 3 + a1 * z ^ 2 + a2 * z + a3 = 0) : z.re < 0 := by
  obtain ⟨h0, h1, h2, h3⟩ := h
  rw [entry2_eq] at h2
  have ha2 : 0 < a2 := by
    by_contra hn
    nlinarith [mul_pos h0 h3, mul_nonneg h1.le (neg_nonneg.mpr (not_lt.mp hn))]
  obtain ⟨x, y⟩ := z
  have hre := congrArg Complex.re hz
  have him := congrArg Complex.im hz
  simp only [pow_succ, pow_zero, one_mul, Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.zero_re, Complex.zero_im] at hre him
  show x < 0
  by_contra hn
  have hx : 0 ≤ x := not_lt.mp hn
  have hx2 : 0 ≤ x ^ 2 := by positivity
  have hx3 : 0 ≤ x ^ 3 := by positivity
  have hfac : y * (3 * a0 * x ^ 2 - a0 * y ^ 2 + 2 * a1 * x + a2) = 0 := by linear_combination him
  rcases mul_eq_zero.mp hfac with hy | hy
  · subst hy
    have e : a0 * x ^ 3 + a1 * x ^ 2 + a2 * x + a3 = 0 := by linear_combination hre
    have p3 := mul_nonneg h0.le hx3
    have p2 := mul_nonneg h1.le hx2
    have p1 := mul_nonneg ha2.le hx
    linarith
  · have e : 8 * (a0 ^ 2 * x ^ 3) + 8 * (a0 * a1 * x ^ 2) + 2 * ((a1 ^ 2 + a0 * a2) * x) + (a1 * a2 - a0 * a3) = 0 := by
      linear_combination (-a0) * hre + (3 * a0 * x + a1) * hy
    have p3 : 0 ≤ a0 ^ 2 * x ^ 3 := by positivity
    have p2 : 0 ≤ a0 * a1 * x ^ 2 := by positivity
    have p1 : 0 ≤ (a1 ^ 2 + a0 * a2) * x := by positivity
    linarith

/-! ## The coded columns -/

/-- `table` at order 2. -/
def column2 (s0 s1 s2 : ℝ) : List ℝ := if s1 = 0 then [s0, s1, 0] else [s0, s1, s2]

/-- `table` at order 3, `e` being the computed entry 2. -/
def column3 (s0 s1 e s3 : ℝ) : List ℝ :=
  if s1 = 0 then [s0, s1, 0] else if e = 0 then [s0, s1, e, 0] else [s0, s1, e, s3]

/-- Order 2: the coded verdict is the exact one. -/
theorem column2_verdict (s0 s1 s2 : ℝ) : violatedIndex (column2 s0 s1 s2) = none ↔ Stable2 s0 s1 s2 := by
  rw [violatedIndex_none_iff]
  unfold column2 Stable2
  split_ifs with h
  · simp [h]
  · simp

/-- Order 3: the coded verdict is the sign test of the four entries, the early stops included. -/
theorem column3_verdict (s0 s1 e s3 : ℝ) :
    violatedIndex (column3 s0 s1 e s3) = none ↔ 0 < s0 ∧ 0 < s1 ∧ 0 < e ∧ 0 < s3 := by
  rw [violatedIndex_none_iff]
  unfold column3
  split_ifs with h he
  · simp [h]
  · simp [he]
  · simp

/-- When the exact entry 2 exceeds the rounding of its two products, the coded order-3 verdict is the exact one. -/
theorem column3_verdict_of_gap {s0 s1 s2 s3 d1 d2 d3 : ℝ} (h1 : |d1| ≤ unitRoundoff) (h2 : |d2| ≤ unitRoundoff)
    (h3 : |d3| ≤ unitRoundoff)
    (hm : (1 + unitRoundoff) * (unitRoundoff * |s1 * s2| + unitRoundoff * |s0 * s3|)
      < (1 - unitRoundoff) * |entry2 s0 s1 s2 s3|) :
    violatedIndex (column3 s0 s1 (entry2Coded s0 s1 s2 s3 d1 d2 d3) s3) = none ↔ Stable3 s0 s1 s2 s3 := by
  rw [column3_verdict, entry2Coded_sign h1 h2 h3 hm]
  rfl

/-- The counterexample: every root of `[1, 1 + 2^-52, 1 + 2^-52, 1 + 2^-51]` lies in the open left half-plane, yet
with the product `s1 s2` rounded to `1 + 2^-51` (within `u`; the other two operations exact) the computed margin is
`0` and the witness is entry 2. -/
theorem strictly_hurwitz_with_margin_zero :
    (∀ z : ℂ, ((1 : ℝ) : ℂ) * z ^ 3 + ((1 + 1 / 2 ^ 52 : ℝ) : ℂ) * z ^ 2 + ((1 + 1 / 2 ^ 52 : ℝ) : ℂ) * z
        + ((1 + 1 / 2 ^ 51 : ℝ) : ℂ) = 0 → z.re < 0) ∧
      ∃ d1 : ℝ, |d1| ≤ unitRoundoff ∧
        (1 + 1 / 2 ^ 52) * (1 + 1 / 2 ^ 52) * (1 + d1) = 1 + 1 / 2 ^ 51 ∧
        column3 1 (1 + 1 / 2 ^ 52)
            (entry2Coded 1 (1 + 1 / 2 ^ 52) (1 + 1 / 2 ^ 52) (1 + 1 / 2 ^ 51) d1 0 0) (1 + 1 / 2 ^ 51)
          = [1, 1 + 1 / 2 ^ 52, 0, 0] ∧
        margin 1 [1 + 1 / 2 ^ 52, 0, 0] = 0 ∧
        violatedIndex [1, 1 + 1 / 2 ^ 52, 0, 0] = some 2 := by
  refine ⟨fun z hz => stable3_roots ⟨by norm_num, by norm_num, ?_, by norm_num⟩ z hz,
    (1 + 1 / 2 ^ 51) / ((1 + 1 / 2 ^ 52) * (1 + 1 / 2 ^ 52)) - 1, ?_, by norm_num, ?_, ?_, ?_⟩
  · rw [entry2_eq]
    norm_num
  · rw [abs_le]
    constructor <;> norm_num [unitRoundoff]
  · have he : entry2Coded 1 (1 + 1 / 2 ^ 52) (1 + 1 / 2 ^ 52) (1 + 1 / 2 ^ 51)
        ((1 + 1 / 2 ^ 51) / ((1 + 1 / 2 ^ 52) * (1 + 1 / 2 ^ 52)) - 1) 0 0 = 0 := by
      unfold entry2Coded
      norm_num
    rw [he]
    unfold column3
    rw [ite_eq_right (by norm_num), ite_eq_left rfl]
  · norm_num [margin]
  · norm_num [violatedIndex, List.findIdx?_cons]

end Numerics.Lti.Stability
