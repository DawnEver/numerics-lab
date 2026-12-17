import Mathlib
import Numerics.Foundations.Bisection

/-!
# Batched bisection: invariant preservation, geometric width contraction, and lane decoupling

Bound kernel:
- `crates/numerics/src/nonlinear/roots.rs`: `bisect_batch`

Binding: `numerics::nonlinear::roots::bisect_batch` runs `steps` batched halving passes over `k` brackets
`[low[i], high[i]]`. On each pass it forms every midpoint `0.5 * (a + b)`, evaluates the boolean oracle `below`
once on the midpoint vector, and updates `low[i] = mid[i]` when `answers[i]` is `true` and `high[i] = mid[i]`
otherwise. Lanes do not interact: the batch result on lane `i` equals `steps` scalar bisection steps on lane `i`
under its own predicate `below i`.

Abstracted (floating point): `f64` arithmetic is modeled over `ℝ` (exact halving, no rounding, overflow, or NaN).
-/

namespace Numerics.Nonlinear.Roots

open Set
open Numerics.Foundations.Bisection

/-! ## Scalar `n`-step bisection -/

/-- `n` consecutive bisection passes on a single bracket. -/
noncomputable def bisectN (below : ℝ → Bool) : ℕ → Bracket → Bracket
  | 0, b => b
  | n + 1, b => bisectN below n (bisectStep below b)

theorem bisectN_keeps (below : ℝ → Bool) (n : ℕ) (b : Bracket) (h : Keeps below b) :
    Keeps below (bisectN below n b) := by
  induction n generalizing b with
  | zero => exact h
  | succ n ih => exact ih _ (bisectStep_keeps below b h)

/-- After `n` bisection passes, the bracket width equals `(hi - lo) / 2^n`. -/
theorem bisectN_width (below : ℝ → Bool) (n : ℕ) (b : Bracket) :
    (bisectN below n b).hi - (bisectN below n b).lo = (b.hi - b.lo) / 2 ^ n := by
  induction n generalizing b with
  | zero => simp [bisectN]
  | succ n ih =>
    simp only [bisectN]
    rw [ih, bisectStep_width]
    ring

/-- After `n` bisection passes, the bracket stays nested inside the initial `[lo, hi]`. -/
theorem bisectN_nested (below : ℝ → Bool) (n : ℕ) (b : Bracket) (h : b.lo ≤ b.hi) :
    b.lo ≤ (bisectN below n b).lo ∧ (bisectN below n b).hi ≤ b.hi := by
  induction n generalizing b with
  | zero => exact ⟨le_rfl, le_rfl⟩
  | succ n ih =>
    obtain ⟨hstep_lo, hstep_hi⟩ := bisectStep_nested below b h
    have hstep_le : (bisectStep below b).lo ≤ (bisectStep below b).hi := by
      have hw := bisectStep_width below b
      linarith
    obtain ⟨hn_lo, hn_hi⟩ := ih (bisectStep below b) hstep_le
    simp only [bisectN]
    exact ⟨le_trans hstep_lo hn_lo, le_trans hn_hi hstep_hi⟩

/-- Sign-change interpretation: with `below x := decide (f x < 0)`, `f lo * f hi ≤ 0` holds at every pass. -/
theorem bisectN_sign_change (f : ℝ → ℝ) (n : ℕ) (b : Bracket)
    (h : Keeps (fun x => decide (f x < 0)) b) :
    f (bisectN (fun x => decide (f x < 0)) n b).lo * f (bisectN (fun x => decide (f x < 0)) n b).hi ≤ 0 := by
  obtain ⟨hlo, hhi, _⟩ := bisectN_keeps _ n b h
  have h1 : f (bisectN (fun x => decide (f x < 0)) n b).lo < 0 := by simpa using hlo
  have h2 : 0 ≤ f (bisectN (fun x => decide (f x < 0)) n b).hi := by simpa using hhi
  exact mul_nonpos_of_nonpos_of_nonneg h1.le h2

/-- Root localization within tolerance: when `f` is continuous and `(hi - lo) / 2^n ≤ tol`, a true root `c` of `f`
lies inside the returned bracket within `tol` of the returned `lo`. -/
theorem bisectN_within_tol (f : ℝ → ℝ) (n : ℕ) (b : Bracket) (tol : ℝ)
    (h : Keeps (fun x => decide (f x < 0)) b) (hf : Continuous f) (htol : (b.hi - b.lo) / 2 ^ n ≤ tol) :
    ∃ c, (bisectN (fun x => decide (f x < 0)) n b).lo ≤ c ∧ c ≤ (bisectN (fun x => decide (f x < 0)) n b).hi ∧
      f c = 0 ∧ |(bisectN (fun x => decide (f x < 0)) n b).lo - c| ≤ tol := by
  obtain ⟨hlo, hhi, hle⟩ := bisectN_keeps _ n b h
  have hw := bisectN_width (fun x => decide (f x < 0)) n b
  generalize bisectN (fun x => decide (f x < 0)) n b = r at hlo hhi hle hw ⊢
  have h1 : f r.lo < 0 := by simpa using hlo
  have h2 : 0 ≤ f r.hi := by simpa using hhi
  obtain ⟨c, ⟨hc1, hc2⟩, hfc⟩ :=
    intermediate_value_Icc hle hf.continuousOn (show (0 : ℝ) ∈ Icc (f r.lo) (f r.hi) from ⟨h1.le, h2⟩)
  refine ⟨c, hc1, hc2, hfc, ?_⟩
  rw [abs_le]
  constructor <;> linarith

/-! ## Batched `k`-lane bisection -/

/-- One batched pass over `k` lanes, each lane queried with its own predicate `below i`. -/
noncomputable def bisectBatchStep {k : ℕ} (below : Fin k → ℝ → Bool) (bs : Fin k → Bracket) : Fin k → Bracket :=
  fun i => bisectStep (below i) (bs i)

/-- `n` batched passes over `k` lanes. -/
noncomputable def bisectBatchN {k : ℕ} (below : Fin k → ℝ → Bool) : ℕ → (Fin k → Bracket) → Fin k → Bracket
  | 0, bs => bs
  | n + 1, bs => bisectBatchN below n (bisectBatchStep below bs)

/-- Lane decoupling: the batched operator on lane `i` equals `n` scalar bisection steps on lane `i`. -/
theorem bisectBatchN_lane {k : ℕ} (below : Fin k → ℝ → Bool) (n : ℕ) (bs : Fin k → Bracket) (i : Fin k) :
    bisectBatchN below n bs i = bisectN (below i) n (bs i) := by
  induction n generalizing bs with
  | zero => rfl
  | succ n ih =>
    simp only [bisectBatchN, bisectN]
    rw [ih]
    rfl

/-- Every lane in a batch preserves its `Keeps` invariant across `n` passes. -/
theorem bisectBatchN_keeps {k : ℕ} (below : Fin k → ℝ → Bool) (n : ℕ) (bs : Fin k → Bracket)
    (h : ∀ i, Keeps (below i) (bs i)) (i : Fin k) :
    Keeps (below i) (bisectBatchN below n bs i) := by
  rw [bisectBatchN_lane]
  exact bisectN_keeps (below i) n (bs i) (h i)

/-- Every lane in a batch halves its width `n` times to `((bs i).hi - (bs i).lo) / 2^n`. -/
theorem bisectBatchN_width {k : ℕ} (below : Fin k → ℝ → Bool) (n : ℕ) (bs : Fin k → Bracket) (i : Fin k) :
    (bisectBatchN below n bs i).hi - (bisectBatchN below n bs i).lo = ((bs i).hi - (bs i).lo) / 2 ^ n := by
  rw [bisectBatchN_lane]
  exact bisectN_width (below i) n (bs i)

end Numerics.Nonlinear.Roots
