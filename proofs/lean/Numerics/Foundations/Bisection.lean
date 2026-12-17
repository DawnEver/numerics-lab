import Mathlib

/-!
# Generic bisection: a bracket, one halving pass, and the kept invariant

Shared definitions only: this module binds no kernel. It states the code-independent facts of one bisection pass
(the bracket halves, stays nested, and preserves the endpoint predicate invariant) reused by kernel proofs such as
`Numerics.Nonlinear.Roots`.
-/

namespace Numerics.Foundations.Bisection

/-- A bracket `[lo, hi]`. -/
structure Bracket where
  lo : ℝ
  hi : ℝ

/-- One bisection pass: the midpoint replaces `lo` when `below` holds at the midpoint, else `hi`. -/
noncomputable def bisectStep (below : ℝ → Bool) (b : Bracket) : Bracket :=
  if below ((b.lo + b.hi) / 2) then ⟨(b.lo + b.hi) / 2, b.hi⟩ else ⟨b.lo, (b.lo + b.hi) / 2⟩

/-- The bracket invariant: `lo` satisfies `below`, `hi` does not, and `lo ≤ hi`. -/
def Keeps (below : ℝ → Bool) (b : Bracket) : Prop :=
  below b.lo = true ∧ below b.hi = false ∧ b.lo ≤ b.hi

theorem bisectStep_width (below : ℝ → Bool) (b : Bracket) :
    (bisectStep below b).hi - (bisectStep below b).lo = (b.hi - b.lo) / 2 := by
  unfold bisectStep
  split_ifs <;> dsimp only <;> ring

theorem bisectStep_keeps (below : ℝ → Bool) (b : Bracket) (h : Keeps below b) :
    Keeps below (bisectStep below b) := by
  obtain ⟨hlo, hhi, hle⟩ := h
  unfold bisectStep
  by_cases hm : below ((b.lo + b.hi) / 2) = true
  · simp only [hm, if_true]
    exact ⟨hm, hhi, by linarith⟩
  · simp only [hm, Bool.false_eq_true, if_false]
    exact ⟨hlo, by simpa using hm, by linarith⟩

/-- One bisection pass never expands `[lo, hi]` and stays nested inside the prior bracket. -/
theorem bisectStep_nested (below : ℝ → Bool) (b : Bracket) (h : b.lo ≤ b.hi) :
    b.lo ≤ (bisectStep below b).lo ∧ (bisectStep below b).hi ≤ b.hi := by
  unfold bisectStep
  split_ifs <;> dsimp only <;> constructor <;> linarith

end Numerics.Foundations.Bisection
