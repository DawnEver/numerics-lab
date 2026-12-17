import Lake
open Lake DSL

/-! The Lake project `Numerics`: machine-checked proofs of `numerics-lab` kernels (`proofs/README.md`).
The Lean and Mathlib pins live in `lean-toolchain` and the `require` below. -/

package «Numerics» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`relaxedAutoImplicit, false⟩,
    ⟨`autoImplicit, false⟩]

require "leanprover-community" / "mathlib" @ git "v4.37.0-rc2"

@[default_target]
lean_lib «Numerics» where
