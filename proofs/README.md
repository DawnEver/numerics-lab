# proofs

Machine-checked formal proofs of `numerics-lab` numerical kernels in Lean 4 + Mathlib (`proofs/lean/`).

## Layout

- `lean/Numerics/Foundations/` — shared mathematical definitions and code-independent lemmas (binds no Rust kernel directly).
- `lean/Numerics/<Module>/` — formal specifications and machine-checked proofs bound to concrete Rust kernels under `crates/numerics/src/<module>/`.

Every proof module outside `Foundations/` declares the Rust kernel(s) it proves in its module doc header (`/-! ... -/`):

```text
Bound kernel:
- `crates/numerics/src/<module>/<file>.rs`: `fn_name`
```

`tests/architecture/test_lean_bound_kernels.py` enforces that every proof module under `lean/Numerics/` (outside `Foundations/`) binds a live Rust `fn`, is imported by `lean/Numerics.lean`, and contains zero `sorry`, `admit`, `axiom`, or `native_decide` escapes.

## Building `lean/`

With Lean (`leanprover/lean4:v4.37.0-rc2` via `elan` / `lake`) available on `PATH`:

```bash
cd proofs/lean
lake exe cache get
lake build
```
