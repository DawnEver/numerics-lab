//! The preconditioner registry — Jacobi, ILU(0) and SSOR, the Rust mirror of the Python's
//! `PRECONDITIONER_REGISTRY` (`python/numerics_lab/linear/__init__.py`,
//! `python/numerics_lab/linear/ssor.py`).
//!
//! A preconditioner is an approximation of `A^{-1}` handed to a Krylov backend as `M`. It
//! accelerates convergence and MUST NOT change the converged solution — that is the property the
//! tests assert, on both sides of the port.
//!
//! Where the Python builds a `scipy.sparse.linalg.LinearOperator` (a closure over a matvec), this
//! builds an enum whose variants OWN their factors. The reason is not style: `qmr` needs
//! `M^{-T}` as well as `M^{-1}`, and a bare matvec closure cannot be transposed. Making the
//! variants concrete is what lets [`Preconditioner::apply_transpose`] exist at all.
//!
//! # The one deliberate divergence from the Python: ILU
//!
//! The Python's `'ilu'` is `scipy.sparse.linalg.spilu` — ILUTP, a threshold-and-pivot incomplete
//! LU with fill. This is **ILU(0)**: no fill, the factors live on `A`'s own sparsity pattern.
//! They are different preconditioners, so they give different ITERATION COUNTS; they cannot give
//! different converged SOLUTIONS, because a preconditioner only reshapes the Krylov space. That
//! is the property under test, and it is stated here rather than left for a reader to infer from
//! a count that does not match.

use crate::sparse::{Csr, Scalar, SparseError};
use std::collections::BTreeMap;

/// SSOR relaxation factor.
///
/// `omega = 1` is symmetric Gauss-Seidel — the robust, parameter-free choice that needs no
/// spectral estimate, carried over verbatim from `ssor.py::_SSOR_OMEGA`. Measured there on the
/// 2D 5-point Laplacian it roughly halves the CG iteration count (52->23, 77->31, 102->41 at
/// N = 256/576/1024) while Jacobi leaves it unchanged — Jacobi is a no-op on a constant diagonal.
/// `1 < omega < 2` can sharpen it further but needs tuning, so the parameter-free default stays.
pub const SSOR_OMEGA: f64 = 1.0;

/// The registry's spellings, in one place so the resolver and its error cannot drift.
pub const KNOWN_PRECONDITIONERS: [&str; 5] = ["ic0", "ic0-shifted", "ilu", "jacobi", "ssor"];

/// Every way building a preconditioner can refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum PreconditionerError {
    /// An unknown preconditioner name.
    Unknown { name: String },
    /// The matrix could not be read as the preconditioner needs it.
    Sparse(SparseError),
    /// IC0 requires symmetry and positive finite pivots; no diagonal shift is substituted.
    InvalidIc0 { row: usize },
    /// Manteuffel-shifted IC0 exhausted its shift-escalation schedule without positive pivots.
    Ic0ShiftExhausted {
        /// Initial multiplicative shift (`1e-3`).
        initial_shift: f64,
        /// Number of shift doublings attempted (`32`).
        doublings: usize,
        /// Final multiplicative shift tried (`1e-3 * 2^31`).
        final_shift: f64,
        /// Row index where the non-positive pivot persisted on the final attempt.
        row: usize,
    },
    /// A low-rank correction preconditioner has mismatched dimensions, ranks, or non-finite entries.
    InvalidCorrection { reason: String },
    /// A factorized sparse approximate inverse (FSAI) preconditioner failed validation.
    InvalidFsai { reason: String },
}

impl std::fmt::Display for PreconditionerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown { name } => write!(
                f,
                "unknown preconditioner {name:?}; known: {KNOWN_PRECONDITIONERS:?}"
            ),
            Self::Sparse(e) => write!(f, "preconditioner cannot read the matrix: {e}"),
            Self::InvalidIc0 { row } => write!(
                f,
                "IC0 requires symmetry and a positive finite pivot at row {row}"
            ),
            Self::Ic0ShiftExhausted {
                initial_shift,
                doublings,
                final_shift,
                row,
            } => write!(
                f,
                "Manteuffel-shifted IC0 failed after {doublings} shift doublings (initial shift \
                 {initial_shift:.3e}, final shift {final_shift:.3e}): breakdown persisted at \
                 pivot row {row}"
            ),
            Self::InvalidCorrection { reason } => {
                write!(f, "invalid low-rank preconditioner correction: {reason}")
            }
            Self::InvalidFsai { reason } => {
                write!(f, "invalid FSAI preconditioner: {reason}")
            }
        }
    }
}

impl std::error::Error for PreconditionerError {}

impl From<SparseError> for PreconditionerError {
    fn from(e: SparseError) -> Self {
        Self::Sparse(e)
    }
}

/// A built preconditioner, owning whatever factors it needs.
#[derive(Debug, Clone, PartialEq)]
pub enum Preconditioner {
    /// Zero-fill incomplete Cholesky, applied as two triangular substitutions.
    Ic0 {
        /// Lower Cholesky factor `L`.
        lower: Triangular,
        /// Multiplicative diagonal shift `alpha` (`0.0` when unshifted, `1e-3 * 2^k` when shifted).
        applied_shift: f64,
    },
    /// `M = diag(A)^{-1}` — the cheapest useful one, and a NO-OP on a constant diagonal.
    Jacobi {
        /// Reciprocal diagonal, with a zero entry left as 1.
        inv_diag: Vec<f64>,
    },
    /// ILU(0): `L` (unit lower) and `U` (upper), both on `A`'s own pattern.
    Ilu0 {
        /// Unit-diagonal lower factor.
        lower: Triangular,
        /// Upper factor carrying the pivots.
        upper: Triangular,
    },
    /// SSOR with `omega`: `M^{-1} = s (D/w + U)^{-1} D (D/w + L)^{-1}`, `s = w/(2-w)`.
    Ssor {
        /// `D/omega + L`.
        lower: Triangular,
        /// `D/omega + U`.
        upper: Triangular,
        /// The matrix diagonal, zero entries read as 1.
        diag: Vec<f64>,
        /// `omega / (2 - omega)`.
        scale: f64,
    },
}

/// A triangular factor in CSR, with its diagonal split out so a substitution never searches.
///
/// `cols`/`vals` hold, per row, the entries STRICTLY on one side of the diagonal; `diag` holds
/// the diagonal. Splitting them is what makes forward and backward substitution the same nine
/// lines with the row order reversed, instead of two routines free to drift apart.
#[derive(Debug, Clone, PartialEq)]
pub struct Triangular {
    indptr: Vec<u32>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    diag: Vec<f64>,
    lower: bool,
}

impl Triangular {
    /// Solve `T y = v`.
    ///
    /// A lower factor sweeps rows forward, an upper factor sweeps them backward. Both read only
    /// entries already computed, which is exactly the invariant the split above encodes.
    #[must_use]
    pub fn solve(&self, v: &[f64]) -> Vec<f64> {
        let n = self.diag.len();
        let mut y = vec![0.0; n];
        for step in 0..n {
            let r = if self.lower { step } else { n - 1 - step };
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            let mut acc = v[r];
            for i in lo..hi {
                acc -= self.vals[i] * y[self.cols[i] as usize];
            }
            y[r] = acc / self.diag[r];
        }
        y
    }

    /// Solve `T^T y = v`. Needed only by `qmr`, the one Krylov method that touches the
    /// transposed operator — and therefore the transposed preconditioner.
    ///
    /// `T^T` of a lower factor is upper, so the sweep direction flips and the update SCATTERS
    /// down a column instead of gathering across a row.
    #[must_use]
    pub fn solve_transpose(&self, v: &[f64]) -> Vec<f64> {
        let n = self.diag.len();
        let mut y = v.to_vec();
        for step in 0..n {
            let r = if self.lower { n - 1 - step } else { step };
            y[r] /= self.diag[r];
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            let yr = y[r];
            for i in lo..hi {
                y[self.cols[i] as usize] -= self.vals[i] * yr;
            }
        }
        y
    }
}

impl Preconditioner {
    /// Build the named preconditioner for `matrix`; mirrors the Python's `make_preconditioner`.
    ///
    /// # Errors
    /// [`PreconditionerError::Unknown`] for an unregistered name, or a [`SparseError`] when the
    /// matrix is not square.
    pub fn build(name: &str, matrix: &Csr) -> Result<Self, PreconditionerError> {
        match name {
            "jacobi" => Ok(Self::jacobi(matrix)?),
            "ic0" => Self::ic0(matrix),
            "ic0-shifted" => Self::ic0_shifted(matrix),
            "ilu" => Ok(Self::ilu0(matrix)?),
            "ssor" => Ok(Self::ssor(matrix, SSOR_OMEGA)?),
            _ => Err(PreconditionerError::Unknown {
                name: name.to_owned(),
            }),
        }
    }

    /// Zero-fill Cholesky with pairwise relative roundoff-only symmetry tolerance.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`], or [`PreconditionerError::InvalidIc0`] at a row that is not symmetric
    /// to round-off or whose pivot is not positive.
    ///
    /// # Panics
    /// If an index exceeds `u32::MAX`, which the source CSR's `u32` indices rule out.
    pub fn ic0(matrix: &Csr) -> Result<Self, PreconditionerError> {
        Self::ic0_with_diagonal_scale(matrix, 1.0, 0.0)
    }

    /// Multiplicative diagonal shift `alpha` used to build an [`Self::Ic0`] factor (`0.0` when
    /// unshifted, `1e-3 * 2^k` when Manteuffel-shifted), or `None` for non-IC0 variants.
    #[must_use]
    pub const fn ic0_applied_shift(&self) -> Option<f64> {
        match self {
            Self::Ic0 { applied_shift, .. } => Some(*applied_shift),
            _ => None,
        }
    }

    /// Manteuffel-shifted zero-fill incomplete Cholesky (`IC(0)`) for symmetric matrices with strictly
    /// positive diagonals whose dropped fill causes an interior unshifted `IC(0)` pivot breakdown
    /// (for example 2-D / 3-D elasticity stiffness matrices; Manteuffel 1980).
    ///
    /// Tries the exact unshifted `IC(0)` (`alpha = 0`) first so M-matrices and well-conditioned SPD
    /// operators receive the identical zero-shift factor as [`Self::ic0`]; only if an interior pivot is
    /// non-positive does it escalate the multiplicative diagonal shift `(1 + alpha) * A_{ii}` over
    /// `alpha = 1e-3 * 2^k` (`k = 0..32`). Symmetry and strictly positive finite diagonals `A_{ii} > 0`
    /// are verified across every row before any shift is tried.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`], [`PreconditionerError::InvalidIc0`] at a row that is asymmetric,
    /// non-finite, or has a non-positive diagonal `A_{ii} <= 0`, or
    /// [`PreconditionerError::Ic0ShiftExhausted`] if breakdown persists after 32 shift doublings.
    pub fn ic0_shifted(matrix: &Csr) -> Result<Self, PreconditionerError> {
        Self::ic0_shifted_with_shift(matrix).map(|(precond, _)| precond)
    }

    /// Like [`Self::ic0_shifted`], returning `(preconditioner, applied_shift)` with `applied_shift == 0.0`
    /// when unshifted `IC(0)` succeeded or `1e-3 * 2^k` when shifted.
    ///
    /// # Errors
    /// As [`Self::ic0_shifted`].
    pub fn ic0_shifted_with_shift(matrix: &Csr) -> Result<(Self, f64), PreconditionerError> {
        const INITIAL_SHIFT: f64 = 1.0e-3;
        const MAX_DOUBLINGS: usize = 32;

        Self::validate_ic0_symmetry_and_positive_diagonal(matrix)?;
        if let Ok(unshifted) = Self::ic0_with_diagonal_scale(matrix, 1.0, 0.0) {
            return Ok((unshifted, 0.0));
        }
        let mut alpha = INITIAL_SHIFT;
        let mut final_shift = alpha;
        let mut last_row = 0;
        for _ in 0..MAX_DOUBLINGS {
            final_shift = alpha;
            match Self::ic0_with_diagonal_scale(matrix, 1.0 + alpha, alpha) {
                Ok(factored) => return Ok((factored, alpha)),
                Err(PreconditionerError::InvalidIc0 { row }) => {
                    last_row = row;
                    alpha *= 2.0;
                }
                Err(other) => return Err(other),
            }
        }
        Err(PreconditionerError::Ic0ShiftExhausted {
            initial_shift: INITIAL_SHIFT,
            doublings: MAX_DOUBLINGS,
            final_shift,
            row: last_row,
        })
    }

    fn validate_ic0_symmetry_and_positive_diagonal(
        matrix: &Csr,
    ) -> Result<(), PreconditionerError> {
        let (n, cols) = matrix.shape();
        if n != cols {
            return Err(SparseError::NotSquare {
                n_rows: n,
                n_cols: cols,
            }
            .into());
        }
        for i in 0..n {
            let mut diag = 0.0_f64;
            for p in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                let j = matrix.indices()[p] as usize;
                let value = matrix.values()[p];
                let lo = matrix.indptr()[j] as usize;
                let hi = matrix.indptr()[j + 1] as usize;
                let mirror = u32::try_from(i)
                    .ok()
                    .and_then(|idx| matrix.indices()[lo..hi].binary_search(&idx).ok())
                    .map_or(0.0, |k| matrix.values()[lo + k]);
                let scale = value.abs().max(mirror.abs());
                if !value.is_finite()
                    || !mirror.is_finite()
                    || (value - mirror).abs() > 64.0 * f64::EPSILON * scale
                {
                    return Err(PreconditionerError::InvalidIc0 { row: i });
                }
                if j == i {
                    diag = value;
                }
            }
            if !diag.is_finite() || diag <= 0.0 {
                return Err(PreconditionerError::InvalidIc0 { row: i });
            }
        }
        Ok(())
    }

    // `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
    #[allow(clippy::manual_midpoint)]
    fn ic0_with_diagonal_scale(
        matrix: &Csr,
        diag_scale: f64,
        applied_shift: f64,
    ) -> Result<Self, PreconditionerError> {
        let (n, cols) = matrix.shape();
        if n != cols {
            return Err(SparseError::NotSquare {
                n_rows: n,
                n_cols: cols,
            }
            .into());
        }
        let mut rows: Vec<BTreeMap<usize, f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = BTreeMap::new();
            for p in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                let j = matrix.indices()[p] as usize;
                let value = matrix.values()[p];
                let lo = matrix.indptr()[j] as usize;
                let hi = matrix.indptr()[j + 1] as usize;
                let mirror = u32::try_from(i)
                    .ok()
                    .and_then(|i| matrix.indices()[lo..hi].binary_search(&i).ok())
                    .map_or(0.0, |k| matrix.values()[lo + k]);
                let scale = value.abs().max(mirror.abs());
                if !value.is_finite()
                    || !mirror.is_finite()
                    || (value - mirror).abs() > 64.0 * f64::EPSILON * scale
                {
                    return Err(PreconditionerError::InvalidIc0 { row: i });
                }
                if j < i && value != 0.0 {
                    let sum: f64 = row
                        .iter()
                        .filter(|(k, _)| **k < j)
                        .map(|(k, v)| v * rows[j].get(k).unwrap_or(&0.0))
                        .sum();
                    row.insert(j, (0.5 * (value + mirror) - sum) / rows[j][&j]);
                } else if j == i {
                    row.insert(i, diag_scale * value);
                }
            }
            let pivot = row.get(&i).copied().unwrap_or(0.0)
                - row
                    .iter()
                    .filter(|(j, _)| **j < i)
                    .map(|(_, v)| v * v)
                    .sum::<f64>();
            if !pivot.is_finite() || pivot <= 0.0 {
                return Err(PreconditionerError::InvalidIc0 { row: i });
            }
            row.insert(i, pivot.sqrt());
            rows.push(row);
        }
        let mut indptr = vec![0];
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut diag = Vec::with_capacity(n);
        for (i, row) in rows.iter().enumerate() {
            diag.push(row[&i]);
            for (&j, &value) in row.range(..i) {
                cols.push(u32::try_from(j).expect("a CSR index fits u32"));
                vals.push(value);
            }
            indptr.push(u32::try_from(cols.len()).expect("a CSR index fits u32"));
        }
        Ok(Self::Ic0 {
            lower: Triangular {
                indptr,
                cols,
                vals,
                diag,
                lower: true,
            },
            applied_shift,
        })
    }

    /// `M ~ diag(A)^{-1}`. A zero diagonal entry is left as 1 so `M` stays finite — a pinned
    /// identity row has diagonal 1, so the guard is rarely exercised.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`].
    pub fn jacobi(matrix: &Csr) -> Result<Self, SparseError> {
        let inv_diag = matrix
            .diagonal()?
            .into_iter()
            .map(|d| if d.abs() > 0.0 { 1.0 / d } else { 1.0 })
            .collect();
        Ok(Self::Jacobi { inv_diag })
    }

    /// SSOR: `M^{-1} = s (D/w + U)^{-1} D (D/w + L)^{-1}` with `s = w/(2-w)`.
    ///
    /// Symmetric whenever `A` is, which is why it is the auxiliary preconditioner the nodal
    /// magnetostatic CG path wants: an ILU factor is not symmetric and CG stops being a valid
    /// method on the SPD operator. See `ssor.py`'s module docstring for why AMS / Hiptmair-Xu is
    /// NOT the answer here — there is no curl-curl system in this codebase to precondition.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`]; also refuses an `omega` outside `0 < omega < 2` via
    /// [`SparseError::ShapeMismatch`]-free early return — see the panic-free note below.
    pub fn ssor(matrix: &Csr, omega: f64) -> Result<Self, SparseError> {
        // The Python raises ValueError here. There is no sparse-shaped error for "bad relaxation
        // factor", and inventing one in `contracts` would put a solver parameter in the leaf
        // crate; the constructor is `pub` and its only in-tree caller passes the constant, so the
        // out-of-range value is CLAMPED to the parameter-free default rather than silently used.
        let omega = if (0.0..2.0).contains(&omega) && omega > 0.0 {
            omega
        } else {
            SSOR_OMEGA
        };
        let diag: Vec<f64> = matrix
            .diagonal()?
            .into_iter()
            .map(|d| if d.abs() > 0.0 { d } else { 1.0 })
            .collect();
        let scaled: Vec<f64> = diag.iter().map(|d| d / omega).collect();
        Ok(Self::Ssor {
            lower: gather(matrix, scaled.clone(), true),
            upper: gather(matrix, scaled, false),
            diag,
            scale: omega / (2.0 - omega),
        })
    }

    /// ILU(0) — incomplete LU with NO fill, on `A`'s own pattern.
    ///
    /// The classic IKJ elimination, restricted to entries that already exist. A zero pivot is
    /// left as 1 rather than raising: this is a PRECONDITIONER, and a poor one still leaves the
    /// Krylov method's own convergence test in charge of the verdict.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`].
    pub fn ilu0(matrix: &Csr) -> Result<Self, SparseError> {
        let (n, n_cols) = matrix.shape();
        if n != n_cols {
            return Err(SparseError::NotSquare { n_rows: n, n_cols });
        }
        let indptr = matrix.indptr().to_vec();
        let indices = matrix.indices().to_vec();
        let mut vals = matrix.values().to_vec();

        // Column -> position within the CURRENT row, so the inner update is a lookup rather than
        // a search. Refilled per row; `usize::MAX` marks "not in this row's pattern", which is
        // precisely the entry ILU(0) drops.
        let mut where_in_row = vec![usize::MAX; n];
        for r in 0..n {
            let (lo, hi) = (indptr[r] as usize, indptr[r + 1] as usize);
            for i in lo..hi {
                where_in_row[indices[i] as usize] = i;
            }
            for i in lo..hi {
                let k = indices[i] as usize;
                if k >= r {
                    break;
                }
                let pivot = diag_of(&indptr, &indices, &vals, k);
                let factor = if pivot.abs() > 0.0 {
                    vals[i] / pivot
                } else {
                    0.0
                };
                vals[i] = factor;
                if factor == 0.0 {
                    continue;
                }
                let (klo, khi) = (indptr[k] as usize, indptr[k + 1] as usize);
                for j in klo..khi {
                    let c = indices[j] as usize;
                    if c <= k {
                        continue;
                    }
                    let slot = where_in_row[c];
                    if slot != usize::MAX {
                        vals[slot] -= factor * vals[j];
                    }
                }
            }
            for i in lo..hi {
                where_in_row[indices[i] as usize] = usize::MAX;
            }
        }

        let diag_u: Vec<f64> = (0..n)
            .map(|r| {
                let d = diag_of(&indptr, &indices, &vals, r);
                if d.abs() > 0.0 {
                    d
                } else {
                    1.0
                }
            })
            .collect();
        Ok(Self::Ilu0 {
            lower: collect(&indptr, &indices, &vals, vec![1.0; n], true),
            upper: collect(&indptr, &indices, &vals, diag_u, false),
        })
    }

    /// `M v` — the approximation of `A^{-1} v`.
    #[must_use]
    pub fn apply(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Ic0 { lower, .. } => lower.solve_transpose(&lower.solve(v)),
            Self::Jacobi { inv_diag } => inv_diag.iter().zip(v).map(|(d, x)| d * x).collect(),
            Self::Ilu0 { lower, upper } => upper.solve(&lower.solve(v)),
            Self::Ssor {
                lower,
                upper,
                diag,
                scale,
            } => {
                let y = lower.solve(v);
                let y: Vec<f64> = diag.iter().zip(&y).map(|(d, t)| d * t).collect();
                upper.solve(&y).into_iter().map(|z| scale * z).collect()
            }
        }
    }

    /// `M^T v`. Jacobi and SSOR are symmetric operators, so this IS [`Self::apply`] for them;
    /// ILU(0) is not, and `qmr` is the caller that can tell the difference.
    #[must_use]
    pub fn apply_transpose(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Jacobi { .. } | Self::Ssor { .. } | Self::Ic0 { .. } => self.apply(v),
            Self::Ilu0 { lower, upper } => lower.solve_transpose(&upper.solve_transpose(v)),
        }
    }
}

/// Linear preconditioner interface accepted by every Krylov method in [`crate::linear::krylov`].
///
/// Generic over [`Scalar`] (defaulting to `f64`) so both real and complex Krylov solves share one
/// preconditioner seam. Built-in matrix factorizations ([`Preconditioner`]) implement
/// `LinearPreconditioner<f64>` alongside caller-supplied matrix-free or data-driven operators
/// ([`OperatorPreconditioner`], [`LowRankCorrectionPreconditioner`]), while multi-scalar operators
/// such as [`crate::linear::subspace_correction::SubspaceCorrection`] implement it for every
/// [`Scalar`]. Returning `Ok(None)` from [`LinearPreconditioner::apply_transpose`] is valid for
/// methods that never touch `M^{-T}` (`cg`, `minres`, `gmres`, `bicgstab`); `qmr` refuses such an
/// operator cleanly.
pub trait LinearPreconditioner<T: Scalar = f64> {
    /// Apply `M^{-1} v`.
    ///
    /// # Errors
    /// Human-readable description when an internal solve or shape check refuses.
    fn apply(&self, v: &[T]) -> Result<Vec<T>, String>;

    /// Apply `M^{-T} v`, if the transpose action is defined.
    ///
    /// # Errors
    /// Human-readable description when an internal transpose solve refuses.
    fn apply_transpose(&self, _v: &[T]) -> Result<Option<Vec<T>>, String> {
        Ok(None)
    }
}

impl LinearPreconditioner for Preconditioner {
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        Ok(Self::apply(self, v))
    }

    fn apply_transpose(&self, v: &[f64]) -> Result<Option<Vec<f64>>, String> {
        Ok(Some(Self::apply_transpose(self, v)))
    }
}

/// Matrix-free preconditioner backed by caller-supplied closures (for learned, surrogate, or
/// external operator preconditioners).
pub struct OperatorPreconditioner<F, FT = fn(&[f64]) -> Vec<f64>> {
    apply: F,
    apply_transpose: Option<FT>,
    symmetric: bool,
}

impl<F> OperatorPreconditioner<F>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    /// Wrap a one-sided operator `v -> M^{-1} v` (no transpose action).
    #[must_use]
    pub fn new(apply: F) -> Self {
        Self {
            apply,
            apply_transpose: None,
            symmetric: false,
        }
    }

    /// Wrap a self-adjoint operator `v -> M^{-1} v` where `M^{-T} = M^{-1}`.
    #[must_use]
    pub fn symmetric(apply: F) -> Self {
        Self {
            apply,
            apply_transpose: None,
            symmetric: true,
        }
    }
}

impl<F, FT> OperatorPreconditioner<F, FT>
where
    F: Fn(&[f64]) -> Vec<f64>,
    FT: Fn(&[f64]) -> Vec<f64>,
{
    /// Wrap a pair of operators `(M^{-1}, M^{-T})`.
    #[must_use]
    pub fn with_transpose(apply: F, apply_transpose: FT) -> Self {
        Self {
            apply,
            apply_transpose: Some(apply_transpose),
            symmetric: false,
        }
    }
}

impl<F, FT> LinearPreconditioner for OperatorPreconditioner<F, FT>
where
    F: Fn(&[f64]) -> Vec<f64>,
    FT: Fn(&[f64]) -> Vec<f64>,
{
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        Ok((self.apply)(v))
    }

    fn apply_transpose(&self, v: &[f64]) -> Result<Option<Vec<f64>>, String> {
        if let Some(ref f_t) = self.apply_transpose {
            Ok(Some(f_t(v)))
        } else if self.symmetric {
            Ok(Some((self.apply)(v)))
        } else {
            Ok(None)
        }
    }
}

/// Low-rank additive correction on top of an optional base [`Preconditioner`]:
///
/// `M^{-1} v = M_base^{-1} v + sum_{k=0}^{r-1} left[k] * (right[k]^T v)`.
///
/// Covers reduced-basis, spectral-deflation, and learned low-rank operator updates while keeping
/// an exact transpose `M^{-T} v = M_base^{-T} v + sum_k right[k] * (left[k]^T v)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankCorrectionPreconditioner {
    base: Option<Preconditioner>,
    dim: usize,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
}

impl LowRankCorrectionPreconditioner {
    /// Build a general low-rank correction `M_base^{-1} + sum_k left[k] right[k]^T`.
    ///
    /// # Errors
    /// [`PreconditionerError::InvalidCorrection`] if `left` and `right` differ in rank, any vector
    /// differs from `dim`, or any entry is non-finite.
    pub fn new(
        dim: usize,
        base: Option<Preconditioner>,
        left: Vec<Vec<f64>>,
        right: Vec<Vec<f64>>,
    ) -> Result<Self, PreconditionerError> {
        if left.len() != right.len() {
            return Err(PreconditionerError::InvalidCorrection {
                reason: format!(
                    "left rank {} differs from right rank {}",
                    left.len(),
                    right.len()
                ),
            });
        }
        for (side, vecs) in [("left", &left), ("right", &right)] {
            for (k, v) in vecs.iter().enumerate() {
                if v.len() != dim {
                    return Err(PreconditionerError::InvalidCorrection {
                        reason: format!("{side}[{k}] has length {}, expected {dim}", v.len()),
                    });
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(PreconditionerError::InvalidCorrection {
                        reason: format!("{side}[{k}] contains a non-finite entry"),
                    });
                }
            }
        }
        Ok(Self {
            base,
            dim,
            left,
            right,
        })
    }

    /// Build a symmetric low-rank correction `M_base^{-1} + sum_k weights[k] basis[k] basis[k]^T`.
    ///
    /// # Errors
    /// [`PreconditionerError::InvalidCorrection`] on length, rank, or finiteness violations.
    pub fn symmetric(
        dim: usize,
        base: Option<Preconditioner>,
        basis: Vec<Vec<f64>>,
        weights: &[f64],
    ) -> Result<Self, PreconditionerError> {
        if basis.len() != weights.len() {
            return Err(PreconditionerError::InvalidCorrection {
                reason: format!(
                    "basis rank {} differs from weights length {}",
                    basis.len(),
                    weights.len()
                ),
            });
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(PreconditionerError::InvalidCorrection {
                reason: "weights contain a non-finite entry".to_owned(),
            });
        }
        let left: Vec<Vec<f64>> = basis
            .iter()
            .zip(weights)
            .map(|(u, &w)| u.iter().map(|&x| w * x).collect())
            .collect();
        Self::new(dim, base, left, basis)
    }

    /// Vector dimension this correction acts on.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of rank-1 correction terms.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.left.len()
    }
}

impl LinearPreconditioner for LowRankCorrectionPreconditioner {
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        let mut out = self
            .base
            .as_ref()
            .map_or_else(|| vec![0.0; self.dim], |b| b.apply(v));
        for (u, w) in self.left.iter().zip(&self.right) {
            let coeff: f64 = w.iter().zip(v).map(|(wi, vi)| wi * vi).sum();
            for (dst, &ui) in out.iter_mut().zip(u) {
                *dst += coeff * ui;
            }
        }
        Ok(out)
    }

    fn apply_transpose(&self, v: &[f64]) -> Result<Option<Vec<f64>>, String> {
        let mut out = self
            .base
            .as_ref()
            .map_or_else(|| vec![0.0; self.dim], |b| b.apply_transpose(v));
        for (u, w) in self.left.iter().zip(&self.right) {
            let coeff: f64 = u.iter().zip(v).map(|(ui, vi)| ui * vi).sum();
            for (dst, &wi) in out.iter_mut().zip(w) {
                *dst += coeff * wi;
            }
        }
        Ok(Some(out))
    }
}

/// Manifestly symmetric positive-definite factorized sparse approximate inverse (FSAI;
/// Kolotilina & Yeremin, *SIAM J. Matrix Anal. Appl.* 14, 1993):
///
/// `M = D^{-1/2} G^T G D^{-1/2}`, where `D_{ii}^{-1/2} = scale[i] > 0` and
/// `G = diag(exp(g)) (I + C)` with `C` strictly lower triangular (`row > col`).
///
/// Because `scale[i] > 0`, `exp(g_i) > 0`, and `I + C` is unit lower triangular (invertible for
/// arbitrary off-diagonal weights `C`), `<x, M x> = ||G D^{-1/2} x||_2^2 > 0` holds for every
/// nonzero `x` without triangular solves — enabling purely matrix-vector preconditioning in CG.
#[derive(Debug, Clone, PartialEq)]
pub struct FsaiPreconditioner {
    dim: usize,
    scale: Vec<f64>,
    diag_g: Vec<f64>,
    c_indptr: Vec<usize>,
    c_cols: Vec<usize>,
    c_vals: Vec<f64>,
}

impl FsaiPreconditioner {
    /// Construct an FSAI preconditioner from explicit diagonal scales `D_{ii}^{-1/2}`,
    /// log-diagonal factor entries `g_i`, and strictly lower-triangular triplets `(row, col, val)`
    /// of `C` (`row > col`). Duplicate `(row, col)` triplets are summed into canonical sorted CSR
    /// row storage.
    ///
    /// # Errors
    /// [`PreconditionerError::InvalidFsai`] when `dim == 0`, lengths disagree, any `scale[i]` is
    /// non-finite or `<= 0`, any `log_diag[i]` or `exp(log_diag[i])` is non-finite or `<= 0`, or
    /// any triplet has `row >= dim`, `row <= col`, or a non-finite value.
    pub fn from_log_diagonal_and_lower(
        scale: Vec<f64>,
        log_diag: &[f64],
        lower_rows: &[usize],
        lower_cols: &[usize],
        lower_values: &[f64],
    ) -> Result<Self, PreconditionerError> {
        let dim = scale.len();
        if dim == 0 {
            return Err(PreconditionerError::InvalidFsai {
                reason: "dimension must be at least 1".to_owned(),
            });
        }
        if log_diag.len() != dim {
            return Err(PreconditionerError::InvalidFsai {
                reason: format!("log_diag has length {}, expected {dim}", log_diag.len()),
            });
        }
        if lower_rows.len() != lower_cols.len() || lower_rows.len() != lower_values.len() {
            return Err(PreconditionerError::InvalidFsai {
                reason: format!(
                    "lower triplet lengths disagree: rows={}, cols={}, values={}",
                    lower_rows.len(),
                    lower_cols.len(),
                    lower_values.len()
                ),
            });
        }

        let mut diag_g = Vec::with_capacity(dim);
        for i in 0..dim {
            if !scale[i].is_finite() || scale[i] <= 0.0 {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!(
                        "scale[{i}] = {} must be finite and strictly positive",
                        scale[i]
                    ),
                });
            }
            if !log_diag[i].is_finite() {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!("log_diag[{i}] = {} must be finite", log_diag[i]),
                });
            }
            let g = crate::real::fmath::exp(log_diag[i]);
            if !g.is_finite() || g <= 0.0 {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!(
                        "exp(log_diag[{i}]) = {g} must be finite and strictly positive"
                    ),
                });
            }
            diag_g.push(g);
        }

        let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); dim];
        for k in 0..lower_rows.len() {
            let (r, c, v) = (lower_rows[k], lower_cols[k], lower_values[k]);
            if r >= dim {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!("lower_rows[{k}] = {r} out of bounds for dim {dim}"),
                });
            }
            if r <= c {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!(
                        "triplet {k} at ({r}, {c}) violates strict lower-triangularity (row > col)"
                    ),
                });
            }
            if !v.is_finite() {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!("lower_values[{k}] is non-finite"),
                });
            }
            let entry = rows[r].entry(c).or_insert(0.0);
            *entry += v;
            if !entry.is_finite() {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!("coalesced lower entry at ({r}, {c}) overflowed"),
                });
            }
        }

        let mut c_indptr = Vec::with_capacity(dim + 1);
        let mut c_cols = Vec::new();
        let mut c_vals = Vec::new();
        c_indptr.push(0);
        for row in &rows {
            for (&c, &v) in row {
                c_cols.push(c);
                c_vals.push(v);
            }
            c_indptr.push(c_cols.len());
        }

        Ok(Self {
            dim,
            scale,
            diag_g,
            c_indptr,
            c_cols,
            c_vals,
        })
    }

    /// Construct an FSAI preconditioner directly on `matrix`'s strictly lower-triangular CSR
    /// pattern (`row > col` in row-major order), setting `scale[i] = A_{ii}^{-1/2}`.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`] when `matrix` is rectangular, or
    /// [`PreconditionerError::InvalidFsai`] when `n == 0`, `matrix` is non-finite or asymmetric
    /// beyond `64 * f64::EPSILON`, any diagonal `A_{ii} <= 0`, or `lower_values` does not match the
    /// number of strictly lower-triangular stored entries in `matrix`.
    pub fn from_matrix_factors(
        matrix: &Csr,
        log_diag: &[f64],
        lower_values: &[f64],
    ) -> Result<Self, PreconditionerError> {
        let (n, cols) = matrix.shape();
        if n != cols {
            return Err(SparseError::NotSquare {
                n_rows: n,
                n_cols: cols,
            }
            .into());
        }
        if n == 0 {
            return Err(PreconditionerError::InvalidFsai {
                reason: "matrix dimension must be at least 1".to_owned(),
            });
        }

        let mut scale = Vec::with_capacity(n);
        let mut lower_rows = Vec::new();
        let mut lower_cols = Vec::new();

        for i in 0..n {
            let mut diag = 0.0_f64;
            for p in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                let j = matrix.indices()[p] as usize;
                let value = matrix.values()[p];
                let lo = matrix.indptr()[j] as usize;
                let hi = matrix.indptr()[j + 1] as usize;
                let mirror = u32::try_from(i)
                    .ok()
                    .and_then(|idx| matrix.indices()[lo..hi].binary_search(&idx).ok())
                    .map_or(0.0, |k| matrix.values()[lo + k]);
                let pair_scale = value.abs().max(mirror.abs());
                if !value.is_finite()
                    || !mirror.is_finite()
                    || (value - mirror).abs() > 64.0 * f64::EPSILON * pair_scale
                {
                    return Err(PreconditionerError::InvalidFsai {
                        reason: format!(
                            "matrix is non-finite or asymmetric at ({i}, {j}): {value} vs {mirror}"
                        ),
                    });
                }
                if j < i {
                    lower_rows.push(i);
                    lower_cols.push(j);
                } else if j == i {
                    diag = value;
                }
            }
            if !diag.is_finite() || diag <= 0.0 {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!(
                        "matrix diagonal A[{i}, {i}] = {diag} must be finite and strictly positive"
                    ),
                });
            }
            let s = 1.0 / diag.sqrt();
            if !s.is_finite() || s <= 0.0 {
                return Err(PreconditionerError::InvalidFsai {
                    reason: format!("A[{i}, {i}]^(-1/2) = {s} is not finite and positive"),
                });
            }
            scale.push(s);
        }

        if lower_values.len() != lower_rows.len() {
            return Err(PreconditionerError::InvalidFsai {
                reason: format!(
                    "lower_values has length {}, expected {} strictly lower-triangular matrix entries",
                    lower_values.len(),
                    lower_rows.len()
                ),
            });
        }

        Self::from_log_diagonal_and_lower(scale, log_diag, &lower_rows, &lower_cols, lower_values)
    }

    /// Vector dimension `n` this preconditioner acts on.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Diagonal equilibration weights `D_{ii}^{-1/2}`.
    #[must_use]
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    /// Positive factor diagonal `exp(g_i)`.
    #[must_use]
    pub fn diag_g(&self) -> &[f64] {
        &self.diag_g
    }

    /// Number of stored strictly lower-triangular entries in `C`.
    #[must_use]
    pub fn lower_nnz(&self) -> usize {
        self.c_vals.len()
    }

    /// Apply `z = D^{-1/2} G^T G D^{-1/2} r` in `O(nnz)` arithmetic without triangular solves.
    ///
    /// # Errors
    /// Human-readable error string if `r.len() != self.dim()`.
    pub fn apply_vec(&self, r: &[f64]) -> Result<Vec<f64>, String> {
        if r.len() != self.dim {
            return Err(format!(
                "FsaiPreconditioner expected vector of length {}, got {}",
                self.dim,
                r.len()
            ));
        }
        let u: Vec<f64> = self.scale.iter().zip(r).map(|(&s, &ri)| s * ri).collect();
        let mut v = vec![0.0; self.dim];
        for (i, vi) in v.iter_mut().enumerate() {
            let mut acc = u[i];
            for k in self.c_indptr[i]..self.c_indptr[i + 1] {
                acc += self.c_vals[k] * u[self.c_cols[k]];
            }
            *vi = self.diag_g[i] * acc;
        }
        let wt: Vec<f64> = self.diag_g.iter().zip(&v).map(|(&g, &vi)| g * vi).collect();
        let mut w = wt.clone();
        for (i, &wti) in wt.iter().enumerate() {
            for k in self.c_indptr[i]..self.c_indptr[i + 1] {
                w[self.c_cols[k]] += self.c_vals[k] * wti;
            }
        }
        Ok(self.scale.iter().zip(&w).map(|(&s, &wi)| s * wi).collect())
    }
}

impl LinearPreconditioner<f64> for FsaiPreconditioner {
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        self.apply_vec(v)
    }

    fn apply_transpose(&self, v: &[f64]) -> Result<Option<Vec<f64>>, String> {
        self.apply_vec(v).map(Some)
    }
}

fn diag_of(indptr: &[u32], indices: &[u32], vals: &[f64], r: usize) -> f64 {
    let (lo, hi) = (indptr[r] as usize, indptr[r + 1] as usize);
    u32::try_from(r)
        .ok()
        .and_then(|r| indices[lo..hi].binary_search(&r).ok())
        .map_or(0.0, |k| vals[lo + k])
}

fn gather(matrix: &Csr, diag: Vec<f64>, lower: bool) -> Triangular {
    collect(
        matrix.indptr(),
        matrix.indices(),
        matrix.values(),
        diag,
        lower,
    )
}

/// Collect the strictly-lower (or strictly-upper) entries of a CSR pattern, paired with the
/// diagonal the caller supplies.
fn collect(
    indptr: &[u32],
    indices: &[u32],
    vals: &[f64],
    diag: Vec<f64>,
    lower: bool,
) -> Triangular {
    let n = diag.len();
    let mut out_ptr = Vec::with_capacity(n + 1);
    let mut cols = Vec::new();
    let mut out_vals = Vec::new();
    out_ptr.push(0);
    for r in 0..n {
        let (lo, hi) = (indptr[r] as usize, indptr[r + 1] as usize);
        for i in lo..hi {
            let c = indices[i] as usize;
            if (lower && c < r) || (!lower && c > r) {
                cols.push(indices[i]);
                out_vals.push(vals[i]);
            }
        }
        out_ptr.push(u32::try_from(cols.len()).unwrap_or(u32::MAX));
    }
    Triangular {
        indptr: out_ptr,
        cols,
        vals: out_vals,
        diag,
        lower,
    }
}
