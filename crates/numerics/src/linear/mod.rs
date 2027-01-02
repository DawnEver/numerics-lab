//! The pluggable INNER linear-solve seam — the Rust mirror of `python/numerics_lab/linear/`.
//!
//! One registry of `solve(matrix, rhs) -> x` backends, so a solve can pick a Krylov method
//! without the equation code changing. It touches no physics and no mesh: it only solves
//! `matrix @ x = rhs`.
//!
//! First principle (`AGENTS.md`): IMPLEMENT every method and characterize it. Every backend the
//! Python registers is here, each of which must reach the SAME solution as `direct` within its
//! tolerance — the linear analogue of the nonlinear "converge-to-reference" contract.
//!
//! # Where this port DIVERGES from the Python, deliberately and on the record
//!
//! 1. **`direct` is not `spsolve`.** The Python calls its `direct` backend bit-for-bit
//!    `scipy.sparse.linalg.spsolve` (`SuperLU`), "so every golden is unchanged". No Rust LU can
//!    inherit that — bit-identity is a property of an implementation. This `direct` is `faer`'s
//!    sparse LU, a DIFFERENT backend, CHARACTERIZED against the Python at a residual-based
//!    tolerance rather than equated to it. See [`direct`] and `tests/golden_linear.rs`.
//! 2. **`ilu` is ILU(0), not scipy's `spilu` (ILUTP).** Different iteration counts, the same
//!    converged solution. See [`precond`].
//! 3. **`pardiso` is not registered.** The Python's entry appears only when the optional
//!    `pypardiso` (Intel MKL) is installed, and it is not installed on this box — so there is no
//!    baseline to characterize against and nothing to port. It is an ABSENCE with a reason, not
//!    an omission. When it arrives it joins as a peer of `direct`, under the same residual guard.
//! 4. **The registry is real.** The Krylov peers and the preconditioners take `f64`; a `c64` system
//!    goes through [`solve_direct`] or [`solve_equilibrated`], each under the same two-sided guard.
//!
//! # The two-sided singular guard
//!
//! A singular direct solve is the defect this seam exists to catch. The BELT is the
//! factorization's own refusal; the SUSPENDERS are [`DIRECT_RESIDUAL_RTOL`], and it is the
//! suspenders that catch the case that actually shipped garbage — a FINITE but meaningless
//! vector that passes every finiteness check. Both apply to `faer`'s LU exactly as they applied
//! to `SuperLU`'s.

pub mod affine_trial;
pub mod amg;
pub mod arithmetic;
pub mod bordered_schur;
pub mod condense;
pub mod congruence;
pub mod constrained;
pub mod direct;
pub mod edge_projection;
pub mod gram;
pub mod harmonic;
pub mod hmatrix;
pub mod krylov;
pub mod least_squares;
pub mod nnls;
pub mod precond;
pub mod refine;
pub mod resolution;
pub mod reusable_direct;
pub mod subspace_correction;

#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use crate::sparse::{Csr, Scalar, SparseError};

pub use constrained::fixed_values::{apply_dirichlet_triplets, DirichletGroup};
pub use constrained::master_slave::{resolve_constraint_chains, Constraint, ConstraintError};
pub use constrained::pin_rows::pin_rows;
pub use direct::fill::cholesky_factor_len;
pub use krylov::{
    gmres_solve, gmres_solve_operator, GmresOptions, KrylovFailure, KrylovOutcome, Method,
    PreconditionSide, GMRES_RESTART, KRYLOV_ATOL, KRYLOV_MAXITER_FACTOR, KRYLOV_RTOL,
};
pub use precond::{
    FsaiPreconditioner, LinearPreconditioner, LowRankCorrectionPreconditioner,
    OperatorPreconditioner, Preconditioner, PreconditionerError, KNOWN_PRECONDITIONERS, SSOR_OMEGA,
};

/// Direct-solve singular guard: the largest relative residual a direct factorization may report.
///
/// Even when the factorization returns a FINITE vector for an (exactly or numerically) singular
/// system, `||A x - b|| / ||b||` is large. Rejecting above this tolerance is what makes a
/// rank-deficient reluctance network fail honestly instead of shipping garbage as `status=ok`.
/// The bound is loose (1e-6) so a well-conditioned factorization — residual ~ machine eps — always
/// passes. Verbatim from the Python's `_DIRECT_RESIDUAL_RTOL`.
pub const DIRECT_RESIDUAL_RTOL: f64 = 1e-6;

/// The registry's spellings, in one place so the resolver and its error cannot drift.
///
/// `direct` is the default. `cg`/`minres` assume a symmetric/SPD operator (the magnetostatic
/// secant stiffness is SPD-ish); `gmres`/`bicgstab`/`qmr` handle general operators.
pub const KNOWN_LINEAR_SOLVERS: [&str; 8] = [
    "auto", "bicgstab", "cg", "direct", "gmres", "iccg", "minres", "qmr",
];

/// A linear backend failed to produce a usable solution.
///
/// Raised instead of returning silent NaNs, mirroring the Python's `LinearSolveError` and the MEC
/// singular-system guard: a reference-free network or a Krylov breakdown is a hard failure the
/// caller must SEE.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearSolveError {
    /// An unregistered backend name.
    UnknownSolver {
        /// What was asked for.
        name: String,
    },
    /// An unregistered preconditioner name.
    UnknownPreconditioner(PreconditionerError),
    /// The direct factorization refused (the BELT half of the singular guard).
    Direct(direct::DirectFailure),
    /// A Krylov method did not converge or broke down.
    Krylov {
        /// Which method.
        method: &'static str,
        /// Why.
        cause: KrylovFailure,
    },
    /// A method that takes a symmetric matrix alone was given another.
    NotSymmetric {
        /// Which method.
        method: &'static str,
        /// An entry, row and column, that differs from its mirror.
        entry: [usize; 2],
    },
    /// The solution contains a NaN or an infinity.
    NonFinite {
        /// Which backend produced it.
        backend: String,
    },
    /// The SUSPENDERS half: a finite solution that does not satisfy the system.
    ///
    /// This is the one that catches what actually shipped — a rank-deficient factorization
    /// returning finite-but-meaningless numbers past every finiteness check.
    DirectResidual {
        /// The measured `||A x - b|| / ||b||`.
        residual: f64,
        /// The bound it exceeded.
        bound: f64,
    },
    /// The operator or the vectors do not agree on a shape.
    Shape(SparseError),
}

impl std::fmt::Display for LinearSolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSolver { name } => write!(
                f,
                "unknown linear solver {name:?}; known: {KNOWN_LINEAR_SOLVERS:?}. ('pardiso' is \
                 NOT registered in the Rust port: the Python entry exists only when the optional \
                 pypardiso is installed, and there is no installation here to characterize \
                 against.)"
            ),
            Self::UnknownPreconditioner(e) => write!(f, "{e}"),
            Self::NotSymmetric {
                method,
                entry: [row, column],
            } => write!(
                f,
                "{method} takes a symmetric matrix and entry ({row}, {column}) differs from its mirror -- door: \
                 \"gmres\", \"bicgstab\" or \"qmr\", which take any matrix, or \"direct\""
            ),
            Self::Direct(e) => match e {
                direct::DirectFailure::OutOfMemory { .. } => write!(
                    f,
                    "direct solver ran out of memory ({e}): the factor does not fit in the memory \
                     this process can get, which says nothing about rank -- door: fewer unknowns \
                     (a smaller rung or a coarser mesh), an iterative linear solver in place of \
                     \"direct\" (\"iccg\" for a symmetric positive-definite operator, else \"gmres\" \
                     with a preconditioner), or more memory"
                ),
                direct::DirectFailure::OverLimit { .. } => write!(
                    f,
                    "direct solver refused before it allocated ({e}) -- door: a higher limit, fewer unknowns \
                     (a smaller rung or a coarser mesh), or an iterative linear solver in place of \"direct\" \
                     (\"iccg\" for a symmetric positive-definite operator, else \"gmres\" with a preconditioner)"
                ),
                direct::DirectFailure::Singular { .. } => write!(
                    f,
                    "direct solver reports the matrix is (near-)singular ({e}); the linear system \
                     is rank-deficient -- is a gauge/reference set, and is the (loop) basis \
                     full-rank at this mesh resolution?"
                ),
                direct::DirectFailure::Shape(_)
                | direct::DirectFailure::PatternChanged
                | direct::DirectFailure::NotFactored => write!(f, "direct solver failed: {e}"),
            },
            Self::Krylov { method, cause } => {
                write!(f, "Krylov solver {method:?} failed: {cause:?}")
            }
            Self::NonFinite { backend } => write!(
                f,
                "linear solver {backend:?} produced a non-finite solution (singular system or \
                 breakdown); is a Dirichlet boundary set / is the matrix well-conditioned?"
            ),
            Self::DirectResidual { residual, bound } => write!(
                f,
                "direct solve residual ||A x - b|| / ||b|| = {residual:.3e} exceeds {bound:.0e}; \
                 the system is singular / rank-deficient (the factorization returned a finite but \
                 meaningless solution)"
            ),
            Self::Shape(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LinearSolveError {}

impl From<SparseError> for LinearSolveError {
    fn from(e: SparseError) -> Self {
        Self::Shape(e)
    }
}

/// A resolved backend: the direct factorization or one of the Krylov peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearSolver {
    /// Admissibility-based ICCG with guarded direct fallback; no timing crossover claimed.
    Auto,
    /// CG with IC0, never ILU under another name.
    Iccg,
    /// Sparse LU.
    Direct,
    /// One of the Krylov family.
    Krylov(Method),
}

impl LinearSolver {
    /// Resolve a backend name; `None` -> the default `direct`.
    ///
    /// # Errors
    /// [`LinearSolveError::UnknownSolver`].
    pub fn resolve(name: Option<&str>) -> Result<Self, LinearSolveError> {
        match name {
            None | Some("direct") => Ok(Self::Direct),
            Some("auto") => Ok(Self::Auto),
            Some("iccg") => Ok(Self::Iccg),
            Some(other) => Method::from_name(other).map(Self::Krylov).ok_or_else(|| {
                LinearSolveError::UnknownSolver {
                    name: other.to_owned(),
                }
            }),
        }
    }

    /// The registry spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Auto => "auto",
            Self::Iccg => "iccg",
            Self::Krylov(m) => m.name(),
        }
    }

    /// Does this backend assume a symmetric / SPD operator?
    #[must_use]
    pub const fn requires_symmetric(self) -> bool {
        match self {
            Self::Direct | Self::Auto => false,
            Self::Iccg => true,
            Self::Krylov(m) => m.requires_symmetric(),
        }
    }
}

/// Whether the named linear backend assumes a symmetric/SPD operator (`cg` / `minres`).
///
/// Mirrors the Python's `requires_symmetric`. An unknown name is `false` rather than an error,
/// matching the Python's `getattr(..., False)` — this is a QUERY about a tag, and the resolver is
/// where an unknown name is refused.
#[must_use]
pub fn requires_symmetric(name: &str) -> bool {
    LinearSolver::resolve(Some(name)).is_ok_and(LinearSolver::requires_symmetric)
}

/// How far two mirrored entries may differ before a matrix is not symmetric, over the root of the product of their two
/// diagonals or over the entry itself, whichever is more (a constraint's row has no diagonal): far above the rounding of an assembly or of a reduction, far below any term that has a direction.
const ASYMMETRY: f64 = 1e-8;

/// An entry `[row, column]` of the square `matrix` whose mirror differs by more than [`ASYMMETRY`]; none where it is
/// symmetric. Measured against the diagonal, so neither the unit nor the scale of an unknown decides.
fn asymmetric_entry(matrix: &Csr) -> Option<[usize; 2]> {
    let (indptr, indices, values) = (matrix.indptr(), matrix.indices(), matrix.values());
    let at = |row: usize, column: usize| {
        let span = indptr[row] as usize..indptr[row + 1] as usize;
        let found = indices[span.clone()]
            .binary_search(&u32::try_from(column).ok()?)
            .ok()?;
        Some(values[span.start + found])
    };
    let (rows, columns) = matrix.shape();
    if rows != columns {
        return None;
    }
    let diagonal: Vec<f64> = (0..rows)
        .map(|row| at(row, row).unwrap_or(0.0).abs())
        .collect();
    (0..rows).find_map(|row| {
        (indptr[row] as usize..indptr[row + 1] as usize).find_map(|k| {
            let column = indices[k] as usize;
            let apart = (values[k] - at(column, row).unwrap_or(0.0)).abs();
            let scale = (diagonal[row] * diagonal[column])
                .sqrt()
                .max(values[k].abs());
            (apart > ASYMMETRY * scale).then_some([row, column])
        })
    })
}

/// A system whose held rows are lifted out of the others: the matrix, its right-hand side and the indices of those rows.
type Lifted = (Csr, Vec<f64>, Vec<usize>);

/// What `method` solves in place of `matrix` where it takes a symmetric one alone: `None` for the system as it stands,
/// else the system with its held rows lifted, where their rows alone made it unsymmetric.
///
/// # Errors
/// [`LinearSolveError::NotSymmetric`] for a matrix that is not symmetric even so: such a method would end at a
/// wrong answer or at none, and say neither why nor what to take.
fn symmetric_form(
    method: Method,
    matrix: &Csr,
    rhs: &[f64],
) -> Result<Option<Lifted>, LinearSolveError> {
    if !method.requires_symmetric() || asymmetric_entry(matrix).is_none() {
        return Ok(None);
    }
    let lifted = constrained::fixed_values::lift_identity_rows(matrix, rhs)
        .map_err(LinearSolveError::Shape)?;
    match asymmetric_entry(&lifted.0) {
        None => Ok(Some(lifted)),
        Some(entry) => Err(LinearSolveError::NotSymmetric {
            method: method.name(),
            entry,
        }),
    }
}

/// Solve `matrix @ x = rhs` with the named backend, guarding a non-finite or wrong result.
///
/// `linear_solver = None` is the default `direct`. A Krylov backend may take an optional
/// `preconditioner` (`jacobi` / `ilu` / `ssor`) and a warm-start `x0`. The finite-solution guard
/// is uniform across backends, and the direct residual guard rides on top of it.
///
/// The residual guard is applied ONLY to `direct`: the Krylov backends already refuse on their
/// own convergence test, and asserting a second (looser) residual on top of theirs would clash
/// with their stop criterion.
///
/// # Errors
/// [`LinearSolveError`] — never a wrong `x` returned as a success.
pub fn solve_linear_system(
    matrix: &Csr,
    rhs: &[f64],
    linear_solver: Option<&str>,
    preconditioner: Option<&str>,
    x0: Option<&[f64]>,
) -> Result<Vec<f64>, LinearSolveError> {
    solve_linear_system_with_tolerances(
        matrix,
        rhs,
        linear_solver,
        preconditioner,
        x0,
        (KRYLOV_RTOL, KRYLOV_ATOL),
    )
}

/// Linear seam with explicit (relative, absolute) Krylov tolerances.
///
/// # Errors
/// An invalid tolerance, an unknown solver or preconditioner, a shape mismatch, or the backend's own
/// failure, a non-finite solution or a direct residual past its bound, each as its [`LinearSolveError`].
///
/// # Panics
/// Never: a preconditioner is unwrapped only after it was seen present.
pub fn solve_linear_system_with_tolerances(
    matrix: &Csr,
    rhs: &[f64],
    linear_solver: Option<&str>,
    preconditioner: Option<&str>,
    x0: Option<&[f64]>,
    tolerances: (f64, f64),
) -> Result<Vec<f64>, LinearSolveError> {
    if !tolerances.0.is_finite()
        || tolerances.0 < 0.0
        || !tolerances.1.is_finite()
        || tolerances.1 < 0.0
        || (tolerances.0 == 0.0 && tolerances.1 == 0.0)
    {
        return Err(LinearSolveError::Krylov {
            method: "tolerance",
            cause: KrylovFailure::InvalidTolerance,
        });
    }
    let backend = LinearSolver::resolve(linear_solver)?;
    let x = match backend {
        LinearSolver::Auto => {
            if let Ok(x) =
                solve_linear_system_with_tolerances(matrix, rhs, Some("iccg"), None, x0, tolerances)
            {
                return Ok(x);
            }
            return solve_linear_system(matrix, rhs, Some("direct"), None, x0);
        }
        LinearSolver::Iccg => {
            let ic_name = match preconditioner {
                None | Some("ic0") => "ic0",
                Some("ic0-shifted") => "ic0-shifted",
                Some(other) => {
                    return Err(LinearSolveError::UnknownPreconditioner(
                        PreconditionerError::Unknown {
                            name: other.to_owned(),
                        },
                    ));
                }
            };
            let (matrix, rhs, pinned) = constrained::fixed_values::lift_identity_rows(matrix, rhs)
                .map_err(LinearSolveError::Shape)?;
            let mut seed = x0.map_or_else(|| vec![0.0; rhs.len()], <[f64]>::to_vec);
            if seed.len() != rhs.len() {
                return Err(LinearSolveError::Shape(SparseError::ShapeMismatch {
                    expected: rhs.len(),
                    got: seed.len(),
                }));
            }
            for index in pinned {
                seed[index] = rhs[index];
            }
            let m = Preconditioner::build(ic_name, &matrix)
                .map_err(LinearSolveError::UnknownPreconditioner)?;
            Method::Cg
                .solve_with_tolerances(
                    &matrix,
                    &rhs,
                    Some(&seed),
                    Some(&m),
                    tolerances.0,
                    tolerances.1,
                )
                .map_err(|cause| LinearSolveError::Krylov {
                    method: "iccg",
                    cause,
                })?
                .x
        }
        LinearSolver::Direct => {
            // The Python builds no preconditioner for the direct path; an unknown NAME on that
            // path therefore goes unreported there. Resolving it here anyway means a typo is
            // refused rather than silently ignored, which is the same defect class the rest of
            // this module exists to close.
            if let Some(name) = preconditioner {
                Preconditioner::build(name, matrix)
                    .map_err(LinearSolveError::UnknownPreconditioner)?;
            }
            direct::solve(matrix, rhs).map_err(LinearSolveError::Direct)?
        }
        LinearSolver::Krylov(method) => {
            return solve_krylov_with_named_preconditioner(
                method,
                matrix,
                rhs,
                preconditioner,
                x0,
                tolerances,
            )
            .map(|outcome| outcome.x);
        }
    };
    check_finite(&x, backend.name())?;
    if matches!(backend, LinearSolver::Direct) {
        check_direct_residual(matrix, rhs, &x)?;
    }
    Ok(x)
}

fn validate_krylov_tolerances(tolerances: (f64, f64)) -> Result<(), LinearSolveError> {
    if !tolerances.0.is_finite()
        || tolerances.0 < 0.0
        || !tolerances.1.is_finite()
        || tolerances.1 < 0.0
        || (tolerances.0 == 0.0 && tolerances.1 == 0.0)
    {
        return Err(LinearSolveError::Krylov {
            method: "tolerance",
            cause: KrylovFailure::InvalidTolerance,
        });
    }
    Ok(())
}

fn is_pairwise_symmetric(matrix: &Csr) -> bool {
    let (n, cols) = matrix.shape();
    if n != cols {
        return false;
    }
    for i in 0..n {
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
                return false;
            }
        }
    }
    true
}

/// Solve `matrix @ x = rhs` with an explicit [`LinearPreconditioner`] instance (`FsaiPreconditioner`,
/// `LowRankCorrectionPreconditioner`, `OperatorPreconditioner`, or [`Preconditioner`]) at default
/// Krylov tolerances.
///
/// # Errors
/// As [`solve_linear_system_with_preconditioner_and_tolerances`].
pub fn solve_linear_system_with_preconditioner(
    matrix: &Csr,
    rhs: &[f64],
    linear_solver: Option<&str>,
    preconditioner: Option<&dyn LinearPreconditioner<f64>>,
    x0: Option<&[f64]>,
) -> Result<Vec<f64>, LinearSolveError> {
    solve_linear_system_with_preconditioner_and_tolerances(
        matrix,
        rhs,
        linear_solver,
        preconditioner,
        x0,
        (KRYLOV_RTOL, KRYLOV_ATOL),
    )
}

/// Solve `matrix @ x = rhs` with an explicit [`LinearPreconditioner`] instance and `(rtol, atol)`
/// Krylov tolerances.
///
/// - [`LinearSolver::Krylov`] forwards `preconditioner` directly to
///   [`Method::solve_with_operator_and_tolerances`].
/// - [`LinearSolver::Auto`] with `Some(pc)` attempts preconditioned CG on symmetric operators first
///   and falls back to guarded `direct`; with `None` it delegates to [`solve_linear_system_with_tolerances`].
/// - [`LinearSolver::Iccg`] refuses `Some(_)` custom preconditioner instances because `iccg` pins `IC(0)`.
/// - [`LinearSolver::Direct`] validates `Some(pc)` against the system dimension (matching
///   [`solve_linear_system`], which builds/validates a named preconditioner before solving directly
///   so invalid preconditioners never pass silently) and then runs the guarded direct factorization.
///
/// # Errors
/// [`LinearSolveError`] on invalid tolerances, unknown solver, refused or failing preconditioner,
/// shape mismatch, non-convergence, non-finite solution, or direct residual failure.
pub fn solve_linear_system_with_preconditioner_and_tolerances(
    matrix: &Csr,
    rhs: &[f64],
    linear_solver: Option<&str>,
    preconditioner: Option<&dyn LinearPreconditioner<f64>>,
    x0: Option<&[f64]>,
    tolerances: (f64, f64),
) -> Result<Vec<f64>, LinearSolveError> {
    validate_krylov_tolerances(tolerances)?;
    let backend = LinearSolver::resolve(linear_solver)?;
    let x = match backend {
        LinearSolver::Auto => {
            if let Some(pc) = preconditioner {
                if is_pairwise_symmetric(matrix) {
                    if let Ok(outcome) = Method::Cg.solve_with_operator_and_tolerances(
                        matrix,
                        rhs,
                        x0,
                        Some(pc),
                        tolerances.0,
                        tolerances.1,
                    ) {
                        if check_finite(&outcome.x, "auto").is_ok() {
                            return Ok(outcome.x);
                        }
                    }
                }
                return solve_linear_system(matrix, rhs, Some("direct"), None, x0);
            }
            return solve_linear_system_with_tolerances(
                matrix,
                rhs,
                Some("auto"),
                None,
                x0,
                tolerances,
            );
        }
        LinearSolver::Iccg => {
            if preconditioner.is_some() {
                return Err(LinearSolveError::UnknownPreconditioner(
                    PreconditionerError::Unknown {
                        name: "custom operator preconditioner (iccg pins ic0 / ic0-shifted)"
                            .to_owned(),
                    },
                ));
            }
            return solve_linear_system_with_tolerances(
                matrix,
                rhs,
                Some("iccg"),
                None,
                x0,
                tolerances,
            );
        }
        LinearSolver::Direct => {
            if let Some(pc) = preconditioner {
                let (n_rows, n_cols) = matrix.shape();
                if n_rows != n_cols {
                    return Err(LinearSolveError::Shape(SparseError::NotSquare {
                        n_rows,
                        n_cols,
                    }));
                }
                if rhs.len() != n_rows {
                    return Err(LinearSolveError::Shape(SparseError::ShapeMismatch {
                        expected: n_rows,
                        got: rhs.len(),
                    }));
                }
                let probe = pc.apply(rhs).map_err(|msg| LinearSolveError::Krylov {
                    method: "direct",
                    cause: KrylovFailure::Preconditioner(msg),
                })?;
                if probe.len() != n_rows {
                    return Err(LinearSolveError::Shape(SparseError::ShapeMismatch {
                        expected: n_rows,
                        got: probe.len(),
                    }));
                }
                check_finite(&probe, "direct")?;
            }
            direct::solve(matrix, rhs).map_err(LinearSolveError::Direct)?
        }
        LinearSolver::Krylov(method) => {
            // The caller's preconditioner belongs to the matrix as it stands, so that is solved; the question is asked.
            symmetric_form(method, matrix, rhs)?;
            method
                .solve_with_operator_and_tolerances(
                    matrix,
                    rhs,
                    x0,
                    preconditioner,
                    tolerances.0,
                    tolerances.1,
                )
                .map_err(|cause| LinearSolveError::Krylov {
                    method: method.name(),
                    cause,
                })?
                .x
        }
    };
    check_finite(&x, backend.name())?;
    if matches!(backend, LinearSolver::Direct) {
        check_direct_residual(matrix, rhs, &x)?;
    }
    Ok(x)
}

/// The named Krylov registry path, retaining the inner iteration and residual evidence.
pub(crate) fn solve_krylov_with_named_preconditioner(
    method: Method,
    matrix: &Csr,
    rhs: &[f64],
    preconditioner: Option<&str>,
    seed: Option<&[f64]>,
    tolerances: (f64, f64),
) -> Result<KrylovOutcome, LinearSolveError> {
    let lifted = symmetric_form(method, matrix, rhs)?;
    let started = lifted.as_ref().map(|(_, rhs, held)| {
        let mut start = seed.map_or_else(|| vec![0.0; rhs.len()], <[f64]>::to_vec);
        for &index in held {
            if let Some(value) = start.get_mut(index) {
                *value = rhs[index];
            }
        }
        start
    });
    let (matrix, rhs, seed) = match &lifted {
        Some((matrix, rhs, _)) => (matrix, rhs.as_slice(), started.as_deref()),
        None => (matrix, rhs, seed),
    };
    let preconditioner = preconditioner
        .map(|name| Preconditioner::build(name, matrix))
        .transpose()
        .map_err(LinearSolveError::UnknownPreconditioner)?;
    let outcome = method
        .solve_with_tolerances(
            matrix,
            rhs,
            seed,
            preconditioner.as_ref(),
            tolerances.0,
            tolerances.1,
        )
        .map_err(|cause| LinearSolveError::Krylov {
            method: method.name(),
            cause,
        })?;
    check_finite(&outcome.x, method.name())?;
    Ok(outcome)
}

/// The finiteness half of the guard.
///
/// # Errors
/// [`LinearSolveError::NonFinite`].
pub fn check_finite<T: Scalar>(x: &[T], backend: &str) -> Result<(), LinearSolveError> {
    if x.iter().all(|v| Scalar::is_finite(*v)) {
        Ok(())
    } else {
        Err(LinearSolveError::NonFinite {
            backend: backend.to_owned(),
        })
    }
}

/// The SUSPENDERS: reject a direct solution whose relative residual exceeds
/// [`DIRECT_RESIDUAL_RTOL`].
///
/// Public and separate from [`solve_linear_system`] on purpose. The Python tests this half by
/// monkeypatching the registry to return finite garbage, which is the only way to reach the
/// branch — a real factorization rarely produces it on demand. Exposing the check makes the same
/// test possible here WITHOUT a mutable registry, and makes the guard a thing a caller with its
/// own factorization can reuse.
///
/// A zero-norm rhs is not judged: `||b|| = 0` has no relative residual, and `x = 0` is the answer.
/// A residual that cannot be measured (`||b||^2` overflowing) is refused, never passed; [`solve_equilibrated`] is the entry point for an operator scaled that far.
///
/// # Errors
/// [`LinearSolveError::DirectResidual`].
pub fn check_direct_residual<T: Scalar>(
    matrix: &Csr<T>,
    rhs: &[T],
    x: &[T],
) -> Result<(), LinearSolveError> {
    let b_norm = rhs.iter().map(|v| v.modulus().powi(2)).sum::<f64>().sqrt();
    if b_norm <= 0.0 {
        return Ok(());
    }
    let ax = matrix.matvec(x)?;
    // An overflowing `||b||^2` makes every finite `||A x - b||` read as 0: the guard could no
    // longer say no, so an unmeasurable norm IS the refusal (reported as a NaN residual).
    let residual = if b_norm.is_finite() {
        ax.iter()
            .zip(rhs)
            .map(|(a, b)| (*a - *b).modulus().powi(2))
            .sum::<f64>()
            .sqrt()
            / b_norm
    } else {
        f64::NAN
    };
    // Not `>`: a NaN is unordered against every bound, and must be refused.
    if !matches!(
        residual.partial_cmp(&DIRECT_RESIDUAL_RTOL),
        Some(Ordering::Less | Ordering::Equal)
    ) {
        return Err(LinearSolveError::DirectResidual {
            residual,
            bound: DIRECT_RESIDUAL_RTOL,
        });
    }
    Ok(())
}

/// The guarded direct solve over either scalar type: factorize, then refuse a non-finite solution and a
/// relative residual above [`DIRECT_RESIDUAL_RTOL`] -- the `direct` branch of
/// [`solve_linear_system`], which is the entry point for a `c64` system.
///
/// # Errors
/// [`LinearSolveError::Direct`] (the factorization refused), [`LinearSolveError::NonFinite`],
/// [`LinearSolveError::DirectResidual`].
pub fn solve_direct<T: Scalar>(matrix: &Csr<T>, rhs: &[T]) -> Result<Vec<T>, LinearSolveError> {
    let x = direct::solve(matrix, rhs).map_err(LinearSolveError::Direct)?;
    check_finite(&x, "direct")?;
    check_direct_residual(matrix, rhs, &x)?;
    Ok(x)
}

/// Solve `matrix @ x = rhs` after taking the operator's own scaling out of it -- the Rust mirror of
/// the Python `solve_equilibrated`.
///
/// SYMMETRIC JACOBI EQUILIBRATION, an algebraic identity: with `D = diag(1/sqrt(|a_ii|))`, solving
/// `(D A D) y = D b` and returning `D y` is the same `x` in exact arithmetic; only the
/// floating-point path differs. A row with no diagonal entry (or a zero one) passes through at unit
/// scale rather than dividing by zero, and the modulus is taken before the square root so a
/// negative or complex diagonal never produces a NaN.
///
/// The guard runs on the SCALED system, through [`solve_direct`]: the residual it refuses on is the
/// one the factorization actually saw. The scaling is a per-operator claim, not a general accuracy
/// improvement -- the Python's docstring records an operator on which it measured worse.
///
/// # Errors
/// As [`solve_direct`], plus [`LinearSolveError::Shape`] when the matrix is not square or `rhs` has
/// the wrong length.
pub fn solve_equilibrated<T: Scalar>(
    matrix: &Csr<T>,
    rhs: &[T],
) -> Result<Vec<T>, LinearSolveError> {
    let n = matrix.shape().0;
    if rhs.len() != n {
        return Err(LinearSolveError::Shape(SparseError::ShapeMismatch {
            expected: n,
            got: rhs.len(),
        }));
    }
    let s: Vec<f64> = matrix
        .diagonal()?
        .iter()
        .map(|d| {
            let m = d.modulus();
            1.0 / if m == 0.0 { 1.0 } else { m }.sqrt()
        })
        .collect();
    let mut scaled = matrix.clone();
    let (indptr, indices) = (matrix.indptr(), matrix.indices());
    let values = scaled.values_mut();
    for r in 0..n {
        for k in indptr[r] as usize..indptr[r + 1] as usize {
            values[k] = values[k].scale(s[r] * s[indices[k] as usize]);
        }
    }
    let scaled_rhs: Vec<T> = rhs.iter().zip(&s).map(|(b, si)| b.scale(*si)).collect();
    let y = solve_direct(&scaled, &scaled_rhs)?;
    Ok(y.iter().zip(&s).map(|(v, si)| v.scale(*si)).collect())
}
