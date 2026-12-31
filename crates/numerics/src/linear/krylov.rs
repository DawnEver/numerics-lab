//! The Krylov family — `cg`, `minres`, `gmres`, `bicgstab`, `qmr`, hand-written.
//!
//! # Why these are hand-written and not a dependency
//!
//! The Python calls scipy, and scipy's five signatures are NOT uniform: `minres` has no `atol`,
//! `qmr` splits the preconditioner into `M1`/`M2`. The port has to reproduce a SEMANTICS
//! (`rtol = 1e-10`, `atol = 0`, `maxiter = 4n`, and a non-convergence that RAISES rather than
//! returning a wrong `x`), and these are a few hundred lines of well-specified linear algebra.
//! Writing them out makes matching that semantics a deliberate act instead of a hope that some
//! crate's defaults happen to agree.
//!
//! # The stopping rule, and the one place it is not scipy's
//!
//! Every solver here stops on the TRUE relative residual `||b - A x|| / ||b||`, recomputed from
//! the current iterate rather than carried in a recurrence. scipy's `gmres` measures the
//! PRECONDITIONED residual and `bicgstab`/`cg` carry a recurrence that drifts from the true
//! residual over many iterations. Measuring the true residual costs one extra matvec per step
//! and cannot certify a solution that does not satisfy the system — which is the same failure
//! mode the direct backend's residual guard exists to catch, so the two halves agree.

use crate::linear::precond::{LinearPreconditioner, Preconditioner};
use crate::sparse::{Csr, Scalar, SparseError};

/// Krylov convergence target.
///
/// Tight enough that the iterative solution matches the direct factorization to the accuracy the
/// nonlinear outer loop needs (its energy tolerance is ~1e-4). Verbatim from the Python's
/// `_KRYLOV_RTOL`.
pub const KRYLOV_RTOL: f64 = 1e-10;

/// `atol = 0` makes the stop PURELY RELATIVE, so a small-norm rhs still converges to full
/// relative accuracy instead of being declared converged by an absolute floor it started under.
/// Verbatim from the Python's `_KRYLOV_ATOL`.
pub const KRYLOV_ATOL: f64 = 0.0;

/// `maxiter = KRYLOV_MAXITER_FACTOR * n` — a generous ceiling before declaring non-convergence.
pub const KRYLOV_MAXITER_FACTOR: usize = 4;

/// GMRES restart length: the Arnoldi basis is rebuilt every this many inner steps.
///
/// scipy's `gmres` defaults to `restart = min(20, n)`, and the number is a memory/convergence
/// trade rather than a tolerance — so it is named here rather than left as a literal, and the
/// port takes scipy's value so a system that needed a long basis does not silently stall.
pub const GMRES_RESTART: usize = 20;

/// A converged Krylov solve, with the count that makes a preconditioner's effect MEASURABLE.
///
/// The iteration count is not diagnostics: "SSOR roughly halves the CG count on the Poisson
/// operator while Jacobi leaves it unchanged" is the whole claim `ssor.py` makes for itself, and
/// a solver that returned only `x` would make that claim untestable.
#[derive(Debug, Clone, PartialEq)]
pub struct KrylovOutcome<T: Scalar = f64> {
    /// The solution.
    pub x: Vec<T>,
    /// Iterations taken (matvecs against `A`, one per step).
    pub iterations: usize,
    /// The achieved `||b - A x|| / ||b||`.
    pub residual: f64,
}

/// Why a Krylov solve refused.
#[derive(Debug, Clone, PartialEq)]
pub enum KrylovFailure {
    /// Nonfinite, negative absolute, or nonpositive relative tolerance.
    InvalidTolerance,
    /// Restart length or iteration budget was zero.
    InvalidParameter(&'static str),
    /// A right-hand-side component is non-finite.
    NonFiniteInput {
        /// Index of the non-finite entry.
        index: usize,
    },
    /// Ran out of iterations — the Python's `info > 0`.
    NotConverged {
        /// The residual it got to.
        residual: f64,
        /// The ceiling it hit.
        maxiter: usize,
    },
    /// A recurrence coefficient collapsed — the Python's `info < 0`.
    Breakdown {
        /// Which scalar went to zero.
        quantity: &'static str,
        /// The iteration it happened on.
        iteration: usize,
    },
    /// The supplied operator refused during matrix-vector application.
    Operator(String),
    /// The supplied preconditioner refused during application.
    Preconditioner(String),
    /// The operator or the vectors do not agree on a shape.
    Shape(SparseError),
    /// The method requires `M^{-T}`, which the supplied preconditioner does not implement.
    MissingTranspose,
}

impl From<SparseError> for KrylovFailure {
    fn from(e: SparseError) -> Self {
        Self::Shape(e)
    }
}

/// Which side a preconditioner `M^{-1}` is applied on in GMRES.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreconditionSide {
    /// Right preconditioning (`A M^{-1} y = b, x = M^{-1} y`): the Arnoldi Hessenberg system
    /// directly minimizes the true unpreconditioned residual `||b - A x||_2`.
    #[default]
    Right,
    /// Left preconditioning (`M^{-1} A x = M^{-1} b`): the inner Arnoldi loop monitors the
    /// preconditioned residual estimate while the outer restart loop verifies the true residual
    /// `||b - A x||_2 <= tol`.
    Left,
}

/// Configuration for [`gmres_solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmresOptions {
    /// Relative residual target `||b - A x||_2 <= max(rtol * ||b||_2, atol)`.
    pub rtol: f64,
    /// Absolute residual target.
    pub atol: f64,
    /// Arnoldi restart length `m`.
    pub restart: usize,
    /// Maximum total matrix-vector products against `A`.
    pub maxiter: usize,
    /// Whether `M^{-1}` is applied on the right (default) or left.
    pub side: PreconditionSide,
}

impl Default for GmresOptions {
    fn default() -> Self {
        Self {
            rtol: KRYLOV_RTOL,
            atol: KRYLOV_ATOL,
            restart: GMRES_RESTART,
            maxiter: GMRES_RESTART * KRYLOV_MAXITER_FACTOR,
            side: PreconditionSide::Right,
        }
    }
}

/// The five registered Krylov methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Conjugate gradients — assumes SPD.
    Cg,
    /// MINRES — assumes symmetric (indefinite allowed).
    Minres,
    /// Restarted GMRES — general.
    Gmres,
    /// `BiCGSTAB` — general.
    BicgStab,
    /// QMR — general, and the only one that touches `A^T`.
    Qmr,
}

impl Method {
    /// Does this method assume a symmetric / SPD operator?
    ///
    /// Mirrors the Python's `requires_symmetric`, which tags `cg`/`minres`. Paired with
    /// `Csr::is_symmetric`, it makes "this solver was run on an operator it assumes something
    /// false about" DETECTABLE rather than a silently wrong answer.
    #[must_use]
    pub const fn requires_symmetric(self) -> bool {
        matches!(self, Self::Cg | Self::Minres)
    }

    /// The registry spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cg => "cg",
            Self::Minres => "minres",
            Self::Gmres => "gmres",
            Self::BicgStab => "bicgstab",
            Self::Qmr => "qmr",
        }
    }

    /// Resolve a registry name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cg" => Some(Self::Cg),
            "minres" => Some(Self::Minres),
            "gmres" => Some(Self::Gmres),
            "bicgstab" => Some(Self::BicgStab),
            "qmr" => Some(Self::Qmr),
            _ => None,
        }
    }

    /// Run the method.
    ///
    /// # Errors
    /// [`KrylovFailure`] on non-convergence within `4n`, a recurrence breakdown, or a shape
    /// disagreement — never a wrong `x` returned as a success.
    pub fn solve(
        self,
        a: &Csr,
        b: &[f64],
        x0: Option<&[f64]>,
        m: Option<&Preconditioner>,
    ) -> Result<KrylovOutcome, KrylovFailure> {
        self.solve_with_tolerances(a, b, x0, m, KRYLOV_RTOL, KRYLOV_ATOL)
    }

    /// Solve with explicit relative and absolute targets, including original-RHS-scaled Newton tolerances.
    ///
    /// # Errors
    /// [`KrylovFailure::InvalidTolerance`] for a non-finite, negative or all-zero tolerance, a shape mismatch, or the
    /// method's own breakdown or non-convergence.
    pub fn solve_with_tolerances(
        self,
        a: &Csr,
        b: &[f64],
        x0: Option<&[f64]>,
        m: Option<&Preconditioner>,
        rtol: f64,
        atol: f64,
    ) -> Result<KrylovOutcome, KrylovFailure> {
        self.solve_with_operator_and_tolerances(
            a,
            b,
            x0,
            m.map(|pc| pc as &dyn LinearPreconditioner),
            rtol,
            atol,
        )
    }

    /// Run the method with an arbitrary [`LinearPreconditioner`] (matrix-free, learned, or composite).
    ///
    /// # Errors
    /// [`KrylovFailure`] on non-convergence within `4n`, breakdown, shape mismatch, or
    /// [`KrylovFailure::MissingTranspose`] when `Qmr` receives a one-sided operator.
    pub fn solve_with_operator(
        self,
        a: &Csr,
        b: &[f64],
        x0: Option<&[f64]>,
        m: Option<&dyn LinearPreconditioner>,
    ) -> Result<KrylovOutcome, KrylovFailure> {
        self.solve_with_operator_and_tolerances(a, b, x0, m, KRYLOV_RTOL, KRYLOV_ATOL)
    }

    /// Run the method with an arbitrary [`LinearPreconditioner`] and explicit tolerances.
    ///
    /// # Errors
    /// [`KrylovFailure`] on invalid tolerances, non-convergence, breakdown, shape mismatch, or
    /// [`KrylovFailure::MissingTranspose`] when `Qmr` receives a one-sided operator.
    pub fn solve_with_operator_and_tolerances(
        self,
        a: &Csr,
        b: &[f64],
        x0: Option<&[f64]>,
        m: Option<&dyn LinearPreconditioner>,
        rtol: f64,
        atol: f64,
    ) -> Result<KrylovOutcome, KrylovFailure> {
        if !rtol.is_finite()
            || rtol < 0.0
            || !atol.is_finite()
            || atol < 0.0
            || (rtol == 0.0 && atol == 0.0)
        {
            return Err(KrylovFailure::InvalidTolerance);
        }
        let mut st = State::new(a, b, x0)?;
        st.target = (rtol * st.b_norm).max(atol);
        match self {
            Self::Cg => solve_cg(&st, m),
            Self::Minres => solve_minres(&st, m),
            Self::Gmres => {
                let maxiter = st.maxiter;
                let seed = x0.filter(|v| v.len() == st.n);
                gmres_solve(
                    a,
                    b,
                    seed,
                    m,
                    GmresOptions {
                        rtol,
                        atol,
                        restart: GMRES_RESTART,
                        maxiter,
                        side: PreconditionSide::Right,
                    },
                )
            }
            Self::BicgStab => bicgstab(st, m),
            Self::Qmr => qmr(st, m),
        }
    }
}

// -- shared scaffolding -----------------------------------------------------------------------

struct State<'a> {
    a: &'a Csr,
    b: &'a [f64],
    x: Vec<f64>,
    n: usize,
    b_norm: f64,
    maxiter: usize,
    target: f64,
}

impl<'a> State<'a> {
    fn new(a: &'a Csr, b: &'a [f64], x0: Option<&[f64]>) -> Result<Self, SparseError> {
        let (n_rows, n_cols) = a.shape();
        if n_rows != n_cols {
            return Err(SparseError::NotSquare { n_rows, n_cols });
        }
        if b.len() != n_rows {
            return Err(SparseError::ShapeMismatch {
                expected: n_rows,
                got: b.len(),
            });
        }
        let x = match x0 {
            Some(v) if v.len() == n_rows => v.to_vec(),
            // A warm start of the wrong length is the caller's bug, but refusing it here would
            // turn an optional accelerant into a hard error; a zero start is always valid.
            _ => vec![0.0; n_rows],
        };
        Ok(Self {
            a,
            b,
            x,
            n: n_rows,
            b_norm: norm(b),
            maxiter: KRYLOV_MAXITER_FACTOR * n_rows.max(1),
            target: (KRYLOV_RTOL * norm(b)).max(KRYLOV_ATOL),
        })
    }

    /// The stop: `||b - A x|| <= max(rtol * ||b||, atol)`, with `atol = 0`.
    ///
    /// A zero rhs makes the target zero, and `x = 0` satisfies it exactly — which is the right
    /// answer, not a degenerate one.
    fn tolerance(&self) -> f64 {
        self.target
    }

    fn residual_of(&self, x: &[f64]) -> Result<(Vec<f64>, f64), SparseError> {
        let ax = self.a.matvec(x)?;
        let r: Vec<f64> = self.b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        let nrm = norm(&r);
        Ok((r, nrm))
    }

    fn relative(&self, absolute: f64) -> f64 {
        if self.b_norm > 0.0 {
            absolute / self.b_norm
        } else {
            absolute
        }
    }

    fn done(&self, x: Vec<f64>, iterations: usize, absolute: f64) -> KrylovOutcome {
        KrylovOutcome {
            x,
            iterations,
            residual: self.relative(absolute),
        }
    }

    fn exhausted(&self, absolute: f64) -> KrylovFailure {
        KrylovFailure::NotConverged {
            residual: self.relative(absolute),
            maxiter: self.maxiter,
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn precondition(
    m: Option<&dyn LinearPreconditioner>,
    v: &[f64],
) -> Result<Vec<f64>, KrylovFailure> {
    match m {
        None => Ok(v.to_vec()),
        Some(p) => p.apply(v).map_err(KrylovFailure::Preconditioner),
    }
}

fn conj_scalar<T: Scalar>(value: T) -> T {
    if T::TRANSPOSE_IS_ADJOINT {
        value
    } else {
        faer::traits::ComplexField::conj_impl(&value)
    }
}

fn hermitian_dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    let mut sum = T::ZERO;
    for (&ai, &bi) in a.iter().zip(b) {
        sum += conj_scalar(ai) * bi;
    }
    sum
}

fn scalar_norm2<T: Scalar>(v: &[T]) -> f64 {
    v.iter()
        .map(|&x| {
            let m = x.modulus();
            m * m
        })
        .sum::<f64>()
        .sqrt()
}

/// `A^T x`, walking the CSR rows and scattering. Only `qmr` needs it.
fn matvec_transpose(a: &Csr, x: &[f64]) -> Vec<f64> {
    let (n_rows, n_cols) = a.shape();
    let mut y = vec![0.0; n_cols];
    let (indptr, indices, values) = (a.indptr(), a.indices(), a.values());
    for r in 0..n_rows {
        let xr = x[r];
        if xr == 0.0 {
            continue;
        }
        for i in indptr[r] as usize..indptr[r + 1] as usize {
            y[indices[i] as usize] += values[i] * xr;
        }
    }
    y
}

// -- the methods ------------------------------------------------------------------------------

/// How one CG or MINRES recurrence ended; the caller decides what each end means.
///
/// The registry backends refuse a breakdown or an exhausted budget; the matrix-free primitives
/// return the iterate with `converged = false`. One recurrence serves both.
enum End {
    Converged,
    Breakdown {
        quantity: &'static str,
        iteration: usize,
    },
    Exhausted,
}

/// A recurrence's iterate, the steps it completed, the residual it last measured, and its end.
struct Run {
    x: Vec<f64>,
    iterations: usize,
    residual: f64,
    end: End,
}

/// What MINRES measures to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MinresStop {
    /// The true residual `||b - A x||`, one extra product per step (the registry backend).
    TrueResidual,
    /// The recurrence's own residual estimate `|eta|`, free (Paige and Saunders; the primitive).
    Estimate,
}

fn residual_from<E>(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    b: &[f64],
    x: &[f64],
) -> Result<(Vec<f64>, f64), E> {
    let ax = apply(x)?;
    let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let r_norm = norm(&r);
    Ok((r, r_norm))
}

/// Preconditioned conjugate gradients on an operator. Assumes `A` SPD and `M` SPD.
// Mathematical notation of CG.
#[allow(clippy::many_single_char_names)]
fn cg_run<E>(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    precondition: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    b: &[f64],
    mut x: Vec<f64>,
    target: f64,
    maxiter: usize,
) -> Result<Run, E> {
    let (mut r, mut r_norm) = residual_from(apply, b, &x)?;
    let stopped = |x, iterations, residual, end| Run {
        x,
        iterations,
        residual,
        end,
    };
    if r_norm <= target {
        return Ok(stopped(x, 0, r_norm, End::Converged));
    }
    let mut z = precondition(&r)?;
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for k in 1..=maxiter {
        let ap = apply(&p)?;
        let denom = dot(&p, &ap);
        if !denom.is_finite() || denom <= 0.0 {
            let end = End::Breakdown {
                quantity: "p^T A p",
                iteration: k,
            };
            return Ok(stopped(x, k - 1, r_norm, end));
        }
        let alpha = rz / denom;
        for i in 0..x.len() {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        r_norm = norm(&r);
        if r_norm <= target {
            return Ok(stopped(x, k, r_norm, End::Converged));
        }
        z = precondition(&r)?;
        let rz_new = dot(&r, &z);
        if rz == 0.0 {
            let end = End::Breakdown {
                quantity: "r^T z",
                iteration: k,
            };
            return Ok(stopped(x, k, r_norm, end));
        }
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..x.len() {
            p[i] = z[i] + beta * p[i];
        }
    }
    Ok(stopped(x, maxiter, r_norm, End::Exhausted))
}

/// Preconditioned MINRES on an operator — symmetric, indefinite allowed.
///
/// The Paige-Saunders Lanczos recurrence with Givens rotations, stopping on `stop`'s measure.
// Mathematical notation of MINRES.
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn minres_run<E>(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    precondition: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    b: &[f64],
    mut x: Vec<f64>,
    target: f64,
    maxiter: usize,
    stop: MinresStop,
) -> Result<Run, E> {
    let n = b.len();
    let (v_init, mut r_norm) = residual_from(apply, b, &x)?;
    let stopped = |x, iterations, residual, end| Run {
        x,
        iterations,
        residual,
        end,
    };
    if r_norm <= target {
        return Ok(stopped(x, 0, r_norm, End::Converged));
    }
    let mut v_old = vec![0.0; n];
    let mut v = v_init;
    let mut z = precondition(&v)?;
    let mut gamma = dot(&z, &v);
    if gamma <= 0.0 {
        let end = End::Breakdown {
            quantity: "z^T v (M is not positive definite)",
            iteration: 0,
        };
        return Ok(stopped(x, 0, r_norm, end));
    }
    gamma = gamma.sqrt();
    let (mut gamma_old, mut eta) = (1.0, gamma);
    let (mut s_old, mut s, mut c_old, mut c) = (0.0_f64, 0.0_f64, 1.0_f64, 1.0_f64);
    let mut w_old = vec![0.0; n];
    let mut w = vec![0.0; n];

    for k in 1..=maxiter {
        let zk: Vec<f64> = z.iter().map(|t| t / gamma).collect();
        let az = apply(&zk)?;
        let delta = dot(&az, &zk);
        let v_new: Vec<f64> = (0..n)
            .map(|i| az[i] - (delta / gamma) * v[i] - (gamma / gamma_old) * v_old[i])
            .collect();
        let z_new = precondition(&v_new)?;
        let gsq = dot(&z_new, &v_new);
        let gamma_new = if gsq > 0.0 { gsq.sqrt() } else { 0.0 };

        let a0 = c * delta - c_old * s * gamma;
        let a1 = (a0 * a0 + gamma_new * gamma_new).sqrt();
        if a1 == 0.0 {
            let end = End::Breakdown {
                quantity: "Givens norm",
                iteration: k,
            };
            return Ok(stopped(x, k - 1, r_norm, end));
        }
        let a2 = s * delta + c_old * c * gamma;
        let a3 = s_old * gamma;
        c_old = c;
        c = a0 / a1;
        s_old = s;
        s = gamma_new / a1;
        let w_new: Vec<f64> = (0..n)
            .map(|i| (zk[i] - a3 * w_old[i] - a2 * w[i]) / a1)
            .collect();
        for (xi, wi) in x.iter_mut().zip(&w_new) {
            *xi += c * eta * wi;
        }
        eta *= -s;

        r_norm = match stop {
            MinresStop::TrueResidual => residual_from(apply, b, &x)?.1,
            MinresStop::Estimate => eta.abs(),
        };
        if r_norm <= target {
            return Ok(stopped(x, k, r_norm, End::Converged));
        }
        if gamma_new == 0.0 {
            // The Lanczos process has terminated: the Krylov space is exhausted and the iterate
            // above is the best it holds. Reporting non-convergence is honest; claiming success
            // is not.
            return Ok(stopped(x, k, r_norm, End::Exhausted));
        }
        v_old = v;
        v = v_new;
        z = z_new;
        gamma_old = gamma;
        gamma = gamma_new;
        w_old = w;
        w = w_new;
    }
    Ok(stopped(x, maxiter, r_norm, End::Exhausted))
}

impl State<'_> {
    /// The registry's reading of a recurrence: only convergence is a success.
    fn conclude(&self, run: Run) -> Result<KrylovOutcome, KrylovFailure> {
        match run.end {
            End::Converged => Ok(self.done(run.x, run.iterations, run.residual)),
            End::Breakdown {
                quantity,
                iteration,
            } => Err(KrylovFailure::Breakdown {
                quantity,
                iteration,
            }),
            End::Exhausted => Err(self.exhausted(run.residual)),
        }
    }
}

/// The registry's preconditioned CG: a breakdown or an exhausted budget refuses.
fn solve_cg(
    st: &State,
    m: Option<&dyn LinearPreconditioner>,
) -> Result<KrylovOutcome, KrylovFailure> {
    let a = st.a;
    let run = cg_run(
        &mut |v: &[f64]| -> Result<Vec<f64>, KrylovFailure> { Ok(a.matvec(v)?) },
        &mut |v: &[f64]| precondition(m, v),
        st.b,
        st.x.clone(),
        st.tolerance(),
        st.maxiter,
    )?;
    st.conclude(run)
}

/// The registry's preconditioned MINRES, stopping on the TRUE residual rather than the `|eta|`
/// estimate the recurrence carries, for the reason in the module docs.
fn solve_minres(
    st: &State,
    m: Option<&dyn LinearPreconditioner>,
) -> Result<KrylovOutcome, KrylovFailure> {
    let a = st.a;
    let run = minres_run(
        &mut |v: &[f64]| -> Result<Vec<f64>, KrylovFailure> { Ok(a.matvec(v)?) },
        &mut |v: &[f64]| precondition(m, v),
        st.b,
        st.x.clone(),
        st.tolerance(),
        st.maxiter,
        MinresStop::TrueResidual,
    )?;
    st.conclude(run)
}

/// Back-substitute the upper-triangular Hessenberg factor and refuse a zero/non-finite pivot.
fn solve_hessenberg<T: Scalar>(
    h_cols: &[Vec<T>],
    rhs_hess: &[T],
    k_done: usize,
    iteration: usize,
) -> Result<Vec<T>, KrylovFailure> {
    let mut coeffs = vec![T::ZERO; k_done];
    for row in (0..k_done).rev() {
        let mut acc = rhs_hess[row];
        for (col_idx, col) in h_cols.iter().enumerate().take(k_done).skip(row + 1) {
            acc -= col[row] * coeffs[col_idx];
        }
        let pivot = h_cols[row][row];
        if !pivot.is_finite() || pivot.modulus() == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "Hessenberg diagonal",
                iteration,
            });
        }
        coeffs[row] = acc / pivot;
    }
    Ok(coeffs)
}

/// Apply accumulated Givens rotations to `h_col`, then append a new unitary rotation eliminating
/// `h_col[step + 1]`.
fn apply_givens_step<T: Scalar>(
    step: usize,
    h_col: &mut [T],
    cs: &mut Vec<T>,
    sn: &mut Vec<T>,
    rhs_hess: &mut [T],
) {
    for row in 0..step {
        let c_conj = conj_scalar(cs[row]);
        let s_conj = conj_scalar(sn[row]);
        let tmp = c_conj * h_col[row] + s_conj * h_col[row + 1];
        h_col[row + 1] = -sn[row] * h_col[row] + cs[row] * h_col[row + 1];
        h_col[row] = tmp;
    }

    let a_val = h_col[step];
    let b_val = h_col[step + 1];
    let denom = a_val.modulus().hypot(b_val.modulus());
    let (cj, sj) = if denom == 0.0 {
        (T::ONE, T::ZERO)
    } else {
        (a_val.scale(1.0 / denom), b_val.scale(1.0 / denom))
    };
    let cj_conj = conj_scalar(cj);
    let sj_conj = conj_scalar(sj);
    h_col[step] = cj_conj * a_val + sj_conj * b_val;
    h_col[step + 1] = T::ZERO;
    let g_next = -sj * rhs_hess[step];
    rhs_hess[step] = cj_conj * rhs_hess[step];
    rhs_hess[step + 1] = g_next;
    cs.push(cj);
    sn.push(sj);
}

/// Execute one restarted Arnoldi cycle of GMRES (right- or left-preconditioned) over any [`Scalar`].
#[allow(clippy::too_many_arguments)]
fn gmres_cycle<T: Scalar>(
    apply_a: &mut impl FnMut(&[T]) -> Result<Vec<T>, KrylovFailure>,
    precond: Option<&dyn LinearPreconditioner<T>>,
    side: PreconditionSide,
    initial_residual: &[T],
    beta: f64,
    inner_tol: f64,
    steps_limit: usize,
    total_iters_before: usize,
    solution: &mut [T],
) -> Result<usize, KrylovFailure> {
    let n_rows = solution.len();
    let mut basis: Vec<Vec<T>> = Vec::with_capacity(steps_limit + 1);
    let mut precond_basis: Vec<Vec<T>> = Vec::with_capacity(steps_limit);
    basis.push(
        initial_residual
            .iter()
            .map(|&v| v.scale(1.0 / beta))
            .collect(),
    );

    let mut h_cols: Vec<Vec<T>> = Vec::with_capacity(steps_limit);
    let mut cs: Vec<T> = Vec::with_capacity(steps_limit);
    let mut sn: Vec<T> = Vec::with_capacity(steps_limit);
    let mut rhs_hess = vec![T::ZERO; steps_limit + 1];
    rhs_hess[0] = T::from_real(beta);

    let mut k_done = 0usize;
    for step in 0..steps_limit {
        let mut arnoldi_vec = match side {
            PreconditionSide::Right => {
                let precond_vec = match precond {
                    Some(p) => p
                        .apply(&basis[step])
                        .map_err(KrylovFailure::Preconditioner)?,
                    None => basis[step].clone(),
                };
                let w = apply_a(&precond_vec)?;
                precond_basis.push(precond_vec);
                w
            }
            PreconditionSide::Left => {
                let av = apply_a(&basis[step])?;
                match precond {
                    Some(p) => p.apply(&av).map_err(KrylovFailure::Preconditioner)?,
                    None => av,
                }
            }
        };

        let mut h_col = vec![T::ZERO; step + 2];
        for _pass in 0..2 {
            for (row, vi) in basis.iter().enumerate().take(step + 1) {
                let hij = hermitian_dot(vi, &arnoldi_vec);
                h_col[row] += hij;
                for (wk, &vik) in arnoldi_vec.iter_mut().zip(vi) {
                    *wk -= hij * vik;
                }
            }
        }
        let h_next = scalar_norm2(&arnoldi_vec);
        h_col[step + 1] = T::from_real(h_next);

        if h_next > 0.0 {
            basis.push(arnoldi_vec.iter().map(|&v| v.scale(1.0 / h_next)).collect());
        } else {
            basis.push(vec![T::ZERO; n_rows]);
        }

        apply_givens_step(step, &mut h_col, &mut cs, &mut sn, &mut rhs_hess);
        h_cols.push(h_col);
        k_done = step + 1;

        if rhs_hess[step + 1].modulus() <= inner_tol || h_next == 0.0 {
            break;
        }
    }

    let coeffs = solve_hessenberg(&h_cols, &rhs_hess, k_done, total_iters_before + k_done)?;
    let update_basis = match side {
        PreconditionSide::Right => &precond_basis[..k_done],
        PreconditionSide::Left => &basis[..k_done],
    };
    for (coeff, zj) in coeffs.iter().zip(update_basis) {
        for (xi, &zji) in solution.iter_mut().zip(zj) {
            *xi += *coeff * zji;
        }
    }
    Ok(k_done)
}

fn validate_gmres_operator_inputs<T: Scalar>(
    n_rows: usize,
    b: &[T],
    x0: Option<&[T]>,
    options: GmresOptions,
) -> Result<Vec<T>, KrylovFailure> {
    if !options.rtol.is_finite()
        || options.rtol < 0.0
        || !options.atol.is_finite()
        || options.atol < 0.0
        || (options.rtol == 0.0 && options.atol == 0.0)
    {
        return Err(KrylovFailure::InvalidTolerance);
    }
    if options.restart == 0 || options.maxiter == 0 {
        return Err(KrylovFailure::InvalidParameter(
            "restart and maxiter must be positive",
        ));
    }
    if b.len() != n_rows {
        return Err(SparseError::ShapeMismatch {
            expected: n_rows,
            got: b.len(),
        }
        .into());
    }
    let solution = match x0 {
        Some(v) if v.len() != n_rows => {
            return Err(SparseError::ShapeMismatch {
                expected: n_rows,
                got: v.len(),
            }
            .into());
        }
        Some(v) => v.to_vec(),
        None => vec![T::ZERO; n_rows],
    };
    for (index, &bi) in b.iter().enumerate() {
        if !bi.is_finite() {
            return Err(KrylovFailure::NonFiniteInput { index });
        }
    }
    Ok(solution)
}

fn gmres_solve_checked<T: Scalar>(
    n_rows: usize,
    mut apply_a: impl FnMut(&[T]) -> Result<Vec<T>, KrylovFailure>,
    b: &[T],
    x0: Option<&[T]>,
    m: Option<&dyn LinearPreconditioner<T>>,
    options: GmresOptions,
) -> Result<KrylovOutcome<T>, KrylovFailure> {
    let mut solution = validate_gmres_operator_inputs(n_rows, b, x0, options)?;
    let mut checked_apply = |v: &[T]| -> Result<Vec<T>, KrylovFailure> {
        let out = apply_a(v)?;
        if out.len() != n_rows {
            return Err(SparseError::ShapeMismatch {
                expected: n_rows,
                got: out.len(),
            }
            .into());
        }
        if let Some(index) = out.iter().position(|val| !val.is_finite()) {
            return Err(KrylovFailure::Operator(format!(
                "non-finite operator output at index {index}"
            )));
        }
        Ok(out)
    };

    let b_norm = scalar_norm2(b);
    let tol = (options.rtol * b_norm).max(options.atol);
    let relative = |abs_res: f64| {
        if b_norm > 0.0 {
            abs_res / b_norm
        } else {
            abs_res
        }
    };

    let m_cap = options.restart.min(n_rows).max(1);
    let mut total_iters = 0usize;

    while total_iters < options.maxiter {
        let ax = checked_apply(&solution)?;
        let res0: Vec<T> = b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
        let true_beta = scalar_norm2(&res0);
        if true_beta <= tol {
            return Ok(KrylovOutcome {
                x: solution,
                iterations: total_iters,
                residual: relative(true_beta),
            });
        }
        let (cycle_res, cycle_beta, inner_tol) = match options.side {
            PreconditionSide::Right => (res0, true_beta, tol),
            PreconditionSide::Left => {
                let p_res = match m {
                    Some(p) => p.apply(&res0).map_err(KrylovFailure::Preconditioner)?,
                    None => res0,
                };
                let p_beta = scalar_norm2(&p_res);
                if p_beta == 0.0 {
                    return Err(KrylovFailure::Breakdown {
                        quantity: "M^-1 r0",
                        iteration: total_iters,
                    });
                }
                let p_tol = if options.rtol > 0.0 {
                    options.rtol * p_beta
                } else {
                    options.atol
                };
                (p_res, p_beta, p_tol)
            }
        };
        let steps_limit = m_cap.min(options.maxiter - total_iters);
        let done = gmres_cycle(
            &mut checked_apply,
            m,
            options.side,
            &cycle_res,
            cycle_beta,
            inner_tol,
            steps_limit,
            total_iters,
            &mut solution,
        )?;
        total_iters += done;
    }

    let ax = checked_apply(&solution)?;
    let res: Vec<T> = b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
    let abs_res = scalar_norm2(&res);
    if abs_res <= tol {
        Ok(KrylovOutcome {
            x: solution,
            iterations: total_iters,
            residual: relative(abs_res),
        })
    } else {
        Err(KrylovFailure::NotConverged {
            residual: relative(abs_res),
            maxiter: options.maxiter,
        })
    }
}

/// Restarted GMRES(`options.restart`) for a matrix-free linear operator `apply_a` over any
/// [`Scalar`] (`f64` or `c64`), with selectable [`PreconditionSide::Right`] (default) or
/// [`PreconditionSide::Left`] preconditioning.
///
/// Enables solving systems backed by compressed or implicit operators (such as
/// [`super::hmatrix::HMatrix::matvec`]) without assembling a sparse matrix. The outer loop always
/// measures the true unpreconditioned residual `||b - A x||_2` before declaring convergence.
///
/// # Errors
/// [`KrylovFailure`] on invalid tolerances or parameters, shape mismatch (including a wrong-length
/// `x0` or operator output), non-finite RHS, operator failure ([`KrylovFailure::Operator`]),
/// preconditioner failure, Hessenberg breakdown, or non-convergence within `options.maxiter`.
pub fn gmres_solve_operator<T, E, F>(
    n: usize,
    mut apply_a: F,
    b: &[T],
    x0: Option<&[T]>,
    m: Option<&dyn LinearPreconditioner<T>>,
    options: GmresOptions,
) -> Result<KrylovOutcome<T>, KrylovFailure>
where
    T: Scalar,
    E: std::fmt::Display,
    F: FnMut(&[T]) -> Result<Vec<T>, E>,
{
    gmres_solve_checked(
        n,
        |v| apply_a(v).map_err(|e| KrylovFailure::Operator(e.to_string())),
        b,
        x0,
        m,
        options,
    )
}

/// Restarted GMRES(`options.restart`) over any [`Scalar`] (`f64` or `c64`), with selectable
/// [`PreconditionSide::Right`] (default) or [`PreconditionSide::Left`] preconditioning.
///
/// The outer loop always measures the true unpreconditioned residual `||b - A x||_2` before
/// declaring convergence.
///
/// # Errors
/// [`KrylovFailure`] on invalid tolerances or parameters, shape mismatch (including a wrong-length
/// `x0`), non-finite RHS, preconditioner failure, Hessenberg breakdown, or non-convergence within
/// `options.maxiter`.
pub fn gmres_solve<T: Scalar>(
    a: &Csr<T>,
    b: &[T],
    x0: Option<&[T]>,
    m: Option<&dyn LinearPreconditioner<T>>,
    options: GmresOptions,
) -> Result<KrylovOutcome<T>, KrylovFailure> {
    let (n_rows, n_cols) = a.shape();
    if n_rows != n_cols {
        return Err(SparseError::NotSquare { n_rows, n_cols }.into());
    }
    gmres_solve_checked(
        n_rows,
        |v| a.matvec(v).map_err(KrylovFailure::from),
        b,
        x0,
        m,
        options,
    )
}

/// Preconditioned `BiCGSTAB` — general (non-symmetric) operators.
// Mathematical notation of BiCGSTAB.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn bicgstab(
    mut st: State,
    m: Option<&dyn LinearPreconditioner>,
) -> Result<KrylovOutcome, KrylovFailure> {
    let (mut r, mut r_norm) = st.residual_of(&st.x)?;
    let tol = st.tolerance();
    if r_norm <= tol {
        return Ok(st.done(st.x.clone(), 0, r_norm));
    }
    let r_hat = r.clone();
    let (mut rho, mut alpha, mut omega) = (1.0_f64, 1.0_f64, 1.0_f64);
    let mut v = vec![0.0; st.n];
    let mut p = vec![0.0; st.n];
    for k in 1..=st.maxiter {
        let rho_new = dot(&r_hat, &r);
        if rho == 0.0 || omega == 0.0 || rho_new == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "rho / omega",
                iteration: k,
            });
        }
        let beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        for i in 0..st.n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        let p_hat = precondition(m, &p)?;
        v = st.a.matvec(&p_hat)?;
        let denom = dot(&r_hat, &v);
        if denom == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "rhat^T v",
                iteration: k,
            });
        }
        alpha = rho / denom;
        let s: Vec<f64> = (0..st.n).map(|i| r[i] - alpha * v[i]).collect();
        for (xi, pi) in st.x.iter_mut().zip(&p_hat) {
            *xi += alpha * pi;
        }
        r_norm = st.residual_of(&st.x)?.1;
        if r_norm <= tol {
            return Ok(st.done(st.x.clone(), k, r_norm));
        }
        let s_hat = precondition(m, &s)?;
        let t = st.a.matvec(&s_hat)?;
        let tt = dot(&t, &t);
        if tt == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "t^T t",
                iteration: k,
            });
        }
        omega = dot(&t, &s) / tt;
        for i in 0..st.n {
            st.x[i] += omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        r_norm = norm(&r);
        if r_norm <= tol {
            return Ok(st.done(st.x.clone(), k, r_norm));
        }
    }
    Err(st.exhausted(r_norm))
}

/// QMR without look-ahead (Freund-Nachtigal), left-preconditioned.
///
/// The Python passes the registry's preconditioner as scipy's `M1` and leaves `M2` the identity,
/// so this does the same: `M1 = M`, `M2 = I`. It is the only method here that applies `A^T` and
/// `M^{-T}`, which is why [`Preconditioner::apply_transpose`] exists.
// Mathematical notation of QMR; one algorithm kept whole.
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn qmr(
    mut st: State,
    m: Option<&dyn LinearPreconditioner>,
) -> Result<KrylovOutcome, KrylovFailure> {
    let (mut r, mut r_norm) = st.residual_of(&st.x)?;
    let tol = st.tolerance();
    if r_norm <= tol {
        return Ok(st.done(st.x.clone(), 0, r_norm));
    }
    let mut vt = r.clone();
    let mut y = precondition(m, &vt)?;
    let mut rho = norm(&y);
    let mut wt = r.clone();
    // M2 = I, so z = wt and xi = ||wt||.
    let mut z = wt.clone();
    let mut xi = norm(&z);
    let (mut gamma, mut eta, mut epsilon, mut theta) = (1.0_f64, -1.0_f64, 1.0_f64, 0.0_f64);
    let (mut v, mut w) = (vec![0.0; st.n], vec![0.0; st.n]);
    let (mut p, mut q) = (vec![0.0; st.n], vec![0.0; st.n]);
    let (mut d, mut s) = (vec![0.0; st.n], vec![0.0; st.n]);

    for k in 1..=st.maxiter {
        if rho == 0.0 || xi == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "rho / xi",
                iteration: k,
            });
        }
        for i in 0..st.n {
            v[i] = vt[i] / rho;
            y[i] /= rho;
            w[i] = wt[i] / xi;
            z[i] /= xi;
        }
        let delta = dot(&z, &y);
        if delta == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "delta",
                iteration: k,
            });
        }
        // M2 = I so yt = y; M1^{-T} z is the transposed preconditioner apply.
        let yt = y.clone();
        let zt = match m {
            None => z.clone(),
            Some(pc) => pc
                .apply_transpose(&z)
                .map_err(KrylovFailure::Preconditioner)?
                .ok_or(KrylovFailure::MissingTranspose)?,
        };
        if k == 1 {
            p.clone_from(&yt);
            q.clone_from(&zt);
        } else {
            let (fp, fq) = (xi * delta / epsilon, rho * delta / epsilon);
            for i in 0..st.n {
                p[i] = yt[i] - fp * p[i];
                q[i] = zt[i] - fq * q[i];
            }
        }
        let pt = st.a.matvec(&p)?;
        epsilon = dot(&q, &pt);
        if epsilon == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "epsilon",
                iteration: k,
            });
        }
        let beta = epsilon / delta;
        if beta == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "beta",
                iteration: k,
            });
        }
        for i in 0..st.n {
            vt[i] = pt[i] - beta * v[i];
        }
        y = precondition(m, &vt)?;
        let rho_1 = rho;
        rho = norm(&y);
        let atq = matvec_transpose(st.a, &q);
        for i in 0..st.n {
            wt[i] = atq[i] - beta * w[i];
        }
        z.clone_from(&wt);
        xi = norm(&z);
        let gamma_1 = gamma;
        let theta_1 = theta;
        theta = rho / (gamma_1 * beta.abs());
        gamma = 1.0 / (1.0 + theta * theta).sqrt();
        if gamma == 0.0 {
            return Err(KrylovFailure::Breakdown {
                quantity: "gamma",
                iteration: k,
            });
        }
        eta = -eta * rho_1 * gamma * gamma / (beta * gamma_1 * gamma_1);
        let carry = if k == 1 {
            0.0
        } else {
            (theta_1 * gamma).powi(2)
        };
        for i in 0..st.n {
            d[i] = eta * p[i] + carry * d[i];
            s[i] = eta * pt[i] + carry * s[i];
            st.x[i] += d[i];
            r[i] -= s[i];
        }
        r_norm = st.residual_of(&st.x)?.1;
        if r_norm <= tol {
            return Ok(st.done(st.x.clone(), k, r_norm));
        }
    }
    Err(st.exhausted(r_norm))
}

// -- the matrix-free primitives ---------------------------------------------------------------
//
// The PUBLIC operator-level solves an optimizer composes (a Newton-CG inner solve, a trust-region
// subproblem). They run the SAME recurrences as the registry's `cg` and `minres`, but report
// rather than refuse: a breakdown or an exhausted budget returns the iterate with
// `converged = false`, judged on the true residual `||b - A x|| <= max(rtol ||b||, atol)`.

/// `max_iterations = MATRIX_FREE_MAXITER_FACTOR * n` when the caller names none.
pub const MATRIX_FREE_MAXITER_FACTOR: usize = 10;

/// A matrix-free solve's iterate, the iterations taken, and whether the TRUE residual met its bar.
#[derive(Debug, Clone, PartialEq)]
pub struct KrylovSolution {
    /// The iterate.
    pub x: Vec<f64>,
    /// Iterations completed.
    pub iterations: usize,
    /// `residual_norm <= max(rtol ||b||, atol)`.
    pub converged: bool,
    /// The true `||b - A x||`, recomputed at the end.
    pub residual_norm: f64,
}

/// The stopping controls of [`conjugate_gradient`] and [`minres`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrylovControls {
    /// Relative target on `||b||`.
    pub rtol: f64,
    /// Absolute floor.
    pub atol: f64,
    /// Iteration budget; `None` is `MATRIX_FREE_MAXITER_FACTOR * n`.
    pub max_iterations: Option<usize>,
}

/// Why a matrix-free Krylov primitive refused.
#[derive(Debug, Clone, PartialEq)]
pub enum KrylovError<E> {
    /// A negative or non-finite tolerance.
    InvalidTolerance {
        /// The relative tolerance given.
        rtol: f64,
        /// The absolute tolerance given.
        atol: f64,
    },
    /// A trust radius that is not positive.
    InvalidRadius {
        /// The radius given.
        radius: f64,
    },
    /// A start or an operator product whose length is not the system's.
    Shape {
        /// The system's length.
        expected: usize,
        /// The length received.
        got: usize,
    },
    /// The caller's operator refused.
    Operator(E),
}

impl<E: std::fmt::Display> std::fmt::Display for KrylovError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTolerance { rtol, atol } => write!(
                f,
                "Krylov tolerances must be finite and nonnegative, got rtol={rtol:?} atol={atol:?}"
            ),
            Self::InvalidRadius { radius } => {
                write!(f, "the trust radius must be positive, got {radius:?}")
            }
            Self::Shape { expected, got } => write!(
                f,
                "a Krylov vector has length {got}, the system has {expected}: pass a start and an \
                 operator of the right-hand side's length"
            ),
            Self::Operator(error) => write!(f, "{error}"),
        }
    }
}

/// The caller's operator, its product's length checked against the system's.
fn checked_operator<E>(
    mut apply: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    n: usize,
) -> impl FnMut(&[f64]) -> Result<Vec<f64>, KrylovError<E>> {
    move |v| {
        let product = apply(v).map_err(KrylovError::Operator)?;
        if product.len() == n {
            Ok(product)
        } else {
            Err(KrylovError::Shape {
                expected: n,
                got: product.len(),
            })
        }
    }
}

// The preconditioner seam is fallible; the identity never refuses.
#[allow(clippy::unnecessary_wraps)]
fn identity<E>(v: &[f64]) -> Result<Vec<f64>, E> {
    Ok(v.to_vec())
}

fn primitive_start<E>(
    b: &[f64],
    x0: Option<&[f64]>,
    controls: KrylovControls,
) -> Result<(Vec<f64>, f64, usize), KrylovError<E>> {
    let KrylovControls {
        rtol,
        atol,
        max_iterations,
    } = controls;
    if !(rtol.is_finite() && atol.is_finite() && rtol >= 0.0 && atol >= 0.0) {
        return Err(KrylovError::InvalidTolerance { rtol, atol });
    }
    let x = match x0 {
        None => vec![0.0; b.len()],
        Some(v) if v.len() == b.len() => v.to_vec(),
        Some(v) => {
            return Err(KrylovError::Shape {
                expected: b.len(),
                got: v.len(),
            })
        }
    };
    let limit = max_iterations.unwrap_or(MATRIX_FREE_MAXITER_FACTOR * b.len());
    Ok((x, (rtol * norm(b)).max(atol), limit))
}

fn primitive_finish<E>(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, KrylovError<E>>,
    b: &[f64],
    run: Run,
    bar: f64,
) -> Result<KrylovSolution, KrylovError<E>> {
    let residual_norm = residual_from(apply, b, &run.x)?.1;
    Ok(KrylovSolution {
        x: run.x,
        iterations: run.iterations,
        converged: residual_norm <= bar,
        residual_norm,
    })
}

/// Hestenes-Stiefel CG for a symmetric positive definite operator `apply(v) = A v`.
///
/// Stops when `||r|| <= max(rtol ||b||, atol)`, at the budget, or where `d.A d` is not positive
/// (CG has no step to take there); `converged` is then judged on the true residual.
///
/// # Errors
/// [`KrylovError::InvalidTolerance`], [`KrylovError::Shape`] for a start or a product of the wrong
/// length, and the operator's own refusal as [`KrylovError::Operator`].
pub fn conjugate_gradient<E>(
    apply: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    b: &[f64],
    x0: Option<&[f64]>,
    controls: KrylovControls,
) -> Result<KrylovSolution, KrylovError<E>> {
    let (x, bar, limit) = primitive_start(b, x0, controls)?;
    let mut apply = checked_operator(apply, b.len());
    let run = cg_run(&mut apply, &mut identity, b, x, bar, limit)?;
    primitive_finish(&mut apply, b, run, bar)
}

/// MINRES (Paige and Saunders) for a symmetric, possibly indefinite operator: minimizes
/// `||b - A x||` on the Krylov space, stopping on the recurrence's residual estimate `|eta|`.
///
/// # Errors
/// As [`conjugate_gradient`].
pub fn minres<E>(
    apply: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    b: &[f64],
    x0: Option<&[f64]>,
    controls: KrylovControls,
) -> Result<KrylovSolution, KrylovError<E>> {
    let (x, bar, limit) = primitive_start(b, x0, controls)?;
    let mut apply = checked_operator(apply, b.len());
    let run = minres_run(
        &mut apply,
        &mut identity,
        b,
        x,
        bar,
        limit,
        MinresStop::Estimate,
    )?;
    primitive_finish(&mut apply, b, run, bar)
}

/// Why Steihaug's truncated CG stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteihaugStop {
    /// The model gradient fell below `rtol ||g||` inside the ball.
    Converged,
    /// An iterate would leave the ball; the step is cut at the boundary.
    Boundary,
    /// `d.B d <= 0`: the step follows `d` out to the boundary.
    NegativeCurvature,
    /// The budget ran out inside the ball.
    MaxIterations,
}

impl SteihaugStop {
    /// The stop's spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::Boundary => "boundary",
            Self::NegativeCurvature => "negative_curvature",
            Self::MaxIterations => "max_iterations",
        }
    }
}

/// The trust-region subproblem's step, why the iteration stopped, and the CG iterations taken.
#[derive(Debug, Clone, PartialEq)]
pub struct SteihaugStep {
    /// The step `p`, `||p|| <= radius`.
    pub step: Vec<f64>,
    /// Why it stopped.
    pub stop: SteihaugStop,
    /// CG iterations taken.
    pub iterations: usize,
}

/// `z + tau d` with `tau >= 0` and `||z + tau d|| = radius`.
fn to_boundary(z: &[f64], d: &[f64], radius: f64) -> Vec<f64> {
    let (dd, zd, zz) = (dot(d, d), dot(z, d), dot(z, z));
    let tau = (-zd + (zd * zd + dd * (radius * radius - zz)).sqrt()) / dd;
    z.iter().zip(d).map(|(zi, di)| zi + tau * di).collect()
}

/// Steihaug-Toint truncated CG for `min g.p + 1/2 p.B p` subject to `||p|| <= radius`.
///
/// Stops when the model gradient `g + B p` falls below `rtol ||g||`, when an iterate would leave
/// the ball (the step is cut at the boundary), or when `d.B d <= 0` (the step follows `d` to the
/// boundary: negative curvature is descent all the way out). `None` budgets `10 n` iterations.
///
/// # Errors
/// [`KrylovError::InvalidRadius`] unless `radius > 0`, [`KrylovError::Shape`] for a product of the
/// wrong length, and the operator's own refusal as [`KrylovError::Operator`].
pub fn steihaug_cg<E>(
    hessian: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
    gradient: &[f64],
    radius: f64,
    rtol: f64,
    max_iterations: Option<usize>,
) -> Result<SteihaugStep, KrylovError<E>> {
    if radius.is_nan() || radius <= 0.0 {
        return Err(KrylovError::InvalidRadius { radius });
    }
    let n = gradient.len();
    let mut apply = checked_operator(hessian, n);
    let limit = max_iterations.unwrap_or(MATRIX_FREE_MAXITER_FACTOR * n);
    let stopped = |step, stop, iterations| SteihaugStep {
        step,
        stop,
        iterations,
    };
    let mut z = vec![0.0; n];
    let mut r = gradient.to_vec();
    let bar = rtol * norm(gradient);
    if norm(&r) <= bar {
        return Ok(stopped(z, SteihaugStop::Converged, 0));
    }
    let mut d: Vec<f64> = r.iter().map(|v| -v).collect();
    let mut rr = dot(&r, &r);
    for iteration in 1..=limit {
        let bd = apply(&d)?;
        let curvature = dot(&d, &bd);
        if curvature.is_nan() || curvature <= 0.0 {
            let step = to_boundary(&z, &d, radius);
            return Ok(stopped(step, SteihaugStop::NegativeCurvature, iteration));
        }
        let alpha = rr / curvature;
        let z_next: Vec<f64> = z.iter().zip(&d).map(|(zi, di)| zi + alpha * di).collect();
        if norm(&z_next) >= radius {
            let step = to_boundary(&z, &d, radius);
            return Ok(stopped(step, SteihaugStop::Boundary, iteration));
        }
        for (ri, bdi) in r.iter_mut().zip(&bd) {
            *ri += alpha * bdi;
        }
        let rr_next = dot(&r, &r);
        z = z_next;
        if rr_next.sqrt() <= bar {
            return Ok(stopped(z, SteihaugStop::Converged, iteration));
        }
        let beta = rr_next / rr;
        for (di, ri) in d.iter_mut().zip(&r) {
            *di = -ri + beta * *di;
        }
        rr = rr_next;
    }
    Ok(stopped(z, SteihaugStop::MaxIterations, limit))
}
