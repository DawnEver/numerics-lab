//! Partial eigenspectra of a sparse symmetric definite pencil `K x = lambda M x`, by block shift-invert
//! Rayleigh-Ritz.
//!
//! `(K - sigma M)` is factored ONCE; a block Krylov space of `(K - sigma M)^-1 M` is projected, its Ritz vectors are
//! re-projected on the untransformed pencil, and modes are published only when the residual of the ORIGINAL
//! equations `K x - lambda M x` passes a certificate. The modes returned are the `count` nearest the shift, values
//! ascending, vectors M-orthonormal.
//!
//! The routes, each a public function:
//!
//! * [`nearest`]: definite mass. A near-full request within [`ModesOptions::max_dense_order`] is solved densely by
//!   Cholesky whitening rather than with an order-`n` Krylov basis.
//! * [`nearest_finite`]: definite stiffness, semidefinite mass; the mass nullspace (infinite eigenvalues) is
//!   excluded. [`nearest_decay`] dispatches between the two; [`pinned_decay`] first removes pinned coordinates.
//! * [`nearest_with_kernel`]: a semidefinite stiffness with a DECLARED kernel (rigid or floating modes, e.g. from
//!   [`constant_component_basis`]), deflated through a low-rank bordered Schur solve.
//! * [`constrained_nearest`]: `K x + C^T y = lambda M x, C x = 0`, with the multipliers `y`.
//!
//! A route that does not admit a pencil refuses with a named [`ModesError`]: [`ModesError::IndefiniteMass`] (the
//! door is [`nearest_finite`], which [`nearest_decay`] takes by itself), [`ModesError::Capacity`] (the option to
//! raise, or fewer modes), [`ModesError::FalseKernel`], [`ModesError::UndeclaredMechanism`]. A near-full request
//! within [`ModesOptions::max_dense_order`] is not a refusal: [`nearest`] takes the dense route itself. Every
//! numerical choice is a field of [`ModesOptions`].

mod kernel;
#[cfg(test)]
mod tests;

pub use kernel::{constant_component_basis, floating_components};

use crate::dense::{mirror_lower, symmetric_eigen, SymmetricEigenMethod};
use crate::linear::bordered_schur::BorderedSchur;
use crate::linear::direct::{DirectFactorization, DirectFailure};
use crate::sparse::{Coo, Csr, SparseError};
use faer::sparse::{linalg::LltError, SparseColMat, Triplet};
use faer::Mat;
use std::fmt;

/// Every numerical choice of the modal extractor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModesOptions {
    /// The dense solve of each projected Rayleigh-Ritz matrix.
    pub projected: SymmetricEigenMethod,
    /// Directions beyond `count` in each block (`block = count + guard`).
    pub guard: usize,
    /// The Krylov basis holds at most `max(min_capacity, capacity_factor * block)` vectors.
    pub min_capacity: usize,
    /// See [`Self::min_capacity`]; also the near-full test: `capacity_factor * block >= n` (with `n > min_capacity`)
    /// leaves the sparse extractor.
    pub capacity_factor: usize,
    /// The ceiling on restart cycles: an extraction still progressing (see [`Self::stall_restarts`]) is refused here.
    pub max_restarts: usize,
    /// Restart cycles allowed without progress before an uncertified extraction is refused: a cycle progresses when
    /// its best residual/bound ratio falls below [`Self::progress_factor`] times the best of every earlier cycle. The
    /// budget so follows the convergence the pencil shows (a large order converges in more cycles) instead of a
    /// fixed count, and a stagnated one stops early; the certificate tolerances are never touched.
    pub stall_restarts: usize,
    /// The factor a residual/bound ratio must fall by to count as progress (in `(0, 1)`); see
    /// [`Self::stall_restarts`]. It bounds the cycles of a progressing extraction by
    /// `stall_restarts * log(first ratio) / log(1 / progress_factor)`.
    pub progress_factor: f64,
    /// The relative part of the residual certificate, in max norms:
    /// `|K x - lambda M x| <= residual_rtol (|K x| + |lambda| |M x|) + roundoff_factor eps |K|_inf |x|`.
    pub residual_rtol: f64,
    /// The roundoff part of the certificate (it admits null modes without an absolute, unit-bound floor).
    pub roundoff_factor: f64,
    /// The largest admitted deviation of the published `X^T M X` from the identity.
    pub orthogonality_tol: f64,
    /// A vector whose M-norm falls below this fraction of its original after orthogonalization is dependent.
    pub dependence_tol: f64,
    /// The largest order a near-full request is solved densely at (dense matrices of `8 n^2` bytes).
    pub max_dense_order: usize,
    /// The largest declared kernel deflated through the dense bordered Schur solve.
    pub max_deflation_rank: usize,
    /// The seed of the pseudo-random start and reinjection vectors (the extraction is deterministic).
    pub seed: u64,
}

impl Default for ModesOptions {
    fn default() -> Self {
        Self {
            projected: SymmetricEigenMethod::Tridiagonal,
            guard: 2,
            min_capacity: 32,
            capacity_factor: 5,
            max_restarts: 256,
            stall_restarts: 8,
            progress_factor: 0.5,
            residual_rtol: 2e-12,
            roundoff_factor: 64.0,
            orthogonality_tol: 1e-12,
            dependence_tol: 1e-10,
            max_dense_order: 512,
            max_deflation_rank: 32,
            seed: 0x004c_4150_4c41_4345,
        }
    }
}

/// Eigenpairs: values ascending, one M-orthonormal vector per value.
#[derive(Debug, Clone, PartialEq)]
pub struct Modes {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
}

/// [`Modes`] of a constrained pencil, with the constraint multipliers (one column per mode, in constraint row
/// order).
#[derive(Debug, Clone, PartialEq)]
pub struct ConstrainedModes {
    pub modes: Modes,
    pub multipliers: Vec<Vec<f64>>,
}

/// Why a modal extraction refused.
#[derive(Debug, Clone, PartialEq)]
pub enum ModesError {
    /// The pencil, the count, the shift or the kernel is not admissible input.
    Invalid(&'static str),
    /// A sparse shape or index refusal.
    Sparse(SparseError),
    /// The shifted operator could not be factored (the shift is an eigenvalue, or the pencil is singular there).
    Shift { shift: f64, failure: DirectFailure },
    /// The dense projected or whitened eigensolve refused.
    Dense(String),
    /// The sparse Cholesky admission test failed for a reason other than indefiniteness.
    Definiteness(String),
    /// A shift-invert action produced a non-finite vector.
    NonFiniteAction,
    /// The mass is zero: there is no finite mode.
    ZeroMass,
    /// The mass is not positive definite where the route needs it definite, or not even positive semidefinite for
    /// [`nearest_finite`].
    IndefiniteMass,
    /// The stiffness is not positive definite, which [`nearest_finite`] whitens by.
    IndefiniteStiffness,
    /// A declared kernel vector is not null: `|K q|_inf` is `residual` times its roundoff bound.
    FalseKernel { index: usize, residual: f64 },
    /// The stiffness on the kernel's section is not definite: a null mode (a floating component, a mechanism) was
    /// not declared in the kernel.
    UndeclaredMechanism,
    /// [`nearest_with_kernel`] got a shift that is not negative.
    KernelShift { shift: f64 },
    /// A request beyond a bound of [`ModesOptions`]: `requested` against `limit`, set by the field `option`.
    Capacity {
        limit: usize,
        requested: usize,
        option: &'static str,
    },
    /// Fewer finite modes resolved above the mass nullspace than requested.
    TooFewFinite { requested: usize, resolved: usize },
    /// A physical pencil is not symmetric even to assembly roundoff.
    NotSymmetric,
    /// The declared kernel vectors are dependent in the mass metric, or have no independent coordinate section.
    DependentKernel,
    /// The bordered Schur deflation refused.
    Schur(&'static str),
    /// No set of `count` modes passed the certificate within the restart budget; `shortfall` names the checks that
    /// refused and the worst value each reached over every attempt.
    Uncertified {
        count: usize,
        shift: f64,
        shortfall: Shortfall,
    },
}

/// The certificate checks a modal extraction failed, each with its worst value over every published attempt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shortfall {
    /// The fewest candidate modes an attempt had, when below the requested count.
    pub fewest_candidates: Option<usize>,
    /// The largest deviation of `X^T M X` from the identity on a set refused for it.
    pub orthogonality: Option<f64>,
    /// The [`ModesOptions::orthogonality_tol`] that deviation was held to.
    pub orthogonality_tol: f64,
    /// The largest residual/bound ratio of the original pencil on a set refused for it (non-finite as infinity).
    pub residual: Option<f64>,
    /// The best residual/bound ratio of the current restart cycle (the progress measure; reset each cycle).
    cycle: f64,
}

impl Shortfall {
    fn new(opts: &ModesOptions) -> Self {
        Self {
            fewest_candidates: None,
            orthogonality: None,
            orthogonality_tol: opts.orthogonality_tol,
            residual: None,
            cycle: f64::INFINITY,
        }
    }

    fn saw_candidates(&mut self, found: usize) {
        self.fewest_candidates = Some(self.fewest_candidates.map_or(found, |f| f.min(found)));
    }

    fn saw_deviation(&mut self, deviation: f64) {
        let deviation = if deviation.is_finite() {
            deviation
        } else {
            f64::INFINITY
        };
        self.orthogonality = Some(self.orthogonality.map_or(deviation, |d| d.max(deviation)));
    }

    /// Record the worst residual/bound ratio of an attempt, refused or not (it feeds the progress measure).
    fn measured(&mut self, ratio: f64) {
        if ratio.is_finite() {
            self.cycle = self.cycle.min(ratio);
        }
    }

    /// The best ratio of the cycle now ending; the next cycle starts afresh.
    fn end_cycle(&mut self) -> f64 {
        std::mem::replace(&mut self.cycle, f64::INFINITY)
    }

    fn saw_residual(&mut self, ratio: f64) {
        let ratio = if ratio.is_finite() {
            ratio
        } else {
            f64::INFINITY
        };
        self.residual = Some(self.residual.map_or(ratio, |r| r.max(ratio)));
    }

    /// Refuse a candidate set by its count (`None`); else whether it passes mass-orthogonality. A set refused for
    /// orthogonality still has its residuals measured, so every attempt feeds the progress measure.
    fn admits(&mut self, candidates: &[Vector], count: usize, opts: &ModesOptions) -> Option<bool> {
        if candidates.len() != count {
            self.saw_candidates(candidates.len());
            return None;
        }
        let deviation = mass_deviation(candidates);
        let orthogonal = deviation <= opts.orthogonality_tol; // NaN refuses
        if !orthogonal {
            self.saw_deviation(deviation);
        }
        Some(orthogonal)
    }
}

impl fmt::Display for Shortfall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut checks = Vec::new();
        if let Some(found) = self.fewest_candidates {
            checks.push(format!(
                "only {found} candidate modes (raise the basis capacity or max_restarts)"
            ));
        }
        if let Some(deviation) = self.orthogonality {
            checks.push(format!(
                "mass-orthogonality deviation {deviation:.3e} > orthogonality_tol {:.3e}",
                self.orthogonality_tol
            ));
        }
        if let Some(ratio) = self.residual {
            checks.push(format!(
                "residual/bound {ratio:.3e} > 1 (residual_rtol, roundoff_factor; the residual stalled for stall_restarts \
                 cycles or reached max_restarts: raise them or move the shift)"
            ));
        }
        if checks.is_empty() {
            return write!(f, "no candidate set was published");
        }
        write!(f, "{}", checks.join("; "))
    }
}

impl fmt::Display for ModesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "modal extraction: {what}"),
            Self::Sparse(e) => write!(f, "modal extraction: {e}"),
            Self::Shift { shift, failure } => write!(
                f,
                "the shifted operator K - {shift} M could not be factored ({failure:?}); move the shift off an \
                 eigenvalue"
            ),
            Self::Dense(e) => write!(f, "modal extraction, dense eigensolve: {e}"),
            Self::Definiteness(e) => write!(f, "modal extraction, definiteness test: {e}"),
            Self::NonFiniteAction => write!(
                f,
                "a shift-invert action produced a non-finite vector; the shift is (nearly) an eigenvalue -- move it"
            ),
            Self::ZeroMass => write!(f, "mass is zero; the pencil has no finite modes"),
            Self::IndefiniteMass => write!(
                f,
                "the mass is not positive definite; for a semidefinite mass use nearest_finite (nearest_decay \
                 dispatches to it), and check the mass assembly for a negative entry"
            ),
            Self::IndefiniteStiffness => write!(
                f,
                "the stiffness is not positive definite, which the finite-mass route whitens by; pin or declare its \
                 null modes (pinned_decay, nearest_with_kernel)"
            ),
            Self::FalseKernel { index, residual } => write!(
                f,
                "declared kernel vector {index} is not null: |K q| is {residual:.3e} times its roundoff bound; \
                 declare only exact null modes (e.g. constant_component_basis)"
            ),
            Self::UndeclaredMechanism => write!(
                f,
                "the stiffness is singular beyond the declared kernel: a floating component or mechanism is \
                 undeclared; add its null vector to the kernel or pin it"
            ),
            Self::KernelShift { shift } => write!(
                f,
                "the declared-kernel route needs a negative shift, got {shift}: the deflation border carries \
                 -1/shift (undefined at 0), and only below the null modes do nearest-to-shift and ascending order \
                 agree; use a shift below zero, or nearest for an interior target"
            ),
            Self::Capacity {
                limit,
                requested,
                option,
            } => write!(
                f,
                "requested {requested} exceeds the limit {limit} set by ModesOptions::{option}; raise it or \
                 request fewer modes"
            ),
            Self::TooFewFinite {
                requested,
                resolved,
            } => write!(
                f,
                "requested {requested} finite modes; only {resolved} resolved above the mass nullspace"
            ),
            Self::NotSymmetric => write!(
                f,
                "the physical pencil is not symmetric to assembly roundoff"
            ),
            Self::DependentKernel => write!(
                f,
                "the declared kernel vectors are dependent in the mass metric or have no independent section"
            ),
            Self::Schur(what) => write!(f, "kernel deflation: {what}"),
            Self::Uncertified { count, shift, shortfall } => write!(
                f,
                "could not certify {count} modes nearest shift {shift}; worst over every attempt: {shortfall}"
            ),
        }
    }
}

impl std::error::Error for ModesError {}

impl From<SparseError> for ModesError {
    fn from(e: SparseError) -> Self {
        Self::Sparse(e)
    }
}

/// The canonical symmetric part of `matrix`, admitted only when its largest skew entry is within `1e-12` of its
/// largest entry (assembly roundoff); `None` otherwise, and for a non-square, non-finite or zero matrix.
///
/// # Errors
/// [`ModesError::Sparse`] only if the symmetric triplets cannot be compressed.
#[allow(clippy::float_cmp, clippy::cast_possible_truncation)] // exact equality keeps a symmetric pair bit-exact
pub fn roundoff_symmetric(matrix: &Csr) -> Result<Option<Csr>, ModesError> {
    const RELATIVE_SKEW: f64 = 1e-12;
    let (n, columns) = matrix.shape();
    if n != columns || matrix.values().iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let scale = matrix
        .values()
        .iter()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    if scale == 0.0 {
        return Ok(None);
    }
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    let row = |i: usize| matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize;
    for i in 0..n {
        for at in row(i) {
            let j = matrix.indices()[at] as usize;
            let a = matrix.values()[at];
            let other = row(j);
            let opposite = matrix.indices()[other.clone()]
                .binary_search(&(i as u32))
                .ok()
                .map(|offset| matrix.values()[other.start + offset]);
            if i > j && opposite.is_some() {
                continue;
            }
            let b = opposite.unwrap_or(0.0);
            if (a - b).abs() > RELATIVE_SKEW * scale {
                return Ok(None);
            }
            let average = if a == b { a } else { 0.5 * a + 0.5 * b };
            rows.push(i as u32);
            cols.push(j as u32);
            values.push(average);
            if i != j {
                rows.push(j as u32);
                cols.push(i as u32);
                values.push(average);
            }
        }
    }
    Ok(Some(
        Coo::from_triplets(n, n, rows, cols, values)?.to_csr()?,
    ))
}

#[allow(clippy::cast_possible_truncation)] // the order is checked against u32 first
fn saddle_operator(k: &Csr, constraint: &Csr) -> Result<Csr, ModesError> {
    let n = k.shape().0;
    let rows = n
        .checked_add(constraint.shape().0)
        .filter(|&v| u32::try_from(v).is_ok())
        .ok_or(ModesError::Invalid(
            "the constrained pencil's order exceeds sparse index storage",
        ))?;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for (matrix, off) in [(k, 0), (constraint, n)] {
        for i in 0..matrix.shape().0 {
            for j in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                let (r, c, value) = ((i + off) as u32, matrix.indices()[j], matrix.values()[j]);
                row.push(r);
                col.push(c);
                val.push(value);
                if off > 0 {
                    row.push(c);
                    col.push(r);
                    val.push(value);
                }
            }
        }
    }
    Ok(Coo::from_triplets(rows, rows, row, col, val)?.to_csr()?)
}

fn factor(operator: &Csr, shift: f64) -> Result<DirectFactorization, ModesError> {
    let fail = |failure| ModesError::Shift { shift, failure };
    let mut factor = DirectFactorization::new(operator).map_err(fail)?;
    factor.refactor(operator).map_err(fail)?;
    Ok(factor)
}

/// The M-definite partial spectrum of `K x + C^T y = lambda M x, C x = 0`, nearest `shift`. The saddle operator is
/// factored once; the certificate uses the residuals of the unshifted equations and of the constraint.
///
/// # Errors
/// [`ModesError::Invalid`] for mismatched shapes, `count` outside `1..n - rows(C)`, a non-finite entry or shift;
/// then the factorization, dense and certificate refusals.
#[allow(clippy::too_many_lines)] // one extraction with its constrained certificate, as in the source
pub fn constrained_nearest(
    k: &Csr,
    m: &Csr,
    c: &Csr,
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<ConstrainedModes, ModesError> {
    let n = k.shape().0;
    let border = c.shape().0;
    if k.shape() != (n, n)
        || m.shape() != (n, n)
        || c.shape().1 != n
        || count == 0
        || count >= n.saturating_sub(border)
        || !shift.is_finite()
        || k.values()
            .iter()
            .chain(m.values())
            .chain(c.values())
            .any(|v| !v.is_finite())
    {
        return Err(ModesError::Invalid(
            "expected a finite constrained pencil, 0 < count < n - constraints, and a finite shift",
        ));
    }
    if !k.is_symmetric(0.0) || !m.is_symmetric(0.0) {
        return Err(ModesError::NotSymmetric);
    }
    if n > opts.min_capacity
        && (count + opts.guard).saturating_mul(opts.capacity_factor) >= n - border
    {
        return Err(sparse_capacity(n - border, count, opts));
    }
    require_definite(m, ModesError::IndefiniteMass)?;
    let saddle = saddle_operator(&shifted(k, m, shift)?, c)?;
    let factor = factor(&saddle, shift)?;
    let unit = n + border;
    let solve = |rhs: &[f64], cols: usize| {
        let mut work = vec![0.0; unit * cols];
        for (source, target) in rhs.chunks_exact(n).zip(work.chunks_exact_mut(unit)) {
            target[..n].copy_from_slice(source);
        }
        factor
            .solve_in_place(&mut work, cols)
            .map_err(|failure| ModesError::Shift { shift, failure })?;
        Ok::<_, ModesError>(work)
    };
    let k_scale = row_scale(k);
    let c_scale = row_scale(c);
    let modes = extract(
        k,
        m,
        count,
        shift,
        StartSpace::Constrained { rank: border },
        opts,
        |rhs, cols| {
            let work = solve(rhs, cols)?;
            for (source, target) in work.chunks_exact(unit).zip(rhs.chunks_exact_mut(n)) {
                target.copy_from_slice(&source[..n]);
            }
            Ok(())
        },
        |modes, shortfall: &mut Shortfall| {
            let Some(orthogonal) = shortfall.admits(modes, count, opts) else {
                return Ok(None);
            };
            let rhs: Vec<_> = modes.iter().flat_map(|q| q.mx.iter().copied()).collect();
            let work = solve(&rhs, count)?;
            let mut ordered = Vec::with_capacity(count);
            let mut worst = 0.0_f64;
            let mut refused = false;
            for (mode, solved) in modes.iter().zip(work.chunks_exact(unit)) {
                let kx = k.matvec(&mode.x)?;
                let cx = c.matvec(&mode.x)?;
                let x_norm = norm(&mode.x);
                let value = dot(&mode.x, &kx) / dot(&mode.x, &mode.mx);
                let multiplier: Vec<_> = solved[n..].iter().map(|y| y * (value - shift)).collect();
                let mut reaction = vec![0.0; n];
                for (i, &y) in multiplier.iter().enumerate() {
                    for j in c.indptr()[i] as usize..c.indptr()[i + 1] as usize {
                        reaction[c.indices()[j] as usize] += y * c.values()[j];
                    }
                }
                let mut residual = kx.clone();
                axpy(&mut residual, 1.0, &reaction);
                axpy(&mut residual, -value, &mode.mx);
                let force_bound = opts.residual_rtol
                    * (norm(&kx) + norm(&reaction) + value.abs() * norm(&mode.mx))
                    + opts.roundoff_factor * f64::EPSILON * k_scale * x_norm;
                let constraint_bound = opts.residual_rtol * c_scale * x_norm;
                for ratio in [norm(&residual) / force_bound, norm(&cx) / constraint_bound] {
                    worst = worst.max(if ratio.is_finite() {
                        ratio
                    } else {
                        f64::INFINITY
                    });
                }
                if !value.is_finite()
                    || !force_bound.is_finite()
                    || !constraint_bound.is_finite()
                    || multiplier.iter().any(|y| !y.is_finite())
                    || residual
                        .iter()
                        .any(|r| !r.is_finite() || r.abs() > force_bound)
                    || cx
                        .iter()
                        .any(|c| !c.is_finite() || c.abs() > constraint_bound)
                {
                    refused = true;
                    continue;
                }
                ordered.push((value, mode.x.clone(), multiplier));
            }
            shortfall.measured(worst);
            if refused {
                shortfall.saw_residual(worst);
            }
            if refused || !orthogonal {
                return Ok(None);
            }
            ordered.sort_by(|(a, _, _), (b, _, _)| a.total_cmp(b));
            let mut values = Vec::with_capacity(count);
            let mut vectors = Vec::with_capacity(count);
            let mut multipliers = Vec::with_capacity(count);
            for (v, x, y) in ordered {
                values.push(v);
                vectors.push(x);
                multipliers.push(y);
            }
            Ok(Some(ConstrainedModes {
                modes: Modes { values, vectors },
                multipliers,
            }))
        },
    )?;
    Ok(modes)
}

struct Vector {
    x: Vec<f64>,
    mx: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(a: &mut [f64], scale: f64, b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += scale * y);
}

/// The max norm.
fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

impl Vector {
    fn new(x: Vec<f64>, mass: &Csr) -> Result<Self, ModesError> {
        let mx = mass.matvec(&x)?;
        Ok(Self { x, mx })
    }

    fn remove_locked(&mut self, locked: &[Self], mass: &Csr) -> Result<(), ModesError> {
        if !locked.is_empty() {
            for q in locked {
                let overlap = dot(&q.mx, &self.x);
                axpy(&mut self.x, -overlap, &q.x);
            }
            self.mx = mass.matvec(&self.x)?;
        }
        Ok(())
    }

    /// Twice-iterated M-Gram-Schmidt against `basis`, then M-normalization; `false` when dependent.
    fn orthonormalize(
        &mut self,
        basis: &[Self],
        mass: &Csr,
        dependence_tol: f64,
    ) -> Result<bool, ModesError> {
        let original = dot(&self.x, &self.mx);
        for _ in 0..2 {
            for q in basis {
                let overlap = dot(&q.x, &self.mx);
                axpy(&mut self.x, -overlap, &q.x);
                axpy(&mut self.mx, -overlap, &q.mx);
            }
            // Re-evaluate the product after cancellation: a recursively updated M x can depart from M * x under
            // restart and create ghost eigenvalues in an apparently orthogonal basis.
            self.mx = mass.matvec(&self.x)?;
        }
        let squared = dot(&self.x, &self.mx);
        if !squared.is_finite() || squared <= dependence_tol.powi(2) * original {
            return Ok(false);
        }
        let scale = squared.sqrt().recip();
        self.x
            .iter_mut()
            .chain(&mut self.mx)
            .for_each(|v| *v *= scale);
        Ok(true)
    }
}

#[allow(clippy::float_cmp, clippy::cast_possible_truncation)] // a zero shift is K itself; rows fit the Csr's u32
fn shifted(k: &Csr, m: &Csr, shift: f64) -> Result<Csr, ModesError> {
    let n = k.shape().0;
    if shift == 0.0 {
        return Ok(k.clone());
    }
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for (matrix, scale) in [(k, 1.0), (m, -shift)] {
        for i in 0..n {
            for j in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                row.push(i as u32);
                col.push(matrix.indices()[j]);
                val.push(scale * matrix.values()[j]);
            }
        }
    }
    Ok(Coo::from_triplets(n, n, row, col, val)?.to_csr()?)
}

/// Whether a symmetric matrix is positive definite, by a sparse Cholesky of its WHOLE lower triangle.
fn positive_definite(m: &Csr) -> Result<bool, ModesError> {
    let n = m.shape().0;
    let lower: Vec<_> = (0..n)
        .flat_map(|r| {
            (m.indptr()[r] as usize..m.indptr()[r + 1] as usize).filter_map(move |i| {
                let c = m.indices()[i] as usize;
                (c <= r).then(|| Triplet::new(r, c, m.values()[i]))
            })
        })
        .collect();
    let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &lower)
        .map_err(|e| ModesError::Definiteness(format!("pattern: {e:?}")))?;
    match matrix.sp_cholesky(faer::Side::Lower) {
        Ok(_) => Ok(true),
        Err(LltError::Numeric(_)) => Ok(false),
        Err(error) => Err(ModesError::Definiteness(format!("{error}"))),
    }
}

/// A splitmix64 stream mapped onto `[-0.5, 0.5)`.
#[allow(clippy::cast_precision_loss)] // the top 53 bits are exact in f64
fn probe(seed: &mut u64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64) - 0.5
        })
        .collect()
}

fn combination(basis: &[Vector], coefficients: &[f64], j: usize) -> Vector {
    let width = basis.len();
    let mut x = vec![0.0; basis[0].x.len()];
    let mut mx = x.clone();
    for (i, q) in basis.iter().enumerate() {
        let c = coefficients[i * width + j];
        axpy(&mut x, c, &q.x);
        axpy(&mut mx, c, &q.mx);
    }
    Vector { x, mx }
}

/// `|A|_inf`, the largest absolute row sum.
fn row_scale(k: &Csr) -> f64 {
    k.indptr()
        .windows(2)
        .map(|r| {
            k.values()[r[0] as usize..r[1] as usize]
                .iter()
                .map(|v| v.abs())
                .sum()
        })
        .fold(0.0, f64::max)
}

/// The dense symmetric eigensolve of a matrix whose LOWER triangle is filled (the upper is mirrored from it).
fn lower_eigen(
    mut lower: Vec<f64>,
    n: usize,
    opts: &ModesOptions,
) -> Result<(Vec<f64>, Vec<f64>), ModesError> {
    mirror_lower(&mut lower, n);
    symmetric_eigen(&lower, n, opts.projected).map_err(ModesError::Dense)
}

/// Rayleigh-Ritz of the untransformed pencil on the span of `candidates`: the `count` Ritz vectors nearest `shift`.
fn physical_ritz(
    k: &Csr,
    m: &Csr,
    candidates: &[Vector],
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<Vec<Vector>, ModesError> {
    let mut normalized: Vec<Vector> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let mut mode = Vector::new(candidate.x.clone(), m)?;
        if mode.orthonormalize(&normalized, m, opts.dependence_tol)? {
            normalized.push(mode);
        }
    }
    let width = normalized.len();
    if width < count {
        return Ok(Vec::new());
    }
    let mut projected = vec![0.0; width * width];
    for (j, q) in normalized.iter().enumerate() {
        let kq = k.matvec(&q.x)?;
        for i in j..width {
            projected[i * width + j] = dot(&normalized[i].x, &kq);
        }
    }
    let (values, directions) = lower_eigen(projected, width, opts)?;
    let mut rank: Vec<_> = (0..width).collect();
    rank.sort_by(|&i, &j| {
        (values[i] - shift)
            .abs()
            .total_cmp(&(values[j] - shift).abs())
    });
    // The combination carries the projection basis's Gram-Schmidt error into `X^T M X`, growing with the order and
    // the width; re-orthonormalizing the published set in M is a rotation inside the same Ritz subspace of size
    // `O(eps)` that leaves each residual unchanged to roundoff and holds the orthogonality certificate exactly.
    let mut published: Vec<Vector> = Vec::with_capacity(count);
    for j in rank.into_iter().take(count) {
        let mut mode = Vector::new(combination(&normalized, &directions, j).x, m)?;
        if !mode.orthonormalize(&published, m, opts.dependence_tol)? {
            return Ok(Vec::new());
        }
        published.push(mode);
    }
    Ok(published)
}

/// Publish `candidates` as [`Modes`] when every residual of the ORIGINAL pencil passes the certificate.
fn certify(
    k: &Csr,
    row_scale: f64,
    candidates: &[Vector],
    count: usize,
    shortfall: &mut Shortfall,
    opts: &ModesOptions,
) -> Result<Option<Modes>, ModesError> {
    let Some(orthogonal) = shortfall.admits(candidates, count, opts) else {
        return Ok(None);
    };
    let mut worst = 0.0_f64;
    let mut refused = false;
    let mut pairs = Vec::with_capacity(count);
    for mode in candidates {
        let kx = k.matvec(&mode.x)?;
        let value = dot(&mode.x, &kx) / dot(&mode.x, &mode.mx);
        let mut residual = kx.clone();
        axpy(&mut residual, -value, &mode.mx);
        let allowance = opts.residual_rtol * (norm(&kx) + value.abs() * norm(&mode.mx))
            + opts.roundoff_factor * f64::EPSILON * row_scale * norm(&mode.x);
        let ratio = norm(&residual) / allowance;
        worst = worst.max(if ratio.is_finite() {
            ratio
        } else {
            f64::INFINITY
        });
        if !value.is_finite()
            || !allowance.is_finite()
            || residual
                .iter()
                .any(|r| !r.is_finite() || r.abs() > allowance)
        {
            refused = true;
            continue;
        }
        pairs.push((value, mode.x.clone()));
    }
    shortfall.measured(worst);
    if refused {
        shortfall.saw_residual(worst);
    }
    if refused || !orthogonal {
        return Ok(None);
    }
    pairs.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    let (values, vectors) = pairs.into_iter().unzip();
    Ok(Some(Modes { values, vectors }))
}

/// The largest entry of `|X^T M X - I|` (non-finite as infinity).
fn mass_deviation(candidates: &[Vector]) -> f64 {
    let mut deviation = 0.0_f64;
    for (i, mode) in candidates.iter().enumerate() {
        for (j, other) in candidates[..=i].iter().enumerate() {
            let entry = (dot(&other.x, &mode.mx) - if i == j { 1.0 } else { 0.0 }).abs();
            deviation = deviation.max(if entry.is_finite() {
                entry
            } else {
                f64::INFINITY
            });
        }
    }
    deviation
}

/// A request for every mode, or one whose Krylov basis would approach the order of the space.
fn near_full(order: usize, count: usize, opts: &ModesOptions) -> bool {
    count == order
        || order > opts.min_capacity
            && (count + opts.guard).saturating_mul(opts.capacity_factor) >= order
}

/// The [`ModesError::Capacity`] of a near-full sparse request: the largest count the extractor bounds.
fn sparse_capacity(order: usize, count: usize, opts: &ModesOptions) -> ModesError {
    ModesError::Capacity {
        limit: (order.saturating_sub(1) / opts.capacity_factor.max(1)).saturating_sub(opts.guard),
        requested: count,
        option: "capacity_factor",
    }
}

fn require_definite(matrix: &Csr, refusal: ModesError) -> Result<(), ModesError> {
    if positive_definite(matrix)? {
        Ok(())
    } else {
        Err(refusal)
    }
}

/// The `count` modes nearest `shift` of a pencil with definite mass. A near-full request is solved densely up to
/// [`ModesOptions::max_dense_order`] and refused above it as [`ModesError::Capacity`]; a mass that is not definite
/// is [`ModesError::IndefiniteMass`] (the door: [`nearest_finite`] / [`nearest_decay`]).
///
/// # Errors
/// [`ModesError::Invalid`] (see the module docs), [`ModesError::Shift`] for a singular shift, and the dense and
/// certificate refusals.
pub fn nearest(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    check_pencil(k, m, count, shift)?;
    let n = k.shape().0;
    if near_full(n, count, opts) {
        return if n <= opts.max_dense_order {
            dense_nearest(k, m, count, shift, false, opts)
        } else {
            Err(ModesError::Capacity {
                limit: opts.max_dense_order,
                requested: n,
                option: "max_dense_order",
            })
        };
    }
    require_definite(m, ModesError::IndefiniteMass)?;
    let inverse = factor(&shifted(k, m, shift)?, shift)?;
    let scale = row_scale(k);
    extract(
        k,
        m,
        count,
        shift,
        StartSpace::Full,
        opts,
        |rhs, cols| {
            inverse
                .solve_in_place(rhs, cols)
                .map_err(|failure| ModesError::Shift { shift, failure })
        },
        |q, shortfall| certify(k, scale, q, count, shortfall, opts),
    )
}

/// The finite modes nearest `shift` of a pencil with definite stiffness and semidefinite mass; the mass nullspace
/// (infinite eigenvalues) is not a mode. Orders up to [`ModesOptions::max_dense_order`] are solved densely.
///
/// # Errors
/// [`ModesError::ZeroMass`], [`ModesError::TooFewFinite`], and as [`nearest`].
#[allow(clippy::float_cmp, clippy::cast_possible_truncation)] // an all-zero mass is exact; n fits the Csr's u32
pub fn nearest_finite(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    check_pencil(k, m, count, shift)?;
    if m.values().iter().all(|&value| value == 0.0) {
        return Err(ModesError::ZeroMass);
    }
    let n = k.shape().0;
    if n <= opts.max_dense_order {
        return dense_nearest(k, m, count, shift, true, opts);
    }
    if (count + opts.guard).saturating_mul(opts.capacity_factor) >= n {
        return Err(sparse_capacity(n, count, opts));
    }
    require_definite(k, ModesError::IndefiniteStiffness)?;
    // A roundoff-sized diagonal is used only to test semidefiniteness, never in the operator or the certificate.
    let ids: Vec<_> = (0..n as u32).collect();
    let eye = Coo::from_triplets(n, n, ids.clone(), ids, vec![1.0; n])?.to_csr()?;
    let check = shifted(m, &eye, -opts.roundoff_factor * f64::EPSILON * row_scale(m))?;
    require_definite(&check, ModesError::IndefiniteMass)?;
    let inverse = factor(&shifted(k, m, shift)?, shift)?;
    let scale = row_scale(k);
    extract(
        k,
        m,
        count,
        shift,
        StartSpace::FiniteMass,
        opts,
        |rhs, cols| {
            inverse
                .solve_in_place(rhs, cols)
                .map_err(|failure| ModesError::Shift { shift, failure })
        },
        |q, shortfall| certify(k, scale, q, count, shortfall, opts),
    )
}

/// [`nearest`], and [`nearest_finite`] when [`nearest`] refuses with [`ModesError::IndefiniteMass`] or
/// [`ModesError::Capacity`] (the finite route then gives its own verdict).
///
/// # Errors
/// As the route taken.
pub fn nearest_decay(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    match nearest(k, m, count, shift, opts) {
        Err(ModesError::IndefiniteMass | ModesError::Capacity { .. }) => {
            nearest_finite(k, m, count, shift, opts)
        }
        other => other,
    }
}

/// Remove pinned (homogeneous) coordinates, take [`nearest_decay`] of the rest, and lift the modes back with exact
/// zeros at the pins. A pencil asymmetric only by assembly roundoff is symmetrized ([`roundoff_symmetric`]).
///
/// # Errors
/// [`ModesError::Invalid`] for mismatched shapes or a pin outside the pencil, [`ModesError::NotSymmetric`], and as
/// [`nearest_decay`].
pub fn pinned_decay(
    k: &Csr,
    m: &Csr,
    pins: &[usize],
    count: usize,
    shift: f64,
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    fn symmetric(a: &Csr) -> Result<std::borrow::Cow<'_, Csr>, ModesError> {
        if a.is_symmetric(0.0) {
            return Ok(std::borrow::Cow::Borrowed(a));
        }
        roundoff_symmetric(a)?
            .map(std::borrow::Cow::Owned)
            .ok_or(ModesError::NotSymmetric)
    }
    let n = k.shape().0;
    if k.shape() != (n, n) || m.shape() != (n, n) || pins.iter().any(|&i| i >= n) {
        return Err(ModesError::Invalid(
            "expected a square pencil and pins inside it",
        ));
    }
    if pins.is_empty() {
        let (k, m) = (symmetric(k)?, symmetric(m)?);
        return nearest_decay(&k, &m, count, shift, opts);
    }
    let mut fixed = vec![false; n];
    for &i in pins {
        fixed[i] = true;
    }
    let free: Vec<_> = (0..n).filter(|&i| !fixed[i]).collect();
    let (kr, mr) = (restrict(k, &free)?, restrict(m, &free)?);
    let (kr, mr) = (symmetric(&kr)?, symmetric(&mr)?);
    let modes = nearest_decay(&kr, &mr, count, shift, opts)?;
    Ok(Modes {
        values: modes.values,
        vectors: modes
            .vectors
            .into_iter()
            .map(|mode| {
                let mut lifted = vec![0.0; n];
                for (&i, value) in free.iter().zip(mode) {
                    lifted[i] = value;
                }
                lifted
            })
            .collect(),
    })
}

fn check_pencil(k: &Csr, m: &Csr, count: usize, shift: f64) -> Result<(), ModesError> {
    let n = k.shape().0;
    if k.shape() != (n, n)
        || m.shape() != (n, n)
        || count == 0
        || count > n
        || !shift.is_finite()
        || k.values().iter().chain(m.values()).any(|v| !v.is_finite())
        || !k.is_symmetric(0.0)
        || !m.is_symmetric(0.0)
    {
        return Err(ModesError::Invalid(
            "expected a matching finite symmetric pencil, 0 < count <= order, and a finite shift",
        ));
    }
    Ok(())
}

fn dense_from_csr(matrix: &Csr) -> Mat<f64> {
    let (nr, nc) = matrix.shape();
    let mut dense = Mat::zeros(nr, nc);
    for r in 0..nr {
        for i in matrix.indptr()[r] as usize..matrix.indptr()[r + 1] as usize {
            dense[(r, matrix.indices()[i] as usize)] = matrix.values()[i];
        }
    }
    dense
}

/// The dense route: whiten by the definite half's Cholesky factor `L` (M, or K when `reciprocal`, whose nonzero
/// eigenvalues are then `1 / lambda` and whose mass nullspace stays at zero), solve, and certify.
#[allow(clippy::cast_precision_loss)] // n <= max_dense_order
fn dense_nearest(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    reciprocal: bool,
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    let n = k.shape().0;
    let (operator, metric) = if reciprocal { (m, k) } else { (k, m) };
    let Ok(factor) = dense_from_csr(metric).llt(faer::Side::Lower) else {
        return Err(if reciprocal {
            ModesError::IndefiniteStiffness
        } else {
            ModesError::IndefiniteMass
        });
    };
    let l = factor.L();
    let mut whitened = dense_from_csr(operator);
    l.solve_lower_triangular_in_place(&mut whitened);
    l.solve_lower_triangular_in_place(whitened.transpose_mut());
    let symmetric = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| 0.5 * whitened[(i, j)] + 0.5 * whitened[(j, i)])
        .collect::<Vec<_>>();
    let (values, vectors) =
        symmetric_eigen(&symmetric, n, opts.projected).map_err(ModesError::Dense)?;
    let mut rank: Vec<_> = (0..n).collect();
    if reciprocal {
        let scale = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let cutoff = 8.0 * n as f64 * f64::EPSILON * scale;
        if values.iter().any(|&v| v < -cutoff) {
            return Err(ModesError::IndefiniteMass);
        }
        rank.retain(|&i| values[i] > cutoff);
        if rank.len() < count {
            return Err(ModesError::TooFewFinite {
                requested: count,
                resolved: rank.len(),
            });
        }
    }
    let value = |i: usize| {
        if reciprocal {
            values[i].recip()
        } else {
            values[i]
        }
    };
    rank.sort_by(|&i, &j| {
        (value(i) - shift)
            .abs()
            .total_cmp(&(value(j) - shift).abs())
    });
    let mut modes = Mat::from_fn(n, count, |i, j| vectors[i * n + rank[j]]);
    l.transpose().solve_upper_triangular_in_place(&mut modes);
    if reciprocal {
        for j in 0..count {
            let scale = values[rank[j]].sqrt().recip();
            for i in 0..n {
                modes[(i, j)] *= scale;
            }
        }
    }
    let modes = (0..count)
        .map(|j| Vector::new((0..n).map(|i| modes[(i, j)]).collect(), m))
        .collect::<Result<Vec<_>, _>>()?;
    let mut shortfall = Shortfall::new(opts);
    certify(k, row_scale(k), &modes, count, &mut shortfall, opts)?.ok_or(ModesError::Uncertified {
        count,
        shift,
        shortfall,
    })
}

/// Independent rows of the declared kernel, pivoting on residual row norm: removing those coordinates is a
/// section of the kernel, not a physical constraint.
fn section(locked: &[Vector], n: usize) -> Result<Vec<usize>, ModesError> {
    let mut rows: Vec<Vec<_>> = (0..n)
        .map(|i| locked.iter().map(|q| q.x[i]).collect())
        .collect();
    let mut pivots = Vec::with_capacity(locked.len());
    for _ in locked {
        let (pivot, square) = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (i, dot(r, r)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or(ModesError::DependentKernel)?;
        if !square.is_finite() || square <= 0.0 {
            return Err(ModesError::DependentKernel);
        }
        let mut axis = rows[pivot].clone();
        for x in &mut axis {
            *x /= square.sqrt();
        }
        pivots.push(pivot);
        for row in &mut rows {
            let overlap = dot(row, &axis);
            axpy(row, -overlap, &axis);
        }
        rows[pivot].fill(0.0);
    }
    Ok((0..n).filter(|i| !pivots.contains(i)).collect())
}

#[allow(clippy::cast_possible_truncation)] // a local index is below the Csr's u32 order
fn restrict(matrix: &Csr, free: &[usize]) -> Result<Csr, ModesError> {
    let mut index = vec![None; matrix.shape().0];
    for (local, &global) in free.iter().enumerate() {
        index[global] = Some(local as u32);
    }
    let (mut row, mut col, mut value) = (Vec::new(), Vec::new(), Vec::new());
    for (local, &global) in free.iter().enumerate() {
        for j in matrix.indptr()[global] as usize..matrix.indptr()[global + 1] as usize {
            if let Some(c) = index[matrix.indices()[j] as usize] {
                row.push(local as u32);
                col.push(c);
                value.push(matrix.values()[j]);
            }
        }
    }
    Ok(Coo::from_triplets(free.len(), free.len(), row, col, value)?.to_csr()?)
}

/// The low end of a positive spectrum with a DECLARED kernel (one vector per null mode): the kernel is locked as
/// zero modes and deflated out of the shift-invert action through a bordered Schur solve on a coordinate section.
///
/// The shift must be NEGATIVE ([`ModesError::KernelShift`] otherwise): the deflation border carries `-1/shift`,
/// undefined at zero, and only a shift below the null modes makes "nearest the shift" the ascending low end, null
/// modes first. For an interior target use [`nearest`].
///
/// # Errors
/// [`ModesError::FalseKernel`] (a kernel vector not null to roundoff), [`ModesError::UndeclaredMechanism`] (the
/// stiffness is singular beyond the kernel), [`ModesError::Capacity`] (a kernel past
/// [`ModesOptions::max_deflation_rank`], or a near-full elastic request), [`ModesError::IndefiniteMass`],
/// [`ModesError::KernelShift`], [`ModesError::Invalid`], [`ModesError::DependentKernel`], [`ModesError::Schur`], and
/// as [`nearest`].
#[allow(clippy::too_many_lines, clippy::many_single_char_names)] // one deflated extraction; K, M, b, f as in the text
pub fn nearest_with_kernel(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    kernel: &[Vec<f64>],
    opts: &ModesOptions,
) -> Result<Modes, ModesError> {
    let n = k.shape().0;
    let rank = kernel.len();
    if shift.is_finite() && shift >= 0.0 {
        return Err(ModesError::KernelShift { shift });
    }
    if !shift.is_finite()
        || rank == 0
        || rank >= n
        || count == 0
        || count >= n
        || k.shape() != (n, n)
        || m.shape() != (n, n)
        || !k.is_symmetric(0.)
        || !m.is_symmetric(0.)
        || k.values().iter().chain(m.values()).any(|v| !v.is_finite())
        || kernel
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
    {
        return Err(ModesError::Invalid(
            "expected a symmetric pencil, a finite declared kernel of n-vectors, and a negative shift",
        ));
    }
    if rank > opts.max_deflation_rank {
        return Err(ModesError::Capacity {
            limit: opts.max_deflation_rank,
            requested: rank,
            option: "max_deflation_rank",
        });
    }
    require_definite(m, ModesError::IndefiniteMass)?;
    let mut locked = Vec::with_capacity(rank);
    let scale = row_scale(k);
    for (index, candidate) in kernel.iter().enumerate() {
        let mut q = Vector::new(candidate.clone(), m)?;
        if !q.orthonormalize(&locked, m, opts.dependence_tol)? {
            return Err(ModesError::DependentKernel);
        }
        let kq = k.matvec(&q.x)?;
        let bound = opts.roundoff_factor * f64::EPSILON * scale * norm(&q.x);
        if !bound.is_finite() || kq.iter().any(|v| !v.is_finite() || v.abs() > bound) {
            return Err(ModesError::FalseKernel {
                index,
                residual: norm(&kq) / bound,
            });
        }
        locked.push(q);
    }
    let elastic_count = count.saturating_sub(rank);
    let free = section(&locked, n)?;
    let f = free.len();
    if near_full(f, elastic_count, opts) {
        return Err(sparse_capacity(f, elastic_count, opts));
    }
    let kf = restrict(k, &free)?;
    // This also refuses undeclared disconnected rigid components or mechanisms.
    require_definite(&kf, ModesError::UndeclaredMechanism)?;
    let mut selected = physical_ritz(k, m, &locked, count.min(rank), shift, opts)?;
    if elastic_count != 0 {
        let mf = restrict(m, &free)?;
        let inverse = factor(&shifted(&kf, &mf, shift)?, shift)?;
        // U selects the section. With P = I - R R^T M, the projected operator is
        // U^T P^T (K - sigma M) P U = A + sigma B B^T, B = U^T M R.
        let b: Vec<_> = locked
            .iter()
            .flat_map(|q| free.iter().map(|&i| q.mx[i]))
            .collect();
        let mut response = b.clone();
        inverse
            .solve_in_place(&mut response, rank)
            .map_err(|failure| ModesError::Shift { shift, failure })?;
        let response: Vec<_> = (0..f)
            .flat_map(|i| (0..rank).map(move |j| (i, j)))
            .map(|(i, j)| response[j * f + i])
            .collect();
        let mut lower_right = vec![0.0; rank * rank];
        for i in 0..rank {
            lower_right[i * rank + i] = -shift.recip();
        }
        let schur =
            BorderedSchur::new(f, rank, response, b, lower_right).map_err(ModesError::Schur)?;
        let zeros = vec![0.0; rank];
        let elastic = extract(
            k,
            m,
            elastic_count,
            shift,
            StartSpace::OrthogonalTo(&locked),
            opts,
            |rhs, cols| {
                let mut reduced = Vec::with_capacity(f * cols);
                for load in rhs.chunks_exact(n) {
                    let mut projected = load.to_vec();
                    for q in &locked {
                        axpy(&mut projected, -dot(&q.x, load), &q.mx);
                    }
                    reduced.extend(free.iter().map(|&i| projected[i]));
                }
                inverse
                    .solve_in_place(&mut reduced, cols)
                    .map_err(|failure| ModesError::Shift { shift, failure })?;
                for (section, output) in reduced.chunks_exact(f).zip(rhs.chunks_exact_mut(n)) {
                    let recovered = schur.recover(section, &zeros).map_err(ModesError::Schur)?;
                    output.fill(0.0);
                    for (i, &global) in free.iter().enumerate() {
                        output[global] = recovered[i];
                    }
                    for q in &locked {
                        let a = dot(&q.mx, output);
                        axpy(output, -a, &q.x);
                    }
                }
                Ok(())
            },
            |q, shortfall| certify(k, scale, q, elastic_count, shortfall, opts),
        )?;
        for q in elastic.vectors {
            selected.push(Vector::new(q, m)?);
        }
    }
    let mut shortfall = Shortfall::new(opts);
    certify(k, scale, &selected, count, &mut shortfall, opts)?.ok_or(ModesError::Uncertified {
        count,
        shift,
        shortfall,
    })
}

/// Where the start and reinjected vectors live.
#[derive(Clone, Copy)]
enum StartSpace<'a> {
    Full,
    FiniteMass,
    OrthogonalTo(&'a [Vector]),
    Constrained { rank: usize },
}

/// Block shift-invert Rayleigh-Ritz with restarts: `inverse` applies `(K - sigma M)^-1` to column-major columns in
/// place; `publish` certifies a candidate set and records in the [`Shortfall`] the worst value of each check it fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // the one extraction loop every route shares
fn extract<R>(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    start_space: StartSpace<'_>,
    opts: &ModesOptions,
    inverse: impl Fn(&mut [f64], usize) -> Result<(), ModesError>,
    publish: impl Fn(&[Vector], &mut Shortfall) -> Result<Option<R>, ModesError>,
) -> Result<R, ModesError> {
    let n = k.shape().0;
    let dimension = n - match start_space {
        StartSpace::Full | StartSpace::FiniteMass => 0,
        StartSpace::OrthogonalTo(locked) => locked.len(),
        StartSpace::Constrained { rank } => rank,
    };
    let block = (count + opts.guard).min(dimension);
    let capacity = dimension.min(opts.min_capacity.max(opts.capacity_factor * block));
    let retain = capacity.min(2 * block);
    let mut seed = opts.seed;
    let mut basis = Vec::with_capacity(capacity);
    let mut shortfall = Shortfall::new(opts);
    let mut start_vector = || {
        let mut q = Vector::new(probe(&mut seed, n), m)?;
        match start_space {
            StartSpace::Full => {}
            StartSpace::OrthogonalTo(locked) => q.remove_locked(locked, m)?,
            StartSpace::Constrained { .. } | StartSpace::FiniteMass => {
                inverse(&mut q.mx, 1)?;
                q = Vector::new(q.mx, m)?;
            }
        }
        Ok::<_, ModesError>(q)
    };
    for _ in 0..block {
        let mut q = start_vector()?;
        if q.orthonormalize(&basis, m, opts.dependence_tol)? {
            basis.push(q);
        }
    }
    let mut best = f64::INFINITY;
    let mut stalled = 0;
    for _ in 0..opts.max_restarts {
        if stalled >= opts.stall_restarts {
            break;
        }
        // T Q = (K - shift M)^-1 M Q: each action serves both the Krylov expansion and the projected operator.
        let mut applied: Vec<Vec<f64>> = Vec::with_capacity(capacity);
        while applied.len() < basis.len() {
            let start = applied.len();
            let stop = basis.len();
            let mut rhs: Vec<f64> = basis[start..stop]
                .iter()
                .flat_map(|q| q.mx.iter().copied())
                .collect();
            inverse(&mut rhs, stop - start)?;
            for v in rhs.chunks_exact(n) {
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(ModesError::NonFiniteAction);
                }
                applied.push(v.to_vec());
                if basis.len() < capacity {
                    let mut q = Vector::new(v.to_vec(), m)?;
                    if q.orthonormalize(&basis, m, opts.dependence_tol)? {
                        basis.push(q);
                    }
                }
            }
        }
        let width = basis.len();
        if width < count {
            shortfall.saw_candidates(width);
            break;
        }
        let mut projected = vec![0.0; width * width];
        for i in 0..width {
            for j in 0..=i {
                projected[i * width + j] = f64::midpoint(
                    dot(&basis[i].mx, &applied[j]),
                    dot(&basis[j].mx, &applied[i]),
                );
            }
        }
        let (values, coefficients) = lower_eigen(projected, width, opts)?;
        let mut ranking: Vec<_> = (0..width).collect();
        ranking.sort_by(|&i, &j| values[j].abs().total_cmp(&values[i].abs()));
        let candidates: Vec<_> = ranking
            .iter()
            .take(retain)
            .map(|&j| combination(&basis, &coefficients, j))
            .collect();
        let physical = physical_ritz(k, m, &candidates, count, shift, opts)?;
        if let Some(modes) = publish(&physical, &mut shortfall)? {
            return Ok(modes);
        }
        // A converged transformed Ritz vector can still carry tiny high-frequency components that K amplifies in
        // the physical residual; one inverse action filters them without changing the target subspace.
        let mut polish: Vec<_> = candidates
            .iter()
            .flat_map(|q| q.mx.iter().copied())
            .collect();
        inverse(&mut polish, candidates.len())?;
        let polished = polish
            .chunks_exact(n)
            .map(|v| Vector::new(v.to_vec(), m))
            .collect::<Result<Vec<_>, _>>()?;
        let physical = physical_ritz(k, m, &polished, count, shift, opts)?;
        if let Some(modes) = publish(&physical, &mut shortfall)? {
            return Ok(modes);
        }
        let mut restarted = Vec::with_capacity(capacity);
        for mut q in candidates {
            if q.orthonormalize(&restarted, m, opts.dependence_tol)? {
                restarted.push(q);
            }
        }
        // Reinject an independent direction when a Ritz block stagnated or missed part of a multiple eigenspace.
        let mut q = start_vector()?;
        if restarted.len() < capacity && q.orthonormalize(&restarted, m, opts.dependence_tol)? {
            restarted.push(q);
        }
        basis = restarted;
        let cycle = shortfall.end_cycle();
        if cycle < opts.progress_factor * best {
            best = cycle;
            stalled = 0;
        } else {
            stalled += 1;
        }
    }
    Err(ModesError::Uncertified {
        count,
        shift,
        shortfall,
    })
}
