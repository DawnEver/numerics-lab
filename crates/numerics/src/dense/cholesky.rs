//! The reusable dense Cholesky factor `A = L L^T` of a symmetric positive definite matrix, and the forward
//! (`L y = b`) and backward (`L^T x = y`) triangular solves against it, one right-hand side or many.
//!
//! Matrices are row-major as everywhere in [`dense`](super); a many-right-hand-side `B` is row-major `n x m`, and each
//! of its columns solves bit for bit as the single solve of that column. Only the lower triangle of `A` is read.

use core::fmt;

use super::lapack::per_column;
#[cfg(feature = "threaded")]
use crate::parallel::Parallelism;
#[cfg(feature = "threaded")]
use faer::dyn_stack::{MemBuffer, MemStack};
#[cfg(feature = "threaded")]
use faer::linalg::cholesky::llt::factor::{
    cholesky_in_place, cholesky_in_place_scratch, LltError, LltRegularization,
};
#[cfg(feature = "threaded")]
use faer::MatMut;
#[cfg(feature = "threaded")]
use faer::Spec;

/// How [`DenseCholesky::factor`] treats its input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CholeskyOptions {
    /// Added to every diagonal entry before factoring (a nugget for a nearly singular covariance); default `0`.
    pub jitter: f64,
    /// The largest admitted `(max_i L_ii / min_i L_ii)^2` -- a lower bound of the 2-norm condition number of `A`;
    /// past it the factor is refused as [`CholeskyError::IllConditioned`]. Default `1 / f64::EPSILON`.
    pub max_condition: f64,
}

impl Default for CholeskyOptions {
    fn default() -> Self {
        Self {
            jitter: 0.0,
            max_condition: 1.0 / f64::EPSILON,
        }
    }
}

/// Why [`DenseCholesky::factor`] gives no factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CholeskyError {
    /// The pivot `A_jj - sum_k L_jk^2` of `column` is not positive (or not finite): `A` is not positive definite.
    NotPositiveDefinite { column: usize, pivot: f64 },
    /// The factor exists but its condition lower bound exceeds [`CholeskyOptions::max_condition`].
    IllConditioned { estimate: f64, max_condition: f64 },
}

impl fmt::Display for CholeskyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositiveDefinite { column, pivot } => write!(
                f,
                "matrix is not positive definite: pivot {pivot:e} at column {column} \
                 (door: CholeskyOptions::jitter, or an LU factor for an indefinite matrix)"
            ),
            Self::IllConditioned {
                estimate,
                max_condition,
            } => write!(
                f,
                "matrix is near singular: condition >= {estimate:e} exceeds {max_condition:e} \
                 (door: CholeskyOptions::jitter or CholeskyOptions::max_condition)"
            ),
        }
    }
}

impl std::error::Error for CholeskyError {}

/// The lower-triangular `L` of `A = L L^T`, held row-major `n x n` (zeros above the diagonal).
#[derive(Debug, Clone)]
pub struct DenseCholesky {
    l: Vec<f64>,
    n: usize,
}

impl DenseCholesky {
    /// Factor the row-major `n x n` SPD `a` (its lower triangle) by the column-oriented Cholesky-Banachiewicz order.
    ///
    /// # Errors
    /// [`CholeskyError::NotPositiveDefinite`] at the first non-positive pivot, [`CholeskyError::IllConditioned`]
    /// past `options.max_condition`.
    ///
    /// # Panics
    /// If `a.len() != n * n`.
    pub fn factor(a: &[f64], n: usize, options: CholeskyOptions) -> Result<Self, CholeskyError> {
        assert_eq!(a.len(), n * n, "A must be n x n row-major");
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = a[i * n + j];
                if i == j {
                    s += options.jitter;
                }
                for k in 0..j {
                    s = (-l[i * n + k]).mul_add(l[j * n + k], s);
                }
                if i == j {
                    if !(s > 0.0 && s.is_finite()) {
                        return Err(CholeskyError::NotPositiveDefinite {
                            column: i,
                            pivot: s,
                        });
                    }
                    l[i * n + i] = s.sqrt();
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        Self::conditioned(l, n, options)
    }

    /// [`Self::factor`] at a selectable parallelism. [`Parallelism::Serial`] IS [`Self::factor`];
    /// [`Parallelism::Threads`] runs `faer`'s blocked, recursive `L L^T` on that many threads -- the same factor to
    /// rounding, not bit for bit. Jitter, the positive-definite refusal and the condition refusal are the same; a
    /// refused pivot is reported as the value faer left on that diagonal.
    ///
    /// # Errors
    /// As [`Self::factor`].
    ///
    /// # Panics
    /// When `a.len() != n * n`.
    #[cfg(feature = "threaded")]
    pub fn factor_with(
        a: &[f64],
        n: usize,
        options: CholeskyOptions,
        par: &Parallelism,
    ) -> Result<Self, CholeskyError> {
        if matches!(par, Parallelism::Serial) {
            return Self::factor(a, n, options);
        }
        assert_eq!(a.len(), n * n, "A must be n x n row-major");
        // The row-major lower triangle, transposed, is the column-major lower triangle.
        let mut work = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                work[i + j * n] = a[i * n + j];
            }
            work[i + i * n] += options.jitter;
        }
        let outcome = par.run(|par| {
            let mut buf = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, par, Spec::default()));
            cholesky_in_place(
                MatMut::from_column_major_slice_mut(&mut work, n, n),
                LltRegularization::default(),
                par,
                MemStack::new(&mut buf),
                Spec::default(),
            )
        });
        if let Err(LltError::NonPositivePivot { index }) = outcome {
            return Err(CholeskyError::NotPositiveDefinite {
                column: index,
                pivot: work[index + index * n],
            });
        }
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = work[i + j * n];
            }
        }
        if let Some(column) = (0..n).find(|&i| !(l[i * n + i] > 0.0 && l[i * n + i].is_finite())) {
            return Err(CholeskyError::NotPositiveDefinite {
                column,
                pivot: l[column * n + column],
            });
        }
        Self::conditioned(l, n, options)
    }

    /// The condition refusal shared by both factor paths.
    fn conditioned(l: Vec<f64>, n: usize, options: CholeskyOptions) -> Result<Self, CholeskyError> {
        let diagonal = (0..n).map(|i| l[i * n + i]);
        let (lo, hi) = diagonal.fold((f64::INFINITY, 0.0_f64), |(lo, hi), d| {
            (lo.min(d), hi.max(d))
        });
        let estimate = if n == 0 { 1.0 } else { (hi / lo).powi(2) };
        if estimate > options.max_condition {
            return Err(CholeskyError::IllConditioned {
                estimate,
                max_condition: options.max_condition,
            });
        }
        Ok(Self { l, n })
    }

    /// The order `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// `L`, row-major `n x n`.
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        &self.l
    }

    /// Forward substitution: `L^-1 b`.
    #[must_use]
    pub fn solve_lower(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.lower_in_place(&mut x);
        x
    }

    /// Backward substitution: `L^-T b`.
    #[must_use]
    pub fn solve_upper(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.upper_in_place(&mut x);
        x
    }

    /// `A^-1 b = L^-T L^-1 b`.
    #[must_use]
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.lower_in_place(&mut x);
        self.upper_in_place(&mut x);
        x
    }

    /// `L^-1 B` for the row-major `n x m` `B`.
    #[must_use]
    pub fn solve_lower_many(&self, b: &[f64], m: usize) -> Vec<f64> {
        per_column(b, self.n, m, |x| self.lower_in_place(x))
    }

    /// `L^-T B` for the row-major `n x m` `B`.
    #[must_use]
    pub fn solve_upper_many(&self, b: &[f64], m: usize) -> Vec<f64> {
        per_column(b, self.n, m, |x| self.upper_in_place(x))
    }

    /// `A^-1 B` for the row-major `n x m` `B`.
    #[must_use]
    pub fn solve_many(&self, b: &[f64], m: usize) -> Vec<f64> {
        per_column(b, self.n, m, |x| {
            self.lower_in_place(x);
            self.upper_in_place(x);
        })
    }

    fn lower_in_place(&self, x: &mut [f64]) {
        let (n, l) = (self.n, &self.l);
        assert_eq!(x.len(), n, "b must have length n");
        for i in 0..n {
            let mut s = x[i];
            for k in 0..i {
                s = (-l[i * n + k]).mul_add(x[k], s);
            }
            x[i] = s / l[i * n + i];
        }
    }

    fn upper_in_place(&self, x: &mut [f64]) {
        let (n, l) = (self.n, &self.l);
        assert_eq!(x.len(), n, "b must have length n");
        for i in (0..n).rev() {
            let mut s = x[i];
            for k in i + 1..n {
                s = (-l[k * n + i]).mul_add(x[k], s);
            }
            x[i] = s / l[i * n + i];
        }
    }
}
