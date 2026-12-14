//! Eigenvalues of a dense real NONSYMMETRIC matrix, and the roots of a real polynomial read as the eigenvalues of its
//! companion matrix.
//!
//! [`eigenvalues`] reduces the matrix to upper Hessenberg form and iterates the Francis double-shift QR to the real
//! Schur form (faer's `evd`); a complex eigenvalue comes with its conjugate, adjacent. [`polynomial_roots`] builds
//! the companion of the monic normalization (first row `-c_k / c_0`, ones on the subdiagonal), whose characteristic
//! polynomial is the given one, and returns its eigenvalues: the backward-stable root finder of `numpy.roots`.
//! The symmetric case keeps its own kernel ([`super::symmetric_eigen`]).

use core::fmt;

use faer::{c64, Mat};

/// Why a matrix or a polynomial has no eigenvalues here.
#[derive(Debug, Clone, PartialEq)]
pub enum EigenError {
    /// `a` does not hold `n * n` entries.
    Shape { len: usize, n: usize },
    /// An entry or coefficient is NaN or infinite.
    NonFinite { index: usize },
    /// No polynomial coefficient was given.
    Empty,
    /// The leading polynomial coefficient is zero: the degree is not what was given.
    LeadingZero,
    /// The QR iteration did not converge.
    NotConverged,
}

impl fmt::Display for EigenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { len, n } => write!(
                f,
                "eigenvalues need {n} x {n} = {} entries, got {len}",
                n * n
            ),
            Self::NonFinite { index } => write!(
                f,
                "entry {index} is not finite: eigenvalues need a finite matrix"
            ),
            Self::Empty => write!(f, "a polynomial needs at least one coefficient"),
            Self::LeadingZero => write!(
                f,
                "the leading coefficient is zero: drop it so the degree is the given one"
            ),
            Self::NotConverged => write!(
                f,
                "the Hessenberg QR iteration did not converge; rescale or balance the matrix"
            ),
        }
    }
}

impl std::error::Error for EigenError {}

fn finite(v: &[f64]) -> Result<(), EigenError> {
    v.iter()
        .position(|x| !x.is_finite())
        .map_or(Ok(()), |index| Err(EigenError::NonFinite { index }))
}

/// Every eigenvalue of the row-major `n x n` real matrix `a`, complex pairs adjacent, in Schur order.
///
/// # Errors
/// [`EigenError`]: a wrong size, a non-finite entry, or a QR iteration that does not converge.
pub fn eigenvalues(a: &[f64], n: usize) -> Result<Vec<c64>, EigenError> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(EigenError::Shape { len: a.len(), n });
    }
    finite(a)?;
    match n {
        0 => Ok(Vec::new()),
        1 => Ok(vec![c64::new(a[0], 0.0)]),
        _ => Mat::from_fn(n, n, |i, j| a[i * n + j])
            .eigenvalues()
            .map_err(|_| EigenError::NotConverged),
    }
}

/// Every root of `coefficients` (descending powers, `[1, -3, 2]` is `s^2 - 3 s + 2`), with multiplicity.
///
/// # Errors
/// [`EigenError`]: no coefficient, a zero leading coefficient, a non-finite coefficient, or no convergence.
pub fn polynomial_roots(coefficients: &[f64]) -> Result<Vec<c64>, EigenError> {
    let Some(&lead) = coefficients.first() else {
        return Err(EigenError::Empty);
    };
    finite(coefficients)?;
    if lead == 0.0 {
        return Err(EigenError::LeadingZero);
    }
    let n = coefficients.len() - 1;
    let mut companion = vec![0.0; n * n];
    for (j, c) in coefficients[1..].iter().enumerate() {
        companion[j] = -c / lead;
    }
    for i in 1..n {
        companion[i * n + i - 1] = 1.0;
    }
    eigenvalues(&companion, n)
}
