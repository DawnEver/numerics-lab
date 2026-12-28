//! Eigenvalues of a dense real NONSYMMETRIC matrix, and the roots of a real polynomial read as the eigenvalues of its
//! companion matrix.
//!
//! [`eigenvalues`] balances the matrix, reduces it to upper Hessenberg form and iterates the Francis double-shift QR to the real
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
    /// An eigenvalue exceeds the finite range.
    Magnitude,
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
            Self::Magnitude => write!(
                f,
                "an eigenvalue exceeds the finite range; rescale the matrix"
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

/// What one scaling must take off the sum of a row's and its column's norm to be worth it (Parlett and Reinsch 1969).
const WORTH: f64 = 0.95;

/// `D^-1 A D` of the row-major `a`, `D` powers of two that bring each row and its column to one size (Parlett and
/// Reinsch 1969, LAPACK's `gebal` without its permutation).
///
/// The QR iteration errs by rounding of the LARGEST entry. A companion holds its coefficients beside ones, so without
/// this its roots lose as many digits as the coefficients span. A similarity by powers of two moves no eigenvalue.
fn balanced(a: &[f64], n: usize) -> Vec<f64> {
    let mut b = a.to_vec();
    let mut settled = false;
    while !settled {
        settled = true;
        for i in 0..n {
            let off = |at: &dyn Fn(usize) -> usize, b: &[f64]| -> f64 {
                (0..n).filter(|&j| j != i).map(|j| b[at(j)].abs()).sum()
            };
            let mut column = off(&|j| j * n + i, &b);
            let row = off(&|j| i * n + j, &b);
            // a row or column of zeros alone holds its own eigenvalue; a sum past the range is no measure
            if column == 0.0 || row == 0.0 || !(column + row).is_finite() {
                continue;
            }
            let before = column + row;
            let mut scale = 1.0_f64;
            while column < row / 2.0 {
                scale *= 2.0;
                column *= 4.0;
            }
            while column >= row * 2.0 {
                scale /= 2.0;
                column /= 4.0;
            }
            if (column + row) / scale < WORTH * before {
                settled = false;
                for j in 0..n {
                    b[i * n + j] /= scale;
                }
                for j in 0..n {
                    b[j * n + i] *= scale;
                }
            }
        }
    }
    b
}

/// Every eigenvalue of the row-major `n x n` real matrix `a`, complex pairs adjacent, in Schur order.
///
/// The matrix is balanced first, so an eigenvalue far below the largest entry keeps its digits as far as its own
/// condition allows.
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
        _ => {
            let b = balanced(a, n);
            Mat::from_fn(n, n, |i, j| b[i * n + j])
                .eigenvalues()
                .map_err(|_| EigenError::NotConverged)
        }
    }
}

/// The largest eigenvalue magnitude of the row-major `n x n` real matrix `a`; `0` for an empty one.
///
/// # Errors
/// As [`eigenvalues`]; [`EigenError::Magnitude`] when an eigenvalue's magnitude overflows.
pub fn spectral_radius(a: &[f64], n: usize) -> Result<f64, EigenError> {
    let radius = eigenvalues(a, n)?
        .into_iter()
        .map(|root| root.re.hypot(root.im))
        .fold(0.0, f64::max);
    if radius.is_finite() {
        Ok(radius)
    } else {
        Err(EigenError::Magnitude)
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

/// Monic polynomial of a real spectrum in descending powers. The roots must
/// have been produced in conjugate pairs (e.g. by `eigenvalues` or a map that
/// preserves conjugacy). Apply one real quadratic per pair.
///
/// # Errors
/// Unpaired roots or a non-finite coefficient.
pub fn monic_polynomial(roots: &[c64]) -> Result<Vec<f64>, String> {
    let mut coefficients = Vec::with_capacity(roots.len() + 1);
    coefficients.push(1.0);
    for &c64 {
        re: real,
        im: imaginary,
    } in roots
    {
        if imaginary == 0.0 {
            coefficients.push(0.0);
            for i in (1..coefficients.len()).rev() {
                coefficients[i] -= real * coefficients[i - 1];
            }
        } else if imaginary > 0.0 {
            let linear = -2.0 * real;
            let constant = real * real + imaginary * imaginary;
            coefficients.extend([0.0, 0.0]);
            for i in (2..coefficients.len()).rev() {
                coefficients[i] += linear * coefficients[i - 1] + constant * coefficients[i - 2];
            }
            coefficients[1] += linear;
        }
    }
    if coefficients.len() != roots.len() + 1 || coefficients.iter().any(|value| !value.is_finite())
    {
        return Err("real polynomial has invalid coefficients or unpaired roots".into());
    }
    Ok(coefficients)
}

/// Expand authored roots to a real polynomial, accepting only an imaginary
/// coefficient defect within the declared absolute representation bound.
///
/// # Errors
/// Non-finite roots, a bound that is not finite and nonnegative, a non-finite expansion, or a defect past the bound.
pub fn authored_real_polynomial(roots: &[c64], imaginary_bound: f64) -> Result<Vec<f64>, String> {
    if !imaginary_bound.is_finite()
        || imaginary_bound < 0.0
        || roots.iter().any(|root| !root.is_finite())
    {
        return Err("polynomial roots and their realness bound must be finite".into());
    }
    let mut pairing = std::collections::BTreeMap::new();
    for &c64 {
        re: real,
        im: imaginary,
    } in roots
    {
        if imaginary != 0.0 {
            let key = (
                (if real == 0.0 { 0.0 } else { real }).to_bits(),
                imaginary.abs().to_bits(),
            );
            *pairing.entry(key).or_insert(0i64) += if imaginary > 0.0 { 1 } else { -1 };
        }
    }
    if pairing.values().all(|&count| count == 0) {
        return monic_polynomial(roots);
    }
    // An authored approximation can still meet the coefficient contract.
    // Expand its actual values before projecting; do not average paired roots.
    let mut coefficients = vec![c64::new(1.0, 0.0)];
    for &root in roots {
        coefficients.push(c64::new(0.0, 0.0));
        for k in (1..coefficients.len()).rev() {
            let next = coefficients[k] - coefficients[k - 1] * root;
            coefficients[k] = next;
        }
    }
    if coefficients
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err("polynomial root expansion is non-finite".into());
    }
    if coefficients
        .iter()
        .any(|value| value.im.abs() > imaginary_bound)
    {
        return Err(
            "complex roots must come in conjugate pairs for a real-coefficient transfer function"
                .into(),
        );
    }
    Ok(coefficients.into_iter().map(|value| value.re).collect())
}
