//! The steady harmonic response of a linear system of any derivative order.
//!
//! A system `sum_k A_k d^k x / dt^k = f e^{i omega t}` answers with `x e^{i omega t}`, where
//! `(sum_k (i omega)^k A_k) x = f` -- for the usual `K, C, M` triple that is the dynamic stiffness
//! `K + i omega C - omega^2 M`. [`dynamic_stiffness`] assembles it from operators given in increasing
//! derivative order (any count, either scalar type); [`solve_harmonic`] and [`solve_harmonic_columns`] solve it
//! through the guarded complex direct factorization, the latter with ONE factor for every load column.

use super::direct::DirectFactorization;
use super::{check_direct_residual, check_finite, solve_direct, LinearSolveError};
use crate::sparse::{c64, Coo, Csr, Scalar, SparseError};
use std::fmt;

/// Why a harmonic assembly or solve refused.
#[derive(Debug, Clone, PartialEq)]
pub enum HarmonicError {
    /// No operator was given: the derivative series is empty.
    NoOperators,
    /// The angular frequency is a NaN or an infinity.
    NonFiniteFrequency {
        /// The frequency given.
        omega: f64,
    },
    /// The operators are not square and alike, or a load does not match them.
    Shape(SparseError),
    /// The guarded direct solve refused (singular at this frequency, non-finite, or a residual past its bar).
    Solve(LinearSolveError),
}

impl fmt::Display for HarmonicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoOperators => write!(
                f,
                "the dynamic stiffness needs at least one operator (given in increasing derivative order)"
            ),
            Self::NonFiniteFrequency { omega } => {
                write!(f, "the angular frequency must be finite; got {omega}")
            }
            Self::Shape(e) => write!(f, "harmonic operators and loads disagree on a shape: {e}"),
            Self::Solve(e) => write!(
                f,
                "the harmonic solve refused ({e}); an undamped system is singular at its own resonances"
            ),
        }
    }
}

impl std::error::Error for HarmonicError {}

impl From<SparseError> for HarmonicError {
    fn from(e: SparseError) -> Self {
        Self::Shape(e)
    }
}

impl From<LinearSolveError> for HarmonicError {
    fn from(e: LinearSolveError) -> Self {
        Self::Solve(e)
    }
}

/// `sum_k (i omega)^k A_k` with `operators[k] = A_k`: for `[K, C, M]` it is `K + i omega C - omega^2 M`.
///
/// The operators must be square and of one order; their patterns may differ (the result carries the union).
///
/// # Errors
/// [`HarmonicError::NoOperators`], [`HarmonicError::NonFiniteFrequency`], [`HarmonicError::Shape`].
#[allow(clippy::cast_possible_truncation)] // a row index fits u32: the Csr holds it as one
pub fn dynamic_stiffness<T: Scalar>(
    omega: f64,
    operators: &[&Csr<T>],
) -> Result<Csr<c64>, HarmonicError>
where
    c64: From<T>,
{
    let first = operators.first().ok_or(HarmonicError::NoOperators)?;
    if !omega.is_finite() {
        return Err(HarmonicError::NonFiniteFrequency { omega });
    }
    let (n_rows, n_cols) = first.shape();
    if n_rows != n_cols {
        return Err(SparseError::NotSquare { n_rows, n_cols }.into());
    }
    let mut coo = Coo::with_capacity(n_rows, n_rows, operators.iter().map(|a| a.nnz()).sum());
    let mut weight = c64::new(1.0, 0.0);
    for operator in operators {
        let shape = operator.shape();
        if shape != (n_rows, n_rows) {
            return Err(SparseError::ShapeMismatch {
                expected: n_rows,
                got: if shape.0 == n_rows { shape.1 } else { shape.0 },
            }
            .into());
        }
        for (row, bounds) in operator.indptr().windows(2).enumerate() {
            for p in bounds[0] as usize..bounds[1] as usize {
                coo.push_unchecked(
                    row as u32,
                    operator.indices()[p],
                    weight * c64::from(operator.values()[p]),
                );
            }
        }
        weight *= c64::new(0.0, omega);
    }
    Ok(coo.to_csr()?)
}

/// Solve `(sum_k (i omega)^k A_k) x = load` through the guarded direct solve.
///
/// # Errors
/// As [`dynamic_stiffness`], plus [`HarmonicError::Solve`].
pub fn solve_harmonic<T: Scalar>(
    omega: f64,
    operators: &[&Csr<T>],
    load: &[c64],
) -> Result<Vec<c64>, HarmonicError>
where
    c64: From<T>,
{
    Ok(solve_direct(&dynamic_stiffness(omega, operators)?, load)?)
}

/// [`solve_harmonic`] for several load columns on ONE factorization; each column passes the same guard.
///
/// # Errors
/// As [`solve_harmonic`]; a column of the wrong length is [`HarmonicError::Shape`].
pub fn solve_harmonic_columns<T: Scalar>(
    omega: f64,
    operators: &[&Csr<T>],
    loads: &[Vec<c64>],
) -> Result<Vec<Vec<c64>>, HarmonicError>
where
    c64: From<T>,
{
    let operator = dynamic_stiffness(omega, operators)?;
    let n = operator.shape().0;
    if let Some(bad) = loads.iter().find(|load| load.len() != n) {
        return Err(SparseError::ShapeMismatch {
            expected: n,
            got: bad.len(),
        }
        .into());
    }
    if n == 0 || loads.is_empty() {
        return Ok(vec![Vec::new(); loads.len()]);
    }
    let mut factor = DirectFactorization::new(&operator).map_err(LinearSolveError::Direct)?;
    factor
        .refactor(&operator)
        .map_err(LinearSolveError::Direct)?;
    let mut packed: Vec<c64> = loads.iter().flatten().copied().collect();
    factor
        .solve_in_place(&mut packed, loads.len())
        .map_err(LinearSolveError::Direct)?;
    check_finite(&packed, "harmonic columns")?;
    let columns: Vec<Vec<c64>> = packed.chunks_exact(n).map(<[c64]>::to_vec).collect();
    for (load, x) in loads.iter().zip(&columns) {
        check_direct_residual(&operator, load, x)?;
    }
    Ok(columns)
}
