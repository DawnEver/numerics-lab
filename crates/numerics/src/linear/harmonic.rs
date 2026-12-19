//! The steady harmonic response of a linear system of any derivative order.
//!
//! A system `sum_k A_k d^k x / dt^k = f e^{i omega t}` answers with `x e^{i omega t}`, where
//! `(sum_k (i omega)^k A_k) x = f` -- for the usual `K, C, M` triple that is the dynamic stiffness
//! `K + i omega C - omega^2 M`. [`dynamic_stiffness`] assembles it from operators given in increasing
//! derivative order (any count, either scalar type); [`solve_harmonic`] and [`solve_harmonic_columns`] solve it
//! through the guarded direct factorization, the latter with ONE factor for every load column, in either of
//! the [`SolveCoordinates`]: the complex operator, or its real `2n` block [`real_block`].
//!
//! Each weighted entry is formed so that a representable `(i omega)^k a` is never lost to an
//! intermediate `omega^k` that alone overflows or underflows (an operator in scaled units); an entry that
//! is truly out of range is refused naming its derivative order and slot, and so is a slot whose summed
//! contributions overflow.

use super::direct::DirectFactorization;
use super::{check_direct_residual, check_finite, LinearSolveError};
use crate::sparse::{c64, Coo, Csr, Scalar, SparseError};
use std::fmt;

/// The coordinates the one phasor equation is factored in -- the same system, not two models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SolveCoordinates {
    /// The complex sparse operator against complex loads.
    #[default]
    Complex,
    /// The real block `[Re A, -Im A; Im A, Re A]` against `[Re f; Im f]`, factored in real arithmetic.
    RealBlock,
}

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
    /// One weighted contribution `(i omega)^k a` is not finite: its coefficient is not, or the product
    /// itself is out of range.
    NonFiniteEntry {
        /// The derivative order `k` of the operator it came from.
        derivative: usize,
        /// Its row.
        row: u32,
        /// Its column.
        col: u32,
        /// The angular frequency it was weighted at.
        omega: f64,
    },
    /// The finite contributions to one slot overflowed when summed across derivative orders.
    NonFiniteSum {
        /// Its row.
        row: u32,
        /// Its column.
        col: u32,
    },
    /// A load column holds a NaN or an infinity.
    NonFiniteLoad {
        /// Which column.
        column: usize,
        /// Its first non-finite row.
        row: usize,
    },
    /// The real block's order `2n` does not fit a sparse index.
    RealBlockTooLarge {
        /// The complex order `n`.
        order: usize,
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
            Self::NonFiniteEntry {
                derivative,
                row,
                col,
                omega,
            } => write!(
                f,
                "entry ({row}, {col}) at derivative order {derivative} is not finite once weighted by \
                 (i omega)^{derivative} at omega = {omega}: a non-finite coefficient, or a product out of f64 \
                 range -- rescale that operator's units or the frequency"
            ),
            Self::NonFiniteSum { row, col } => write!(
                f,
                "the contributions to entry ({row}, {col}) are finite but overflow when summed across derivative \
                 orders -- rescale the operators' units"
            ),
            Self::NonFiniteLoad { column, row } => write!(
                f,
                "load column {column} holds a non-finite value at row {row}; refused before factoring"
            ),
            Self::RealBlockTooLarge { order } => write!(
                f,
                "the real block of an order-{order} complex system has order {}, past the sparse index range \
                 (u32) -- solve in SolveCoordinates::Complex",
                order.saturating_mul(2)
            ),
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
/// The operators must be square and of one order; their patterns may differ (the result carries the union,
/// and an empty operator still holds its derivative order). A slot whose contributions cancel keeps its
/// explicit zero, so the pattern never depends on the frequency.
///
/// # Errors
/// [`HarmonicError::NoOperators`], [`HarmonicError::NonFiniteFrequency`], [`HarmonicError::Shape`],
/// [`HarmonicError::NonFiniteEntry`], [`HarmonicError::NonFiniteSum`].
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
    let mut power = 1.0_f64;
    for (derivative, operator) in operators.iter().enumerate() {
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
                let col = operator.indices()[p];
                let entry = weighted(c64::from(operator.values()[p]), omega, power, derivative);
                if !Scalar::is_finite(entry) {
                    return Err(HarmonicError::NonFiniteEntry {
                        derivative,
                        row: row as u32,
                        col,
                        omega,
                    });
                }
                coo.push_unchecked(row as u32, col, entry);
            }
        }
        power *= omega;
    }
    let z = coo.to_csr()?;
    if let Some((row, col)) = first_non_finite(&z) {
        return Err(HarmonicError::NonFiniteSum { row, col });
    }
    Ok(z)
}

/// `(i omega)^k a`: the real factor `omega^k` scales each component, then `i^k` rotates it exactly.
///
/// `power` is `omega^k` as accumulated; when it alone left the normal range (and `omega != 0`), the
/// coefficient is multiplied by `omega` `k` times instead, so a coefficient in scaled units brings the product
/// back into range. For a fixed `omega` the magnitude moves one way, so a zero or an overflow met on the way
/// cannot turn back into a finite nonzero result.
fn weighted(a: c64, omega: f64, power: f64, k: usize) -> c64 {
    let scale = |mut x: f64| {
        if power.is_normal() || omega == 0.0 {
            return x * power;
        }
        for _ in 0..k {
            if x == 0.0 || !x.is_finite() {
                break;
            }
            x *= omega;
        }
        x
    };
    let (re, im) = (scale(a.re), scale(a.im));
    match k % 4 {
        0 => c64::new(re, im),
        1 => c64::new(-im, re),
        2 => c64::new(-re, -im),
        _ => c64::new(im, -re),
    }
}

/// The first slot of `z` holding a non-finite value, in row order.
#[allow(clippy::cast_possible_truncation)] // a row index fits u32: the Csr holds it as one
fn first_non_finite(z: &Csr<c64>) -> Option<(u32, u32)> {
    z.indptr().windows(2).enumerate().find_map(|(row, bounds)| {
        (bounds[0] as usize..bounds[1] as usize)
            .find(|&p| !Scalar::is_finite(z.values()[p]))
            .map(|p| (row as u32, z.indices()[p]))
    })
}

/// The real block `[Re Z, -Im Z; Im Z, Re Z]` of a square complex `z`: `Z x = f` is this block on
/// `[Re x; Im x] = [Re f; Im f]`. Every complex slot stamps all four blocks, zeros included, so the
/// pattern is the complex pattern's and never the values'.
///
/// # Errors
/// [`HarmonicError::Shape`] for a non-square `z`, [`HarmonicError::RealBlockTooLarge`] when `2n` passes
/// the sparse index range.
#[allow(clippy::cast_possible_truncation)] // a row index fits u32: the Csr holds it as one
pub fn real_block(z: &Csr<c64>) -> Result<Csr, HarmonicError> {
    let (n_rows, n_cols) = z.shape();
    if n_rows != n_cols {
        return Err(SparseError::NotSquare { n_rows, n_cols }.into());
    }
    let n = u32::try_from(n_rows)
        .ok()
        .filter(|n| n.checked_mul(2).is_some())
        .ok_or(HarmonicError::RealBlockTooLarge { order: n_rows })?;
    let mut coo = Coo::with_capacity(2 * n_rows, 2 * n_rows, 4 * z.nnz());
    for (row, bounds) in z.indptr().windows(2).enumerate() {
        let row = row as u32;
        for p in bounds[0] as usize..bounds[1] as usize {
            let (col, v) = (z.indices()[p], z.values()[p]);
            coo.push_unchecked(row, col, v.re);
            coo.push_unchecked(row, col + n, -v.im);
            coo.push_unchecked(row + n, col, v.im);
            coo.push_unchecked(row + n, col + n, v.re);
        }
    }
    Ok(coo.to_csr()?)
}

/// Solve `(sum_k (i omega)^k A_k) x = load` through the guarded direct solve, in `coordinates`.
///
/// # Errors
/// As [`solve_harmonic_columns`].
pub fn solve_harmonic<T: Scalar>(
    omega: f64,
    operators: &[&Csr<T>],
    load: &[c64],
    coordinates: SolveCoordinates,
) -> Result<Vec<c64>, HarmonicError>
where
    c64: From<T>,
{
    let mut columns = solve_harmonic_columns(omega, operators, &[load], coordinates)?;
    Ok(columns.pop().unwrap_or_default())
}

/// [`solve_harmonic`] for several load columns, in their order, on ONE factorization; each column passes the
/// same guard (finite, and its relative residual within the direct bar on the system actually factored).
///
/// # Errors
/// As [`dynamic_stiffness`] and [`real_block`]; a column of the wrong length is [`HarmonicError::Shape`], a
/// non-finite one [`HarmonicError::NonFiniteLoad`] (both before factoring); then [`HarmonicError::Solve`].
pub fn solve_harmonic_columns<T: Scalar, L: AsRef<[c64]>>(
    omega: f64,
    operators: &[&Csr<T>],
    loads: &[L],
    coordinates: SolveCoordinates,
) -> Result<Vec<Vec<c64>>, HarmonicError>
where
    c64: From<T>,
{
    let operator = dynamic_stiffness(omega, operators)?;
    let n = operator.shape().0;
    for (column, load) in loads.iter().map(AsRef::as_ref).enumerate() {
        if load.len() != n {
            return Err(SparseError::ShapeMismatch {
                expected: n,
                got: load.len(),
            }
            .into());
        }
        if let Some(row) = load.iter().position(|v| !Scalar::is_finite(*v)) {
            return Err(HarmonicError::NonFiniteLoad { column, row });
        }
    }
    if n == 0 || loads.is_empty() {
        return Ok(vec![Vec::new(); loads.len()]);
    }
    match coordinates {
        SolveCoordinates::Complex => {
            let packed: Vec<c64> = loads.iter().flat_map(AsRef::as_ref).copied().collect();
            Ok(solve_packed(&operator, &packed, n)?
                .chunks_exact(n)
                .map(<[c64]>::to_vec)
                .collect())
        }
        SolveCoordinates::RealBlock => {
            let block = real_block(&operator)?;
            let packed: Vec<f64> = loads
                .iter()
                .flat_map(|load| {
                    let load = load.as_ref();
                    load.iter().map(|v| v.re).chain(load.iter().map(|v| v.im))
                })
                .collect();
            Ok(solve_packed(&block, &packed, 2 * n)?
                .chunks_exact(2 * n)
                .map(|x| {
                    let (re, im) = x.split_at(n);
                    re.iter().zip(im).map(|(&a, &b)| c64::new(a, b)).collect()
                })
                .collect())
        }
    }
}

/// The column-major `rhs` (columns of length `n`) solved on one guarded factorization of `matrix`.
fn solve_packed<T: Scalar>(
    matrix: &Csr<T>,
    rhs: &[T],
    n: usize,
) -> Result<Vec<T>, LinearSolveError> {
    let mut factor = DirectFactorization::new(matrix).map_err(LinearSolveError::Direct)?;
    factor.refactor(matrix).map_err(LinearSolveError::Direct)?;
    let mut x = rhs.to_vec();
    factor
        .solve_in_place(&mut x, rhs.len() / n)
        .map_err(LinearSolveError::Direct)?;
    check_finite(&x, "harmonic columns")?;
    for (b, xk) in rhs.chunks_exact(n).zip(x.chunks_exact(n)) {
        check_direct_residual(matrix, b, xk)?;
    }
    Ok(x)
}
