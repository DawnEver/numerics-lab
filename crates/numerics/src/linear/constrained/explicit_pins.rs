//! Symmetric elimination of pinned coordinates: rows AND columns, with the lifted load.
//!
//! [`pin_rows`](super::pin_rows) replaces a pinned row by the identity and keeps the column, so a symmetric operator turns
//! unsymmetric. [`eliminate`] also moves each pinned column to the right-hand side (`f_i -= a_ip x_p`), so the
//! free block is exactly the reduced operator `A_ff` and symmetry survives -- what a Cholesky or a symmetric
//! eigen solve downstream needs. Without a state it is the homogeneous projection (pinned rows and columns zero,
//! no identity), the form a rate or tangent correction takes.

use crate::sparse::{Coo, Csr, Scalar, SparseError};
use std::fmt;

/// Why a pin elimination refused.
#[derive(Debug, Clone, PartialEq)]
pub enum PinError<T = f64> {
    /// The matrix is not square, or the load does not match it.
    Shape(SparseError),
    /// A pin outside the system.
    OutOfRange {
        /// The pin.
        pin: u32,
        /// The order of the system.
        n: usize,
    },
    /// The prescribed values do not pair one-to-one with the pins.
    ValueCount {
        /// How many pins.
        pins: usize,
        /// How many values.
        values: usize,
    },
    /// A prescribed value is a NaN or an infinity.
    NonFiniteValue {
        /// The pin it was prescribed on.
        pin: u32,
    },
    /// One coordinate pinned twice to two different values.
    Inconsistent {
        /// The coordinate.
        pin: u32,
        /// The first value.
        first: T,
        /// The contradicting value.
        second: T,
    },
}

impl<T: fmt::Debug> fmt::Display for PinError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(e) => write!(f, "pin elimination: {e}"),
            Self::OutOfRange { pin, n } => {
                write!(f, "pin {pin} is outside the {n}x{n} system")
            }
            Self::ValueCount { pins, values } => write!(
                f,
                "pin elimination needs one prescribed value per pin; got {pins} pins and {values} values"
            ),
            Self::NonFiniteValue { pin } => {
                write!(f, "the value prescribed on pin {pin} is not finite")
            }
            Self::Inconsistent { pin, first, second } => write!(
                f,
                "coordinate {pin} is pinned twice to different values ({first:?} and {second:?})"
            ),
        }
    }
}

impl<T: fmt::Debug> std::error::Error for PinError<T> {}

impl<T> From<SparseError> for PinError<T> {
    fn from(e: SparseError) -> Self {
        Self::Shape(e)
    }
}

/// The pinned operator and, given `state = (rhs, values)`, the lifted right-hand side.
///
/// With a state, a pinned row becomes the identity and its rhs entry the prescribed value, so the solution carries
/// the pins exactly; every free row's coupling to a pinned column moves to its rhs. Without one, pinned rows and
/// columns are dropped (zero) and no rhs is returned. A coordinate may be pinned more than once to the same value.
///
/// # Errors
/// [`PinError::Shape`], [`PinError::OutOfRange`], [`PinError::ValueCount`], [`PinError::NonFiniteValue`],
/// [`PinError::Inconsistent`].
// The pair is the operator and its optional lifted load; a row index fits u32 because the Csr holds it as one.
#[allow(clippy::type_complexity, clippy::cast_possible_truncation)]
pub fn eliminate<T: Scalar>(
    matrix: &Csr<T>,
    pins: &[u32],
    state: Option<(&[T], &[T])>,
) -> Result<(Csr<T>, Option<Vec<T>>), PinError<T>> {
    let (n, n_cols) = matrix.shape();
    if n != n_cols {
        return Err(SparseError::NotSquare { n_rows: n, n_cols }.into());
    }
    if let Some((rhs, values)) = state {
        if rhs.len() != n {
            return Err(SparseError::ShapeMismatch {
                expected: n,
                got: rhs.len(),
            }
            .into());
        }
        if values.len() != pins.len() {
            return Err(PinError::ValueCount {
                pins: pins.len(),
                values: values.len(),
            });
        }
    }
    let mut fixed: Vec<Option<T>> = vec![None; n];
    for (k, &pin) in pins.iter().enumerate() {
        let slot = fixed
            .get_mut(pin as usize)
            .ok_or(PinError::OutOfRange { pin, n })?;
        let value = state.map_or(T::ZERO, |(_, values)| values[k]);
        if !value.is_finite() {
            return Err(PinError::NonFiniteValue { pin });
        }
        match *slot {
            // Both `first` and `value` are verified finite above, so `!=` treats `-0.0` and `+0.0` as consistent.
            Some(first) if first != value => {
                return Err(PinError::Inconsistent {
                    pin,
                    first,
                    second: value,
                });
            }
            _ => *slot = Some(value),
        }
    }
    let mut out = Coo::with_capacity(n, n, matrix.nnz() + pins.len());
    let mut rhs = state.map(|(rhs, _)| rhs.to_vec());
    for (row, bounds) in matrix.indptr().windows(2).enumerate() {
        if let Some(value) = fixed[row] {
            if let Some(rhs) = rhs.as_mut() {
                out.push_unchecked(row as u32, row as u32, T::ONE);
                rhs[row] = value;
            }
            continue;
        }
        let mut lift = T::ZERO;
        for p in bounds[0] as usize..bounds[1] as usize {
            let col = matrix.indices()[p];
            match fixed[col as usize] {
                Some(prescribed) => lift += matrix.values()[p] * prescribed,
                None => out.push_unchecked(row as u32, col, matrix.values()[p]),
            }
        }
        if let Some(rhs) = rhs.as_mut() {
            rhs[row] -= lift;
        }
    }
    Ok((out.to_csr()?, rhs))
}
