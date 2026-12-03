//! Sparse dynamic stiffness for derivative-weighted systems under the exp(iωt) convention.

use std::fmt;

use crate::linear::direct::DirectFactorization;
use crate::linear::{check_direct_residual, check_finite, LinearSolveError};
use crate::sparse::{c64, Coo, Csr, Scalar, SparseError};

/// Coordinates for the same phasor equation, not different physical models.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SolveCoordinates {
    /// The complex sparse operator and complex right-hand sides.
    Complex,
    /// The real block operator on the concatenation of real and imaginary components.
    RealBlock,
}

/// A malformed phasor system, sparse assembly refusal, or failed guarded solve.
#[derive(Debug)]
pub enum DynamicStiffnessError {
    /// An invalid dimension, coefficient, frequency, or load.
    Invalid(String),
    /// The shared sparse accumulator refused a structural entry.
    Sparse(SparseError),
    /// The shared direct factorization or its residual guard refused the solve.
    Linear(LinearSolveError),
}

impl fmt::Display for DynamicStiffnessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(formatter, "dynamic stiffness: {reason}"),
            Self::Sparse(cause) => fmt::Display::fmt(cause, formatter),
            Self::Linear(cause) => fmt::Display::fmt(cause, formatter),
        }
    }
}

impl std::error::Error for DynamicStiffnessError {}

impl From<SparseError> for DynamicStiffnessError {
    fn from(cause: SparseError) -> Self {
        Self::Sparse(cause)
    }
}

impl From<LinearSolveError> for DynamicStiffnessError {
    fn from(cause: LinearSolveError) -> Self {
        Self::Linear(cause)
    }
}

/// The assembled phasor operator `∑ A_k (iω)^k`, before sources or a solve are attached.
#[derive(Debug)]
pub struct DynamicStiffness {
    matrix: Csr<c64>,
}

impl DynamicStiffness {
    /// Assemble derivative operators from triplets in increasing derivative order.
    /// An empty operator still occupies its order, and cancelling entries retain their slots.
    ///
    /// # Errors
    /// Names invalid dimensions or frequency, or a nonfinite or out-of-range contribution.
    pub fn assemble<I, J>(
        order: usize,
        angular_frequency: f64,
        operators: I,
    ) -> Result<Self, DynamicStiffnessError>
    where
        I: IntoIterator<Item = J>,
        J: IntoIterator<Item = (u32, u32, c64)>,
    {
        if order == 0 || u32::try_from(order).is_err() {
            return Err(DynamicStiffnessError::Invalid(
                "need a positive dimension representable by sparse indices".to_owned(),
            ));
        }
        if !angular_frequency.is_finite() || angular_frequency < 0.0 {
            return Err(DynamicStiffnessError::Invalid(format!(
                "need finite nonnegative angular frequency, got {angular_frequency}"
            )));
        }
        let mut coo = Coo::new(order, order);
        let mut power = 1.0_f64;
        for (derivative, operator) in operators.into_iter().enumerate() {
            for (row, column, coefficient) in operator {
                let re = weight_component(coefficient.re, angular_frequency, power, derivative);
                let im = weight_component(coefficient.im, angular_frequency, power, derivative);
                let entry = match derivative % 4 {
                    0 => c64::new(re, im),
                    1 => c64::new(-im, re),
                    2 => c64::new(-re, -im),
                    _ => c64::new(im, -re),
                };
                if !entry.is_finite() {
                    return Err(DynamicStiffnessError::Invalid(format!(
                        "nonfinite weighted entry ({row}, {column}) at derivative order {derivative}"
                    )));
                }
                coo.push(row, column, entry)?;
            }
            power *= angular_frequency;
        }
        let matrix = coo.to_csr()?;
        check_finite(matrix.values(), "dynamic stiffness assembly")?;
        Ok(Self { matrix })
    }

    /// Assemble real sparse derivative operators using the same complex accumulator.
    ///
    /// # Errors
    /// Refuses a derivative operator of the wrong shape or an invalid weighted assembly.
    pub fn assemble_real(
        order: usize,
        angular_frequency: f64,
        operators: &[&Csr],
    ) -> Result<Self, DynamicStiffnessError> {
        for (derivative, operator) in operators.iter().enumerate() {
            if operator.shape() != (order, order) {
                return Err(DynamicStiffnessError::Invalid(format!(
                    "derivative order {derivative} has shape {:?}, expected ({order}, {order})",
                    operator.shape()
                )));
            }
        }
        Self::assemble(
            order,
            angular_frequency,
            operators.iter().map(|operator| {
                entries(operator).map(|(row, col, value)| (row, col, c64::from_real(value)))
            }),
        )
    }

    /// The complex phasor operator in canonical sparse row order.
    #[must_use]
    pub fn matrix(&self) -> &Csr<c64> {
        &self.matrix
    }

    /// The equivalent block matrix `[ Re(A) -Im(A); Im(A) Re(A) ]`.
    ///
    /// # Errors
    /// Refuses a doubled dimension outside sparse index range or an invalid sparse stamp.
    pub fn real_block(&self) -> Result<Csr, DynamicStiffnessError> {
        let order = self.matrix.shape().0;
        let n = u32::try_from(order).map_err(|_| block_size())?;
        let doubled = n.checked_mul(2).ok_or_else(block_size)? as usize;
        let mut coo = Coo::new(doubled, doubled);
        for (row, column, value) in entries(&self.matrix) {
            coo.push(row, column, value.re)?;
            coo.push(row, column + n, -value.im)?;
            coo.push(row + n, column, value.im)?;
            coo.push(row + n, column + n, value.re)?;
        }
        coo.to_csr().map_err(Into::into)
    }

    /// Solve all loads in their caller order, holding one factorization for the whole batch.
    ///
    /// # Errors
    /// Refuses malformed loads before factoring, then propagates the direct solver's refusals.
    pub fn solve_columns(
        &self,
        loads: &[impl AsRef<[c64]>],
        coordinates: SolveCoordinates,
    ) -> Result<Vec<Vec<c64>>, DynamicStiffnessError> {
        let n = self.matrix.shape().0;
        if loads.is_empty() {
            return Ok(Vec::new());
        }
        for (column, load) in loads.iter().enumerate() {
            if load.as_ref().len() != n {
                return Err(DynamicStiffnessError::Invalid(format!(
                    "load column {column} has length {}, expected {n}",
                    load.as_ref().len()
                )));
            }
            check_finite(load.as_ref(), "dynamic stiffness load")?;
        }
        match coordinates {
            SolveCoordinates::Complex => {
                let rhs = loads
                    .iter()
                    .flat_map(|load| load.as_ref())
                    .copied()
                    .collect();
                solve_batch(&self.matrix, rhs, loads.len())
            }
            SolveCoordinates::RealBlock => {
                let block = self.real_block()?;
                let rhs = loads
                    .iter()
                    .flat_map(|load| {
                        load.as_ref()
                            .iter()
                            .map(|value| value.re)
                            .chain(load.as_ref().iter().map(|value| value.im))
                    })
                    .collect();
                Ok(solve_batch(&block, rhs, loads.len())?
                    .into_iter()
                    .map(|column| {
                        let (real, imag) = column.split_at(n);
                        real.iter()
                            .zip(imag)
                            .map(|(&re, &im)| c64::new(re, im))
                            .collect()
                    })
                    .collect())
            }
        }
    }
}

fn weight_component(mut value: f64, frequency: f64, power: f64, derivative: usize) -> f64 {
    if power.is_normal() || frequency == 0.0 {
        return value * power;
    }
    // If the unweighted power lost range, apply the coefficient first. For a positive
    // fixed frequency the magnitude moves in one direction, so an intermediate zero
    // or overflow cannot return to a finite nonzero result through later factors.
    for _ in 0..derivative {
        if value == 0.0 || !value.is_finite() {
            break;
        }
        value *= frequency;
    }
    value
}

fn block_size() -> DynamicStiffnessError {
    DynamicStiffnessError::Invalid("real-block dimension exceeds sparse index range".to_owned())
}

fn entries<T: Scalar>(matrix: &Csr<T>) -> impl Iterator<Item = (u32, u32, T)> + '_ {
    (0_u32..)
        .zip(matrix.indptr().windows(2))
        .flat_map(move |(row, bounds)| {
            (bounds[0] as usize..bounds[1] as usize)
                .map(move |entry| (row, matrix.indices()[entry], matrix.values()[entry]))
        })
}

fn solve_batch<T: Scalar>(
    matrix: &Csr<T>,
    rhs: Vec<T>,
    columns: usize,
) -> Result<Vec<Vec<T>>, DynamicStiffnessError> {
    let mut factored = DirectFactorization::new(matrix).map_err(LinearSolveError::Direct)?;
    factored
        .refactor(matrix)
        .map_err(LinearSolveError::Direct)?;
    let mut solution = rhs.clone();
    factored
        .solve_in_place(&mut solution, columns)
        .map_err(LinearSolveError::Direct)?;
    let n = matrix.shape().0;
    check_finite(&solution, "dynamic stiffness solution")?;
    for (x, b) in solution.chunks_exact(n).zip(rhs.chunks_exact(n)) {
        check_direct_residual(matrix, b, x)?;
    }
    Ok(solution.chunks_exact(n).map(<[T]>::to_vec).collect())
}
