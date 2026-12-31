//! Bases that reduce a symmetric first-order system seen through a few ports.
//!
//! The system is `E x' = -K x + B u`, `y = B^T x`, with `K` and `E` symmetric positive definite and `B` the ports: a
//! diffusion, a resistor-capacitor network, a thermal network. Its reduction is the Galerkin projection on a basis `V`,
//! `(V^T K V, V^T E V, V^T B)`, which stays symmetric and stable whatever `V`. An output that is no input is one more
//! column of `B`: the transfer function between the two is an entry of the larger one.
//!
//! * [`balanced_basis`]: balanced truncation (Moore 1981). Its error over every frequency is bounded before the reduced
//!   system is built ([`BalancedBasis::error_bound`]; Enns 1984, Glover 1984). Dense, `O(n^3)`.
//! * [`moment_basis`]: a block Krylov space at one real point, whose first `2 q` moments the projection matches (Grimme
//!   1997). Sparse and cheap at any size, with no bound on the error away from the point.

use std::fmt;

use crate::dense::matrix::dot;
use crate::dense::{
    symmetric_eigen, CholeskyError, CholeskyOptions, DenseCholesky, SymmetricEigenMethod,
};
use crate::linear::reusable_direct::ReusableDirect;
use crate::linear::LinearSolveError;
use crate::sparse::{Csr, SparseError};

/// A new Krylov direction shorter than this, against its length before the directions held were taken out of it, is
/// their combination but for rounding.
const DEFLATION: f64 = 1e-10;

/// Why no basis is built.
#[derive(Debug, Clone, PartialEq)]
pub enum ReductionError {
    /// A shape, a count or a value that no such system has.
    Input(String),
    /// `matrix` (`K` or `E`) is not positive definite: a part no conductance holds, or a state that stores nothing.
    NotDefinite {
        matrix: &'static str,
        cause: CholeskyError,
    },
    Solve(LinearSolveError),
    Sparse(SparseError),
    Eigen(String),
}

impl fmt::Display for ReductionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(why) | Self::Eigen(why) => write!(f, "{why}"),
            Self::NotDefinite { matrix, cause } => write!(f, "{matrix}: {cause}"),
            Self::Solve(why) => write!(f, "{why}"),
            Self::Sparse(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for ReductionError {}

impl From<LinearSolveError> for ReductionError {
    fn from(why: LinearSolveError) -> Self {
        Self::Solve(why)
    }
}

impl From<SparseError> for ReductionError {
    fn from(why: SparseError) -> Self {
        Self::Sparse(why)
    }
}

/// The balanced coordinates of a system, the most important first.
#[derive(Debug, Clone, PartialEq)]
pub struct BalancedBasis {
    /// The Hankel singular values, descending: what each coordinate carries from the ports to the ports. They are
    /// resolved to rounding of the first one; what is below reads as rounding, or 0.
    pub hankel: Vec<f64>,
    /// Beside each value its coordinate vector of `n` entries; `E`-orthonormal.
    pub vectors: Vec<Vec<f64>>,
}

impl BalancedBasis {
    /// The largest error, over every frequency, of the transfer function reduced on the first `kept` vectors: its
    /// spectral norm is at most twice the sum of the values left out.
    #[must_use]
    pub fn error_bound(&self, kept: usize) -> f64 {
        // the smallest first
        2.0 * self.hankel.iter().skip(kept).rev().sum::<f64>()
    }

    /// The fewest vectors whose [`Self::error_bound`] is at most `error`.
    #[must_use]
    pub fn order_within(&self, error: f64) -> usize {
        let mut tail = 0.0;
        let mut kept = self.hankel.len();
        for value in self.hankel.iter().rev() {
            tail += value;
            if 2.0 * tail > error {
                break;
            }
            kept -= 1;
        }
        kept
    }
}

/// The balanced coordinates of `(stiffness, mass, ports)`, each port a vector of `n` entries.
///
/// In the coordinates `E = L L^T` makes orthonormal the system is `z' = -A z + F u`, `y = F^T z` with a symmetric `A`, so
/// what the inputs reach and what the outputs see is one and the same Gramian, `A W + W A = F F^T`: its eigenvalues are
/// the Hankel singular values and its eigenvectors the balanced coordinates. In the eigenvectors of `A` it is read off,
/// `W_ij = (F F^T)_ij / (a_i + a_j)`.
///
/// # Errors
/// [`ReductionError`]: shapes that disagree, no port, an entry that is not finite, a matrix that is not symmetric or not
/// positive definite, an eigensolve that fails.
pub fn balanced_basis(
    stiffness: &Csr,
    mass: &Csr,
    ports: &[Vec<f64>],
) -> Result<BalancedBasis, ReductionError> {
    let n = checked(stiffness, mass, ports)?;
    let held = |matrix: &'static str| move |cause| ReductionError::NotDefinite { matrix, cause };
    let options = CholeskyOptions::default();
    let k = dense(stiffness, n);
    DenseCholesky::factor(&k, n, options).map_err(held("stiffness"))?;
    let factor = DenseCholesky::factor(&dense(mass, n), n, options).map_err(held("mass"))?;
    let half = transposed(&factor.solve_lower_many(&k, n), n);
    let mut a = factor.solve_lower_many(&half, n);
    symmetrized(&mut a, n);
    let (rates, modes) =
        symmetric_eigen(&a, n, SymmetricEigenMethod::Tridiagonal).map_err(ReductionError::Eigen)?;
    // row i: what each port moves of mode i
    let mut seen = vec![vec![0.0; ports.len()]; n];
    for (p, port) in ports.iter().enumerate() {
        let port = factor.solve_lower(port);
        for (i, row) in seen.iter_mut().enumerate() {
            row[p] = (0..n).map(|j| modes[j * n + i] * port[j]).sum();
        }
    }
    let mut gramian = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let value = dot(&seen[i], &seen[j]) / (rates[i] + rates[j]);
            gramian[i * n + j] = value;
            gramian[j * n + i] = value;
        }
    }
    let (values, turned) = symmetric_eigen(&gramian, n, SymmetricEigenMethod::Tridiagonal)
        .map_err(ReductionError::Eigen)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
    let vectors = order
        .iter()
        .map(|&c| {
            let z: Vec<f64> = (0..n)
                .map(|j| (0..n).map(|m| modes[j * n + m] * turned[m * n + c]).sum())
                .collect();
            factor.solve_upper(&z)
        })
        .collect();
    Ok(BalancedBasis {
        hankel: order.iter().map(|&i| values[i].max(0.0)).collect(),
        vectors,
    })
}

/// An `E`-orthonormal basis of the block Krylov space of `depth` blocks at the real point `shift >= 0` (1/time):
/// `(K + shift E)^-1 B`, then `(K + shift E)^-1 E` of the block before.
///
/// The reduced transfer function agrees with the full one in value and in its first `2 depth - 1` derivatives at
/// `s = shift`: 0 keeps the steady state and the slow response, a point `w` the response about that rate. A direction
/// the ones held already span is left out, so the basis has at most `depth * ports.len()` vectors.
///
/// # Errors
/// As [`balanced_basis`] for the shapes; `depth = 0`, a `shift` that is negative or not finite; a direct solve that
/// fails (a singular `K + shift E`).
pub fn moment_basis(
    stiffness: &Csr,
    mass: &Csr,
    ports: &[Vec<f64>],
    shift: f64,
    depth: usize,
) -> Result<Vec<Vec<f64>>, ReductionError> {
    checked(stiffness, mass, ports)?;
    if depth == 0 || !(shift >= 0.0 && shift.is_finite()) {
        return Err(ReductionError::Input(format!(
            "a moment basis takes at least one block and a finite point >= 0; got {depth} blocks at {shift}"
        )));
    }
    let operator = shifted(stiffness, mass, shift)?;
    let mut direct = ReusableDirect::default();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut weighted: Vec<Vec<f64>> = Vec::new();
    let mut block: Vec<Vec<f64>> = ports.to_vec();
    for _ in 0..depth {
        let mut next = Vec::with_capacity(block.len());
        for right in &block {
            let mut v = direct.solve(&operator, right)?;
            let length = norm(mass, &v)?;
            if length == 0.0 {
                continue;
            }
            // twice is enough (Kahan; Parlett)
            for _ in 0..2 {
                for (held, image) in basis.iter().zip(&weighted) {
                    let along = dot(image, &v);
                    for (x, h) in v.iter_mut().zip(held) {
                        *x -= along * h;
                    }
                }
            }
            let left = norm(mass, &v)?;
            // a NaN is no direction
            if left.is_nan() || left <= DEFLATION * length {
                continue;
            }
            for x in &mut v {
                *x /= left;
            }
            let image = mass.matvec(&v)?;
            next.push(image.clone());
            weighted.push(image);
            basis.push(v);
        }
        if next.is_empty() {
            break;
        }
        block = next;
    }
    Ok(basis)
}

fn checked(stiffness: &Csr, mass: &Csr, ports: &[Vec<f64>]) -> Result<usize, ReductionError> {
    let n = stiffness.shape().0;
    if n == 0 || stiffness.shape() != (n, n) || mass.shape() != (n, n) {
        return Err(ReductionError::Input(format!(
            "a reduction takes two square matrices of one size; got {:?} and {:?}",
            stiffness.shape(),
            mass.shape()
        )));
    }
    if ports.is_empty() || ports.iter().any(|port| port.len() != n) {
        return Err(ReductionError::Input(format!(
            "a reduction takes at least one port, each of {n} entries"
        )));
    }
    let values = stiffness.values().iter().chain(mass.values());
    if values.chain(ports.iter().flatten()).any(|v| !v.is_finite()) {
        return Err(ReductionError::Input(
            "a reduction takes finite entries only".into(),
        ));
    }
    for (matrix, name) in [(stiffness, "stiffness"), (mass, "mass")] {
        if !matrix.is_symmetric(SYMMETRY) {
            return Err(ReductionError::Input(format!(
                "the {name} is not symmetric: the projection on one basis holds for a symmetric system"
            )));
        }
    }
    Ok(n)
}

/// The asymmetry an assembly's rounding leaves.
const SYMMETRY: f64 = 1e-12;

fn norm(mass: &Csr, v: &[f64]) -> Result<f64, SparseError> {
    Ok(dot(v, &mass.matvec(v)?).sqrt())
}

fn shifted(stiffness: &Csr, mass: &Csr, shift: f64) -> Result<Csr, SparseError> {
    let n = stiffness.shape().0;
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (matrix, scale) in [(stiffness, 1.0), (mass, shift)] {
        for i in 0..n {
            for at in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                rows.push(u32::try_from(i).unwrap_or(u32::MAX));
                cols.push(matrix.indices()[at]);
                values.push(scale * matrix.values()[at]);
            }
        }
    }
    crate::sparse::Coo::from_triplets(n, n, rows, cols, values)?.to_csr()
}

fn dense(matrix: &Csr, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for at in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
            out[i * n + matrix.indices()[at] as usize] += matrix.values()[at];
        }
    }
    symmetrized(&mut out, n);
    out
}

fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[(at % n) * n + at / n]).collect()
}

fn symmetrized(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let mean = f64::midpoint(a[i * n + j], a[j * n + i]);
            a[i * n + j] = mean;
            a[j * n + i] = mean;
        }
    }
}
