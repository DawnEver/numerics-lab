//! The principal real matrix logarithm `logm` by inverse scaling and squaring (Higham, "Functions of Matrices",
//! sec. 11.5).
//!
//! `log A = 2^s log(A^(1/2^s))`: repeated Denman-Beavers square roots bring `A^(1/2^s)` within `||X - I||_1 <= 1/4`,
//! where `log(I + Y) = sum_j w_j Y (I + t_j Y)^-1` -- the `m = 8` Gauss-Legendre rule on `int_0^1 Y (I + t Y)^-1 dt`,
//! the diagonal Pade approximant of degree 8 in partial fractions -- is accurate to far below `f64` round-off. A real
//! principal logarithm exists exactly when no eigenvalue lies on the closed negative real axis, which is checked
//! first by the nonsymmetric eigenvalues and refused by name. It inverts `expm` on matrices whose eigenvalues have
//! imaginary parts in `(-pi, pi)`, and so recovers a continuous flow from its exact sampled transition.

use core::fmt;

use super::eigen::eigenvalues;
use super::lapack::DenseLu;

/// Why a matrix has no real principal logarithm here.
#[derive(Debug, Clone, PartialEq)]
pub enum LogmError {
    /// `a` does not hold `n * n` entries.
    Shape { len: usize, n: usize },
    /// An entry is NaN or infinite.
    NonFinite { index: usize },
    /// An eigenvalue on the closed negative real axis (zero included): no real principal logarithm.
    NoRealLogarithm { eigenvalue: f64 },
    /// The eigenvalues, or a square root iteration, did not converge.
    NotConverged { what: &'static str },
}

impl fmt::Display for LogmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { len, n } => write!(f, "logm needs {n} x {n} = {} entries, got {len}", n * n),
            Self::NonFinite { index } => write!(f, "logm: entry {index} is not finite"),
            Self::NoRealLogarithm { eigenvalue } => write!(
                f,
                "logm: the eigenvalue {eigenvalue} lies on the closed negative real axis, so no real principal \
                 logarithm exists (a sampled flow there needs a shorter period or a complex logarithm)"
            ),
            Self::NotConverged { what } => write!(f, "logm: the {what} did not converge; rescale the matrix"),
        }
    }
}

impl std::error::Error for LogmError {}

/// Gauss-Legendre nodes and weights on `[-1, 1]`, 8 points (the positive half; the rule is symmetric).
const NODES: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const WEIGHTS: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];
/// `||X - I||_1` at which the quadrature takes over.
const NEAR_IDENTITY: f64 = 0.25;
/// Square roots before giving up (each halves the logarithm; 64 reach any finite spectrum).
const MAX_ROOTS: usize = 64;
/// Denman-Beavers iterations per square root (quadratic convergence needs far fewer).
const MAX_ITERATIONS: usize = 100;

fn identity(n: usize) -> Vec<f64> {
    let mut eye = vec![0.0; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    eye
}

fn norm1(a: &[f64], n: usize) -> f64 {
    (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

fn inverse(a: &[f64], n: usize) -> Result<Vec<f64>, LogmError> {
    let lu = DenseLu::factor(a, n).ok_or(LogmError::NotConverged {
        what: "square root (a singular iterate)",
    })?;
    let inv = lu.solve_many(&identity(n), n);
    if inv.iter().all(|x| x.is_finite()) {
        Ok(inv)
    } else {
        Err(LogmError::NotConverged {
            what: "square root (a singular iterate)",
        })
    }
}

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for l in 0..n {
            let x = a[i * n + l];
            for j in 0..n {
                out[i * n + j] += x * b[l * n + j];
            }
        }
    }
    out
}

/// The principal square root by the Denman-Beavers iteration `Y <- (Y + Z^-1)/2`, `Z <- (Z + Y^-1)/2`.
fn sqrtm(a: &[f64], n: usize) -> Result<Vec<f64>, LogmError> {
    let (mut y, mut z) = (a.to_vec(), identity(n));
    for _ in 0..MAX_ITERATIONS {
        let (y_inv, z_inv) = (inverse(&y, n)?, inverse(&z, n)?);
        let next: Vec<f64> = y.iter().zip(&z_inv).map(|(p, q)| 0.5 * (p + q)).collect();
        z = z.iter().zip(&y_inv).map(|(p, q)| 0.5 * (p + q)).collect();
        let step: Vec<f64> = next.iter().zip(&y).map(|(p, q)| p - q).collect();
        y = next;
        #[allow(
            clippy::cast_precision_loss,
            reason = "a matrix dimension is far below 2^52"
        )]
        if norm1(&step, n) <= 4.0 * f64::EPSILON * n as f64 * norm1(&y, n) {
            return Ok(y);
        }
    }
    Err(LogmError::NotConverged {
        what: "Denman-Beavers square root",
    })
}

/// The principal logarithm of the row-major real `n x n` matrix `a`.
///
/// # Errors
/// [`LogmError`]: a wrong size, a non-finite entry, an eigenvalue on the closed negative real axis, or an iteration
/// that does not converge.
pub fn logm(a: &[f64], n: usize) -> Result<Vec<f64>, LogmError> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(LogmError::Shape { len: a.len(), n });
    }
    if let Some(index) = a.iter().position(|x| !x.is_finite()) {
        return Err(LogmError::NonFinite { index });
    }
    let spectrum = eigenvalues(a, n).map_err(|_| LogmError::NotConverged {
        what: "eigenvalue iteration",
    })?;
    if let Some(lambda) = spectrum.iter().find(|l| l.im == 0.0 && l.re <= 0.0) {
        return Err(LogmError::NoRealLogarithm {
            eigenvalue: lambda.re,
        });
    }
    let eye = identity(n);
    let mut x = a.to_vec();
    let mut roots = 0;
    let mut y: Vec<f64> = x.iter().zip(&eye).map(|(p, q)| p - q).collect();
    while norm1(&y, n) > NEAR_IDENTITY {
        if roots == MAX_ROOTS {
            return Err(LogmError::NotConverged {
                what: "inverse scaling (square roots)",
            });
        }
        x = sqrtm(&x, n)?;
        roots += 1;
        y = x.iter().zip(&eye).map(|(p, q)| p - q).collect();
    }
    // log(I + Y) = sum_j w_j Y (I + t_j Y)^-1 over the nodes t_j = (1 +- xi_j) / 2 on [0, 1], weights w_j / 2.
    let mut log = vec![0.0; n * n];
    for (xi, w) in NODES.iter().zip(WEIGHTS) {
        for t in [0.5 * (1.0 - xi), 0.5 * (1.0 + xi)] {
            let shifted: Vec<f64> = eye.iter().zip(&y).map(|(i, v)| i + t * v).collect();
            let term = matmul(&y, &inverse(&shifted, n)?, n);
            for (l, v) in log.iter_mut().zip(&term) {
                *l += 0.5 * w * v;
            }
        }
    }
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        reason = "at most MAX_ROOTS = 64"
    )]
    let scale = 2f64.powi(roots as i32);
    Ok(log.into_iter().map(|v| v * scale).collect())
}
