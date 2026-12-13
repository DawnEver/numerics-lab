//! Minimum-norm least squares of a dense real system, rank-deficient or not (`numpy.linalg.lstsq`).
//!
//! `A = U S V^T` (faer's thin SVD); every singular value at most `rcond * s_max` is treated as zero, and
//! `x = V S^+ U^T b` is the solution of least residual `||A x - b||` that has the least norm `||x||` -- the
//! Moore-Penrose pseudo-inverse applied to `b`. `rcond` defaults to `eps * max(rows, cols)`, numpy's choice.

use core::fmt;

use faer::Mat;

/// Why a system has no minimum-norm solution here.
#[derive(Debug, Clone, PartialEq)]
pub enum LeastSquaresError {
    /// `a` does not hold `rows * cols` entries, or `b` is not a whole number of `rows`-long columns.
    Shape { what: &'static str, expected: usize, found: usize },
    /// An entry is NaN or infinite.
    NonFinite { what: &'static str, index: usize },
    /// A cutoff that is negative or not finite.
    Cutoff { rcond: f64 },
    /// The SVD did not converge.
    NotConverged,
}

impl fmt::Display for LeastSquaresError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { what, expected, found } => {
                write!(f, "least squares: {what} needs a multiple of {expected} entries, got {found}")
            }
            Self::NonFinite { what, index } => write!(f, "least squares: {what} entry {index} is not finite"),
            Self::Cutoff { rcond } => write!(f, "least squares: the cutoff rcond must be finite and >= 0, got {rcond}"),
            Self::NotConverged => write!(f, "least squares: the SVD did not converge; rescale the system"),
        }
    }
}

impl std::error::Error for LeastSquaresError {}

/// The minimum-norm least-squares solution and what the SVD read.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimumNorm {
    /// Row-major `cols x k` (`k` right-hand sides).
    pub x: Vec<f64>,
    /// The singular values kept (above `rcond * s_max`).
    pub rank: usize,
    /// Every singular value of `A`, nonincreasing.
    pub singular_values: Vec<f64>,
}

/// `argmin ||x||` over `argmin ||A x - b||` for the row-major `rows x cols` matrix `a` and the row-major `rows x k`
/// right-hand sides `b`; `rcond` is the relative singular-value cutoff (`None`: `eps * max(rows, cols)`).
///
/// # Errors
/// [`LeastSquaresError`]: a wrong size, a non-finite entry, a bad cutoff, or an SVD that does not converge.
pub fn minimum_norm_least_squares(
    a: &[f64],
    rows: usize,
    cols: usize,
    b: &[f64],
    rcond: Option<f64>,
) -> Result<MinimumNorm, LeastSquaresError> {
    let cells = rows.checked_mul(cols).unwrap_or(usize::MAX);
    if a.len() != cells {
        return Err(LeastSquaresError::Shape { what: "A", expected: cells, found: a.len() });
    }
    if rows == 0 || b.len() % rows != 0 {
        return Err(LeastSquaresError::Shape { what: "b", expected: rows, found: b.len() });
    }
    for (what, v) in [("A", a), ("b", b)] {
        if let Some(index) = v.iter().position(|x| !x.is_finite()) {
            return Err(LeastSquaresError::NonFinite { what, index });
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "a matrix dimension is far below 2^52")]
    let rcond = rcond.unwrap_or(f64::EPSILON * rows.max(cols) as f64);
    if !(rcond.is_finite() && rcond >= 0.0) {
        return Err(LeastSquaresError::Cutoff { rcond });
    }
    let k = b.len() / rows;
    if cols == 0 {
        return Ok(MinimumNorm { x: vec![], rank: 0, singular_values: vec![] });
    }
    let svd = Mat::from_fn(rows, cols, |i, j| a[i * cols + j]).thin_svd().map_err(|_| LeastSquaresError::NotConverged)?;
    let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
    let singular_values: Vec<f64> = s.iter().copied().collect();
    let cutoff = rcond * singular_values.first().copied().unwrap_or(0.0);
    let rank = singular_values.iter().take_while(|&&sigma| sigma > cutoff).count();
    let mut x = vec![0.0; cols * k];
    for (r, sigma) in singular_values.iter().enumerate().take(rank) {
        for col in 0..k {
            let coefficient = (0..rows).map(|i| u[(i, r)] * b[i * k + col]).sum::<f64>() / sigma;
            for j in 0..cols {
                x[j * k + col] += v[(j, r)] * coefficient;
            }
        }
    }
    Ok(MinimumNorm { x, rank, singular_values })
}
