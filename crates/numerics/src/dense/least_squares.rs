//! Dense linear least squares and low-order surrogate correction fits.
//!
//! Solves weighted or unweighted linear least-squares problems
//! `min_x ||W^(1/2) (A x - b)||_2` via two selectable factorizations:
//!
//! * [`LeastSquaresMethod::Qr`]: column-pivoted Householder QR factorization for overdetermined/square full-rank
//!   systems; refuses underdetermined and rank-deficient design matrices explicitly.
//! * [`LeastSquaresMethod::Svd`]: thin singular value decomposition with relative cutoff `rcond`, returning the
//!   minimum-norm solution, exact singular values, and numerical rank even for rank-deficient or underdetermined
//!   design matrices.
//!
//! Built directly on top of [`solve_linear_least_squares`], [`fit_correction`] identifies scalar two-stage
//! correction models ([`CorrectionModel::Ratio`], [`CorrectionModel::Affine`], [`CorrectionModel::Polynomial`])
//! mapping low-fidelity predictions onto high-fidelity reference values.

use faer::linalg::solvers::SolveLstsq;
use faer::Mat;

use crate::dense::matrix::Dense;

/// Numerical factorization used to solve a dense linear least-squares problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeastSquaresMethod {
    /// Column-pivoted Householder QR factorization; fast for full-rank overdetermined/square systems,
    /// refuses underdetermined and numerically rank-deficient matrices (rank and condition number are
    /// estimated from `|R_kk|`; select [`Self::Svd`] for exact singular values and minimum-norm solutions).
    #[default]
    Qr,
    /// Thin singular value decomposition with relative singular-value cutoff `rcond`; handles rank deficiency
    /// and underdetermined systems with exact `sigma_max / sigma_min`.
    Svd,
}

/// Parametric form for a scalar surrogate-to-reference correction model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrectionModel {
    /// Proportional scaling `y = c_0 * x`.
    Ratio,
    /// Affine correction `y = c_0 + c_1 * x`.
    Affine,
    /// Polynomial correction `y = sum_{k=0..=degree} c_k * x^k` in the monomial basis.
    Polynomial {
        /// Polynomial degree (`>= 1`).
        degree: usize,
    },
}

impl CorrectionModel {
    /// Design-matrix column count (`1` for [`Self::Ratio`], `2` for [`Self::Affine`], `degree + 1` for
    /// [`Self::Polynomial`]).
    #[must_use]
    pub const fn columns(self) -> usize {
        match self {
            Self::Ratio => 1,
            Self::Affine => 2,
            Self::Polynomial { degree } => degree.saturating_add(1),
        }
    }
}

/// Reason a dense least-squares solve or correction fit refused its inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum LeastSquaresError {
    /// Design matrix has zero rows or zero columns.
    EmptySystem,
    /// Input dimensions disagree.
    ShapeMismatch(String),
    /// An input entry is NaN or infinite.
    NonFinite(String),
    /// A sample weight is non-positive or non-finite.
    NonPositiveWeight {
        /// Zero-based sample index.
        index: usize,
        /// The rejected weight.
        weight: f64,
    },
    /// Relative cutoff `rcond` is not finite or outside `[0, 1)`.
    InvalidTolerance(f64),
    /// Polynomial degree is invalid (`degree < 1`).
    InvalidDegree(String),
    /// Too few samples were supplied for the chosen correction model.
    InsufficientSamples {
        /// Number of samples provided.
        samples: usize,
        /// Minimum samples required by the model.
        required: usize,
    },
    /// Design matrix has fewer rows than columns under a method that requires `rows >= cols`.
    Underdetermined {
        /// Row count of the design matrix.
        rows: usize,
        /// Column count of the design matrix.
        cols: usize,
    },
    /// The design matrix is numerically rank-deficient under the chosen method.
    RankDeficient {
        /// Numerical rank detected.
        rank: usize,
        /// Expected column count.
        cols: usize,
    },
    /// Factorization failed to converge.
    FactorFailed(String),
}

impl std::fmt::Display for LeastSquaresError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySystem => f.write_str(
                "linear least squares requires a non-empty design matrix (rows >= 1, cols >= 1)",
            ),
            Self::ShapeMismatch(msg) => write!(f, "least-squares shape mismatch: {msg}"),
            Self::NonFinite(msg) => write!(f, "least-squares non-finite input: {msg}"),
            Self::NonPositiveWeight { index, weight } => {
                write!(
                    f,
                    "least-squares weight[{index}] = {weight} must be finite and positive -- pass strictly positive weights"
                )
            }
            Self::InvalidTolerance(rcond) => {
                write!(
                    f,
                    "least-squares rcond = {rcond} must be finite and in [0, 1) -- pass a cutoff in [0, 1) or default_rcond"
                )
            }
            Self::InvalidDegree(msg) => {
                write!(
                    f,
                    "correction fit invalid degree: {msg} -- pass polynomial degree >= 1"
                )
            }
            Self::InsufficientSamples { samples, required } => {
                write!(
                    f,
                    "correction fit requires at least {required} samples, got {samples} -- supply more samples or choose a lower-order CorrectionModel"
                )
            }
            Self::Underdetermined { rows, cols } => {
                write!(
                    f,
                    "least-squares design matrix is underdetermined ({rows} rows < {cols} columns) under Qr -- select LeastSquaresMethod::Svd for the minimum-norm solution or supply at least {cols} rows"
                )
            }
            Self::RankDeficient { rank, cols } => {
                write!(
                    f,
                    "least-squares design matrix is rank-deficient (rank {rank} < {cols} columns) under Qr -- select LeastSquaresMethod::Svd or reduce rcond"
                )
            }
            Self::FactorFailed(msg) => write!(f, "least-squares factorization failed: {msg}"),
        }
    }
}

impl std::error::Error for LeastSquaresError {}

/// Solution and diagnostics of [`solve_linear_least_squares`].
#[derive(Debug, Clone, PartialEq)]
pub struct LinearLeastSquaresResult {
    /// Fitted parameters `X`, row-major `a.cols x k` (`k` right-hand sides; a vector when `k = 1`).
    pub coefficients: Vec<f64>,
    /// Unweighted residuals `R = A X - B`, row-major `a.rows x k`.
    pub residuals: Vec<f64>,
    /// Weighted residual norm `||W^(1/2) (A X - B)||_F` (Euclidean for one right-hand side).
    pub residual_norm: f64,
    /// Coefficient of determination `R^2`, pooled over the right-hand sides, each centered on its own mean (weighted
    /// when `weights` is supplied; `1.0` for constant exact fits). Note: for no-intercept models such as
    /// [`CorrectionModel::Ratio`], centered total sum of squares means `R^2` can be negative when the proportional
    /// model fits worse than the sample mean.
    pub r_squared: f64,
    /// Numerical rank of the weighted design matrix (exact singular-value count under [`LeastSquaresMethod::Svd`];
    /// column-pivoted `|R_kk| > rcond * |R_00|` heuristic under [`LeastSquaresMethod::Qr`]).
    pub rank: usize,
    /// Condition-number estimate: exact `sigma_max / sigma_min` on the retained rank under
    /// [`LeastSquaresMethod::Svd`], or the column-pivoted `R`-diagonal ratio `max|R_kk| / min|R_kk|` under
    /// [`LeastSquaresMethod::Qr`] (`inf` if rank is 0).
    pub condition_number: f64,
    /// Every singular value of the weighted design, nonincreasing ([`LeastSquaresMethod::Svd`]; empty for
    /// [`LeastSquaresMethod::Qr`]).
    pub singular_values: Vec<f64>,
}

/// Fitted scalar correction model returned by [`fit_correction`].
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectionFit {
    /// Selected correction model form.
    pub model: CorrectionModel,
    /// Fitted coefficients: `[scale]` for `Ratio`, `[offset, slope]` for `Affine`, `[c_0, ..., c_d]` for `Polynomial`.
    pub coefficients: Vec<f64>,
    /// Pointwise residuals `predict(source_i) - target_i`.
    pub residuals: Vec<f64>,
    /// Maximum absolute pointwise residual `max_i |r_i|`.
    pub max_abs_error: f64,
    /// Root-mean-square pointwise residual `sqrt(mean(r_i^2))`.
    pub rmse: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
    /// Numerical rank of the design matrix.
    pub rank: usize,
}

impl CorrectionFit {
    /// Evaluate the fitted correction model at a scalar low-fidelity value `x`.
    #[must_use]
    pub fn predict(&self, x: f64) -> f64 {
        match self.model {
            CorrectionModel::Ratio => self.coefficients[0] * x,
            CorrectionModel::Affine => self.coefficients[0] + self.coefficients[1] * x,
            CorrectionModel::Polynomial { .. } => {
                // Horner's method for numerical stability.
                self.coefficients
                    .iter()
                    .rev()
                    .fold(0.0, |acc, &c| acc * x + c)
            }
        }
    }
}

fn usize_to_f64(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Default relative singular-value cutoff for rank determination: `min(max(m, n) * eps, 1e-6)`.
///
/// The `1e-6` cap prevents very tall matrices from discarding moderately ill-conditioned but meaningful
/// directions by default; callers requiring a tighter or looser threshold should pass an explicit `rcond`.
#[must_use]
pub fn default_rcond(rows: usize, cols: usize) -> f64 {
    let dim = usize_to_f64(rows.max(cols));
    (dim * f64::EPSILON).min(1e-6)
}

fn solve_qr(
    mat_a: &Mat<f64>,
    mat_b: &Mat<f64>,
    rows: usize,
    cols: usize,
    rcond: f64,
) -> Result<(Vec<f64>, usize, f64, Vec<f64>), LeastSquaresError> {
    if rows < cols {
        return Err(LeastSquaresError::Underdetermined { rows, cols });
    }
    let qr = mat_a.col_piv_qr();
    let r_factor = qr.R();
    let diag: Vec<f64> = (0..cols).map(|k| r_factor[(k, k)].abs()).collect();
    let max_diag = diag.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = rcond * max_diag;
    let numerical_rank = if max_diag == 0.0 {
        0
    } else {
        diag.iter().filter(|&&entry| entry > cutoff).count()
    };
    if numerical_rank < cols {
        return Err(LeastSquaresError::RankDeficient {
            rank: numerical_rank,
            cols,
        });
    }
    let min_diag = diag.iter().copied().fold(f64::INFINITY, f64::min);
    let solved = qr.solve_lstsq(mat_b);
    let k = mat_b.ncols();
    let coeffs: Vec<f64> = (0..cols * k).map(|i| solved[(i / k, i % k)]).collect();
    let cond = if min_diag > 0.0 {
        max_diag / min_diag
    } else {
        f64::INFINITY
    };
    Ok((coeffs, numerical_rank, cond, Vec::new()))
}

fn solve_svd(
    mat_a: &Mat<f64>,
    mat_b: &Mat<f64>,
    rows: usize,
    cols: usize,
    rcond: f64,
) -> Result<(Vec<f64>, usize, f64, Vec<f64>), LeastSquaresError> {
    let svd = mat_a
        .thin_svd()
        .map_err(|err| LeastSquaresError::FactorFailed(format!("{err:?}")))?;
    let u_mat = svd.U();
    let v_mat = svd.V();
    let singular = svd.S();
    let thin_dim = rows.min(cols);
    let mut s_max = 0.0_f64;
    for idx in 0..thin_dim {
        s_max = s_max.max(singular[idx].abs());
    }
    let cutoff = rcond * s_max;
    let mut rank = 0usize;
    let mut s_min_kept = f64::INFINITY;
    let k = mat_b.ncols();
    let mut coeffs = vec![0.0; cols * k];
    if s_max > 0.0 {
        for idx in 0..thin_dim {
            let sigma = singular[idx];
            if sigma.abs() > cutoff {
                rank += 1;
                s_min_kept = s_min_kept.min(sigma.abs());
                // One factorization for every right-hand side: x_j += v_idx (u_idx . b_j) / sigma.
                for rhs_col in 0..k {
                    let mut ut_b = 0.0;
                    for row in 0..rows {
                        ut_b += u_mat[(row, idx)] * mat_b[(row, rhs_col)];
                    }
                    let scale = ut_b / sigma;
                    for col in 0..cols {
                        coeffs[col * k + rhs_col] += v_mat[(col, idx)] * scale;
                    }
                }
            }
        }
    }
    let cond = if rank > 0 && s_min_kept > 0.0 {
        s_max / s_min_kept
    } else {
        f64::INFINITY
    };
    let singular_values = (0..thin_dim).map(|idx| singular[idx].abs()).collect();
    Ok((coeffs, rank, cond, singular_values))
}

fn validate_sqrt_weights(
    weights: Option<&[f64]>,
    rows: usize,
) -> Result<Vec<f64>, LeastSquaresError> {
    match weights {
        Some(ws) => {
            if ws.len() != rows {
                return Err(LeastSquaresError::ShapeMismatch(format!(
                    "weights length {} disagrees with design matrix rows {rows}",
                    ws.len(),
                )));
            }
            let mut out = Vec::with_capacity(ws.len());
            for (index, &weight) in ws.iter().enumerate() {
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(LeastSquaresError::NonPositiveWeight { index, weight });
                }
                out.push(weight.sqrt());
            }
            Ok(out)
        }
        None => Ok(vec![1.0; rows]),
    }
}

/// Solve the weighted or unweighted dense linear least-squares problem `min_X ||W^(1/2)(A X - B)||_F`.
///
/// `rhs` is row-major `a.rows x k`: one right-hand side when its length is `a.rows`, `k` of them solved at once on
/// one factorization when it is `k * a.rows`. Under [`LeastSquaresMethod::Svd`] every column is the minimum-norm
/// solution (the pseudo-inverse applied to it) and the singular values are returned.
///
/// # Errors
/// Returns [`LeastSquaresError`] for empty systems, shape mismatches, non-finite inputs, non-positive weights,
/// invalid `rcond`, or a rank-deficient matrix when [`LeastSquaresMethod::Qr`] is selected.
pub fn solve_linear_least_squares(
    design: &Dense,
    rhs: &[f64],
    weights: Option<&[f64]>,
    method: LeastSquaresMethod,
    rcond: f64,
) -> Result<LinearLeastSquaresResult, LeastSquaresError> {
    if design.rows == 0 || design.cols == 0 {
        return Err(LeastSquaresError::EmptySystem);
    }
    if design.data.len() != design.rows * design.cols {
        return Err(LeastSquaresError::ShapeMismatch(format!(
            "design matrix claims {}x{} but carries {} entries",
            design.rows,
            design.cols,
            design.data.len()
        )));
    }
    if rhs.is_empty() || !rhs.len().is_multiple_of(design.rows) {
        return Err(LeastSquaresError::ShapeMismatch(format!(
            "right-hand side length {} is not a whole number of columns of the design's {} rows",
            rhs.len(),
            design.rows
        )));
    }
    if !rcond.is_finite() || !(0.0..1.0).contains(&rcond) {
        return Err(LeastSquaresError::InvalidTolerance(rcond));
    }
    if design.data.iter().any(|val| !val.is_finite()) {
        return Err(LeastSquaresError::NonFinite(
            "design matrix contains NaN or Inf".to_owned(),
        ));
    }
    if rhs.iter().any(|val| !val.is_finite()) {
        return Err(LeastSquaresError::NonFinite(
            "right-hand side contains NaN or Inf".to_owned(),
        ));
    }

    let rows = design.rows;
    let cols = design.cols;
    let sqrt_w = validate_sqrt_weights(weights, rows)?;
    let mut mat_a = Mat::<f64>::zeros(rows, cols);
    let k = rhs.len() / rows;
    let mut mat_b = Mat::<f64>::zeros(rows, k);
    for row in 0..rows {
        let sw = sqrt_w[row];
        for rhs_col in 0..k {
            mat_b[(row, rhs_col)] = sw * rhs[row * k + rhs_col];
        }
        for col in 0..cols {
            mat_a[(row, col)] = sw * design.data[row * cols + col];
        }
    }

    let (coefficients, rank, condition_number, singular_values) = match method {
        LeastSquaresMethod::Qr => solve_qr(&mat_a, &mat_b, rows, cols, rcond)?,
        LeastSquaresMethod::Svd => solve_svd(&mat_a, &mat_b, rows, cols, rcond)?,
    };

    let w_sum: f64 = sqrt_w.iter().map(|sw| sw * sw).sum();
    let mut residuals = vec![0.0; rows * k];
    let mut ss_res_w = 0.0;
    let mut ss_tot_w = 0.0;
    for rhs_col in 0..k {
        let y_mean_w = (0..rows)
            .map(|row| sqrt_w[row] * sqrt_w[row] * rhs[row * k + rhs_col])
            .sum::<f64>()
            / w_sum;
        for row in 0..rows {
            let mut pred = 0.0;
            for col in 0..cols {
                pred += design.data[row * cols + col] * coefficients[col * k + rhs_col];
            }
            let err = pred - rhs[row * k + rhs_col];
            residuals[row * k + rhs_col] = err;
            let weight = sqrt_w[row] * sqrt_w[row];
            ss_res_w += weight * err * err;
            let diff = rhs[row * k + rhs_col] - y_mean_w;
            ss_tot_w += weight * diff * diff;
        }
    }

    let residual_norm = ss_res_w.sqrt();
    let r_squared = if ss_tot_w == 0.0 {
        if ss_res_w == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        1.0 - ss_res_w / ss_tot_w
    };

    Ok(LinearLeastSquaresResult {
        coefficients,
        residuals,
        residual_norm,
        r_squared,
        rank,
        condition_number,
        singular_values,
    })
}

/// Fit a scalar correction model mapping low-fidelity `source` samples onto high-fidelity `target` samples
/// using [`default_rcond`].
///
/// Equivalent to [`fit_correction_with_rcond`] with `rcond = default_rcond(rows, cols)`.
///
/// # Errors
/// Returns [`LeastSquaresError`] for mismatched lengths, insufficient samples for the selected model,
/// non-finite inputs, invalid polynomial degree, or a rank-deficient design matrix under `Qr`.
pub fn fit_correction(
    source: &[f64],
    target: &[f64],
    weights: Option<&[f64]>,
    model: CorrectionModel,
    method: LeastSquaresMethod,
) -> Result<CorrectionFit, LeastSquaresError> {
    fit_correction_with_rcond(
        source,
        target,
        weights,
        model,
        method,
        default_rcond(source.len(), model.columns()),
    )
}

/// Fit a scalar correction model mapping low-fidelity `source` samples onto high-fidelity `target` samples
/// using an explicit relative rank cutoff `rcond` in `[0, 1)`.
///
/// # Errors
/// Returns [`LeastSquaresError`] for mismatched lengths, insufficient samples for the selected model,
/// non-finite inputs, invalid polynomial degree, invalid `rcond`, or a rank-deficient design matrix under `Qr`.
pub fn fit_correction_with_rcond(
    source: &[f64],
    target: &[f64],
    weights: Option<&[f64]>,
    model: CorrectionModel,
    method: LeastSquaresMethod,
    rcond: f64,
) -> Result<CorrectionFit, LeastSquaresError> {
    if source.len() != target.len() {
        return Err(LeastSquaresError::ShapeMismatch(format!(
            "source length {} disagrees with target length {}",
            source.len(),
            target.len()
        )));
    }
    let rows = source.len();
    if matches!(model, CorrectionModel::Polynomial { degree: 0 }) {
        return Err(LeastSquaresError::InvalidDegree(
            "polynomial correction degree must be >= 1".to_owned(),
        ));
    }
    let cols = model.columns();
    if rows < cols {
        return Err(LeastSquaresError::InsufficientSamples {
            samples: rows,
            required: cols,
        });
    }
    if source.iter().any(|val| !val.is_finite()) {
        return Err(LeastSquaresError::NonFinite(
            "source contains NaN or Inf".to_owned(),
        ));
    }
    if target.iter().any(|val| !val.is_finite()) {
        return Err(LeastSquaresError::NonFinite(
            "target contains NaN or Inf".to_owned(),
        ));
    }

    let mut data = Vec::with_capacity(rows * cols);
    for &sample in source {
        match model {
            CorrectionModel::Ratio => data.push(sample),
            CorrectionModel::Affine => {
                data.push(1.0);
                data.push(sample);
            }
            CorrectionModel::Polynomial { degree } => {
                let mut power = 1.0;
                for _ in 0..=degree {
                    data.push(power);
                    power *= sample;
                }
            }
        }
    }
    let design = Dense { rows, cols, data };
    let solved = solve_linear_least_squares(&design, target, weights, method, rcond)?;
    let max_abs_error = solved
        .residuals
        .iter()
        .map(|err| err.abs())
        .fold(0.0_f64, f64::max);
    let mse = solved.residuals.iter().map(|err| err * err).sum::<f64>() / usize_to_f64(rows);

    Ok(CorrectionFit {
        model,
        coefficients: solved.coefficients,
        residuals: solved.residuals,
        max_abs_error,
        rmse: mse.sqrt(),
        r_squared: solved.r_squared,
        rank: solved.rank,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_and_svd_match_on_overdetermined_linear_system() {
        let rows = [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 2.0, -1.0],
            [1.0, -1.0, 2.0],
        ];
        let true_x = [2.0, 3.5, -1.25];
        let mut data = Vec::new();
        let mut rhs = Vec::new();
        for row in rows {
            data.extend_from_slice(&row);
            rhs.push(row[0] * true_x[0] + row[1] * true_x[1] + row[2] * true_x[2]);
        }
        let design = Dense::new(5, 3, data).expect("valid shape");

        for method in [LeastSquaresMethod::Qr, LeastSquaresMethod::Svd] {
            let res = solve_linear_least_squares(&design, &rhs, None, method, default_rcond(5, 3))
                .expect("full-rank least squares solves");
            assert_eq!(res.rank, 3);
            assert!(res.residual_norm < 1e-12);
            assert!((res.r_squared - 1.0).abs() < 1e-12);
            for (got, want) in res.coefficients.iter().zip(true_x) {
                assert!((got - want).abs() < 1e-12, "got {got} vs {want}");
            }
        }
    }

    #[test]
    fn weighted_least_squares_favors_high_weight_samples() {
        let design = Dense::new(2, 1, vec![1.0, 1.0]).expect("valid shape");
        let rhs = [0.0, 10.0];
        let weights = [1.0, 9.0];
        for method in [LeastSquaresMethod::Qr, LeastSquaresMethod::Svd] {
            let res = solve_linear_least_squares(&design, &rhs, Some(&weights), method, 1e-12)
                .expect("weighted solve");
            assert!((res.coefficients[0] - 9.0).abs() < 1e-12);
        }
    }

    #[test]
    fn rank_deficient_matrix_refuses_qr_and_returns_minimum_norm_svd() {
        let design = Dense::new(3, 2, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]).expect("valid shape");
        let rhs = [2.0, 4.0, 6.0];

        let qr_err = solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Qr, 1e-12)
            .expect_err("QR refuses rank deficiency");
        assert!(matches!(
            qr_err,
            LeastSquaresError::RankDeficient { rank: 1, cols: 2 }
        ));

        let svd_res =
            solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Svd, 1e-12)
                .expect("SVD handles rank deficiency");
        assert_eq!(svd_res.rank, 1);
        assert!((svd_res.coefficients[0] - 1.0).abs() < 1e-12);
        assert!((svd_res.coefficients[1] - 1.0).abs() < 1e-12);
        assert!(svd_res.residual_norm < 1e-12);
    }

    #[test]
    fn fit_correction_recovers_ratio_affine_and_quadratic_two_stage_maps() {
        let planar = [10.0, 20.0, 30.0, 40.0, 50.0];

        let ref_ratio: Vec<f64> = planar.iter().map(|&val| 0.94 * val).collect();
        let fit_r = fit_correction(
            &planar,
            &ref_ratio,
            None,
            CorrectionModel::Ratio,
            LeastSquaresMethod::Qr,
        )
        .expect("ratio fit");
        assert!((fit_r.coefficients[0] - 0.94).abs() < 1e-12);
        assert!((fit_r.predict(25.0) - 23.5).abs() < 1e-12);
        assert!(fit_r.max_abs_error < 1e-12);

        let ref_affine: Vec<f64> = planar.iter().map(|&val| -0.35 + 0.96 * val).collect();
        let fit_a = fit_correction(
            &planar,
            &ref_affine,
            None,
            CorrectionModel::Affine,
            LeastSquaresMethod::Svd,
        )
        .expect("affine fit");
        assert!((fit_a.coefficients[0] - (-0.35)).abs() < 1e-11);
        assert!((fit_a.coefficients[1] - 0.96).abs() < 1e-11);
        assert!((fit_a.predict(25.0) - (-0.35 + 0.96 * 25.0)).abs() < 1e-11);
        assert!(fit_a.rmse < 1e-11);

        let ref_quad: Vec<f64> = planar
            .iter()
            .map(|&val| 0.5 + 0.98 * val - 0.001 * val * val)
            .collect();
        let fit_q = fit_correction(
            &planar,
            &ref_quad,
            None,
            CorrectionModel::Polynomial { degree: 2 },
            LeastSquaresMethod::Qr,
        )
        .expect("quadratic fit");
        assert!((fit_q.coefficients[0] - 0.5).abs() < 1e-10);
        assert!((fit_q.coefficients[1] - 0.98).abs() < 1e-10);
        assert!((fit_q.coefficients[2] - (-0.001)).abs() < 1e-10);
        assert!((fit_q.predict(35.0) - (0.5 + 0.98 * 35.0 - 0.001 * 35.0 * 35.0)).abs() < 1e-10);
    }

    #[test]
    fn refusals_are_named_for_invalid_inputs() {
        let design = Dense::new(2, 1, vec![1.0, 2.0]).expect("valid shape");
        assert!(matches!(
            solve_linear_least_squares(&design, &[1.0], None, LeastSquaresMethod::Qr, 1e-12),
            Err(LeastSquaresError::ShapeMismatch(_))
        ));
        assert!(matches!(
            solve_linear_least_squares(
                &design,
                &[1.0, f64::NAN],
                None,
                LeastSquaresMethod::Qr,
                1e-12
            ),
            Err(LeastSquaresError::NonFinite(_))
        ));
        assert!(matches!(
            solve_linear_least_squares(
                &design,
                &[1.0, 2.0],
                Some(&[1.0, 0.0]),
                LeastSquaresMethod::Qr,
                1e-12
            ),
            Err(LeastSquaresError::NonPositiveWeight { index: 1, .. })
        ));
        assert!(matches!(
            fit_correction(
                &[1.0],
                &[2.0],
                None,
                CorrectionModel::Affine,
                LeastSquaresMethod::Qr
            ),
            Err(LeastSquaresError::InsufficientSamples {
                samples: 1,
                required: 2
            })
        ));
        let under = Dense::new(1, 2, vec![1.0, 2.0]).expect("valid shape");
        let under_err =
            solve_linear_least_squares(&under, &[3.0], None, LeastSquaresMethod::Qr, 1e-12)
                .expect_err("underdetermined QR must refuse");
        assert!(matches!(
            under_err,
            LeastSquaresError::Underdetermined { rows: 1, cols: 2 }
        ));
        assert!(under_err.to_string().contains("LeastSquaresMethod::Svd"));
    }

    #[test]
    fn noisy_fit_matches_normal_equations_and_reports_condition_number() {
        // Exact closed-form normal-equations check for y = c0 + c1 * x with non-zero residual.
        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [1.1, 2.9, 5.2, 6.8, 9.1];
        let mut data = Vec::with_capacity(10);
        for &x in &xs {
            data.push(1.0);
            data.push(x);
        }
        let design = Dense::new(5, 2, data).expect("valid shape");
        // Analytic normal equations: n=5, sum x=10, sum x^2=30, sum y=25.1, sum x*y=70.1
        // 5 c0 + 10 c1 = 25.1; 10 c0 + 30 c1 = 70.1 => 10 c1 = 19.9 => c1 = 1.99, c0 = 1.04.
        for method in [LeastSquaresMethod::Qr, LeastSquaresMethod::Svd] {
            let res = solve_linear_least_squares(&design, &ys, None, method, default_rcond(5, 2))
                .expect("noisy fit solves");
            assert!((res.coefficients[0] - 1.04).abs() < 1e-12);
            assert!((res.coefficients[1] - 1.99).abs() < 1e-12);
            assert!(res.residual_norm > 0.1 && res.r_squared < 1.0 && res.r_squared > 0.99);
        }
        // Diagonal system with known exact condition number 1e4.
        let diag = Dense::new(2, 2, vec![1.0, 0.0, 0.0, 1e-4]).expect("valid");
        let svd_cond =
            solve_linear_least_squares(&diag, &[1.0, 1e-4], None, LeastSquaresMethod::Svd, 1e-12)
                .expect("svd");
        let qr_cond =
            solve_linear_least_squares(&diag, &[1.0, 1e-4], None, LeastSquaresMethod::Qr, 1e-12)
                .expect("qr");
        assert!((svd_cond.condition_number - 1e4).abs() < 1e-8);
        assert!((qr_cond.condition_number - 1e4).abs() < 1e-8);
    }

    #[test]
    fn ill_conditioned_system_agrees_near_rcond_cutoff() {
        // Columns [1, 0; 0, eps_col] have exact singular values 1 and 1e-5.
        let design = Dense::new(3, 2, vec![1.0, 0.0, 0.0, 1e-5, 0.0, 0.0]).expect("valid");
        let rhs = [2.0, 3e-5, 0.0];
        // Cutoff 1e-6 keeps both singular values (QR and SVD agree).
        let qr_ok = solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Qr, 1e-6)
            .expect("qr keeps rank 2");
        let svd_ok = solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Svd, 1e-6)
            .expect("svd keeps rank 2");
        assert_eq!((qr_ok.rank, svd_ok.rank), (2, 2));
        for (a, b) in qr_ok.coefficients.iter().zip(&svd_ok.coefficients) {
            assert!((a - b).abs() < 1e-9);
        }
        // Cutoff 1e-4 drops the 1e-5 direction: QR refuses RankDeficient, SVD returns rank 1 minimum-norm.
        let qr_refused =
            solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Qr, 1e-4)
                .expect_err("qr refuses below rcond");
        assert!(matches!(
            qr_refused,
            LeastSquaresError::RankDeficient { rank: 1, cols: 2 }
        ));
        let svd_trunc =
            solve_linear_least_squares(&design, &rhs, None, LeastSquaresMethod::Svd, 1e-4)
                .expect("svd truncates");
        assert_eq!(svd_trunc.rank, 1);
        assert!((svd_trunc.coefficients[0] - 2.0).abs() < 1e-12);
        assert!(svd_trunc.coefficients[1].abs() < 1e-12);
    }

    #[test]
    fn fit_correction_with_rcond_controls_rank_cutoff_and_refuses_invalid_rcond() {
        // Nearly collinear affine samples: spread 2e-4 around x = 10 gives sigma_2 / sigma_1 ~ 8e-7.
        let source = [10.0, 10.0 + 1e-4, 10.0 + 2e-4];
        let target = [21.0, 21.0 + 2e-4, 21.0 + 4e-4];
        for method in [LeastSquaresMethod::Qr, LeastSquaresMethod::Svd] {
            let tight = fit_correction_with_rcond(
                &source,
                &target,
                None,
                CorrectionModel::Affine,
                method,
                1e-10,
            )
            .expect("tight rcond keeps rank 2");
            assert_eq!(tight.rank, 2);
            assert!((tight.coefficients[0] - 1.0).abs() < 1e-6);
            assert!((tight.coefficients[1] - 2.0).abs() < 1e-6);
        }

        let qr_loose = fit_correction_with_rcond(
            &source,
            &target,
            None,
            CorrectionModel::Affine,
            LeastSquaresMethod::Qr,
            1e-3,
        )
        .expect_err("loose rcond refuses near-collinear QR fit");
        assert!(matches!(
            qr_loose,
            LeastSquaresError::RankDeficient { rank: 1, cols: 2 }
        ));

        let svd_loose = fit_correction_with_rcond(
            &source,
            &target,
            None,
            CorrectionModel::Affine,
            LeastSquaresMethod::Svd,
            1e-3,
        )
        .expect("loose rcond truncates SVD rank");
        assert_eq!(svd_loose.rank, 1);

        for bad in [-1.0, 1.0, f64::NAN] {
            let err = fit_correction_with_rcond(
                &source,
                &target,
                None,
                CorrectionModel::Affine,
                LeastSquaresMethod::Qr,
                bad,
            )
            .expect_err("invalid rcond refused");
            assert!(matches!(err, LeastSquaresError::InvalidTolerance(_)));
        }

        // rcond = 0.0 lies in [0, 1) and retains all nonzero singular values; CorrectionModel::columns() is single-source.
        assert_eq!(CorrectionModel::Ratio.columns(), 1);
        assert_eq!(CorrectionModel::Affine.columns(), 2);
        assert_eq!(CorrectionModel::Polynomial { degree: 3 }.columns(), 4);
        for method in [LeastSquaresMethod::Qr, LeastSquaresMethod::Svd] {
            let zero_rcond = fit_correction_with_rcond(
                &source,
                &target,
                None,
                CorrectionModel::Affine,
                method,
                0.0,
            )
            .expect("rcond = 0.0 is valid in [0, 1)");
            assert_eq!(zero_rcond.rank, 2);
        }
    }
}
