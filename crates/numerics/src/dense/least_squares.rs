//! Dense linear least squares and low-order surrogate correction fits.
//!
//! Solves weighted or unweighted linear least-squares problems
//! `min_x ||W^(1/2) (A x - b)||_2` via two selectable factorizations:
//!
//! * [`LeastSquaresMethod::Qr`]: Householder QR factorization for full-rank systems; refuses rank-deficient
//!   design matrices explicitly.
//! * [`LeastSquaresMethod::Svd`]: thin singular value decomposition with relative cutoff `rcond`, returning the
//!   minimum-norm solution and numerical rank even for rank-deficient or near-collinear design matrices.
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
    /// Householder QR factorization; fast and accurate for full-rank systems, refuses rank deficiency.
    #[default]
    Qr,
    /// Thin singular value decomposition with relative singular-value cutoff `rcond`; handles rank deficiency.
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
    /// Polynomial degree is invalid or unsupported for the given sample count.
    InvalidDegree(String),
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
            Self::EmptySystem => {
                f.write_str("linear least squares requires a non-empty design matrix")
            }
            Self::ShapeMismatch(msg) => write!(f, "least-squares shape mismatch: {msg}"),
            Self::NonFinite(msg) => write!(f, "least-squares non-finite input: {msg}"),
            Self::NonPositiveWeight { index, weight } => {
                write!(
                    f,
                    "least-squares weight[{index}] = {weight} must be finite and positive"
                )
            }
            Self::InvalidTolerance(rcond) => {
                write!(
                    f,
                    "least-squares rcond = {rcond} must be finite and in [0, 1)"
                )
            }
            Self::InvalidDegree(msg) => write!(f, "correction fit invalid degree: {msg}"),
            Self::RankDeficient { rank, cols } => {
                write!(
                    f,
                    "least-squares design matrix is rank-deficient (rank {rank} < {cols} columns)"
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
    /// Coefficient of determination `R^2`, pooled over the right-hand sides, each centred on its own mean (weighted
    /// when `weights` is supplied; `1.0` for constant exact fits).
    pub r_squared: f64,
    /// Numerical rank of the weighted design matrix.
    pub rank: usize,
    /// Estimated 2-norm condition number (`sigma_max / sigma_min` on the retained rank; `inf` if rank is 0).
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

/// Default relative singular-value cutoff for rank determination (`max(m, n) * eps`).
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
        return Err(LeastSquaresError::RankDeficient { rank: rows, cols });
    }
    let qr = mat_a.qr();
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
    if rhs.is_empty() || rhs.len() % design.rows != 0 {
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
        let y_mean_w =
            (0..rows).map(|row| sqrt_w[row] * sqrt_w[row] * rhs[row * k + rhs_col]).sum::<f64>() / w_sum;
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

/// Fit a scalar correction model mapping low-fidelity `source` samples onto high-fidelity `target` samples.
///
/// # Errors
/// Returns [`LeastSquaresError`] for mismatched lengths, insufficient samples for the selected model,
/// non-finite inputs, invalid polynomial degree, or a rank-deficient design matrix.
pub fn fit_correction(
    source: &[f64],
    target: &[f64],
    weights: Option<&[f64]>,
    model: CorrectionModel,
    method: LeastSquaresMethod,
) -> Result<CorrectionFit, LeastSquaresError> {
    if source.len() != target.len() {
        return Err(LeastSquaresError::ShapeMismatch(format!(
            "source length {} disagrees with target length {}",
            source.len(),
            target.len()
        )));
    }
    let rows = source.len();
    let cols = match model {
        CorrectionModel::Ratio => 1,
        CorrectionModel::Affine => 2,
        CorrectionModel::Polynomial { degree } => {
            if degree == 0 {
                return Err(LeastSquaresError::InvalidDegree(
                    "polynomial correction degree must be >= 1".to_owned(),
                ));
            }
            degree + 1
        }
    };
    if rows < cols {
        return Err(LeastSquaresError::InvalidDegree(format!(
            "correction model requires at least {cols} samples, got {rows}"
        )));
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
    let solved =
        solve_linear_least_squares(&design, target, weights, method, default_rcond(rows, cols))?;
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
            Err(LeastSquaresError::InvalidDegree(_))
        ));
    }
}
