//! Rectangular minimum-norm solve for a batch of right-hand sides on one real operator.

use crate::sparse::{Coo, Csr};

/// `NumPy`'s default relative rank cutoff: machine epsilon times the larger dimension.
#[allow(clippy::cast_precision_loss)] // a matrix dimension is far below 2^52
fn default_cutoff(rows: usize, cols: usize) -> f64 {
    f64::EPSILON * rows.max(cols) as f64
}

fn monomial([x, y]: [f64; 2], (a, b): (i32, i32)) -> f64 {
    x.powi(a) * y.powi(b)
}

fn bivariate_operator(points: &[[f64; 2]], powers: &[(i32, i32)]) -> Vec<f64> {
    points
        .iter()
        .flat_map(|&point| powers.iter().map(move |&p| monomial(point, p)))
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct LeastSquaresDiagnostics {
    pub rank: usize,
    pub condition: f64,
}

/// Fit multiple bivariate responses and report the rank and condition from that same SVD.
///
/// # Errors
/// Mismatched shapes, non-finite input or a failed factorization.
pub fn fit_bivariate_channels<const N: usize>(
    points: &[[f64; 2]],
    values: &[[f64; N]],
    powers: &[(i32, i32)],
) -> Result<(Vec<[f64; N]>, LeastSquaresDiagnostics), String> {
    let (rows, cols) = (points.len(), powers.len());
    minimum_norm_diagnosed(
        rows,
        cols,
        &bivariate_operator(points, powers),
        values,
        default_cutoff(rows, cols),
    )
}

/// Fit the authored bivariate power basis at a set of observations.
///
/// # Errors
/// Fewer observations than terms, mismatched lengths, or a failed solve.
pub fn fit_bivariate(
    points: &[[f64; 2]],
    values: &[f64],
    powers: &[(i32, i32)],
) -> Result<Vec<f64>, String> {
    if points.len() != values.len() || points.len() < powers.len() {
        return Err(format!(
            "need >= {} rows for the monomial terms and matching observations",
            powers.len()
        ));
    }
    let design = bivariate_operator(points, powers);
    let rhs: Vec<_> = values.iter().map(|&v| [v]).collect();
    minimum_norm(points.len(), powers.len(), &design, &rhs)
        .map(|coeff| coeff.into_iter().map(|[c]| c).collect())
}

/// Evaluate the same power basis at arbitrary bivariate points.
///
/// # Errors
/// A coefficient count that differs from the power rows.
pub fn evaluate_bivariate(
    points: impl IntoIterator<Item = [f64; 2]>,
    coefficients: &[f64],
    powers: &[(i32, i32)],
) -> Result<Vec<f64>, &'static str> {
    if coefficients.len() != powers.len() {
        return Err("bivariate evaluation needs matching coefficient and power rows");
    }
    Ok(points
        .into_iter()
        .map(|point| {
            coefficients
                .iter()
                .zip(powers)
                .map(|(&c, &p)| c * monomial(point, p))
                .sum()
        })
        .collect())
}

/// Solve a sparse full-column-rank least-squares problem without normal equations.
///
/// # Errors
/// An oversized or non-finite system, or a refused direct solve.
pub fn sparse_full_rank(operator: &Csr, rhs: &[f64]) -> Result<Vec<f64>, String> {
    let (rows, cols) = operator.shape();
    let size = rows
        .checked_add(cols)
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or("least-squares system is too large")?;
    if rhs.len() != rows || rhs.iter().chain(operator.values()).any(|x| !x.is_finite()) {
        return Err("invalid sparse least-squares operator or load".into());
    }
    if cols == 0 {
        return Ok(Vec::new());
    }
    // Stationarity: residual + P x = rhs, P^T residual = 0.
    let mut augmented = Coo::new(size, size);
    for i in 0..rows {
        let row = u32::try_from(i).map_err(|_| "least-squares system is too large")?;
        augmented
            .push(row, row, 1.0)
            .map_err(|err| err.to_string())?;
        for k in operator.indptr()[i] as usize..operator.indptr()[i + 1] as usize {
            let col = u32::try_from(rows).map_err(|_| "least-squares system is too large")?
                + operator.indices()[k];
            let weight = operator.values()[k];
            augmented
                .push(row, col, weight)
                .map_err(|err| err.to_string())?;
            augmented
                .push(col, row, weight)
                .map_err(|err| err.to_string())?;
        }
    }
    let mut target = rhs.to_vec();
    target.resize(size, 0.0);
    let scale = rhs.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(vec![0.0; cols]);
    }
    for v in &mut target[..rows] {
        *v /= scale;
    }
    let mut result = crate::linear::solve_linear_system(
        &augmented.to_csr().map_err(|err| err.to_string())?,
        &target,
        Some("direct"),
        None,
        None,
    )
    .map_err(|err| err.to_string())?
    .split_off(rows);
    for v in &mut result {
        *v *= scale;
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err("sparse least-squares result is not finite".into());
    }
    Ok(result)
}

/// Solve one real row-major operator against fixed-width real RHS channels.
///
/// Rank is relative to the largest singular value, with the default `NumPy`
/// cutoff of machine epsilon times the larger matrix dimension.
///
/// # Errors
/// Mismatched shapes, non-finite input or a failed factorization.
pub fn minimum_norm<const N: usize>(
    rows: usize,
    cols: usize,
    operator: &[f64],
    rhs: &[[f64; N]],
) -> Result<Vec<[f64; N]>, String> {
    minimum_norm_at_cutoff(rows, cols, operator, rhs, default_cutoff(rows, cols))
        .map(|(solution, _)| solution)
}

/// Minimum-norm solution and detected rank at an explicit relative singular-value cutoff.
///
/// # Errors
/// Mismatched shapes, a negative or non-finite cutoff, non-finite input or a failed factorization.
pub fn minimum_norm_at_cutoff<const N: usize>(
    rows: usize,
    cols: usize,
    operator: &[f64],
    rhs: &[[f64; N]],
    relative_cutoff: f64,
) -> Result<(Vec<[f64; N]>, usize), String> {
    minimum_norm_diagnosed(rows, cols, operator, rhs, relative_cutoff)
        .map(|(solution, diagnostics)| (solution, diagnostics.rank))
}

fn minimum_norm_diagnosed<const N: usize>(
    rows: usize,
    cols: usize,
    operator: &[f64],
    rhs: &[[f64; N]],
    relative_cutoff: f64,
) -> Result<(Vec<[f64; N]>, LeastSquaresDiagnostics), String> {
    if rows.checked_mul(cols) != Some(operator.len())
        || rhs.len() != rows
        || !relative_cutoff.is_finite()
        || relative_cutoff < 0.0
        || operator
            .iter()
            .chain(rhs.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err("invalid real operator or least-squares load".into());
    }
    let mut result = vec![[0.0; N]; cols];
    let diagnostics = accumulate_svd(
        rows,
        cols,
        operator,
        N,
        relative_cutoff,
        |i, j| rhs[i][j],
        |i, j, value| result[i][j] += value,
    )?;
    if result.iter().flatten().any(|x| !x.is_finite()) {
        return Err("least-squares result is not finite".into());
    }
    Ok((result, diagnostics))
}

/// All observation-major right-hand sides through a single real SVD.
///
/// # Errors
/// Mismatched shapes, non-finite input or a failed factorization.
pub fn minimum_norm_observations(
    rows: usize,
    cols: usize,
    operator: &[f64],
    observations: usize,
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    if rows.checked_mul(cols) != Some(operator.len())
        || rows.checked_mul(observations) != Some(rhs.len())
        || operator.iter().chain(rhs).any(|x| !x.is_finite())
    {
        return Err("invalid real operator or least-squares load".into());
    }
    let size = cols
        .checked_mul(observations)
        .ok_or("least-squares observation size overflows")?;
    let mut result = vec![0.0; size];
    accumulate_svd(
        rows,
        cols,
        operator,
        observations,
        default_cutoff(rows, cols),
        |i, j| rhs[j * rows + i],
        |i, j, value| result[j * cols + i] += value,
    )?;
    if result.iter().any(|x| !x.is_finite()) {
        return Err("least-squares result is not finite".into());
    }
    Ok(result)
}

fn accumulate_svd(
    rows: usize,
    cols: usize,
    operator: &[f64],
    channels: usize,
    relative_cutoff: f64,
    load: impl Fn(usize, usize) -> f64,
    mut accumulate: impl FnMut(usize, usize, f64),
) -> Result<LeastSquaresDiagnostics, String> {
    if rows == 0 || cols == 0 {
        return Ok(LeastSquaresDiagnostics {
            rank: 0,
            condition: f64::INFINITY,
        });
    }
    let largest = operator.iter().map(|x| x.abs()).fold(0.0, f64::max);
    // A common power-of-two rescaling preserves both sides and the relative
    // rank threshold, without letting the factorization flush a tiny column.
    let scale = if largest.is_subnormal() {
        1.0 / f64::MIN_POSITIVE
    } else {
        1.0
    };
    let matrix = faer::Mat::from_fn(rows, cols, |i, j| scale * operator[i * cols + j]);
    let svd = matrix
        .thin_svd()
        .map_err(|err| format!("least-squares factorization: {err:?}"))?;
    let sigma = svd.S().column_vector();
    let u = svd.U();
    let v = svd.V();
    let rank_bound = rows.min(cols);
    let sigma_max = (0..rank_bound).map(|k| sigma[k]).fold(0.0, f64::max);
    let sigma_min = (0..rank_bound)
        .map(|k| sigma[k])
        .fold(f64::INFINITY, f64::min);
    let cutoff = relative_cutoff * sigma_max;
    let mut rank = 0;
    let mut projection = vec![0.0; channels];
    for k in 0..rank_bound {
        if sigma[k] <= cutoff {
            continue;
        }
        rank += 1;
        projection.fill(0.0);
        for i in 0..rows {
            for (j, p) in projection.iter_mut().enumerate() {
                *p += u[(i, k)] * (scale * load(i, j));
            }
        }
        for i in 0..cols {
            let factor = v[(i, k)] / sigma[k];
            for (j, p) in projection.iter().enumerate() {
                accumulate(i, j, factor * p);
            }
        }
    }
    Ok(LeastSquaresDiagnostics {
        rank,
        condition: sigma_max / sigma_min,
    })
}
