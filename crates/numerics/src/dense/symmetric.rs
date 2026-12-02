//! Dense symmetric spectral operations: eigendecomposition and pseudoinverse.

/// Moore–Penrose inverse with a relative absolute-eigenvalue cutoff.
///
/// # Errors
/// A non-finite or negative cutoff, or any refusal of [`symmetric_eigen`].
pub fn pseudoinverse(values: &[f64], n: usize, rcond: f64) -> Result<Vec<f64>, String> {
    if !rcond.is_finite() || rcond < 0.0 {
        return Err("symmetric pseudoinverse needs a finite nonnegative relative cutoff".into());
    }
    let (spectrum, vectors) = symmetric_eigen(values, n)?;
    let cutoff = rcond * spectrum.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let mut out = vec![0.0; values.len()];
    for k in 0..n {
        let eigenvalue = spectrum[k];
        if eigenvalue.abs() <= cutoff {
            continue;
        }
        for i in 0..n {
            for j in 0..=i {
                out[i * n + j] += vectors[i * n + k] * vectors[j * n + k] / eigenvalue;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            out[j * n + i] = out[i * n + j];
        }
    }
    Ok(out)
}

/// Ascending eigenvalues and matching eigenvectors (columns in row-major storage).
/// The lower triangle defines the symmetric operator.
///
/// # Errors
/// A non-square or non-finite matrix, a failed eigensolve, or a non-finite spectrum.
pub fn symmetric_eigen(values: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n.checked_mul(n) != Some(values.len()) || values.iter().any(|x| !x.is_finite()) {
        return Err("invalid dense symmetric matrix".into());
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let scale = (0..n)
        .flat_map(|i| &values[i * n..=i * n + i])
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    let scale = if scale == 0.0 { 1.0 } else { scale };
    // The tridiagonal secular solve needs dimensionless entries. On the
    // cantilever pencil, unscaled entries O(1e12) spoiled the Ritz residual
    // despite an accurate Cholesky congruence; max-norm scaling restores it.
    let matrix = faer::Mat::from_fn(n, n, |i, j| {
        if j <= i {
            values[i * n + j] / scale
        } else {
            0.0
        }
    });
    let eigen = matrix
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| format!("symmetric eigensolve: {e:?}"))?;
    let vectors = eigen.U();
    let spectrum = eigen.S().column_vector();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| spectrum[i].total_cmp(&spectrum[j]));
    let spectrum: Vec<_> = order.iter().map(|&k| spectrum[k] * scale).collect();
    if spectrum.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite symmetric spectrum".into());
    }
    let vectors = (0..n)
        .flat_map(|i| order.iter().map(move |&k| vectors[(i, k)]))
        .collect();
    Ok((spectrum, vectors))
}

#[cfg(test)]
mod tests {
    use super::{pseudoinverse, symmetric_eigen};

    #[test]
    fn invalid_spectral_thresholds_are_refused() {
        for cutoff in [f64::NAN, f64::INFINITY, -f64::EPSILON] {
            assert!(pseudoinverse(&[1.0], 1, cutoff).is_err());
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn a_repeated_dense_spectrum_is_invariant_to_operator_units() {
        let n = 144;
        // 2I + vvᵀ, with ||v||² = 1, has n−1 modes at 2 and one at 3.
        for scale in [1e-140, 1e140] {
            let matrix: Vec<_> = (0..n)
                .flat_map(|i| {
                    (0..n).map(move |j| scale * (2.0 * f64::from(i == j) + 1.0 / n as f64))
                })
                .collect();
            let (values, vectors) = symmetric_eigen(&matrix, n).unwrap();
            for j in 0..n {
                let lambda = values[j] / scale;
                let expected = if j == n - 1 { 3.0 } else { 2.0 };
                assert!((lambda - expected).abs() < 2e-13);
                let mean = (0..n).map(|i| vectors[i * n + j]).sum::<f64>() / n as f64;
                assert!((0..n).all(|i| ((2.0 - lambda) * vectors[i * n + j] + mean).abs() < 2e-13));
            }
        }
    }

    #[test]
    fn known_spectra_and_pseudoinverses() {
        let (values, _) = symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2).unwrap();
        assert!((values[0] - 1.0).abs() < 1e-15 && (values[1] - 3.0).abs() < 1e-15);
        // Rank-deficient: pinv(diag(2, 0)) = diag(1/2, 0).
        let p = pseudoinverse(&[2.0, 0.0, 0.0, 0.0], 2, 1e-12).unwrap();
        assert_eq!(p, [0.5, 0.0, 0.0, 0.0]);
        // Invertible: pinv equals the inverse, [[2,1],[1,2]]^-1 = [[2,-1],[-1,2]]/3.
        let p = pseudoinverse(&[2.0, 1.0, 1.0, 2.0], 2, 1e-12).unwrap();
        for (g, e) in p.iter().zip([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0]) {
            assert!((g - e).abs() < 1e-15, "{p:?}");
        }
    }
}
