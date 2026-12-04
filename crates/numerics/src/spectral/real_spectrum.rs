//! Eigenvalues of a dense real, not necessarily symmetric, operator.

/// Compute the spectrum as `[real, imaginary]` pairs without eigenvectors.
pub fn eigenvalues(values: &[f64], n: usize) -> Result<Vec<[f64; 2]>, String> {
    if n.checked_mul(n) != Some(values.len()) || values.iter().any(|v| !v.is_finite()) {
        return Err("a real eigensolve requires a finite square matrix".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let matrix = faer::Mat::from_fn(n, n, |row, col| values[row * n + col]);
    let roots = matrix
        .eigenvalues()
        .map_err(|error| format!("real eigensolve: {error:?}"))?;
    if roots
        .iter()
        .any(|root| !root.re.is_finite() || !root.im.is_finite())
    {
        return Err("real eigensolve returned a non-finite eigenvalue".into());
    }
    Ok(roots.into_iter().map(|root| [root.re, root.im]).collect())
}

/// Largest eigenvalue magnitude; an empty operator has radius zero.
pub fn spectral_radius(values: &[f64], n: usize) -> Result<f64, String> {
    let radius = eigenvalues(values, n)?
        .into_iter()
        .map(|[re, im]| re.hypot(im))
        .fold(0.0, f64::max);
    if radius.is_finite() {
        Ok(radius)
    } else {
        Err("real spectrum exceeds finite magnitude".into())
    }
}

/// Monic polynomial of a real spectrum in descending powers. The roots must
/// have been produced in conjugate pairs (e.g. by `eigenvalues` or a map that
/// preserves conjugacy). Apply one real quadratic per pair.
pub fn monic_polynomial(roots: &[[f64; 2]]) -> Result<Vec<f64>, String> {
    let mut coefficients = Vec::with_capacity(roots.len() + 1);
    coefficients.push(1.0);
    for &[real, imaginary] in roots {
        if imaginary == 0.0 {
            coefficients.push(0.0);
            for i in (1..coefficients.len()).rev() {
                coefficients[i] -= real * coefficients[i - 1];
            }
        } else if imaginary > 0.0 {
            let linear = -2.0 * real;
            let constant = real * real + imaginary * imaginary;
            coefficients.extend([0.0, 0.0]);
            for i in (2..coefficients.len()).rev() {
                coefficients[i] += linear * coefficients[i - 1] + constant * coefficients[i - 2];
            }
            coefficients[1] += linear;
        }
    }
    if coefficients.len() != roots.len() + 1 || coefficients.iter().any(|value| !value.is_finite())
    {
        return Err("real polynomial has invalid coefficients or unpaired roots".into());
    }
    Ok(coefficients)
}

/// Expand authored roots to a real polynomial, accepting only an imaginary
/// coefficient defect within the declared absolute representation bound.
pub fn authored_real_polynomial(
    roots: &[[f64; 2]],
    imaginary_bound: f64,
) -> Result<Vec<f64>, String> {
    if !imaginary_bound.is_finite()
        || imaginary_bound < 0.0
        || roots.iter().flatten().any(|value| !value.is_finite())
    {
        return Err("polynomial roots and their realness bound must be finite".into());
    }
    let mut pairing = std::collections::BTreeMap::new();
    for &[real, imaginary] in roots {
        if imaginary != 0.0 {
            let key = (
                (if real == 0.0 { 0.0 } else { real }).to_bits(),
                imaginary.abs().to_bits(),
            );
            *pairing.entry(key).or_insert(0i64) += if imaginary > 0.0 { 1 } else { -1 };
        }
    }
    if pairing.values().all(|&count| count == 0) {
        return monic_polynomial(roots);
    }
    // An authored approximation can still meet the coefficient contract.
    // Expand its actual values before projecting; do not average paired roots.
    let mut coefficients = vec![faer::c64::new(1.0, 0.0)];
    for &[real, imaginary] in roots {
        let root = faer::c64::new(real, imaginary);
        coefficients.push(faer::c64::new(0.0, 0.0));
        for k in (1..coefficients.len()).rev() {
            let next = coefficients[k] - coefficients[k - 1] * root;
            coefficients[k] = next;
        }
    }
    if coefficients
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err("polynomial root expansion is non-finite".into());
    }
    if coefficients
        .iter()
        .any(|value| value.im.abs() > imaginary_bound)
    {
        return Err(
            "complex roots must come in conjugate pairs for a real-coefficient transfer function"
                .into(),
        );
    }
    Ok(coefficients.into_iter().map(|value| value.re).collect())
}

#[cfg(test)]
mod tests {
    use super::{authored_real_polynomial, eigenvalues};

    #[test]
    fn authored_realness_uses_polynomial_coefficients_not_root_distance() {
        let good = [[-2.0, 3.0], [-2.0, -3.0], [1.0, 0.0]];
        // (s² + 4s + 13)(s - 1), regardless of order of the supplied roots.
        assert_eq!(
            authored_real_polynomial(&good, 0.0).unwrap(),
            [1.0, 3.0, 9.0, -13.0]
        );
        let near = [[-1.0, 1.0], [-1.0, -(1.0 + 4e-13)]];
        assert!(authored_real_polynomial(&near, 1e-12).is_ok());
        assert!(authored_real_polynomial(&near, 1e-13).is_err());
    }

    #[test]
    fn conjugate_modes_are_invariant_under_state_unit_scaling() {
        let scale = 2.0_f64.powi(40);
        let mut roots = eigenvalues(&[-2.0, -3.0 * scale, 3.0 / scale, -2.0], 2).unwrap();
        roots.sort_by(|a, b| a[1].total_cmp(&b[1]));
        for (actual, expected) in roots.iter().zip([[-2.0, -3.0], [-2.0, 3.0]]) {
            for (&x, y) in actual.iter().zip(expected) {
                assert!((x - y).abs() <= 8.0 * f64::EPSILON, "{roots:?}");
            }
        }
    }
}
