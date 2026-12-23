//! Equilibrated square corrections for assembled residual tangents.

/// Solve `A x = b` using the optionally declared positive coordinate
/// scales and each row's own maximum absolute scaled coefficient.
/// The returned correction is in the original coordinates.
///
/// # Errors
/// A non-square or non-finite input, non-positive scales, an overflowing row, or a singular tangent.
pub fn solve(a: &[f64], b: &[f64], columns: Option<&[f64]>) -> Result<Vec<f64>, String> {
    let n = b.len();
    if n.checked_mul(n) != Some(a.len()) || columns.is_some_and(|scale| scale.len() != n) {
        return Err(
            "equilibrated solve needs square rows and matching right-hand side and scales".into(),
        );
    }
    if a.iter().chain(b).any(|value| !value.is_finite())
        || columns.is_some_and(|scale| {
            scale
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        })
    {
        return Err(
            "equilibrated solve needs finite rows and positive finite coordinate scales".into(),
        );
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let scale_at = |j| columns.map_or(1.0, |scale| scale[j]);
    let mut tangent = Vec::with_capacity(a.len());
    let mut rhs = Vec::with_capacity(n);
    for (row, &source) in a.chunks_exact(n).zip(b) {
        let start = tangent.len();
        let mut scale = f64::MIN_POSITIVE;
        for (j, &value) in row.iter().enumerate() {
            let scaled = value * scale_at(j);
            if !scaled.is_finite() {
                return Err("equilibrated row overflows its coordinate scale".into());
            }
            tangent.push(scaled);
            scale = scale.max(scaled.abs());
        }
        for value in &mut tangent[start..] {
            *value /= scale;
        }
        let normalized = source / scale;
        if !normalized.is_finite() {
            return Err("equilibrated right-hand side is not finite".into());
        }
        rhs.push(normalized);
    }
    let mut solution =
        crate::dense::lapack::solve(&tangent, n, &rhs).ok_or("equilibrated tangent is singular")?;
    for (j, value) in solution.iter_mut().enumerate() {
        *value *= scale_at(j);
        if !value.is_finite() {
            return Err("equilibrated correction is not finite".into());
        }
    }
    Ok(solution)
}

#[cfg(test)]
mod tests {
    use super::solve;

    #[test]
    fn widely_separated_row_units_recover_the_same_physical_correction() {
        let a = [1e-100, 2e-100, 3e100, 5e100];
        let scaling = [1e-50, 1e-50];
        for columns in [None, Some(scaling.as_slice())] {
            let x = solve(&a, &[0.0, 1e100], columns).unwrap();
            assert!((x[0] - 2.0).abs() < 5e-15, "{x:?}");
            assert!((x[1] + 1.0).abs() < 5e-15, "{x:?}");
        }
    }

    #[test]
    fn a_zero_load_does_not_make_a_free_coordinate_a_solution() {
        assert!(solve(&[1.0, 2.0, 2.0, 4.0], &[0.0, 0.0], None)
            .unwrap_err()
            .contains("singular"));
        assert!(solve(&[1.0], &[1.0], Some(&[0.0])).is_err());
    }

    #[test]
    fn equilibration_preserves_the_solution_under_extreme_row_and_column_units() {
        // A x = b with x = [1, -2, 3]; rows rescaled by 1e150 / 1e-150 keep the same x.
        let a = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let x = [1.0, -2.0, 3.0];
        let b: Vec<f64> = a
            .chunks(3)
            .map(|r| r.iter().zip(&x).map(|(a, x)| a * x).sum())
            .collect();
        let columns = [1e-3, 1.0, 1e3];
        for (rows, cols) in [
            ([1.0, 1.0, 1.0], None),
            ([1e150, 1e-150, 1.0], Some(columns.as_slice())),
        ] {
            let scaled: Vec<f64> = a
                .chunks(3)
                .zip(rows)
                .flat_map(|(r, s)| r.iter().map(move |v| v * s))
                .collect();
            let rhs: Vec<f64> = b.iter().zip(rows).map(|(b, s)| b * s).collect();
            let got = solve(&scaled, &rhs, cols).unwrap();
            for (g, e) in got.iter().zip(x) {
                assert!((g - e).abs() < 1e-14, "{got:?}");
            }
        }
    }
}
