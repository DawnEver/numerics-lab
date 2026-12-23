//! Singular values of dense complex matrices, without forming a Gram matrix.

use faer::{c64, Mat};

/// Singular values in descending order, from row-major `[real, imaginary]` entries.
///
/// # Errors
/// An entry count other than `rows * cols`, a non-finite entry, or a refused or overflowing decomposition.
pub fn complex_singular_values(
    matrix: &[[f64; 2]],
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>, String> {
    if rows.checked_mul(cols) != Some(matrix.len()) {
        return Err("complex SVD has incompatible matrix dimensions".into());
    }
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err("complex SVD requires finite entries".into());
    }
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    if rows == 1 || cols == 1 {
        // The only singular value is the Euclidean norm, including SISO.
        let norm = matrix
            .iter()
            .flatten()
            .fold(0.0_f64, |norm, &value| norm.hypot(value));
        return if norm.is_finite() {
            Ok(vec![norm])
        } else {
            Err("complex singular values exceed finite arithmetic".into())
        };
    }
    let matrix = Mat::from_fn(rows, cols, |i, j| {
        let [re, im] = matrix[i * cols + j];
        c64::new(re, im)
    });
    let values = matrix
        .singular_values()
        .map_err(|error| format!("complex SVD: {error:?}"))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err("complex singular values exceed finite arithmetic".into());
    }
    Ok(values)
}
