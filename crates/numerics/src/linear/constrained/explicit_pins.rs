//! Symmetric elimination for explicitly declared fixed DOFs.

use crate::sparse::{Coo, Csr};

/// Apply only the issued pins. Without a load, project a homogeneous rate
/// or tangent correction (pinned rows and columns zero, not identity).
///
/// # Errors
/// A non-square matrix, mismatched lengths, a pin outside the system, or non-finite or conflicting prescribed values.
#[allow(clippy::cast_possible_truncation)] // a row of a CSR matrix, whose indices are u32
pub fn eliminate(
    matrix: &Csr,
    pins: &[usize],
    state: Option<(&[f64], &[f64])>,
) -> Result<(Csr, Option<Vec<f64>>), String> {
    let (n, cols) = matrix.shape();
    if n != cols
        || state.is_some_and(|(rhs, prescribed)| rhs.len() != n || prescribed.len() != pins.len())
    {
        return Err(
            "explicit pins need square matching arrays and one prescribed value per pin".into(),
        );
    }
    let mut fixed = vec![None; n];
    for (index, &pin) in pins.iter().enumerate() {
        let slot = fixed
            .get_mut(pin)
            .ok_or("explicit pin is outside the system")?;
        let val = state.map_or(0.0, |(_, values)| values[index]);
        if !val.is_finite() || slot.is_some_and(|old| old != val) {
            return Err("explicit pins need finite, consistent prescribed values".into());
        }
        *slot = Some(val);
    }
    let mut out = Coo::with_capacity(n, n, matrix.nnz() + pins.len());
    let mut rhs = state.map(|(rhs, _)| rhs.to_vec());
    for (row, bounds) in matrix.indptr().windows(2).enumerate() {
        if let Some(value) = fixed[row] {
            if let Some(rhs) = &mut rhs {
                out.push_unchecked(row as u32, row as u32, 1.0);
                rhs[row] = value;
            }
            continue;
        }
        let mut lift = 0.0;
        for i in bounds[0] as usize..bounds[1] as usize {
            let col = matrix.indices()[i];
            let value = matrix.values()[i];
            if let Some(prescribed) = fixed[col as usize] {
                lift += value * prescribed;
            } else {
                out.push_unchecked(row as u32, col, value);
            }
        }
        if let Some(rhs) = &mut rhs {
            rhs[row] -= lift;
        }
    }
    Ok((out.to_csr().map_err(|e| e.to_string())?, rhs))
}
