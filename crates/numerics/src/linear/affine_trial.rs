//! Euclidean trial projection onto declared affine solver rows.

#[derive(Debug, PartialEq, Eq)]
pub enum ProjectionError {
    Shape,
    Dependent,
    Nonfinite,
}

const SHAPE: &str = "sparse arithmetic operands require aligned actual row and column shapes";
const FINITE: &str =
    "sparse row arithmetic requires finite representable operands and operation counts";

/// Fixed row arithmetic for an actual assembled operator. Raw entries own the
/// operation count and underflow guards; coalesced entries own |A| and Ax.
pub struct PreparedRows {
    rows: usize,
    columns: usize,
    raw: Vec<(usize, usize, f64)>,
    coalesced: Vec<(usize, usize, f64)>,
    gamma: Vec<f64>,
}

impl PreparedRows {
    /// Keep both sparse views in their issued order (no sorting or new sums).
    pub fn new(
        [rows, columns]: [usize; 2],
        raw: Vec<(usize, usize, f64)>,
        coalesced: Vec<(usize, usize, f64)>,
    ) -> Result<Self, &'static str> {
        let mut gamma = vec![0.0; rows];
        for &(r, c, _) in raw.iter().chain(&coalesced) {
            if r >= rows || c >= columns {
                return Err(SHAPE);
            }
        }
        for &(r, _, _) in &raw {
            gamma[r] += 1.0;
        }
        for g in &mut gamma {
            let operations = (2.0_f64 * *g - 1.0).max(0.0) + 1.0;
            let unit = operations * (f64::EPSILON / 2.0);
            if unit >= 0.5 {
                return Err(FINITE);
            }
            *g = unit / (1.0 - unit);
        }
        Ok(Self {
            rows,
            columns,
            raw,
            coalesced,
            gamma,
        })
    }

    fn magnitude(&self, state: &[f64]) -> Vec<f64> {
        let mut magnitude = vec![0.0; self.rows];
        for &(r, c, coefficient) in &self.coalesced {
            magnitude[r] += coefficient.abs() * state[c].abs();
        }
        magnitude
    }

    pub fn roundoff(
        &self,
        state: &[f64],
        offset: &[f64],
    ) -> Result<(Vec<f64>, Vec<bool>), &'static str> {
        if state.len() != self.columns || offset.len() != self.rows {
            return Err(SHAPE);
        }
        let mut known = vec![true; self.rows];
        for &(r, c, coefficient) in &self.raw {
            let product = coefficient * state[c];
            if !product.is_finite()
                || (coefficient != 0.0 && state[c] != 0.0 && product == 0.0)
                || (product != 0.0 && product.abs() < f64::MIN_POSITIVE)
            {
                known[r] = false;
            }
        }
        let mut values = self.magnitude(state);
        for (((value, flag), &delta), &g) in values
            .iter_mut()
            .zip(&mut known)
            .zip(offset)
            .zip(&self.gamma)
        {
            let magnitude = delta.abs() + *value;
            if !magnitude.is_finite() {
                return Err(FINITE);
            }
            *value = g * magnitude / (1.0 - g);
            *flag &= magnitude == 0.0 || *value >= f64::MIN_POSITIVE;
            if !*flag {
                *value = 0.0;
            }
        }
        Ok((values, known))
    }

    pub fn admits(&self, state: &[f64], offset: &[f64]) -> Result<bool, &'static str> {
        let (bound, known) = self.roundoff(state, offset)?;
        let mut residual = vec![0.0; self.rows];
        for &(r, c, coefficient) in &self.coalesced {
            residual[r] += coefficient * state[c];
        }
        Ok(residual
            .iter()
            .zip(offset)
            .zip(bound)
            .zip(known)
            .all(|(((&row, &delta), limit), flag)| flag && (row + delta).abs() <= limit))
    }

    pub fn resolution(&self, state: &[f64]) -> Result<Vec<f64>, &'static str> {
        if state.len() != self.columns {
            return Err(SHAPE);
        }
        let mut resolution: Vec<_> = state.iter().map(|x| x.abs()).collect();
        let magnitude = self.magnitude(state);
        for &(r, c, coefficient) in &self.coalesced {
            if coefficient != 0.0 {
                let candidate = magnitude[r] / coefficient.abs();
                if resolution[c] < candidate || candidate.is_nan() {
                    resolution[c] = candidate;
                }
            }
        }
        Ok(resolution)
    }
}

/// Cache the row-major Gram matrix for projection.
pub fn gram(constraints: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut gram = vec![0.0; rows * rows];
    for i in 0..rows {
        for j in 0..=i {
            let value = constraints[i * columns..(i + 1) * columns]
                .iter()
                .zip(&constraints[j * columns..(j + 1) * columns])
                .map(|(a, b)| a * b)
                .sum();
            gram[i * rows + j] = value;
            gram[j * rows + i] = value;
        }
    }
    gram
}

/// Find the nearest trial to `state` satisfying `constraints * trial = target`.
/// The cached row-major Gram block is `constraints * constraints.T`.
/// This operation does not project the physical stored state.
///
/// # Errors
/// Refuses misaligned operands, dependent active rows or a non-finite result.
pub fn project(
    constraints: &[f64],
    gram: &[f64],
    state: &[f64],
    target: &[f64],
) -> Result<Vec<f64>, ProjectionError> {
    let n = state.len();
    let k = target.len();
    if k.checked_mul(n) != Some(constraints.len())
        || k.checked_mul(k) != Some(gram.len())
        || (k > 0 && n == 0)
    {
        return Err(ProjectionError::Shape);
    }
    let defect: Vec<_> = target
        .iter()
        .enumerate()
        .map(|(i, rhs)| {
            rhs - constraints[i * n..(i + 1) * n]
                .iter()
                .zip(state)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        })
        .collect();
    let mut out = state.to_vec();
    if defect.iter().any(|&d| d != 0.0) {
        let multiplier =
            crate::dense::lapack::solve(gram, k, &defect).ok_or(ProjectionError::Dependent)?;
        for (j, result) in out.iter_mut().enumerate() {
            *result += (0..k)
                .map(|i| constraints[i * n + j] * multiplier[i])
                .sum::<f64>();
        }
    }
    if out.iter().any(|x| !x.is_finite()) {
        return Err(ProjectionError::Nonfinite);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_entries_do_not_hide_an_unrepresentable_issued_product() {
        let raw = vec![(0, 0, 1e-200), (0, 0, -1e-200), (1, 1, 2.0)];
        let merged = vec![(0, 0, 0.0), (1, 1, 2.0)];
        let rows = PreparedRows::new([2, 2], raw, merged).unwrap();
        let (bound, known) = rows.roundoff(&[1e-200, 4.0], &[0.0, -8.0]).unwrap();
        assert_eq!(known, [false, true]);
        assert_eq!(bound[0], 0.0);
        assert!(!rows.admits(&[1e-200, 4.0], &[0.0, -8.0]).unwrap());
        assert!(rows.admits(&[1.0, 4.0], &[0.0, -8.0]).unwrap());
        assert!(rows.roundoff(&[1.0, f64::MAX], &[0.0, 0.0]).is_err());
    }

    #[test]
    fn nearest_affine_trial_retains_the_row_nullspace() {
        // x + y = 4 and y + z = 5. The unconstrained tangent (1,-1,1)
        // retains its incoming coordinate exactly for this integer witness.
        let trial = [0., 0., 1., 77.];
        let c = [1., 1., 0., 0., 0., 1., 1., 0.];
        let result = project(&c, &[2., 1., 1., 2.], &trial, &[4., 5.]).unwrap();
        assert!((result[0] + result[1] - 4.).abs() < 1e-14);
        assert!((result[1] + result[2] - 5.).abs() < 1e-14);
        assert!((result[0] - result[1] + result[2] - 1.).abs() < 1e-14);
        assert_eq!(result[3], 77.);
        assert_eq!(
            project(&[1., 1.], &[1., 1., 1., 1.], &[0.], &[1., 2.]),
            Err(ProjectionError::Dependent)
        );
    }

    #[test]
    fn the_cached_gram_block_is_the_row_inner_products() {
        assert_eq!(gram(&[1., 1., 0., 0., 1., 1.], 2, 3), [2., 1., 1., 2.]);
    }
}
