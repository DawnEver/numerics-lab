//! Arithmetic-floor acceptance of a sparse residual, independent of physics.

use crate::sparse::{Csr, SparseError};

// Same safety factor as the Python `linear.resolution.FLOOR_SAFETY`.
const EPS: f64 = 64.0 * f64::EPSILON;

/// Verify a signed conservative balance before replacing an equation by a
/// gauge. On refusal, return the net and absolute load scale for diagnostics.
pub fn check_zero_sum(terms: impl IntoIterator<Item = f64>) -> Result<(), (f64, f64)> {
    let (mut sum, mut correction, mut scale) = (0.0_f64, 0.0_f64, 0.0_f64);
    for value in terms {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
        scale += value.abs();
    }
    let net = sum + correction;
    if net.is_finite() && scale.is_finite() && net.abs() <= 2.0 * EPS * scale {
        Ok(())
    } else {
        Err((net, scale))
    }
}

/// Standard absolute Newton bar, scaled by the load or the initial residual, whichever is larger.
pub fn implicit_step_tolerance(load_norm: f64, initial_norm: f64) -> f64 {
    (1e-9 * load_norm.max(initial_norm)).max(1e-12)
}

/// `|operator| |x|`, the magnitudes summed to evaluate each row.
pub fn row_magnitude(operator: &Csr, x: &[f64]) -> Vec<f64> {
    let (ptr, idx, val) = (operator.indptr(), operator.indices(), operator.values());
    ptr.windows(2)
        .map(|w| {
            (w[0] as usize..w[1] as usize)
                .map(|k| val[k].abs() * x[idx[k] as usize].abs())
                .sum()
        })
        .collect()
}

/// Per-row arithmetic bounds after a backward-stable Newton direction.
pub struct ResidualFloor(Vec<f64>);

impl ResidualFloor {
    pub fn from_newton(tangent: &Csr, u: &[f64], direction: Option<&[f64]>) -> Self {
        let magnitude: Vec<_> = u
            .iter()
            .enumerate()
            .map(|(i, x)| x.abs() + direction.map_or(0.0, |d| d[i].abs()))
            .collect();
        Self(
            row_magnitude(tangent, &magnitude)
                .into_iter()
                .map(|m| EPS * m)
                .collect(),
        )
    }

    pub fn contains(&self, residual: &[f64]) -> bool {
        self.0.len() == residual.len()
            && self.is_finite()
            && residual.iter().zip(&self.0).all(|(x, f)| x.abs() <= *f)
    }

    pub fn is_finite(&self) -> bool {
        self.0.iter().all(|f| f.is_finite())
    }

    /// Include the separately evaluated zero-rate residual and rate terms.
    pub fn include_split(&mut self, static_residual: &[f64], rate_magnitude: &[f64]) {
        for ((f, s), m) in self.0.iter_mut().zip(static_residual).zip(rate_magnitude) {
            *f += EPS * (s.abs() + m);
        }
    }

    /// A homogeneous row's intercept is itself arithmetic noise; judge it with the system floor.
    pub fn include_homogeneous_rows(
        &mut self,
        static_tangent: &Csr,
        u: &[f64],
        static_residual: &[f64],
    ) -> Result<(), SparseError> {
        if !self.is_finite() {
            return Ok(());
        }
        let terms = row_magnitude(static_tangent, u);
        let linear = static_tangent.matvec(u)?;
        let resolution = self.0.iter().copied().fold(0.0_f64, f64::max);
        for (i, f) in self.0.iter_mut().enumerate() {
            if (static_residual[i] - linear[i]).abs() <= EPS * terms[i] {
                *f = resolution;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::Coo;

    #[test]
    fn the_split_bound_and_homogeneous_rows_admit_roundoff_not_an_off_root_row() {
        let j = Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![1e10, 1.0])
            .unwrap()
            .to_csr()
            .unwrap();
        let u = [1.0, 0.0];
        let source = [1e10, 0.0];
        let residual = [2e-4, 1e-5];
        let mut floor = ResidualFloor::from_newton(&j, &u, None);
        assert!(!floor.contains(&residual));
        floor.include_split(&source, &[1e10, 0.0]);
        assert!(floor.contains(&[residual[0], 0.0]));
        assert!(!floor.contains(&residual));
        floor.include_homogeneous_rows(&j, &u, &source).unwrap();
        assert!(floor.contains(&residual));
        assert!(!floor.contains(&[residual[0], 1e-2]));
    }

    #[test]
    fn compensated_zero_sum_and_the_newton_bar_have_closed_forms() {
        assert!(check_zero_sum([1e16, 1.0, -1e16, -1.0]).is_ok());
        assert_eq!(check_zero_sum([1.0, 1.0]), Err((2.0, 2.0)));
        assert_eq!(implicit_step_tolerance(0.0, 0.0), 1e-12);
        assert_eq!(implicit_step_tolerance(1e6, 1.0), 1e-9 * 1e6);
    }
}
