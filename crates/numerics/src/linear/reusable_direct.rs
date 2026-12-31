//! Refactor a direct sparse solve on each call, retaining its symbolic work.

use crate::linear::{
    check_direct_residual, check_finite,
    direct::{DirectFactorization, DirectFailure},
    LinearSolveError,
};
use crate::sparse::Csr;

/// One direct factorization kept across calls: the symbolic work of an unchanged pattern is reused, the numeric
/// factor never is.
#[derive(Default)]
pub struct ReusableDirect {
    factor: Option<DirectFactorization>,
}

impl ReusableDirect {
    /// Certify the new numeric solution against the current operator and RHS.
    /// A different pattern discards the old factor; other refusals propagate.
    ///
    /// # Errors
    /// [`LinearSolveError::Direct`], [`LinearSolveError::NonFinite`],
    /// [`LinearSolveError::DirectResidual`].
    pub fn solve(&mut self, a: &Csr, b: &[f64]) -> Result<Vec<f64>, LinearSolveError> {
        let solution =
            if let Some(factor) = self.factor.as_mut().filter(|f| a.shape() == (f.n(), f.n())) {
                match factor.solve(a, b) {
                    Err(DirectFailure::PatternChanged) => self.fresh(a, b),
                    solved => solved,
                }
            } else {
                self.fresh(a, b)
            }
            .map_err(LinearSolveError::Direct)?;
        check_finite(&solution, "direct")?;
        check_direct_residual(a, b, &solution)?;
        Ok(solution)
    }

    fn fresh(&mut self, a: &Csr, b: &[f64]) -> Result<Vec<f64>, DirectFailure> {
        self.factor = None;
        let mut factor = DirectFactorization::new(a)?;
        let solution = factor.solve(a, b)?;
        self.factor = Some(factor);
        Ok(solution)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::solve_direct;
    use crate::sparse::Coo;

    #[test]
    fn values_and_patterns_may_change_without_reusing_an_old_numeric_factor() {
        let diagonal = |v| {
            Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], v)
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let changed = Coo::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![4., 2., 2.])
            .unwrap()
            .to_csr()
            .unwrap();
        let mut direct = ReusableDirect::default();
        for (a, rhs) in [
            (diagonal(vec![2., 5.]), [2., 10.]),
            (diagonal(vec![4., 3.]), [4., 6.]),
            (changed, [8., 4.]),
            (diagonal(vec![8., 7.]), [8., 14.]),
        ] {
            let solved = direct.solve(&a, &rhs).unwrap();
            for (value, expected) in solved.into_iter().zip([1., 2.]) {
                assert!((value - expected).abs() < 2e-14);
            }
        }
        let scalar = Coo::from_triplets(1, 1, vec![0], vec![0], vec![4.])
            .unwrap()
            .to_csr()
            .unwrap();
        assert_eq!(direct.solve(&scalar, &[4.]).unwrap(), [1.]);
    }

    #[test]
    fn factor_once_solve_many_equals_fresh_solves() {
        let mut direct = ReusableDirect::default();
        for k in 0..5 {
            let s = f64::from(k);
            let a = Coo::from_triplets(
                3,
                3,
                vec![0, 0, 1, 1, 1, 2, 2],
                vec![0, 1, 0, 1, 2, 1, 2],
                vec![4. + s, -1., -1., 4., -1. - s, -1. - s, 5. + s],
            )
            .unwrap()
            .to_csr()
            .unwrap();
            let b = [1. + s, -2., 3. * s];
            let reused = direct.solve(&a, &b).unwrap();
            let fresh = solve_direct(&a, &b).unwrap();
            for (r, f) in reused.iter().zip(&fresh) {
                assert!(
                    (r - f).abs() <= 1e-14 * f.abs().max(1.0),
                    "{reused:?} {fresh:?}"
                );
            }
        }
    }
}
