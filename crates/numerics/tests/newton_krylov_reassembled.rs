//! Exercise a changing tangent through the nonlinear strategy, not only its linear helper.

use numerics::nonlinear::{
    solve_sparse_newton_tangent, AssembledState, IterationStrategy, NewtonKrylovStrategy,
    NonlinearError, NonlinearSystem, SolveOptions, StateOf,
};
use numerics::sparse::{Coo, Csr};

#[derive(Default)]
struct QuadraticPair {
    observations: Vec<(f64, usize)>,
}

impl NonlinearSystem for QuadraticPair {
    type Matrix = Csr;
    type Payload = ();

    fn initial_guess(&self) -> Vec<f64> {
        vec![1.25, 1.75]
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        let tangent = Coo::from_triplets(
            2,
            2,
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![2.0 * x[0], 1.0, 1.0, 2.0 * x[1]],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        Ok(AssembledState {
            system_matrix: Some(tangent),
            total_energy: x[0].powi(2) + x[1].powi(2),
            state_change: 0.0,
            payload: None,
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        panic!("this nonlinear equation has an exact sparse tangent")
    }

    fn residual(&mut self, x: &[f64], _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(vec![x[0].powi(2) + x[1] - 3.0, x[0] + x[1].powi(2) - 5.0])
    }

    fn tangent(
        &mut self,
        _x: &[f64],
        state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        Ok(state.system_matrix.clone())
    }

    fn solve_system(&mut self, _matrix: &Csr, _rhs: &[f64]) -> Result<Vec<f64>, NonlinearError> {
        panic!("the Krylov strategy must select the supplied sparse tangent solve")
    }

    fn solve_krylov_tangent(
        &mut self,
        matrix: &Csr,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        let outcome = solve_sparse_newton_tangent(matrix, rhs, Some("ilu"))?;
        self.observations
            .push((matrix.values()[0], outcome.iterations));
        Ok(outcome.x)
    }
}

#[test]
fn changing_tangent_values_get_current_ilu_through_outer_newton() {
    let mut system = QuadraticPair::default();
    let options = SolveOptions {
        rtol_energy_pct: 1e-8,
        ..SolveOptions::new(20)
    };
    let result = NewtonKrylovStrategy::default()
        .solve(&mut system, &options)
        .unwrap();
    assert!(result.converged());
    assert!((result.x[0] - 1.0).abs() < 1e-10);
    assert!((result.x[1] - 2.0).abs() < 1e-10);
    assert!(system.observations.len() >= 3);
    // A full 2x2 pattern gives an exact ILU(0); any nonzero inner system
    // needs only one step if the factor is reconstructed at current values.
    assert!(system.observations.iter().all(|&(_, steps)| steps <= 1));
    assert_eq!((system.observations[0].1, system.observations[1].1), (1, 1));
    // J00 = 2.5 initially, then 2 * (1.25 - 57/248) = 253/124.
    assert!((system.observations[0].0 - 2.5).abs() < 1e-14);
    assert!((system.observations[1].0 - 253.0 / 124.0).abs() < 1e-12);
}
