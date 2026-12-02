//! D24: optional, measured ILU for an exact sparse Newton tangent.

use std::cell::Cell;

use numerics::nonlinear::{
    solve_sparse_newton_tangent, with_time_budget, AssembledState, IterationStrategy,
    NewtonKrylovStrategy, NonlinearError, NonlinearSystem, SolveOptions, StateOf,
};
use numerics::sparse::{Coo, Csr};

fn matrix(bottom_right: f64) -> Csr {
    Coo::from_triplets(
        2,
        2,
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 1],
        vec![4.0, 1.0, 2.0, bottom_right],
    )
    .unwrap()
    .to_csr()
    .unwrap()
}

struct SparseEquation<'a> {
    preconditioner: Option<&'static str>,
    expire_after_tangent: Option<&'a Cell<f64>>,
    inner_iterations: Vec<usize>,
}

impl NonlinearSystem for SparseEquation<'_> {
    type Matrix = Csr;
    type Payload = ();

    fn is_linear(&self) -> bool {
        true
    }

    fn initial_guess(&self) -> Vec<f64> {
        vec![0.0; 2]
    }

    fn assemble(&mut self, _x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        Ok(AssembledState {
            system_matrix: Some(matrix(3.0)),
            total_energy: 0.0,
            state_change: 0.0,
            payload: None,
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        panic!("an exact tangent must not be silently replaced by Picard")
    }

    fn residual(&mut self, x: &[f64], state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let y = state.system_matrix.as_ref().unwrap().matvec(x).unwrap();
        Ok(vec![y[0] - 6.0, y[1] - 8.0])
    }

    fn tangent(
        &mut self,
        _x: &[f64],
        state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        if let Some(clock) = self.expire_after_tangent {
            clock.set(2.0);
        }
        Ok(state.system_matrix.clone())
    }

    fn solve_system(&mut self, _matrix: &Csr, _rhs: &[f64]) -> Result<Vec<f64>, NonlinearError> {
        panic!("this equation supplies the sparse Krylov tangent door")
    }

    fn solve_krylov_tangent(
        &mut self,
        matrix: &Csr,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        let outcome = solve_sparse_newton_tangent(matrix, rhs, self.preconditioner)?;
        self.inner_iterations.push(outcome.iterations);
        Ok(outcome.x)
    }
}

fn check_root(a: &Csr, x: &[f64], b: [f64; 2]) {
    assert_eq!(x.len(), 2);
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);
    assert!(a
        .matvec(x)
        .unwrap()
        .iter()
        .zip(b)
        .all(|(y, b)| (y - b).abs() < 1e-12));
}

#[test]
fn optional_ilu_reduces_inner_steps_without_changing_the_newton_root() {
    // A b = (32, 36) is not collinear with b = (6, 8); one plain GMRES step cannot
    // converge. The full 2x2 pattern has exact ILU(0), so one preconditioned step can.
    for (preconditioner, expected_iterations) in [(None, 2), (Some("ilu"), 1)] {
        let equation = SparseEquation {
            preconditioner,
            expire_after_tangent: None,
            inner_iterations: Vec::new(),
        };
        let mut budgeted = with_time_budget(equation, 1.0, || 0.0);
        let result = NewtonKrylovStrategy::default()
            .solve(&mut budgeted, &SolveOptions::new(2))
            .unwrap();
        assert!(result.converged);
        check_root(&matrix(3.0), &result.x, [6.0, 8.0]);
        assert_eq!(budgeted.unwrapped().inner_iterations, [expected_iterations]);
    }
}

#[test]
fn selection_is_checked_and_value_changes_rebuild_ilu_even_on_the_same_pattern() {
    let a = matrix(3.0);
    let first = solve_sparse_newton_tangent(&a, &[6.0, 8.0], Some("ilu")).unwrap();
    check_root(&a, &first.x, [6.0, 8.0]);

    // Keeping the old ILU would give first direction (3/5, 18/5), not (1, 2).
    let changed = matrix(5.0);
    let next = solve_sparse_newton_tangent(&changed, &[6.0, 12.0], Some("ilu")).unwrap();
    check_root(&changed, &next.x, [6.0, 12.0]);
    assert_eq!(next.iterations, 1);

    let refused =
        solve_sparse_newton_tangent(&a, &[6.0, 8.0], Some("not-a-preconditioner")).unwrap_err();
    assert!(refused.to_string().contains("not-a-preconditioner"));
}

#[test]
fn an_expired_budget_refuses_before_starting_the_krylov_step() {
    let clock = Cell::new(0.0);
    let equation = SparseEquation {
        preconditioner: Some("ilu"),
        expire_after_tangent: Some(&clock),
        inner_iterations: Vec::new(),
    };
    let mut budgeted = with_time_budget(equation, 1.0, || clock.get());
    assert!(matches!(
        NewtonKrylovStrategy::default().solve(&mut budgeted, &SolveOptions::new(2)),
        Err(NonlinearError::BudgetExceeded { .. })
    ));
    assert!(budgeted.unwrapped().inner_iterations.is_empty());
}
