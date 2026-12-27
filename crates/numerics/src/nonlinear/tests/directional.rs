//! `newton-directional`: Newton whose step length minimizes the energy along the Newton direction.
//!
//! Two fixtures. (1) `r(x) = cbrt(x - c)`, the gradient of the convex potential
//! `W(x) = 3/4 |x - c|^(4/3)`: its Newton step from any point lands at `x - 3 (x - c)`, three times
//! past the line minimum, so the residual-norm Armijo search halves every step and the iteration
//! crawls at a contraction of 1/2 -- the measured shape of a saturating nonlinear system, where the
//! search accepted 0.002-0.031 of each step. The energy slope finds the line minimum (`s = 1/3`)
//! and lands on the root. (2) A stiffening reluctivity `r(x) = (1 + k x^2) x - b` (k = 0: linear):
//! a linear law takes the whole Newton step onto the root.

use super::*;

/// `r_i(x) = (1 + k x_i^2) x_i - b_i`, tangent `diag(1 + 3 k x_i^2)`.
struct Stiffening {
    k: f64,
    b: Vec<f64>,
    alphas: Vec<f64>,
}

impl Stiffening {
    fn new(k: f64, b: Vec<f64>) -> Self {
        Self {
            k,
            b,
            alphas: Vec::new(),
        }
    }
}

impl NonlinearSystem for Stiffening {
    type Matrix = Vec<f64>;
    type Payload = Vec<f64>;

    fn initial_guess(&self) -> Vec<f64> {
        vec![0.0; self.b.len()]
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        let total_energy = x
            .iter()
            .zip(&self.b)
            .map(|(&v, &b)| 0.5 * v * v + 0.25 * self.k * v.powi(4) - b * v)
            .sum();
        Ok(AssembledState {
            system_matrix: None,
            total_energy,
            state_change: 0.0,
            payload: Some(x.to_vec()),
        })
    }

    fn solve_linear(&mut self, state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let x = state.payload.as_ref().expect("set by assemble");
        Ok(x.iter()
            .zip(&self.b)
            .map(|(&v, &b)| b / (1.0 + self.k * v * v))
            .collect())
    }

    fn residual(&mut self, x: &[f64], _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(x.iter()
            .zip(&self.b)
            .map(|(&v, &b)| (1.0 + self.k * v * v) * v - b)
            .collect())
    }

    fn tangent(
        &mut self,
        x: &[f64],
        _state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        Ok(Some(
            x.iter().map(|&v| 1.0 + 3.0 * self.k * v * v).collect(),
        ))
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        Ok(matrix.iter().zip(rhs).map(|(d, r)| r / d).collect())
    }

    fn on_iteration(&mut self, _i: usize, _s: &StateOf<Self>, _err: f64, alpha: f64, _inc: f64) {
        self.alphas.push(alpha);
    }
}

/// `r_i(x) = cbrt(x_i - c_i)`, tangent `diag(|x_i - c_i|^(-2/3) / 3)`.
struct Overshooting {
    c: Vec<f64>,
}

impl NonlinearSystem for Overshooting {
    type Matrix = Vec<f64>;
    type Payload = Vec<f64>;

    fn initial_guess(&self) -> Vec<f64> {
        vec![0.0; self.c.len()]
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        let total_energy = x
            .iter()
            .zip(&self.c)
            .map(|(&v, &c)| 0.75 * (v - c).abs().powf(4.0 / 3.0))
            .sum();
        Ok(AssembledState {
            system_matrix: None,
            total_energy,
            state_change: 0.0,
            payload: Some(x.to_vec()),
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(self.c.clone())
    }

    fn residual(&mut self, x: &[f64], _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(x.iter()
            .zip(&self.c)
            .map(|(&v, &c)| (v - c).cbrt())
            .collect())
    }

    fn tangent(
        &mut self,
        x: &[f64],
        _state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        Ok(Some(
            x.iter()
                .zip(&self.c)
                .map(|(&v, &c)| (v - c).abs().powf(-2.0 / 3.0) / 3.0)
                .collect(),
        ))
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        Ok(matrix.iter().zip(rhs).map(|(d, r)| r / d).collect())
    }
}

#[test]
fn the_energy_slope_reaches_an_overshooting_root_in_far_fewer_iterations_than_the_residual_norm() {
    let c = vec![8.0, 8.0];
    let solve = |name: &str| {
        get_strategy::<Overshooting>(Some(name))
            .unwrap()
            .solve(
                &mut Overshooting { c: c.clone() },
                &SolveOptions::for_strategy(name, 200).unwrap(),
            )
            .unwrap()
    };
    let by_norm = solve("newton");
    let by_energy = solve("newton-directional");
    let root = c.clone();
    assert!(by_energy.converged(), "newton-directional did not converge");
    for (x, r) in by_energy.x.iter().zip(&root) {
        assert!((x - r).abs() <= 1e-6 * r.abs(), "{x} vs root {r}");
    }
    if by_norm.converged() {
        for (x, r) in by_norm.x.iter().zip(&root) {
            assert!((x - r).abs() <= 1e-6 * r.abs(), "newton {x} vs root {r}");
        }
    }
    println!(
        "newton: {} iterations (converged {}), newton-directional: {} iterations",
        by_norm.iterations,
        by_norm.converged(),
        by_energy.iterations
    );
    assert!(
        4 * by_energy.iterations <= by_norm.iterations,
        "newton-directional took {} iterations, newton {}",
        by_energy.iterations,
        by_norm.iterations
    );
}

#[test]
fn on_a_linear_law_the_first_directional_step_is_the_whole_newton_step_onto_the_root() {
    let mut sys = Stiffening::new(0.0, vec![3.0, -2.0]);
    let res = get_strategy::<Stiffening>(Some("newton-directional"))
        .unwrap()
        .solve(
            &mut sys,
            &SolveOptions::for_strategy("newton-directional", 1).unwrap(),
        )
        .unwrap();
    assert_eq!(res.iterations, 1);
    assert_eq!(sys.alphas, vec![1.0]);
    assert_eq!(res.x, vec![3.0, -2.0]);
}
