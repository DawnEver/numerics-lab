//! Tests for [`StopReference`] (`InitialResidual`, `RightHandSide`, `BackwardError`).

use super::*;

/// A scalar/vector system with controllable `rhs_norm`, `operator_norm`, and an optional
/// additive floating-point residual floor (modeling `f64` cancellation `eps * ||K|| * ||x||`
/// on a stiff operator).
struct ScaledSystem {
    seed: Vec<f64>,
    root: Vec<f64>,
    /// Linear contraction rate `q` in `0..1`: one Newton step from `x` moves error by `q`
    /// when `tangent = 1 / (1 - q)` (exact Newton when `q = 0`).
    contraction: f64,
    rhs_scale: Option<f64>,
    op_scale: Option<f64>,
    residual_floor: f64,
    operator_norm_calls: usize,
    rhs_norm_calls: usize,
    linear_tolerances: Vec<f64>,
}

impl ScaledSystem {
    fn new(seed: f64, root: f64) -> Self {
        Self {
            seed: vec![seed],
            root: vec![root],
            contraction: 0.5,
            rhs_scale: None,
            op_scale: None,
            residual_floor: 0.0,
            operator_norm_calls: 0,
            rhs_norm_calls: 0,
            linear_tolerances: Vec::new(),
        }
    }
}

impl NonlinearSystem for ScaledSystem {
    type Matrix = f64;
    type Payload = ();

    fn initial_guess(&self) -> Vec<f64> {
        self.seed.clone()
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        let e = x[0] - self.root[0];
        Ok(AssembledState {
            system_matrix: Some(1.0 / (1.0 - self.contraction)),
            total_energy: 0.5 * e * e,
            payload: Some(()),
            state_change: 0.0,
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(self.root.clone())
    }

    fn residual(&mut self, x: &[f64], _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let diff = x[0] - self.root[0];
        let mag = diff.abs();
        let val = if mag < self.residual_floor {
            self.residual_floor
        } else {
            diff
        };
        Ok(vec![val])
    }

    fn rhs_norm(&mut self, _state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        self.rhs_norm_calls += 1;
        Ok(self.rhs_scale)
    }

    fn operator_norm(&mut self, _state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        self.operator_norm_calls += 1;
        Ok(self.op_scale)
    }

    fn set_linear_tolerance(&mut self, atol: f64) -> Result<(), NonlinearError> {
        self.linear_tolerances.push(atol);
        Ok(())
    }

    fn tangent(
        &mut self,
        _x: &[f64],
        state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        Ok(state.system_matrix)
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        Ok(vec![rhs[0] / *matrix])
    }

    fn on_iteration(&mut self, _: usize, _: &StateOf<Self>, _: f64, _: f64, _: f64) {}
}

#[test]
fn right_hand_side_is_the_default_and_its_bar_holds_no_operator_norm() {
    assert_eq!(
        SolveOptions::default().stop_reference,
        StopReference::RightHandSide
    );
    // A stated operator norm is asked for the rounding floor alone: the bar, the steps and the answer are the same.
    let solve = |op_scale| {
        let mut sys = ScaledSystem::new(0.0, 1.0);
        sys.rhs_scale = Some(1.0);
        sys.op_scale = op_scale;
        NewtonStrategy::default()
            .solve(&mut sys, &SolveOptions::for_strategy("newton", 40).unwrap())
            .unwrap()
    };
    let (blind, stated) = (solve(None), solve(Some(1e3)));
    assert_eq!(blind.ending, Ending::BarMet);
    assert_eq!(blind, stated);
}

#[test]
fn a_slow_solve_is_not_taken_for_its_rounding_floor() {
    // Each step takes a tenth off the error, so many steps pass far above both the bar and the floor.
    let solve = |bar_pct: f64, max_iter: usize| {
        let mut sys = ScaledSystem::new(0.0, 1.0);
        sys.contraction = 0.9;
        sys.rhs_scale = Some(1.0);
        sys.op_scale = Some(1.0);
        let options = SolveOptions {
            rtol_energy_pct: bar_pct,
            convergence: ConvergenceMeasure::Residual,
            ..SolveOptions::new(max_iter)
        };
        NewtonStrategy::default().solve(&mut sys, &options).unwrap()
    };
    let cut = solve(1e-4, 50);
    assert_eq!(cut.ending, Ending::StepLimit, "{}", cut.outcome());
    let met = solve(1e-4, 1000);
    assert_eq!(met.ending, Ending::BarMet, "{}", met.outcome());
    assert!(met.iterations > 100, "{}", met.iterations);
    // Below the floor it goes on until it stands on it.
    let floor = solve(1e-298, 1000);
    assert_eq!(floor.ending, Ending::RoundingFloor, "{}", floor.outcome());
    assert!(floor.iterations > met.iterations && (floor.x[0] - 1.0).abs() < 1e-14);
}

#[test]
fn initial_residual_ignores_rhs_norm_on_a_warm_start() {
    // Warm start very close to root (seed residual = 1e-3) while ||rhs|| = 1e3.
    // At rtol = 1e-2 (rtol_energy_pct = 1.0):
    // - RightHandSide uses reference = 1e3, so r_norm/reference ~ 5e-7 < 1e-2 on iteration 1;
    //   increment is 5e-4 < 1e-2 -> converges in 1 step.
    // - InitialResidual uses reference = 1e-3, so r_norm/reference = 0.5^k needs k >= 7 steps
    //   for 0.5^k < 1e-2.
    let mut rhs_sys = ScaledSystem::new(1.0 + 1e-3, 1.0);
    rhs_sys.rhs_scale = Some(1e3);
    let mut init_sys = ScaledSystem::new(1.0 + 1e-3, 1.0);
    init_sys.rhs_scale = Some(1e3);

    let mut opts_rhs = SolveOptions::new(40);
    opts_rhs.rtol_energy_pct = 1.0; // rtol = 1e-2
    opts_rhs.stop_reference = StopReference::RightHandSide;

    let mut opts_init = opts_rhs
        .clone()
        .with_stop_reference(StopReference::InitialResidual);
    opts_init.stop_reference = StopReference::InitialResidual;

    let r_rhs = NewtonStrategy::default()
        .solve(&mut rhs_sys, &opts_rhs)
        .unwrap();
    let r_init = NewtonStrategy::default()
        .solve(&mut init_sys, &opts_init)
        .unwrap();
    assert!(r_rhs.converged());
    assert!(r_init.converged());
    assert_eq!(r_rhs.iterations, 1);
    assert!(
        r_init.iterations >= 7,
        "InitialResidual must ignore rhs_norm and run more steps: got {}",
        r_init.iterations
    );
    assert_eq!(init_sys.rhs_norm_calls, 0);
}

#[test]
fn backward_error_unblocks_stiff_roundoff_floor_solve_that_stalls_under_right_hand_side() {
    // Modeled on a stiff magnetic solve with ||rhs|| = 0.02, ||K|| = 8e5, ||x*|| = 0.01
    // (||K|| * ||x*|| = 8e3) and an f64 roundoff residual floor of 2e-12 (~eps * ||K|| * ||x*||).
    // At rtol = 1e-12 (rtol_energy_pct = 1e-10) with max_iter = 10 (< STAGNATION_WINDOW = 25):
    // - RightHandSide tests ||r|| / 0.02 = 1e-10 > 1e-12 -> STALLS where no norm is stated (planted control), and ends
    //   at the rounding floor where one is.
    // - BackwardError tests ||r|| / (8e5 * 0.01) = 2.5e-16 < 1e-12 -> CONVERGES.
    let make = || {
        let mut sys = ScaledSystem::new(0.0, 0.01);
        sys.contraction = 0.0; // exact Newton reaches root in 1 step, then hits floor
        sys.rhs_scale = Some(0.02);
        sys.op_scale = Some(8.0e5);
        sys.residual_floor = 2.0e-12;
        sys
    };

    let mut opts = SolveOptions::new(10);
    opts.rtol_energy_pct = 1e-10; // rtol = 1e-12

    // Planted control: RightHandSide stalls on the residual floor.
    let mut ctrl = make();
    ctrl.op_scale = None;
    let ctrl_res = NewtonStrategy::default().solve(&mut ctrl, &opts).unwrap();
    assert!(
        !ctrl_res.converged(),
        "PLANTED CONTROL: RightHandSide must stall at rtol=1e-12 when floor > rtol*||rhs||"
    );
    let floored = NewtonStrategy::default().solve(&mut make(), &opts).unwrap();
    assert_eq!(
        floored.ending,
        Ending::RoundingFloor,
        "{}",
        floored.outcome()
    );

    // BackwardError converges cleanly across Newton, NewtonLineSearch, HeldFactor, and TimeBudgetedSystem.
    let opts_be = opts.with_stop_reference(StopReference::BackwardError);
    let mut sys_n = make();
    let res_n = NewtonStrategy::default()
        .solve(&mut sys_n, &opts_be)
        .unwrap();
    assert!(
        res_n.converged(),
        "BackwardError must converge at the roundoff floor"
    );
    assert!(res_n.iterations <= 3);
    assert!(sys_n.operator_norm_calls >= 2);

    let mut sys_ls = make();
    assert!(NewtonLineSearchStrategy::default()
        .solve(&mut sys_ls, &opts_be)
        .unwrap()
        .converged());

    let mut sys_hf = make();
    assert!(HeldFactorNewtonStrategy::default()
        .solve(&mut sys_hf, &opts_be)
        .unwrap()
        .converged());

    let mut budgeted = with_time_budget(make(), 60.0, || 0.0);
    assert!(NewtonStrategy::default()
        .solve(&mut budgeted, &opts_be)
        .unwrap()
        .converged());
}

#[test]
fn backward_error_still_rejects_an_unconverged_residual_above_rtol_times_kx() {
    // Same ||K|| * ||x*|| = 8e3 and rtol = 1e-12 -> bar is 8e-9.
    // A floor of 1e-7 exceeds 8e-9, so BackwardError MUST NOT report convergence.
    let mut sys = ScaledSystem::new(0.0, 0.01);
    sys.contraction = 0.0;
    sys.rhs_scale = Some(0.02);
    sys.op_scale = Some(8.0e5);
    sys.residual_floor = 1.0e-7;

    let mut opts = SolveOptions::new(10).with_stop_reference(StopReference::BackwardError);
    opts.rtol_energy_pct = 1e-10; // rtol = 1e-12
    let res = NewtonStrategy::default().solve(&mut sys, &opts).unwrap();
    assert!(!res.converged());
}

#[test]
fn backward_error_refuses_missing_negative_nan_or_overflowing_operator_norm() {
    let opts = SolveOptions::for_strategy("newton", 10)
        .unwrap()
        .with_stop_reference(StopReference::BackwardError);

    // None -> UnsupportedSystem (never silently drops the operator-norm scale).
    let mut missing = ScaledSystem::new(0.0, 1.0);
    assert!(matches!(
        NewtonStrategy::default().solve(&mut missing, &opts),
        Err(NonlinearError::UnsupportedSystem {
            strategy: "newton",
            ..
        })
    ));

    // Negative or NaN operator_norm -> Equation error.
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut sys = ScaledSystem::new(0.0, 1.0);
        sys.op_scale = Some(bad);
        assert!(
            matches!(
                NewtonStrategy::default().solve(&mut sys, &opts),
                Err(NonlinearError::Equation(_))
            ),
            "bad operator_norm {bad} must refuse"
        );
    }

    // Overflowing ||K|| * ||x|| must refuse instead of letting r_norm / inf == 0 claim convergence.
    let mut overflow = ScaledSystem::new(1.0e200, 1.0e200 + 1.0);
    overflow.op_scale = Some(1.0e200);
    assert!(matches!(
        NewtonStrategy::default().solve(&mut overflow, &opts),
        Err(NonlinearError::Equation(_))
    ));
}
