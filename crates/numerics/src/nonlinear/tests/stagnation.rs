//! A stagnated answer measured again: refused by the measure it declared, admitted where that is met or at the floor.

use super::*;
use crate::nonlinear::ConvergenceMeasure::{Residual, ResidualAndSolutionChange, SolutionChange};

/// An equation Newton cannot move: its residual stays `residual` beside a unit right-hand side, every step is `step`,
/// and its energy does not change, so a loop leaves by the stagnation watch.
struct Stuck {
    residual: f64,
    step: f64,
    operator: Option<f64>,
}

impl NonlinearSystem for Stuck {
    type Matrix = f64;
    type Payload = ();

    fn initial_guess(&self) -> Vec<f64> {
        vec![1.0]
    }

    fn assemble(&mut self, _: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        Ok(AssembledState {
            system_matrix: Some(1.0),
            total_energy: 1.0,
            state_change: 0.0,
            payload: Some(()),
        })
    }

    fn solve_linear(&mut self, _: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Err(NonlinearError::Equation("no Picard image".into()))
    }

    fn residual(&mut self, _: &[f64], _: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Ok(vec![self.residual])
    }

    fn rhs_norm(&mut self, _: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(Some(1.0))
    }

    fn operator_norm(&mut self, _: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(self.operator)
    }

    fn tangent(&mut self, _: &[f64], _: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(Some(1.0))
    }

    fn solve_system(&mut self, _: &f64, _: &[f64]) -> Result<Vec<f64>, NonlinearError> {
        Ok(vec![self.step])
    }
}

/// What a Newton under a bar of 1e-6 ends as on `stuck`, and what keeps that answer from being a root.
fn judged(convergence: ConvergenceMeasure, mut stuck: Stuck) -> (Ending, Option<Reading>) {
    let options = SolveOptions {
        convergence,
        rtol_energy_pct: 1e-4,
        ..opts(100)
    };
    let newton = NewtonStrategy::default();
    let result = newton.solve(&mut stuck, &options).unwrap();
    let unmet = unmet_at_stagnation(&mut stuck, &options, &result, |system, once| {
        newton.solve(system, once)
    })
    .unwrap();
    (result.ending, unmet)
}

fn stuck(residual: f64, step: f64, operator: Option<f64>) -> Stuck {
    Stuck {
        residual,
        step,
        operator,
    }
}

#[test]
fn a_stagnated_answer_is_refused_by_the_residual_it_declared() {
    for measure in [Residual, ResidualAndSolutionChange] {
        let (ending, unmet) = judged(measure, stuck(1e-2, 1e-9, None));
        assert_eq!(ending, Ending::Stagnated, "{measure:?}");
        let unmet = unmet.unwrap();
        assert_eq!(unmet.judged, Judged::Residual, "{measure:?}");
        assert!((unmet.value - 1e-2).abs() < 1e-15, "{measure:?}: {unmet}");
        assert!((unmet.bar - 1e-6).abs() < 1e-18, "{measure:?}: {unmet}");
    }
}

#[test]
fn a_declared_solution_change_is_measured_as_one_more_step() {
    let (_, unmet) = judged(SolutionChange, stuck(1e-2, 1e-9, None));
    assert_eq!(unmet, None);
    let (ending, unmet) = judged(SolutionChange, stuck(1e-2, 1e-3, None));
    assert_eq!(ending, Ending::Stagnated);
    let unmet = unmet.unwrap();
    assert_eq!(unmet.judged, Judged::SolutionChange);
    assert!(unmet.value > unmet.bar, "{unmet}");
}

#[test]
fn an_answer_at_its_rounding_floor_is_a_root_whatever_its_bar() {
    // ||K|| ||x|| is about 1e13, so its rounding is about 2e-3 a unit: a residual of 1e-2 is a few units of it.
    let (ending, unmet) = judged(Residual, stuck(1e-2, 1e-9, Some(1e13)));
    assert_eq!((ending, unmet), (Ending::Stagnated, None));
    // The same residual beside terms a thousand times smaller is a defect the arithmetic resolves.
    let (_, unmet) = judged(Residual, stuck(1e-2, 1e-9, Some(1e10)));
    assert_eq!(unmet.unwrap().judged, Judged::Residual);
}

#[test]
fn a_loop_that_met_its_bar_or_ran_into_its_limit_is_not_measured_again() {
    let (ending, unmet) = judged(Residual, stuck(1e-9, 1e-9, None));
    assert_eq!((ending, unmet), (Ending::BarMet, None));
}
