//! A stagnated answer measured again, refused by the measure it declared and admitted where that is met; and the
//! rounding floor, which a residual-judged loop names itself.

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
    assert_eq!((ending, unmet), (Ending::RoundingFloor, None));
    // The same residual beside terms a thousand times smaller is a defect the arithmetic resolves.
    let (ending, unmet) = judged(Residual, stuck(1e-2, 1e-9, Some(1e10)));
    assert_eq!(ending, Ending::Stagnated);
    assert_eq!(unmet.unwrap().judged, Judged::Residual);
}

#[test]
fn a_loop_judged_by_its_energy_has_its_floor_asked_afterwards() {
    // Such a loop never saw its residual: it says "stagnated", and the answer is measured here.
    let options = SolveOptions {
        convergence: Residual,
        ..opts(100)
    };
    let stagnated = |operator| {
        let mut system = stuck(1e-2, 1e-9, Some(operator));
        let result = IterationResult {
            x: vec![1.0],
            state: None,
            iterations: 30,
            ending: Ending::Stagnated,
            last: None,
            floor: None,
        };
        unmet_at_stagnation(&mut system, &options, &result, |system, once| {
            NewtonStrategy::default().solve(system, once)
        })
        .unwrap()
    };
    assert_eq!(stagnated(1e13), None);
    assert_eq!(stagnated(1e10).unwrap().judged, Judged::Residual);
}

/// `m (x - 1) + x + x^3 = 2.5`: a storage term `m` far larger than the load the residual is judged by.
struct Stored {
    m: f64,
    states_norm: bool,
}

impl NonlinearSystem for Stored {
    type Matrix = f64;
    type Payload = f64;

    fn initial_guess(&self) -> Vec<f64> {
        vec![1.0]
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        Ok(AssembledState {
            system_matrix: None,
            total_energy: 0.0,
            state_change: 0.0,
            payload: Some(self.m + 1.0 + 3.0 * x[0] * x[0]),
        })
    }

    fn solve_linear(&mut self, _: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Err(NonlinearError::Equation("no Picard image".into()))
    }

    fn residual(&mut self, x: &[f64], _: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        // The history m * 1 is a term of its own, as a time step has it, so the difference is rounded.
        Ok(vec![
            self.m / 3.0 * x[0] * 3.0 - self.m + x[0] + x[0].powi(3) - 2.5,
        ])
    }

    fn rhs_norm(&mut self, _: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(Some(2.5))
    }

    fn operator_norm(&mut self, state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(state.payload.filter(|_| self.states_norm))
    }

    fn tangent(&mut self, _: &[f64], state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        Ok(state.payload)
    }

    fn solve_system(&mut self, k: &f64, r: &[f64]) -> Result<Vec<f64>, NonlinearError> {
        Ok(vec![r[0] / k])
    }
}

/// [`Stored`] solved to the relative residual `bar` in at most `max_iter` steps.
fn stored(m: f64, states_norm: bool, bar: f64, max_iter: usize) -> ResultOf<Stored> {
    let options = SolveOptions {
        convergence: Residual,
        rtol_energy_pct: 100.0 * bar,
        ..opts(max_iter)
    };
    NewtonStrategy::default()
        .solve(&mut Stored { m, states_norm }, &options)
        .unwrap()
}

#[test]
fn a_bar_below_the_floor_ends_there_in_a_few_steps_and_says_so() {
    let at_floor = stored(1e9, true, 1e-300, 100);
    assert_eq!(
        at_floor.ending,
        Ending::RoundingFloor,
        "{}",
        at_floor.outcome()
    );
    assert!(at_floor.converged() && at_floor.iterations <= 4);
    assert!((at_floor.x[0] - (1.0 + 0.5 / 1e9)).abs() < 1e-15);
    // The report says how far above its bar the answer may stand.
    let (last, floor) = (at_floor.last.unwrap(), at_floor.floor.unwrap());
    assert_eq!(last.judged, Judged::Residual);
    assert!(!last.met() && last.value <= floor, "{last}, floor {floor}");
    assert!((floor / (16.0 * f64::EPSILON * 1e9 / 2.5) - 1.0).abs() < 1e-6);
    let said = at_floor.outcome();
    assert!(
        said.contains("rounding floor") && said.contains("against a bar"),
        "{said}"
    );
}

#[test]
fn a_bar_above_the_floor_is_met_and_says_so() {
    for states_norm in [true, false] {
        let met = stored(1.0, states_norm, 1e-6, 100);
        assert_eq!(met.ending, Ending::BarMet, "{}", met.outcome());
        assert_eq!(met.floor, None);
    }
    // Too few steps end at the limit, not at a floor.
    let cut = stored(1.0, true, 1e-14, 1);
    assert_eq!(cut.ending, Ending::StepLimit, "{}", cut.outcome());
}

#[test]
fn without_an_operator_norm_no_floor_is_known() {
    let blind = stored(1e9, false, 1e-300, 100);
    assert_ne!(blind.ending, Ending::RoundingFloor);
    assert_eq!(blind.floor, None);
}
