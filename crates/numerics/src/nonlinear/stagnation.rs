//! Whether an answer whose loop stagnated is a root: its declared measure taken again, at the answer itself.
//!
//! A loop also ends where its energy and its steps have settled with the declared measure still above its bar
//! ([`Ending::Stagnated`]). In a slow creep that is no root, and the loop cannot tell. [`unmet_at_stagnation`] can: it
//! measures the residual ([`relative_residual`]) and the length of one more step at the answer. A loop judged by its
//! residual has asked the rounding floor itself, after each step, and ended there by name ([`Ending::RoundingFloor`]);
//! one judged by its energy has not, so [`unmet_at_stagnation`] asks it for that one.

use super::{
    increment_ratio, norm, ConvergenceMeasure, Ending, Judged, NonlinearError, NonlinearSystem,
    Reading, ResultOf, SolveOptions, StateOf, StopReference,
};

/// A residual within this many units of rounding of `||K|| ||x|| + ||b||` is as small as the arithmetic makes it: the
/// normwise backward error of an answer that is exact but for its rounding (Rigal and Gaches; Higham, 7.1).
const ROUNDING_UNITS: f64 = 16.0;

/// The relative residual of `x`, whose assembly is `state`: its norm over the right-hand side's, not over a far seed's
/// own residual, which a residual-stopped loop accepts beside it.
///
/// Where the equation states no positive right-hand side the scale is its residual at [`NonlinearSystem::initial_guess`],
/// or `cold` where the caller has it already. A declared [`SolveOptions::stop_reference`] names its own scale: the
/// seed's residual, or `||K|| ||x||` beside the right-hand side. `None` where no scale is finite and positive.
///
/// # Errors
/// The equation's own refusal of an assembly or a norm.
pub fn relative_residual<S: NonlinearSystem>(
    system: &mut S,
    options: &SolveOptions,
    x: &[f64],
    state: &StateOf<S>,
    cold: Option<f64>,
) -> Result<Option<f64>, NonlinearError> {
    let residual = system.residual_norm(x, state)?;
    if residual == 0.0 {
        return Ok(Some(0.0));
    }
    let stated = match (options.stop_reference, &options.seed) {
        (StopReference::InitialResidual, Some(seed)) => Some(residual_at(system, seed)?),
        (StopReference::InitialResidual, None) => None,
        _ => system.rhs_norm(state)?.filter(|scale| *scale > 0.0),
    };
    let load = if let Some(scale) = stated.or(cold) {
        scale
    } else {
        let guess = system.initial_guess();
        residual_at(system, &guess)?
    };
    let scale = if options.stop_reference == StopReference::BackwardError {
        load.max(system.operator_norm(state)?.unwrap_or(0.0) * norm(x))
    } else {
        load
    };
    Ok((scale.is_finite() && scale > 0.0).then(|| residual / scale))
}

fn residual_at<S: NonlinearSystem>(system: &mut S, x: &[f64]) -> Result<f64, NonlinearError> {
    let state = system.assemble(x)?;
    system.residual_norm(x, &state)
}

/// The largest residual norm of `x` that the rounding of its own terms explains; `None` where the equation states no
/// operator norm, or no finite one, for then nobody knows.
///
/// # Errors
/// The equation's own refusal of a norm.
pub(crate) fn rounding_floor<S: NonlinearSystem>(
    system: &mut S,
    x: &[f64],
    state: &StateOf<S>,
) -> Result<Option<f64>, NonlinearError> {
    let Some(operator) = system.operator_norm(state)? else {
        return Ok(None);
    };
    let terms = operator * norm(x) + system.rhs_norm(state)?.unwrap_or(0.0);
    Ok(terms
        .is_finite()
        .then_some(ROUNDING_UNITS * f64::EPSILON * terms))
}

/// The declared measure that keeps a stagnated `result` from being a root, beside its bar; `None` where it is one, and
/// for a loop that ended in any other way.
///
/// The residual is judged against [`SolveOptions::rtol_energy_pct`], and so is the solution change, as the length of ONE
/// more step from the answer: `once` takes it, under the options it is handed (one iteration, seeded with the answer).
/// An answer at its rounding floor is a root whatever its bar: no step could bring it under. The answer is assembled
/// last, so the equation is left as the loop left it.
///
/// # Errors
/// The equation's or the strategy's own refusal of that measurement.
pub fn unmet_at_stagnation<S: NonlinearSystem>(
    system: &mut S,
    options: &SolveOptions,
    result: &ResultOf<S>,
    once: impl FnOnce(&mut S, &SolveOptions) -> Result<ResultOf<S>, NonlinearError>,
) -> Result<Option<Reading>, NonlinearError> {
    if result.ending != Ending::Stagnated {
        return Ok(None);
    }
    let x = &result.x;
    let bar = options.rtol_energy_pct / 100.0;
    let state = system.assemble(x)?;
    if let Some(floor) = rounding_floor(system, x, &state)? {
        if system.residual_norm(x, &state)? <= floor {
            return Ok(None);
        }
    }
    let mut readings = Vec::with_capacity(2);
    if options.convergence != ConvergenceMeasure::SolutionChange {
        // No scale is no measurement, so it cannot admit the answer either.
        let value = relative_residual(system, options, x, &state, None)?.unwrap_or(f64::INFINITY);
        readings.push(Reading {
            judged: Judged::Residual,
            value,
            bar,
        });
    }
    if options.convergence != ConvergenceMeasure::Residual {
        let one_step = SolveOptions {
            max_iter: 1,
            seed: Some(x.clone()),
            ..options.clone()
        };
        let next = once(system, &one_step)?.x;
        readings.push(Reading {
            judged: Judged::SolutionChange,
            value: increment_ratio(x, &next),
            bar,
        });
    }
    system.assemble(x)?;
    Ok(readings.into_iter().find(|reading| !reading.met()))
}
