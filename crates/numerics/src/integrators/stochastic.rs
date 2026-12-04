//! Itô steps driven by supplied Wiener increments, with no sampling or seed policy.

use std::fmt;

/// Inputs or coefficients that did not define a finite stochastic step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError<E> {
    /// The clock, increments, or coefficient shapes were invalid.
    Invalid(&'static str),
    /// The supplied coefficient evaluator refused.
    Coefficients(E),
}

impl<E: fmt::Display> fmt::Display for StepError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => formatter.write_str(reason),
            Self::Coefficients(error) => {
                write!(formatter, "evaluate the Itô coefficients: {error}")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for StepError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Coefficients(error) => Some(error),
            Self::Invalid(_) => None,
        }
    }
}

/// Drift and diffusion evaluated at the left endpoint. Diffusion is state-major:
/// `diffusion[i][k]` maps Wiener channel `k` to state component `i`.
pub struct Coefficients {
    pub drift: Vec<f64>,
    pub diffusion: Vec<Vec<f64>>,
}

/// A replayable interval. Wiener increments correspond to this exact interval.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    pub start: f64,
    pub end: f64,
    pub state: &'a [f64],
    pub increments: &'a [f64],
}

fn finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Replay a full recorded path or a restart slice; the output includes the initial state.
///
/// `advance` receives the interval index, so it can read the matching recorded iterated
/// integrals for Milstein. It never receives RNG state. The complete clock and Wiener
/// channel grid are checked before the first coefficient evaluation.
///
/// # Errors
/// Refuses malformed paths, a step refusal, or an output that changes shape or is not finite.
pub fn replay<E>(
    times: &[f64],
    increments: &[Vec<f64>],
    initial: Vec<f64>,
    mut advance: impl FnMut(usize, Step<'_>) -> Result<Vec<f64>, StepError<E>>,
) -> Result<Vec<Vec<f64>>, StepError<E>> {
    let Some(&start) = times.first() else {
        return Err(StepError::Invalid(
            "supply at least one time for the replay",
        ));
    };
    if !start.is_finite()
        || initial.is_empty()
        || !finite(&initial)
        || times.len() - 1 != increments.len()
        || times.windows(2).any(|t| {
            let dt = t[1] - t[0];
            !dt.is_finite() || dt <= 0.0
        })
    {
        return Err(StepError::Invalid("supply a finite initial state and increasing times with one increment row per interval"));
    }
    if increments.first().is_some_and(|first| {
        first.is_empty()
            || increments
                .iter()
                .any(|row| row.len() != first.len() || !finite(row))
    }) {
        return Err(StepError::Invalid(
            "replay needs the same finite Wiener channels on every interval",
        ));
    }
    let dimension = initial.len();
    let mut states = Vec::with_capacity(times.len());
    states.push(initial);
    for (i, (clock, increments)) in times.windows(2).zip(increments).enumerate() {
        let next = advance(
            i,
            Step {
                start: clock[0],
                end: clock[1],
                state: &states[i],
                increments,
            },
        )?;
        if next.len() != dimension || !finite(&next) {
            return Err(StepError::Invalid(
                "a replay step must return a finite state with the original shape",
            ));
        }
        states.push(next);
    }
    Ok(states)
}

fn width<E>(step: Step<'_>) -> Result<f64, StepError<E>> {
    let dt = step.end - step.start;
    if dt.is_finite()
        && dt > 0.0
        && !step.state.is_empty()
        && finite(step.state)
        && !step.increments.is_empty()
        && finite(step.increments)
    {
        Ok(dt)
    } else {
        Err(StepError::Invalid(
            "supply a finite increasing clock, state, and Wiener increments",
        ))
    }
}

fn update<E>(
    step: Step<'_>,
    dt: f64,
    coefficients: Coefficients,
    correction: impl Fn(usize) -> f64,
) -> Result<Vec<f64>, StepError<E>> {
    if coefficients.drift.len() != step.state.len()
        || coefficients.diffusion.len() != step.state.len()
        || !finite(&coefficients.drift)
        || coefficients
            .diffusion
            .iter()
            .any(|row| row.len() != step.increments.len() || !finite(row))
    {
        return Err(StepError::Invalid(
            "supply finite Itô coefficients in state and Wiener-channel order",
        ));
    }
    let next: Vec<_> = step
        .state
        .iter()
        .zip(coefficients.drift)
        .zip(coefficients.diffusion)
        .enumerate()
        .map(|(i, ((&state, drift), diffusion))| {
            let noise = diffusion
                .iter()
                .zip(step.increments)
                .map(|(b, dw)| b * dw)
                .sum::<f64>();
            drift.mul_add(dt, state) + noise + correction(i)
        })
        .collect();
    if finite(&next) {
        Ok(next)
    } else {
        Err(StepError::Invalid(
            "the Itô step produced a non-finite state; rescale or refine the supplied path",
        ))
    }
}

/// Advance one Euler–Maruyama step with any number of Wiener channels.
///
/// # Errors
/// Refuses invalid inputs or coefficients, evaluator failure, or a nonfinite result.
pub fn euler_maruyama<E>(
    step: Step<'_>,
    evaluate: impl FnOnce(f64, &[f64]) -> Result<Coefficients, E>,
) -> Result<Vec<f64>, StepError<E>> {
    let dt = width(step)?;
    let coefficients = evaluate(step.start, step.state).map_err(StepError::Coefficients)?;
    update(step, dt, coefficients, |_| 0.0)
}

/// Advance one Milstein step for a single Wiener driver and any state dimension.
///
/// The evaluator returns coefficients and the directional derivative `(Db)b` of the
/// sole diffusion column. This requires no extra random inputs: the Itô iterated
/// integral is `(ΔW² - dt)/2`. For multiple channels use [`milstein_with_integrals`];
/// Euler–Maruyama is available when only increments exist.
///
/// # Errors
/// Refuses additional channels, invalid inputs or coefficients, evaluator failure, or a nonfinite result.
pub fn milstein<E>(
    step: Step<'_>,
    evaluate: impl FnOnce(f64, &[f64]) -> Result<(Coefficients, Vec<f64>), E>,
) -> Result<Vec<f64>, StepError<E>> {
    let dt = width(step)?;
    let &[dw] = step.increments else {
        return Err(StepError::Invalid("multidriver Milstein needs iterated Itô integrals; use milstein_with_integrals or choose Euler–Maruyama for increments only"));
    };
    let (coefficients, directional) =
        evaluate(step.start, step.state).map_err(StepError::Coefficients)?;
    if directional.len() != step.state.len() || !finite(&directional) {
        return Err(StepError::Invalid(
            "supply a finite (Db)b component for each state variable",
        ));
    }
    let integral = (0.5 * dw).mul_add(dw, -0.5 * dt);
    update(step, dt, coefficients, |i| {
        if directional[i] == 0.0 {
            0.0
        } else {
            directional[i] * integral
        }
    })
}

/// Advance one Milstein step with recorded iterated Itô integrals for all driver pairs.
///
/// With `m` drivers the entry `j*m + k` of `integrals` is
/// `I[j,k] = ∫ (W_j(s) - W_j(start)) dW_k(s)` over the step. The evaluator returns
/// one directional derivative row per state coordinate, in that same pair order:
/// `directional[i][j*m+k]` is coordinate `i` of `D b_k · b_j`.
/// Cross integrals are supplied, never estimated from the Wiener increments. The caller
/// owns the integrity of the recorded path (including its diagonal and pair identities).
///
/// # Errors
/// Refuses a misaligned or nonfinite path or coefficient array, evaluator failure, or a nonfinite state.
pub fn milstein_with_integrals<E>(
    step: Step<'_>,
    integrals: &[f64],
    evaluate: impl FnOnce(f64, &[f64]) -> Result<(Coefficients, Vec<Vec<f64>>), E>,
) -> Result<Vec<f64>, StepError<E>> {
    let dt = width(step)?;
    let channels = step.increments.len();
    if channels.checked_mul(channels) != Some(integrals.len()) || !finite(integrals) {
        return Err(StepError::Invalid(
            "supply one finite iterated Itô integral per ordered Wiener pair",
        ));
    }
    let (coefficients, directional) =
        evaluate(step.start, step.state).map_err(StepError::Coefficients)?;
    if directional.len() != step.state.len()
        || directional
            .iter()
            .any(|row| row.len() != integrals.len() || !finite(row))
    {
        return Err(StepError::Invalid(
            "supply finite diffusion directional derivatives in state and ordered Wiener-pair order",
        ));
    }
    update(step, dt, coefficients, |i| {
        directional[i]
            .iter()
            .zip(integrals)
            .map(|(d, integral)| d * integral)
            .sum()
    })
}
