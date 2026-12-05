//! First derivatives for BDF orders three through five on an accepted, possibly uneven grid.

use super::{
    check_dt, check_len, start_first_order, IntegratorError, IntegratorState, StepForm,
    TimeIntegrator,
};
use crate::weights::DerivativeWeights;
use std::iter;

const MAX_ORDER: usize = 5;

/// Backward differentiation formulas of orders three, four, and five.
///
/// `prepare` uses the highest order the accepted history supports, up to the selected order.
/// This startup supplies a step but not a high-order initial trajectory: a driver requiring the
/// selected convergence order from the initial condition must supply sufficiently accurate seeds.
/// These formulas are not unconditionally stable; the driver owns step and order selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighOrderBdf {
    /// Third-order BDF.
    Third,
    /// Fourth-order BDF.
    Fourth,
    /// Fifth-order BDF.
    Fifth,
}

impl TimeIntegrator for HighOrderBdf {
    fn name(&self) -> &'static str {
        match self {
            Self::Third => "bdf3",
            Self::Fourth => "bdf4",
            Self::Fifth => "bdf5",
        }
    }

    fn order(&self) -> u8 {
        match self {
            Self::Third => 3,
            Self::Fourth => 4,
            Self::Fifth => 5,
        }
    }

    fn weights(&self, dt: f64) -> Result<DerivativeWeights, IntegratorError> {
        let steps = [dt; MAX_ORDER - 1];
        let prior = &steps[..usize::from(self.order()) - 1];
        Ok(DerivativeWeights::real(
            1.0,
            coefficients(dt, prior)?[0],
            0.0,
        ))
    }

    fn start(
        &self,
        u0: Vec<f64>,
        t0: f64,
        _v0: Option<Vec<f64>>,
        _a0: Option<Vec<f64>>,
    ) -> Result<IntegratorState, IntegratorError> {
        check_time(t0)?;
        check_sample(&u0)?;
        Ok(start_first_order(u0, t0))
    }

    fn prepare(
        &self,
        state: &IntegratorState,
        dt: f64,
        t_new: f64,
    ) -> Result<StepForm, IntegratorError> {
        check_step_clock(state.t, dt, t_new)?;
        let latest = state.us.last().ok_or(IntegratorError::EmptyBdfHistory)?;
        let order = usize::from(self.order()).min(state.us.len());
        let prior = history_steps(state, order)?;
        let weights = coefficients(dt, prior)?;
        let mut h_dot = vec![0.0; latest.len()];
        for (weight, old) in weights[1..=order].iter().zip(state.us.iter().rev()) {
            check_len(latest, old)?;
            for (offset, value) in h_dot.iter_mut().zip(old) {
                *offset += weight * value;
            }
        }
        for (component, offset) in h_dot.iter_mut().enumerate() {
            if !offset.is_finite() {
                *offset = finite_history_offset(&weights[1..=order], &state.us, component)?;
            }
        }
        Ok(StepForm {
            weights: DerivativeWeights::real(1.0, weights[0], 0.0),
            h_u: vec![0.0; latest.len()],
            h_dot,
            h_ddot: vec![0.0; latest.len()],
            t_eval: t_new,
        })
    }

    fn advance(
        &self,
        state: &IntegratorState,
        u_new: Vec<f64>,
        dt: f64,
        t_new: f64,
    ) -> Result<IntegratorState, IntegratorError> {
        check_step_clock(state.t, dt, t_new)?;
        let latest = state.us.last().ok_or(IntegratorError::EmptyBdfHistory)?;
        check_len(latest, &u_new)?;
        check_sample(&u_new)?;
        let capacity = usize::from(self.order());
        let prior = history_steps(state, capacity.min(state.us.len()))?;
        // Never publish a checkpoint for a step whose derivative cannot be formed.
        coefficients(dt, prior)?;
        let retained = tail(&state.us, capacity - 1);
        for old in retained {
            check_len(latest, old)?;
            check_sample(old)?;
        }
        Ok(IntegratorState {
            us: retained.iter().cloned().chain(iter::once(u_new)).collect(),
            t: t_new,
            v: None,
            a: None,
            steps: tail(prior, capacity - 2)
                .iter()
                .copied()
                .chain(iter::once(dt))
                .collect(),
        })
    }
}

fn check_time(time: f64) -> Result<(), IntegratorError> {
    if !time.is_finite() {
        return Err(IntegratorError::NonfiniteBdfTime { time });
    }
    Ok(())
}

fn history_steps(state: &IntegratorState, order: usize) -> Result<&[f64], IntegratorError> {
    let needed = order - 1;
    let available = state.steps.len();
    if available < needed {
        return Err(IntegratorError::MissingBdfHistory { needed, available });
    }
    Ok(tail(&state.steps, needed))
}

fn check_step_clock(previous: f64, dt: f64, next: f64) -> Result<(), IntegratorError> {
    check_time(previous)?;
    check_time(next)?;
    check_dt(dt)?;
    if next <= previous {
        return Err(IntegratorError::NonIncreasingBdfTime { previous, next });
    }
    Ok(())
}

fn check_sample(sample: &[f64]) -> Result<(), IntegratorError> {
    if let Some(component) = sample.iter().position(|value| !value.is_finite()) {
        return Err(IntegratorError::NonfiniteBdfHistory { component });
    }
    Ok(())
}

fn tail<T>(items: &[T], count: usize) -> &[T] {
    &items[items.len().saturating_sub(count)..]
}

fn power_of_two(exponent: i32) -> f64 {
    if exponent < -1074 {
        0.0
    } else if exponent < -1022 {
        f64::from_bits(1 << (exponent + 1074))
    } else {
        debug_assert!(exponent <= 1023);
        f64::from_bits(u64::try_from(exponent + 1023).expect("normal exponent") << 52)
    }
}

// A finite nonzero input as fraction * 2^exponent, with 1 <= |fraction| < 2.
fn binary_parts(value: f64) -> (f64, i32) {
    let (value, adjustment) = if value.abs() < f64::MIN_POSITIVE {
        (value * power_of_two(52), -52)
    } else {
        (value, 0)
    };
    let bits = value.to_bits();
    let exponent_bits = 0x7ff_u64 << 52;
    let exponent = i32::try_from((bits & exponent_bits) >> 52).expect("binary exponent");
    let fraction = f64::from_bits((bits & !exponent_bits) | (1023_u64 << 52));
    (fraction, exponent - 1023 + adjustment)
}

// Only the exceptional path: hold terms outside the f64 exponent range until the leading terms
// combine. Distinct exponents avoid erasing a small survivor before oversized terms cancel.
fn finite_history_offset(
    weights: &[f64],
    history: &[Vec<f64>],
    component: usize,
) -> Result<f64, IntegratorError> {
    let refusal = IntegratorError::NonfiniteBdfHistory { component };
    let mut terms = [(0.0, 0); MAX_ORDER];
    for ((term, &weight), old) in terms.iter_mut().zip(weights).zip(history.iter().rev()) {
        let value = old[component];
        if !value.is_finite() {
            return Err(refusal);
        }
        if value != 0.0 {
            let (value, value_exponent) = binary_parts(value);
            let (weight, weight_exponent) = binary_parts(weight);
            let (fraction, adjustment) = binary_parts(value * weight);
            *term = (fraction, value_exponent + weight_exponent + adjustment);
        }
    }
    terms.sort_unstable_by_key(|term| std::cmp::Reverse(term.1));
    let (mut sum, mut exponent) = (0.0, 0);
    for (term, term_exponent) in terms.into_iter().filter(|(term, _)| *term != 0.0) {
        if sum == 0.0 {
            (sum, exponent) = (term, term_exponent);
            continue;
        }
        let common = exponent.max(term_exponent);
        let combined =
            sum * power_of_two(exponent - common) + term * power_of_two(term_exponent - common);
        if combined == 0.0 {
            sum = 0.0;
        } else {
            let (fraction, adjustment) = binary_parts(combined);
            (sum, exponent) = (fraction, common + adjustment);
        }
    }
    if sum == 0.0 {
        return Ok(sum);
    }
    if exponent > 1023 {
        return Err(refusal);
    }
    let offset = if exponent < -1074 {
        (sum * power_of_two(exponent + 1074)) * f64::from_bits(1)
    } else {
        sum * power_of_two(exponent)
    };
    if offset.is_finite() {
        Ok(offset)
    } else {
        Err(refusal)
    }
}

/// Differentiate the Lagrange interpolant at its newest node. Normalizing by `dt` avoids
/// cancellation from absolute clock values; `r[i]` is the positive distance of past node `i`
/// from the new node in current-step units. Output is newest first, in inverse time units.
fn coefficients(dt: f64, past_steps: &[f64]) -> Result<[f64; MAX_ORDER + 1], IntegratorError> {
    check_dt(dt)?;
    let order = past_steps.len() + 1;
    let mut distances = [1.0; MAX_ORDER];
    let mut back = 1.0;
    for (gap, distance) in past_steps.iter().rev().zip(&mut distances[1..order]) {
        check_dt(*gap)?;
        let next = back + gap / dt;
        if !next.is_finite() || next <= back {
            return Err(IntegratorError::DegenerateBdfGrid { dt });
        }
        *distance = next;
        back = next;
    }

    let distances = &distances[..order];
    let mut weights = [0.0; MAX_ORDER + 1];
    weights[0] = distances.iter().map(|r| r.recip()).sum::<f64>() / dt;
    for (i, &r) in distances.iter().enumerate() {
        // The past basis has one zero factor at the evaluation node. Differentiate that
        // factor, -1/r, and evaluate every other factor at zero.
        let mut weight = -r.recip();
        for (j, &other) in distances.iter().enumerate() {
            if i != j {
                weight *= other / (other - r);
            }
        }
        weights[i + 1] = weight / dt;
    }
    if weights[..=order]
        .iter()
        .any(|weight| !weight.is_finite() || *weight == 0.0)
    {
        return Err(IntegratorError::DegenerateBdfGrid { dt });
    }
    Ok(weights)
}
