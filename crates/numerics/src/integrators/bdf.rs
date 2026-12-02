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
        Ok(start_first_order(u0, t0))
    }

    fn prepare(
        &self,
        state: &IntegratorState,
        dt: f64,
        t_new: f64,
    ) -> Result<StepForm, IntegratorError> {
        let order = usize::from(self.order()).min(state.us.len());
        let latest = state.last_u();
        let needed = order - 1;
        let available = state.steps.len();
        if available < needed {
            return Err(IntegratorError::MissingBdfHistory { needed, available });
        }
        let prior = tail(&state.steps, needed);
        let weights = coefficients(dt, prior)?;
        let mut h_dot = vec![0.0; latest.len()];
        for (weight, old) in weights[1..=order].iter().zip(state.us.iter().rev()) {
            check_len(latest, old)?;
            for (offset, value) in h_dot.iter_mut().zip(old) {
                *offset += weight * value;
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
        check_dt(dt)?;
        check_len(state.last_u(), &u_new)?;
        let capacity = usize::from(self.order());
        Ok(IntegratorState {
            us: tail(&state.us, capacity - 1)
                .iter()
                .cloned()
                .chain(iter::once(u_new))
                .collect(),
            t: t_new,
            v: None,
            a: None,
            steps: tail(&state.steps, capacity - 2)
                .iter()
                .copied()
                .chain(iter::once(dt))
                .collect(),
        })
    }
}

fn tail<T>(items: &[T], count: usize) -> &[T] {
    &items[items.len().saturating_sub(count)..]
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
