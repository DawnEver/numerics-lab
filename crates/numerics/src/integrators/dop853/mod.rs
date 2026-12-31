//! Dormand–Prince 8(5,3) for an explicit first-order ODE.
//!
//! The caller supplies the initial rate; the accepted endpoint rate can seed
//! the next step. Dense output is optional because it needs three extra rates.
//! The implicit affine-weights interface does not own an RHS and is separate.

mod tableau;

use tableau::{Row, A, C, DEFECT_5, DENSE, END_RATE, ESTIMATE_3};

/// A malformed request, or a failure reported by the RHS.
#[derive(Debug)]
pub enum Dop853Error<E> {
    /// The inputs cannot define a finite integration step.
    Invalid(&'static str),
    /// The user's ODE returned an error.
    Rhs(E),
}

/// An adaptive step from `time` towards `bound`.
///
/// Widths are positive magnitudes, including when marching backwards. The
/// relative and absolute tolerances are supplied per state component.
#[derive(Clone, Copy)]
pub struct Trial<'a> {
    pub time: f64,
    pub bound: f64,
    pub proposed_width: f64,
    pub max_width: f64,
    pub state: &'a [f64],
    pub initial_rate: &'a [f64],
    pub relative: &'a [f64],
    pub absolute: &'a [f64],
}

/// The accepted state, the next width proposal, and the data for dense output.
#[derive(Debug)]
pub struct Accepted {
    pub time: f64,
    pub width: f64,
    pub next_width: f64,
    pub state: Vec<f64>,
    pub end_rate: Vec<f64>,
    start: f64,
    initial: Vec<f64>,
    rates: Vec<Vec<f64>>,
}

/// Continuous extension of one accepted step.
#[derive(Debug)]
pub struct DenseOutput {
    start: f64,
    end: f64,
    initial: Vec<f64>,
    endpoint: Vec<f64>,
    coefficients: Vec<[f64; 7]>,
}

fn finite(items: &[f64]) -> bool {
    items.iter().all(|item| item.is_finite())
}

fn validate<E>(trial: &Trial<'_>) -> Result<(), Dop853Error<E>> {
    let n = trial.state.len();
    if n == 0
        || [trial.initial_rate, trial.relative, trial.absolute]
            .iter()
            .any(|values| values.len() != n)
    {
        return Err(Dop853Error::Invalid(
            "misaligned or empty state, rate, or tolerances",
        ));
    }
    if !trial.time.is_finite()
        || !(trial.bound - trial.time).is_finite()
        || !trial.proposed_width.is_finite()
        || trial.proposed_width <= 0.0
        || !trial.max_width.is_finite()
        || trial.max_width <= 0.0
    {
        return Err(Dop853Error::Invalid(
            "non-finite clock span or nonpositive step width",
        ));
    }
    if !finite(trial.state)
        || !finite(trial.initial_rate)
        || !finite(trial.relative)
        || !finite(trial.absolute)
        || trial.relative.iter().any(|&value| value < 0.0)
        || trial.absolute.iter().any(|&value| value <= 0.0)
    {
        return Err(Dop853Error::Invalid(
            "non-finite state or rate, or invalid tolerances",
        ));
    }
    Ok(())
}

fn evaluate_rate<E>(
    rhs: &mut impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
    time: f64,
    values: &[f64],
) -> Result<Vec<f64>, Dop853Error<E>> {
    if !finite(values) {
        return Err(Dop853Error::Invalid("non-finite Runge–Kutta stage state"));
    }
    let values_rate = rhs(time, values).map_err(Dop853Error::Rhs)?;
    if values_rate.len() != values.len() || !finite(&values_rate) {
        return Err(Dop853Error::Invalid(
            "RHS returned a misaligned or non-finite rate",
        ));
    }
    Ok(values_rate)
}

fn weighted(row: Row, rates: &[Vec<f64>], component: usize) -> f64 {
    row.iter()
        .map(|&(stage, coefficient)| coefficient * rates[stage][component])
        .sum()
}

fn weighted_step(row: Row, rates: &[Vec<f64>], component: usize, width: f64) -> f64 {
    let increment = width * weighted(row, rates, component);
    if increment.is_finite() {
        return increment;
    }
    // The tableau sum can overflow before the step width or cancellation restores its
    // magnitude. Scale the rates, not the tableau. The usual arithmetic stays unchanged.
    let rate_scale = row
        .iter()
        .map(|&(stage, _)| rates[stage][component].abs())
        .fold(0.0, f64::max);
    if rate_scale == 0.0 {
        return 0.0;
    }
    let normalized = row
        .iter()
        .map(|&(stage, coefficient)| coefficient * (rates[stage][component] / rate_scale))
        .sum::<f64>();
    if width.abs() <= 1.0 {
        normalized * (width * rate_scale)
    } else {
        (normalized * rate_scale) * width
    }
}

fn stage_state(initial: &[f64], width: f64, row: Row, rates: &[Vec<f64>]) -> Vec<f64> {
    initial
        .iter()
        .enumerate()
        .map(|(i, &value)| value + weighted_step(row, rates, i, width))
        .collect()
}

fn trial_rates<E>(
    trial: &Trial<'_>,
    end: f64,
    width: f64,
    rhs: &mut impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
) -> Result<Option<Vec<Vec<f64>>>, Dop853Error<E>> {
    let mut rates = Vec::with_capacity(END_RATE + 1);
    rates.push(trial.initial_rate.to_vec());
    for (&row, &abscissa) in A[1..END_RATE].iter().zip(&C[1..END_RATE]) {
        let state = stage_state(trial.state, width, row, &rates);
        if !finite(&state) {
            return Ok(None);
        }
        let time = if abscissa >= 1.0 {
            end
        } else {
            trial.time + abscissa * width
        };
        rates.push(evaluate_rate(rhs, time, &state)?);
    }
    Ok(Some(rates))
}

#[allow(clippy::cast_precision_loss)] // A state vector cannot practically have 2^53 components.
fn scaled_defect(trial: &Trial<'_>, state: &[f64], rates: &[Vec<f64>], width: f64) -> f64 {
    let estimate = |with_width| {
        let (mut fifth, mut third) = (0.0_f64, 0.0_f64);
        for (i, (&before, &after)) in trial.state.iter().zip(state).enumerate() {
            let scale = trial.absolute[i] + trial.relative[i] * before.abs().max(after.abs());
            let reduce = |row| {
                if with_width {
                    weighted_step(row, rates, i, width)
                } else {
                    weighted(row, rates, i)
                }
            };
            let defect_5 = reduce(DEFECT_5) / scale;
            let defect_3 = (reduce(A[END_RATE]) - reduce(ESTIMATE_3)) / scale;
            fifth = fifth.hypot(defect_5);
            third = third.hypot(defect_3);
        }
        if !fifth.is_finite() || !third.is_finite() {
            return f64::INFINITY;
        }
        if fifth == 0.0 {
            return 0.0;
        }
        // Blend the embedded defects with the published 8(5,3) normalization.
        let correction = fifth / fifth.hypot(0.1 * third);
        let outer_width = if with_width { 1.0 } else { width };
        outer_width * (fifth / (state.len() as f64).sqrt()) * correction
    };
    let ordinary = estimate(false);
    if ordinary.is_finite() {
        ordinary
    } else {
        estimate(true)
    }
}

/// Take one accepted step, retrying any rejected widths. Returns `None` at
/// the bound, without calling the RHS.
///
/// # Errors
///
/// A malformed request, a clock that cannot represent a smaller trial, or
/// an RHS failure is reported without advancing the caller's state.
pub fn advance<E>(
    trial: Trial<'_>,
    mut rhs: impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
) -> Result<Option<Accepted>, Dop853Error<E>> {
    validate(&trial)?;
    let span = trial.bound - trial.time;
    if span == 0.0 {
        return Ok(None);
    }
    let mut width = trial.proposed_width.min(trial.max_width).min(span.abs());
    let mut rejected = false;
    loop {
        let mut end = if width >= span.abs() {
            trial.bound
        } else {
            trial.time + width.copysign(span)
        };
        if (end - trial.time).abs() > trial.max_width {
            end = if span.is_sign_positive() {
                end.next_down()
            } else {
                end.next_up()
            };
        }
        let actual = end - trial.time;
        if actual == 0.0 {
            return Err(Dop853Error::Invalid(
                "the clock cannot represent a DOP853 step within the allowed width",
            ));
        }
        if actual.abs() > trial.max_width {
            return Err(Dop853Error::Invalid(
                "the rounded DOP853 endpoint exceeds the maximum step width",
            ));
        }
        let mut factor = 1.0 / 3.0;
        // A trial state outside f64's range is a rejected width, not an RHS
        // error. User errors and malformed rates still propagate unchanged.
        if let Some(mut rates) = trial_rates(&trial, end, actual, &mut rhs)? {
            let state = stage_state(trial.state, actual, A[END_RATE], &rates);
            if finite(&state) {
                let error = scaled_defect(&trial, &state, &rates, actual.abs());
                if error.is_finite() {
                    factor = (0.9 * error.powf(-1.0 / 8.0)).clamp(1.0 / 3.0, 6.0);
                }
                if error <= 1.0 {
                    let end_rate = evaluate_rate(&mut rhs, end, &state)?;
                    rates.push(end_rate.clone());
                    let factor = if rejected { factor.min(1.0) } else { factor };
                    return Ok(Some(Accepted {
                        time: end,
                        width: actual,
                        next_width: (actual.abs() * factor).min(trial.max_width),
                        state,
                        end_rate,
                        start: trial.time,
                        initial: trial.state.to_vec(),
                        rates,
                    }));
                }
            }
        }
        let next = actual.abs() * factor;
        // At sub-ULP widths the rounded endpoint could otherwise repeat.
        if next >= width {
            return Err(Dop853Error::Invalid(
                "a rejected step cannot be reduced on this clock",
            ));
        }
        width = next;
        rejected = true;
    }
}

impl Accepted {
    /// Evaluate the three additional stages for seventh-order dense output.
    ///
    /// # Errors
    ///
    /// The supplied RHS can fail or return a malformed rate, or the extension's
    /// coefficients cannot be stored finitely.
    pub fn dense_output<E>(
        &self,
        mut rhs: impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
    ) -> Result<DenseOutput, Dop853Error<E>> {
        let mut rates = self.rates.clone();
        for (&row, &abscissa) in A.iter().zip(&C).skip(END_RATE + 1) {
            let state = stage_state(&self.initial, self.width, row, &rates);
            let time = self.start + abscissa * self.width;
            rates.push(evaluate_rate(&mut rhs, time, &state)?);
        }
        let coefficients = self
            .state
            .iter()
            .zip(&self.initial)
            .enumerate()
            .map(|(i, (&last, &first))| {
                let change = last - first;
                let tangent = self.width * rates[0][i];
                let end_tangent = self.width * rates[END_RATE][i];
                let curvature = 2.0 * change - end_tangent - tangent;
                let coefficients = [
                    change,
                    tangent - change,
                    if curvature.is_finite() {
                        curvature
                    } else {
                        (change - end_tangent) + (change - tangent)
                    },
                    weighted_step(DENSE[0], &rates, i, self.width),
                    weighted_step(DENSE[1], &rates, i, self.width),
                    weighted_step(DENSE[2], &rates, i, self.width),
                    weighted_step(DENSE[3], &rates, i, self.width),
                ];
                if !finite(&coefficients) {
                    return Err(Dop853Error::Invalid(
                        "non-finite DOP853 dense extension coefficient",
                    ));
                }
                Ok(coefficients)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(DenseOutput {
            start: self.start,
            end: self.time,
            initial: self.initial.clone(),
            endpoint: self.state.clone(),
            coefficients,
        })
    }
}

impl DenseOutput {
    /// Read a state at an absolute time covered by this step.
    ///
    /// # Errors
    ///
    /// A non-finite query, extrapolation outside the step, or non-finite state is refused.
    pub fn at(&self, time: f64) -> Result<Vec<f64>, &'static str> {
        if !(self.start.min(self.end)..=self.start.max(self.end)).contains(&time) {
            return Err("dense output requires a time within the accepted DOP853 step");
        }
        let offset = time - self.start;
        let span = self.end - self.start;
        if offset == 0.0 {
            return Ok(self.initial.clone());
        }
        let fraction = offset / span;
        if !(0.0..=1.0).contains(&fraction) {
            return Err("dense output requires a time within the accepted DOP853 step");
        }
        if (time - self.end) == 0.0 {
            return Ok(self.endpoint.clone());
        }
        let state: Vec<f64> =
            self.initial
                .iter()
                .zip(&self.coefficients)
                .map(|(&value, coefficients)| {
                    let increment = coefficients.iter().rev().enumerate().fold(
                        0.0,
                        |result, (i, coefficient)| {
                            let factor = if i % 2 == 0 { fraction } else { 1.0 - fraction };
                            let combined = result + coefficient;
                            if combined.is_finite() {
                                combined * factor
                            } else {
                                result.mul_add(factor, coefficient * factor)
                            }
                        },
                    );
                    value + increment
                })
                .collect();
        if !finite(&state) {
            return Err("non-finite state from the DOP853 dense extension");
        }
        Ok(state)
    }
}
