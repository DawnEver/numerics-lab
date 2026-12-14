//! Shifted-Hessian Newton for a scalar objective with Armijo acceptance.
//!
//! Unlike residual Newton, a trial is judged by the objective, not by the gradient norm. The
//! caller supplies objective derivatives and decides which trial points lie in its domain.

use crate::dense;

/// Policy for the decrement, diagonal shift and Armijo backtracking.
#[derive(Clone, Copy, Debug)]
pub struct Controls {
    /// Stop at a predicted decrement no greater than this times `max(abs(objective), 1)`.
    pub relative_tolerance: f64,
    /// Maximum accepted steps. A zero budget returns the initial point without evaluation.
    pub max_iterations: usize,
    /// First positive diagonal shift in units of the mean absolute Hessian diagonal.
    pub initial_relative_shift: f64,
    /// Largest diagonal shift in the same units.
    pub maximum_relative_shift: f64,
    /// Multiplier on a positive shift after it fails to produce descent.
    pub shift_growth: f64,
    /// Fraction of the directional decrease required by Armijo, strictly between zero and one.
    pub armijo: f64,
    /// Multiplier after a rejected trial, strictly between zero and one.
    pub step_shrink: f64,
    /// Exclusive lower bound on trial step lengths, strictly between zero and one.
    pub minimum_step: f64,
}

impl Controls {
    fn invalid(self) -> Option<&'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let fraction = |x: f64| x > 0.0 && x < 1.0;
        [
            (
                "relative_tolerance",
                self.relative_tolerance.is_finite() && self.relative_tolerance >= 0.0,
            ),
            (
                "initial_relative_shift",
                positive(self.initial_relative_shift),
            ),
            (
                "maximum_relative_shift",
                positive(self.maximum_relative_shift)
                    && self.maximum_relative_shift >= self.initial_relative_shift,
            ),
            (
                "shift_growth",
                self.shift_growth.is_finite() && self.shift_growth > 1.0,
            ),
            ("armijo", fraction(self.armijo)),
            ("step_shrink", fraction(self.step_shrink)),
            ("minimum_step", fraction(self.minimum_step)),
        ]
        .into_iter()
        .find_map(|(name, valid)| (!valid).then_some(name))
    }
}

/// The objective and its first and second derivatives at an accepted point.
#[derive(Debug)]
pub struct Evaluation {
    /// Scalar objective.
    pub value: f64,
    /// Gradient with one entry per coordinate.
    pub gradient: Vec<f64>,
    /// Square Hessian in row-major order.
    pub hessian: Vec<f64>,
}

/// Why the iteration returned its last valid point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Zero gradient or an objective-scaled Newton decrement within tolerance.
    Converged,
    /// No finite descent direction was found within the diagonal-shift bound.
    DescentLimit,
    /// No admissible Armijo step was found above the step-length bound.
    BacktrackLimit,
    /// The budget was spent without another convergence evaluation.
    IterationLimit,
}

/// Last valid iterate, number of accepted steps, termination reason, and final optimality measures.
#[derive(Debug)]
pub struct Solution {
    /// The initial or most recently accepted point.
    pub point: Vec<f64>,
    /// Number of accepted steps.
    pub iterations: usize,
    /// Termination reason.
    pub stop: Stop,
    /// Objective-scaled half squared Newton decrement `-0.5 * g^T p / max(|f|, 1) = 0.5 * lambda^2 / max(|f|, 1)`
    /// at the last evaluated iterate where a descent direction `p` existed (`Some(0.0)` for an exact
    /// zero gradient; `None` on [`Stop::DescentLimit`] or when `max_iterations == 0`).
    pub scaled_half_decrement_sq: Option<f64>,
    /// Objective-scaled diagonal gradient energy `0.5 * ||g||^2 / (scale * max(|f|, 1))` at the last
    /// evaluated iterate (`None` only when `max_iterations == 0`).
    pub scaled_gradient_energy: Option<f64>,
}

/// A malformed policy or a failure evaluating the current iterate (not a rejected trial).
#[derive(Debug)]
pub enum Error<E> {
    /// The named policy field is invalid.
    InvalidControl(&'static str),
    /// The initial point contains a non-finite coordinate.
    NonFiniteInitialPoint,
    /// The caller could not evaluate the current point.
    Derivatives {
        /// Number of accepted steps before the evaluation.
        iteration: usize,
        /// Error reported by the caller at this point.
        source: E,
    },
    /// The derivatives do not match the point dimension.
    WrongShape {
        /// Number of accepted steps before the evaluation.
        iteration: usize,
    },
    /// The value or a derivative at the current point is not finite.
    NonFiniteEvaluation {
        /// Number of accepted steps before the evaluation.
        iteration: usize,
    },
    /// The Hessian diagonal or policy scales could not be represented.
    InvalidShiftScale {
        /// Number of accepted steps before the evaluation.
        iteration: usize,
    },
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidControl(name) => write!(f, "invalid objective Newton control: {name}"),
            Self::NonFiniteInitialPoint => f.write_str("the initial objective point is not finite"),
            Self::Derivatives { iteration, source } => {
                write!(
                    f,
                    "objective derivatives at iteration {iteration}: {source}"
                )
            }
            Self::WrongShape { iteration } => {
                write!(
                    f,
                    "objective derivatives have the wrong shape at iteration {iteration}"
                )
            }
            Self::NonFiniteEvaluation { iteration } => {
                write!(
                    f,
                    "non-finite objective or derivatives at iteration {iteration}"
                )
            }
            Self::InvalidShiftScale { iteration } => {
                write!(
                    f,
                    "the diagonal shift scale is not representable at iteration {iteration}"
                )
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Derivatives { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Minimize an objective with a shifted dense Hessian and Armijo backtracking.
///
/// The unshifted Newton direction is tried first. Singular or non-descending directions are
/// retried under a geometrically increasing diagonal shift. A trial value of `None` means the
/// trial left the caller's domain; it is rejected just like an ascent. No domain refusal changes
/// the last accepted point.
///
/// # Errors
/// Refuses invalid controls, a non-finite initial point, and missing, malformed or non-finite
/// derivatives or an unrepresentable shift scale at a current iterate.
pub fn minimize<E>(
    mut point: Vec<f64>,
    controls: Controls,
    mut derivatives: impl FnMut(&[f64]) -> Result<Evaluation, E>,
    mut trial_value: impl FnMut(&[f64]) -> Option<f64>,
) -> Result<Solution, Error<E>> {
    if let Some(name) = controls.invalid() {
        return Err(Error::InvalidControl(name));
    }
    if point.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInitialPoint);
    }
    let n = point.len();
    let mut last_half_decrement_sq: Option<f64> = None;
    let mut last_gradient_energy: Option<f64> = None;
    for iteration in 0..controls.max_iterations {
        let Evaluation {
            value,
            gradient,
            hessian,
        } = derivatives(&point).map_err(|source| Error::Derivatives { iteration, source })?;
        if gradient.len() != n || n.checked_mul(n) != Some(hessian.len()) {
            return Err(Error::WrongShape { iteration });
        }
        if !value.is_finite() || gradient.iter().chain(&hessian).any(|v| !v.is_finite()) {
            return Err(Error::NonFiniteEvaluation { iteration });
        }
        let denom = value.abs().max(1.0);
        let scale = diagonal_scale(&hessian, n);
        let grad_sq: f64 = gradient.iter().map(|g| g * g).sum();
        let gradient_energy = 0.5 * grad_sq / scale / denom;
        last_gradient_energy = Some(gradient_energy);
        if gradient.iter().all(|&g| g == 0.0) {
            return Ok(Solution {
                point,
                iterations: iteration,
                stop: Stop::Converged,
                scaled_half_decrement_sq: Some(0.0),
                scaled_gradient_energy: Some(0.0),
            });
        }
        let Some((step, slope)) = descent(&hessian, &gradient, controls)
            .map_err(|()| Error::InvalidShiftScale { iteration })?
        else {
            return Ok(Solution {
                point,
                iterations: iteration,
                stop: Stop::DescentLimit,
                scaled_half_decrement_sq: None,
                scaled_gradient_energy: last_gradient_energy,
            });
        };
        let half_decrement_sq = -0.5 * slope / denom;
        last_half_decrement_sq = Some(half_decrement_sq);
        if -0.5 * slope <= controls.relative_tolerance * denom {
            return Ok(Solution {
                point,
                iterations: iteration,
                stop: Stop::Converged,
                scaled_half_decrement_sq: last_half_decrement_sq,
                scaled_gradient_energy: last_gradient_energy,
            });
        }
        let Some(accepted) = backtrack(&point, value, &step, slope, controls, &mut trial_value)
        else {
            return Ok(Solution {
                point,
                iterations: iteration,
                stop: Stop::BacktrackLimit,
                scaled_half_decrement_sq: last_half_decrement_sq,
                scaled_gradient_energy: last_gradient_energy,
            });
        };
        point = accepted;
    }
    Ok(Solution {
        point,
        iterations: controls.max_iterations,
        stop: Stop::IterationLimit,
        scaled_half_decrement_sq: last_half_decrement_sq,
        scaled_gradient_energy: last_gradient_energy,
    })
}

fn backtrack(
    point: &[f64],
    value: f64,
    step: &[f64],
    slope: f64,
    controls: Controls,
    trial_value: &mut impl FnMut(&[f64]) -> Option<f64>,
) -> Option<Vec<f64>> {
    let mut alpha = 1.0;
    loop {
        if alpha <= controls.minimum_step {
            return None;
        }
        let trial: Vec<f64> = point.iter().zip(step).map(|(x, p)| x + alpha * p).collect();
        if trial == point {
            // A smaller step cannot move any coordinate once all have rounded back.
            return None;
        }
        if trial.iter().all(|v| v.is_finite())
            && trial_value(&trial)
                .is_some_and(|v| v.is_finite() && v <= value + controls.armijo * alpha * slope)
        {
            return Some(trial);
        }
        let next = alpha * controls.step_shrink;
        if next >= alpha {
            return None;
        }
        alpha = next;
    }
}

#[allow(clippy::cast_precision_loss)]
fn diagonal_scale(hessian: &[f64], n: usize) -> f64 {
    let diagonal = (0..n).map(|i| hessian[i * (n + 1)].abs());
    let peak = diagonal.clone().fold(0.0_f64, f64::max);
    if peak == 0.0 {
        return 1.0;
    }
    // Form the mean before restoring units: a finite mean can have an overflowing sum.
    let scale = peak * (diagonal.map(|value| value / peak).sum::<f64>() / n as f64);
    if scale == 0.0 {
        1.0
    } else {
        scale
    }
}

fn descent(
    hessian: &[f64],
    gradient: &[f64],
    controls: Controls,
) -> Result<Option<(Vec<f64>, f64)>, ()> {
    let rhs: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let n = gradient.len();
    let direction = |matrix: &[f64]| {
        let step = dense::solve(matrix, n, &rhs)?;
        let slope: f64 = gradient.iter().zip(&step).map(|(g, p)| g * p).sum();
        (slope.is_finite() && slope < 0.0).then_some((step, slope))
    };
    if let Some(step) = direction(hessian) {
        return Ok(Some(step));
    }

    let scale = diagonal_scale(hessian, n);
    let mut shift = controls.initial_relative_shift * scale;
    let cap = controls.maximum_relative_shift * scale;
    if !cap.is_finite() || shift == 0.0 {
        return Err(());
    }
    let mut shifted = hessian.to_vec();
    loop {
        for i in (0..hessian.len()).step_by(n + 1) {
            shifted[i] = hessian[i] + shift;
        }
        if let Some(step) = direction(&shifted) {
            return Ok(Some(step));
        }
        let next = (controls.shift_growth * shift).min(cap);
        if next <= shift {
            return Ok(None);
        }
        shift = next;
    }
}

#[cfg(test)]
#[path = "tests/objective.rs"]
mod tests;
