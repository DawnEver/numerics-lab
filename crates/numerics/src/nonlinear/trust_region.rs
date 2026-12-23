//! Trust-region primitives: the agreement ratio, the radius update, and the dogleg step.
//!
//! The model is `m(p) = g . p + 1/2 p . B p` inside `||p|| <= radius`. [`dogleg_point`] is the ONE dogleg
//! path: [`dogleg`] reaches it from a model (`B` applied by the caller), and the least-squares
//! `super::least_squares::dogleg_step` from a Jacobian. `numerics_lab.trust_region` is the Python door.

use std::fmt;

use super::newton::dot;
use super::norm;

/// `rho = actual / predicted`; a non-positive (or undefined) prediction is no model at all and reads `-inf`.
#[must_use]
pub fn agreement(actual_reduction: f64, predicted_reduction: f64) -> f64 {
    if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else {
        f64::NEG_INFINITY
    }
}

/// The thresholds and factors of [`update_radius`] (Nocedal and Wright, Algorithm 4.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiusRule {
    /// The radius never grows past this.
    pub max_radius: f64,
    /// An agreement below this shrinks the radius; default `0.25`.
    pub poor: f64,
    /// An agreement above this, with the step on the boundary, grows it; default `0.75`.
    pub good: f64,
    /// A poor step's radius is `shrink * step_norm`; default `0.25`.
    pub shrink: f64,
    /// A good boundary step's radius is `min(grow * radius, max_radius)`; default `2`.
    pub grow: f64,
}

impl RadiusRule {
    /// Nocedal and Wright's thresholds and factors under the ceiling `max_radius`.
    #[must_use]
    pub const fn new(max_radius: f64) -> Self {
        Self {
            max_radius,
            poor: 0.25,
            good: 0.75,
            shrink: 0.25,
            grow: 2.0,
        }
    }
}

/// A trust-region primitive refused; the message names the cause and what to pass instead.
#[derive(Debug, Clone, PartialEq)]
pub enum TrustRegionError<E> {
    /// The agreement thresholds are not ordered `0 < poor < good < 1`.
    Thresholds { poor: f64, good: f64 },
    /// The dogleg's model is not positive definite along the gradient: `g . B g <= 0`.
    NotPositiveDefinite { curvature: f64 },
    /// The caller's `B` product refused.
    Evaluation(E),
}

impl<E: fmt::Display> fmt::Display for TrustRegionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Thresholds { poor, good } => write!(
                f,
                "the agreement thresholds must satisfy 0 < poor < good < 1, got {poor}, {good}; \
                 pass ordered ones"
            ),
            Self::NotPositiveDefinite { curvature } => write!(
                f,
                "dogleg needs a positive definite model; g . B g = {curvature} <= 0 -- use a \
                 trust-region step that handles indefinite curvature (steihaug_cg)"
            ),
            Self::Evaluation(error) => write!(f, "the model product refused: {error}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for TrustRegionError<E> {}

/// The next radius (Nocedal and Wright, Algorithm 4.1).
///
/// `rho < poor` shrinks to `shrink * step_norm`; `rho > good` with the step ON the boundary grows to
/// `min(grow * radius, max_radius)`; otherwise the radius is kept. Whether to ACCEPT the step is the
/// caller's separate decision (usually `rho > eta` for a small `eta`).
///
/// # Errors
/// [`TrustRegionError::Thresholds`] unless `0 < poor < good < 1`.
pub fn update_radius(
    radius: f64,
    rho: f64,
    step_norm: f64,
    rule: &RadiusRule,
) -> Result<f64, TrustRegionError<std::convert::Infallible>> {
    let RadiusRule {
        max_radius,
        poor,
        good,
        shrink,
        grow,
    } = *rule;
    let ordered = 0.0 < poor && poor < good && good < 1.0;
    if !ordered {
        return Err(TrustRegionError::Thresholds { poor, good });
    }
    Ok(if rho < poor {
        shrink * step_norm
    } else if rho > good && step_norm >= (1.0 - 1e-12) * radius {
        (grow * radius).min(max_radius)
    } else {
        radius
    })
}

/// The dogleg point within `region`: the full (Newton or Gauss-Newton) step when it fits, the steepest-descent
/// step to the boundary when the Cauchy point does not fit, else the boundary crossing of the leg from `cauchy`
/// to `full_step`. No room to move (`region <= 0`) or no gradient is the zero step, which a caller reads as a
/// stall.
#[must_use]
pub fn dogleg_point(full_step: &[f64], cauchy: &[f64], gradient: &[f64], region: f64) -> Vec<f64> {
    if norm(full_step) <= region {
        return full_step.to_vec();
    }
    let gradient_norm = norm(gradient);
    if region <= 0.0 || gradient_norm == 0.0 {
        return vec![0.0; full_step.len()];
    }
    if norm(cauchy) >= region {
        return gradient
            .iter()
            .map(|c| -region * c / gradient_norm)
            .collect();
    }
    let leg: Vec<f64> = full_step
        .iter()
        .zip(cauchy)
        .map(|(full, sd)| full - sd)
        .collect();
    let (quadratic, linear, constant) = (
        dot(&leg, &leg),
        2.0 * dot(cauchy, &leg),
        dot(cauchy, cauchy) - region * region,
    );
    let beta = (-linear
        + (linear * linear - 4.0 * quadratic * constant)
            .max(0.0)
            .sqrt())
        / (2.0 * quadratic);
    cauchy
        .iter()
        .zip(&leg)
        .map(|(c, l)| c + beta * l)
        .collect()
}

/// The dogleg step of a POSITIVE DEFINITE model: Newton inside the ball, else the path through the Cauchy point.
///
/// `newton_step` is `-B^{-1} g`, solved by the caller (the factorization is its choice); `hessian_apply` is
/// `v -> B v`, called once, and only when the Newton step does not fit. The path runs from `0` to the
/// unconstrained Cauchy point `-(g.g / g.Bg) g` and on to the Newton step; the step is where it leaves the
/// ball ([`dogleg_point`]).
///
/// # Errors
/// [`TrustRegionError::NotPositiveDefinite`] when `g . B g <= 0`, and [`TrustRegionError::Evaluation`] with
/// `hessian_apply`'s own error.
pub fn dogleg<E>(
    gradient: &[f64],
    hessian_apply: impl FnOnce(&[f64]) -> Result<Vec<f64>, E>,
    newton_step: &[f64],
    radius: f64,
) -> Result<Vec<f64>, TrustRegionError<E>> {
    if norm(newton_step) <= radius {
        return Ok(newton_step.to_vec());
    }
    let gg = dot(gradient, gradient);
    if gg == 0.0 {
        return Ok(vec![0.0; gradient.len()]);
    }
    let curvature = dot(
        gradient,
        &hessian_apply(gradient).map_err(TrustRegionError::Evaluation)?,
    );
    if curvature.is_nan() || curvature <= 0.0 {
        return Err(TrustRegionError::NotPositiveDefinite { curvature });
    }
    let cauchy: Vec<f64> = gradient.iter().map(|g| -(gg / curvature) * g).collect();
    Ok(dogleg_point(newton_step, &cauchy, gradient, radius))
}

#[cfg(test)]
#[path = "tests/trust_region.rs"]
mod tests;
