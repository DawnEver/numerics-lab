//! Convergence of a sampled quantity between two refinements, judged POINT BY POINT.
//!
//! The same quantity is sampled at the same points at a `coarse` and a `refined` refinement (what
//! is refined -- a mesh, a time step, a series order -- is the caller's). Each point's deviation is
//! `|refined - coarse| / scale`; it converged when that is within `tol`. The scale is the caller's
//! (`Some(1.0)` is the absolute form) or, by default, the peak `|refined|` (the relative form).
//!
//! The points that did not converge are DROPPED and named with their deviation, so a caller can use
//! the converged part and report the rest. A run in which every point is dropped has no converged
//! part to use and is refused, as is any input the deviation cannot be honestly computed from.

use std::fmt;

/// Per-point outcome of [`pointwise_convergence`]; `converged` and `deviation` are indexed like the
/// input, `dropped` lists the indices with `converged == false` in ascending order.
#[derive(Debug, Clone, PartialEq)]
pub struct PointwiseConvergence {
    pub converged: Vec<bool>,
    pub deviation: Vec<f64>,
    pub dropped: Vec<usize>,
}

/// Why [`pointwise_convergence`] refused; each message names the cause.
#[derive(Debug, Clone, PartialEq)]
pub enum PointwiseConvergenceError {
    LengthMismatch { coarse: usize, refined: usize },
    Empty,
    NonFinite { which: &'static str, index: usize },
    NonPositiveTolerance { tol: f64 },
    NonPositiveScale { scale: f64 },
    EveryPointDropped { n: usize },
    UnrepresentableDeviation { index: usize },
}

impl fmt::Display for PointwiseConvergenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { coarse, refined } => write!(
                f,
                "{coarse} coarse and {refined} refined samples: pointwise convergence needs the \
                 quantity sampled at the same points at both refinements"
            ),
            Self::Empty => write!(f, "no samples: there is no point to judge"),
            Self::NonFinite { which, index } => write!(
                f,
                "{which}[{index}] is not finite: its deviation cannot be computed"
            ),
            Self::NonPositiveTolerance { tol } => {
                write!(f, "tolerance {tol} is not a positive finite number")
            }
            Self::NonPositiveScale { scale } => write!(
                f,
                "scale {scale} is not a positive finite number (a given scale, or the peak \
                 |refined| when none is given); pass an explicit scale, e.g. 1.0 for the \
                 absolute form"
            ),
            Self::EveryPointDropped { n } => write!(
                f,
                "every one of the {n} points deviates beyond the tolerance between the two \
                 refinements: nothing converged"
            ),
            Self::UnrepresentableDeviation { index } => write!(
                f,
                "point {index}: |refined - coarse| / scale is not representable as a finite f64                  even with the terms scaled first; pass a larger scale"
            ),
        }
    }
}

impl std::error::Error for PointwiseConvergenceError {}

/// Judge `refined` against `coarse` point by point at tolerance `tol` and normalization `scale`
/// (`None` = peak `|refined|`).
///
/// # Errors
/// Mismatched or empty input, a non-finite sample, a tolerance or scale that is not positive and
/// finite, or every point dropped.
pub fn pointwise_convergence(
    coarse: &[f64],
    refined: &[f64],
    tol: f64,
    scale: Option<f64>,
) -> Result<PointwiseConvergence, PointwiseConvergenceError> {
    use PointwiseConvergenceError as E;
    if coarse.len() != refined.len() {
        return Err(E::LengthMismatch {
            coarse: coarse.len(),
            refined: refined.len(),
        });
    }
    if coarse.is_empty() {
        return Err(E::Empty);
    }
    for (which, values) in [("coarse", coarse), ("refined", refined)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(E::NonFinite { which, index });
        }
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(E::NonPositiveTolerance { tol });
    }
    let scale = scale.unwrap_or_else(|| refined.iter().fold(0.0_f64, |m, v| m.max(v.abs())));
    if !(scale.is_finite() && scale > 0.0) {
        return Err(E::NonPositiveScale { scale });
    }
    let deviation = coarse
        .iter()
        .zip(refined)
        .enumerate()
        .map(|(index, (&c, &r))| deviation_at(c, r, scale, index))
        .collect::<Result<Vec<f64>, _>>()?;
    let converged: Vec<bool> = deviation.iter().map(|&d| d <= tol).collect();
    let dropped: Vec<usize> = converged
        .iter()
        .enumerate()
        .filter(|(_, &c)| !c)
        .map(|(i, _)| i)
        .collect();
    if dropped.len() == coarse.len() {
        return Err(E::EveryPointDropped { n: coarse.len() });
    }
    Ok(PointwiseConvergence {
        converged,
        deviation,
        dropped,
    })
}

/// `|r - c| / scale` at point `index`: the direct form while the subtraction is finite; when it
/// overflows (finite terms of opposite sign near the f64 limit), the terms are scaled first.
fn deviation_at(
    c: f64,
    r: f64,
    scale: f64,
    index: usize,
) -> Result<f64, PointwiseConvergenceError> {
    let difference = r - c;
    let deviation = if difference.is_finite() {
        difference.abs() / scale
    } else {
        (r / scale - c / scale).abs()
    };
    if deviation.is_finite() {
        Ok(deviation)
    } else {
        Err(PointwiseConvergenceError::UnrepresentableDeviation { index })
    }
}

#[cfg(test)]
mod tests;
