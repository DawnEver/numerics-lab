//! The strong-Wolfe line search along a given direction (Nocedal and Wright, Algorithms 3.5 and 3.6).
//!
//! The search asks only for the function along the ray and its derivative, `phi(a)` and `phi'(a)`;
//! it never knows what the objective, the point or the direction are. [`super::lbfgs::minimize`] is
//! a caller, not the owner; `numerics_lab.line_search.strong_wolfe` is its Python door.

use std::fmt;

/// The search's constants, first trial and budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WolfeControls {
    /// The sufficient-decrease (Armijo) constant, `0 < c1 < c2`.
    pub c1: f64,
    /// The curvature constant, `c1 < c2 < 1`.
    pub c2: f64,
    /// The first trial step.
    pub step: f64,
    /// The largest step the bracketing may try; one reached still falling is returned capped.
    pub max_step: f64,
    /// The most `phi` evaluations the search may spend.
    pub max_evaluations: usize,
}

impl Default for WolfeControls {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            c2: 0.9,
            step: 1.0,
            max_step: 1e10,
            max_evaluations: 30,
        }
    }
}

/// A step satisfying the strong Wolfe conditions, with `phi` and `phi'` there.
///
/// `capped` marks More and Thuente's `stpmax` exit: the step IS `max_step`, sufficient decrease holds
/// there and `phi` still falls, so no larger step may be tried and the curvature condition is not
/// met. A box-capped method (L-BFGS-B) takes it; an unbounded caller never sees it unless it set
/// `max_step`. The returned step is always the LAST one evaluated, so a caller that kept the full
/// evaluation behind each trial reads the accepted one off its newest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WolfeStep {
    /// The accepted step length.
    pub step: f64,
    /// `phi(step)`.
    pub phi: f64,
    /// `phi'(step)`.
    pub slope: f64,
    /// The evaluations spent.
    pub evaluations: usize,
    /// The step is `max_step` with `phi` still falling.
    pub capped: bool,
}

/// Why no strong-Wolfe step was found: a property of the ray, not a malformed request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WolfeFailure {
    /// `phi'(0)` is not strictly negative (`-0.0`, `0.0`, positive or NaN alike).
    NoDescent {
        /// The slope at zero the caller passed.
        slope0: f64,
    },
    /// The evaluation budget ran out.
    Budget {
        /// The budget spent.
        max_evaluations: usize,
    },
    /// No float lies strictly inside the zoom bracket (as at a jump in `phi`).
    Collapsed {
        /// The bracket's low end.
        at: f64,
        /// The evaluations spent.
        evaluations: usize,
    },
}

impl fmt::Display for WolfeFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDescent { slope0 } => write!(
                f,
                "no descent to search along, phi'(0) = {slope0:?}: search along a direction with \
                 phi'(0) < 0; whether the point is converged is the caller's question"
            ),
            Self::Budget { max_evaluations } => write!(
                f,
                "no strong Wolfe step within {max_evaluations} evaluations: raise max_evaluations, \
                 or check that phi' is the derivative of phi"
            ),
            Self::Collapsed { at, evaluations } => write!(
                f,
                "the zoom bracket collapsed at a={at:?} after {evaluations} evaluations: phi jumps \
                 there or phi' disagrees with phi; check the gradient"
            ),
        }
    }
}

/// A refused request, a failed search, or the caller's own evaluation error.
#[derive(Debug)]
pub enum WolfeError<E> {
    /// The constants violate `0 < c1 < c2 < 1`.
    InvalidConstants {
        /// The sufficient-decrease constant passed.
        c1: f64,
        /// The curvature constant passed.
        c2: f64,
    },
    /// The search ran and found no step.
    Failed(WolfeFailure),
    /// `phi_and_slope` refused a trial.
    Evaluation(E),
}

impl<E: fmt::Display> fmt::Display for WolfeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConstants { c1, c2 } => write!(
                f,
                "the Wolfe constants must satisfy 0 < c1 < c2 < 1, got c1={c1:?} c2={c2:?}: the \
                 usual pair is c1=1e-4 with c2=0.9 (quasi-Newton) or c2=0.1 (conjugate gradient)"
            ),
            Self::Failed(failure) => failure.fmt(f),
            Self::Evaluation(source) => write!(f, "phi_and_slope refused a trial: {source}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for WolfeError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(source) => Some(source),
            _ => None,
        }
    }
}

/// The minimizer of the cubic interpolating `(a, fa, ga)` and `(b, fb, gb)`, or `None`.
fn cubic_minimizer(a: f64, fa: f64, ga: f64, b: f64, fb: f64, gb: f64) -> Option<f64> {
    let d1 = ga + gb - 3.0 * (fa - fb) / (a - b);
    let radicand = d1 * d1 - ga * gb;
    if radicand < 0.0 {
        return None;
    }
    let d2 = radicand.sqrt().copysign(b - a);
    let denominator = gb - ga + 2.0 * d2;
    if denominator == 0.0 {
        return None;
    }
    Some(b - (b - a) * (gb + d2 - d1) / denominator)
}

/// One end of a bracket: the step, `phi` and `phi'` there.
#[derive(Clone, Copy)]
struct End {
    a: f64,
    f: f64,
    g: f64,
}

/// One search in flight: the ray, the conditions' constants and the budget spent.
struct Search<F> {
    phi_and_slope: F,
    phi0: f64,
    slope0: f64,
    c1: f64,
    c2: f64,
    max_evaluations: usize,
    evaluations: usize,
}

impl<E, F: FnMut(f64) -> Result<(f64, f64), E>> Search<F> {
    fn evaluate(&mut self, a: f64) -> Result<End, WolfeError<E>> {
        if self.evaluations >= self.max_evaluations {
            return Err(WolfeError::Failed(WolfeFailure::Budget {
                max_evaluations: self.max_evaluations,
            }));
        }
        self.evaluations += 1;
        let (f, g) = (self.phi_and_slope)(a).map_err(WolfeError::Evaluation)?;
        Ok(End { a, f, g })
    }

    fn armijo_holds(&self, a: f64, value: f64) -> bool {
        value.is_finite() && value <= self.phi0 + self.c1 * a * self.slope0
    }

    fn curvature_holds(&self, g: f64) -> bool {
        g.abs() <= -self.c2 * self.slope0
    }

    fn found(&self, end: End, capped: bool) -> WolfeStep {
        WolfeStep {
            step: end.a,
            phi: end.f,
            slope: end.g,
            evaluations: self.evaluations,
            capped,
        }
    }

    /// Algorithm 3.6: shrink the bracket `[lo, hi]` (`lo` the lower `phi`) onto a Wolfe step.
    fn zoom(&mut self, mut lo: End, mut hi: End) -> Result<WolfeStep, WolfeError<E>> {
        loop {
            let (left, right) = if hi.a < lo.a {
                (hi.a, lo.a)
            } else {
                (lo.a, hi.a)
            };
            let middle = f64::midpoint(left, right);
            if !(left < middle && middle < right) {
                return Err(WolfeError::Failed(WolfeFailure::Collapsed {
                    at: lo.a,
                    evaluations: self.evaluations,
                }));
            }
            let margin = 0.1 * (right - left);
            let trial = if hi.f.is_finite() {
                cubic_minimizer(lo.a, lo.f, lo.g, hi.a, hi.f, hi.g)
            } else {
                None
            }
            .filter(|&t| left + margin <= t && t <= right - margin)
            .unwrap_or(f64::midpoint(lo.a, hi.a));
            let end = self.evaluate(trial)?;
            if !self.armijo_holds(trial, end.f) || end.f >= lo.f {
                hi = end;
                continue;
            }
            if self.curvature_holds(end.g) {
                return Ok(self.found(end, false));
            }
            if end.g * (hi.a - lo.a) >= 0.0 {
                hi = lo;
            }
            lo = end;
        }
    }
}

/// A step `a` with `phi(a) <= phi0 + c1 a phi'(0)` and `|phi'(a)| <= c2 |phi'(0)|`.
///
/// Algorithm 3.5 brackets, doubling the step up to `max_step`; Algorithm 3.6 zooms, a cubic
/// interpolant kept inside the central 80 % of the bracket, else bisection. A step that reaches
/// `max_step` still falling is returned capped (see [`WolfeStep`]). A trial whose `phi` is not
/// finite fails sufficient decrease and is zoomed past. Never returns an uncapped step that fails a
/// condition.
///
/// # Errors
/// [`WolfeError::Failed`] when `phi'(0)` is not strictly negative, when the budget runs out, or when
/// the zoom bracket collapses; [`WolfeError::InvalidConstants`] for constants outside
/// `0 < c1 < c2 < 1`; [`WolfeError::Evaluation`] with the caller's own refusal of a trial.
pub fn strong_wolfe<E>(
    phi_and_slope: impl FnMut(f64) -> Result<(f64, f64), E>,
    phi0: f64,
    slope0: f64,
    controls: WolfeControls,
) -> Result<WolfeStep, WolfeError<E>> {
    let WolfeControls {
        c1,
        c2,
        step,
        max_step,
        max_evaluations,
    } = controls;
    if slope0 >= 0.0 || slope0.is_nan() {
        return Err(WolfeError::Failed(WolfeFailure::NoDescent { slope0 }));
    }
    if !(0.0 < c1 && c1 < c2 && c2 < 1.0) {
        return Err(WolfeError::InvalidConstants { c1, c2 });
    }
    let mut search = Search {
        phi_and_slope,
        phi0,
        slope0,
        c1,
        c2,
        max_evaluations,
        evaluations: 0,
    };
    let mut previous = End {
        a: 0.0,
        f: phi0,
        g: slope0,
    };
    let mut a = step;
    loop {
        let end = search.evaluate(a)?;
        if !search.armijo_holds(a, end.f) || (search.evaluations > 1 && end.f >= previous.f) {
            return search.zoom(previous, end);
        }
        if search.curvature_holds(end.g) {
            return Ok(search.found(end, false));
        }
        if end.g >= 0.0 {
            return search.zoom(end, previous);
        }
        if a >= max_step {
            return Ok(search.found(end, true));
        }
        previous = end;
        let doubled = 2.0 * a;
        a = if max_step < doubled {
            max_step
        } else {
            doubled
        };
    }
}

#[cfg(test)]
#[path = "tests/line_search.rs"]
mod tests;
