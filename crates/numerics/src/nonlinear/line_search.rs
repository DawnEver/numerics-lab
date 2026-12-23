//! Line searches along a given direction: backtracking, Armijo, strong Wolfe, and the energy-slope
//! search.
//!
//! Every search asks only for the function along the ray, `phi(a)` (and `phi'(a)` where the
//! condition needs it); none knows what the objective, the point or the direction are.
//! [`super::lbfgs::minimize`] and the Newton strategies are callers, not owners;
//! `numerics_lab.line_search` is the Python door.
//!
//! - [`backtracking`] -- `1, shrink, shrink^2, ...`, the first trial the caller's predicate accepts.
//! - [`SufficientDecrease`] / [`armijo`] -- the Armijo predicate and the backtracking over it.
//! - [`strong_wolfe`] -- Nocedal and Wright, Algorithms 3.5 and 3.6.
//! - [`directional_line_search`] -- the step minimizing a convex potential along the ray, judged on
//!   its derivative alone.

use std::cmp::Ordering;
use std::fmt;

use super::dyadic::{exact_dot, ratio, Dyadic};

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

// -- backtracking and Armijo ------------------------------------------------------------------

/// What a backtracking search found.
///
/// `accepted`: the predicate accepted `trial` at `step`. Otherwise the search EXHAUSTED its tries:
/// `step` is the NEXT, untried length (`shrink^tries`), and `trial` is the last trial evaluated,
/// `None` when that one could not be evaluated. `first` is the full step's trial (`None` if it could
/// not be evaluated); a caller that falls back to the full step reads it here rather than evaluating
/// it twice.
#[derive(Debug, Clone, PartialEq)]
pub struct Backtrack<T> {
    /// The accepted length, or the next untried one.
    pub step: f64,
    /// The accepted trial, or the last one evaluated.
    pub trial: Option<T>,
    /// The predicate accepted `trial`.
    pub accepted: bool,
    /// The full step's trial.
    pub first: Option<T>,
}

/// Why a backtracking or Armijo search refused: its request, or the caller's evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum BacktrackError<E> {
    /// Fewer than one try.
    InvalidTries {
        /// The tries given.
        tries: usize,
    },
    /// A shrink factor outside `(0, 1)`.
    InvalidShrink {
        /// The factor given.
        shrink: f64,
    },
    /// `phi'(0) > 0`: no step along an ascent direction decreases.
    NotDescent {
        /// The slope given.
        slope0: f64,
    },
    /// An Armijo constant outside `(0, 1)`.
    InvalidArmijo {
        /// The constant given.
        c1: f64,
    },
    /// The caller's trial or predicate refused.
    Evaluation(E),
}

impl<E: fmt::Display> fmt::Display for BacktrackError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTries { tries } => write!(
                f,
                "a backtracking search needs at least one try, got {tries}"
            ),
            Self::InvalidShrink { shrink } => {
                write!(f, "the shrink factor must lie in (0, 1), got {shrink:?}")
            }
            Self::NotDescent { slope0 } => write!(
                f,
                "the Armijo condition needs a descent direction, phi'(0) = {slope0:?}"
            ),
            Self::InvalidArmijo { c1 } => {
                write!(f, "the Armijo constant must lie in (0, 1), got {c1:?}")
            }
            Self::Evaluation(error) => write!(f, "{error}"),
        }
    }
}

/// Evaluate `trial(step)` at `1, shrink, shrink^2, ...` (`tries` of them); the first accepted wins.
///
/// `trial` returns `None` for a point it cannot evaluate; that trial is rejected and the search
/// shrinks. The step lengths are formed by repeated multiplication, so with `shrink = 0.5` every
/// length is exact.
///
/// # Errors
/// [`BacktrackError::InvalidTries`] for `tries < 1`, [`BacktrackError::InvalidShrink`] outside
/// `(0, 1)`, and the caller's own refusal as [`BacktrackError::Evaluation`].
pub fn backtracking<T: Clone, E>(
    mut trial: impl FnMut(f64) -> Result<Option<T>, E>,
    mut accept: impl FnMut(f64, &T) -> Result<bool, E>,
    tries: usize,
    shrink: f64,
) -> Result<Backtrack<T>, BacktrackError<E>> {
    if tries < 1 {
        return Err(BacktrackError::InvalidTries { tries });
    }
    if !(0.0 < shrink && shrink < 1.0) {
        return Err(BacktrackError::InvalidShrink { shrink });
    }
    let mut step = 1.0;
    let mut first = None;
    let mut value = None;
    for attempt in 0..tries {
        value = trial(step).map_err(BacktrackError::Evaluation)?;
        if attempt == 0 {
            first.clone_from(&value);
        }
        if let Some(found) = &value {
            if accept(step, found).map_err(BacktrackError::Evaluation)? {
                return Ok(Backtrack {
                    step,
                    trial: value,
                    accepted: true,
                    first,
                });
            }
        }
        step *= shrink;
    }
    Ok(Backtrack {
        step,
        trial: value,
        accepted: false,
        first,
    })
}

/// The Armijo predicate: `phi` finite and `phi <= phi0 + c1 step phi'(0)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SufficientDecrease {
    phi0: f64,
    slope0: f64,
    c1: f64,
}

impl SufficientDecrease {
    /// The predicate at `phi(0) = phi0`, `phi'(0) = slope0`.
    ///
    /// `slope0` is never positive: along an ascent direction no step decreases. A zero slope (a merit
    /// already at zero) asks only that the trial not rise; a non-finite one accepts nothing.
    ///
    /// # Errors
    /// [`BacktrackError::NotDescent`] for `slope0 > 0`, [`BacktrackError::InvalidArmijo`] for `c1`
    /// outside `(0, 1)`.
    pub fn new<E>(phi0: f64, slope0: f64, c1: f64) -> Result<Self, BacktrackError<E>> {
        if slope0 > 0.0 {
            return Err(BacktrackError::NotDescent { slope0 });
        }
        if !(0.0 < c1 && c1 < 1.0) {
            return Err(BacktrackError::InvalidArmijo { c1 });
        }
        Ok(Self { phi0, slope0, c1 })
    }

    /// Does `phi` at `step` decrease sufficiently?
    #[must_use]
    pub fn holds(&self, step: f64, phi: f64) -> bool {
        phi.is_finite() && phi <= self.phi0 + self.c1 * step * self.slope0
    }
}

/// Backtrack along a descent direction until the Armijo sufficient-decrease condition holds.
///
/// `phi(step)` returns `None` for a point it cannot evaluate.
///
/// # Errors
/// [`SufficientDecrease::new`]'s and [`backtracking`]'s refusals, and the caller's own as
/// [`BacktrackError::Evaluation`].
pub fn armijo<E>(
    phi: impl FnMut(f64) -> Result<Option<f64>, E>,
    phi0: f64,
    slope0: f64,
    c1: f64,
    shrink: f64,
    tries: usize,
) -> Result<Backtrack<f64>, BacktrackError<E>> {
    let holds = SufficientDecrease::new(phi0, slope0, c1)?;
    backtracking(
        phi,
        |step, value| Ok(holds.holds(step, *value)),
        tries,
        shrink,
    )
}

// -- the energy-slope search ------------------------------------------------------------------

/// The curvature band [`directional_line_search`]'s callers use: a low-side point
/// `-0.5 |phi'(0)| <= phi'(s) <= 0` ends the search.
pub const DIRECTIONAL_CURVATURE: f64 = 0.5;

/// Secant (Illinois) evaluations [`directional_line_search`] spends bracketing the line minimum.
pub const DIRECTIONAL_EVALS: usize = 12;

/// The ray a directional search walks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ray<'a> {
    /// `start + s step`.
    Step {
        /// `u`.
        start: &'a [f64],
        /// The direction.
        step: &'a [f64],
    },
    /// `(1 - s) start + s end`: an explicit bounded endpoint owns the direction and is retained
    /// exactly at `s = 1`, never re-formed from a subtracted (possibly overflowing) step.
    Endpoint {
        /// `u`.
        start: &'a [f64],
        /// The endpoint.
        end: &'a [f64],
    },
}

impl Ray<'_> {
    #[allow(clippy::float_cmp)] // `s == 1.0` is the exact full-step sentinel
    fn point(&self, s: f64) -> Vec<f64> {
        match *self {
            Self::Step { start, step } if s == 1.0 => {
                start.iter().zip(step).map(|(u, d)| u + d).collect()
            }
            Self::Step { start, step } => start.iter().zip(step).map(|(u, d)| u + s * d).collect(),
            Self::Endpoint { end, .. } if s == 1.0 => end.to_vec(),
            Self::Endpoint { start, end } => start
                .iter()
                .zip(end)
                .map(|(u, e)| (1.0 - s) * u + s * e)
                .collect(),
        }
    }

    /// The direction: the float step, else the exact `end - start` when that overflows.
    fn direction(&self) -> Direction {
        match *self {
            Self::Step { step, .. } => Direction::Float(step.to_vec()),
            Self::Endpoint { start, end } => {
                let d: Vec<f64> = end.iter().zip(start).map(|(e, u)| e - u).collect();
                if d.iter().all(|v| v.is_finite()) {
                    Direction::Float(d)
                } else {
                    Direction::Exact(
                        end.iter()
                            .zip(start)
                            .map(|(e, u)| Dyadic::from_f64(*e).sub(&Dyadic::from_f64(*u)))
                            .collect(),
                    )
                }
            }
        }
    }
}

enum Direction {
    Float(Vec<f64>),
    Exact(Vec<Dyadic>),
}

impl Direction {
    /// `r . d`: ordinary float arithmetic, exact only when it overflows.
    fn slope(&self, r: &[f64]) -> Slope {
        match self {
            Self::Float(d) => {
                let value: f64 = r.iter().zip(d).map(|(a, b)| a * b).sum();
                if value.is_finite() {
                    Slope::Float(value)
                } else {
                    let d: Vec<Dyadic> = d.iter().map(|v| Dyadic::from_f64(*v)).collect();
                    Slope::Exact(exact_dot(r, &d))
                }
            }
            Self::Exact(d) => Slope::Exact(exact_dot(r, d)),
        }
    }
}

/// A slope along the ray: a float, or exact when its float would overflow.
#[derive(Debug, Clone)]
enum Slope {
    Float(f64),
    Exact(Dyadic),
}

impl Slope {
    fn exact(&self) -> Dyadic {
        match self {
            Self::Float(v) => Dyadic::from_f64(*v),
            Self::Exact(d) => d.clone(),
        }
    }

    fn signum(&self) -> Ordering {
        match self {
            Self::Float(v) => v.partial_cmp(&0.0).unwrap_or(Ordering::Equal),
            Self::Exact(d) => d.signum(),
        }
    }

    fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
            _ => self.exact().compare(&other.exact()),
        }
    }

    /// `|self| factor`, float or exact as `self` is.
    fn abs_times(&self, factor: f64) -> Self {
        match self {
            Self::Float(v) => Self::Float(v.abs() * factor),
            Self::Exact(d) => Self::Exact(d.abs().mul(&Dyadic::from_f64(factor))),
        }
    }

    fn neg(&self) -> Self {
        match self {
            Self::Float(v) => Self::Float(-v),
            Self::Exact(d) => Self::Exact(d.neg()),
        }
    }

    fn half(&self) -> Self {
        match self {
            Self::Float(v) => Self::Float(v * 0.5),
            Self::Exact(d) => Self::Exact(d.half()),
        }
    }
}

/// `|value| < |previous|`: float norms, exact squares when a norm overflows.
fn norm_decreases(value: &[f64], previous: &[f64]) -> bool {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (current, before) = (norm(value), norm(previous));
    if current.is_finite() && before.is_finite() {
        return current < before;
    }
    let squares = |v: &[f64]| {
        let exact: Vec<Dyadic> = v.iter().map(|x| Dyadic::from_f64(*x)).collect();
        exact_dot(v, &exact)
    };
    squares(value).compare(&squares(previous)) == Ordering::Less
}

/// The next trial inside `(lo, hi)`: the secant root, else the exact bounded secant parameter,
/// else the midpoint (always the midpoint without an upper slope).
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
fn secant_trial(lo: f64, glo: &Slope, hi: f64, ghi: Option<&Slope>) -> f64 {
    let Some(ghi) = ghi else {
        return 0.5 * (lo + hi);
    };
    if let (Slope::Float(gl), Slope::Float(gh)) = (glo, ghi) {
        let t = lo - gl * (hi - lo) / (gh - gl);
        if lo < t && t < hi {
            return t;
        }
    }
    let (gl, gh) = (glo.exact(), ghi.exact());
    let difference = gh.sub(&gl);
    // ratio = gl / difference; -1 <= ratio <= 0 decided exactly from the signs.
    let not_positive = gl.signum() == Ordering::Equal || gl.signum() != difference.signum();
    let at_least_minus_one = match difference.signum() {
        Ordering::Greater => gh.signum() != Ordering::Less,
        Ordering::Less => gh.signum() != Ordering::Greater,
        Ordering::Equal => false,
    };
    if not_positive && at_least_minus_one {
        // Only the bounded parameter crosses back to float, never the possibly unrepresentable
        // slope or its products.
        let t = lo - ratio(&gl, &difference) * (hi - lo);
        if lo < t && t < hi {
            return t;
        }
    }
    0.5 * (lo + hi)
}

/// Minimize the step's ENERGY along the ray using only residuals: `phi'(s) = R(point(s)) . d`.
///
/// For a residual that IS the gradient of a convex potential, `phi` is convex along the ray, so
/// its minimizer is the root of the nondecreasing `phi'`. The full step is taken when
/// `phi'(1) <= 0`, or when `0 < phi'(1) <= curvature |phi'(0)|` and it lowers `|R|` (a smooth
/// Newton finish); otherwise a bracketed Illinois secant stops at a LOW-side point
/// `-curvature |phi'(0)| <= phi'(s) <= 0`, else returns the bracket's low end. A non-descent
/// direction (`phi'(0) >= 0`) is taken whole when it evaluates.
///
/// `residual` returns `None` for a trial it cannot evaluate (a non-finite residual counts as
/// one): it is REJECTED like an overshoot, closing the bracket from above without a slope. Only a
/// point that evaluated is ever returned; `Ok(None)` means no trial evaluated. Ordinary finite dot
/// and norm arithmetic is float; an overflowing one is exact (`nonlinear::dyadic`).
///
/// # Errors
/// The residual's own hard error.
pub fn directional_line_search<E>(
    mut residual: impl FnMut(&[f64]) -> Result<Option<Vec<f64>>, E>,
    ray: Ray<'_>,
    r0: &[f64],
    curvature: f64,
) -> Result<Option<Vec<f64>>, E> {
    let direction = ray.direction();
    let mut evaluate = |s: f64| -> Result<Option<Vec<f64>>, E> {
        Ok(residual(&ray.point(s))?.filter(|v| v.iter().all(|x| x.is_finite())))
    };
    let g0 = direction.slope(r0);
    let band = g0.abs_times(curvature);
    let r1 = evaluate(1.0)?;
    let g1 = r1.as_ref().map(|r| direction.slope(r));
    if r1.is_some() && g0.signum() != Ordering::Less {
        return Ok(Some(ray.point(1.0)));
    }
    if let (Some(r1), Some(g1)) = (&r1, &g1) {
        if g1.signum() != Ordering::Greater {
            return Ok(Some(ray.point(1.0)));
        }
        // A full step a SLIVER past the minimum that lowers |R| is a smooth law's Newton finish,
        // not a kink's overshoot (which raises |R| by orders).
        if g1.compare(&band) != Ordering::Greater && norm_decreases(r1, r0) {
            return Ok(Some(ray.point(1.0)));
        }
    }
    let (mut lo, mut glo, mut hi, mut ghi) = (0.0_f64, g0, 1.0_f64, g1);
    let mut evaluated = ghi.as_ref().map(|_| 1.0);
    let mut side = 0i8;
    for _ in 0..DIRECTIONAL_EVALS {
        let s = secant_trial(lo, &glo, hi, ghi.as_ref());
        let Some(g) = evaluate(s)?.map(|r| direction.slope(&r)) else {
            (hi, ghi, side) = (s, None, 0);
            continue;
        };
        evaluated = Some(s);
        if g.compare(&band.neg()) != Ordering::Less && g.signum() != Ordering::Greater {
            return Ok(Some(ray.point(s)));
        }
        if g.signum() == Ordering::Less {
            (lo, glo) = (s, g);
            if side == -1 {
                ghi = ghi.map(|v| v.half());
            }
            side = -1;
        } else {
            (hi, ghi) = (s, Some(g));
            if side == 1 {
                glo = glo.half();
            }
            side = 1;
        }
    }
    // Unclosed: the bracket's LOW end, where phi' < 0 and so the energy fell; a point past the
    // minimum may sit above phi(0) however small its slope.
    if lo > 0.0 {
        return Ok(Some(ray.point(lo)));
    }
    Ok(evaluated.map(|s| ray.point(s)))
}

#[cfg(test)]
#[path = "tests/line_search.rs"]
mod tests;
