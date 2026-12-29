//! Adaptive implicit integration of stiff systems `y' = f(t, y)`.
//!
//! Like [`super::dormand_prince`], this sits outside the affine-weights contract: the method
//! owns its own stage solve, step control and Jacobian policy. Two methods are selectable
//! through [`StiffMethod`]:
//!
//! - [`StiffMethod::RadauIIA`] -- the 3-stage, order-5 Radau IIA collocation method
//!   ([`radau`]), with Hairer-Wanner's embedded order-3 error estimate.
//! - [`StiffMethod::Bdf`] -- variable-order (1..=5) backward differentiation in the
//!   fixed-leading-coefficient, modified-divided-difference form, optionally as the numerical
//!   differentiation formulas (NDF) of Shampine-Reichelt ([`bdf`]).
//! - [`StiffMethod::Rodas3`] -- 4-stage, order-3(2) L-stable stiffly accurate Rosenbrock method
//!   ([`rosenbrock`], Sandu et al. 1997).
//! - [`StiffMethod::Rodas4`] -- 6-stage, order-4(3) L-stable stiffly accurate Rosenbrock method
//!   ([`rosenbrock`], Hairer & Wanner IV.7).
//! - [`StiffMethod::Rosenbrock12`] -- 2-stage, order-2(1) L-stable Rosenbrock method
//!   ([`rosenbrock`], Verwer et al. 1999).
//! - [`StiffMethod::Rosenbrock23`] -- 3-stage, order-3(2) L-stable Rosenbrock method with stage
//!   reuse (2 function evaluations per step; [`rosenbrock`], Sandu et al. 1997).
//! - [`StiffMethod::Rosenbrock34`] -- 4-stage, order-4(3) A-stable Rosenbrock method with stage
//!   reuse (3 function evaluations per step; [`rosenbrock`], Shampine 1982).
//! - [`StiffMethod::Seulex`] -- variable-order linearly implicit Euler extrapolation
//!   ([`extrapolation`], Hairer & Wanner IV.9).
//! - [`StiffMethod::Sibs`] -- variable-order semi-implicit midpoint extrapolation
//!   ([`extrapolation`], Bader & Deuflhard 1983).
//! - [`StiffMethod::EulerImplicit`] -- step-doubled linearly implicit Euler with Richardson
//!   extrapolation ([`euler_implicit`]).
//!
//! Nonlinear implicit methods (`RadauIIA`, `Bdf`) run a simplified Newton iteration on a frozen
//! Jacobian, while linearly implicit methods (`Rodas3`, `Rodas4`, `Rosenbrock12`,
//! `Rosenbrock23`, `Rosenbrock34`, `Seulex`, `Sibs`, `EulerImplicit`) solve linear stage/substep systems directly.
//!
//! Tolerances are per channel: an error vector `e` passes when the RMS of
//! `e_i / (absolute_i + relative_i * |y_i|)` is at most one.

pub mod bdf;
pub mod euler_implicit;
pub mod extrapolation;
pub mod radau;
pub mod rosenbrock;

use std::fmt;

/// A stiff right-hand side and, optionally, its Jacobian.
pub trait StiffProblem {
    type Error;

    /// `f(t, y)`, one rate per state.
    ///
    /// # Errors
    /// Whatever the model refuses with; the integrator stops and hands it back.
    fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, Self::Error>;

    /// The row-major `n x n` Jacobian `df/dy` at `(t, y)`; `None` (the default) selects forward
    /// differences on [`Self::rhs`].
    fn jacobian(&mut self, t: f64, y: &[f64]) -> Option<Result<Vec<f64>, Self::Error>> {
        let _ = (t, y);
        None
    }

    /// Return `true` when `f(t, y)` does not depend explicitly on `t`, allowing linearly implicit
    /// methods to skip `df/dt` (`false` by default).
    fn is_autonomous(&self) -> bool {
        false
    }

    /// Optional explicit time partial derivative `df/dt` at `(t, y)`; `None` (the default) uses
    /// zero when [`Self::is_autonomous`] is `true` and a scaled forward difference otherwise.
    fn time_derivative(&mut self, t: f64, y: &[f64]) -> Option<Result<Vec<f64>, Self::Error>> {
        let _ = (t, y);
        None
    }
}

/// The selectable stiff method.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum StiffMethod {
    /// Radau IIA, 3 stages, order 5, L-stable.
    #[default]
    RadauIIA,
    /// Variable-order BDF up to `max_order` (1..=5); `ndf` selects the Klopfenstein-Shampine
    /// numerical differentiation formulas instead of the plain backward differences.
    Bdf { max_order: usize, ndf: bool },
    /// Linearly implicit Rosenbrock, 4 stages, order 3(2), L-stable, stiffly accurate.
    Rodas3,
    /// Linearly implicit Rosenbrock, 6 stages, order 4(3), L-stable, stiffly accurate.
    Rodas4,
    /// Linearly implicit Rosenbrock, 2 stages, order 2(1), L-stable, Verwer et al. 1999.
    Rosenbrock12,
    /// Linearly implicit Rosenbrock, 3 stages (2 function evaluations), order 3(2), L-stable,
    /// Sandu et al. 1997.
    Rosenbrock23,
    /// Linearly implicit Rosenbrock, 4 stages (3 function evaluations), order 4(3), Shampine 1982.
    Rosenbrock34,
    /// Variable-order linearly implicit Euler extrapolation (`SEULEX`, Hairer & Wanner IV.9).
    Seulex,
    /// Variable-order semi-implicit midpoint extrapolation (`SIBS`, Bader & Deuflhard 1983).
    Sibs,
    /// Step-doubled linearly implicit Euler (`EulerSI`) with Richardson local extrapolation.
    EulerImplicit,
}

/// Step control and budgets.
#[derive(Debug, Clone, PartialEq)]
pub struct StiffOptions {
    /// Relative tolerance per channel.
    pub relative: Vec<f64>,
    /// Absolute tolerance per channel.
    pub absolute: Vec<f64>,
    /// The first trial width; `None` estimates it from `|y0|` and `|f(t0, y0)|`.
    pub first_step: Option<f64>,
    /// The widest step allowed.
    pub max_step: f64,
    /// The accepted-step budget.
    pub max_steps: usize,
}

impl StiffOptions {
    /// The same `relative` and `absolute` tolerance on every one of `n` channels.
    #[must_use]
    pub fn uniform(n: usize, relative: f64, absolute: f64) -> Self {
        Self {
            relative: vec![relative; n],
            absolute: vec![absolute; n],
            first_step: None,
            max_step: f64::INFINITY,
            max_steps: 100_000,
        }
    }
}

/// Work done by one integration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StiffStats {
    /// Right-hand-side evaluations, including those spent on finite-difference Jacobians.
    pub rhs_evals: usize,
    /// Jacobian evaluations (supplied or finite-difference).
    pub jacobian_evals: usize,
    /// LU factorizations of the Newton matrices.
    pub factorizations: usize,
    /// Accepted steps.
    pub accepted: usize,
    /// Rejected trials (error test or Newton failure).
    pub rejected: usize,
}

/// The accepted steps of one integration.
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory {
    /// The start and every accepted step's end; the last equals the requested end.
    pub times: Vec<f64>,
    /// One row of `n` states per entry of `times`, row-major.
    pub states: Vec<f64>,
    pub stats: StiffStats,
    /// Unclipped positive next step-width proposal from the adaptive controller, suitable as
    /// `options.first_step` when resuming across consecutive output intervals.
    pub suggested_next_step: Option<f64>,
}

impl Trajectory {
    /// The state at the requested end.
    #[must_use]
    pub fn last(&self) -> &[f64] {
        let n = self.states.len() / self.times.len();
        &self.states[self.states.len() - n..]
    }
}

/// Every way a stiff integration can refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum StiffError<E> {
    /// Misaligned or non-finite inputs, or a callback that returned the wrong length.
    Invalid(&'static str),
    /// The right-hand side or Jacobian itself failed.
    Rhs(E),
    /// A Newton matrix had an exactly zero pivot.
    Singular { time: f64 },
    /// The width fell below ten ulps of the clock.
    StepTooSmall { time: f64 },
    /// `max_steps` accepted steps did not reach the end.
    StepBudget { time: f64, steps: usize },
}

impl<E: fmt::Display> fmt::Display for StiffError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Rhs(error) => write!(f, "evaluate the stiff right-hand side: {error}"),
            Self::Singular { time } => {
                write!(f, "the Newton matrix is singular at t = {time}; shrink max_step or check the Jacobian")
            }
            Self::StepTooSmall { time } => {
                write!(f, "the step width fell below ten ulps of t = {time}; the problem may be singular there or the tolerances too tight")
            }
            Self::StepBudget { time, steps } => {
                write!(f, "{steps} accepted steps stopped at t = {time}; raise max_steps or loosen the tolerances")
            }
        }
    }
}

/// Integrate from `(t0, y0)` to `t_end` with the selected method.
///
/// # Errors
/// See [`StiffError`].
#[allow(clippy::float_cmp)]
pub fn integrate<P: StiffProblem>(
    problem: &mut P,
    method: StiffMethod,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<Trajectory, StiffError<P::Error>> {
    let n = y0.len();
    if n == 0 || options.relative.len() != n || options.absolute.len() != n {
        return Err(StiffError::Invalid(
            "stiff integration needs a nonempty state and one tolerance pair per channel",
        ));
    }
    if !t0.is_finite()
        || !t_end.is_finite()
        || t0 == t_end
        || y0.iter().any(|v| !v.is_finite())
        || options
            .relative
            .iter()
            .chain(&options.absolute)
            .any(|v| !v.is_finite() || *v < 0.0)
        || options
            .relative
            .iter()
            .zip(&options.absolute)
            .any(|(r, a)| *r == 0.0 && *a == 0.0)
        || options.max_step.is_nan()
        || options.max_step <= 0.0
        || options
            .first_step
            .is_some_and(|h| !h.is_finite() || h <= 0.0)
    {
        return Err(StiffError::Invalid("stiff integration needs finite distinct times, a finite state, finite nonnegative tolerances not both zero, and positive widths"));
    }
    let mut ctx = Context {
        problem,
        n,
        relative: &options.relative,
        absolute: &options.absolute,
        stats: StiffStats::default(),
        times: vec![t0],
        states: y0.to_vec(),
        suggested_next_step: None,
    };
    match method {
        StiffMethod::RadauIIA => radau::run(&mut ctx, t0, y0, t_end, options)?,
        StiffMethod::Bdf { max_order, ndf } => {
            if !(1..=bdf::MAX_ORDER).contains(&max_order) {
                return Err(StiffError::Invalid("BDF max_order must be in 1..=5"));
            }
            bdf::run(&mut ctx, t0, y0, t_end, options, max_order, ndf)?;
        }
        StiffMethod::Rodas3 => rosenbrock::run_rodas3(&mut ctx, t0, y0, t_end, options)?,
        StiffMethod::Rodas4 => rosenbrock::run_rodas4(&mut ctx, t0, y0, t_end, options)?,
        StiffMethod::Rosenbrock12 => {
            rosenbrock::run_rosenbrock12(&mut ctx, t0, y0, t_end, options)?;
        }
        StiffMethod::Rosenbrock23 => {
            rosenbrock::run_rosenbrock23(&mut ctx, t0, y0, t_end, options)?;
        }
        StiffMethod::Rosenbrock34 => {
            rosenbrock::run_rosenbrock34(&mut ctx, t0, y0, t_end, options)?;
        }
        StiffMethod::Seulex => extrapolation::run(
            &mut ctx,
            t0,
            y0,
            t_end,
            options,
            extrapolation::Rule::LinearlyImplicitEuler,
        )?,
        StiffMethod::Sibs => extrapolation::run(
            &mut ctx,
            t0,
            y0,
            t_end,
            options,
            extrapolation::Rule::SemiImplicitMidpoint,
        )?,
        StiffMethod::EulerImplicit => euler_implicit::run(&mut ctx, t0, y0, t_end, options)?,
    }
    Ok(Trajectory {
        times: ctx.times,
        states: ctx.states,
        stats: ctx.stats,
        suggested_next_step: ctx.suggested_next_step,
    })
}

/// The problem, tolerances, counters and recorded steps one run shares with its method.
pub(crate) struct Context<'a, P: StiffProblem> {
    problem: &'a mut P,
    pub(crate) n: usize,
    relative: &'a [f64],
    absolute: &'a [f64],
    pub(crate) stats: StiffStats,
    times: Vec<f64>,
    states: Vec<f64>,
    pub(crate) suggested_next_step: Option<f64>,
}

impl<P: StiffProblem> Context<'_, P> {
    pub(crate) fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, StiffError<P::Error>> {
        self.stats.rhs_evals += 1;
        let rate = self.problem.rhs(t, y).map_err(StiffError::Rhs)?;
        if rate.len() != self.n {
            return Err(StiffError::Invalid(
                "the stiff right-hand side must return one rate per state",
            ));
        }
        Ok(rate)
    }

    /// The row-major Jacobian at `(t, y)`, where `f0 = f(t, y)` is already known.
    pub(crate) fn jacobian(
        &mut self,
        t: f64,
        y: &[f64],
        f0: &[f64],
    ) -> Result<Vec<f64>, StiffError<P::Error>> {
        self.stats.jacobian_evals += 1;
        let n = self.n;
        if let Some(supplied) = self.problem.jacobian(t, y) {
            let jac = supplied.map_err(StiffError::Rhs)?;
            if jac.len() != n * n {
                return Err(StiffError::Invalid(
                    "the stiff Jacobian must be row-major n x n",
                ));
            }
            return Ok(jac);
        }
        let mut jac = vec![0.0; n * n];
        let mut shifted = y.to_vec();
        for col in 0..n {
            let delta = (f64::EPSILON * y[col].abs().max(1e-5)).sqrt();
            shifted[col] = y[col] + delta;
            let f = self.rhs(t, &shifted)?;
            shifted[col] = y[col];
            for row in 0..n {
                jac[row * n + col] = (f[row] - f0[row]) / delta;
            }
        }
        Ok(jac)
    }

    /// `absolute_i + relative_i * |y_i|`.
    pub(crate) fn scale(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .zip(self.absolute.iter().zip(self.relative))
            .map(|(v, (a, r))| a + r * v.abs())
            .collect()
    }

    /// The smallest relative tolerance, which sets the Newton stopping tolerance.
    pub(crate) fn newton_tolerance(&self) -> f64 {
        let rtol = self
            .relative
            .iter()
            .copied()
            .filter(|r| *r > 0.0)
            .fold(f64::INFINITY, f64::min)
            .min(1e-3);
        (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt()))
    }

    pub(crate) fn is_autonomous(&self) -> bool {
        self.problem.is_autonomous()
    }

    /// Evaluate or estimate `df/dt(t, y)` where `f0 = f(t, y)` is already known and `h` is the
    /// signed trial step width.
    pub(crate) fn time_derivative(
        &mut self,
        t: f64,
        y: &[f64],
        f0: &[f64],
        h: f64,
    ) -> Result<Vec<f64>, StiffError<P::Error>> {
        if let Some(supplied) = self.problem.time_derivative(t, y) {
            let df_dt = supplied.map_err(StiffError::Rhs)?;
            if df_dt.len() != self.n || df_dt.iter().any(|v| !v.is_finite()) {
                return Err(StiffError::Invalid(
                    "the stiff time_derivative must return one finite derivative per state",
                ));
            }
            return Ok(df_dt);
        }
        if self.is_autonomous() {
            return Ok(vec![0.0; self.n]);
        }
        let sign = if h < 0.0 { -1.0 } else { 1.0 };
        let dt = sign * (f64::EPSILON.sqrt() * t.abs().max(h.abs()).max(1.0e-5)).max(1.0e-12);
        let f_shifted = self.rhs(t + dt, y)?;
        Ok(f_shifted
            .iter()
            .zip(f0)
            .map(|(&fs, &f)| (fs - f) / dt)
            .collect())
    }

    pub(crate) fn record(&mut self, t: f64, y: &[f64]) {
        self.stats.accepted += 1;
        self.times.push(t);
        self.states.extend_from_slice(y);
    }
}

/// RMS of `v_i / scale_i`, the scale cycled when `v` stacks several state-sized blocks.
pub(crate) fn rms(v: &[f64], scale: &[f64]) -> f64 {
    let sum: f64 = v
        .iter()
        .zip(scale.iter().cycle())
        .map(|(x, s)| (x / s).powi(2))
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let len = v.len() as f64;
    (sum / len).sqrt()
}

/// Ten ulps of the clock, the narrowest representable step.
pub(crate) fn min_width(t: f64) -> f64 {
    let magnitude = t.abs();
    10.0 * (f64::from_bits(magnitude.to_bits() + 1) - magnitude)
}

/// The unclipped initial trial width: `options.first_step`, else `0.01 |y0| / |f0|`
/// (Hairer-Norsett-Wanner), capped only by `options.max_step`.
pub(crate) fn raw_first_width(
    options: &StiffOptions,
    y0: &[f64],
    f0: &[f64],
    scale: &[f64],
) -> f64 {
    let width = options.first_step.unwrap_or_else(|| {
        let (d0, d1) = (rms(y0, scale), rms(f0, scale));
        if d0 < 1e-5 || d1 < 1e-5 {
            1e-6
        } else {
            0.01 * d0 / d1
        }
    });
    width.min(options.max_step)
}

/// The first trial width bounded by both the integration `span` and `options.max_step`.
pub(crate) fn first_width(
    options: &StiffOptions,
    y0: &[f64],
    f0: &[f64],
    scale: &[f64],
    span: f64,
) -> f64 {
    raw_first_width(options, y0, f0, scale).min(span)
}

#[cfg(test)]
mod tests;
