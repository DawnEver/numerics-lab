//! Levenberg-Marquardt least squares (D79 move of the motronics geometry crate's three solvers), each choice an
//! option:
//!
//! * [`bounded_least_squares`]: box-bounded Marquardt on `sum r(x)^2` with a finite-difference Jacobian -- the view
//!   fit's solver (v0 `scipy.optimize.least_squares` defaults, [`BoundedOptions`]). Marquardt's diagonal scaling makes
//!   the step invariant to each parameter's unit; a parameter at a bound whose gradient pushes outward is held
//!   (active set) and every trial point is clipped into the box.
//! * [`bounded_least_squares_with_jacobian`]: the same solver with the caller's analytic Jacobian in place of the
//!   finite differences (exact derivatives, no probe evaluations; e.g. a closest-point inversion on a parametric
//!   surface).
//! * [`damped_descent`]: the damping schedule alone, generic over the state, with the linearization and the damped
//!   trial step supplied by the caller -- so a step on a manifold (a rotation by a Rodrigues retraction, not
//!   `x + dx`) or an eliminated block is the caller's. [`DescentOptions::SPLINE_ODR`] is the closed B-spline
//!   orthogonal fit's schedule, [`DescentOptions::CAMERA_RETRACTION`] the pinhole-camera refinement's.
//! * [`separable_odr_step`]: the damped Gauss-Newton step of an orthogonal distance regression, each sample's own
//!   parameter eliminated by its Schur complement, so the solve is the size of the shared coordinates.
//!
//! Every damped normal system goes to [`solve_backward_checked`]; a singular or overflowing one is no refusal here:
//! the damping rises and the step retries.

use crate::dense::solve_backward_checked;

/// The near-singular cut of the damped solves inside [`bounded_least_squares`] (the geometry crate's value).
const BOUNDED_MAX_BACKWARD_ERROR: f64 = 1.0e-10;

/// Options of [`bounded_least_squares`] (the defaults are `scipy.optimize.least_squares`'s, with `max_nfev = 20000`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedOptions {
    /// Ceiling on residual evaluations of trial steps (`max_nfev`).
    pub max_evaluations: usize,
    /// Stop when an accepted undamped step reduces the cost by at most this fraction of it.
    pub function_tolerance: f64,
    /// Stop when every parameter moves by at most this fraction of itself (per component, so the stop does not depend
    /// on which parameter carries the largest number).
    pub step_tolerance: f64,
    /// Stop when the projected gradient's largest component is at most this.
    pub gradient_tolerance: f64,
    /// The starting Marquardt damping, relative to the normal matrix's diagonal.
    pub initial_damping: f64,
    /// The central finite-difference step, relative to `max(1, |x|)` (the cube root of machine epsilon).
    pub difference_step: f64,
}

impl Default for BoundedOptions {
    fn default() -> Self {
        Self {
            max_evaluations: 20_000,
            function_tolerance: 1e-8,
            step_tolerance: 1e-8,
            gradient_tolerance: 1e-8,
            initial_damping: 1e-3,
            difference_step: 6.055_454_452_393_343e-6,
        }
    }
}

/// Which convergence test ended a [`BoundedStop::Converged`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    /// The projected gradient fell to [`BoundedOptions::gradient_tolerance`].
    Gradient,
    /// An undamped accepted step moved every parameter by at most [`BoundedOptions::step_tolerance`].
    Step,
    /// An undamped accepted step gained at most [`BoundedOptions::function_tolerance`] of the cost.
    Gain,
}

/// A Jacobian the solver refused: its shape against one column per parameter of one entry per residual, or a
/// non-finite entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JacobianFault {
    /// `actual` columns where there are `expected` parameters.
    ColumnCount { expected: usize, actual: usize },
    /// Column `column` has `actual` entries where there are `expected` residuals.
    ColumnLength {
        column: usize,
        expected: usize,
        actual: usize,
    },
    /// Entry `row` of column `column` is NaN or infinite.
    NonFinite { column: usize, row: usize },
}

/// Why [`bounded_least_squares`] (either entry) returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedStop {
    Converged(Criterion),
    /// [`BoundedOptions::max_evaluations`] residual evaluations were spent.
    MaxEvaluations,
    /// Every damped trial was unsolvable or no lower in cost until the damping ran out.
    NoAcceptableStep,
    /// The Jacobian at the returned `x` was refused; `columns` holds it as received.
    Jacobian(JacobianFault),
}

/// The end state of [`bounded_least_squares`]: parameters, residuals there, the Jacobian's columns there, and why it
/// stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundedSolution {
    pub x: Vec<f64>,
    pub residuals: Vec<f64>,
    pub columns: Vec<Vec<f64>>,
    pub stop: BoundedStop,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn clip(x: &[f64], lower: &[f64], upper: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(lower)
        .zip(upper)
        .map(|((v, lo), hi)| v.clamp(*lo, *hi))
        .collect()
}

/// Central-difference Jacobian columns, one-sided where a bound is in the way.
fn jacobian<F: Fn(&[f64]) -> Vec<f64>>(
    residuals: &F,
    x: &[f64],
    at_x: &[f64],
    lower: &[f64],
    upper: &[f64],
    relative_step: f64,
) -> Vec<Vec<f64>> {
    (0..x.len())
        .map(|j| {
            let h = relative_step * x[j].abs().max(1.0);
            let mut probe = x.to_vec();
            let mut evaluate = |value: f64| {
                probe[j] = value;
                residuals(&probe)
            };
            match (x[j] + h <= upper[j], x[j] - h >= lower[j]) {
                (true, true) => {
                    let plus = evaluate(x[j] + h);
                    let minus = evaluate(x[j] - h);
                    plus.iter()
                        .zip(&minus)
                        .map(|(p, m)| (p - m) / (2.0 * h))
                        .collect()
                }
                (true, false) => evaluate(x[j] + h)
                    .iter()
                    .zip(at_x)
                    .map(|(p, c)| (p - c) / h)
                    .collect(),
                (false, true) => at_x
                    .iter()
                    .zip(&evaluate(x[j] - h))
                    .map(|(c, m)| (c - m) / h)
                    .collect(),
                (false, false) => vec![0.0; at_x.len()],
            }
        })
        .collect()
}

/// Minimize `sum r(x)^2` over the box `[lower, upper]` from `start` (clipped into the box). Stops on a small projected
/// gradient, on a small step or gain taken from a near Gauss-Newton step (after rejections the damping is high and
/// every step is tiny by construction, a short step rather than a minimum), on no acceptable step, or at the
/// evaluation ceiling; the end state is returned in every case, with its [`BoundedStop`]. Every linearization is
/// checked for one finite column per parameter of one entry per residual (else [`BoundedStop::Jacobian`]). The Jacobian is central finite differences of
/// `residuals` ([`BoundedOptions::difference_step`]); [`bounded_least_squares_with_jacobian`] takes an analytic one.
#[must_use]
pub fn bounded_least_squares<F: Fn(&[f64]) -> Vec<f64>>(
    residuals: &F,
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &BoundedOptions,
) -> BoundedSolution {
    marquardt(
        residuals,
        |x: &[f64], at_x: &[f64]| {
            jacobian(residuals, x, at_x, lower, upper, options.difference_step)
        },
        start,
        lower,
        upper,
        options,
    )
}

/// [`bounded_least_squares`] with the caller's analytic Jacobian: `jacobian(x)` returns one column per parameter,
/// `d r / d x_j` (the [`BoundedSolution::columns`] layout). Only the start and the trial steps evaluate `residuals`,
/// so [`BoundedOptions::max_evaluations`] counts the same trials on both paths; [`BoundedOptions::difference_step`]
/// is unused.
#[must_use]
pub fn bounded_least_squares_with_jacobian<F, J>(
    residuals: &F,
    jacobian: &J,
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &BoundedOptions,
) -> BoundedSolution
where
    F: Fn(&[f64]) -> Vec<f64>,
    J: Fn(&[f64]) -> Vec<Vec<f64>>,
{
    marquardt(
        residuals,
        |x: &[f64], _: &[f64]| jacobian(x),
        start,
        lower,
        upper,
        options,
    )
}

/// The Marquardt loop both entries share; `columns_at(x, r(x))` linearizes at `x`.
fn marquardt<F, C>(
    residuals: &F,
    columns_at: C,
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &BoundedOptions,
) -> BoundedSolution
where
    F: Fn(&[f64]) -> Vec<f64>,
    C: Fn(&[f64], &[f64]) -> Vec<Vec<f64>>,
{
    let mut x = clip(start, lower, upper);
    let mut r = residuals(&x);
    let mut cost = 0.5 * dot(&r, &r);
    let mut evaluations = 1;
    let mut damping = options.initial_damping;
    let mut columns = columns_at(&x, &r);
    let stop = loop {
        if let Some(fault) = jacobian_fault(&columns, x.len(), r.len()) {
            break BoundedStop::Jacobian(fault);
        }
        if evaluations >= options.max_evaluations {
            break BoundedStop::MaxEvaluations;
        }
        let gradient: Vec<f64> = columns.iter().map(|c| dot(c, &r)).collect();
        let free: Vec<usize> = (0..x.len())
            .filter(|&j| {
                !((x[j] <= lower[j] && gradient[j] > 0.0)
                    || (x[j] >= upper[j] && gradient[j] < 0.0))
            })
            .collect();
        if free
            .iter()
            .all(|&j| gradient[j].abs() <= options.gradient_tolerance)
        {
            break BoundedStop::Converged(Criterion::Gradient);
        }
        let normal: Vec<Vec<f64>> = free
            .iter()
            .map(|&i| {
                free.iter()
                    .map(|&j| dot(&columns[i], &columns[j]))
                    .collect()
            })
            .collect();
        let largest = (0..free.len())
            .map(|k| normal[k][k])
            .fold(0.0_f64, f64::max);
        let mut accepted = None;
        while evaluations < options.max_evaluations && damping < 1e16 {
            let n = free.len();
            let mut system: Vec<f64> = normal.iter().flatten().copied().collect();
            for k in 0..n {
                let d = system[k * n + k];
                system[k * n + k] += damping * d.max(1e-12 * largest).max(f64::MIN_POSITIVE);
            }
            let rhs: Vec<f64> = free.iter().map(|&j| -gradient[j]).collect();
            if let Some(step) = solve_backward_checked(&system, n, &rhs, BOUNDED_MAX_BACKWARD_ERROR)
            {
                let mut trial = x.clone();
                for (&j, s) in free.iter().zip(&step) {
                    trial[j] += s;
                }
                let trial = clip(&trial, lower, upper);
                let trial_r = residuals(&trial);
                evaluations += 1;
                let trial_cost = 0.5 * dot(&trial_r, &trial_r);
                if trial_cost < cost {
                    let undamped = damping <= options.initial_damping;
                    let small_step = trial.iter().zip(&x).all(|(t, v)| {
                        (t - v).abs() <= options.step_tolerance * (options.step_tolerance + v.abs())
                    });
                    let small_gain = cost - trial_cost <= options.function_tolerance * cost;
                    let converged = match (undamped, small_step, small_gain) {
                        (true, true, _) => Some(Criterion::Step),
                        (true, false, true) => Some(Criterion::Gain),
                        _ => None,
                    };
                    accepted = Some((trial, trial_r, trial_cost, converged));
                    damping = (damping / 10.0).max(1e-15);
                    break;
                }
            }
            damping *= 10.0;
        }
        let Some((trial, trial_r, trial_cost, converged)) = accepted else {
            break if evaluations >= options.max_evaluations {
                BoundedStop::MaxEvaluations
            } else {
                BoundedStop::NoAcceptableStep
            };
        };
        x = trial;
        r = trial_r;
        cost = trial_cost;
        columns = columns_at(&x, &r);
        if let Some(criterion) = converged {
            break jacobian_fault(&columns, x.len(), r.len())
                .map_or(BoundedStop::Converged(criterion), BoundedStop::Jacobian);
        }
    };
    BoundedSolution {
        x,
        residuals: r,
        columns,
        stop,
    }
}

/// The first way `columns` fails to be `parameters` finite columns of `residuals` entries each.
fn jacobian_fault(
    columns: &[Vec<f64>],
    parameters: usize,
    residuals: usize,
) -> Option<JacobianFault> {
    if columns.len() != parameters {
        return Some(JacobianFault::ColumnCount {
            expected: parameters,
            actual: columns.len(),
        });
    }
    columns.iter().enumerate().find_map(|(column, c)| {
        if c.len() != residuals {
            return Some(JacobianFault::ColumnLength {
                column,
                expected: residuals,
                actual: c.len(),
            });
        }
        c.iter()
            .position(|v| !v.is_finite())
            .map(|row| JacobianFault::NonFinite { column, row })
    })
}

/// How many damped trials one linearization gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trials {
    /// Until the damping reaches the give-up level; failing that ends the descent.
    UntilGiveUp,
    /// At most this many; failing them all re-linearizes at the same state unless the damping is above the give-up
    /// level.
    AtMost(usize),
}

/// How an accepted step lowers the damping (before the floor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shrink {
    DivideBy(f64),
    MultiplyBy(f64),
}

/// Which trial costs are accepted against the current one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acceptance {
    /// Strictly lower.
    Decrease,
    /// Lower or equal.
    NoIncrease,
}

/// When an accepted step ends the descent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DescentStop {
    /// The gain `old - new` is at most this fraction of the new cost.
    RelativeProgress(f64),
    /// The gain is below `gain` AND the step norm below `step` (both absolute).
    GainAndStep { gain: f64, step: f64 },
}

/// The damping schedule of [`damped_descent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DescentOptions {
    /// Linearizations at most.
    pub iterations: usize,
    /// The damping of the first trial.
    pub initial_damping: f64,
    /// The floor an accepted step's shrink stops at.
    pub min_damping: f64,
    /// The factor a rejected trial multiplies the damping by.
    pub raise: f64,
    pub shrink: Shrink,
    /// The damping level past which the descent gives up ([`Trials`]).
    pub give_up: f64,
    pub trials: Trials,
    pub acceptance: Acceptance,
    pub stop: DescentStop,
}

impl DescentOptions {
    /// The closed periodic B-spline orthogonal fit (v0 `barrier_outline.py`): 2000 iterations, damping from and
    /// floored at `1e-12`, x4 on rejection, /3 on acceptance, given up at `1e12`, strict decrease, stop at a relative
    /// progress of `1e-14`.
    pub const SPLINE_ODR: Self = Self {
        iterations: 2000,
        initial_damping: 1e-12,
        min_damping: 1e-12,
        raise: 4.0,
        shrink: Shrink::DivideBy(3.0),
        give_up: 1e12,
        trials: Trials::UntilGiveUp,
        acceptance: Acceptance::Decrease,
        stop: DescentStop::RelativeProgress(1e-14),
    };
    /// The pinhole-camera refinement on SO(3): 80 iterations, damping from `1e-4` floored at `1e-12`, x10 on
    /// rejection, x0.3 on acceptance, 12 trials per linearization, given up past `1e10`, no-increase acceptance, stop
    /// at a gain below `1e-22` with a step below `1e-12`.
    pub const CAMERA_RETRACTION: Self = Self {
        iterations: 80,
        initial_damping: 1e-4,
        min_damping: 1e-12,
        raise: 10.0,
        shrink: Shrink::MultiplyBy(0.3),
        give_up: 1e10,
        trials: Trials::AtMost(12),
        acceptance: Acceptance::NoIncrease,
        stop: DescentStop::GainAndStep {
            gain: 1e-22,
            step: 1e-12,
        },
    };
}

/// One damped trial a caller hands [`damped_descent`]: the state it reaches, its cost, and the step's norm.
#[derive(Debug, Clone, PartialEq)]
pub struct Trial<S> {
    pub state: S,
    pub cost: f64,
    pub step_norm: f64,
}

/// The end of [`damped_descent`]: the last accepted state and its cost, and the linearizations taken.
#[derive(Debug, Clone, PartialEq)]
pub struct DescentResult<S> {
    pub state: S,
    pub cost: f64,
    pub iterations: usize,
}

/// Levenberg-Marquardt's damping schedule over a caller's state: per iteration `linearize(state)` once, then
/// `trial(state, linearization, damping)` with the damping raised after each rejected (or `None`: unsolvable,
/// inadmissible) trial, per `options`. Never ends worse than `start` (cost `start_cost`).
pub fn damped_descent<S, L>(
    start: S,
    start_cost: f64,
    mut linearize: impl FnMut(&S) -> L,
    mut trial: impl FnMut(&S, &L, f64) -> Option<Trial<S>>,
    options: &DescentOptions,
) -> DescentResult<S> {
    let (mut state, mut cost, mut damping) = (start, start_cost, options.initial_damping);
    let mut iterations = 0;
    while iterations < options.iterations {
        iterations += 1;
        let linearization = linearize(&state);
        let mut accepted = None;
        let mut tried = 0;
        while match options.trials {
            Trials::UntilGiveUp => damping < options.give_up,
            Trials::AtMost(n) => tried < n,
        } {
            tried += 1;
            if let Some(next) = trial(&state, &linearization, damping) {
                let admits = match options.acceptance {
                    Acceptance::Decrease => next.cost < cost,
                    Acceptance::NoIncrease => next.cost <= cost,
                };
                if admits {
                    accepted = Some(next);
                    break;
                }
            }
            damping *= options.raise;
        }
        let Some(next) = accepted else {
            if options.trials == Trials::UntilGiveUp || damping > options.give_up {
                break;
            }
            continue;
        };
        let gain = cost - next.cost;
        (state, cost) = (next.state, next.cost);
        damping = match options.shrink {
            Shrink::DivideBy(f) => damping / f,
            Shrink::MultiplyBy(f) => damping * f,
        }
        .max(options.min_damping);
        let stop = match options.stop {
            DescentStop::RelativeProgress(p) => gain <= p * cost,
            DescentStop::GainAndStep { gain: g, step } => gain < g && next.step_norm < step,
        };
        if stop {
            break;
        }
    }
    DescentResult {
        state,
        cost,
        iterations,
    }
}

/// One sample of an orthogonal distance regression linearized: the model point minus the sample (`gap`), the model's
/// derivative in the sample's own parameter (`tangent`), and its derivative in the shared coordinates (`rows`, one row
/// per point dimension, each `columns` long).
#[derive(Debug, Clone, PartialEq)]
pub struct OdrSample {
    pub gap: Vec<f64>,
    pub tangent: Vec<f64>,
    pub rows: Vec<Vec<f64>>,
}

/// The damped Gauss-Newton step `(coordinate step, per-sample parameter step)` minimizing `sum |gap|^2` over the
/// shared coordinates and every sample's parameter, the diagonal parameter block eliminated sample by sample (its
/// Schur complement), both blocks damped by `damping` (Levenberg's absolute damping). `None` when the reduced system
/// fails [`solve_backward_checked`] at `max_backward_error`.
#[must_use]
pub fn separable_odr_step(
    samples: &[OdrSample],
    columns: usize,
    damping: f64,
    max_backward_error: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut schur = vec![0.0; columns * columns];
    let mut rhs = vec![0.0; columns];
    let mut crosses = Vec::with_capacity(samples.len());
    for sample in samples {
        let cross: Vec<f64> = (0..columns)
            .map(|j| {
                sample
                    .tangent
                    .iter()
                    .zip(&sample.rows)
                    .map(|(t, row)| t * row[j])
                    .sum()
            })
            .collect();
        let parameter_slope = dot(&sample.tangent, &sample.gap);
        let diagonal = dot(&sample.tangent, &sample.tangent) + damping;
        for a in 0..columns {
            let coordinate_slope: f64 = sample
                .rows
                .iter()
                .zip(&sample.gap)
                .map(|(row, g)| row[a] * g)
                .sum();
            rhs[a] += -coordinate_slope + cross[a] * parameter_slope / diagonal;
            for b in 0..columns {
                let normal: f64 = sample.rows.iter().map(|row| row[a] * row[b]).sum();
                schur[a * columns + b] += normal - cross[a] * cross[b] / diagonal;
            }
        }
        crosses.push((cross, parameter_slope, diagonal));
    }
    for a in 0..columns {
        schur[a * columns + a] += damping;
    }
    let coordinate_step = solve_backward_checked(&schur, columns, &rhs, max_backward_error)?;
    let parameter_step = crosses
        .iter()
        .map(|(cross, parameter_slope, diagonal)| {
            -(parameter_slope + dot(cross, &coordinate_step)) / diagonal
        })
        .collect();
    Some((coordinate_step, parameter_step))
}
