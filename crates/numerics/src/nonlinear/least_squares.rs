//! Least-squares steps on the SVD of the Jacobian, std only (feature `dense_least_squares`), each method an option
//! beside [`super::levenberg_marquardt`] (moved from a downstream sketch solver):
//!
//! * [`levenberg_marquardt_step`]: Levenberg's damped step over the spectrum; the damping falls by 3 on an accepted
//!   step and rises by 4 on a rejected one.
//! * [`gauss_newton_step`]: the minimum-norm Gauss-Newton step with Armijo backtracking (halving).
//! * [`dogleg_step`]: Powell's dogleg in a trust region that grows by 3 on a good ratio and halves on a poor one.
//!
//! The interface is [`super::levenberg_marquardt`]'s: residuals `r(x)` and the Jacobian by COLUMNS (`columns[j]` is
//! `dr/dx_j`), the cost `0.5 |r|^2`. A step takes the [`Linearization`] at the iterate and the cost function, so a
//! caller with its own outer loop (a soft drag term, a staged solve) drives the steps itself; [`least_squares`] is the
//! plain loop.

use crate::dense::svd::{Svd, SvdOptions};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn added(x: &[f64], h: &[f64], alpha: f64) -> Vec<f64> {
    x.iter().zip(h).map(|(a, b)| a + alpha * b).collect()
}

/// `J h` from the Jacobian's columns.
fn jacobian_times(columns: &[Vec<f64>], h: &[f64], rows: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for (column, hj) in columns.iter().zip(h) {
        for (o, c) in out.iter_mut().zip(column) {
            *o += c * hj;
        }
    }
    out
}

/// `|step| <= step_tolerance (|x| + step_tolerance)`.
#[must_use]
pub fn is_small_step(step: &[f64], x: &[f64], step_tolerance: f64) -> bool {
    norm(step) <= step_tolerance * (norm(x) + step_tolerance)
}

/// The system linearized at one iterate: residuals, the Jacobian's columns, the cost `0.5 |r|^2`, the Jacobian's SVD
/// and the absolute rank cut (`rank_tolerance * sigma_max`).
#[derive(Debug, Clone, PartialEq)]
pub struct Linearization {
    pub residuals: Vec<f64>,
    pub columns: Vec<Vec<f64>>,
    pub cost: f64,
    pub svd: Svd,
    pub cut: f64,
}

impl Linearization {
    /// Factor the Jacobian `columns` at residuals `residuals`.
    #[must_use]
    pub fn new(
        residuals: Vec<f64>,
        columns: Vec<Vec<f64>>,
        rank_tolerance: f64,
        svd_options: &SvdOptions,
    ) -> Self {
        let svd = Svd::one_sided_jacobi(&columns, svd_options);
        let cut = svd.cut(rank_tolerance);
        Self {
            cost: 0.5 * dot(&residuals, &residuals),
            residuals,
            columns,
            svd,
            cut,
        }
    }

    /// The gradient `J^T r` of the cost.
    #[must_use]
    pub fn gradient(&self) -> Vec<f64> {
        self.columns
            .iter()
            .map(|c| dot(c, &self.residuals))
            .collect()
    }

    fn times(&self, h: &[f64]) -> Vec<f64> {
        jacobian_times(&self.columns, h, self.residuals.len())
    }
}

/// One Levenberg-Marquardt step. `damping` carries between steps (`None` starts at `1e-3 sigma_max^2`); up to 60
/// trials. `None` on a stall: no trial decreased the cost before the step became small.
pub fn levenberg_marquardt_step(
    lin: &Linearization,
    x: &[f64],
    step_tolerance: f64,
    damping: &mut Option<f64>,
    cost: &dyn Fn(&[f64]) -> f64,
) -> Option<Vec<f64>> {
    let largest = lin.svd.largest();
    let mut lambda = damping.unwrap_or(1e-3 * largest * largest).max(1e-300);
    let mut found = None;
    for _ in 0..60 {
        let step = lin.svd.damped_step(&lin.residuals, lambda, lin.cut);
        if cost(&added(x, &step, 1.0)) < lin.cost {
            lambda = (lambda / 3.0).max(1e-300);
            found = Some(step);
            break;
        }
        if is_small_step(&step, x, step_tolerance) {
            break;
        }
        lambda *= 4.0;
    }
    *damping = Some(lambda);
    found
}

/// One minimum-norm Gauss-Newton step with Armijo backtracking (sufficient decrease `1e-4`, up to 50 halvings);
/// `None` when no halving decreases the cost enough.
pub fn gauss_newton_step(
    lin: &Linearization,
    x: &[f64],
    cost: &dyn Fn(&[f64]) -> f64,
) -> Option<Vec<f64>> {
    let step = lin.svd.damped_step(&lin.residuals, 0.0, lin.cut);
    let slope = dot(&lin.residuals, &lin.times(&step));
    let mut alpha = 1.0;
    for _ in 0..50 {
        if cost(&added(x, &step, alpha)) <= lin.cost + 1e-4 * alpha * slope {
            return Some(step.iter().map(|c| alpha * c).collect());
        }
        alpha *= 0.5;
    }
    None
}

/// The dogleg point within `region`: the Gauss-Newton step when it fits, the steepest-descent step to the boundary
/// when the Cauchy point does not, else the boundary crossing of the leg from `cauchy` to `gauss_newton`.
#[must_use]
pub fn dogleg_point(
    gauss_newton: &[f64],
    cauchy: &[f64],
    gradient: &[f64],
    region: f64,
) -> Vec<f64> {
    if norm(gauss_newton) <= region {
        return gauss_newton.to_vec();
    }
    let gradient_norm = norm(gradient);
    if region <= 0.0 || gradient_norm == 0.0 {
        // No room to move, or no descent direction outside the Gauss-Newton step: the zero step, which the caller
        // reads as a stall.
        return vec![0.0; gauss_newton.len()];
    }
    if norm(cauchy) >= region {
        return gradient
            .iter()
            .map(|c| -region * c / gradient_norm)
            .collect();
    }
    let leg: Vec<f64> = gauss_newton
        .iter()
        .zip(cauchy)
        .map(|(gn, sd)| gn - sd)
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
    added(cauchy, &leg, beta)
}

/// One Powell dogleg step; `region` carries between steps (the region grows to `3 |h|` on a ratio above 0.75 and
/// halves to `0.5 |h|` below 0.25 or on a rejection); up to 60 trials. `None` on a stall.
pub fn dogleg_step(
    lin: &Linearization,
    x: &[f64],
    step_tolerance: f64,
    region: &mut f64,
    cost: &dyn Fn(&[f64]) -> f64,
) -> Option<Vec<f64>> {
    let gauss_newton = lin.svd.damped_step(&lin.residuals, 0.0, lin.cut);
    let gradient = lin.gradient();
    let jg = lin.times(&gradient);
    let (gg, jgjg) = (dot(&gradient, &gradient), dot(&jg, &jg));
    let cauchy: Vec<f64> = if jgjg > 0.0 {
        gradient.iter().map(|c| -gg / jgjg * c).collect()
    } else {
        vec![0.0; x.len()]
    };
    for _ in 0..60 {
        let step = dogleg_point(&gauss_newton, &cauchy, &gradient, *region);
        let jh = lin.times(&step);
        let predicted = -dot(&lin.residuals, &jh) - 0.5 * dot(&jh, &jh);
        let actual = lin.cost - cost(&added(x, &step, 1.0));
        let step_norm = norm(&step);
        if predicted > 0.0 && actual > 0.0 {
            let ratio = actual / predicted;
            if ratio > 0.75 {
                *region = region.max(3.0 * step_norm);
            } else if ratio < 0.25 {
                *region = 0.5 * step_norm;
            }
            return Some(step);
        }
        if is_small_step(&step, x, step_tolerance) {
            return None;
        }
        *region = 0.5 * step_norm;
    }
    None
}

/// The step method of [`least_squares`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepMethod {
    #[default]
    LevenbergMarquardt,
    GaussNewton,
    Dogleg,
}

/// Options of [`least_squares`]; the defaults are the sketch solver's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeastSquaresOptions {
    pub method: StepMethod,
    /// Converged when `|r| <= residual_tolerance`; default `1e-12`.
    pub residual_tolerance: f64,
    /// Stop on a step with [`is_small_step`] at this tolerance; default `1e-14`.
    pub step_tolerance: f64,
    /// The iteration ceiling; default 100.
    pub max_iterations: usize,
    /// A singular value at most this times the largest counts as zero; default `1e-9`.
    pub rank_tolerance: f64,
    /// The trust region the dogleg starts from; default 1.
    pub initial_region: f64,
    pub svd: SvdOptions,
}

impl Default for LeastSquaresOptions {
    fn default() -> Self {
        Self {
            method: StepMethod::default(),
            residual_tolerance: 1e-12,
            step_tolerance: 1e-14,
            max_iterations: 100,
            rank_tolerance: 1e-9,
            initial_region: 1.0,
            svd: SvdOptions::default(),
        }
    }
}

/// Why [`least_squares`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeastSquaresStop {
    /// `|r| <= residual_tolerance`.
    Residual,
    /// The last accepted step was small.
    SmallStep,
    /// The method found no step that decreases the cost.
    Stall,
    /// `max_iterations` reached.
    MaxIterations,
}

/// The end state of [`least_squares`].
#[derive(Debug, Clone, PartialEq)]
pub struct LeastSquaresResult {
    pub x: Vec<f64>,
    pub residuals: Vec<f64>,
    pub iterations: usize,
    pub stop: LeastSquaresStop,
}

/// Minimize `0.5 |r(x)|^2` from `start` by `options.method`, with the analytic Jacobian `jacobian(x)` by columns.
pub fn least_squares<R, J>(
    residuals: &R,
    jacobian: &J,
    start: &[f64],
    options: &LeastSquaresOptions,
) -> LeastSquaresResult
where
    R: Fn(&[f64]) -> Vec<f64>,
    J: Fn(&[f64]) -> Vec<Vec<f64>>,
{
    let cost = |at: &[f64]| {
        let r = residuals(at);
        0.5 * dot(&r, &r)
    };
    let mut x = start.to_vec();
    let mut damping = None;
    let mut region = options.initial_region;
    let finish = |x: Vec<f64>, iterations, stop| LeastSquaresResult {
        residuals: residuals(&x),
        x,
        iterations,
        stop,
    };
    for iteration in 0..options.max_iterations {
        let r = residuals(&x);
        if norm(&r) <= options.residual_tolerance {
            return finish(x, iteration, LeastSquaresStop::Residual);
        }
        let lin = Linearization::new(r, jacobian(&x), options.rank_tolerance, &options.svd);
        let step = match options.method {
            StepMethod::LevenbergMarquardt => {
                levenberg_marquardt_step(&lin, &x, options.step_tolerance, &mut damping, &cost)
            }
            StepMethod::GaussNewton => gauss_newton_step(&lin, &x, &cost),
            StepMethod::Dogleg => dogleg_step(&lin, &x, options.step_tolerance, &mut region, &cost),
        };
        let Some(step) = step else {
            return finish(x, iteration + 1, LeastSquaresStop::Stall);
        };
        let small = is_small_step(&step, &x, options.step_tolerance);
        x = added(&x, &step, 1.0);
        if small {
            return finish(x, iteration + 1, LeastSquaresStop::SmallStep);
        }
    }
    finish(x, options.max_iterations, LeastSquaresStop::MaxIterations)
}

#[cfg(test)]
mod tests {
    use super::*;

    const METHODS: [StepMethod; 3] = [
        StepMethod::LevenbergMarquardt,
        StepMethod::GaussNewton,
        StepMethod::Dogleg,
    ];

    fn rosenbrock(x: &[f64]) -> Vec<f64> {
        vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
    }

    fn rosenbrock_jacobian(x: &[f64]) -> Vec<Vec<f64>> {
        vec![vec![-20.0 * x[0], -1.0], vec![10.0, 0.0]]
    }

    #[test]
    fn every_method_converges_on_rosenbrock() {
        for method in METHODS {
            let options = LeastSquaresOptions {
                method,
                max_iterations: 500,
                ..LeastSquaresOptions::default()
            };
            let out = least_squares(&rosenbrock, &rosenbrock_jacobian, &[-1.2, 1.0], &options);
            assert_eq!(out.stop, LeastSquaresStop::Residual, "{method:?}: {out:?}");
            assert!(
                (out.x[0] - 1.0).abs() < 1e-10 && (out.x[1] - 1.0).abs() < 1e-10,
                "{method:?}: {out:?}"
            );
        }
    }

    /// Overdetermined line fit `y = a + b t` through four points: the normal equations' solution, with a nonzero
    /// residual there (`t = 0..3`, `y = 0.4, 2.1, 3.2, 4.5`).
    #[test]
    fn every_method_reaches_the_analytic_linear_least_squares_solution() {
        let t = [0.0, 1.0, 2.0, 3.0];
        let y = [0.4, 2.1, 3.2, 4.5];
        let residuals = |x: &[f64]| {
            t.iter()
                .zip(&y)
                .map(|(ti, yi)| x[0] + x[1] * ti - yi)
                .collect::<Vec<_>>()
        };
        let jacobian = |_: &[f64]| vec![vec![1.0; 4], t.to_vec()];
        // Normal equations: [[4, 6], [6, 14]] (a, b) = (10.2, 22.0) -> a = 0.54, b = 1.34.
        let (a, b) = (0.54, 1.34);
        for method in METHODS {
            let options = LeastSquaresOptions {
                method,
                ..LeastSquaresOptions::default()
            };
            let out = least_squares(&residuals, &jacobian, &[0.0, 0.0], &options);
            assert_ne!(
                out.stop,
                LeastSquaresStop::MaxIterations,
                "{method:?}: {out:?}"
            );
            assert!(
                (out.x[0] - a).abs() < 1e-9 && (out.x[1] - b).abs() < 1e-9,
                "{method:?}: {out:?}"
            );
        }
    }

    #[test]
    fn dogleg_point_stays_on_the_region_boundary() {
        let point = dogleg_point(&[3.0, 4.0], &[0.5, 0.0], &[-1.0, 0.0], 2.0);
        assert!((norm(&point) - 2.0).abs() < 1e-14);
        assert_eq!(
            dogleg_point(&[0.3, 0.4], &[0.1, 0.0], &[-1.0, 0.0], 2.0),
            vec![0.3, 0.4]
        );
        assert_eq!(
            dogleg_point(&[3.0, 4.0], &[3.0, 0.0], &[-1.0, 0.0], 2.0),
            vec![2.0, 0.0]
        );
    }

    #[test]
    fn dogleg_point_is_the_zero_step_without_a_region_or_a_gradient() {
        assert_eq!(
            dogleg_point(&[3.0, 4.0], &[0.0, 0.0], &[0.0, 0.0], 0.0),
            vec![0.0, 0.0]
        );
        assert_eq!(
            dogleg_point(&[3.0, 4.0], &[0.5, 0.0], &[-1.0, 0.0], -1.0),
            vec![0.0, 0.0]
        );
    }
}
