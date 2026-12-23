//! Variable-order BDF / NDF, orders 1..=5, in the fixed-leading-coefficient form over modified
//! divided differences (Shampine-Reichelt, "The MATLAB ODE Suite", SIAM Journal on Scientific
//! Computing 18, 1997; the `ode15s` scheme).
//!
//! The history is the backward-difference array `D` at a uniform width; a width change
//! re-interpolates it (`D <- (R U)^T D`). One step predicts `y = sum D_j`, solves
//! `d - c f(t, y_pred + d) = -psi` (with `c = h / alpha_k`) by simplified Newton on
//! `I - c J`, and estimates the error as `error_const_k * d`. Order changes are considered
//! after `k + 1` equal steps, choosing among `k - 1`, `k`, `k + 1` by the largest admissible
//! width. The Jacobian is refreshed only when Newton fails on a stale one.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::{
    first_width, min_width, raw_first_width, rms, Context, StiffError, StiffOptions, StiffProblem,
};
use crate::dense::DenseLu;

pub const MAX_ORDER: usize = 5;
const NEWTON_MAX: usize = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
/// The NDF `kappa` coefficients of Shampine-Reichelt (order 5 stays plain BDF).
const NDF_KAPPA: [f64; MAX_ORDER + 1] = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0];

struct Coefficients {
    gamma: [f64; MAX_ORDER + 1],
    alpha: [f64; MAX_ORDER + 1],
    error_const: [f64; MAX_ORDER + 2],
}

#[allow(clippy::cast_precision_loss)]
fn coefficients(ndf: bool) -> Coefficients {
    let kappa = if ndf { NDF_KAPPA } else { [0.0; MAX_ORDER + 1] };
    let mut gamma = [0.0; MAX_ORDER + 1];
    for k in 1..=MAX_ORDER {
        gamma[k] = gamma[k - 1] + 1.0 / k as f64;
    }
    let mut alpha = [0.0; MAX_ORDER + 1];
    let mut error_const = [0.0; MAX_ORDER + 2];
    for k in 0..=MAX_ORDER {
        alpha[k] = (1.0 - kappa[k]) * gamma[k];
        error_const[k] = kappa[k] * gamma[k] + 1.0 / (k + 1) as f64;
    }
    error_const[MAX_ORDER + 1] = 1.0 / (MAX_ORDER + 2) as f64;
    Coefficients {
        gamma,
        alpha,
        error_const,
    }
}

/// The `(order+1)^2` row-major interpolation matrix of a width change by `factor`.
#[allow(clippy::cast_precision_loss)]
fn interpolation(order: usize, factor: f64) -> Vec<f64> {
    let m = order + 1;
    let mut r = vec![0.0; m * m];
    r[..m].fill(1.0);
    for i in 1..m {
        for j in 0..m {
            let entry = if j == 0 {
                0.0
            } else {
                (i as f64 - 1.0 - factor * j as f64) / i as f64
            };
            r[i * m + j] = r[(i - 1) * m + j] * entry;
        }
    }
    r
}

/// Rescale the difference history `d` (rows of `n`) from width `h` to `factor * h`.
fn change_width(d: &mut [Vec<f64>], order: usize, factor: f64) {
    let m = order + 1;
    let (r, u) = (interpolation(order, factor), interpolation(order, 1.0));
    let mut ru = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            ru[i * m + j] = (0..m).map(|k| r[i * m + k] * u[k * m + j]).sum();
        }
    }
    let n = d[0].len();
    let updated: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            (0..n)
                .map(|col| (0..m).map(|j| ru[j * m + i] * d[j][col]).sum())
                .collect()
        })
        .collect();
    for (row, new) in d.iter_mut().zip(updated) {
        *row = new;
    }
}

fn factor_newton(jac: &[f64], n: usize, c: f64, t: f64) -> Option<DenseLu> {
    let _ = t;
    let m: Vec<f64> = (0..n * n)
        .map(|q| f64::from(u8::from(q / n == q % n)) - c * jac[q])
        .collect();
    DenseLu::factor(&m, n)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(crate) fn run<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
    max_order: usize,
    ndf: bool,
) -> Result<(), StiffError<P::Error>> {
    let n = ctx.n;
    let co = coefficients(ndf);
    let direction = (t_end - t0).signum();
    let tol = ctx.newton_tolerance();
    let mut t = t0;
    let f0 = ctx.rhs(t, y0)?;
    let mut jac = ctx.jacobian(t, y0, &f0)?;
    let mut fresh = true;
    let mut unclipped_width = raw_first_width(options, y0, &f0, &ctx.scale(y0));
    let mut width = first_width(options, y0, &f0, &ctx.scale(y0), (t_end - t0).abs());
    let mut d = vec![vec![0.0; n]; MAX_ORDER + 3];
    d[0] = y0.to_vec();
    d[1] = f0.iter().map(|v| v * width * direction).collect();
    let (mut order, mut equal_steps) = (1usize, 0usize);
    let mut lu: Option<DenseLu> = None;
    while t != t_end {
        if ctx.stats.accepted >= options.max_steps {
            return Err(StiffError::StepBudget {
                time: t,
                steps: ctx.stats.accepted,
            });
        }
        let had_prior_accepted = ctx.stats.accepted >= 1;
        if width > options.max_step {
            change_width(&mut d, order, options.max_step / width);
            width = options.max_step;
            unclipped_width = options.max_step;
            equal_steps = 0;
            lu = None;
        }
        let pre_clip_width = unclipped_width.min(options.max_step);
        let mut rejected_here = false;
        // One accepted step.
        let (new_t, y_new, step_d, error, safety, clipped_to_end) = loop {
            if width < min_width(t) || !width.is_finite() {
                return Err(StiffError::StepTooSmall { time: t });
            }
            let mut new_t = t + direction * width;
            let clipped = if direction * (new_t - t_end) >= 0.0 {
                let was_clipped = width > (t_end - t).abs() || pre_clip_width > (t_end - t).abs();
                new_t = t_end;
                let ratio = (new_t - t).abs() / width;
                if (ratio - 1.0).abs() > 0.0 {
                    change_width(&mut d, order, ratio);
                    equal_steps = 0;
                    lu = None;
                }
                was_clipped
            } else {
                false
            };
            let h = new_t - t;
            width = h.abs();
            let predict: Vec<f64> = (0..n).map(|k| (0..=order).map(|j| d[j][k]).sum()).collect();
            let scale = ctx.scale(&predict);
            let psi: Vec<f64> = (0..n)
                .map(|k| (1..=order).map(|j| d[j][k] * co.gamma[j]).sum::<f64>() / co.alpha[order])
                .collect();
            let c = h / co.alpha[order];
            let outcome = loop {
                if lu.is_none() {
                    ctx.stats.factorizations += 1;
                    lu =
                        Some(factor_newton(&jac, n, c, t).ok_or(StiffError::Singular { time: t })?);
                }
                let solved = newton(ctx, lu.as_ref(), new_t, &predict, c, &psi, &scale, tol)?;
                if solved.is_some() || fresh {
                    break solved;
                }
                let f = ctx.rhs(new_t, &predict)?;
                jac = ctx.jacobian(new_t, &predict, &f)?;
                fresh = true;
                lu = None;
            };
            let Some((y_new, step_d, iterations)) = outcome else {
                rejected_here = true;
                ctx.stats.rejected += 1;
                width *= 0.5;
                unclipped_width = width;
                change_width(&mut d, order, 0.5);
                equal_steps = 0;
                lu = None;
                continue;
            };
            #[allow(clippy::cast_precision_loss)]
            let safety = 0.9 * (2.0 * NEWTON_MAX as f64 + 1.0)
                / (2.0 * NEWTON_MAX as f64 + iterations as f64);
            let scale = ctx.scale(&y_new);
            let err: Vec<f64> = step_d.iter().map(|v| co.error_const[order] * v).collect();
            let error = rms(&err, &scale);
            if error > 1.0 {
                rejected_here = true;
                ctx.stats.rejected += 1;
                #[allow(clippy::cast_precision_loss)]
                let factor = MIN_FACTOR.max(safety * error.powf(-1.0 / (order as f64 + 1.0)));
                width *= factor;
                unclipped_width = width;
                change_width(&mut d, order, factor);
                equal_steps = 0;
                lu = None;
                continue;
            }
            break (new_t, y_new, step_d, error, safety, clipped);
        };
        if !clipped_to_end {
            unclipped_width = width.min(options.max_step);
        }
        equal_steps += 1;
        t = new_t;
        fresh = false;
        ctx.record(t, &y_new);
        for k in 0..n {
            d[order + 2][k] = step_d[k] - d[order + 1][k];
            d[order + 1][k] = step_d[k];
        }
        for i in (0..=order).rev() {
            for k in 0..n {
                d[i][k] += d[i + 1][k];
            }
        }
        if t == t_end {
            #[allow(clippy::cast_precision_loss)]
            let single_proposed = (width
                * MAX_FACTOR.min(safety * error.max(1e-300).powf(-1.0 / (order as f64 + 1.0))))
            .min(options.max_step);
            ctx.suggested_next_step =
                Some(if clipped_to_end && had_prior_accepted && !rejected_here {
                    pre_clip_width
                } else if clipped_to_end && !rejected_here {
                    single_proposed.max(pre_clip_width).min(options.max_step)
                } else if equal_steps < order + 1 {
                    unclipped_width.min(options.max_step)
                } else {
                    single_proposed
                });
            break;
        }
        if equal_steps < order + 1 {
            continue;
        }
        let scale = ctx.scale(&y_new);
        let norm_of = |row: usize, k: usize| {
            let v: Vec<f64> = d[row].iter().map(|x| co.error_const[k] * x).collect();
            rms(&v, &scale)
        };
        let lower = if order > 1 {
            norm_of(order, order - 1)
        } else {
            f64::INFINITY
        };
        let higher = if order < max_order {
            norm_of(order + 2, order + 1)
        } else {
            f64::INFINITY
        };
        #[allow(clippy::cast_precision_loss)]
        let factors = [lower, error, higher]
            .iter()
            .enumerate()
            .map(|(i, e)| e.max(1e-300).powf(-1.0 / (order + i) as f64))
            .collect::<Vec<_>>();
        let (best, &top) = factors
            .iter()
            .enumerate()
            .fold(
                (1, &factors[1]),
                |acc, (i, f)| if *f > *acc.1 { (i, f) } else { acc },
            );
        order = order + best - 1;
        let factor = MAX_FACTOR.min(safety * top);
        width *= factor;
        unclipped_width = width.min(options.max_step);
        change_width(&mut d, order, factor);
        equal_steps = 0;
        lu = None;
    }
    Ok(())
}

/// Simplified Newton on `d - c f(t, predict + d) = -psi`; `None` when it does not converge.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn newton<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    lu: Option<&DenseLu>,
    t: f64,
    predict: &[f64],
    c: f64,
    psi: &[f64],
    scale: &[f64],
    tol: f64,
) -> Result<Option<(Vec<f64>, Vec<f64>, usize)>, StiffError<P::Error>> {
    let Some(lu) = lu else { return Ok(None) };
    let n = predict.len();
    let mut y = predict.to_vec();
    let mut d = vec![0.0; n];
    let mut previous: Option<f64> = None;
    for k in 0..NEWTON_MAX {
        let f = ctx.rhs(t, &y)?;
        if f.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let residual: Vec<f64> = (0..n).map(|i| c * f[i] - psi[i] - d[i]).collect();
        let dy = lu.solve(&residual);
        let norm = rms(&dy, scale);
        let rate = previous.map(|p| norm / p);
        if let Some(rate) = rate {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let remaining = (NEWTON_MAX - k) as i32;
            if rate >= 1.0 || rate.powi(remaining) / (1.0 - rate) * norm > tol {
                return Ok(None);
            }
        }
        for i in 0..n {
            y[i] += dy[i];
            d[i] += dy[i];
        }
        if norm == 0.0 || rate.is_some_and(|r| r / (1.0 - r) * norm < tol) {
            return Ok(Some((y, d, k + 1)));
        }
        previous = Some(norm);
    }
    Ok(None)
}
