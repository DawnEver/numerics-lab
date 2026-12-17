//! Linearly implicit Euler (`EulerSI`) with step-doubling Richardson extrapolation and adaptive
//! error control for stiff ODE systems `y' = f(t, y)`.
//!
//! Each trial macro-step of width `h` evaluates one full linearly implicit step of width `h` and
//! two half-steps of width `h / 2` sharing the start-of-step Jacobian `J = df/dy(t, y)` and time
//! partial derivative `df/dt(t, y)`:
//!
//! ```text
//! ((1 / s) I - J) dy = f(t_sub, y_sub) + (s / 2) df/dt
//! ```
//!
//! Richardson local extrapolation `y_{n+1} = 2 y_{half,2} - y_{full}` raises the advance to
//! order 2 while preserving strict A- and L-stability (`R(z) = 2 / (1 - z/2)^2 - 1 / (1 - z)`,
//! `|R(i omega)| <= 1` for all real `omega` and `R(inf) = 0`), paired with the order-1 embedded
//! error estimate `err = y_{half,2} - y_{full}`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::{min_width, raw_first_width, rms, Context, StiffError, StiffOptions, StiffProblem};
use crate::dense::DenseLu;

/// Factor `(1 / s) I - J` for substep `s`.
fn factor_substep<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    jac: &[f64],
    s: f64,
    t: f64,
) -> Result<DenseLu, StiffError<P::Error>> {
    let n = ctx.n;
    let inv_s = 1.0 / s;
    let mut mat = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            mat[r * n + c] = -jac[r * n + c];
        }
        mat[r * n + r] += inv_s;
    }
    ctx.stats.factorizations += 1;
    DenseLu::factor(&mat, n).ok_or(StiffError::Singular { time: t })
}

/// Evaluate one step-doubled linearly implicit Euler trial of signed width `h`.
fn trial_step<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t: f64,
    y: &[f64],
    f0: &[f64],
    jac: &[f64],
    df_dt: &[f64],
    h: f64,
) -> Result<(Vec<f64>, f64), StiffError<P::Error>> {
    let n = ctx.n;

    // Full step of width `h`: ((1 / h) I - J) dy_full = f0 + (h / 2) df_dt.
    let lu_full = factor_substep(ctx, jac, h, t)?;
    let rhs_full: Vec<f64> = (0..n).map(|k| f0[k] + 0.5 * h * df_dt[k]).collect();
    let dy_full = lu_full.solve(&rhs_full);
    let y_full: Vec<f64> = (0..n).map(|k| y[k] + dy_full[k]).collect();

    // Two half-steps of width `h_half = h / 2`, reusing the single factor `((2 / h) I - J)`.
    let h_half = 0.5 * h;
    let lu_half = factor_substep(ctx, jac, h_half, t)?;
    let rhs_h1: Vec<f64> = (0..n).map(|k| f0[k] + 0.5 * h_half * df_dt[k]).collect();
    let dy_h1 = lu_half.solve(&rhs_h1);
    let y_mid: Vec<f64> = (0..n).map(|k| y[k] + dy_h1[k]).collect();

    let f_mid = ctx.rhs(t + h_half, &y_mid)?;
    let rhs_h2: Vec<f64> = (0..n).map(|k| f_mid[k] + 0.5 * h_half * df_dt[k]).collect();
    let dy_h2 = lu_half.solve(&rhs_h2);
    let y_half2: Vec<f64> = (0..n).map(|k| y_mid[k] + dy_h2[k]).collect();

    // Order-2 L-stable Richardson advance and order-1 error estimate.
    let y_next: Vec<f64> = (0..n).map(|k| 2.0 * y_half2[k] - y_full[k]).collect();
    let err_vec: Vec<f64> = (0..n).map(|k| y_half2[k] - y_full[k]).collect();

    let scale_lo = ctx.scale(y);
    let scale_hi = ctx.scale(&y_next);
    let scale: Vec<f64> = scale_lo
        .iter()
        .zip(&scale_hi)
        .map(|(&a, &b)| a.max(b))
        .collect();
    let error = rms(&err_vec, &scale);
    Ok((y_next, error))
}

/// Integrate `(t0, y0)` to `t_end` using linearly implicit Euler (`EulerSI`).
pub(crate) fn run<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let direction = (t_end - t0).signum();

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut f0 = ctx.rhs(t, &y)?;
    let scale0 = ctx.scale(&y);
    let mut width = raw_first_width(options, &y, &f0, &scale0);

    while (t_end - t).abs() > 0.0 {
        if ctx.stats.accepted >= options.max_steps {
            return Err(StiffError::StepBudget {
                time: t,
                steps: ctx.stats.accepted,
            });
        }
        let had_prior_accepted = ctx.stats.accepted >= 1;
        let pre_clip_width = width.min(options.max_step);
        let remaining = (t_end - t).abs();
        let hit_end = pre_clip_width >= remaining;
        let step_mag = if hit_end { remaining } else { pre_clip_width };
        if step_mag < min_width(t) && !hit_end {
            return Err(StiffError::StepTooSmall { time: t });
        }

        let jac = ctx.jacobian(t, &y, &f0)?;
        let df_dt = ctx.time_derivative(t, &y, &f0, direction * step_mag)?;

        let mut current_mag = step_mag;
        let mut current_hit = hit_end;
        let mut rejected_here = false;
        loop {
            let h = direction * current_mag;
            let (y_next, error) = trial_step(ctx, t, &y, &f0, &jac, &df_dt, h)?;
            let finite = y_next.iter().all(|v| v.is_finite()) && error.is_finite();
            if finite && error <= 1.0 {
                t = if current_hit { t_end } else { t + h };
                y = y_next;
                ctx.record(t, &y);

                let max_grow = if rejected_here { 1.0 } else { 4.0 };
                let factor = if error == 0.0 {
                    max_grow
                } else {
                    (0.9 * error.powf(-0.5)).clamp(0.2, max_grow)
                };
                let proposed = (current_mag * factor).min(options.max_step);
                if (t_end - t).abs() == 0.0 {
                    ctx.suggested_next_step =
                        Some(if current_hit && had_prior_accepted && !rejected_here {
                            pre_clip_width
                        } else if current_hit && !rejected_here {
                            proposed.max(pre_clip_width).min(options.max_step)
                        } else {
                            proposed
                        });
                    break;
                }
                width = proposed;
                f0 = ctx.rhs(t, &y)?;
                break;
            }
            rejected_here = true;
            ctx.stats.rejected += 1;
            let shrink = if finite && error > 0.0 {
                (0.9 * error.powf(-0.5)).clamp(0.1, 0.5)
            } else {
                0.25
            };
            current_mag *= shrink;
            current_hit = false;
            if current_mag < min_width(t) {
                return Err(StiffError::StepTooSmall { time: t });
            }
        }
    }

    Ok(())
}
