//! Linearly implicit Euler extrapolation (`SEULEX`, Hairer & Wanner, *Solving Ordinary
//! Differential Equations II*, IV.9).
//!
//! Extrapolates the autonomized linearly implicit Euler discretization
//!
//! ```text
//! ((1 / h) I - J) (y_{m+1} - y_m) = f(t + m h, y_m) + h df/dt,   m = 0, ..., n_j - 1
//! ```
//!
//! over the harmonic-like step-count sequence `n_seq = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]`
//! (`K_MAXX = 12`) in an Aitken-Neville table `T_{j,m} = T_{j,m-1} + (T_{j,m-1} - T_{j-1,m-1}) / (n_j / n_{j-m} - 1)`.
//! Step width and extrapolation column adapt jointly by minimizing the predicted work per unit
//! step `cost_j / H_j`, while the Jacobian `J` is reused across consecutive accepted steps
//! whenever the first-substep contraction monitor `theta` stays at or below `jac_redo`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::{min_width, raw_first_width, rms, Context, StiffError, StiffOptions, StiffProblem};
use crate::dense::DenseLu;

/// Maximum extrapolation order index (`12` extrapolations, sequence length `13`).
pub const K_MAXX: usize = 12;

/// Substep counts `n_j` (`j = 0..=K_MAXX`) of Hairer & Wanner `SEULEX`.
pub const N_SEQ: [usize; K_MAXX + 1] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];

const SAFE1: f64 = 0.93;
const SAFE2: f64 = 0.65;
const FAC_MIN: f64 = 0.1;
const FAC_MAX: f64 = 4.0;

/// Factor `(1 / h) I - J`.
fn factor_substep<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    jac: &[f64],
    h: f64,
    t: f64,
) -> Result<DenseLu, StiffError<P::Error>> {
    let n = ctx.n;
    let inv_h = 1.0 / h;
    let mut mat = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            mat[r * n + c] = -jac[r * n + c];
        }
        mat[r * n + r] += inv_h;
    }
    ctx.stats.factorizations += 1;
    DenseLu::factor(&mat, n).ok_or(StiffError::Singular { time: t })
}

struct SeulOutcome {
    state: Vec<f64>,
    theta: f64,
}

/// Execute `n_steps` linearly implicit Euler substeps across macro-step `H` (`h = H / n_steps`).
/// Returns `Ok(Some(SeulOutcome))` on finite completion or `Ok(None)` if an intermediate iterate
/// overflows or explodes.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn seul<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t: f64,
    y: &[f64],
    f0: &[f64],
    jac: &[f64],
    df_dt: &[f64],
    macro_h: f64,
    n_steps: usize,
    base_scale: &[f64],
    measure_theta: bool,
) -> Result<Option<SeulOutcome>, StiffError<P::Error>> {
    let n = ctx.n;
    let h = macro_h / (n_steps as f64);
    let inv_h = 1.0 / h;
    let lu = factor_substep(ctx, jac, h, t)?;

    let mut rhs = vec![0.0; n];
    for k in 0..n {
        rhs[k] = f0[k] + h * df_dt[k];
    }
    let dy0 = lu.solve(&rhs);
    if dy0.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }

    let mut y_curr: Vec<f64> = (0..n).map(|k| y[k] + dy0[k]).collect();
    let dy0_norm = rms(&dy0, base_scale);
    let mut theta = 0.0_f64;

    for m in 1..n_steps {
        let t_m = t + (m as f64) * h;
        let fm = ctx.rhs(t_m, &y_curr)?;
        if fm.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        if m == 1 && measure_theta && dy0_norm > 0.0 {
            // Exact operator contraction defect `r_jac = f(t + h, y_1) - (1 / h) dy_0`:
            // vanishes identically when `J` and `df/dt` match a linear system at any stiffness.
            let defect: Vec<f64> = (0..n).map(|k| fm[k] - inv_h * dy0[k]).collect();
            let filtered = lu.solve(&defect);
            theta = rms(&filtered, base_scale) / dy0_norm;
        }
        for k in 0..n {
            rhs[k] = fm[k] + h * df_dt[k];
        }
        let dy = lu.solve(&rhs);
        if dy.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        if rms(&dy, base_scale) > 1.0e15 {
            return Ok(None);
        }
        for k in 0..n {
            y_curr[k] += dy[k];
        }
    }

    if y_curr.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(SeulOutcome {
        state: y_curr,
        theta,
    }))
}

#[allow(clippy::cast_precision_loss)]
fn step_opt_and_work(current_mag: f64, err_j: f64, j: usize, cost_j: usize) -> (f64, f64) {
    let exp_j = 1.0 / (j as f64 + 1.0);
    let ratio = SAFE2 / err_j.max(1.0e-15);
    let fac = (SAFE1 * ratio.powf(exp_j)).clamp(FAC_MIN, FAC_MAX);
    let h_opt = current_mag * fac;
    let work = (cost_j as f64) / h_opt.max(f64::MIN_POSITIVE);
    (h_opt, work)
}

/// Integrate `(t0, y0)` to `t_end` using Hairer & Wanner's `SEULEX`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub(crate) fn run<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let n = ctx.n;
    let direction = (t_end - t0).signum();

    // Cumulative substep + factorization work weights per column j = 0..=K_MAXX.
    let mut cost = [0usize; K_MAXX + 1];
    cost[0] = n + N_SEQ[0] + 1;
    for j in 1..=K_MAXX {
        cost[j] = cost[j - 1] + N_SEQ[j] + 1;
    }

    let min_rtol = options
        .relative
        .iter()
        .copied()
        .filter(|r| *r > 0.0)
        .fold(1.0e-3_f64, f64::min);
    let jac_redo = min_rtol.clamp(1.0e-4, 1.0e-2);

    // Initial target extrapolation index in `2..=K_MAXX - 2` based on tolerance tightness.
    // Keeping `k_targ >= 2` ensures both `k_targ - 1 >= 1` and `k_targ` are evaluated so the
    // work-per-unit-step controller always has at least two columns to compare and can climb order.
    let log_tol = (-min_rtol.max(1.0e-15).log10()).clamp(1.0, 12.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut k_targ = ((0.6 * log_tol + 1.0) as usize).clamp(2, K_MAXX - 2);

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut f0 = ctx.rhs(t, &y)?;
    let mut jac = ctx.jacobian(t, &y, &f0)?;
    let mut fresh_jac = true;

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

        let mut current_mag = step_mag;
        let mut current_hit = hit_end;
        let mut rejected_here = false;

        loop {
            let macro_h = direction * current_mag;
            let df_dt = ctx.time_derivative(t, &y, &f0, macro_h)?;
            let base_scale = ctx.scale(&y);

            let max_col = (k_targ + 1).min(K_MAXX);
            let mut table: Vec<Vec<Vec<f64>>> = Vec::with_capacity(max_col + 1);
            let mut h_opt = [current_mag; K_MAXX + 1];
            let mut work = [f64::INFINITY; K_MAXX + 1];
            let mut step_theta = 0.0_f64;
            let mut accepted_col: Option<usize> = None;
            let mut need_jac_refresh = false;

            for j in 0..=max_col {
                let Some(SeulOutcome {
                    state: y_seul,
                    theta: theta_j,
                }) = seul(
                    ctx,
                    t,
                    &y,
                    &f0,
                    &jac,
                    &df_dt,
                    macro_h,
                    N_SEQ[j],
                    &base_scale,
                    j == 0,
                )?
                else {
                    need_jac_refresh = !fresh_jac;
                    break;
                };
                if j == 0 {
                    step_theta = theta_j;
                    if step_theta > 1.0 && !fresh_jac {
                        need_jac_refresh = true;
                        break;
                    }
                }

                let mut row = vec![vec![0.0; n]; j + 1];
                row[0] = y_seul;
                for m in 1..=j {
                    let ratio = (N_SEQ[j] as f64) / (N_SEQ[j - m] as f64) - 1.0;
                    for idx in 0..n {
                        row[m][idx] =
                            row[m - 1][idx] + (row[m - 1][idx] - table[j - 1][m - 1][idx]) / ratio;
                    }
                }
                table.push(row);

                if j == 0 {
                    continue;
                }

                let y_est = &table[j][j];
                if y_est.iter().any(|v| !v.is_finite()) {
                    need_jac_refresh = !fresh_jac;
                    break;
                }
                let hi_scale = ctx.scale(y_est);
                let scale: Vec<f64> = base_scale
                    .iter()
                    .zip(&hi_scale)
                    .map(|(&a, &b)| a.max(b))
                    .collect();
                let err_vec: Vec<f64> = (0..n)
                    .map(|idx| table[j][j][idx] - table[j][j - 1][idx])
                    .collect();
                let err = rms(&err_vec, &scale);
                if !err.is_finite() {
                    need_jac_refresh = !fresh_jac;
                    break;
                }
                let (ho, wk) = step_opt_and_work(current_mag, err, j, cost[j]);
                h_opt[j] = ho;
                work[j] = wk;

                if j == k_targ - 1 && k_targ > 2 {
                    if err <= 1.0 {
                        accepted_col = Some(j);
                        break;
                    }
                    let bound = ((N_SEQ[k_targ] * N_SEQ[max_col]) as f64
                        / (N_SEQ[0] * N_SEQ[0]) as f64)
                        .powi(2);
                    if err > bound {
                        need_jac_refresh = !fresh_jac;
                        break;
                    }
                } else if j == k_targ {
                    if err <= 1.0 {
                        accepted_col = Some(j);
                        break;
                    }
                    let bound = ((N_SEQ[max_col] as f64) / (N_SEQ[0] as f64)).powi(2);
                    if err > bound {
                        need_jac_refresh = !fresh_jac;
                        break;
                    }
                } else if j == max_col && err <= 1.0 {
                    accepted_col = Some(j);
                    break;
                }
            }

            if let Some(col) = accepted_col {
                let y_next = table[col][col].clone();
                t = if current_hit { t_end } else { t + macro_h };
                y = y_next;
                ctx.record(t, &y);

                // Work-per-unit-step order and step-size adaptation (Hairer & Wanner IV.9).
                let mut k_next = col;
                if col == 1 {
                    k_next = 2;
                } else if col <= k_targ {
                    if col > 2 && work[col - 1] < 0.8 * work[col] {
                        k_next = col - 1;
                    } else if col == k_targ
                        && !rejected_here
                        && col + 1 < K_MAXX
                        && work[col] < 0.95 * work[col - 1]
                    {
                        k_next = col + 1;
                    }
                } else {
                    if col > 2 && work[col - 1] < 0.8 * work[col] {
                        k_next = col - 1;
                    }
                    if col > 3 && work[col - 2] < 0.8 * work[k_next] {
                        k_next = col - 2;
                    }
                }
                k_next = k_next.clamp(2, K_MAXX - 1);

                let mut proposed = if k_next <= col {
                    h_opt[k_next]
                } else {
                    h_opt[col] * (cost[k_next] as f64) / (cost[col] as f64)
                };
                if rejected_here {
                    proposed = proposed.min(current_mag);
                }
                proposed = proposed.min(options.max_step);
                k_targ = k_next;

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
                if step_theta > jac_redo {
                    jac = ctx.jacobian(t, &y, &f0)?;
                    fresh_jac = true;
                } else {
                    fresh_jac = false;
                }
                break;
            }

            // Step rejected: refresh a frozen Jacobian once before shrinking, or shrink width.
            ctx.stats.rejected += 1;
            if need_jac_refresh && !fresh_jac {
                jac = ctx.jacobian(t, &y, &f0)?;
                fresh_jac = true;
                rejected_here = true;
                continue;
            }
            rejected_here = true;
            let best_known = h_opt[k_targ.min(table.len().saturating_sub(1)).max(1)];
            let shrunk = if table.len() > 1 && best_known.is_finite() && best_known > 0.0 {
                best_known.clamp(0.1 * current_mag, 0.5 * current_mag)
            } else {
                0.25 * current_mag
            };
            current_mag = shrunk;
            current_hit = false;
            if k_targ > 2 {
                k_targ -= 1;
            }
            if !fresh_jac {
                jac = ctx.jacobian(t, &y, &f0)?;
                fresh_jac = true;
            }
            if current_mag < min_width(t) {
                return Err(StiffError::StepTooSmall { time: t });
            }
        }
    }

    Ok(())
}
