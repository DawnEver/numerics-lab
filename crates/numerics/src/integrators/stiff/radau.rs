//! Radau IIA, 3 stages, order 5 (Hairer-Wanner, *Solving ODEs II*, IV.8 and the RADAU5 code).
//!
//! The stage increments `Z_i = Y_i - y_n` solve `Z = h (A x I) F(y_n + Z)`. Simplified Newton
//! iterates on the real `3n x 3n` matrix `I - h (A x J)` with one frozen Jacobian `J`; its
//! dense LU is kept while `h` does not change (a growth factor in `[1, 1.2]` keeps `h`, as
//! RADAU5 does). The embedded order-3 estimate is
//! `err = (I - gamma h J)^-1 (gamma h f(t_n, y_n) + gamma sum_i d_i Z_i)`, re-filtered once
//! through `f(t_n, y_n + err)` on the first step and after a rejection, where the plain
//! estimate overshoots on stiff components. Widths follow `0.9 err^(-1/4)`, damped by the
//! Newton iteration count and clamped to `[0.2, 8]`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::{min_width, raw_first_width, rms, Context, StiffError, StiffOptions, StiffProblem};
use crate::dense::DenseLu;

const NEWTON_MAX: usize = 7;

pub(crate) struct Tableau {
    c: [f64; 3],
    a: [[f64; 3]; 3],
    /// Error-estimate weights on `Z_i`.
    d: [f64; 3],
    /// The real eigenvalue of `A`.
    gamma: f64,
}

fn tableau() -> Tableau {
    let s6 = 6f64.sqrt();
    Tableau {
        c: [(4.0 - s6) / 10.0, (4.0 + s6) / 10.0, 1.0],
        a: [
            [
                (88.0 - 7.0 * s6) / 360.0,
                (296.0 - 169.0 * s6) / 1800.0,
                (-2.0 + 3.0 * s6) / 225.0,
            ],
            [
                (296.0 + 169.0 * s6) / 1800.0,
                (88.0 + 7.0 * s6) / 360.0,
                (-2.0 - 3.0 * s6) / 225.0,
            ],
            [(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
        ],
        d: [
            -(13.0 + 7.0 * s6) / 3.0,
            (-13.0 + 7.0 * s6) / 3.0,
            -1.0 / 3.0,
        ],
        gamma: (6.0 + 81f64.cbrt() - 9f64.cbrt()) / 30.0,
    }
}

/// One trial's outcome.
pub(crate) enum Attempt {
    Converged {
        state: Vec<f64>,
        error: f64,
        iterations: usize,
        theta: f64,
    },
    /// Newton stalled or diverged; the step must shrink or the Jacobian refresh.
    Diverged,
}

/// The frozen Jacobian, its factors at one width, and the Newton contraction memory.
pub(crate) struct Radau {
    tab: Tableau,
    pub(crate) jac: Vec<f64>,
    factors: Option<(f64, DenseLu, DenseLu)>,
    eta: f64,
}

impl Radau {
    pub(crate) fn new(jac: Vec<f64>) -> Self {
        Self {
            tab: tableau(),
            jac,
            factors: None,
            eta: 1.0,
        }
    }

    pub(crate) fn set_jacobian(&mut self, jac: Vec<f64>) {
        self.jac = jac;
        self.factors = None;
    }

    fn factor<P: StiffProblem>(
        &mut self,
        ctx: &mut Context<'_, P>,
        t: f64,
        h: f64,
    ) -> Result<(), StiffError<P::Error>> {
        if self
            .factors
            .as_ref()
            .is_some_and(|(at, _, _)| (at - h).abs() <= 1e-10 * h.abs())
        {
            return Ok(());
        }
        let n = ctx.n;
        let m = 3 * n;
        let mut big = vec![0.0; m * m];
        for bi in 0..3 {
            for bj in 0..3 {
                let w = h * self.tab.a[bi][bj];
                for r in 0..n {
                    for c in 0..n {
                        let ident = if bi == bj && r == c { 1.0 } else { 0.0 };
                        big[(bi * n + r) * m + bj * n + c] = ident - w * self.jac[r * n + c];
                    }
                }
            }
        }
        let small: Vec<f64> = (0..n * n)
            .map(|q| f64::from(u8::from(q / n == q % n)) - self.tab.gamma * h * self.jac[q])
            .collect();
        ctx.stats.factorizations += 2;
        let big = DenseLu::factor(&big, m).ok_or(StiffError::Singular { time: t })?;
        let small = DenseLu::factor(&small, n).ok_or(StiffError::Singular { time: t })?;
        self.factors = Some((h, big, small));
        Ok(())
    }

    /// One trial of width `h` (signed) from `(t, y)` with `f0 = f(t, y)`; `refine` re-filters a
    /// failing error estimate (first step, after a rejection).
    pub(crate) fn attempt<P: StiffProblem>(
        &mut self,
        ctx: &mut Context<'_, P>,
        t: f64,
        y: &[f64],
        f0: &[f64],
        h: f64,
        refine: bool,
    ) -> Result<Attempt, StiffError<P::Error>> {
        self.factor(ctx, t, h)?;
        let n = ctx.n;
        let scale = ctx.scale(y);
        let tol = ctx.newton_tolerance();
        let mut z = vec![0.0; 3 * n];
        let mut stage = vec![0.0; n];
        let mut rates = vec![0.0; 3 * n];
        let mut previous = f64::NAN;
        let mut eta = self.eta.max(f64::EPSILON).powf(0.8);
        let mut theta = 0.0;
        let mut converged = 0;
        for iteration in 1..=NEWTON_MAX {
            for i in 0..3 {
                for k in 0..n {
                    stage[k] = y[k] + z[i * n + k];
                }
                let f = ctx.rhs(t + self.tab.c[i] * h, &stage)?;
                if f.iter().any(|v| !v.is_finite()) {
                    return Ok(Attempt::Diverged);
                }
                rates[i * n..(i + 1) * n].copy_from_slice(&f);
            }
            let residual: Vec<f64> = (0..3 * n)
                .map(|q| {
                    let (i, k) = (q / n, q % n);
                    let weighted: f64 = (0..3).map(|j| self.tab.a[i][j] * rates[j * n + k]).sum();
                    h * weighted - z[q]
                })
                .collect();
            let delta = self
                .factors
                .as_ref()
                .map_or_else(Vec::new, |f| f.1.solve(&residual));
            let norm = rms(&delta, &scale);
            if iteration > 1 {
                theta = norm / previous;
                if theta >= 0.99 {
                    return Ok(Attempt::Diverged);
                }
                eta = theta / (1.0 - theta);
            }
            for (zq, dq) in z.iter_mut().zip(&delta) {
                *zq += dq;
            }
            if eta * norm <= tol || norm == 0.0 {
                converged = iteration;
                break;
            }
            previous = norm;
        }
        if converged == 0 {
            return Ok(Attempt::Diverged);
        }
        self.eta = eta;
        let state: Vec<f64> = (0..n).map(|k| y[k] + z[2 * n + k]).collect();
        let err_scale: Vec<f64> = ctx
            .scale(y)
            .iter()
            .zip(ctx.scale(&state))
            .map(|(a, b)| a.max(b))
            .collect();
        let tail: Vec<f64> = (0..n)
            .map(|k| self.tab.gamma * (0..3).map(|i| self.tab.d[i] * z[i * n + k]).sum::<f64>())
            .collect();
        let small = |rate: &[f64], factors: &Option<(f64, DenseLu, DenseLu)>| {
            let rhs: Vec<f64> = (0..n)
                .map(|k| self.tab.gamma * h * rate[k] + tail[k])
                .collect();
            factors.as_ref().map_or_else(Vec::new, |f| f.2.solve(&rhs))
        };
        let mut err = small(f0, &self.factors);
        let mut error = rms(&err, &err_scale);
        if error >= 1.0 && refine {
            let shifted: Vec<f64> = (0..n).map(|k| y[k] + err[k]).collect();
            let rate = ctx.rhs(t, &shifted)?;
            err = small(&rate, &self.factors);
            error = rms(&err, &err_scale);
        }
        Ok(Attempt::Converged {
            state,
            error,
            iterations: converged,
            theta,
        })
    }
}

pub(crate) fn run<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let direction = (t_end - t0).signum();
    let (mut t, mut y) = (t0, y0.to_vec());
    let mut f0 = ctx.rhs(t, &y)?;
    let mut radau = Radau::new(ctx.jacobian(t, &y, &f0)?);
    let mut fresh = true;
    let mut width = raw_first_width(options, &y, &f0, &ctx.scale(&y));
    let (mut first, mut rejected) = (true, false);
    while t != t_end {
        if ctx.stats.accepted >= options.max_steps {
            return Err(StiffError::StepBudget {
                time: t,
                steps: ctx.stats.accepted,
            });
        }
        let had_prior_accepted = ctx.stats.accepted >= 1;
        width = width.min(options.max_step);
        let pre_clip_width = width;
        if width < min_width(t) || !width.is_finite() {
            return Err(StiffError::StepTooSmall { time: t });
        }
        let clipped_to_end = (t_end - t).abs() <= width * (1.0 + 1e-12);
        let end = if clipped_to_end {
            t_end
        } else {
            t + direction * width
        };
        let h = end - t;
        match radau.attempt(ctx, t, &y, &f0, h, first || rejected)? {
            Attempt::Diverged => {
                ctx.stats.rejected += 1;
                if fresh {
                    width = h.abs() * 0.5;
                    rejected = true;
                } else {
                    radau.set_jacobian(ctx.jacobian(t, &y, &f0)?);
                    fresh = true;
                }
            }
            Attempt::Converged {
                state,
                error,
                iterations,
                theta,
            } => {
                #[allow(clippy::cast_precision_loss)]
                let damp =
                    (2.0 * NEWTON_MAX as f64 + 1.0) / (2.0 * NEWTON_MAX as f64 + iterations as f64);
                let factor = 0.9 * damp.min(1.0) * error.max(1e-10).powf(-0.25);
                if error < 1.0 {
                    t = end;
                    y = state;
                    ctx.record(t, &y);
                    let mut quot = factor.clamp(0.2, 8.0);
                    if rejected {
                        quot = quot.min(1.0);
                    }
                    // Keep the width (and its LU) on a mild growth.
                    let proposed = (if (1.0..=1.2).contains(&quot) {
                        h.abs()
                    } else {
                        h.abs() * quot
                    })
                    .min(options.max_step);
                    if t == t_end {
                        ctx.suggested_next_step =
                            Some(if clipped_to_end && had_prior_accepted && !rejected {
                                pre_clip_width
                            } else if clipped_to_end && !rejected {
                                proposed.max(pre_clip_width).min(options.max_step)
                            } else {
                                proposed
                            });
                        break;
                    }
                    f0 = ctx.rhs(t, &y)?;
                    width = proposed;
                    if theta > 1e-3 {
                        radau.set_jacobian(ctx.jacobian(t, &y, &f0)?);
                        fresh = true;
                    } else {
                        fresh = false;
                    }
                    first = false;
                    rejected = false;
                } else {
                    ctx.stats.rejected += 1;
                    width = h.abs() * factor.max(0.2);
                    rejected = true;
                }
            }
        }
    }
    Ok(())
}
