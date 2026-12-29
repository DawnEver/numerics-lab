//! Linearly implicit Rosenbrock methods for stiff ODEs `y' = f(t, y)`.
//!
//! Five embedded pairs are provided:
//!
//! - **Rodas3** (Sandu et al., 1997): 4 stages, order 3(2), `gamma = 1/2`, exact rational
//!   coefficients, L-stable (`R(inf) = 0`) for both the order-3 advance and the embedded order-2
//!   error estimate, and stiffly accurate (`y_{n+1}` equals the final stage).
//! - **Rodas4** (Hairer & Wanner, *Solving ODEs II*, IV.7, Table 6.4): 6 stages, order 4(3),
//!   `gamma = 1/4`, L-stable for both the order-4 advance and the embedded order-3 estimate, and
//!   stiffly accurate.
//! - **Rosenbrock12** (`ROS2`; Verwer, Spee, Blom and Hundsdorfer, *SIAM J. Sci. Comput.* 20,
//!   1999): 2 stages, order 2(1), `gamma = 1 + 1/sqrt(2)`, L-stable for the advance
//!   (`R_hat(inf) = 1 - 1/gamma`).
//! - **Rosenbrock23** (`ROS3`; Sandu et al., *Atmos. Environ.* 31, 1997): 3 stages with stage
//!   reuse between stages 2 and 3 (only 2 `rhs` evaluations per step), order 3(2), L-stable for
//!   the advance (`R_hat(inf) = 1/2`).
//! - **Rosenbrock34** (Shampine, *ACM TOMS* 8, 1982; Hairer & Wanner IV.7, Table 7.2): 4 stages
//!   with stage reuse between stages 3 and 4 (only 3 `rhs` evaluations per step), order 4(3),
//!   `gamma = 1/2`, A-stable with strong stiff damping (`R(inf) = 1/3`, `R_hat(inf) = -1/3`).
//!
//! Every step solves `s` linear systems against ONE factored matrix `(1 / (gamma * h)) I - J`
//! using the `u_i = sum_{j<=i} gamma_{ij} k_j` transformation (zero Newton iterations and zero
//! extra matrix-vector products `J * k_j`). Non-autonomous time dependence `df/dt` is estimated
//! at the start of each step via a scaled forward difference when `gamma_i != 0`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::{min_width, raw_first_width, rms, Context, StiffError, StiffOptions, StiffProblem};
use crate::dense::DenseLu;

/// Transformed Rosenbrock tableau in the Hairer-Wanner `(a_tilde, c_mat)` form where
/// `u = Gamma * k`, `Gamma^{-1} = (1 / gamma) I - C`, and `A = a_tilde * Gamma`.
struct Tableau<const S: usize> {
    gamma: f64,
    /// Stage time abscissae `alpha_i = sum_{j<i} a_{ij}`.
    alpha: [f64; S],
    /// Non-autonomous time-derivative weights `gamma_i = sum_{j<=i} gamma_{ij}`.
    gamma_i: [f64; S],
    /// Strictly lower-triangular state combination `a_tilde[i][j]` (`j < i`).
    a_tilde: [[f64; S]; S],
    /// Strictly lower-triangular linear-combination matrix `c[i][j]` (`j < i`), entering the
    /// stage RHS as `+(1 / h) * sum_{j<i} c[i][j] * u_j`.
    c_mat: [[f64; S]; S],
    /// Advance weights `y_{n+1} = y_n + sum_i m[i] * u_i`.
    m: [f64; S],
    /// Embedded error weights `err = sum_i e[i] * u_i`.
    e: [f64; S],
    /// Exponent `1 / (q + 1)` (where `q` is the embedded error order) for the elementary
    /// step-size controller `err^(-1 / (q + 1))`.
    error_exponent: f64,
}

/// Sandu et al. (1997) `Rodas3`: 4-stage, order 3(2), `gamma = 1/2`, L-stable, stiffly accurate.
///
/// Constructed from exact rational `A`, `Gamma`, `b`, `b_hat` via `Gamma^{-1} = 2 I - C`:
/// - `gamma = 1/2`, `g21 = 1`, `g31 = -1/4`, `g32 = -1/4`, `g41 = 1/12`, `g42 = 1/12`, `g43 = -2/3`
/// - `a21 = 0`, `a31 = 1`, `a32 = 0`, `a41 = 3/4`, `a42 = -1/4`, `a43 = 1/2`
/// - `b = [5/6, -1/6, -1/6, 1/2]`, `b_hat = [3/4, -1/4, 1/2, 0]`.
const fn rodas3_tableau() -> Tableau<4> {
    // Gamma^{-1}:
    //   row 0: [ 2,    0,    0,  0]
    //   row 1: [-4,    2,    0,  0]
    //   row 2: [-1,    1,    2,  0]
    //   row 3: [-1,    1, 8/3,   2]
    // Since Gamma^{-1} = (1/gamma) I - C, c[i][j] = -(Gamma^{-1})[i][j] for j < i.
    let c_mat = [
        [0.0, 0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0],
        [1.0, -1.0, -8.0 / 3.0, 0.0],
    ];
    // a_tilde = A * Gamma^{-1}:
    //   row 0: [0, 0, 0, 0]
    //   row 1: [0, 0, 0, 0]
    //   row 2: [2, 0, 0, 0]
    //   row 3: [2, 0, 1, 0]
    let a_tilde = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 1.0, 0.0],
    ];
    // m = b^T * Gamma^{-1} = [2, 0, 1, 1] (since stiffly accurate: y_new = y_4 + u_3)
    // m_hat = b_hat^T * Gamma^{-1} = [2, 0, 1, 0]
    // e = m - m_hat = [0, 0, 0, 1]
    Tableau {
        gamma: 0.5,
        alpha: [0.0, 0.0, 1.0, 1.0],
        gamma_i: [0.5, 1.5, 0.0, 0.0],
        a_tilde,
        c_mat,
        m: [2.0, 0.0, 1.0, 1.0],
        e: [0.0, 0.0, 0.0, 1.0],
        error_exponent: 1.0 / 3.0,
    }
}

/// Hairer & Wanner (1996, Table 6.4) `Rodas4`: 6-stage, order 4(3), `gamma = 1/4`, L-stable,
/// stiffly accurate.
const fn rodas4_tableau() -> Tableau<6> {
    let a51 = 1.221_224_509_226_641e+00;
    let a52 = 6.019_134_481_288_629e+00;
    let a53 = 1.253_708_332_932_087e+01;
    let a54 = -6.878_860_361_058_95e-1;
    let a_tilde = [
        [0.0; 6],
        [1.544, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            9.466_785_280_815_826e-01,
            2.557_011_698_983_284e-01,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            3.314_825_187_068_521e+00,
            2.896_124_015_972_201e+00,
            9.986_419_139_977_817e-01,
            0.0,
            0.0,
            0.0,
        ],
        [a51, a52, a53, a54, 0.0, 0.0],
        [a51, a52, a53, a54, 1.0, 0.0],
    ];
    let c_mat = [
        [0.0; 6],
        [-5.668_8, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            -2.430_093_356_833_875e+00,
            -2.063_599_157_091_915e-01,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            -1.073_529_058_151_375e-01,
            -9.594_562_251_023_355e+00,
            -2.047_028_614_809_616e+01,
            0.0,
            0.0,
            0.0,
        ],
        [
            7.496_443_313_967_647e+00,
            -1.024_680_431_464_352e+01,
            -3.399_990_352_819_905e+01,
            1.170_890_893_206_16e1,
            0.0,
            0.0,
        ],
        [
            8.083_246_795_921_522e+00,
            -7.981_132_988_064_893e+00,
            -3.152_159_432_874_371e+01,
            1.631_930_543_123_136e+01,
            -6.058_818_238_834_054e+00,
            0.0,
        ],
    ];
    Tableau {
        gamma: 0.25,
        alpha: [0.0, 0.386, 0.21, 0.63, 1.0, 1.0],
        gamma_i: [0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0],
        a_tilde,
        c_mat,
        m: [a51, a52, a53, a54, 1.0, 1.0],
        e: [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        error_exponent: 0.25,
    }
}

/// Verwer et al. (1999) `ROS2`: 2 stages, order 2(1), `gamma = 1 + 1/sqrt(2)`, L-stable; the
/// embedded solution is the first stage alone, `y_n + k_1`.
const fn rosenbrock12_tableau() -> Tableau<2> {
    let gamma = 1.0 + std::f64::consts::FRAC_1_SQRT_2;
    Tableau {
        gamma,
        alpha: [0.0, 1.0],
        gamma_i: [gamma, -gamma],
        a_tilde: [[0.0, 0.0], [1.0 / gamma, 0.0]],
        c_mat: [[0.0, 0.0], [-2.0 / gamma, 0.0]],
        m: [1.5 / gamma, 0.5 / gamma],
        e: [0.5 / gamma, 0.5 / gamma],
        error_exponent: 0.5,
    }
}

/// Sandu et al. (1997) `ROS3`: 3 stages, order 3(2), L-stable, `gamma` the root of
/// `x^3 - 3 x^2 + 3 x / 2 - 1 / 6` in `(1/3, 1/2)`, stage reuse between stages 2 and 3 (2 `rhs`
/// calls per step).
const fn rosenbrock23_tableau() -> Tableau<3> {
    let gamma = 0.435_866_521_508_459;
    Tableau {
        gamma,
        alpha: [0.0, gamma, gamma],
        gamma_i: [gamma, 0.242_919_964_548_168_05, 2.185_138_002_766_406],
        a_tilde: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        c_mat: [
            [0.0, 0.0, 0.0],
            [-1.015_617_108_387_770_3, 0.0, 0.0],
            [4.075_995_645_253_77, 9.207_679_429_833_08, 0.0],
        ],
        m: [1.0, 6.169_794_704_382_824_5, -0.427_722_565_432_185_73],
        e: [0.5, -2.907_955_871_680_547, 0.223_540_698_978_115_7],
        error_exponent: 1.0 / 3.0,
    }
}

/// Shampine (1982, *ACM TOMS* 8, 93-113; Hairer & Wanner IV.7, Table 7.2) `Rosenbrock34`:
/// 4 stages, order 4(3), `gamma = 1/2`, stage reuse between stages 3 and 4 (3 `rhs` calls per step).
const fn rosenbrock34_tableau() -> Tableau<4> {
    let a_tilde = [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [48.0 / 25.0, 6.0 / 25.0, 0.0, 0.0],
        [48.0 / 25.0, 6.0 / 25.0, 0.0, 0.0],
    ];
    let c_mat = [
        [0.0, 0.0, 0.0, 0.0],
        [-8.0, 0.0, 0.0, 0.0],
        [372.0 / 25.0, 12.0 / 5.0, 0.0, 0.0],
        [-112.0 / 125.0, -54.0 / 125.0, -2.0 / 5.0, 0.0],
    ];
    Tableau {
        gamma: 0.5,
        alpha: [0.0, 1.0, 3.0 / 5.0, 3.0 / 5.0],
        gamma_i: [0.5, -1.5, 121.0 / 50.0, 29.0 / 250.0],
        a_tilde,
        c_mat,
        m: [19.0 / 9.0, 0.5, 25.0 / 108.0, 125.0 / 108.0],
        e: [17.0 / 54.0, 7.0 / 36.0, 0.0, 125.0 / 108.0],
        error_exponent: 0.25,
    }
}

/// Factor `(1 / (gamma * h)) I - J`.
fn factor_matrix<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    jac: &[f64],
    gamma: f64,
    h: f64,
    t: f64,
) -> Result<DenseLu, StiffError<P::Error>> {
    let n = ctx.n;
    let inv_gh = 1.0 / (gamma * h);
    let mut mat = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            mat[r * n + c] = -jac[r * n + c];
        }
        mat[r * n + r] += inv_gh;
    }
    ctx.stats.factorizations += 1;
    DenseLu::factor(&mat, n).ok_or(StiffError::Singular { time: t })
}

/// Evaluate one Rosenbrock step of width `h` at `(t, y)` given `f0`, `jac`, and `df_dt`.
/// Returns `(y_next, error_norm)`.
#[allow(clippy::too_many_arguments)]
fn trial_step<P: StiffProblem, const S: usize>(
    ctx: &mut Context<'_, P>,
    tab: &Tableau<S>,
    t: f64,
    y: &[f64],
    f0: &[f64],
    jac: &[f64],
    df_dt: &[f64],
    h: f64,
) -> Result<(Vec<f64>, f64), StiffError<P::Error>> {
    let n = ctx.n;
    let lu = factor_matrix(ctx, jac, tab.gamma, h, t)?;
    let mut stages: Vec<Vec<f64>> = Vec::with_capacity(S);
    let mut y_stage = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    let mut prev_f_stage: Option<Vec<f64>> = None;

    for i in 0..S {
        let same_as_f0 =
            i == 0 || (tab.alpha[i] == 0.0 && tab.a_tilde[i][..i].iter().all(|&a| a == 0.0));
        let same_as_prev = i > 0
            && tab.alpha[i] == tab.alpha[i - 1]
            && tab.a_tilde[i][i - 1] == 0.0
            && tab.a_tilde[i][..i - 1] == tab.a_tilde[i - 1][..i - 1];
        let f_stage = if same_as_f0 {
            f0.to_vec()
        } else if same_as_prev {
            prev_f_stage
                .as_ref()
                .expect("previous stage evaluated")
                .clone()
        } else {
            y_stage.copy_from_slice(y);
            for (j, u_j) in stages.iter().enumerate() {
                let a = tab.a_tilde[i][j];
                if a != 0.0 {
                    for k in 0..n {
                        y_stage[k] += a * u_j[k];
                    }
                }
            }
            ctx.rhs(t + tab.alpha[i] * h, &y_stage)?
        };

        rhs.copy_from_slice(&f_stage);
        prev_f_stage = Some(f_stage);
        let gi = tab.gamma_i[i];
        if gi != 0.0 {
            let h_gi = h * gi;
            for k in 0..n {
                rhs[k] += h_gi * df_dt[k];
            }
        }
        let inv_h = 1.0 / h;
        for (j, u_j) in stages.iter().enumerate() {
            let c = tab.c_mat[i][j];
            if c != 0.0 {
                let c_over_h = c * inv_h;
                for k in 0..n {
                    rhs[k] += c_over_h * u_j[k];
                }
            }
        }
        stages.push(lu.solve(&rhs));
    }

    let mut y_next = y.to_vec();
    let mut err_vec = vec![0.0; n];
    for i in 0..S {
        let mi = tab.m[i];
        let ei = tab.e[i];
        if mi != 0.0 {
            for k in 0..n {
                y_next[k] += mi * stages[i][k];
            }
        }
        if ei != 0.0 {
            for k in 0..n {
                err_vec[k] += ei * stages[i][k];
            }
        }
    }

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

fn run_tableau<P: StiffProblem, const S: usize>(
    ctx: &mut Context<'_, P>,
    tab: &Tableau<S>,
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
            let (y_next, error) = trial_step(ctx, tab, t, &y, &f0, &jac, &df_dt, h)?;
            let finite = y_next.iter().all(|v| v.is_finite()) && error.is_finite();
            if finite && error <= 1.0 {
                t = if current_hit { t_end } else { t + h };
                y = y_next;
                ctx.record(t, &y);
                let max_grow = if rejected_here { 1.0 } else { 6.0 };
                let factor = if error == 0.0 {
                    max_grow
                } else {
                    (0.9 * error.powf(-tab.error_exponent)).clamp(0.2, max_grow)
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
                f0 = ctx.rhs(t, &y)?;
                width = proposed;
                break;
            }
            rejected_here = true;
            ctx.stats.rejected += 1;
            let shrink = if finite && error > 0.0 {
                (0.9 * error.powf(-tab.error_exponent)).clamp(0.1, 0.5)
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

/// Integrate with `Rodas3` (4-stage, order 3(2), L-stable, stiffly accurate).
pub(crate) fn run_rodas3<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let tab = rodas3_tableau();
    run_tableau(ctx, &tab, t0, y0, t_end, options)
}

/// Integrate with `Rodas4` (6-stage, order 4(3), L-stable, stiffly accurate).
pub(crate) fn run_rodas4<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let tab = rodas4_tableau();
    run_tableau(ctx, &tab, t0, y0, t_end, options)
}

/// Integrate with `Rosenbrock12` (Verwer et al. 1999, 2-stage, order 2(1), L-stable).
pub(crate) fn run_rosenbrock12<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let tab = rosenbrock12_tableau();
    run_tableau(ctx, &tab, t0, y0, t_end, options)
}

/// Integrate with `Rosenbrock23` (Sandu et al. 1997, 3-stage with stage reuse, order 3(2), L-stable).
pub(crate) fn run_rosenbrock23<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let tab = rosenbrock23_tableau();
    run_tableau(ctx, &tab, t0, y0, t_end, options)
}

/// Integrate with `Rosenbrock34` (Shampine 1982, 4-stage with stage reuse, order 4(3)).
pub(crate) fn run_rosenbrock34<P: StiffProblem>(
    ctx: &mut Context<'_, P>,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    options: &StiffOptions,
) -> Result<(), StiffError<P::Error>> {
    let tab = rosenbrock34_tableau();
    run_tableau(ctx, &tab, t0, y0, t_end, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::DenseLu;

    #[allow(clippy::too_many_lines)]
    fn verify_order_and_stability<const S: usize>(
        tab: &Tableau<S>,
        order: usize,
        expected_r_inf: f64,
        expected_r_inf_hat: f64,
    ) {
        // Reconstruct Gamma^{-1} = (1 / gamma) I - C, then Gamma = (Gamma^{-1})^{-1}.
        let mut g_inv = vec![0.0; S * S];
        for i in 0..S {
            g_inv[i * S + i] = 1.0 / tab.gamma;
            for j in 0..i {
                g_inv[i * S + j] = -tab.c_mat[i][j];
            }
        }
        let lu = DenseLu::factor(&g_inv, S).unwrap();
        let mut g = [[0.0; S]; S];
        for col in 0..S {
            let mut e = vec![0.0; S];
            e[col] = 1.0;
            let x = lu.solve(&e);
            for row in 0..S {
                g[row][col] = x[row];
            }
        }
        // A = a_tilde * Gamma, beta = A + Gamma.
        let mut a = [[0.0; S]; S];
        let mut beta = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                let mut sum = 0.0;
                for k in 0..S {
                    sum += tab.a_tilde[i][k] * g[k][j];
                }
                a[i][j] = sum;
                beta[i][j] = sum + g[i][j];
            }
        }
        // b = m^T * Gamma, b_hat = (m - e)^T * Gamma.
        let mut b = [0.0; S];
        let mut b_hat = [0.0; S];
        for j in 0..S {
            for i in 0..S {
                b[j] += tab.m[i] * g[i][j];
                b_hat[j] += (tab.m[i] - tab.e[i]) * g[i][j];
            }
        }
        // Check alpha and gamma_i consistency.
        for i in 0..S {
            let a_row: f64 = a[i].iter().sum();
            let g_row: f64 = g[i].iter().sum();
            assert!((a_row - tab.alpha[i]).abs() < 1e-13, "alpha[{i}]");
            assert!((g_row - tab.gamma_i[i]).abs() < 1e-13, "gamma_i[{i}]");
        }
        let beta_row: [f64; S] = std::array::from_fn(|i| beta[i].iter().sum());
        // Order 1 & 2.
        assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let o2: f64 = (0..S).map(|i| b[i] * beta_row[i]).sum();
        assert!((o2 - 0.5).abs() < 1e-13);
        // Order 3 (when requested).
        let o3a: f64 = (0..S).map(|i| b[i] * tab.alpha[i].powi(2)).sum();
        assert!(order < 3 || (o3a - 1.0 / 3.0).abs() < 1e-13);
        let o3b: f64 = (0..S)
            .map(|i| b[i] * (0..S).map(|j| beta[i][j] * beta_row[j]).sum::<f64>())
            .sum();
        assert!(order < 3 || (o3b - 1.0 / 6.0).abs() < 1e-13);
        // Order 4 (when requested).
        if order >= 4 {
            let o4a: f64 = (0..S).map(|i| b[i] * tab.alpha[i].powi(3)).sum();
            assert!((o4a - 0.25).abs() < 1e-13);
            let o4b: f64 = (0..S)
                .map(|i| b[i] * tab.alpha[i] * (0..S).map(|j| a[i][j] * beta_row[j]).sum::<f64>())
                .sum();
            assert!((o4b - 1.0 / 8.0).abs() < 1e-13);
            let o4c: f64 = (0..S)
                .map(|i| {
                    b[i] * (0..S)
                        .map(|j| beta[i][j] * tab.alpha[j].powi(2))
                        .sum::<f64>()
                })
                .sum();
            assert!((o4c - 1.0 / 12.0).abs() < 1e-13);
            let o4d: f64 = (0..S)
                .map(|i| {
                    b[i] * (0..S)
                        .map(|j| beta[i][j] * (0..S).map(|k| beta[j][k] * beta_row[k]).sum::<f64>())
                        .sum::<f64>()
                })
                .sum();
            assert!((o4d - 1.0 / 24.0).abs() < 1e-13);
        }
        // L-stability: R(inf) = 1 - b^T beta^{-1} 1 == 0 (for both advance and embedded).
        let beta_flat: Vec<f64> = beta.iter().flatten().copied().collect();
        let beta_lu = DenseLu::factor(&beta_flat, S).unwrap();
        let w = beta_lu.solve(&vec![1.0; S]);
        let r_inf = 1.0 - (0..S).map(|i| b[i] * w[i]).sum::<f64>();
        let r_inf_hat = 1.0 - (0..S).map(|i| b_hat[i] * w[i]).sum::<f64>();
        assert!(
            (r_inf - expected_r_inf).abs() < 1e-13,
            "R(inf) = {r_inf}, expected {expected_r_inf}"
        );
        assert!(
            (r_inf_hat - expected_r_inf_hat).abs() < 1e-13,
            "R_hat(inf) = {r_inf_hat}, expected {expected_r_inf_hat}"
        );
        // Embedded order (order - 1) conditions up to order 3.
        assert!((b_hat.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let o2_hat: f64 = (0..S).map(|i| b_hat[i] * beta_row[i]).sum();
        assert!(order < 3 || (o2_hat - 0.5).abs() < 1e-13);
        if order >= 4 {
            let o3a_hat: f64 = (0..S).map(|i| b_hat[i] * tab.alpha[i].powi(2)).sum();
            assert!((o3a_hat - 1.0 / 3.0).abs() < 1e-13);
            let o3b_hat: f64 = (0..S)
                .map(|i| b_hat[i] * (0..S).map(|j| beta[i][j] * beta_row[j]).sum::<f64>())
                .sum();
            assert!((o3b_hat - 1.0 / 6.0).abs() < 1e-13);
        }
    }

    #[test]
    fn every_tableau_satisfies_its_order_and_stability_conditions() {
        verify_order_and_stability(&rodas3_tableau(), 3, 0.0, 0.0);
        verify_order_and_stability(&rodas4_tableau(), 4, 0.0, 0.0);
        let gamma = 1.0 + std::f64::consts::FRAC_1_SQRT_2;
        verify_order_and_stability(&rosenbrock12_tableau(), 2, 0.0, 1.0 - 1.0 / gamma);
        verify_order_and_stability(&rosenbrock23_tableau(), 3, 0.0, 0.5);
        verify_order_and_stability(&rosenbrock34_tableau(), 4, 1.0 / 3.0, -1.0 / 3.0);
    }
}
