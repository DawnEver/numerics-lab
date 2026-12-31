//! Classical 4th-order explicit Runge-Kutta (`RK4`) stepping, multi-column event-split marching,
//! and guarded substep loop orchestration.
//!
//! - [`rk4_step`] advances one state slice across `[t, t + h]`.
//! - [`march_explicit`] marches `n_steps` uniform substeps of width `h`.
//! - [`march_explicit_split`] marches `[n_states * n_cols]` column-major trajectories (or a single
//!   trajectory when `n_cols == 1`) with an optional per-column zero-crossing event indicator and
//!   2-pass clamped secant refinement of the crossing fraction `s in [1e-6, 1 - 1e-6]`, splitting
//!   only crossed columns into `[t, t + s h]` and `[t + s h, t + h]`.
//! - [`advance_in_substeps`] drives an outer duration loop while `remaining > min_remaining` and
//!   refuses non-positive progress (`took <= 0`), negative durations, or non-positive thresholds.

#![allow(clippy::many_single_char_names, clippy::float_cmp)]

use std::fmt;

const SECANT_MIN: f64 = 1.0e-6;
const SECANT_MAX: f64 = 1.0 - 1.0e-6;
const SPLIT_INTERIOR_EPS: f64 = 1.0e-12;

/// Failure modes of explicit RK4 marching and substep advancement.
#[derive(Debug, Clone, PartialEq)]
pub enum RkError<E> {
    /// Non-finite or inconsistent dimensions, times, durations, or substep progress.
    Invalid(&'static str),
    /// Callback error returned by the right-hand side, event function, or substep closure.
    Rhs(E),
}

impl<E: fmt::Display> fmt::Display for RkError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Rhs(err) => write!(f, "explicit RK callback error: {err}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for RkError<E> {}

fn eval_checked<F, E>(
    t: f64,
    y: &[f64],
    expected_len: usize,
    cb: &mut F,
    err_msg: &'static str,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let out = cb(t, y).map_err(RkError::Rhs)?;
    if out.len() != expected_len || out.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(err_msg));
    }
    Ok(out)
}

/// Advance `y` across `[t, t + h]` by one classical 4-stage order-4 Runge-Kutta step.
///
/// # Errors
/// [`RkError::Invalid`] if `t`, `h`, `y`, or any stage rate is non-finite or mismatched in length;
/// [`RkError::Rhs`] if `rhs` fails.
pub fn rk4_step<F, E>(t: f64, y: &[f64], h: f64, rhs: &mut F) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let n = y.len();
    if !t.is_finite() || !h.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(
            "rk4_step requires finite time, step width, and state entries",
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let k1 = eval_checked(
        t,
        y,
        n,
        rhs,
        "rk4_step rhs must return y.len() finite rates",
    )?;
    let y2: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k1[i]).collect();
    let k2 = eval_checked(
        t + 0.5 * h,
        &y2,
        n,
        rhs,
        "rk4_step rhs must return y.len() finite rates",
    )?;
    let y3: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k2[i]).collect();
    let k3 = eval_checked(
        t + 0.5 * h,
        &y3,
        n,
        rhs,
        "rk4_step rhs must return y.len() finite rates",
    )?;
    let y4: Vec<f64> = (0..n).map(|i| y[i] + h * k3[i]).collect();
    let k4 = eval_checked(
        t + h,
        &y4,
        n,
        rhs,
        "rk4_step rhs must return y.len() finite rates",
    )?;

    let scale = h / 6.0;
    let out: Vec<f64> = (0..n)
        .map(|i| y[i] + scale * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid("rk4_step produced a non-finite state"));
    }
    Ok(out)
}

/// March `y0` from `t0` through `n_steps` uniform classical RK4 steps of signed width `h`.
///
/// # Errors
/// As [`rk4_step`].
#[allow(clippy::cast_precision_loss)]
pub fn march_explicit<F, E>(
    t0: f64,
    y0: &[f64],
    h: f64,
    n_steps: usize,
    rhs: &mut F,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    if !t0.is_finite() || !h.is_finite() || y0.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(
            "march_explicit requires finite initial time, step width, and state entries",
        ));
    }
    let mut y = y0.to_vec();
    for step in 0..n_steps {
        let t = t0 + (step as f64) * h;
        y = rk4_step(t, &y, h, rhs)?;
    }
    Ok(y)
}

#[inline]
fn crossed_zero(g0: f64, g1: f64) -> bool {
    (g0 < 0.0 && g1 >= 0.0) || (g0 > 0.0 && g1 <= 0.0)
}

/// Advance a single column `col` (`[col * n_states .. (col + 1) * n_states]`) over `[t0, t0 + dt]`
/// strictly on the pre-crossing side using Ralston's 3-stage order-3 Runge-Kutta rule
/// (`c = [0, 1/2, 3/4]`, `b = [2/9, 1/3, 4/9]`), whose maximum stage abscissa `3/4 < 1` never
/// evaluates `rhs` on or past the discontinuity surface at `t0 + dt` while preserving `O(dt^4)`
/// single-step local accuracy (global order 4 across a finite number of switching events).
fn rk_pre_crossing_segment<F, E>(
    t0: f64,
    col_y0: &[f64],
    dt: f64,
    col: usize,
    n_states: usize,
    base_batch: &[f64],
    rhs: &mut F,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let total_len = base_batch.len();
    let lo = col * n_states;
    let hi = lo + n_states;
    let mut work = base_batch.to_vec();

    work[lo..hi].copy_from_slice(col_y0);
    let k1_all = eval_checked(
        t0,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k1 = &k1_all[lo..hi];

    for i in 0..n_states {
        work[lo + i] = col_y0[i] + 0.5 * dt * k1[i];
    }
    let k2_all = eval_checked(
        t0 + 0.5 * dt,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k2 = &k2_all[lo..hi];

    for i in 0..n_states {
        work[lo + i] = col_y0[i] + 0.75 * dt * k2[i];
    }
    let k3_all = eval_checked(
        t0 + 0.75 * dt,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k3 = &k3_all[lo..hi];

    let out: Vec<f64> = (0..n_states)
        .map(|i| col_y0[i] + dt * ((2.0 / 9.0) * k1[i] + (1.0 / 3.0) * k2[i] + (4.0 / 9.0) * k3[i]))
        .collect();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(
            "march_explicit_split produced a non-finite pre-crossing column state",
        ));
    }
    Ok(out)
}

/// Advance a single column `col` (`[col * n_states .. (col + 1) * n_states]`) over the
/// post-crossing segment `[t0, t0 + dt]` by classical RK4 with stage 1 nudged into the post-event
/// interior along `entering_velocity`.
#[allow(clippy::too_many_arguments)]
fn rk4_post_crossing_segment<F, E>(
    t0: f64,
    col_y0: &[f64],
    dt: f64,
    col: usize,
    n_states: usize,
    total_len: usize,
    base_batch: &[f64],
    entering_velocity: &[f64],
    rhs: &mut F,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let lo = col * n_states;
    let hi = lo + n_states;
    let mut work = base_batch.to_vec();

    let ds = SPLIT_INTERIOR_EPS * dt;
    for i in 0..n_states {
        work[lo + i] = col_y0[i] + ds * entering_velocity[i];
    }
    let k1_all = eval_checked(
        t0 + ds,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k1 = &k1_all[lo..hi];

    for i in 0..n_states {
        work[lo + i] = col_y0[i] + 0.5 * dt * k1[i];
    }
    let k2_all = eval_checked(
        t0 + 0.5 * dt,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k2 = &k2_all[lo..hi];

    for i in 0..n_states {
        work[lo + i] = col_y0[i] + 0.5 * dt * k2[i];
    }
    let k3_all = eval_checked(
        t0 + 0.5 * dt,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k3 = &k3_all[lo..hi];

    for i in 0..n_states {
        work[lo + i] = col_y0[i] + dt * k3[i];
    }
    let k4_all = eval_checked(
        t0 + dt,
        &work,
        total_len,
        rhs,
        "march_explicit_split rhs must return n_states * n_cols finite rates",
    )?;
    let k4 = &k4_all[lo..hi];

    let scale = dt / 6.0;
    let out: Vec<f64> = (0..n_states)
        .map(|i| col_y0[i] + scale * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(
            "march_explicit_split produced a non-finite post-crossing column state",
        ));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn split_crossed_column<F, G, E>(
    t: f64,
    h: f64,
    col: usize,
    n_states: usize,
    n_cols: usize,
    total_len: usize,
    y_batch: &[f64],
    probe_batch: &mut [f64],
    e0: f64,
    e1: f64,
    rhs: &mut F,
    ev: &mut G,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
    G: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let lo = col * n_states;
    let hi = lo + n_states;
    let col_y0 = &y_batch[lo..hi];

    let s_init = (e0 / (e0 - e1)).clamp(SECANT_MIN, SECANT_MAX);

    // Pass 1: probe on the pre-crossing side `sa = 0.5 * s_init` so kinked switching trajectories
    // estimate the pre-event slope without post-event slope contamination.
    let sa = (0.5 * s_init).clamp(SECANT_MIN, SECANT_MAX);
    let yma = rk_pre_crossing_segment(t, col_y0, sa * h, col, n_states, y_batch, rhs)?;
    probe_batch[lo..hi].copy_from_slice(&yma);
    let gma = eval_checked(
        t + sa * h,
        probe_batch,
        n_cols,
        ev,
        "march_explicit_split event callback must return n_cols finite values",
    )?[col];
    probe_batch[lo..hi].copy_from_slice(col_y0);

    let s = if gma == 0.0 {
        sa
    } else {
        let s_mid = if (gma - e0).abs() > 0.0 {
            (sa * e0 / (e0 - gma)).clamp(SECANT_MIN, SECANT_MAX)
        } else {
            s_init
        };
        // Pass 2: refine `s_mid` via secant / bracketed secant.
        let ymb = rk_pre_crossing_segment(t, col_y0, s_mid * h, col, n_states, y_batch, rhs)?;
        probe_batch[lo..hi].copy_from_slice(&ymb);
        let gmb = eval_checked(
            t + s_mid * h,
            probe_batch,
            n_cols,
            ev,
            "march_explicit_split event callback must return n_cols finite values",
        )?[col];
        probe_batch[lo..hi].copy_from_slice(col_y0);

        if gmb == 0.0 {
            s_mid
        } else if (e0 < 0.0) == (gmb < 0.0) {
            if (gmb - gma).abs() > 0.0 && (s_mid - sa).abs() > 0.0 {
                (s_mid - gmb * (s_mid - sa) / (gmb - gma)).clamp(SECANT_MIN, SECANT_MAX)
            } else {
                (s_mid + (1.0 - s_mid) * gmb / (gmb - e1)).clamp(SECANT_MIN, SECANT_MAX)
            }
        } else {
            let (s_left, g_left) = if (e0 < 0.0) == (gma < 0.0) {
                (sa, gma)
            } else {
                (0.0, e0)
            };
            (s_left + (s_mid - s_left) * g_left / (g_left - gmb)).clamp(SECANT_MIN, SECANT_MAX)
        }
    };

    let h1 = s * h;
    let h2 = (1.0 - s) * h;
    let y_split = rk_pre_crossing_segment(t, col_y0, h1, col, n_states, y_batch, rhs)?;
    let vel: Vec<f64> = (0..n_states)
        .map(|i| (y_split[i] - col_y0[i]) / h1)
        .collect();
    rk4_post_crossing_segment(
        t + h1,
        &y_split,
        h2,
        col,
        n_states,
        total_len,
        y_batch,
        &vel,
        rhs,
    )
}

/// March `[n_states * n_cols]` column-major trajectories (`y[col * n_states + state]`; pass
/// `n_cols = 1` for a single trajectory) through `n_steps` uniform steps of signed width `h`,
/// splitting any column whose event indicator crosses zero into `[t, t + s * h]` and
/// `[t + s * h, t + h]` via 2-pass clamped secant refinement (`s in [1e-6, 1 - 1e-6]`).
///
/// When `event` is `None`, delegates directly to [`march_explicit`]. When `Some(ev)` is provided,
/// `ev(t, y)` returns `n_cols` finite scalar indicator values (one per column).
///
/// # Errors
/// [`RkError::Invalid`] if dimensions disagree (`n_states == 0`, `n_cols == 0`, or
/// `y0.len() != n_states * n_cols`) or any input/callback value is non-finite; [`RkError::Rhs`] on
/// callback errors.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn march_explicit_split<F, G, E>(
    t0: f64,
    y0: &[f64],
    n_states: usize,
    n_cols: usize,
    h: f64,
    n_steps: usize,
    rhs: &mut F,
    event: Option<&mut G>,
) -> Result<Vec<f64>, RkError<E>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
    G: FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
{
    let Some(total_len) = n_states.checked_mul(n_cols) else {
        return Err(RkError::Invalid("n_states * n_cols overflowed"));
    };
    if n_states == 0 || n_cols == 0 || y0.len() != total_len {
        return Err(RkError::Invalid(
            "march_explicit_split requires n_states >= 1, n_cols >= 1, and y0.len() == n_states * n_cols",
        ));
    }
    let Some(ev) = event else {
        return march_explicit(t0, y0, h, n_steps, rhs);
    };
    if !t0.is_finite() || !h.is_finite() || y0.iter().any(|v| !v.is_finite()) {
        return Err(RkError::Invalid(
            "march_explicit_split requires finite initial time, step width, and state entries",
        ));
    }
    if n_steps == 0 || h == 0.0 {
        return Ok(y0.to_vec());
    }

    let mut y = y0.to_vec();
    let mut g_curr = eval_checked(
        t0,
        &y,
        n_cols,
        ev,
        "march_explicit_split event callback must return n_cols finite values",
    )?;

    for step in 0..n_steps {
        let t = t0 + (step as f64) * h;
        let y_trial = rk4_step(t, &y, h, rhs)?;
        let g_next = eval_checked(
            t + h,
            &y_trial,
            n_cols,
            ev,
            "march_explicit_split event callback must return n_cols finite values",
        )?;

        if !(0..n_cols).any(|c| crossed_zero(g_curr[c], g_next[c])) {
            y = y_trial;
            g_curr = g_next;
            continue;
        }

        let mut y_merged = y_trial;
        let mut probe_batch = y.clone();
        for col in 0..n_cols {
            let (e0, e1) = (g_curr[col], g_next[col]);
            if !crossed_zero(e0, e1) {
                continue;
            }
            let y_end = split_crossed_column(
                t,
                h,
                col,
                n_states,
                n_cols,
                total_len,
                &y,
                &mut probe_batch,
                e0,
                e1,
                rhs,
                ev,
            )?;
            y_merged[col * n_states..(col + 1) * n_states].copy_from_slice(&y_end);
        }

        y = y_merged;
        g_curr = eval_checked(
            t + h,
            &y,
            n_cols,
            ev,
            "march_explicit_split event callback must return n_cols finite values",
        )?;
    }

    Ok(y)
}

/// Drive a duration `duration >= 0` in caller-sized substeps `step(elapsed, remaining) -> Result<took, E>`
/// while `duration - elapsed > min_remaining`, returning the number of substeps executed.
///
/// # Errors
/// [`RkError::Invalid`] if `duration` is negative or non-finite, `min_remaining` is non-positive or
/// non-finite, or `step` returns non-finite or non-positive progress (`took <= 0.0`);
/// [`RkError::Rhs`] if `step` returns an error.
pub fn advance_in_substeps<F, E>(
    duration: f64,
    min_remaining: f64,
    mut step: F,
) -> Result<usize, RkError<E>>
where
    F: FnMut(f64, f64) -> Result<f64, E>,
{
    if !duration.is_finite() || duration < 0.0 {
        return Err(RkError::Invalid(
            "advance_in_substeps requires a finite non-negative duration",
        ));
    }
    if !min_remaining.is_finite() || min_remaining <= 0.0 {
        return Err(RkError::Invalid(
            "advance_in_substeps requires a finite strictly positive min_remaining",
        ));
    }
    if duration == 0.0 {
        return Ok(0);
    }
    let mut elapsed = 0.0_f64;
    let mut substeps = 0usize;
    while duration - elapsed > min_remaining {
        let remaining = duration - elapsed;
        let took = step(elapsed, remaining).map_err(RkError::Rhs)?;
        if !took.is_finite() || took <= 0.0 {
            return Err(RkError::Invalid(
                "advance_in_substeps callback must return finite positive progress (took > 0)",
            ));
        }
        substeps += 1;
        if took >= remaining {
            break;
        }
        elapsed += took;
    }
    Ok(substeps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn rk4_step_and_march_explicit_converge_at_fourth_order() {
        // y' = [y1, -y0] (harmonic oscillator), y(0) = [1, 0], exact y(2) = [cos(2), -sin(2)].
        let mut rhs = |_t: f64, y: &[f64]| -> Result<Vec<f64>, ()> { Ok(vec![y[1], -y[0]]) };
        let exact = [2.0_f64.cos(), -2.0_f64.sin()];

        let mut errors = Vec::new();
        for &n_steps in &[10usize, 20, 40, 80] {
            let h = 2.0 / (n_steps as f64);
            let y_end = march_explicit(0.0, &[1.0, 0.0], h, n_steps, &mut rhs).unwrap();
            let err = (y_end[0] - exact[0]).hypot(y_end[1] - exact[1]);
            errors.push(err);
        }
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            assert!(
                (order - 4.0).abs() < 0.05,
                "expected 4th-order RK4 convergence, observed {order:.3} ({errors:?})"
            );
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn march_explicit_split_resolves_piecewise_switching_discontinuities_across_multiple_columns() {
        // Column 0: time-switched rate y' = (t < 0.137) ? 2.5 : -1.2, event g = t - 0.137.
        // Column 1: state-switched diode rate y' = (y < 0.5) ? 2.0 : 0.4, event g = y - 0.5
        //           (crosses y = 0.5 at t_cross = 0.25).
        // Column 2: smooth decay y' = -y (no crossing, event g = 1.0 > 0).
        let t_cross0 = 0.137_f64;
        let total_t = 0.4_f64;
        let n_steps = 5usize;
        let h = total_t / (n_steps as f64); // h = 0.08; neither 0.137 nor 0.25 lands on a grid point!

        let mut rhs = |t: f64, y: &[f64]| -> Result<Vec<f64>, ()> {
            let r0 = if t < t_cross0 { 2.5 } else { -1.2 };
            let r1 = if y[1] < 0.5 { 2.0 } else { 0.4 };
            let r2 = -y[2];
            Ok(vec![r0, r1, r2])
        };
        let mut event =
            |t: f64, y: &[f64]| -> Result<Vec<f64>, ()> { Ok(vec![t - t_cross0, y[1] - 0.5, 1.0]) };

        let y0 = [0.0, 0.0, 1.0];
        let unsplit = march_explicit(0.0, &y0, h, n_steps, &mut rhs).unwrap();
        let split =
            march_explicit_split(0.0, &y0, 1, 3, h, n_steps, &mut rhs, Some(&mut event)).unwrap();

        let exact0 = 2.5 * t_cross0 + (-1.2) * (total_t - t_cross0);
        let exact1 = 0.5 + 0.4 * (total_t - 0.25);
        let exact2 = (-total_t).exp();

        let err_unsplit0 = (unsplit[0] - exact0).abs();
        let err_split0 = (split[0] - exact0).abs();
        assert!(
            err_unsplit0 > 1.0e-2 && err_split0 < 1.0e-14,
            "col 0 time-switch: unsplit {err_unsplit0:e} vs split {err_split0:e}"
        );

        let err_unsplit1 = (unsplit[1] - exact1).abs();
        let err_split1 = (split[1] - exact1).abs();
        assert!(
            err_unsplit1 > 1.0e-2 && err_split1 < 1.0e-14,
            "col 1 diode-switch: unsplit {err_unsplit1:e} vs split {err_split1:e}"
        );

        // Uncrossed column 2 is bit-identical to unsplit RK4.
        assert_eq!(split[2].to_bits(), unsplit[2].to_bits());
        assert!((split[2] - exact2).abs() < 1.0e-6);
    }

    #[test]
    fn advance_in_substeps_accumulates_duration_and_refuses_zero_or_invalid_progress() {
        let mut visited = Vec::new();
        let count = advance_in_substeps(1.0, 1.0e-12, |elapsed, remaining| -> Result<f64, ()> {
            visited.push((elapsed, remaining));
            Ok(remaining.min(0.35))
        })
        .unwrap();
        assert_eq!(count, 3);
        assert_eq!(visited.len(), 3);
        assert!((visited[2].0 - 0.7).abs() < 1.0e-15);

        // Zero duration performs zero substeps.
        assert_eq!(
            advance_in_substeps(0.0, 1.0e-12, |_, _| -> Result<f64, ()> {
                panic!("must not call step on zero duration")
            })
            .unwrap(),
            0
        );

        // Non-positive progress (`took <= 0`), negative duration, and non-positive `min_remaining`
        // are all refused with `RkError::Invalid`.
        assert!(matches!(
            advance_in_substeps(1.0, 1.0e-12, |_, _| -> Result<f64, ()> { Ok(0.0) }),
            Err(RkError::Invalid(_))
        ));
        assert!(matches!(
            advance_in_substeps(1.0, 1.0e-12, |_, _| -> Result<f64, ()> { Ok(-0.1) }),
            Err(RkError::Invalid(_))
        ));
        assert!(matches!(
            advance_in_substeps(-1.0, 1.0e-12, |_, _| -> Result<f64, ()> { Ok(0.1) }),
            Err(RkError::Invalid(_))
        ));
        assert!(matches!(
            advance_in_substeps(1.0, 0.0, |_, _| -> Result<f64, ()> { Ok(0.1) }),
            Err(RkError::Invalid(_))
        ));
    }
}
