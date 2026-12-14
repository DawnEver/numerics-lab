//! Is a periodic signal SETTLED in a window? Per-cycle statistics of a time grid, samples and a period.
//!
//! * [`cycle_midpoints`]: per full cycle, the detrended ripple and the midpoint.
//! * [`cycle_envelope`]: `(mean per-cycle ripple, drift of the per-cycle midpoint)`.
//! * [`per_cycle_drift`]: the spread of consecutive block means over the window mean.
//! * [`midpoint_shape`]: is a midpoint sequence a monotone RAMP or a SCATTER?
//! * [`settle_verdict`]: does a sweep of drift ratios SETTLE, or is the drift a FLOOR?
//! * [`sweep_windows`]: the sweep itself, one [`WindowRow`] per window start.
//!
//! A whole-window span adds ripple and slow drift together and cannot tell them apart; reading them
//! per cycle separates a ripple defect from a transient that has not decayed.

use super::{check_series, line_fit, mean, ptp, StatisticsError};

/// A cycle short of this fraction of its period is clipped, not sampled: the last sample of a full
/// cycle sits one step below its end, so an exactly complete cycle spans `period - dt`.
pub const FULL_CYCLE_FRACTION: f64 = 0.9;
/// A cycle needs more than this many samples to carry a ripple.
pub const CYCLE_MIN_SAMPLES: usize = 3;
/// A swept window needs more than this many samples to be read.
pub const WINDOW_MIN_SAMPLES: usize = 10;
/// A sweep needs at least this many windows for a verdict.
pub const VERDICT_MIN_WINDOWS: usize = 6;
/// Each end of a verdict holds at least this many windows: one row of a scattering statistic means nothing.
pub const VERDICT_MIN_END_WINDOWS: usize = 2;
/// Relative snap of a cycle phase: round-off in `t / period` must not file `k * period` under cycle `k - 1`.
const PHASE_SNAP: f64 = 1.0e-9;
/// Absolute slack on a window or block end against the last sample.
const END_SLACK: f64 = 1.0e-15;

fn select(times: &[f64], samples: &[f64], lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    times
        .iter()
        .zip(samples)
        .filter(|(&t, _)| t >= lo && t <= hi)
        .map(|(&t, &y)| (t, y))
        .unzip()
}

/// `(per-cycle detrended ripple, per-cycle midpoint)` over every FULL cycle of `times`.
///
/// A partial cycle at either end is clipped, so it never drags the mean ripple down; each cycle's own
/// linear trend is removed, so a slow mode is charged only its curvature, never its slope.
///
/// # Errors
/// A malformed series ([`StatisticsError::Input`]).
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
pub fn cycle_midpoints(
    times: &[f64],
    samples: &[f64],
    period: f64,
) -> Result<(Vec<f64>, Vec<f64>), StatisticsError> {
    check_series(times, samples, period)?;
    let t0 = times[0];
    #[allow(clippy::cast_possible_truncation)]
    let index: Vec<i64> = times
        .iter()
        .map(|&t| {
            let phase = (t - t0) / period;
            (phase + PHASE_SNAP * phase.abs().max(1.0)).floor() as i64
        })
        .collect();
    let (mut ripples, mut mids) = (Vec::new(), Vec::new());
    let mut start = 0;
    while start < index.len() {
        let mut stop = start;
        while stop < index.len() && index[stop] == index[start] {
            stop += 1;
        }
        let (t, y) = (&times[start..stop], &samples[start..stop]);
        start = stop;
        if t.len() <= CYCLE_MIN_SAMPLES || t[t.len() - 1] - t[0] < FULL_CYCLE_FRACTION * period {
            continue;
        }
        let (slope, offset) = line_fit(t, y);
        let detrended: Vec<f64> = t
            .iter()
            .zip(y)
            .map(|(&ti, &yi)| yi - (slope * ti + offset))
            .collect();
        ripples.push(ptp(&detrended));
        let low = y.iter().copied().fold(f64::INFINITY, f64::min);
        let high = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        mids.push(0.5 * (low + high));
    }
    Ok((ripples, mids))
}

/// `(mean per-cycle detrended peak-to-peak, peak-to-peak of the per-cycle midpoints)`; `(NaN, NaN)` with
/// no full cycle and a drift of 0 with one.
///
/// # Errors
/// A malformed series ([`StatisticsError::Input`]).
pub fn cycle_envelope(
    times: &[f64],
    samples: &[f64],
    period: f64,
) -> Result<(f64, f64), StatisticsError> {
    let (ripples, mids) = cycle_midpoints(times, samples, period)?;
    if ripples.is_empty() {
        return Ok((f64::NAN, f64::NAN));
    }
    let drift = if mids.len() > 1 { ptp(&mids) } else { 0.0 };
    Ok((mean(&ripples), drift))
}

/// The duration-weighted (trapezoidal) mean of `samples` over `times`: an adaptive grid packs samples
/// into fast edges, and a bare sample mean would weight those edges far beyond their duration.
///
/// # Errors
/// Propagates any [`crate::quadrature::TrajectoryQuadratureError`] when the grid or samples are
/// malformed.
pub fn time_weighted_mean(
    times: &[f64],
    samples: &[f64],
) -> Result<f64, crate::quadrature::TrajectoryQuadratureError> {
    let area = crate::quadrature::integrate_trajectory(
        times,
        samples,
        crate::quadrature::StepQuadratureRule::Trapezoidal,
    )?;
    Ok(area / (times[times.len() - 1] - times[0]))
}

/// The spread (peak-to-peak) of consecutive `block_periods`-period block means, each duration-weighted,
/// over the absolute mean of those block means. Zero for a signal that only ripples.
///
/// # Errors
/// A malformed series or `block_periods < 1` / `minimum_blocks < 2` ([`StatisticsError::Input`]);
/// fewer than `minimum_blocks` blocks fit ([`StatisticsError::Insufficient`]): a window this short
/// cannot be shown settled, and 0 would report the strongest settledness for the weakest reason.
pub fn per_cycle_drift(
    times: &[f64],
    samples: &[f64],
    period: f64,
    block_periods: usize,
    minimum_blocks: usize,
) -> Result<f64, StatisticsError> {
    check_series(times, samples, period)?;
    if block_periods < 1 || minimum_blocks < 2 {
        return Err(StatisticsError::Input(format!(
            "block_periods must be >= 1 and minimum_blocks >= 2 (a spread needs two blocks), \
             got {block_periods} and {minimum_blocks}"
        )));
    }
    let (t0, last) = (times[0], times[times.len() - 1]);
    let mut means = Vec::new();
    let mut k = 0usize;
    #[allow(clippy::cast_precision_loss)]
    let at = |k: usize| t0 + k as f64 * period;
    while at(k + block_periods) <= last + END_SLACK {
        let (t, y) = select(times, samples, at(k), at(k + block_periods));
        means.push(
            time_weighted_mean(&t, &y).map_err(|err| StatisticsError::Input(err.to_string()))?,
        );
        k += block_periods;
    }
    if means.len() < minimum_blocks {
        return Err(StatisticsError::Insufficient(format!(
            "the settledness check needs at least {minimum_blocks} blocks of {block_periods} periods, \
             got {} over t=[{t0:.6e}, {last:.6e}]; a window this short cannot be shown to be settled",
            means.len()
        )));
    }
    Ok(ptp(&means) / mean(&means).abs())
}

/// `(|trend| * (n - 1) / peak-to-peak, fraction of rising steps)` of a midpoint sequence.
///
/// A monotone ramp puts nearly all of its peak-to-peak in the linear trend and its rising fraction
/// near 0 or 1; a scatter puts almost none there and lands near 1/2. `(NaN, NaN)` under three points
/// (two points are monotone by construction); the trend is NaN for a flat sequence.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn midpoint_shape(midpoints: &[f64]) -> (f64, f64) {
    let n = midpoints.len();
    if n < 3 {
        return (f64::NAN, f64::NAN);
    }
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let (slope, _) = line_fit(&x, midpoints);
    let spread = ptp(midpoints);
    let trend = if spread > 0.0 {
        slope.abs() * (n - 1) as f64 / spread
    } else {
        f64::NAN
    };
    let rising = midpoints.windows(2).filter(|w| w[1] - w[0] > 0.0).count();
    (trend, rising as f64 / (n - 1) as f64)
}

/// What a sweep of drift ratios says about the drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleVerdict {
    /// The drift falls away: a later window moves past the startup transient.
    Settles,
    /// The drift stays: a floor of the signal, not a transient; a later window buys nothing.
    Floor,
}

impl SettleVerdict {
    /// The verdict's wire name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Settles => "settles",
            Self::Floor => "floor",
        }
    }
}

/// The median of `v` (`numpy.median`); a NaN anywhere makes it NaN.
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
fn median(v: &[f64]) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Does a sweep of drift/scale `ratios` SETTLE or is the drift a FLOOR?
///
/// The MEDIAN ratios of the first and of the last `max(floor(n * end_fraction), 2)` windows are
/// compared, never two rows: it SETTLES when the head is at least `drop_factor` times the tail.
///
/// # Errors
/// `drop_factor <= 1` or `end_fraction` outside `(0, 1/2]` ([`StatisticsError::Input`]); fewer than
/// [`VERDICT_MIN_WINDOWS`] ratios, or a head that is not positive and finite or a non-finite tail
/// ([`StatisticsError::Insufficient`]).
pub fn settle_verdict(
    ratios: &[f64],
    drop_factor: f64,
    end_fraction: f64,
) -> Result<SettleVerdict, StatisticsError> {
    if drop_factor.is_nan() || drop_factor <= 1.0 {
        return Err(StatisticsError::Input(format!(
            "drop_factor must be > 1, got {drop_factor}"
        )));
    }
    if !(end_fraction > 0.0 && end_fraction <= 0.5) {
        return Err(StatisticsError::Input(format!(
            "end_fraction must be in (0, 1/2], got {end_fraction}"
        )));
    }
    let n = ratios.len();
    if n < VERDICT_MIN_WINDOWS {
        return Err(StatisticsError::Insufficient(format!(
            "{n} window(s); at least {VERDICT_MIN_WINDOWS} are needed to say whether the drift settles"
        )));
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let count = ((n as f64 * end_fraction + 1.0e-9).floor() as usize).max(VERDICT_MIN_END_WINDOWS);
    let head = median(&ratios[..count]);
    let tail = median(&ratios[n - count..]);
    if !(head > 0.0 && head.is_finite() && tail.is_finite()) {
        return Err(StatisticsError::Insufficient(format!(
            "the sweep produced no usable ratio (head {head}, tail {tail})"
        )));
    }
    let fall = if tail > 0.0 {
        head / tail
    } else {
        f64::INFINITY
    };
    Ok(if fall < drop_factor {
        SettleVerdict::Floor
    } else {
        SettleVerdict::Settles
    })
}

/// One window of a sweep: its bounds and the single-signal statistics in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowRow {
    /// The window's first instant.
    pub start: f64,
    /// The window's last instant.
    pub end: f64,
    /// The sample mean of the window.
    pub mean: f64,
    /// [`cycle_envelope`]'s ripple.
    pub ripple: f64,
    /// [`cycle_envelope`]'s drift.
    pub drift: f64,
    /// [`midpoint_shape`]'s trend.
    pub trend: f64,
    /// [`midpoint_shape`]'s rising fraction.
    pub monotone_fraction: f64,
}

/// Slide a `width` window by `step` from the first sample and read the statistics in each window that
/// holds more than [`WINDOW_MIN_SAMPLES`] samples. A NECESSARY condition only.
///
/// # Errors
/// A malformed series or a width or step that is not positive ([`StatisticsError::Input`]).
pub fn sweep_windows(
    times: &[f64],
    samples: &[f64],
    period: f64,
    width: f64,
    step: f64,
) -> Result<Vec<WindowRow>, StatisticsError> {
    check_series(times, samples, period)?;
    if !(width > 0.0 && step > 0.0 && width.is_finite() && step.is_finite()) {
        return Err(StatisticsError::Input(format!(
            "width and step must be positive, got width {width} and step {step}"
        )));
    }
    let last = times[times.len() - 1];
    let mut rows = Vec::new();
    let mut start = times[0];
    while start + width <= last + END_SLACK {
        let end = start + width;
        let (t, y) = select(times, samples, start, end);
        if t.len() > WINDOW_MIN_SAMPLES {
            let (ripple, drift) = cycle_envelope(&t, &y, period)?;
            let (trend, monotone_fraction) = midpoint_shape(&cycle_midpoints(&t, &y, period)?.1);
            rows.push(WindowRow {
                start,
                end,
                mean: mean(&y),
                ripple,
                drift,
                trend,
                monotone_fraction,
            });
        }
        start += step;
    }
    Ok(rows)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn grid(n: usize, span: f64) -> Vec<f64> {
        (0..n).map(|i| span * i as f64 / (n - 1) as f64).collect()
    }

    /// `N` (odd) samples a period of `offset + amp cos(2 pi (t - c))`, `c = (N - 1) / 2N`: each cycle's
    /// samples `k + j / N` are symmetric about its center sample `j = (N - 1) / 2`, the cosine's peak, so
    /// the cycle carries no linear trend; its trough falls midway between two samples, so the sampled
    /// ripple is `amp (1 + cos(pi / N))` exactly and the midpoint `offset + amp (1 - cos(pi / N)) / 2`.
    fn centered_cosine(n: usize, periods: usize, offset: f64, amp: f64) -> (Vec<f64>, Vec<f64>) {
        let c = (n - 1) as f64 / (2 * n) as f64;
        let t: Vec<f64> = (0..=periods * n).map(|i| i as f64 / n as f64).collect();
        let y = t
            .iter()
            .map(|&s| offset + amp * (2.0 * PI * (s - c)).cos())
            .collect();
        (t, y)
    }

    #[test]
    fn a_pure_cosine_has_its_exact_envelope_and_no_drift() {
        let (n, amp) = (401, 2.0);
        let (t, y) = centered_cosine(n, 10, 3.0, amp);
        let (ripple, drift) = cycle_envelope(&t, &y, 1.0).unwrap();
        let want = amp * (1.0 + (PI / n as f64).cos());
        assert!((ripple - want).abs() < 1e-12, "{ripple} vs {want}");
        assert!(drift.abs() < 1e-12, "{drift}");
        assert_eq!(cycle_midpoints(&t, &y, 1.0).unwrap().1.len(), 10);
        let block = per_cycle_drift(&t, &y, 1.0, 2, 4).unwrap();
        assert!(block < 1e-12, "{block}");
    }

    #[test]
    fn a_partial_cycle_is_clipped() {
        let t = grid(1000 * 3 + 501, 3.5);
        let y: Vec<f64> = t.iter().map(|&s| (2.0 * PI * s).sin()).collect();
        assert_eq!(cycle_midpoints(&t, &y, 1.0).unwrap().0.len(), 3);
        assert!(cycle_envelope(&[0.0, 0.1], &[1.0, 2.0], 1.0)
            .unwrap()
            .0
            .is_nan());
    }

    #[test]
    fn a_linear_ramp_charges_no_ripple_and_its_whole_rise_to_drift() {
        let t = grid(5 * 100 + 1, 5.0);
        let y: Vec<f64> = t.iter().map(|&s| 2.0 * s).collect();
        let (ripples, mids) = cycle_midpoints(&t, &y, 1.0).unwrap();
        assert_eq!(ripples.len(), 5);
        assert!(ripples.iter().all(|r| r.abs() < 1e-12));
        // the midpoint of cycle k is 2k + 0.99 (each cycle's last sample sits one step below its end).
        let (_, drift) = cycle_envelope(&t, &y, 1.0).unwrap();
        assert!((drift - 8.0).abs() < 1e-12, "{drift}");
        let (trend, rising) = midpoint_shape(&mids);
        assert!((trend - 1.0).abs() < 1e-12 && (rising - 1.0).abs() < 1e-15);
    }

    #[test]
    fn a_decaying_exponential_has_its_analytic_block_drift() {
        // y = 1 + e^{-t/tau}; the mean over [k, k + 1] is 1 + tau e^{-k/tau} (1 - e^{-1/tau}).
        let tau = 2.0;
        let t = grid(4 * 20_000 + 1, 4.0);
        let y: Vec<f64> = t.iter().map(|&s| 1.0 + (-s / tau).exp()).collect();
        let m: Vec<f64> = (0..4)
            .map(|k| 1.0 + tau * (-f64::from(k) / tau).exp() * (1.0 - (-1.0 / tau).exp()))
            .collect();
        let want = (m[0] - m[3]) / (m.iter().sum::<f64>() / 4.0);
        let got = per_cycle_drift(&t, &y, 1.0, 1, 4).unwrap();
        assert!((got - want).abs() < 1e-8, "{got} vs {want}");
        assert!(matches!(
            per_cycle_drift(&t, &y, 1.0, 2, 4),
            Err(StatisticsError::Insufficient(_))
        ));
        assert!(matches!(
            per_cycle_drift(&t, &y, 1.0, 0, 4),
            Err(StatisticsError::Input(_))
        ));
    }

    #[test]
    fn a_scatter_is_not_a_ramp() {
        let (trend, rising) = midpoint_shape(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        assert!(trend < 0.2, "{trend}");
        assert!((rising - 0.5).abs() < 1e-12);
        assert!(midpoint_shape(&[1.0, 2.0]).0.is_nan());
        assert!(midpoint_shape(&[1.0, 1.0, 1.0]).0.is_nan());
    }

    #[test]
    fn the_verdict_compares_the_end_medians() {
        let third = 1.0 / 3.0;
        let falling = [0.8, 0.9, 0.7, 0.3, 0.1, 0.12];
        assert_eq!(
            settle_verdict(&falling, 2.0, third).unwrap(),
            SettleVerdict::Settles
        );
        let flat = [0.4, 0.38, 0.41, 0.39, 0.40, 0.37];
        assert_eq!(
            settle_verdict(&flat, 2.0, third).unwrap(),
            SettleVerdict::Floor
        );
        let to_zero = [0.8, 0.8, 0.5, 0.5, 0.0, 0.0];
        assert_eq!(
            settle_verdict(&to_zero, 2.0, third).unwrap(),
            SettleVerdict::Settles
        );
        assert!(matches!(
            settle_verdict(&falling[..5], 2.0, third),
            Err(StatisticsError::Insufficient(_))
        ));
        assert!(matches!(
            settle_verdict(&[0.0; 6], 2.0, third),
            Err(StatisticsError::Insufficient(_))
        ));
        assert!(matches!(
            settle_verdict(&falling, 1.0, third),
            Err(StatisticsError::Input(_))
        ));
        assert!(matches!(
            settle_verdict(&falling, 2.0, 0.6),
            Err(StatisticsError::Input(_))
        ));
    }

    #[test]
    fn a_sweep_of_a_cosine_reads_no_drift_and_of_a_decaying_offset_settles() {
        let n = 201;
        let (t, sine) = centered_cosine(n, 40, 0.0, 1.0);
        let rows = sweep_windows(&t, &sine, 1.0, 4.0, 2.0).unwrap();
        assert_eq!(rows.len(), 19);
        let want = 1.0 + (PI / n as f64).cos();
        assert!(rows
            .iter()
            .all(|r| r.drift.abs() < 1e-12 && (r.ripple - want).abs() < 1e-12));
        let decaying: Vec<f64> = t
            .iter()
            .map(|&s| (2.0 * PI * s).sin() + 5.0 * (-s / 4.0).exp())
            .collect();
        let rows = sweep_windows(&t, &decaying, 1.0, 4.0, 2.0).unwrap();
        let ratios: Vec<f64> = rows
            .iter()
            .map(|r| r.drift / r.ripple.max(r.drift))
            .collect();
        assert_eq!(
            settle_verdict(&ratios, 2.0, 1.0 / 3.0).unwrap(),
            SettleVerdict::Settles
        );
        assert!(sweep_windows(&t, &sine, 1.0, 0.0, 1.0).is_err());
        assert!(sweep_windows(&t, &sine[..10], 1.0, 1.0, 1.0).is_err());
    }
}
