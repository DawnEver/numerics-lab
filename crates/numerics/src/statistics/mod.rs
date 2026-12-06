//! Statistics of sampled data: is a periodic window settled, how far apart are two last periods, and
//! how do two scattered result grids compare once on one grid?
//!
//! * [`finite_sum`]: an order-independent, range-safe sum of finite binary64 terms.
//! * [`peak_relative_error`] and [`windowed_peak_relative_error`]: reference-peak normalized errors.
//! * [`settledness`]: per-cycle ripple and midpoint drift, block drift, midpoint shape, the sweep of
//!   windows and its verdict -- has a periodic signal stopped carrying its startup transient?
//! * [`steady`]: the errors of one record's last period against another's, phase-aligned on absolute time.
//! * [`reference_grid`]: one scattered `(key, abscissa)` grid resampled onto another, ladder-cell
//!   reconciliation of two runs, and the rolling-median and k-nearest-neighbor outlier masks.
//!
//! Nothing here names an application: the inputs are sample arrays and their parameters. Every function
//! refuses a malformed input with a [`StatisticsError`] naming it, never a plausible number.

pub mod finite_sum;
mod peak;
pub mod reference_grid;
pub mod settledness;
pub mod steady;

pub use peak::{peak_relative_error, windowed_peak_relative_error};

use std::fmt;

/// Why a statistic was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum StatisticsError {
    /// An input does not have the shape or value the statistic needs; the text says which.
    Input(String),
    /// The data hold too little to answer (an absence of evidence, never reported as a number).
    Insufficient(String),
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(text) | Self::Insufficient(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for StatisticsError {}

pub(crate) fn check_series(
    times: &[f64],
    samples: &[f64],
    period: f64,
) -> Result<(), StatisticsError> {
    if times.len() != samples.len() {
        return Err(StatisticsError::Input(format!(
            "the time grid and the samples must have the same length: {} vs {}",
            times.len(),
            samples.len()
        )));
    }
    if times.is_empty() {
        return Err(StatisticsError::Input("the time grid is empty".into()));
    }
    if !(period > 0.0 && period.is_finite()) {
        return Err(StatisticsError::Input(format!(
            "the period must be positive and finite, got {period}"
        )));
    }
    if times
        .windows(2)
        .any(|w| w[1].is_nan() || w[0].is_nan() || w[1] < w[0])
    {
        return Err(StatisticsError::Input(
            "the time grid must be non-decreasing".into(),
        ));
    }
    Ok(())
}

/// `(slope, offset)` of the least-squares line through `(x, y)` (`numpy.polyfit(x, y, 1)`).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn line_fit(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    (slope, my - slope * mx)
}

/// Peak-to-peak (`numpy.ptp`); a NaN anywhere makes it NaN.
pub(crate) fn ptp(v: &[f64]) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = v.iter().copied().fold(f64::INFINITY, f64::min);
    max - min
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
