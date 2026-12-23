//! Statistics of sampled data: is a periodic window settled, how far apart are two last periods, and
//! how do two scattered result grids compare once on one grid?
//!
//! * [`finite_sum`]: an order-independent, range-safe sum of finite binary64 terms.
//! * [`normal_quantile`]: the inverse standard-normal CDF, with direct access to small lower-tail probabilities.
//! * [`peak_relative_error`] and [`windowed_peak_relative_error`]: reference-peak normalized errors.
//! * [`settledness`]: per-cycle ripple and midpoint drift, block drift, midpoint shape, the sweep of
//!   windows and its verdict -- has a periodic signal stopped carrying its startup transient?
//! * [`steady`]: the errors of one record's last period against another's, phase-aligned on absolute time.
//! * [`probe_window`]: one probe's `max|computed - reference| / max|reference|` over a time window (D301).
//! * [`reference_grid`]: one scattered `(key, abscissa)` grid resampled onto another, ladder-cell
//!   reconciliation of two runs, and the rolling-median and k-nearest-neighbor outlier masks.
//!
//! Nothing here names an application: the inputs are sample arrays and their parameters. Every function
//! refuses a malformed input with a [`StatisticsError`] naming it, never a plausible number.

pub mod finite_sum;
mod peak;
pub mod probe_window;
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

/// Relative error bound of [`normal_quantile`] (Acklam's rational approximation) over `(0, 1)`.
///
/// The rational form achieves relative error `<= 1.15e-9` across the open unit interval, not `f64` round-off.
pub const NORMAL_QUANTILE_RELATIVE_ERROR: f64 = 1.15e-9;

/// Inverse cumulative distribution function of a standard normal variate (Acklam rational approximation).
///
/// Accurate to a relative error within [`NORMAL_QUANTILE_RELATIVE_ERROR`] (`1.15e-9`) across `(0, 1)` (exact
/// `0.0` at `p = 0.5`). For lower-tail work pass the small probability directly: for the upper tail of size `q`,
/// negate `normal_quantile(q)` instead of subtracting `q` from one before taking a quantile.
///
/// # Errors
/// [`StatisticsError::Input`] if `p` is not strictly between zero and one.
pub fn normal_quantile(p: f64) -> Result<f64, StatisticsError> {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const LOW: f64 = 0.024_25;
    if !(p > 0.0 && p < 1.0) {
        return Err(StatisticsError::Input(format!(
            "normal quantile probability {p} must lie strictly inside (0, 1)"
        )));
    }
    let tail = |q: f64| {
        let t = (-2.0 * q.ln()).sqrt();
        (((((C[0] * t + C[1]) * t + C[2]) * t + C[3]) * t + C[4]) * t + C[5])
            / ((((D[0] * t + D[1]) * t + D[2]) * t + D[3]) * t + 1.0)
    };
    let quantile = if p < LOW {
        tail(p)
    } else if p > 1.0 - LOW {
        -tail(1.0 - p)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };
    Ok(quantile)
}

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

#[cfg(test)]
mod normal_quantile_tests {
    use super::{normal_quantile, NORMAL_QUANTILE_RELATIVE_ERROR};

    #[test]
    fn central_and_tail_quantiles_match_reference_values() {
        assert_eq!(normal_quantile(0.5).unwrap().to_bits(), 0.0_f64.to_bits());
        for (p, expected) in [
            (0.025_f64, -1.959_963_984_540_054_f64),
            (0.975, 1.959_963_984_540_054),
            (1.0e-12, -7.034_483_825_301_131),
        ] {
            let actual = normal_quantile(p).unwrap();
            let bound = NORMAL_QUANTILE_RELATIVE_ERROR * expected.abs();
            assert!(
                (actual - expected).abs() <= bound,
                "{p}: actual={actual}, expected={expected}, |d|={:e} > bound={bound:e}",
                (actual - expected).abs()
            );
        }
        assert!(normal_quantile(f64::from_bits(1)).unwrap().is_finite());
    }

    #[test]
    fn endpoints_and_nonprobabilities_are_refused() {
        for p in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(normal_quantile(p).is_err(), "{p}");
        }
    }
}
