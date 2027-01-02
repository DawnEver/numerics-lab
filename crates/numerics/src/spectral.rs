//! Fourier projection, peak spectra, synthesis and sampled waveform reductions. Sample windows, sector policy,
//! and conversion of coefficients to physical amplitudes belong to the caller.
//!
//! A short series and a few bins are summed directly, compensated; many bins of a long one come from a chirp transform
//! in `O(N log N)` (`spectral/chirp.rs`).

#![allow(clippy::cast_precision_loss)] // sample and grid counts are far below 2^52

mod chirp;
mod fourier;

pub use fourier::{
    dft2_bins, dft_bins, synthesize_fourier_2d, synthesize_real_fourier_2d, DftError,
};
use fourier::{forward_bin, forward_bin_by, forward_bins, roots};

/// `X_k = sum_j x_j e^{-i 2 pi j k / N}` for `k` in `bins`, as `[re, im]`.
fn dft(series: &[f64], bins: std::ops::RangeInclusive<usize>) -> Vec<[f64; 2]> {
    let samples: Vec<_> = series.iter().map(|&sample| [sample, 0.0]).collect();
    let bins: Vec<_> = bins.collect();
    forward_bins(&samples, &bins)
}

/// Why a sampled waveform cannot define a time-weighted mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMeanError {
    /// Supply matching times and values with at least two samples.
    Shape,
    /// The time grid must be finite, strictly increasing and have a finite span.
    TimeGrid,
    /// Every sample value must be finite.
    NonfiniteSample,
}

impl std::fmt::Display for WindowMeanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Shape => "time-weighted mean needs at least two matching times and samples",
            Self::TimeGrid => "supply strictly increasing finite times with a finite window span",
            Self::NonfiniteSample => "supply finite waveform samples for the time-weighted mean",
        })
    }
}

impl std::error::Error for WindowMeanError {}

/// Mean of a piecewise-linear waveform over its closed sample window.
///
/// The caller chooses the window and supplies its endpoint samples. Each segment contributes its
/// trapezoidal mean in proportion to elapsed time; sample density is not a weight.
///
/// # Errors
/// Refuses mismatched or short arrays, a malformed time grid, or a nonfinite sample.
pub fn time_weighted_mean(times: &[f64], samples: &[f64]) -> Result<f64, WindowMeanError> {
    if times.len() != samples.len() || times.len() < 2 {
        return Err(WindowMeanError::Shape);
    }
    let start = times[0];
    if !(times[times.len() - 1] - start).is_finite()
        || times
            .windows(2)
            .any(|pair| pair[1] <= pair[0] || !pair[1].is_finite())
    {
        return Err(WindowMeanError::TimeGrid);
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(WindowMeanError::NonfiniteSample);
    }
    let mut mean = f64::midpoint(samples[0], samples[1]);
    for (time, value) in times.windows(2).zip(samples.windows(2)).skip(1) {
        let width = (time[1] - time[0]) / (time[1] - start);
        let segment = f64::midpoint(value[0], value[1]);
        // Same-sign endpoints have a finite difference; opposite signs have a finite sum.
        mean = if mean.is_sign_positive() == segment.is_sign_positive() {
            (segment - mean).mul_add(width, mean)
        } else {
            mean * ((time[0] - start) / (time[1] - start)) + segment * width
        };
    }
    Ok(mean)
}

/// The peak amplitudes of harmonics `1..=N/2` of a uniformly sampled open-period series (index 0 is harmonic 1;
/// DC excluded). For an even `N` the Nyquist bin's peak is `|X|/N`, every other bin's `2|X|/N`.
#[must_use]
pub fn peak_amplitudes(series: &[f64]) -> Vec<f64> {
    let count = series.len();
    if count == 0 {
        return Vec::new();
    }
    let n_f = count as f64;
    dft(series, 1..=count / 2)
        .into_iter()
        .enumerate()
        .map(|(offset, [re, im])| {
            let bin = offset + 1;
            let one_sided = if 2 * bin == count { 1.0 } else { 2.0 };
            let magnitude = f64::hypot(re, im);
            let peak = one_sided * magnitude / n_f;
            if peak.is_finite() {
                return peak;
            }
            if magnitude.is_finite() {
                return magnitude / n_f * one_sided;
            }
            // The unnormalized coefficient can overflow even though its peak fits.
            let amplitude = series.iter().map(|value| value.abs()).fold(0.0, f64::max);
            if !amplitude.is_finite() || amplitude == 0.0 {
                return peak;
            }
            let [re, im] = forward_bin(
                count,
                bin,
                series.iter().map(|&sample| [sample / amplitude, 0.0]),
            );
            (f64::hypot(re, im) / n_f * one_sided) * amplitude
        })
        .collect()
}

/// Why [`fourier_resample`] refuses its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleError {
    /// No samples: an empty period has no Fourier series.
    Empty,
    /// `grid < count`: interpolation, not decimation, is the contract.
    Decimation { count: usize, grid: usize },
}

impl std::fmt::Display for ResampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(
                f,
                "fourier_resample: an empty series has no Fourier series -- supply one period"
            ),
            Self::Decimation { count, grid } => write!(
                f,
                "fourier_resample: {count} samples onto {grid} is decimation -- the grid must hold at least {count}"
            ),
        }
    }
}

impl std::error::Error for ResampleError {}

/// The open period `series` (N samples) Fourier-interpolated onto `grid >= N` uniform samples of the same period.
/// An even `N`'s Nyquist coefficient splits in half to both sides, so a band-limited series reads as itself.
/// On a finite input, grid points coinciding with original samples keep their original values exactly.
///
/// # Errors
///
/// [`ResampleError::Empty`] for no samples; [`ResampleError::Decimation`] when `grid < series.len()`.
pub fn fourier_resample(series: &[f64], grid: usize) -> Result<Vec<f64>, ResampleError> {
    let count = series.len();
    if count == 0 {
        return Err(ResampleError::Empty);
    }
    if grid < count {
        return Err(ResampleError::Decimation { count, grid });
    }
    let finite = series.iter().all(|value| value.is_finite());
    if grid == count && finite {
        return Ok(series.to_vec());
    }
    let scale = if finite {
        series.iter().map(|value| value.abs()).fold(0.0, f64::max)
    } else {
        0.0
    };
    let mut result = if scale.is_subnormal() {
        // Keep intermediate products normal; round to the subnormal grid only at the output.
        let normalized: Vec<_> = series.iter().map(|sample| sample / scale).collect();
        resample_period(&normalized, grid)
            .into_iter()
            .map(|sample| sample * scale)
            .collect()
    } else {
        resample_period(series, grid)
    };
    if scale > 0.0 && result.iter().any(|value| !value.is_finite()) {
        // The open-period coefficient sum need not fit before division by count.
        let normalized: Vec<_> = series.iter().map(|sample| sample / scale).collect();
        for (value, reduced) in result.iter_mut().zip(resample_period(&normalized, grid)) {
            if !value.is_finite() {
                *value = reduced * scale;
            }
        }
    }
    if finite {
        // The common knots are multiples of the reciprocal of the greatest common divisor.
        let (mut shared, mut remainder) = (grid, count);
        while remainder != 0 {
            (shared, remainder) = (remainder, shared % remainder);
        }
        for (value, &sample) in result
            .iter_mut()
            .step_by(grid / shared)
            .zip(series.iter().step_by(count / shared))
        {
            *value = sample;
        }
    }
    Ok(result)
}

fn resample_period(series: &[f64], grid: usize) -> Vec<f64> {
    let count = series.len();
    let mut spectrum = dft(series, 0..=count / 2);
    let dc = spectrum[0][0];
    spectrum[0] = [0.0, 0.0];
    if count.is_multiple_of(2) {
        let nyquist = &mut spectrum[count / 2];
        nyquist[0] *= 0.5;
        nyquist[1] *= 0.5;
    }
    let table = roots(grid);
    (0..grid)
        .map(|m| {
            // Each negative bin contributes the conjugate of its positive partner.
            // Visit only occupied bins, not the zeros of a grid-sized padded spectrum.
            let inverse_bin = if m == 0 { 0 } else { grid - m };
            let positive = forward_bin_by(&table, inverse_bin, spectrum.iter().copied())[0];
            (dc + 2.0 * positive) / count as f64
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// DFT and trigonometric round-off on a value of order 1 T.
    const ABS_T: f64 = 1e-12;

    #[test]
    fn a_sampled_window_weights_elapsed_time_not_the_number_of_points() {
        let times = [10.0, 10.25, 14.0];
        let samples = [2.0, 2.25, 6.0];
        assert_eq!(time_weighted_mean(&times, &samples), Ok(4.0));
        assert_eq!(time_weighted_mean(&[10.0, 14.0], &[2.0, 6.0]), Ok(4.0));
    }

    #[test]
    fn a_window_mean_does_not_require_a_representable_integral() {
        assert_eq!(
            time_weighted_mean(&[0.0, 2.0, 4.0], &[f64::MAX; 3]),
            Ok(f64::MAX)
        );
        assert_eq!(
            time_weighted_mean(&[0.0, 1.0, 2.0], &[f64::MAX, 0.0, -f64::MAX]),
            Ok(0.0)
        );
    }

    #[test]
    fn ambiguous_window_axes_and_missing_samples_are_refused() {
        assert_eq!(
            time_weighted_mean(&[0.0, 1.0], &[0.0]),
            Err(WindowMeanError::Shape)
        );
        for times in [
            [0.0, 0.0],
            [2.0, 1.0],
            [0.0, f64::NAN],
            [-f64::MAX, f64::MAX],
        ] {
            assert_eq!(
                time_weighted_mean(&times, &[0.0, 1.0]),
                Err(WindowMeanError::TimeGrid)
            );
        }
        assert_eq!(
            time_weighted_mean(&[0.0, 1.0], &[0.0, f64::INFINITY]),
            Err(WindowMeanError::NonfiniteSample)
        );
    }

    #[test]
    fn normalizing_an_open_period_can_recover_an_overflowing_dc_coefficient() {
        assert_eq!(fourier_resample(&[1e308, 1e308], 4), Ok(vec![1e308; 4]));
    }

    #[test]
    fn unnormalized_overflow_does_not_erase_representable_peak_amplitudes() {
        assert_eq!(peak_amplitudes(&[1e308, -1e308]), [1e308]);
        assert_eq!(peak_amplitudes(&[1e308, 0.0, -1e308, 0.0]), [1e308, 0.0]);
    }

    #[test]
    fn ordinary_peak_normalization_preserves_the_smallest_subnormal() {
        let tiny = f64::from_bits(1);
        assert_eq!(peak_amplitudes(&[tiny, 0.0, -tiny, 0.0]), [tiny, 0.0]);
    }

    #[test]
    fn subnormal_interpolation_rounds_once_at_the_output() {
        let tiny = f64::from_bits(1);
        // The intermediate knots are +/- tiny * cos(pi/4), which round to +/- tiny.
        assert_eq!(
            resampled(&[tiny, 0.0, -tiny, 0.0], 8),
            [tiny, tiny, 0.0, -tiny, -tiny, -tiny, 0.0, tiny]
        );
    }

    fn sampled(n: usize, wave: impl Fn(f64) -> f64) -> Vec<f64> {
        (0..n).map(|k| wave(TAU * k as f64 / n as f64)).collect()
    }

    fn resampled(series: &[f64], grid: usize) -> Vec<f64> {
        fourier_resample(series, grid).expect("an interpolation")
    }

    fn assert_values_t(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{actual:?} != {expected:?}");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= ABS_T, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn a_sinusoid_s_spectrum_is_its_peak_at_its_harmonic() {
        let spectrum = peak_amplitudes(&sampled(16, |t| 1.2 * (3.0 * t + 0.4).sin()));
        let mut expected = vec![0.0; 8];
        expected[2] = 1.2;
        assert_values_t(&spectrum, &expected);
    }

    /// The table of roots changes where a root is computed, never which: the coefficients are the same bits.
    #[test]
    fn every_bin_by_the_table_of_roots_is_the_bin_alone() {
        for count in [1, 2, 7, 12, 360] {
            let series = sampled(count, |t| {
                0.4 + (3.0 * t + 0.2).sin() - 1e-9 * (t * t).cos()
            });
            let alone = |bin| forward_bin(count, bin, series.iter().map(|&sample| [sample, 0.0]));
            let bits = |[re, im]: [f64; 2]| [re.to_bits(), im.to_bits()];
            for (bin, coefficient) in dft(&series, 0..=count / 2).into_iter().enumerate() {
                assert_eq!(bits(coefficient), bits(alone(bin)), "{count} {bin}");
            }
        }
    }

    #[test]
    fn dc_is_excluded_and_an_odd_count_has_no_nyquist_bin() {
        let spectrum = peak_amplitudes(&sampled(7, |t| 0.5 + 0.9 * t.cos()));
        assert_values_t(&spectrum, &[0.9, 0.0, 0.0]);
    }

    #[test]
    fn the_nyquist_peak_is_not_doubled() {
        let spectrum = peak_amplitudes(&sampled(8, |t| 0.3 * (4.0 * t).cos()));
        assert_values_t(&spectrum, &[0.0, 0.0, 0.0, 0.3]);
    }

    #[test]
    fn an_empty_series_has_an_empty_spectrum() {
        assert_eq!(peak_amplitudes(&[]), Vec::<f64>::new());
    }

    #[test]
    fn a_band_limited_series_resamples_as_itself() {
        let wave = |t: f64| 0.2 + t.cos() + 0.5 * (2.0 * t + 0.3).sin();
        assert_values_t(&resampled(&sampled(5, wave), 8), &sampled(8, wave));
        assert_values_t(&resampled(&sampled(6, wave), 13), &sampled(13, wave));
    }

    #[test]
    fn resampling_onto_the_same_count_is_the_identity() {
        let series = [0.3, -1.0, 0.25, 0.8, -0.1, -0.0];
        let returned = resampled(&series, 6);
        assert_eq!(
            returned.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            series.map(f64::to_bits)
        );
    }

    #[test]
    fn shared_original_knots_are_exact_even_when_the_grids_are_not_multiples() {
        let series = [0.3, -1.0, f64::from_bits(1), 0.8, -0.0, 0.6];
        let returned = resampled(&series, 9);
        assert_eq!(
            [returned[0], returned[3], returned[6]].map(f64::to_bits),
            [series[0], series[2], series[4]].map(f64::to_bits)
        );
    }

    #[test]
    fn an_even_count_s_nyquist_coefficient_splits_in_half() {
        // (-1)^k at 6 samples onto 12: cos(3t) sampled at 12 points, not twice it.
        assert_values_t(
            &resampled(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 12),
            &sampled(12, |t| (3.0 * t).cos()),
        );
    }

    #[test]
    fn sparse_synthesis_keeps_phase_and_nyquist_on_a_fine_open_grid() {
        let wave = |t: f64| -0.3 + 0.8 * (t + 0.4).sin() - 0.2 * (3.0 * t).cos();
        let grid = 1009;
        assert_values_t(&resampled(&sampled(6, wave), grid), &sampled(grid, wave));
    }

    #[test]
    fn decimation_is_refused_naming_both_counts() {
        let error = fourier_resample(&[0.0; 6], 4).expect_err("decimation");
        assert_eq!(error, ResampleError::Decimation { count: 6, grid: 4 });
        assert!(error.to_string().contains("6 samples onto 4"), "{error}");
    }

    #[test]
    fn an_empty_series_is_refused() {
        let error = fourier_resample(&[], 8).expect_err("empty");
        assert_eq!(error, ResampleError::Empty);
        assert!(error.to_string().contains("supply one period"), "{error}");
    }
}
