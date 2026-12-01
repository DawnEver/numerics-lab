//! The one-sided peak-amplitude spectrum of a uniformly sampled open period, and its Fourier
//! interpolation onto a finer uniform grid. Numerics only: which grid, which bins are priced and the closing sample
//! are the caller's policy (motronics-studio-v1 core loss, D385 adopting D349/D356).
//!
//! Both are direct DFTs (O(N^2) and O(N M)); an FFT is a later, separately measured option.

#![allow(clippy::cast_precision_loss)] // sample and grid counts are far below 2^52

use std::f64::consts::TAU;

/// `X_k = sum_j x_j e^{-i 2 pi j k / N}` for `k` in `bins`, as `[re, im]`.
fn dft(series: &[f64], bins: std::ops::RangeInclusive<usize>) -> Vec<[f64; 2]> {
    let count = series.len();
    let n_f = count as f64;
    bins.map(|k| {
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &value) in series.iter().enumerate() {
            let phase = TAU * ((j * k) % count) as f64 / n_f;
            re += value * phase.cos();
            im -= value * phase.sin();
        }
        [re, im]
    })
    .collect()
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
            let scale = if 2 * (offset + 1) == count { 1.0 } else { 2.0 };
            scale * f64::hypot(re, im) / n_f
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
    let spectrum = dft(series, 0..=count / 2);
    let mut padded = vec![[0.0, 0.0]; grid];
    padded[0] = spectrum[0];
    for (i, &[re, im]) in spectrum.iter().enumerate().skip(1) {
        let value = if 2 * i == count {
            [0.5 * re, 0.5 * im]
        } else {
            [re, im]
        };
        padded[i] = [padded[i][0] + value[0], padded[i][1] + value[1]];
        padded[grid - i] = [
            padded[grid - i][0] + value[0],
            padded[grid - i][1] - value[1],
        ];
    }
    Ok((0..grid)
        .map(|m| {
            let re: f64 = padded
                .iter()
                .enumerate()
                .map(|(k, &[p_re, p_im])| {
                    let phase = TAU * ((k * m) % grid) as f64 / grid as f64;
                    p_re * phase.cos() - p_im * phase.sin()
                })
                .sum();
            re / count as f64
        })
        .collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DFT and trigonometric round-off on a value of order 1 T.
    const ABS_T: f64 = 1e-12;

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
        let series = [0.3, -1.0, 0.25, 0.8, -0.1, 0.6];
        assert_values_t(&resampled(&series, 6), &series);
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
