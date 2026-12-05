use super::StatisticsError;

/// Maximum absolute error divided by the reference peak magnitude.
///
/// # Errors
/// Refuses unequal lengths, nonfinite samples, a zero or missing reference peak, or a ratio outside binary64.
pub fn peak_relative_error(computed: &[f64], reference: &[f64]) -> Result<f64, StatisticsError> {
    if computed.len() != reference.len() {
        return Err(StatisticsError::Input(
            "computed and reference samples must have the same length".into(),
        ));
    }
    if computed
        .iter()
        .chain(reference)
        .any(|value| !value.is_finite())
    {
        return Err(StatisticsError::Input(
            "peak-relative comparison requires finite samples".into(),
        ));
    }
    let peak = reference
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    if peak == 0.0 {
        return Err(StatisticsError::Insufficient(
            "the reference has no nonzero peak to normalize by".into(),
        ));
    }
    let error = computed
        .iter()
        .zip(reference)
        .map(|(&a, &b)| {
            let difference = (a - b).abs();
            if difference.is_finite() {
                difference / peak
            } else {
                // Only opposite signs can overflow subtraction of finite operands.
                a.abs() / peak + b.abs() / peak
            }
        })
        .fold(0.0, f64::max);
    if !error.is_finite() {
        return Err(StatisticsError::Input(
            "peak-relative error is outside binary64 range".into(),
        ));
    }
    Ok(error)
}

/// Compare two aligned scalar traces within the inclusive window `[start, end]`.
///
/// No interpolation, limit selection or edge-phase comparison is performed. Only samples
/// in the window contribute to the error and normalization.
///
/// # Errors
/// Refuses an invalid window or grid, misaligned samples, fewer than two instants in the
/// window, or an invalid peak-relative comparison on the selected samples.
pub fn windowed_peak_relative_error(
    times: &[f64],
    computed: &[f64],
    reference: &[f64],
    start: f64,
    end: f64,
) -> Result<f64, StatisticsError> {
    if computed.len() != times.len() || reference.len() != times.len() {
        return Err(StatisticsError::Input(
            "the time grid and both sample arrays must have the same length".into(),
        ));
    }
    if !start.is_finite() || !end.is_finite() || start >= end {
        return Err(StatisticsError::Input(
            "the comparison window requires finite start < end".into(),
        ));
    }
    if times.iter().any(|time| !time.is_finite()) || times.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(StatisticsError::Input(
            "the sample times must be finite and strictly increasing".into(),
        ));
    }
    let begin = times.partition_point(|&time| time < start);
    let stop = times.partition_point(|&time| time <= end);
    if stop - begin < 2 {
        return Err(StatisticsError::Insufficient(
            "the comparison window contains fewer than two reference instants".into(),
        ));
    }
    peak_relative_error(&computed[begin..stop], &reference[begin..stop])
}

#[cfg(test)]
mod tests {
    use super::{peak_relative_error, windowed_peak_relative_error, StatisticsError};

    #[test]
    fn clips_both_normalization_and_error_and_includes_the_endpoints() {
        let times = [0.0, 1.0, 2.0, 3.0];
        let computed = [1e6, -3.0, 6.0, -1e9];
        let reference = [1e9, -2.0, 4.0, -1e6];
        assert_eq!(
            windowed_peak_relative_error(&times, &computed, &reference, 1.0, 2.0).unwrap(),
            0.5
        );
    }

    #[test]
    fn no_scale_or_insufficient_overlap_do_not_yield_a_verdict() {
        let times = [0.0, 1.0, 2.0];
        let computed = [0.0, 1.0, 2.0];
        let reference = [4.0, 0.0, 0.0];
        assert!(matches!(
            windowed_peak_relative_error(&times, &computed, &reference, 1.0, 2.0),
            Err(StatisticsError::Insufficient(reason)) if reason.contains("nonzero peak")
        ));
        assert!(matches!(
            windowed_peak_relative_error(&times, &computed, &reference, 0.5, 1.5),
            Err(StatisticsError::Insufficient(reason)) if reason.contains("fewer than two")
        ));
    }

    #[test]
    fn rejects_bad_grid_shape_and_nonfinite_selected_values() {
        assert!(windowed_peak_relative_error(&[0.0, 0.0], &[1.0; 2], &[1.0; 2], 0.0, 1.0).is_err());
        assert!(windowed_peak_relative_error(&[0.0, 1.0], &[1.0], &[1.0; 2], 0.0, 1.0).is_err());
        assert!(
            windowed_peak_relative_error(&[0.0, 1.0], &[f64::NAN, 1.0], &[1.0; 2], 0.0, 1.0)
                .is_err()
        );
    }

    #[test]
    fn a_finite_normalized_error_may_have_an_overflowing_raw_difference() {
        assert_eq!(peak_relative_error(&[f64::MAX], &[-f64::MAX]).unwrap(), 2.0);
        assert!(peak_relative_error(&[f64::MAX], &[f64::MIN_POSITIVE]).is_err());
    }
}
