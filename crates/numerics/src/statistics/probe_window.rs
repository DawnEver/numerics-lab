//! One probe's pointwise deviation over a window: `max |computed - reference| / max |reference|`.
//!
//! The ruled D301 pointwise statistic: both series share one time grid; only the samples with
//! `start <= t <= end` are read. A zero reference peak has no scale and is refused, never a floor.

use super::StatisticsError;

/// `max |computed - reference| / max |reference|` over the samples with `start <= t <= end`.
///
/// # Errors
///
/// [`StatisticsError::Input`] for an empty or mismatched input, a non-finite value or bound, a window
/// without `start < end`, a window outside the time grid or holding no sample, or a zero reference
/// peak in the window.
pub fn probe_window_peak_relative(
    times: &[f64],
    computed: &[f64],
    reference: &[f64],
    start: f64,
    end: f64,
) -> Result<f64, StatisticsError> {
    let input = |text: String| Err(StatisticsError::Input(text));
    if times.len() != computed.len() || times.len() != reference.len() {
        return input(format!(
            "the time grid, computed and reference samples must have the same length: {}, {}, {}",
            times.len(),
            computed.len(),
            reference.len()
        ));
    }
    if times.is_empty() {
        return input("the time grid is empty".into());
    }
    for (name, values) in [
        ("time", times),
        ("computed", computed),
        ("reference", reference),
    ] {
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return input(format!(
                "the {name} samples hold a non-finite value at {i}: {}",
                values[i]
            ));
        }
    }
    if !(start.is_finite() && end.is_finite()) {
        return input(format!(
            "the window bounds are non-finite: [{start}, {end}]"
        ));
    }
    if start >= end {
        return input(format!(
            "the window must have start < end, got [{start}, {end}]"
        ));
    }
    let (first, last) = times
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &t| {
            (lo.min(t), hi.max(t))
        });
    if end < first || start > last {
        return input(format!(
            "the window [{start}, {end}] lies outside the samples [{first}, {last}]"
        ));
    }
    let (mut error, mut peak, mut count) = (0.0_f64, 0.0_f64, 0_usize);
    for ((&t, &c), &r) in times.iter().zip(computed).zip(reference) {
        if start <= t && t <= end {
            error = error.max((c - r).abs());
            peak = peak.max(r.abs());
            count += 1;
        }
    }
    if count == 0 {
        return input(format!("the window [{start}, {end}] holds no sample"));
    }
    if peak == 0.0 {
        return input(format!(
            "the reference peak is zero in the window [{start}, {end}]: no scale to judge against"
        ));
    }
    Ok(error / peak)
}

#[cfg(test)]
mod tests;
