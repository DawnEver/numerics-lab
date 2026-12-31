use super::probe_window_peak_relative;
use crate::statistics::StatisticsError;

const T: [f64; 5] = [0.0, 1.0, 2.0, 3.0, 4.0];
const R: [f64; 5] = [1.0, -4.0, 2.0, 3.0, 0.5];

fn refused(result: Result<f64, StatisticsError>, needle: &str) {
    match result {
        Err(e) => assert!(e.to_string().contains(needle), "{e}"),
        Ok(v) => panic!("expected a refusal naming {needle:?}, got {v}"),
    }
}

#[test]
fn identical_signals_deviate_by_zero() {
    assert_eq!(
        probe_window_peak_relative(&T, &R, &R, 0.0, 4.0).unwrap(),
        0.0
    );
}

#[test]
fn a_constant_offset_is_the_offset_over_the_window_peak() {
    let c: Vec<f64> = R.iter().map(|r| r + 0.2).collect();
    let d = probe_window_peak_relative(&T, &c, &R, 0.0, 4.0).unwrap();
    assert!((d - 0.2 / 4.0).abs() < 1e-15, "{d}");
}

#[test]
fn only_samples_inside_the_closed_window_count() {
    // Outside [2, 3] the candidate is wildly off; inside, peak |ref| = 3 and max error 0.3.
    let c = [100.0, 100.0, 2.3, 3.0, 100.0];
    let d = probe_window_peak_relative(&T, &c, &R, 2.0, 3.0).unwrap();
    assert!((d - 0.1).abs() < 1e-15, "{d}");
}

#[test]
fn refuses_empty_input() {
    refused(probe_window_peak_relative(&[], &[], &[], 0.0, 1.0), "empty");
}

#[test]
fn refuses_mismatched_lengths() {
    refused(
        probe_window_peak_relative(&T, &R[..4], &R, 0.0, 4.0),
        "same length",
    );
    refused(
        probe_window_peak_relative(&T, &R, &R[..4], 0.0, 4.0),
        "same length",
    );
}

#[test]
fn refuses_a_non_finite_value() {
    let mut c = R;
    c[3] = f64::NAN;
    refused(
        probe_window_peak_relative(&T, &c, &R, 0.0, 4.0),
        "non-finite",
    );
    let mut r = R;
    r[0] = f64::INFINITY;
    refused(
        probe_window_peak_relative(&T, &R, &r, 0.0, 4.0),
        "non-finite",
    );
    refused(
        probe_window_peak_relative(&T, &R, &R, f64::NAN, 4.0),
        "non-finite",
    );
}

#[test]
fn refuses_a_zero_reference_peak() {
    let z = [0.0; 5];
    refused(probe_window_peak_relative(&T, &R, &z, 0.0, 4.0), "zero");
}

#[test]
fn refuses_a_window_outside_the_samples() {
    refused(probe_window_peak_relative(&T, &R, &R, 5.0, 6.0), "outside");
    refused(
        probe_window_peak_relative(&T, &R, &R, 1.2, 1.8),
        "holds no sample",
    );
    refused(
        probe_window_peak_relative(&T, &R, &R, 3.0, 2.0),
        "start < end",
    );
}
