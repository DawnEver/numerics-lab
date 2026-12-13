//! `pointwise_convergence` against analytic sequences: a quantity converging as `h^2`, a planted
//! spike that does not converge, the absolute form, and every refusal.

use super::{pointwise_convergence, PointwiseConvergenceError as E};

/// `f(x) + C h^2` sampled at `n` points: the discretisation error of a second-order method.
fn second_order(n: u32, h: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = f64::from(i) / f64::from(n - 1);
            (std::f64::consts::PI * x).sin() + 0.5 * h * h
        })
        .collect()
}

#[test]
fn an_h2_sequence_converges_at_every_point_within_its_tolerance() {
    let (coarse, refined) = (second_order(11, 0.1), second_order(11, 0.05));
    // |refined - coarse| = 0.5 (0.01 - 0.0025) = 3.75e-3, peak |refined| = 1 + 1.25e-3.
    let r = pointwise_convergence(&coarse, &refined, 4e-3, None).unwrap();
    assert!(r.converged.iter().all(|&c| c));
    assert_eq!(r.dropped, Vec::<usize>::new());
    let expect = 3.75e-3 / (1.0 + 1.25e-3);
    for d in &r.deviation {
        assert!((d - expect).abs() < 1e-15, "{d} vs {expect}");
    }
    // Halving h once more shrinks the absolute deviation by four: the h^2 order is visible pointwise.
    let at = |c: &[f64], r: &[f64]| {
        pointwise_convergence(c, r, 4e-3, Some(1.0))
            .unwrap()
            .deviation[3]
    };
    let finer = second_order(11, 0.025);
    assert!((at(&coarse, &refined) / at(&refined, &finer) - 4.0).abs() < 1e-9);
}

#[test]
fn a_tolerance_below_the_h2_deviation_drops_every_point_and_refuses() {
    let (coarse, refined) = (second_order(5, 0.1), second_order(5, 0.05));
    let err = pointwise_convergence(&coarse, &refined, 1e-3, None).unwrap_err();
    assert_eq!(err, E::EveryPointDropped { n: 5 });
    assert!(err.to_string().contains("every one of the 5 points"));
}

#[test]
fn a_planted_spike_is_dropped_with_its_deviation() {
    let coarse = second_order(9, 0.1);
    let mut refined = second_order(9, 0.05);
    refined[4] += 0.2;
    let r = pointwise_convergence(&coarse, &refined, 1e-2, None).unwrap();
    assert_eq!(r.dropped, vec![4]);
    assert!(!r.converged[4]);
    assert_eq!(r.converged.iter().filter(|&&c| c).count(), 8);
    let peak = refined.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!((r.deviation[4] - (refined[4] - coarse[4]).abs() / peak).abs() < 1e-15);
}

#[test]
fn the_absolute_form_judges_raw_differences() {
    let coarse = [0.0, 100.0, -3.0];
    let refined = [1e-4, 100.5, -3.0];
    let r = pointwise_convergence(&coarse, &refined, 1e-3, Some(1.0)).unwrap();
    assert_eq!(r.converged, vec![true, false, true]);
    assert_eq!(r.dropped, vec![1]);
    assert!((r.deviation[0] - 1e-4).abs() < 1e-18);
    assert!((r.deviation[1] - 0.5).abs() < 1e-12);
    assert_eq!(r.deviation[2], 0.0);
}

#[test]
fn a_given_scale_replaces_the_peak() {
    let r = pointwise_convergence(&[1.0, 2.0], &[1.1, 2.0], 0.06, Some(2.0)).unwrap();
    assert!((r.deviation[0] - 0.05).abs() < 1e-12);
    assert_eq!(r.dropped, Vec::<usize>::new());
}

#[test]
fn mismatched_lengths_are_refused() {
    let err = pointwise_convergence(&[1.0, 2.0], &[1.0], 1e-3, None).unwrap_err();
    assert_eq!(
        err,
        E::LengthMismatch {
            coarse: 2,
            refined: 1
        }
    );
    assert!(err.to_string().contains("2 coarse"));
}

#[test]
fn an_empty_reference_is_refused() {
    assert_eq!(
        pointwise_convergence(&[], &[], 1e-3, None).unwrap_err(),
        E::Empty
    );
}

#[test]
fn non_finite_input_is_refused_with_its_index() {
    let err = pointwise_convergence(&[1.0, f64::NAN], &[1.0, 1.0], 1e-3, None).unwrap_err();
    assert_eq!(
        err,
        E::NonFinite {
            which: "coarse",
            index: 1
        }
    );
    let err = pointwise_convergence(&[1.0, 1.0], &[f64::INFINITY, 1.0], 1e-3, None).unwrap_err();
    assert_eq!(
        err,
        E::NonFinite {
            which: "refined",
            index: 0
        }
    );
    let err = pointwise_convergence(&[1.0], &[1.0], 1e-3, Some(f64::NAN)).unwrap_err();
    assert!(matches!(err, E::NonPositiveScale { .. }));
}

#[test]
fn a_non_positive_tolerance_is_refused() {
    for tol in [0.0, -1e-3, f64::NAN] {
        let err = pointwise_convergence(&[1.0], &[1.0], tol, None).unwrap_err();
        assert!(matches!(err, E::NonPositiveTolerance { .. }), "{tol}");
    }
}

#[test]
fn a_non_positive_scale_is_refused_given_or_derived() {
    let err = pointwise_convergence(&[1.0], &[1.0], 1e-3, Some(0.0)).unwrap_err();
    assert!(matches!(err, E::NonPositiveScale { .. }));
    // An identically zero refined reference has no peak to normalize by.
    let err = pointwise_convergence(&[0.0, 0.0], &[0.0, 0.0], 1e-3, None).unwrap_err();
    assert_eq!(err, E::NonPositiveScale { scale: 0.0 });
    assert!(err.to_string().contains("peak |refined|"));
}

#[test]
fn a_subtraction_that_overflows_is_judged_with_its_terms_scaled_first() {
    // coarse -1e308 and refined 1e308 differ by 2e308 (not an f64), but by exactly 2 scales of 1e308.
    let r = pointwise_convergence(&[-1e308, 0.0], &[1e308, 0.0], 2.5, Some(1e308)).unwrap();
    assert!((r.deviation[0] - 2.0).abs() < 1e-15);
    assert_eq!(r.converged, vec![true, true]);
    assert_eq!(r.dropped, [] as [usize; 0]);
}

#[test]
fn a_deviation_unrepresentable_even_scaled_is_refused_by_its_index() {
    let err =
        pointwise_convergence(&[0.0, -f64::MAX], &[0.0, f64::MAX], 1.0, Some(1e-300)).unwrap_err();
    assert_eq!(err, E::UnrepresentableDeviation { index: 1 });
}
