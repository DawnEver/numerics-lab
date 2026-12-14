use numerics::lti::margins::{margins, response, MarginError, Margins};

/// `k / (s + 1)^3`: the phase crossover is `w = sqrt 3` (60 deg per pole), where `|H| = k / 8`.
fn cubic(k: f64) -> ([f64; 1], [f64; 4]) {
    ([k], [1.0, 3.0, 3.0, 1.0])
}

#[test]
fn triple_pole_loop_matches_the_analytic_crossovers() {
    let (num, den) = cubic(4.0);
    let m = margins(&num, &den).unwrap();
    assert!((m.phase_crossover - 3f64.sqrt()).abs() < 1e-10, "{m:?}");
    assert!((m.gain_margin - 2.0).abs() < 1e-10, "{m:?}");
    let w = (4f64.powf(2.0 / 3.0) - 1.0).sqrt();
    assert!((m.gain_crossover - w).abs() < 1e-10, "{m:?}");
    assert!(
        (m.phase_margin - (180.0 - 3.0 * w.atan().to_degrees())).abs() < 1e-8,
        "{m:?}"
    );
}

#[test]
fn a_loop_unstable_in_closed_loop_reads_a_gain_margin_below_one() {
    let (num, den) = cubic(1000.0);
    let m = margins(&num, &den).unwrap();
    assert!((m.gain_margin - 8e-3).abs() < 1e-12, "{m:?}");
    assert!(m.phase_margin < 0.0, "{m:?}");
}

#[test]
fn second_order_loop_crosses_unity_at_one_and_never_reaches_minus_180() {
    let m = margins(&[1.0], &[1.0, 1.0, 1.0]).unwrap();
    assert!((m.gain_crossover - 1.0).abs() < 1e-10, "{m:?}");
    assert!((m.phase_margin - 90.0).abs() < 1e-8, "{m:?}");
    assert_eq!(
        (m.gain_margin, m.phase_crossover),
        (f64::INFINITY, f64::INFINITY)
    );
}

#[test]
fn a_loop_below_unity_everywhere_reads_the_no_crossover_conventions() {
    let m = margins(&[0.5], &[1.0, 1.0]).unwrap();
    assert_eq!(
        m,
        Margins {
            gain_margin: f64::INFINITY,
            phase_margin: 180.0,
            phase_crossover: f64::INFINITY,
            gain_crossover: 0.0
        }
    );
}

#[test]
fn slow_and_fast_roots_widen_the_band() {
    // 1e8 / ((s + 1e-5)(s + 1e4)): DC gain 1e9, crossover near 1e4 rad/s; the band must reach below 1e-5.
    let den = [1.0, 1e4 + 1e-5, 1e-1];
    let m = margins(&[1e8], &den).unwrap();
    let w = m.gain_crossover;
    assert!(
        (response(&[1e8], &den, w).norm() - 1.0).abs() < 1e-10,
        "{m:?}"
    );
    let expected = 180.0 - (w / 1e-5).atan().to_degrees() - (w / 1e4).atan().to_degrees();
    assert!((m.phase_margin - expected).abs() < 1e-8, "{m:?}");
}

#[test]
fn refusals_name_their_cause() {
    assert_eq!(
        margins(&[1.0], &[1.0, -1.0]),
        Err(MarginError::NotStrictlyStable)
    );
    assert_eq!(
        margins(&[1.0], &[1.0, 1.0, 4.0, 4.0]),
        Err(MarginError::NotStrictlyStable)
    );
    assert_eq!(
        margins(&[1.0, 0.0, 0.0], &[1.0, 1.0]),
        Err(MarginError::Improper {
            numerator_degree: 2,
            denominator_degree: 1
        })
    );
    assert_eq!(
        margins(&[0.0, 0.0, 1.0], &[1.0, 1.0]).map(|m| m.gain_crossover > 0.0),
        Ok(false),
        "leading zeros trimmed"
    );
    assert_eq!(
        margins(&[1.0], &[-1.0, -1.0]),
        Err(MarginError::LeadingDenominator { value: -1.0 })
    );
    assert_eq!(
        margins(&[], &[1.0]),
        Err(MarginError::Empty { what: "numerator" })
    );
    assert_eq!(margins(&[f64::NAN], &[1.0]), Err(MarginError::NotFinite));
}
