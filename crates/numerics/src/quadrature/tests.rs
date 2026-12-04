use super::step::integrate;

#[test]
fn midpoint_steps_integrate_a_linear_rate_exactly() {
    // d/dt [t, t^2] = [1, 2t]; midpoint samples on four unequal steps reproduce the integral exactly.
    let edges = [0.0, 0.1, 0.4, 0.7, 1.0];
    let samples: Vec<[f64; 2]> = edges.windows(2).map(|w| [1.0, w[0] + w[1]]).collect();
    let steps: Vec<(f64, &[f64])> = edges
        .windows(2)
        .zip(&samples)
        .map(|(w, s)| (w[1] - w[0], &s[..]))
        .collect();
    let total = integrate(&[2.0, -1.0], &steps).unwrap();
    assert!((total[0] - 3.0).abs() < 1e-15 && (total[1] - 0.0).abs() < 1e-15);
}

#[test]
fn a_width_mismatch_is_refused() {
    assert!(integrate(&[0.0, 0.0], &[(1.0, &[1.0][..])]).is_err());
}
