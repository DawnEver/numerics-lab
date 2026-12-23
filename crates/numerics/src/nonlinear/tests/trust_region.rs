//! The agreement ratio, the radius update and the dogleg against hand-computed values and the model's
//! own geometry (the step on the boundary, a decrease of the model).

use super::{agreement, dogleg, dogleg_point, update_radius, RadiusRule, TrustRegionError};
use crate::nonlinear::norm;
use std::convert::Infallible;

/// A 3 x 3 SPD model `B` (row-major) and its gradient.
const B: [f64; 9] = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
const G: [f64; 3] = [1.0, -2.0, 0.5];

// The `B` product `dogleg` takes is fallible; this one never fails.
#[allow(clippy::unnecessary_wraps)]
fn apply(v: &[f64]) -> Result<Vec<f64>, Infallible> {
    Ok(B.chunks_exact(3)
        .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect())
}

/// `-B^{-1} g` by Cramer's rule on the 3 x 3 model.
fn newton() -> Vec<f64> {
    let det = |m: [f64; 9]| {
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    };
    let d = det(B);
    (0..3)
        .map(|c| {
            let mut m = B;
            for r in 0..3 {
                m[r * 3 + c] = -G[r];
            }
            det(m) / d
        })
        .collect()
}

fn model(p: &[f64]) -> f64 {
    let bp = apply(p).unwrap();
    G.iter().zip(p).map(|(g, x)| g * x).sum::<f64>()
        + 0.5 * p.iter().zip(&bp).map(|(a, b)| a * b).sum::<f64>()
}

#[test]
fn the_agreement_is_the_ratio_and_no_prediction_reads_minus_infinity() {
    assert_eq!(agreement(1.0, 2.0), 0.5);
    assert_eq!(agreement(1.0, 0.0), f64::NEG_INFINITY);
    assert_eq!(agreement(1.0, f64::NAN), f64::NEG_INFINITY);
}

#[test]
fn the_radius_shrinks_grows_or_holds_by_agreement() {
    let rule = RadiusRule::new(10.0);
    assert_eq!(update_radius(1.0, 0.1, 0.8, &rule), Ok(0.25 * 0.8));
    assert_eq!(update_radius(1.0, 0.9, 1.0, &rule), Ok(2.0));
    assert_eq!(update_radius(8.0, 0.9, 8.0, &rule), Ok(10.0));
    // Planted control: a good agreement INSIDE the ball is no reason to grow.
    assert_eq!(update_radius(1.0, 0.9, 0.5, &rule), Ok(1.0));
    assert_eq!(update_radius(1.0, 0.5, 1.0, &rule), Ok(1.0));
}

#[test]
fn disordered_thresholds_are_refused_naming_the_order() {
    let rule = RadiusRule {
        poor: 0.8,
        good: 0.2,
        ..RadiusRule::new(10.0)
    };
    let refused = update_radius(1.0, 0.5, 1.0, &rule).unwrap_err();
    assert!(refused.to_string().contains("0 < poor < good < 1"));
}

#[test]
fn the_dogleg_takes_newton_inside_and_cuts_on_the_boundary() {
    let newton = newton();
    assert_eq!(dogleg(&G, apply, &newton, 1e6).unwrap(), newton);
    for radius in [1e-4, 0.5 * norm(&newton)] {
        let step = dogleg(&G, apply, &newton, radius).unwrap();
        assert!((norm(&step) - radius).abs() <= 1e-12 * radius);
        assert!(model(&step) < 0.0);
    }
}

#[test]
fn the_dogleg_refuses_a_nonconvex_model() {
    let negative = |v: &[f64]| Ok::<_, Infallible>(v.iter().map(|x| -x).collect());
    let refused = dogleg(&[1.0, 1.0], negative, &[10.0, 10.0], 1.0).unwrap_err();
    assert!(matches!(
        refused,
        TrustRegionError::NotPositiveDefinite { .. }
    ));
    assert!(refused.to_string().contains("positive definite"));
}

#[test]
fn the_dogleg_point_stays_on_the_region_boundary() {
    let point = dogleg_point(&[3.0, 4.0], &[0.5, 0.0], &[-1.0, 0.0], 2.0);
    assert!((norm(&point) - 2.0).abs() < 1e-14);
    assert_eq!(
        dogleg_point(&[0.3, 0.4], &[0.1, 0.0], &[-1.0, 0.0], 2.0),
        vec![0.3, 0.4]
    );
    assert_eq!(
        dogleg_point(&[3.0, 4.0], &[3.0, 0.0], &[-1.0, 0.0], 2.0),
        vec![2.0, 0.0]
    );
}

#[test]
fn the_dogleg_point_is_the_zero_step_without_a_region_or_a_gradient() {
    assert_eq!(
        dogleg_point(&[3.0, 4.0], &[0.0, 0.0], &[0.0, 0.0], 0.0),
        vec![0.0, 0.0]
    );
    assert_eq!(
        dogleg_point(&[3.0, 4.0], &[0.5, 0.0], &[-1.0, 0.0], -1.0),
        vec![0.0, 0.0]
    );
}
