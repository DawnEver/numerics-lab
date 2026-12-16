//! Step-ordered accumulation of a quadrature along an accepted trajectory: `start + sum_k h_k f_k`, added in the
//! order the steps were accepted (the order is part of the result in floating point).

use super::QuadratureError;

/// `start + sum_k h_k f_k` over `steps = [(h_k, f_k)]`, each `f_k` as wide as `start`, summed in step order.
/// With `f_k` the midpoint (or any one-point) sample of a rate, this is that rule's integral.
///
/// # Errors
/// [`QuadratureError::Width`] at the first step whose sample width differs from `start`.
pub fn integrate_steps(
    start: &[f64],
    steps: &[(f64, &[f64])],
) -> Result<Vec<f64>, QuadratureError> {
    let mut total = start.to_vec();
    for (step, &(h, value)) in steps.iter().enumerate() {
        if value.len() != total.len() {
            return Err(QuadratureError::Width {
                step,
                expected: total.len(),
                got: value.len(),
            });
        }
        for (total, &sample) in total.iter_mut().zip(value) {
            *total += h * sample;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::{integrate_steps, QuadratureError};

    #[test]
    fn the_result_keeps_the_order_of_the_accepted_steps() {
        let steps = [
            (1.0, &[1.0e16][..]),
            (1.0, &[1.0][..]),
            (0.5, &[-2.0e16][..]),
        ];
        assert_eq!(integrate_steps(&[0.0], &steps).unwrap(), [0.0]);
    }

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
        let total = integrate_steps(&[2.0, -1.0], &steps).unwrap();
        assert!((total[0] - 3.0).abs() < 1e-15 && total[1].abs() < 1e-15);
    }

    #[test]
    fn a_width_mismatch_is_refused_by_name() {
        assert_eq!(
            integrate_steps(&[0.0, 0.0], &[(1.0, &[1.0][..])]),
            Err(QuadratureError::Width {
                step: 0,
                expected: 2,
                got: 1
            })
        );
    }
}
