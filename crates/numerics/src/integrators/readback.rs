//! Fixed-step BDF read-back: the history row and sample rates, probed from the engines' own
//! affine form so the stencil has one source of truth ([`Bdf1`], [`Bdf2`]).
//!
//! A downstream crate differentiates a recorded sample series with exactly the stencil the
//! march used: BDF1 for the first rate (the bootstrap step), BDF2 after it.

use super::{check_dt, Bdf1, Bdf2, IntegratorError, IntegratorState, TimeIntegrator};
use std::sync::OnceLock;

/// The unit-step fixed BDF row: `u_dot = lead * u_{n+1} + sum_k history[k] * u_{n-k}` at
/// `dt = 1`, `history` most recent first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BdfRow {
    pub lead: f64,
    pub history: &'static [f64],
}

fn probe(engine: &impl TimeIntegrator, unit_states: Vec<Vec<f64>>) -> (f64, Vec<f64>) {
    let state = IntegratorState {
        us: unit_states,
        t: 0.0,
        v: None,
        a: None,
        steps: vec![1.0],
    };
    let form = engine
        .prepare(&state, 1.0, 1.0)
        .expect("a unit fixed-step BDF form always prepares");
    (form.weights.alpha1.re, form.h_dot)
}

/// The fixed-step row of BDF `order` (1 or 2).
///
/// # Errors
/// [`IntegratorError::UnknownKind`] for any other order.
pub fn bdf_row(order: u8) -> Result<BdfRow, IntegratorError> {
    static FIRST: OnceLock<(f64, Vec<f64>)> = OnceLock::new();
    static SECOND: OnceLock<(f64, Vec<f64>)> = OnceLock::new();
    // Basis-column states (stored oldest first) read the history back most recent first.
    let (lead, history) = match order {
        1 => FIRST.get_or_init(|| probe(&Bdf1, vec![vec![1.0]])),
        2 => SECOND.get_or_init(|| probe(&Bdf2, vec![vec![0.0, 1.0], vec![1.0, 0.0]])),
        _ => {
            return Err(IntegratorError::UnknownKind {
                kind: format!("bdf{order}"),
                known: "bdf1, bdf2",
            })
        }
    };
    Ok(BdfRow {
        lead: *lead,
        history,
    })
}

/// The BDF rates of a uniformly sampled series: BDF1 at `samples[1]`, BDF2 at every later
/// sample, so `len - 1` rates.
///
/// # Errors
/// [`IntegratorError::ShapeMismatch`] for fewer than two samples,
/// [`IntegratorError::NonPositiveStep`] for a non-positive or non-finite `dt`.
pub fn bdf_rates(samples: &[f64], dt: f64) -> Result<Vec<f64>, IntegratorError> {
    if samples.len() < 2 {
        return Err(IntegratorError::ShapeMismatch {
            expected: 2,
            got: samples.len(),
        });
    }
    check_dt(dt)?;
    if !dt.is_finite() {
        return Err(IntegratorError::NonPositiveStep { dt });
    }
    let first = bdf_row(1)?;
    let second = bdf_row(2)?;
    let mut rates = Vec::with_capacity(samples.len() - 1);
    rates.push((first.lead * samples[1] + first.history[0] * samples[0]) / dt);
    rates.extend(
        samples.windows(3).map(|x| {
            (second.lead * x[2] + second.history[0] * x[1] + second.history[1] * x[0]) / dt
        }),
    );
    Ok(rates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_the_textbook_bdf_stencils() {
        assert_eq!(
            bdf_row(1).unwrap(),
            BdfRow {
                lead: 1.0,
                history: &[-1.0]
            }
        );
        assert_eq!(
            bdf_row(2).unwrap(),
            BdfRow {
                lead: 1.5,
                history: &[-2.0, 0.5]
            }
        );
        assert!(matches!(
            bdf_row(3),
            Err(IntegratorError::UnknownKind { .. })
        ));
    }

    #[test]
    fn rows_annihilate_a_constant_and_differentiate_a_line() {
        for order in [1, 2] {
            let row = bdf_row(order).unwrap();
            let sum: f64 = row.lead + row.history.iter().sum::<f64>();
            assert_eq!(sum, 0.0);
            // u(t) = t at t = 0, -1, -2, ...: the rate must be exactly 1.
            let slope: f64 = row
                .history
                .iter()
                .zip([1.0, 2.0])
                .map(|(c, lag)| -c * lag)
                .sum();
            assert_eq!(slope, 1.0);
        }
    }

    #[test]
    fn rates_are_exact_on_a_quadratic_after_the_linear_startup() {
        assert_eq!(
            bdf_rates(&[1.0, 1.25, 2.0, 3.25], 0.5),
            Ok(vec![0.5, 2.0, 3.0])
        );
        assert_eq!(bdf_rates(&[1.0; 4], 0.5), Ok(vec![0.0; 3]));
    }

    #[test]
    fn rates_of_exp_decay_converge_at_the_method_order() {
        // y = exp(-t), y' = -y. BDF2 interior error is O(dt^2): halving dt quarters it.
        let max_err = |n: u32| {
            let dt = 1.0 / f64::from(n);
            let y: Vec<f64> = (0..=n).map(|i| (-f64::from(i) * dt).exp()).collect();
            let r = bdf_rates(&y, dt).unwrap();
            (2..y.len())
                .map(|i| (r[i - 1] + y[i]).abs())
                .fold(0.0, f64::max)
        };
        let ratio = max_err(64) / max_err(128);
        assert!((ratio - 4.0).abs() < 0.1, "BDF2 order ratio {ratio}");
        // The BDF1 startup rate is O(dt).
        let first = |dt: f64| (bdf_rates(&[1.0, (-dt).exp()], dt).unwrap()[0] + (-dt).exp()).abs();
        let ratio1 = first(1.0 / 64.0) / first(1.0 / 128.0);
        assert!((ratio1 - 2.0).abs() < 0.05, "BDF1 order ratio {ratio1}");
    }

    #[test]
    fn rates_refuse_short_series_and_bad_steps() {
        assert!(matches!(
            bdf_rates(&[1.0], 0.5),
            Err(IntegratorError::ShapeMismatch { .. })
        ));
        for dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                bdf_rates(&[1.0; 4], dt),
                Err(IntegratorError::NonPositiveStep { .. })
            ));
        }
    }
}
