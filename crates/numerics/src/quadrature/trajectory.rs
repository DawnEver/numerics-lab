//! Step quadrature over sampled trajectories `(t_k, y_k)` on uniform or non-uniform time grids.
//!
//! Supports selectable integration rules ([`StepQuadratureRule`]) for total integral, cumulative
//! antiderivative, and root-mean-square reductions over arbitrary strictly increasing time grids.
//! Uses `neumaier_add` compensated summation so long trajectories with small increments
//! keep accuracy.

use std::fmt;

use crate::neumaier_add;

/// Every way trajectory quadrature can refuse its input or reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrajectoryQuadratureError {
    /// `times` and `values` do not have the same length.
    ShapeMismatch { times: usize, values: usize },
    /// Too few sample points for the requested rule.
    TooFewSamples { required: usize, got: usize },
    /// `times` is not strictly increasing (`times[index] <= times[index - 1]`).
    NonMonotonicTime { index: usize },
    /// A time or value entry is NaN or infinite.
    NonFiniteInput { kind: &'static str, index: usize },
    /// Total time span `t_last - t_first` overflows `f64`.
    NonFiniteSpan,
    /// Mean-square energy integral came out negative (possible for non-uniform Simpson when adjacent
    /// step widths differ by more than a factor of 2, producing negative endpoint weights).
    NegativeMeanSquare {
        rule: StepQuadratureRule,
        value: f64,
    },
}

impl fmt::Display for TrajectoryQuadratureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { times, values } => {
                write!(f, "times length ({times}) != values length ({values})")
            }
            Self::TooFewSamples { required, got } => {
                write!(
                    f,
                    "trajectory quadrature needs at least {required} samples, got {got}"
                )
            }
            Self::NonMonotonicTime { index } => {
                write!(f, "time grid is not strictly increasing at index {index}")
            }
            Self::NonFiniteInput { kind, index } => {
                write!(f, "non-finite {kind} at index {index}")
            }
            Self::NonFiniteSpan => f.write_str("trajectory time span is not finite"),
            Self::NegativeMeanSquare { rule, value } => write!(
                f,
                "mean square under {rule:?} is negative ({value:.3e}) due to negative non-uniform \
                 quadrature weights; use StepQuadratureRule::Trapezoidal for guaranteed non-negativity"
            ),
        }
    }
}

impl std::error::Error for TrajectoryQuadratureError {}

/// Selectable integration rule over a sampled trajectory `(t_k, y_k)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepQuadratureRule {
    /// Left-endpoint Riemann sum: `sum y_k * (t_{k+1} - t_k)`. Exact for constants (`n >= 2`).
    LeftRectangle,
    /// Right-endpoint Riemann sum: `sum y_{k+1} * (t_{k+1} - t_k)`. Exact for constants (`n >= 2`).
    RightRectangle,
    /// Composite trapezoidal rule: `sum 0.5 * (y_k + y_{k+1}) * (t_{k+1} - t_k)`.
    /// Exact for degree <= 1 (`n >= 2`); always has non-negative weights.
    #[default]
    Trapezoidal,
    /// Composite non-uniform quadratic Simpson rule over 3-point panels `(t_k, t_{k+1}, t_{k+2})`.
    /// Requires `n >= 3` samples (refuses `n < 3`). Exact for polynomials of degree <= 2 on
    /// arbitrary non-uniform grids (and degree <= 3 only on uniform grids). Note that endpoint
    /// weights become negative when adjacent step widths differ by more than a factor of 2.
    Simpson,
}

fn validate_trajectory(
    times: &[f64],
    values: &[f64],
    rule: StepQuadratureRule,
) -> Result<(), TrajectoryQuadratureError> {
    if times.len() != values.len() {
        return Err(TrajectoryQuadratureError::ShapeMismatch {
            times: times.len(),
            values: values.len(),
        });
    }
    let required = match rule {
        StepQuadratureRule::Simpson => 3,
        StepQuadratureRule::LeftRectangle
        | StepQuadratureRule::RightRectangle
        | StepQuadratureRule::Trapezoidal => 2,
    };
    if times.len() < required {
        return Err(TrajectoryQuadratureError::TooFewSamples {
            required,
            got: times.len(),
        });
    }
    for (index, &t) in times.iter().enumerate() {
        if !t.is_finite() {
            return Err(TrajectoryQuadratureError::NonFiniteInput {
                kind: "time",
                index,
            });
        }
        if index > 0 && t <= times[index - 1] {
            return Err(TrajectoryQuadratureError::NonMonotonicTime { index });
        }
    }
    if !(times[times.len() - 1] - times[0]).is_finite() {
        return Err(TrajectoryQuadratureError::NonFiniteSpan);
    }
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(TrajectoryQuadratureError::NonFiniteInput {
                kind: "value",
                index,
            });
        }
    }
    Ok(())
}

/// Exact integral of the unique quadratic interpolating `(t0, y0), (t1, y1), (t2, y2)` over `[t0, t2]`
/// (non-uniform Simpson panel with `h0 = t1 - t0`, `h1 = t2 - t1`).
fn non_uniform_simpson_pair(h0: f64, h1: f64, y0: f64, y1: f64, y2: f64) -> f64 {
    let h = h0 + h1;
    let w0 = (2.0 * h0 - h1) / (6.0 * h0);
    let w1 = (h * h) / (6.0 * h0 * h1);
    let w2 = (2.0 * h1 - h0) / (6.0 * h1);
    h * (w0 * y0 + w1 * y1 + w2 * y2)
}

/// Exact integral of the unique quadratic interpolating `(t0, y0), (t1, y1), (t2, y2)` over the
/// trailing sub-interval `[t1, t2]` (`h0 = t1 - t0`, `h1 = t2 - t1`).
fn quadratic_trailing_subinterval(h0: f64, h1: f64, y0: f64, y1: f64, y2: f64) -> f64 {
    let h = h0 + h1;
    let alpha = (2.0 * h1 * h1 + 3.0 * h0 * h1) / (6.0 * h);
    let beta = (h1 * h1 + 3.0 * h0 * h1) / (6.0 * h0);
    let eta = (h1 * h1 * h1) / (6.0 * h0 * h);
    alpha * y2 + beta * y1 - eta * y0
}

/// Exact integral of the unique quadratic interpolating `(t0, y0), (t1, y1), (t2, y2)` over the
/// leading sub-interval `[t0, t1]` (`h0 = t1 - t0`, `h1 = t2 - t1`).
fn quadratic_leading_subinterval(h0: f64, h1: f64, y0: f64, y1: f64, y2: f64) -> f64 {
    quadratic_trailing_subinterval(h1, h0, y2, y1, y0)
}

/// Integrate `values(times)` over `[times[0], times[n - 1]]` using `rule`.
///
/// # Errors
/// Refuses mismatched lengths, too few samples (`< 3` for [`StepQuadratureRule::Simpson`], `< 2`
/// otherwise), non-increasing times, or non-finite entries.
pub fn integrate_trajectory(
    times: &[f64],
    values: &[f64],
    rule: StepQuadratureRule,
) -> Result<f64, TrajectoryQuadratureError> {
    validate_trajectory(times, values, rule)?;
    let n = times.len();
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;

    match rule {
        StepQuadratureRule::LeftRectangle => {
            for k in 0..n - 1 {
                neumaier_add(&mut sum, &mut comp, values[k] * (times[k + 1] - times[k]));
            }
        }
        StepQuadratureRule::RightRectangle => {
            for k in 0..n - 1 {
                neumaier_add(
                    &mut sum,
                    &mut comp,
                    values[k + 1] * (times[k + 1] - times[k]),
                );
            }
        }
        StepQuadratureRule::Trapezoidal => {
            for k in 0..n - 1 {
                let dt = times[k + 1] - times[k];
                neumaier_add(
                    &mut sum,
                    &mut comp,
                    f64::midpoint(values[k], values[k + 1]) * dt,
                );
            }
        }
        StepQuadratureRule::Simpson => {
            let mut k = 0usize;
            while k + 2 < n {
                let h0 = times[k + 1] - times[k];
                let h1 = times[k + 2] - times[k + 1];
                let panel =
                    non_uniform_simpson_pair(h0, h1, values[k], values[k + 1], values[k + 2]);
                neumaier_add(&mut sum, &mut comp, panel);
                k += 2;
            }
            if k + 1 < n {
                // Even sample count (odd number of intervals): integrate the final interval with
                // the quadratic through the last three points `(n-3, n-2, n-1)`.
                let h0 = times[n - 2] - times[n - 3];
                let h1 = times[n - 1] - times[n - 2];
                let tail = quadratic_trailing_subinterval(
                    h0,
                    h1,
                    values[n - 3],
                    values[n - 2],
                    values[n - 1],
                );
                neumaier_add(&mut sum, &mut comp, tail);
            }
        }
    }

    Ok(sum + comp)
}

/// Cumulative integral `I[k] = integral_{t_0}^{t_k} y(t) dt` at every sample point (`I[0] = 0`).
///
/// For [`StepQuadratureRule::Simpson`] (`n >= 3`), every even-index entry `I[2m]` equals the
/// composite Simpson integral up to `t_{2m}`, and each odd-index entry uses the quadratic through
/// its enclosing 3-point panel so all entries are exact for polynomials of degree <= 2.
///
/// # Errors
/// As [`integrate_trajectory`].
pub fn cumulative_trajectory(
    times: &[f64],
    values: &[f64],
    rule: StepQuadratureRule,
) -> Result<Vec<f64>, TrajectoryQuadratureError> {
    validate_trajectory(times, values, rule)?;
    let n = times.len();
    let mut out = Vec::with_capacity(n);
    out.push(0.0);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;

    match rule {
        StepQuadratureRule::LeftRectangle => {
            for k in 0..n - 1 {
                neumaier_add(&mut sum, &mut comp, values[k] * (times[k + 1] - times[k]));
                out.push(sum + comp);
            }
        }
        StepQuadratureRule::RightRectangle => {
            for k in 0..n - 1 {
                neumaier_add(
                    &mut sum,
                    &mut comp,
                    values[k + 1] * (times[k + 1] - times[k]),
                );
                out.push(sum + comp);
            }
        }
        StepQuadratureRule::Trapezoidal => {
            for k in 0..n - 1 {
                let dt = times[k + 1] - times[k];
                neumaier_add(
                    &mut sum,
                    &mut comp,
                    f64::midpoint(values[k], values[k + 1]) * dt,
                );
                out.push(sum + comp);
            }
        }
        StepQuadratureRule::Simpson => {
            let mut k = 0usize;
            while k + 2 < n {
                let h0 = times[k + 1] - times[k];
                let h1 = times[k + 2] - times[k + 1];
                let first_half =
                    quadratic_leading_subinterval(h0, h1, values[k], values[k + 1], values[k + 2]);
                let second_half =
                    quadratic_trailing_subinterval(h0, h1, values[k], values[k + 1], values[k + 2]);
                neumaier_add(&mut sum, &mut comp, first_half);
                out.push(sum + comp);
                neumaier_add(&mut sum, &mut comp, second_half);
                out.push(sum + comp);
                k += 2;
            }
            if k + 1 < n {
                let h0 = times[n - 2] - times[n - 3];
                let h1 = times[n - 1] - times[n - 2];
                let tail = quadratic_trailing_subinterval(
                    h0,
                    h1,
                    values[n - 3],
                    values[n - 2],
                    values[n - 1],
                );
                neumaier_add(&mut sum, &mut comp, tail);
                out.push(sum + comp);
            }
        }
    }

    Ok(out)
}

/// Root-mean-square of `values(times)` over `[times[0], times[n - 1]]`:
/// `sqrt((1 / (t_last - t_first)) * integral y(t)^2 dt)`.
///
/// # Errors
/// As [`integrate_trajectory`], plus [`TrajectoryQuadratureError::NegativeMeanSquare`] when a rule
/// with negative weights (such as non-uniform [`StepQuadratureRule::Simpson`] with `h1 > 2 h0`)
/// produces a negative mean-square estimate instead of clamping silently.
pub fn trajectory_rms(
    times: &[f64],
    values: &[f64],
    rule: StepQuadratureRule,
) -> Result<f64, TrajectoryQuadratureError> {
    validate_trajectory(times, values, rule)?;
    let squared: Vec<f64> = values.iter().map(|&v| v * v).collect();
    let span = times[times.len() - 1] - times[0];
    let energy = integrate_trajectory(times, &squared, rule)?;
    let mean_sq = energy / span;
    if mean_sq < 0.0 {
        return Err(TrajectoryQuadratureError::NegativeMeanSquare {
            rule,
            value: mean_sq,
        });
    }
    Ok(mean_sq.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn non_uniform_simpson_is_exact_for_quadratics_on_both_odd_and_even_grids() {
        for times in [
            vec![0.0, 0.15, 0.5, 1.1, 2.0],
            vec![0.0, 0.1, 0.45, 0.9, 1.35, 2.0],
        ] {
            let values: Vec<f64> = times.iter().map(|&t| 3.0 * t * t - 2.0 * t + 5.0).collect();
            let exact = |t: f64| t * t * t - t * t + 5.0 * t;

            let total =
                integrate_trajectory(&times, &values, StepQuadratureRule::Simpson).expect("total");
            assert!(
                (total - exact(2.0)).abs() < 1e-13,
                "expected {}, got {total}",
                exact(2.0)
            );

            let cum =
                cumulative_trajectory(&times, &values, StepQuadratureRule::Simpson).expect("cum");
            assert_eq!(cum.len(), times.len());
            for (&t, &got) in times.iter().zip(&cum) {
                assert!(
                    (got - exact(t)).abs() < 1e-13,
                    "at t={t}: expected {}, got {got}",
                    exact(t)
                );
            }
        }
    }

    #[test]
    fn non_uniform_simpson_is_not_exact_on_a_cubic() {
        // On a non-uniform 3-point panel [0, 0.2, 1.0], the cubic error does not cancel as it
        // does on a uniform panel: exact integral of t^3 on [0, 1] is 0.25.
        let times = [0.0, 0.2, 1.0];
        let cubic: Vec<f64> = times.iter().map(|&t| t * t * t).collect();
        let got = integrate_trajectory(&times, &cubic, StepQuadratureRule::Simpson).expect("cubic");
        let err = (got - 0.25).abs();
        assert!(
            err > 1e-2,
            "non-uniform Simpson should not be exact on a cubic; got {got} (err={err:.3e})"
        );
    }

    #[test]
    fn observed_convergence_orders_on_halving_sine_grids() {
        // Exact integral of sin(t) over [0, 1] is 1 - cos(1).
        let exact = 1.0 - 1.0_f64.cos();
        let grid_err = |n_intervals: usize, rule: StepQuadratureRule| -> f64 {
            #[allow(clippy::cast_precision_loss)]
            let times: Vec<f64> = (0..=n_intervals)
                .map(|k| k as f64 / n_intervals as f64)
                .collect();
            let values: Vec<f64> = times.iter().map(|&t| t.sin()).collect();
            (integrate_trajectory(&times, &values, rule).expect("integrate") - exact).abs()
        };

        let cases = [
            (StepQuadratureRule::LeftRectangle, 0.95),
            (StepQuadratureRule::RightRectangle, 0.95),
            (StepQuadratureRule::Trapezoidal, 1.95),
            (StepQuadratureRule::Simpson, 3.9),
        ];
        for (rule, min_order) in cases {
            let e1 = grid_err(16, rule);
            let e2 = grid_err(32, rule);
            let e3 = grid_err(64, rule);
            let order1 = (e1 / e2).log2();
            let order2 = (e2 / e3).log2();
            assert!(
                order1 >= min_order && order2 >= min_order,
                "{rule:?}: expected order >= {min_order}, observed {order1:.2}, {order2:.2} \
                 (errors {e1:.3e}, {e2:.3e}, {e3:.3e})"
            );
        }
    }

    #[test]
    fn trapezoidal_and_rectangle_rules_match_exact_polynomials_and_sine_rms() {
        let times = vec![0.0, 0.3, 1.0, 2.5];
        let linear: Vec<f64> = times.iter().map(|&t| 4.0 * t + 1.0).collect();
        let trap = integrate_trajectory(&times, &linear, StepQuadratureRule::Trapezoidal)
            .expect("trapezoidal");
        assert!((trap - 15.0).abs() < 1e-13);

        let constant = vec![7.0; times.len()];
        assert!(
            (integrate_trajectory(&times, &constant, StepQuadratureRule::LeftRectangle)
                .expect("left")
                - 17.5)
                .abs()
                < 1e-13
        );
        assert!(
            (integrate_trajectory(&times, &constant, StepQuadratureRule::RightRectangle)
                .expect("right")
                - 17.5)
                .abs()
                < 1e-13
        );

        let n = 101usize;
        let t_sine: Vec<f64> = (0..n)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                {
                    k as f64 / (n - 1) as f64
                }
            })
            .collect();
        let amplitude = 3.2;
        let y_sine: Vec<f64> = t_sine
            .iter()
            .map(|&t| amplitude * (TAU * t).sin())
            .collect();
        let rms = trajectory_rms(&t_sine, &y_sine, StepQuadratureRule::Simpson).expect("rms");
        let expected_rms = amplitude / 2.0_f64.sqrt();
        assert!((rms - expected_rms).abs() < 1e-7);
    }

    #[test]
    fn refuses_malformed_trajectories_short_simpson_and_negative_rms() {
        assert!(matches!(
            integrate_trajectory(&[0.0, 1.0], &[1.0], StepQuadratureRule::Trapezoidal),
            Err(TrajectoryQuadratureError::ShapeMismatch {
                times: 2,
                values: 1
            })
        ));
        assert!(matches!(
            integrate_trajectory(&[0.0], &[1.0], StepQuadratureRule::Trapezoidal),
            Err(TrajectoryQuadratureError::TooFewSamples {
                required: 2,
                got: 1
            })
        ));
        assert!(matches!(
            integrate_trajectory(&[0.0, 1.0], &[1.0, 2.0], StepQuadratureRule::Simpson),
            Err(TrajectoryQuadratureError::TooFewSamples {
                required: 3,
                got: 2
            })
        ));
        assert!(matches!(
            cumulative_trajectory(&[0.0, 1.0], &[1.0, 2.0], StepQuadratureRule::Simpson),
            Err(TrajectoryQuadratureError::TooFewSamples {
                required: 3,
                got: 2
            })
        ));
        assert!(matches!(
            integrate_trajectory(
                &[0.0, 1.0, 1.0],
                &[1.0, 2.0, 3.0],
                StepQuadratureRule::Simpson
            ),
            Err(TrajectoryQuadratureError::NonMonotonicTime { index: 2 })
        ));
        assert!(matches!(
            integrate_trajectory(
                &[0.0, 1.0],
                &[1.0, f64::NAN],
                StepQuadratureRule::Trapezoidal
            ),
            Err(TrajectoryQuadratureError::NonFiniteInput {
                kind: "value",
                index: 1
            })
        ));

        // Non-uniform Simpson with h1 = 3 > 2*h0 gives w0 = -1/6 < 0 -> negative mean square refused.
        let rms_err = trajectory_rms(
            &[0.0, 1.0, 4.0],
            &[1.0, 0.0, 0.0],
            StepQuadratureRule::Simpson,
        )
        .expect_err("negative Simpson mean square must refuse");
        assert!(matches!(
            rms_err,
            TrajectoryQuadratureError::NegativeMeanSquare {
                rule: StepQuadratureRule::Simpson,
                value,
            } if value < 0.0
        ));
        assert!(
            rms_err.to_string().contains("Trapezoidal"),
            "error should recommend Trapezoidal: {rms_err}"
        );
    }
}
