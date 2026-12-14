use super::{minimize, Controls, Error, Evaluation, Stop};
use std::convert::Infallible;

const CONTROLS: Controls = Controls {
    relative_tolerance: 1e-12,
    max_iterations: 100,
    initial_relative_shift: 1e-8,
    maximum_relative_shift: 1e8,
    shift_growth: 2.0,
    armijo: 1e-4,
    step_shrink: 0.5,
    minimum_step: 1e-12,
};

#[test]
fn diagonal_mean_stays_finite_when_its_sum_overflows() {
    let large = f64::MAX;
    assert_eq!(super::diagonal_scale(&[large, 0.0, 0.0, large], 2), large);
}

#[test]
fn finite_unshifted_step_does_not_need_a_representable_shift_cap() {
    let curvature = 1e308;
    let energy = |x: f64| (0.5 * x) * (curvature * x);
    let result = minimize(
        vec![1e-154],
        CONTROLS,
        |x| evaluation(energy(x[0]), curvature * x[0], curvature),
        |x| Some(energy(x[0])),
    )
    .unwrap();
    assert_eq!(result.stop, Stop::Converged);
    assert!(result.point[0].abs() < 1e-160);
}

// The signature the objective callback requires.
#[allow(clippy::unnecessary_wraps)]
fn evaluation(value: f64, gradient: f64, hessian: f64) -> Result<Evaluation, Infallible> {
    Ok(Evaluation {
        value,
        gradient: vec![gradient],
        hessian: vec![hessian],
    })
}

#[test]
fn singular_hessian_shifts_to_find_the_analytic_minimum() {
    let energy = |x: f64| x.powi(4) + x;
    let solved = minimize(
        vec![0.0],
        CONTROLS,
        |x| evaluation(energy(x[0]), 4.0 * x[0].powi(3) + 1.0, 12.0 * x[0].powi(2)),
        |x| Some(energy(x[0])),
    )
    .unwrap();
    assert_eq!(solved.stop, Stop::Converged);
    assert!((solved.point[0] + 0.25_f64.cbrt()).abs() < 1e-6);
}

#[test]
fn indefinite_hessian_shifts_instead_of_ascending() {
    let energy = |x: f64| x.powi(4) / 4.0 - x.powi(2) / 2.0;
    let solved = minimize(
        vec![0.25],
        CONTROLS,
        |x| evaluation(energy(x[0]), x[0].powi(3) - x[0], 3.0 * x[0].powi(2) - 1.0),
        |x| Some(energy(x[0])),
    )
    .unwrap();
    assert_eq!(solved.stop, Stop::Converged);
    assert!((solved.point[0] - 1.0).abs() < 1e-6);
}

#[test]
fn descent_tries_the_shift_cap_when_geometric_growth_would_skip_it() {
    let energy = |x: f64| x.powi(4) / 4.0 - x.powi(2) / 2.0;
    let solved = minimize(
        vec![0.25],
        Controls {
            initial_relative_shift: 0.75,
            maximum_relative_shift: 1.25,
            ..CONTROLS
        },
        |x| evaluation(energy(x[0]), x[0].powi(3) - x[0], 3.0 * x[0].powi(2) - 1.0),
        |x| Some(energy(x[0])),
    )
    .unwrap();
    assert_eq!(solved.stop, Stop::Converged);
    assert!((solved.point[0] - 1.0).abs() < 1e-6);
}

#[test]
fn domain_trial_backtracks_then_reports_line_search_exhaustion() {
    let energy = |x: f64| (x + 1.0).powi(2);
    let mut first_trials = Vec::new();
    let solved = minimize(
        vec![1.0],
        CONTROLS,
        |x| evaluation(energy(x[0]), 2.0 * (x[0] + 1.0), 2.0),
        |x| {
            first_trials.push(x[0]);
            (x[0] >= 0.0).then(|| energy(x[0]))
        },
    )
    .unwrap();
    assert_eq!(&first_trials[..2], &[-1.0, 0.0]);
    assert_eq!(solved.point, vec![0.0]);
    assert_eq!(solved.iterations, 1);
    assert_eq!(solved.stop, Stop::BacktrackLimit);
}

#[test]
fn exhausted_shift_and_iteration_budgets_are_distinct() {
    let no_shift = minimize(
        vec![0.0],
        Controls {
            maximum_relative_shift: 0.5,
            ..CONTROLS
        },
        |_| evaluation(0.0, 1.0, -1.0),
        |_| unreachable!(),
    )
    .unwrap();
    assert_eq!(no_shift.stop, Stop::DescentLimit);
    assert_eq!(no_shift.iterations, 0);

    let budget = minimize(
        vec![1.0],
        Controls {
            max_iterations: 1,
            ..CONTROLS
        },
        |x| evaluation(x[0] * x[0], 2.0 * x[0], 2.0),
        |x| Some(x[0] * x[0]),
    )
    .unwrap();
    assert_eq!(budget.stop, Stop::IterationLimit);
    assert_eq!(budget.iterations, 1);
    assert_eq!(budget.point, vec![0.0]);
}

#[test]
fn a_step_rounded_back_to_the_current_point_is_not_accepted() {
    let origin = 2_f64.powi(53);
    let solved = minimize(
        vec![origin],
        Controls {
            relative_tolerance: 0.0,
            ..CONTROLS
        },
        |_| evaluation(1.0, -0.5, 1.0),
        |_| panic!("an unchanged point must not be evaluated as a trial"),
    )
    .unwrap();
    assert_eq!(solved.point, vec![origin]);
    assert_eq!(solved.iterations, 0);
    assert_eq!(solved.stop, Stop::BacktrackLimit);
}

#[test]
fn invalid_controls_and_nonfinite_current_derivatives_refuse() {
    assert!(matches!(
        minimize(
            vec![0.0],
            Controls {
                shift_growth: 1.0,
                ..CONTROLS
            },
            |_| evaluation(0.0, 1.0, 1.0),
            |_| unreachable!(),
        ),
        Err(Error::InvalidControl("shift_growth"))
    ));
    assert!(matches!(
        minimize(
            vec![0.0],
            CONTROLS,
            |_| evaluation(0.0, f64::NAN, 1.0),
            |_| unreachable!(),
        ),
        Err(Error::NonFiniteEvaluation { iteration: 0 })
    ));
}

#[test]
fn solution_reports_distinct_decrement_and_gradient_energy_across_stop_modes() {
    let at_min = minimize(
        vec![0.0],
        CONTROLS,
        |_| evaluation(2.0, 0.0, 4.0),
        |_| unreachable!(),
    )
    .unwrap();
    assert_eq!(at_min.stop, Stop::Converged);
    assert_eq!(at_min.scaled_half_decrement_sq, Some(0.0));
    assert_eq!(at_min.scaled_gradient_energy, Some(0.0));

    let stalled = minimize(
        vec![0.0],
        Controls {
            relative_tolerance: 0.0,
            ..CONTROLS
        },
        |_| evaluation(4.0, 2.0, 2.0),
        |_| None,
    )
    .unwrap();
    assert_eq!(stalled.stop, Stop::BacktrackLimit);
    // step = -g/h = -1, slope = g*step = -2 -> -0.5 * (-2) / max(|4|, 1) = 0.25.
    assert!((stalled.scaled_half_decrement_sq.unwrap() - 0.25).abs() < 1e-15);
    assert!((stalled.scaled_gradient_energy.unwrap() - 0.25).abs() < 1e-15);

    let no_descent = minimize(
        vec![0.0],
        Controls {
            maximum_relative_shift: 0.5,
            ..CONTROLS
        },
        |_| evaluation(4.0, 2.0, -2.0),
        |_| unreachable!(),
    )
    .unwrap();
    assert_eq!(no_descent.stop, Stop::DescentLimit);
    assert_eq!(no_descent.scaled_half_decrement_sq, None);
    // 0.5 * 2^2 / (|-2| * max(|4|, 1)) = 2 / 8 = 0.25.
    assert!((no_descent.scaled_gradient_energy.unwrap() - 0.25).abs() < 1e-15);

    let capped = minimize::<Infallible>(
        vec![0.0],
        Controls {
            max_iterations: 0,
            ..CONTROLS
        },
        |_| unreachable!(),
        |_| unreachable!(),
    )
    .unwrap();
    assert_eq!(capped.stop, Stop::IterationLimit);
    assert_eq!(capped.scaled_half_decrement_sq, None);
    assert_eq!(capped.scaled_gradient_energy, None);
}
