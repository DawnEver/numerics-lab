use numerics::integrators::{get_integrator, IntegratorError, IntegratorState, TimeIntegrator};
use numerics::marching::{restart_at_event, Checkpoint};

fn bdf(order: u8) -> Box<dyn TimeIntegrator> {
    let name = format!("bdf{order}");
    let method = get_integrator(&name).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert_eq!(method.name(), name);
    assert_eq!(method.order(), order);
    method
}

fn monomials(time: f64, order: u8) -> Vec<f64> {
    (0..=order)
        .map(|degree| (-time).powi(i32::from(degree)))
        .collect()
}

#[test]
fn bdf3_through_bdf5_differentiate_uneven_history_to_the_available_order() {
    let times = [0.0, 0.125, 0.3125, 0.4375, 0.6875, 0.8125, 1.0, 1.125];
    for order in 3..=5 {
        let method = bdf(order);
        let mut state = method
            .start(monomials(times[0], order), times[0], None, None)
            .unwrap();
        for (previous, next) in times.iter().zip(&times[1..]) {
            let dt = next - previous;
            let sample = monomials(*next, order);
            let form = method.prepare(&state, dt, *next).unwrap();
            let available_order = state.us.len().min(usize::from(order));
            assert_eq!(form.t_eval.to_bits(), next.to_bits());
            assert_eq!(form.h_dot.len(), sample.len());
            for (degree, (&value, &history)) in sample
                .iter()
                .zip(&form.h_dot)
                .enumerate()
                .take(available_order + 1)
            {
                let exact = if degree == 0 {
                    0.0
                } else {
                    let power = i32::try_from(degree).unwrap();
                    -f64::from(power) * (-next).powi(power - 1)
                };
                let got = form.weights.alpha1.re * value + history;
                assert!(
                    (got - exact).abs() < 2e-11 * (1.0 + exact.abs()),
                    "BDF{order}, t={next}, degree={degree}, got {got}, expected {exact}"
                );
            }
            state = method.advance(&state, sample, dt, *next).unwrap();
            assert_eq!(
                state.us.len(),
                (available_order + 1).min(usize::from(order))
            );
        }
    }
}

fn decay_error(method: &dyn TimeIntegrator, steps: u32) -> f64 {
    let exact = |time: f64| (-2.0 * time).exp();
    let dt = 1.0 / f64::from(steps);
    let mut state = method.start(vec![exact(0.0)], 0.0, None, None).unwrap();
    for i in 1..=steps {
        let t = f64::from(i) * dt;
        // Supply exact seeds so startup error cannot dominate the multistep accuracy measurement.
        let next = if i < u32::from(method.order()) {
            exact(t)
        } else {
            let form = method.prepare(&state, dt, t).unwrap();
            // Solve the scalar residual u' + 2u = 0 with the production affine derivative.
            -form.h_dot[0] / (form.weights.alpha1.re + 2.0)
        };
        state = method.advance(&state, vec![next], dt, t).unwrap();
    }
    (state.last_u()[0] - exact(1.0)).abs()
}

#[test]
fn bdf3_through_bdf5_converge_at_the_selected_order_from_exact_seeds() {
    for order in 3..=5 {
        let method = bdf(order);
        let errors = [32, 64, 128].map(|steps| decay_error(&*method, steps));
        for pair in errors.windows(2) {
            let measured = (pair[0] / pair[1]).log2();
            assert!(
                (measured - f64::from(order)).abs() < 0.6,
                "BDF{order}: measured order {measured}, errors {errors:?}"
            );
        }
    }
}

#[test]
fn bdf5_restores_accepted_spacing_and_restarts_without_pre_event_history() {
    let method = bdf(5);
    let state_at = |state: &IntegratorState, t: f64| {
        method
            .advance(state, vec![t.powi(5)], t - state.t, t)
            .unwrap()
    };
    let mut state = method.start(vec![0.0], 0.0, None, None).unwrap();
    for t in [0.125, 0.3125, 0.4375, 0.6875] {
        state = state_at(&state, t);
    }
    let save = Checkpoint::take(&state, 5);
    let target = 0.8125;
    let expected = method.prepare(&state, target - state.t, target).unwrap();
    state = state_at(&state, 0.75);
    assert_ne!(
        method.prepare(&state, target - state.t, target).unwrap(),
        expected,
        "an accepted advance must change the stencil"
    );
    state = save.restore();
    assert_eq!(
        method.prepare(&state, target - state.t, target).unwrap(),
        expected
    );

    let restarted = restart_at_event(&*method, &state, state.t).unwrap();
    assert_eq!(restarted.us.len(), 1);
    let dt = target - state.t;
    let first = method.prepare(&restarted, dt, target).unwrap();
    let latest = state.last_u()[0];
    let trial = 0.25;
    let derivative = first.weights.alpha1.re * trial + first.h_dot[0];
    assert!((derivative - (trial - latest) / dt).abs() < 1e-12);
}

#[test]
fn bdf5_keeps_a_representable_history_offset_when_individual_products_overflow() {
    let method = bdf(5);
    let values = vec![1e308, -1e308, 0.0];
    let mut state = method.start(values.clone(), 0.0, None, None).unwrap();
    for time in [2.0, 4.0, 6.0, 8.0] {
        state = method.advance(&state, values.clone(), 2.0, time).unwrap();
    }
    assert_eq!(state.us.len(), 5);
    let form = method.prepare(&state, 2.0, 10.0).unwrap();
    let alpha = form.weights.alpha1.re;
    assert!((alpha - 137.0 / 120.0).abs() < 1e-14);
    for (index, (&history, value)) in form.h_dot.iter().zip(values).enumerate() {
        assert!(history.is_finite(), "component {index}: {history}");
        let derivative = alpha * value + history;
        assert!(
            derivative.abs() <= 1e294,
            "constant component {index} must have zero derivative, got {derivative}"
        );
    }
}

#[test]
fn cancelling_oversized_history_terms_do_not_erase_a_small_term() {
    let method = bdf(5);
    let mut state = method.start(vec![1e-300], 0.0, None, None).unwrap();
    for (time, value) in [(2.0, 0.0), (4.0, 0.0), (6.0, 1e308), (8.0, 1e308)] {
        state = method.advance(&state, vec![value], 2.0, time).unwrap();
    }
    let history = method.prepare(&state, 2.0, 10.0).unwrap().h_dot[0];
    // -5/2 and +5/2 cancel exactly, leaving only the oldest sample weighted by -1/10.
    assert!((history / -1e-301 - 1.0).abs() < 1e-14, "{history}");
}

#[test]
fn an_unrepresentable_history_offset_names_the_component() {
    let method = bdf(5);
    let mut state = method.start(vec![0.0], 0.0, None, None).unwrap();
    for (time, value) in [(2.0, 0.0), (4.0, 0.0), (6.0, 0.0), (8.0, 1e308)] {
        state = method.advance(&state, vec![value], 2.0, time).unwrap();
    }
    let error = method.prepare(&state, 2.0, 10.0).unwrap_err();
    assert!(error.to_string().contains("component 0"), "{error}");
}

#[test]
fn nonfinite_samples_never_enter_an_accepted_high_order_history() {
    for order in 3..=5 {
        let method = bdf(order);
        let start = method.start(vec![0.0, 1.0], 0.0, None, None).unwrap();
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let seed = method.start(vec![0.0, invalid], 0.0, None, None);
            let step = method.advance(&start, vec![0.0, invalid], 1.0, 1.0);
            for refused in [seed, step] {
                assert!(matches!(
                    refused,
                    Err(IntegratorError::NonfiniteBdfHistory { component: 1 })
                ));
            }
        }
    }
}

#[test]
fn nonfinite_clocks_never_enter_a_high_order_step_or_checkpoint() {
    for order in 3..=5 {
        let method = bdf(order);
        let start = method.start(vec![1.0], 0.0, None, None).unwrap();
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut restored = start.clone();
            restored.t = invalid;
            for refused in [
                method.start(vec![1.0], invalid, None, None).map(|_| ()),
                method.prepare(&start, 1.0, invalid).map(|_| ()),
                method.advance(&start, vec![2.0], 1.0, invalid).map(|_| ()),
                method.prepare(&restored, 1.0, 1.0).map(|_| ()),
                method.advance(&restored, vec![2.0], 1.0, 1.0).map(|_| ()),
            ] {
                assert!(matches!(
                    refused,
                    Err(IntegratorError::NonfiniteBdfTime { time }) if !time.is_finite()
                ));
            }
        }
    }
}

#[test]
fn a_positive_step_width_cannot_leave_the_absolute_clock_unchanged_or_earlier() {
    for order in 3..=5 {
        let method = bdf(order);
        let previous = 1.0e20;
        let start = method.start(vec![1.0], previous, None, None).unwrap();
        for next in [previous + 1.0, 0.0] {
            let expected = IntegratorError::NonIncreasingBdfTime { previous, next };
            assert_eq!(method.prepare(&start, 1.0, next).unwrap_err(), expected);
            assert_eq!(
                method.advance(&start, vec![2.0], 1.0, next).unwrap_err(),
                expected
            );
        }
    }
}

#[test]
fn an_empty_restored_bdf_history_refuses_prepare_and_advance_without_panicking() {
    for order in 3..=5 {
        let method = bdf(order);
        let mut restored = method.start(vec![1.0], 0.0, None, None).unwrap();
        restored.us.clear();
        assert!(matches!(
            method.prepare(&restored, 1.0, 1.0),
            Err(IntegratorError::EmptyBdfHistory)
        ));
        assert!(matches!(
            method.advance(&restored, vec![2.0], 1.0, 1.0),
            Err(IntegratorError::EmptyBdfHistory)
        ));
    }
}

#[test]
fn high_order_bdf_refuses_nonfinite_missing_or_unrepresentable_step_history() {
    let method = bdf(5);
    let start = method.start(vec![-1.0], 0.0, None, None).unwrap();
    for dt in [0.0, -0.25, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            method.prepare(&start, dt, 1.0),
            Err(IntegratorError::NonPositiveStep { .. })
        ));
    }
    let too_short = f64::from_bits(1);
    assert!(matches!(
        method.prepare(&start, too_short, too_short),
        Err(IntegratorError::DegenerateBdfGrid { .. })
    ));
    assert_eq!(
        method.advance(&start, vec![-2.0], too_short, too_short),
        Err(IntegratorError::DegenerateBdfGrid { dt: too_short })
    );
    let prior = f64::EPSILON / 4.0;
    let mut history = method.advance(&start, vec![-2.0], prior, prior).unwrap();
    assert!(matches!(
        method.prepare(&history, 1.0, 1.0),
        Err(IntegratorError::DegenerateBdfGrid { .. })
    ));
    assert_eq!(
        method.advance(&history, vec![-3.0], 1.0, 1.0),
        Err(IntegratorError::DegenerateBdfGrid { dt: 1.0 })
    );
    history.steps.clear();
    let expected = IntegratorError::MissingBdfHistory {
        needed: 1,
        available: 0,
    };
    assert_eq!(method.prepare(&history, 1.0, 1.0).unwrap_err(), expected);
    assert_eq!(
        method.advance(&history, vec![-3.0], 1.0, 1.0).unwrap_err(),
        expected
    );
}

#[test]
fn a_malformed_restored_sample_or_width_cannot_be_committed_to_the_next_checkpoint() {
    let method = bdf(5);
    let start = method.start(vec![1.0], 0.0, None, None).unwrap();
    let state = method.advance(&start, vec![2.0], 1.0, 1.0).unwrap();
    let mut corrupt = state.clone();
    corrupt.us[0][0] = f64::NAN;
    assert!(matches!(
        method.advance(&corrupt, vec![3.0], 1.0, 2.0),
        Err(IntegratorError::NonfiniteBdfHistory { component: 0 })
    ));
    corrupt = state;
    corrupt.steps[0] = f64::INFINITY;
    assert!(matches!(
        method.advance(&corrupt, vec![3.0], 1.0, 2.0),
        Err(IntegratorError::NonPositiveStep { .. })
    ));
}
