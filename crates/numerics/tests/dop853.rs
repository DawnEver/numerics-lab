//! A unit circular orbit has an exact endpoint and an exact solution inside each step.

use std::convert::Infallible;

use numerics::integrators::dop853::{advance, Trial};

fn oscillator(_time: f64, y: &[f64]) -> Result<Vec<f64>, Infallible> {
    Ok(vec![-y[1], y[0]])
}

#[test]
fn rounding_cannot_exceed_the_width_cap_in_either_direction() {
    for direction in [-1.0, 1.0] {
        let time = direction * 9_007_199_254_740_992.0;
        let trial = |width| Trial {
            time,
            bound: time + direction * 16.0,
            proposed_width: width,
            max_width: width,
            state: &[1.0],
            initial_rate: &[0.0],
            relative: &[0.0],
            absolute: &[1.0],
        };
        assert!(
            advance::<Infallible>(trial(1.5), |_, _| panic!("no admissible clock step")).is_err()
        );
        let accepted = advance(trial(3.5), |_, _| Ok::<_, Infallible>(vec![0.0]))
            .unwrap()
            .unwrap();
        assert_eq!(accepted.width.to_bits(), (direction * 2.0).to_bits());
    }
}

#[test]
fn dense_output_refuses_a_query_that_only_rounds_to_the_endpoint_fraction() {
    let step = advance(
        Trial {
            time: -1.0,
            bound: 0.0,
            proposed_width: 1.0,
            max_width: 1.0,
            state: &[1.0],
            initial_rate: &[0.0],
            relative: &[0.0],
            absolute: &[1.0],
        },
        |_, _| Ok::<_, Infallible>(vec![0.0]),
    )
    .unwrap()
    .unwrap();
    let dense = step
        .dense_output(|_, _| Ok::<_, Infallible>(vec![0.0]))
        .unwrap();
    assert_eq!(dense.at(0.0).unwrap(), [1.0]);
    assert!(dense.at(f64::EPSILON / 4.0).is_err());
}

#[test]
fn a_nonrepresentable_trial_stage_retries_without_calling_the_rhs_on_it() {
    let initial = f64::MAX * 0.9999;
    let rate = 1e305;
    let step = advance(
        Trial {
            time: 0.,
            bound: 1.,
            proposed_width: 1.,
            max_width: 1.,
            state: &[initial],
            initial_rate: &[rate],
            relative: &[1.],
            absolute: &[1.],
        },
        |_, state| {
            assert!(state[0].is_finite());
            Ok::<_, Infallible>(vec![rate])
        },
    )
    .unwrap()
    .unwrap();
    assert!(step.time > 0. && step.time < 1.);
    assert!((step.state[0] / (initial + rate * step.time) - 1.).abs() < 2e-15);
    assert!(step.next_width <= step.width);
}

#[test]
fn a_finite_step_is_not_rejected_only_because_an_unscaled_defect_overflows() {
    let rate = 1e308;
    let width = 0.01_f64;
    let step = advance(
        Trial {
            time: 0.,
            bound: width,
            proposed_width: width,
            max_width: width,
            state: &[0.],
            initial_rate: &[rate],
            relative: &[0.],
            absolute: &[1e300],
        },
        |_, _| Ok::<_, Infallible>(vec![rate]),
    )
    .unwrap()
    .unwrap();
    assert_eq!(step.time.to_bits(), width.to_bits());
    assert!((step.state[0] / (rate * width) - 1.).abs() < 2e-15);
}

fn orbit_error(state: &[f64], time: f64) -> f64 {
    (state[0] - time.cos()).hypot(state[1] - time.sin())
}

fn endpoint_error(steps: u32) -> f64 {
    let bound = 3.0;
    let width = bound / f64::from(steps);
    let mut time = 0.0;
    let mut state = vec![1.0, 0.0];
    let mut rate = vec![0.0, 1.0];
    for _ in 0..steps {
        let accepted = advance(
            Trial {
                time,
                bound,
                proposed_width: width,
                max_width: width,
                state: &state,
                initial_rate: &rate,
                relative: &[1.0; 2],
                absolute: &[1.0; 2],
            },
            oscillator,
        )
        .unwrap()
        .unwrap();
        time = accepted.time;
        state = accepted.state;
        rate = accepted.end_rate;
    }
    assert!((time - bound).abs() < f64::EPSILON);
    orbit_error(&state, time)
}

#[test]
fn the_endpoint_has_global_order_eight() {
    let coarse = endpoint_error(4);
    let fine = endpoint_error(8);
    let order = (coarse / fine).log2();
    assert!(
        (7.7..8.3).contains(&order),
        "errors {coarse:e}, {fine:e}, order {order}"
    );
}

#[test]
fn the_controller_rejects_a_wide_trial_and_dense_output_stays_on_the_orbit() {
    let accepted = advance(
        Trial {
            time: 0.0,
            bound: 2.0,
            proposed_width: 2.0,
            max_width: 2.0,
            state: &[1.0, 0.0],
            initial_rate: &[0.0, 1.0],
            relative: &[1e-10; 2],
            absolute: &[1e-12; 2],
        },
        oscillator,
    )
    .unwrap()
    .unwrap();
    assert!(accepted.time < 2.0);
    assert!(orbit_error(&accepted.state, accepted.time) < 1e-9);
    let dense = accepted.dense_output(oscillator).unwrap();
    for fraction in [0.13, 0.37, 0.81] {
        let time = accepted.time * fraction;
        assert!(orbit_error(&dense.at(time).unwrap(), time) < 1e-8);
    }
    assert_eq!(dense.at(0.0).unwrap(), [1.0, 0.0]);
    assert_eq!(dense.at(accepted.time).unwrap(), accepted.state);
    assert!(dense.at(2.0).is_err());
}

#[test]
fn large_finite_constant_rate_stays_finite_inside_the_step() {
    const RATE: f64 = 1e306;
    const WIDTH: f64 = 0.01;
    let constant = |_: f64, _: &[f64]| Ok::<_, Infallible>(vec![RATE]);
    let accepted = advance(
        Trial {
            time: 0.0,
            bound: WIDTH,
            proposed_width: WIDTH,
            max_width: WIDTH,
            state: &[0.0],
            initial_rate: &[RATE],
            relative: &[0.0],
            absolute: &[1e299],
        },
        constant,
    )
    .unwrap()
    .unwrap();
    assert_eq!(accepted.time.to_bits(), WIDTH.to_bits());
    assert!((accepted.state[0] / (RATE * WIDTH) - 1.0).abs() < 1e-12);

    let dense = accepted.dense_output(constant).unwrap();
    for time in [WIDTH / 4.0, WIDTH / 2.0, 3.0 * WIDTH / 4.0] {
        let value = dense.at(time).unwrap()[0];
        assert!(
            value.is_finite(),
            "finite trajectory y'=constant returned {value}"
        );
        assert!((value / (RATE * time) - 1.0).abs() < 1e-12);
    }
    assert_eq!(dense.at(WIDTH).unwrap(), accepted.state);
}

#[test]
fn a_backward_step_reuses_the_initial_rate_and_defers_dense_stages() {
    let start = 0.5_f64;
    let state = [start.cos(), start.sin()];
    let mut evaluations = 0;
    let mut rhs = |time, values: &[f64]| {
        evaluations += 1;
        oscillator(time, values)
    };
    let step = advance(
        Trial {
            time: start,
            bound: 0.0,
            proposed_width: start,
            max_width: start,
            state: &state,
            initial_rate: &[-state[1], state[0]],
            relative: &[1.0; 2],
            absolute: &[1.0; 2],
        },
        &mut rhs,
    )
    .unwrap()
    .unwrap();
    assert_eq!(step.time.to_bits(), 0.0_f64.to_bits());
    assert!(step.width < 0.0);
    assert!(orbit_error(&step.state, 0.0) < 1e-8);
    let dense = step.dense_output(rhs).unwrap();
    assert_eq!(evaluations, 15); // 12 rates for the accepted step, then three extras.
    assert!(orbit_error(&dense.at(0.25).unwrap(), 0.25) < 1e-7);
}
