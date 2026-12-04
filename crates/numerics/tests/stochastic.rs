use std::convert::Infallible;

use numerics::integrators::stochastic::{euler_maruyama, milstein, Coefficients, Step, StepError};

#[test]
fn replayed_increment_distinguishes_euler_and_milstein() {
    let step = Step {
        start: 2.0,
        end: 2.25,
        state: &[2.0],
        increments: &[0.75],
    };
    // a(x)=1/2, b(x)=2x-1 and (Db)b=6 at x=2.
    let coefficients = |time: f64, state: &[f64]| {
        assert_eq!(time.to_bits(), 2.0_f64.to_bits());
        assert_eq!(state, &[2.0]);
        Ok::<_, Infallible>(Coefficients {
            drift: vec![0.5],
            diffusion: vec![vec![3.0]],
        })
    };
    let euler = euler_maruyama(step, coefficients).unwrap();
    let corrected = || milstein(step, |t, x| Ok((coefficients(t, x)?, vec![6.0]))).unwrap();
    assert_eq!(euler, [4.375]);
    assert_eq!(corrected(), [5.3125]);
    assert_eq!(corrected(), corrected());
}

#[test]
fn multidriver_euler_couples_channels_in_declared_order() {
    let step = Step {
        start: 0.0,
        end: 0.5,
        state: &[0.0, 10.0],
        increments: &[0.25, -0.5],
    };
    let result = euler_maruyama(step, |_, _| {
        Ok::<_, Infallible>(Coefficients {
            drift: vec![1.0, -2.0],
            diffusion: vec![vec![2.0, 6.0], vec![4.0, -2.0]],
        })
    })
    .unwrap();
    assert_eq!(result, [-2.0, 11.0]);
    let refusal = milstein::<Infallible>(step, |_, _| panic!("coefficient evaluator must not run"));
    assert!(
        matches!(refusal, Err(StepError::Invalid(why)) if why.contains("iterated Itô integrals"))
    );
}

#[test]
fn invalid_clock_is_refused_before_evaluation_and_malformed_coefficients_do_not_return_state() {
    let step = Step {
        start: 1.0,
        end: 1.0,
        state: &[0.0],
        increments: &[0.0],
    };
    assert!(euler_maruyama::<Infallible>(step, |_, _| panic!("zero duration")).is_err());
    let step = Step { end: 2.0, ..step };
    let bad = milstein(step, |_, _| {
        Ok::<_, Infallible>((
            Coefficients {
                drift: vec![1.0],
                diffusion: vec![vec![0.0]],
            },
            vec![f64::INFINITY],
        ))
    });
    assert!(matches!(bad, Err(StepError::Invalid(why)) if why.contains("(Db)b")));
}
