use std::convert::Infallible;

use numerics::integrators::stochastic::{
    euler_maruyama, milstein, milstein_with_integrals, replay, Coefficients, Step, StepError,
};

#[test]
fn a_nonuniform_replay_resumes_identically_from_an_observed_state() {
    let times = [2.0, 2.25, 3.0, 3.5];
    let increments = [vec![0.5], vec![-0.25], vec![0.125]];
    let advance = |_: usize, step: Step<'_>| {
        euler_maruyama(step, |_, _| {
            Ok::<_, Infallible>(Coefficients {
                drift: vec![2.0],
                diffusion: vec![vec![3.0]],
            })
        })
    };
    let full = replay(&times, &increments, vec![1.0], advance).unwrap();
    assert_eq!(full, [vec![1.0], vec![3.0], vec![3.75], vec![5.125]]);
    let tail = replay(&times[1..], &increments[1..], full[1].clone(), advance).unwrap();
    assert_eq!(tail.as_slice(), &full[1..]);
}

#[test]
fn a_malformed_later_interval_refuses_the_entire_replay_before_the_first_step() {
    let times = [0.0, 1.0, 2.0];
    let increments = [vec![0.5], vec![0.25, 0.125]];
    assert!(
        replay::<Infallible>(&times, &increments, vec![0.0], |_, _| {
            panic!("must validate the complete path first")
        })
        .is_err()
    );
}

#[test]
fn noncommuting_diffusion_distinguishes_the_ordered_cross_integrals() {
    let step = Step {
        start: 0.0,
        end: 0.25,
        state: &[2.0, 0.0],
        increments: &[0.5, 0.25],
    };
    // Columns b_0=(1,0), b_1=(0,x) give D b_1 b_0=(0,1) and D b_0 b_1=(0,0).
    let evaluate = |_: f64, state: &[f64]| {
        Ok::<_, Infallible>((
            Coefficients {
                drift: vec![0.0, 0.0],
                diffusion: vec![vec![1.0, 0.0], vec![0.0, state[0]]],
            },
            vec![vec![0.0; 4], vec![0.0, 1.0, 0.0, 0.0]],
        ))
    };
    let path = [0.0, 0.09375, 0.03125, -0.09375];
    let reversed_cross_terms = [0.0, 0.03125, 0.09375, -0.09375];
    assert_eq!(
        milstein_with_integrals(step, &path, evaluate).unwrap(),
        [2.5, 0.59375]
    );
    assert_eq!(
        milstein_with_integrals(step, &reversed_cross_terms, evaluate).unwrap(),
        [2.5, 0.53125]
    );
    assert!(
        milstein_with_integrals::<Infallible>(step, &path[..3], |_, _| {
            panic!("malformed path must refuse before evaluation")
        })
        .is_err()
    );
}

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
    let corrected = || {
        milstein(step, |t, x| {
            Ok::<_, Infallible>((coefficients(t, x)?, vec![6.0]))
        })
        .unwrap()
    };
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
