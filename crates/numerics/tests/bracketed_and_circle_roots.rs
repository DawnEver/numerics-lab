//! Analytic references for the expanding-bracket Illinois search, the residual-slope line search and the
//! degree-two Fourier circle root.

use numerics::nonlinear::circle_root::choose;
use numerics::nonlinear::illinois::{directional_step, positive_root, Outcome, SearchError};
use std::f64::consts::{FRAC_PI_2, PI};

#[allow(clippy::needless_pass_by_value)] // consumed by the match
fn root(outcome: Result<Outcome, SearchError<()>>) -> f64 {
    match outcome {
        Ok(Outcome::Root(x)) => x,
        _ => panic!("expected a root"),
    }
}

#[test]
fn illinois_places_known_roots() {
    let r = root(positive_root(
        -2.0,
        0.5,
        8.0,
        1e-14,
        60,
        |x| Ok(x * x - 2.0),
    ));
    assert!((r - 2.0_f64.sqrt()).abs() < 1e-12);
    let r = root(positive_root(-1.0, 0.1, 10.0, 1e-14, 60, |x| {
        Ok((x - 1.0).tanh())
    }));
    assert!((r - 1.0).abs() < 1e-12);
    let r = root(positive_root(-1.0, 0.5, 8.0, 1e-14, 60, |x| {
        Ok(x.exp() - 2.0)
    }));
    assert!((r - 2.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn illinois_converges_superlinearly() {
    // Plain regula falsi on a convex function keeps one end fixed and converges linearly; Illinois halves the
    // stale value, giving order ~1.442. Errors e_{k+1} / e_k must fall well below any linear constant.
    let exact = 3.0_f64.cbrt();
    let mut errors = Vec::new();
    let r = root(positive_root(-3.0, 4.0, 8.0, 0.0, 200, |x| {
        errors.push((x - exact).abs());
        Ok(x * x * x - 3.0)
    }));
    assert!((r - exact).abs() < 1e-13);
    assert!(errors.len() < 30, "{} evaluations", errors.len());
    let tail: Vec<f64> = errors
        .iter()
        .copied()
        .filter(|&e| e > 1e-12 && e < 1e-2)
        .collect();
    let min_ratio = tail
        .windows(2)
        .map(|w| w[1] / w[0])
        .fold(f64::INFINITY, f64::min);
    assert!(min_ratio < 1e-2, "best contraction {min_ratio}");
}

#[test]
fn illinois_keeps_its_bracket_and_issues_each_sample_once() {
    let mut probes = Vec::new();
    let _ = positive_root(-2.0, 0.5, 8.0, 1e-14, 60, |x| {
        probes.push(x);
        Ok::<_, ()>(x * x - 2.0)
    });
    assert_eq!(&probes[..2], &[0.5, 4.0]);
    assert!(probes.iter().all(|&x| x > 0.0 && x <= 8.0));
    for w in probes[2..].windows(2) {
        assert_ne!(w[0], w[1]);
    }
    let mut probes = Vec::new();
    assert!(matches!(
        positive_root(-1.0, 0.25, 4.0, 0.0, 40, |x| {
            probes.push(x);
            Ok::<_, ()>(x - 1.0)
        }),
        Ok(Outcome::Root(r)) if r.to_bits() == 1.0_f64.to_bits()
    ));
    assert_eq!(probes, [0.25, 1.0, 2.0, 1.0]);
}

#[test]
fn illinois_refuses_non_bracketing_and_invalid_input() {
    assert!(matches!(
        positive_root(-2.0, 0.5, 1.0, 1e-12, 40, |x| Ok::<_, ()>(x - 2.0)),
        Ok(Outcome::Unbracketed)
    ));
    assert!(matches!(
        positive_root(-2.0, 3.0, 8.0, 1e-12, 0, |x| Ok::<_, ()>(x - 2.0)),
        Ok(Outcome::IterationLimit)
    ));
    assert!(matches!(
        positive_root(1.0, 0.5, 8.0, 1e-12, 40, Ok::<_, ()>),
        Err(SearchError::InvalidCoordinate)
    ));
    assert!(matches!(
        positive_root(-1.0, -0.5, 8.0, 1e-12, 40, Ok::<_, ()>),
        Err(SearchError::InvalidCoordinate)
    ));
    assert!(matches!(
        positive_root(-1.0, 0.5, 8.0, 1e-12, 40, |_| Ok::<_, ()>(f64::NAN)),
        Err(SearchError::NonfiniteValue)
    ));
    assert!(matches!(
        positive_root(-1.0, 0.5, 8.0, 1e-12, 40, |_| Ok::<_, ()>(-1.0)),
        Err(SearchError::FlatSecant)
    ));
    assert!(matches!(
        positive_root(-2.0, 1.0, 8.0, 1e-12, 40, |_| Err("refusal")),
        Err(SearchError::Evaluate("refusal"))
    ));
}

#[test]
fn directional_step_brackets_a_refused_full_step() {
    let mut evaluated = Vec::new();
    let accepted = directional_step(
        |x| {
            evaluated.push(x[0]);
            Ok::<_, ()>((x[0] < 0.9).then(|| vec![x[0] - 0.75]))
        },
        &[0.0],
        &[1.0],
        &[-0.75],
    )
    .unwrap();
    assert_eq!(evaluated, [1.0, 0.5]);
    assert_eq!(accepted, Some(vec![0.5]));
    assert_eq!(
        directional_step(|_| Ok::<_, ()>(None), &[0.0], &[1.0], &[-0.75]),
        Ok(None)
    );
    assert_eq!(
        directional_step(|_| Err("hard"), &[0.0], &[1.0], &[-0.75]),
        Err("hard")
    );
    // A descent full step is accepted as is.
    assert_eq!(
        directional_step(
            |x| Ok::<_, ()>(Some(vec![x[0] - 2.0])),
            &[0.0],
            &[1.0],
            &[-2.0]
        ),
        Ok(Some(vec![1.0]))
    );
}

fn waveform([c0, c1, s1, c2, s2]: [f64; 5], phi: f64) -> f64 {
    c0 + c1 * phi.cos() + s1 * phi.sin() + c2 * (2.0 * phi).cos() + s2 * (2.0 * phi).sin()
}

#[test]
fn circle_root_picks_the_root_facing_the_preferred_direction() {
    // cos(phi) = 0 at +-pi/2; the preferred direction selects which.
    let c = [0.0, 1.0, 0.0, 0.0, 0.0];
    assert!((choose(c, [0.0, 1.0]).unwrap() - FRAC_PI_2).abs() < 1e-12);
    assert!((choose(c, [0.0, -1.0]).unwrap() + FRAC_PI_2).abs() < 1e-12);
    // sin(phi) = 0 at 0 and pi.
    let c = [0.0, 0.0, 1.0, 0.0, 0.0];
    assert!(choose(c, [1.0, 0.0]).unwrap().abs() < 1e-12);
    assert!((choose(c, [-1.0, 0.0]).unwrap().abs() - PI).abs() < 1e-12);
    // A general second-harmonic waveform: the result is a root in (-pi, pi].
    let c = [0.1, 0.3, -0.7, 0.4, 0.2];
    let r = choose(c, [0.3, 0.8]).unwrap();
    assert!(waveform(c, r).abs() < 1e-12 && r > -PI - 1e-12 && r <= PI + 1e-12);
}

#[test]
fn circle_root_isolates_two_nearby_roots() {
    let delta = 2.0_f64.powi(-18);
    let got = choose([0.5 - delta * delta, 0., 0., 0.5, 0.], [1., 1.]).unwrap();
    assert!((got.cos() - delta).abs() < 1e-11 && got > 0.0);
}

#[test]
fn circle_root_constant_rootless_and_refused_cases() {
    assert!((choose([3.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0]).unwrap() - PI / 4.0).abs() < 1e-15);
    // 2 + cos(phi) has no root: the least-residual angle is pi.
    assert!((choose([2.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0]).unwrap().abs() - PI).abs() < 1e-12);
    assert!(choose([f64::NAN, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0]).is_err());
    assert!(choose([0.0, 1.0, 0.0, 0.0, 0.0], [f64::INFINITY, 0.0]).is_err());
}
