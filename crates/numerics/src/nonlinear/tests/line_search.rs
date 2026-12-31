//! The line searches: every returned step meets its stated conditions, every failure is named.

use super::{
    armijo, backtracking, directional_line_search, strong_wolfe, BacktrackError, Ray,
    SufficientDecrease, WolfeControls, WolfeError, WolfeFailure, WolfeStep, DIRECTIONAL_CURVATURE,
};
use std::convert::Infallible;

fn search(
    phi_and_slope: impl Fn(f64) -> (f64, f64),
    phi0: f64,
    slope0: f64,
    controls: WolfeControls,
) -> Result<WolfeStep, WolfeError<Infallible>> {
    strong_wolfe(|a| Ok(phi_and_slope(a)), phi0, slope0, controls)
}

fn rosen(x: [f64; 2]) -> (f64, [f64; 2]) {
    let (a, b) = (1.0 - x[0], x[1] - x[0] * x[0]);
    (
        a * a + 100.0 * b * b,
        [-2.0 * a - 400.0 * x[0] * b, 200.0 * b],
    )
}

#[test]
fn a_step_on_rosenbrock_meets_both_conditions_for_either_curvature_constant() {
    let x = [-1.2, 1.0];
    let (phi0, g) = rosen(x);
    let norm = g[0].hypot(g[1]);
    let p = [-g[0] / norm, -g[1] / norm];
    let along = |a: f64| {
        let (f, g) = rosen([x[0] + a * p[0], x[1] + a * p[1]]);
        (f, g[0] * p[0] + g[1] * p[1])
    };
    let slope0 = along(0.0).1;
    for c2 in [0.9, 0.1] {
        let controls = WolfeControls {
            c2,
            ..WolfeControls::default()
        };
        let found = search(along, phi0, slope0, controls).unwrap();
        assert!(found.phi <= phi0 + 1e-4 * found.step * slope0);
        assert!(found.slope.abs() <= c2 * slope0.abs());
        assert!(!found.capped);
        // The returned phi and phi' are the ray's at the returned step.
        assert_eq!((found.phi, found.slope), along(found.step));
    }
}

#[test]
fn the_bracketing_doubles_past_a_too_short_first_step() {
    let controls = WolfeControls {
        c2: 0.1,
        ..WolfeControls::default()
    };
    let found = search(
        |a| ((a - 10.0).powi(2), 2.0 * (a - 10.0)),
        100.0,
        -20.0,
        controls,
    )
    .unwrap();
    assert!(found.slope.abs() <= 2.0);
    assert!(found.step > 1.0);
}

#[test]
fn the_returned_step_is_the_last_one_evaluated() {
    let mut last = f64::NAN;
    let found = strong_wolfe(
        |a| {
            last = a;
            Ok::<_, Infallible>(((a - 3.0).powi(2), 2.0 * (a - 3.0)))
        },
        9.0,
        -6.0,
        WolfeControls::default(),
    )
    .unwrap();
    assert_eq!(found.step, last);
}

#[test]
fn an_unbounded_ray_exhausts_the_budget_by_name() {
    let controls = WolfeControls {
        max_evaluations: 10,
        ..WolfeControls::default()
    };
    let failed = search(|a| (-a, -1.0), 0.0, -1.0, controls).unwrap_err();
    assert!(matches!(
        failed,
        WolfeError::Failed(WolfeFailure::Budget {
            max_evaluations: 10
        })
    ));
    assert!(failed.to_string().contains("raise max_evaluations"));
}

#[test]
fn a_jump_collapses_the_zoom_bracket_by_name() {
    let controls = WolfeControls {
        max_evaluations: 500,
        ..WolfeControls::default()
    };
    let jump = |a: f64| if a < 0.5 { (-a, -1.0) } else { (1.0, -1.0) };
    let failed = search(jump, 0.0, -1.0, controls).unwrap_err();
    let WolfeError::Failed(WolfeFailure::Collapsed { at, .. }) = failed else {
        panic!("expected a collapsed bracket, got {failed:?}");
    };
    assert!(at < 0.5 && 0.5 - at < 1e-15);
    assert!(failed.to_string().contains("collapsed"));
}

#[test]
fn a_step_still_falling_at_max_step_is_returned_capped() {
    let controls = WolfeControls {
        max_step: 1.0,
        ..WolfeControls::default()
    };
    let found = search(|a| (-a, -1.0), 0.0, -1.0, controls).unwrap();
    assert_eq!((found.step, found.capped), (1.0, true));
    let parabola = |a: f64| ((a - 0.5).powi(2) - 0.25, 2.0 * a - 1.0);
    assert!(!search(parabola, 0.0, -1.0, controls).unwrap().capped);
}

#[test]
fn a_cap_is_no_license_where_sufficient_decrease_fails() {
    let controls = WolfeControls {
        max_step: 1.0,
        ..WolfeControls::default()
    };
    let found = search(|a| (-a + 2.0 * a * a, -1.0 + 4.0 * a), 0.0, -1.0, controls).unwrap();
    assert!(!found.capped && found.slope.abs() <= 0.9);
}

#[test]
fn a_slope_that_is_not_strictly_negative_is_no_descent() {
    for slope0 in [-0.0, 0.0, 1.0, f64::NAN] {
        let failed = search(|a| (a * a, 2.0 * a), 0.0, slope0, WolfeControls::default());
        let Err(WolfeError::Failed(WolfeFailure::NoDescent { .. })) = failed else {
            panic!("phi'(0) = {slope0:?} searched: {failed:?}");
        };
    }
    // Planted control: the same parabola from the descent side lands at its minimum.
    let found = search(
        |a| ((a - 1.0).powi(2), 2.0 * (a - 1.0)),
        1.0,
        -2.0,
        WolfeControls::default(),
    )
    .unwrap();
    assert!((found.step - 1.0).abs() < 1e-12);
}

#[test]
fn constants_outside_the_open_ordering_are_refused() {
    for (c1, c2) in [(0.0, 0.9), (0.5, 0.5), (1e-4, 1.0), (f64::NAN, 0.9)] {
        let controls = WolfeControls {
            c1,
            c2,
            ..WolfeControls::default()
        };
        let refused = search(|a| (a * a, 2.0 * a), 1.0, -1.0, controls).unwrap_err();
        assert!(matches!(refused, WolfeError::InvalidConstants { .. }));
    }
}

#[test]
fn the_callers_refusal_passes_through_unchanged() {
    let refused = strong_wolfe(
        |_| Err::<(f64, f64), _>("outside the domain"),
        0.0,
        -1.0,
        WolfeControls::default(),
    )
    .unwrap_err();
    assert!(matches!(
        refused,
        WolfeError::Evaluation("outside the domain")
    ));
}

fn directional(
    residual: impl FnMut(&[f64]) -> Result<Option<Vec<f64>>, &'static str>,
    ray: Ray<'_>,
    r0: &[f64],
) -> Result<Option<Vec<f64>>, &'static str> {
    directional_line_search(residual, ray, r0, DIRECTIONAL_CURVATURE)
}

#[test]
fn backtracking_takes_the_first_accepted_halving_and_keeps_the_full_trial() {
    let found = backtracking(
        |s| Ok::<_, ()>(Some(s * 10.0)),
        |_, v: &f64| Ok(*v < 3.0),
        5,
        0.5,
    )
    .unwrap();
    assert_eq!(
        (found.step, found.trial, found.accepted, found.first),
        (0.25, Some(2.5), true, Some(10.0))
    );
    // An unevaluable trial is rejected and the search shrinks; exhaustion names the next length.
    let exhausted = backtracking(|_| Ok::<Option<f64>, ()>(None), |_, _| Ok(true), 3, 0.5).unwrap();
    assert_eq!(
        (exhausted.step, exhausted.trial, exhausted.accepted),
        (0.125, None, false)
    );
    assert_eq!(
        backtracking(|_| Ok::<_, ()>(Some(1.0)), |_, _| Ok(true), 0, 0.5),
        Err(BacktrackError::InvalidTries { tries: 0 })
    );
    assert_eq!(
        backtracking(|_| Ok::<_, ()>(Some(1.0)), |_, _| Ok(true), 3, 1.0),
        Err(BacktrackError::InvalidShrink { shrink: 1.0 })
    );
    assert_eq!(
        backtracking(|_| Err::<Option<f64>, _>("hard"), |_, _| Ok(true), 3, 0.5),
        Err(BacktrackError::Evaluation("hard"))
    );
}

#[test]
fn armijo_meets_sufficient_decrease_on_a_parabola() {
    // phi(t) = (t - 0.3)^2: phi(0) = 0.09, phi'(0) = -0.6; t = 1 rises, t = 0.5 decreases enough.
    let found = armijo(
        |t| Ok::<_, ()>(Some((t - 0.3) * (t - 0.3))),
        0.09,
        -0.6,
        1e-4,
        0.5,
        30,
    )
    .unwrap();
    assert!(found.accepted);
    assert_eq!(found.step, 0.5);
    let holds = SufficientDecrease::new::<()>(0.09, -0.6, 1e-4).unwrap();
    assert!(holds.holds(0.5, 0.04) && !holds.holds(1.0, 0.49) && !holds.holds(0.5, f64::NAN));
    assert_eq!(
        SufficientDecrease::new::<()>(0.0, 1.0, 1e-4),
        Err(BacktrackError::NotDescent { slope0: 1.0 })
    );
    assert_eq!(
        SufficientDecrease::new::<()>(0.0, -1.0, 1.0),
        Err(BacktrackError::InvalidArmijo { c1: 1.0 })
    );
}

#[test]
fn directional_search_brackets_a_refused_full_step() {
    let mut evaluated = Vec::new();
    let step = Ray::Step {
        start: &[0.0],
        step: &[1.0],
    };
    let accepted = directional(
        |x| {
            evaluated.push(x[0]);
            Ok((x[0] < 0.9).then(|| vec![x[0] - 0.75]))
        },
        step,
        &[-0.75],
    )
    .unwrap();
    assert_eq!(evaluated, [1.0, 0.5]);
    assert_eq!(accepted, Some(vec![0.5]));
    assert_eq!(directional(|_| Ok(None), step, &[-0.75]), Ok(None));
    assert_eq!(directional(|_| Err("hard"), step, &[-0.75]), Err("hard"));
    // A descent full step is accepted as is.
    assert_eq!(
        directional(|x| Ok(Some(vec![x[0] - 2.0])), step, &[-2.0]),
        Ok(Some(vec![1.0]))
    );
}

#[test]
fn an_extreme_endpoint_keeps_its_tiny_direction_after_the_large_terms_cancel() {
    let (max, tiny) = (f64::MAX, f64::from_bits(1));
    let (start, end) = ([-max, -max, 0.0], [max, max, tiny]);
    let r0 = [1.0, -1.0, -max];
    let mut calls = 0;
    let result = directional(
        |p| {
            calls += 1;
            Ok(Some(if p[0] > 0.0 {
                r0.iter().map(|v| -v).collect()
            } else {
                r0.to_vec()
            }))
        },
        Ray::Endpoint {
            start: &start,
            end: &end,
        },
        &r0,
    )
    .unwrap()
    .unwrap();
    assert!(calls > 1 && result[0] <= 0.0);
    assert!(result.iter().all(|v| v.is_finite()) && result != end);
}

#[test]
fn a_mixed_finite_direction_keeps_its_tiny_meaningful_component() {
    let (direction, r0) = ([1e308, 1e-320], [0.0, -1e308]);
    let mut calls = 0;
    let result = directional(
        |p| {
            calls += 1;
            Ok(Some(if p[0] > 5e307 {
                r0.iter().map(|v| -v).collect()
            } else {
                r0.to_vec()
            }))
        },
        Ray::Step {
            start: &[0.0, 0.0],
            step: &direction,
        },
        &r0,
    )
    .unwrap()
    .unwrap();
    assert!(calls > 1 && result[0] <= 5e307);
}

#[test]
fn overflowing_norms_compare_exactly_without_changing_the_smooth_finish() {
    let max = f64::MAX;
    let (r0, r1) = ([-max, max], [max / 4.0, max / 4.0]);
    let end = [1.0, 0.0];
    let result = directional(
        |_| Ok(Some(r1.to_vec())),
        Ray::Endpoint {
            start: &[0.0, 0.0],
            end: &end,
        },
        &r0,
    );
    assert_eq!(result, Ok(Some(end.to_vec())));
}
