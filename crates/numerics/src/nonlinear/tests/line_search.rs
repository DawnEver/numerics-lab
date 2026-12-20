//! The strong-Wolfe search: every returned step meets its stated conditions, every failure is named.

use super::{strong_wolfe, WolfeControls, WolfeError, WolfeFailure, WolfeStep};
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
