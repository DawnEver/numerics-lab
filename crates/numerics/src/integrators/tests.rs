use super::*;

const TOL: f64 = 1e-12;

/// March the scalar decay `u' = -lambda u` and return the final value.
///
/// The affine contract makes the step solvable in closed form for this scalar problem:
/// the residual is `u_dot + lambda*u_arg = 0`, and with `u_dot = alpha1*u + h_dot`,
/// `u_arg = alpha0*u + h_u` that is `(alpha1 + lambda*alpha0) u = -(h_dot + lambda*h_u)`.
/// So this exercises the SAME numbers a real driver would hand a linear solver.
// A step count converts to f64 exactly.
#[allow(clippy::cast_precision_loss)]
fn march_decay(integ: &dyn TimeIntegrator, lambda: f64, t_end: f64, n_step: usize) -> f64 {
    let dt = t_end / n_step as f64;
    let mut state = integ
        .start(vec![1.0], 0.0, Some(vec![-lambda]), None)
        .unwrap();
    for k in 0..n_step {
        let t_new = (k + 1) as f64 * dt;
        let form = integ.prepare(&state, dt, t_new).unwrap();
        let a0 = form.weights.alpha0.re;
        let a1 = form.weights.alpha1.re;
        let u = -(form.h_dot[0] + lambda * form.h_u[0]) / (a1 + lambda * a0);
        state = integ.advance(&state, vec![u], dt, t_new).unwrap();
    }
    state.last_u()[0]
}

#[test]
fn bdf1_is_first_order_and_bdf2_is_second_on_the_analytic_decay() {
    let exact = (-1.0_f64).exp(); // u' = -u, t_end = 1
    let err = |integ: &dyn TimeIntegrator, n| (march_decay(integ, 1.0, 1.0, n) - exact).abs();
    // Halving dt must cut the error by ~2 for a first-order scheme and ~4 for second order.
    let r1 = err(&Bdf1, 40) / err(&Bdf1, 80);
    let r2 = err(&Bdf2, 40) / err(&Bdf2, 80);
    assert!((1.7..2.4).contains(&r1), "bdf1 order ratio {r1}");
    assert!((3.2..4.8).contains(&r2), "bdf2 order ratio {r2}");
}

#[test]
fn bdf2_bootstraps_with_a_bdf1_step_when_it_has_only_one_state() {
    let state = Bdf2.start(vec![1.0, 2.0], 0.0, None, None).unwrap();
    let boot = Bdf2.prepare(&state, 0.1, 0.1).unwrap();
    let bdf1 = Bdf1.prepare(&state, 0.1, 0.1).unwrap();
    assert_eq!(boot, bdf1, "the first BDF2 step must BE a BDF1 step");
    // ...and once it has two, it is no longer BDF1.
    let two = Bdf2.advance(&state, vec![0.9, 1.8], 0.1, 0.1).unwrap();
    let real = Bdf2.prepare(&two, 0.1, 0.2).unwrap();
    assert_ne!(real.weights, bdf1.weights);
    assert!((real.weights.alpha1.re - 15.0).abs() < TOL); // 1.5/0.1
}

#[test]
fn bdf2_keeps_exactly_two_past_states() {
    let mut state = Bdf2.start(vec![0.0], 0.0, None, None).unwrap();
    for k in 1..6 {
        state = Bdf2
            .advance(&state, vec![f64::from(k)], 0.1, f64::from(k) * 0.1)
            .unwrap();
        assert!(state.us.len() <= 2, "history grew to {}", state.us.len());
    }
    assert_eq!(state.us, vec![vec![4.0], vec![5.0]]);
}

#[test]
fn bdf2_refuses_unstable_variable_step_ratios_and_accepts_stable_ones() {
    // Counterexample at r = dt / h = 3 (parasitic root rho = r^2 / (1 + 2 r) = 9/7 > 1):
    // history [1.0, 4.0] spaced by h = 4.0 followed by dt = 12.0 is refused.
    let counterexample = IntegratorState {
        us: vec![vec![1.0], vec![4.0]],
        t: 4.0,
        v: None,
        a: None,
        steps: vec![4.0],
    };
    let err = Bdf2.prepare(&counterexample, 12.0, 16.0).unwrap_err();
    assert!(matches!(
        err,
        IntegratorError::UnstableStepRatio {
            dt,
            previous,
            ratio,
            max_ratio,
        } if (dt - 12.0).abs() < 1e-12
            && (previous - 4.0).abs() < 1e-12
            && (ratio - 3.0).abs() < TOL
            && max_ratio == BDF2_MAX_STEP_RATIO
    ));

    // Exact stability boundary r = 1 + sqrt(2) is also refused.
    let unit = IntegratorState {
        us: vec![vec![0.0], vec![1.0]],
        t: 1.0,
        v: None,
        a: None,
        steps: vec![1.0],
    };
    assert!(matches!(
        Bdf2.prepare(&unit, BDF2_MAX_STEP_RATIO, 1.0 + BDF2_MAX_STEP_RATIO),
        Err(IntegratorError::UnstableStepRatio { .. })
    ));

    // Stable expansion (r = 2 < 1 + sqrt(2)) and contraction (r = 0.25) are exact on u(t) = t^2
    // and damp the homogeneous u' = 0 difference by rho = r^2 / (1 + 2 r) < 1.
    for dt in [2.0, 0.25] {
        let h = 1.0;
        let t_new = h + dt;
        let quad = IntegratorState {
            us: vec![vec![0.0], vec![h * h]],
            t: h,
            v: None,
            a: None,
            steps: vec![h],
        };
        let form = Bdf2.prepare(&quad, dt, t_new).unwrap();
        let u_new = t_new * t_new;
        let u_dot = form.weights.alpha1.re * u_new + form.h_dot[0];
        assert!(
            (u_dot - 2.0 * t_new).abs() < TOL,
            "variable-step BDF2 must differentiate t^2 exactly at r={}",
            dt / h
        );

        let homogeneous = Bdf2.prepare(&unit, dt, t_new).unwrap();
        let u_homogeneous = -homogeneous.h_dot[0] / homogeneous.weights.alpha1.re;
        let r = dt / h;
        let rho = r * r / (1.0 + 2.0 * r);
        assert!(rho < 1.0);
        // u_{n+1} - u_n = rho * (u_n - u_{n-1}) = rho for u_{n-1} = 0, u_n = 1.
        assert!(
            ((u_homogeneous - 1.0) - rho).abs() < TOL,
            "expected parasitic damping rho={rho}, got {}",
            u_homogeneous - 1.0
        );
    }
}

#[test]
fn the_newmark_defaults_give_the_average_acceleration_weights() {
    let w = Newmark::default().weights(0.5).unwrap();
    assert!((w.alpha1.re - 2.0 / 0.5).abs() < TOL);
    assert!((w.alpha2.re - 4.0 / (0.5 * 0.5)).abs() < TOL);
}

/// The property the affine contract exists to have: `advance` must reproduce exactly the
/// `v` and `a` that `prepare`'s offsets imply, or the history and the step form disagree.
#[test]
fn newmark_advance_agrees_with_its_own_prepared_form() {
    let integ = Newmark::default();
    let state = integ
        .start(
            vec![1.0, -2.0],
            0.0,
            Some(vec![0.5, 0.0]),
            Some(vec![0.0, 0.3]),
        )
        .unwrap();
    let dt = 0.05;
    let form = integ.prepare(&state, dt, dt).unwrap();
    let u_new = vec![1.1, -1.8];
    let next = integ.advance(&state, u_new.clone(), dt, dt).unwrap();
    let w = integ.weights(dt).unwrap();
    for (i, &u) in u_new.iter().enumerate() {
        let a_expected = w.alpha2.re * u + form.h_ddot[i];
        let v_expected = w.alpha1.re * u + form.h_dot[i];
        assert!((next.a.as_ref().unwrap()[i] - a_expected).abs() < TOL);
        assert!((next.v.as_ref().unwrap()[i] - v_expected).abs() < TOL);
    }
}

#[test]
fn generalized_alpha_at_rho_one_recovers_undamped_newmark_weights() {
    // rho_inf = 1 gives am = 1/2, af = 1/2, so beta = 1/4 and gamma = 1/2 -- the
    // average-acceleration pair, with alpha0 = alpha2-scaling both halved by (1 - a).
    let ga = GeneralizedAlpha::new(1.0).unwrap();
    assert!((ga.beta - NEWMARK_BETA).abs() < TOL, "beta {}", ga.beta);
    assert!((ga.gamma - NEWMARK_GAMMA).abs() < TOL, "gamma {}", ga.gamma);
    let dt = 0.25;
    let g = ga.weights(dt).unwrap();
    let n = Newmark::default().weights(dt).unwrap();
    // Every weight is exactly half the Newmark one at af = am = 1/2.
    assert!((g.alpha0.re - 0.5).abs() < TOL);
    assert!((g.alpha1.re - 0.5 * n.alpha1.re).abs() < TOL);
    assert!((g.alpha2.re - 0.5 * n.alpha2.re).abs() < TOL);
}

#[test]
fn generalized_alpha_is_the_only_scheme_that_shifts_the_evaluation_time() {
    let state = |i: &dyn TimeIntegrator| {
        i.start(vec![0.0], 0.0, Some(vec![0.0]), Some(vec![0.0]))
            .unwrap()
    };
    for integ in [
        Box::new(Bdf1) as Box<dyn TimeIntegrator>,
        Box::new(Bdf2),
        Box::new(Newmark::default()),
    ] {
        let s = state(integ.as_ref());
        assert!((integ.prepare(&s, 0.1, 0.1).unwrap().t_eval - 0.1).abs() < TOL);
    }
    let ga = GeneralizedAlpha::new(0.8).unwrap();
    let s = state(&ga);
    let form = ga.prepare(&s, 0.1, 0.1).unwrap();
    assert!(
        form.t_eval < 0.1,
        "t_eval {} was not shifted back",
        form.t_eval
    );
    // ...and h_u is nonzero only here, which is why StepForm carries it.
    let s2 = ga.start(vec![3.0], 0.0, None, None).unwrap();
    assert!(ga.prepare(&s2, 0.1, 0.1).unwrap().h_u[0].abs() > 0.0);
    assert_eq!(Bdf1.prepare(&s2, 0.1, 0.1).unwrap().h_u, vec![0.0]);
}

#[test]
fn a_spectral_radius_outside_the_unit_interval_is_refused() {
    for bad in [-0.1, 1.1, f64::NAN] {
        assert!(matches!(
            GeneralizedAlpha::new(bad).unwrap_err(),
            IntegratorError::SpectralRadiusOutOfRange { .. }
        ));
    }
}

#[test]
fn a_non_positive_step_is_refused_by_every_scheme() {
    for integ in [
        Box::new(Bdf1) as Box<dyn TimeIntegrator>,
        Box::new(Bdf2),
        Box::new(Newmark::default()),
        Box::new(GeneralizedAlpha::default()),
        Box::new(Hht::default()),
    ] {
        for dt in [0.0, -1.0] {
            let refused = matches!(
                integ.weights(dt),
                Err(IntegratorError::NonPositiveStep { .. })
            );
            assert!(refused, "{} accepted dt={dt}", integ.name());
        }
    }
}

#[test]
fn a_second_order_scheme_refuses_a_state_with_no_velocity_history() {
    // A first-order state handed to Newmark. Defaulting v/a to zero here would silently
    // change the trajectory, so it is a refusal.
    let first_order = Bdf1.start(vec![1.0], 0.0, None, None).unwrap();
    for integ in [
        Box::new(Newmark::default()) as Box<dyn TimeIntegrator>,
        Box::new(GeneralizedAlpha::default()),
        Box::new(Hht::default()),
    ] {
        assert!(matches!(
            integ.prepare(&first_order, 0.1, 0.1),
            Err(IntegratorError::MissingSecondOrderHistory { .. })
        ));
    }
}

#[test]
fn every_known_name_resolves_and_an_unknown_one_is_refused_by_name() {
    for name in KNOWN_INTEGRATORS {
        assert_eq!(get_integrator(name).unwrap().name(), name);
    }
    let err = get_integrator("rk4").unwrap_err();
    assert!(matches!(err, IntegratorError::UnknownKind { .. }));
    assert!(err.to_string().contains("rk4"));
}

#[test]
fn a_mismatched_initial_velocity_is_refused_rather_than_broadcast() {
    assert!(matches!(
        Newmark::default().start(vec![1.0, 2.0], 0.0, Some(vec![1.0]), None),
        Err(IntegratorError::ShapeMismatch { .. })
    ));
}

// ---- Dormand-Prince 5(4): explicit adaptive trial, judged against analytic solutions ----

mod dormand_prince {
    use crate::integrators::dormand_prince::{advance, dense_at, Accepted, Trial, STAGES};

    // The signature the right-hand-side callback requires.
    #[allow(clippy::unnecessary_wraps)]
    fn decay(t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        let _ = t;
        Ok(vec![-y[0]])
    }

    // The signature the right-hand-side callback requires.
    #[allow(clippy::unnecessary_wraps)]
    fn oscillator(_t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        Ok(vec![y[1], -y[0]])
    }

    /// One trial with tolerances so loose the proposed width is always accepted.
    fn one_step(rhs: fn(f64, &[f64]) -> Result<Vec<f64>, ()>, y0: &[f64], h: f64) -> Accepted {
        let rate = rhs(0.0, y0).unwrap();
        let n = y0.len();
        advance(
            Trial {
                time: 0.0,
                bound: h,
                proposed_width: h,
                max_width: h,
                state: y0,
                initial_rate: &rate,
                relative: &vec![1e3; n],
                absolute: &vec![1e3; n],
            },
            rhs,
        )
        .unwrap()
        .expect("loose tolerances accept the first trial")
    }

    #[test]
    fn local_error_is_fifth_order_on_decay() {
        // Local error O(h^6): halving h divides it by ~64.
        let err = |h: f64| (one_step(decay, &[1.0], h).state[0] - (-h).exp()).abs();
        let ratio = err(0.2) / err(0.1);
        assert!(
            (ratio.log2() - 6.0).abs() < 0.3,
            "observed order {}",
            ratio.log2()
        );
    }

    #[test]
    fn local_error_is_fifth_order_on_the_oscillator() {
        let err = |h: f64| {
            let s = one_step(oscillator, &[1.0, 0.0], h).state;
            (s[0] - h.cos()).hypot(s[1] + h.sin())
        };
        let ratio = err(0.2) / err(0.1);
        assert!(
            (ratio.log2() - 6.0).abs() < 0.3,
            "observed order {}",
            ratio.log2()
        );
    }

    /// March to `end` with FSAL reuse; returns final state and rhs-call count.
    fn march(y0: &[f64], end: f64, tol: f64) -> (Vec<f64>, usize, usize) {
        let n = y0.len();
        let mut calls = 0usize;
        let mut rhs = |t: f64, y: &[f64]| {
            calls += 1;
            oscillator(t, y)
        };
        let (mut t, mut y) = (0.0, y0.to_vec());
        let mut rate = rhs(0.0, &y).unwrap();
        let (mut width, mut steps) = (0.1, 0usize);
        while t < end {
            let acc = advance(
                Trial {
                    time: t,
                    bound: end,
                    proposed_width: width,
                    max_width: 1.0,
                    state: &y,
                    initial_rate: &rate,
                    relative: &vec![tol; n],
                    absolute: &vec![tol; n],
                },
                &mut rhs,
            )
            .unwrap()
            .expect("step");
            // FSAL: the last stage row is the rate at the accepted end.
            rate = acc.stages[(STAGES - 1) * n..].to_vec();
            t = acc.time;
            width = acc.next_width;
            y = acc.state;
            steps += 1;
        }
        (y, calls, steps)
    }

    #[test]
    fn step_control_meets_the_tolerance_and_reuses_the_last_stage() {
        for tol in [1e-6, 1e-9] {
            let end = 10.0;
            let (y, calls, steps) = march(&[1.0, 0.0], end, tol);
            let err = (y[0] - end.cos()).hypot(y[1] + end.sin());
            // Global error stays within a modest multiple of the per-step tolerance per unit time.
            assert!(err < 50.0 * tol * end, "tol {tol}: error {err}");
            // FSAL: an accepted-first-try step costs six new rates, never seven.
            assert!(
                calls <= 1 + 6 * steps + 6 * 4,
                "calls {calls}, steps {steps}"
            );
            assert!(calls > 6 * steps);
        }
    }

    #[test]
    fn a_failing_trial_is_rejected_and_shrunk() {
        let acc = advance(
            Trial {
                time: 0.0,
                bound: 10.0,
                proposed_width: 5.0,
                max_width: 10.0,
                state: &[1.0, 0.0],
                initial_rate: &[0.0, -1.0],
                relative: &[1e-8; 2],
                absolute: &[1e-8; 2],
            },
            oscillator,
        )
        .unwrap()
        .unwrap();
        assert!(acc.width < 5.0);
        assert!(
            acc.next_width <= acc.width * 1.0 + 1e-15,
            "no growth after a rejection"
        );
    }

    #[test]
    fn dense_output_is_fourth_order_at_interior_points() {
        // Interior interpolation error O(h^5): halving h divides it by ~32.
        let err = |h: f64| {
            let acc = one_step(decay, &[1.0], h);
            let qs: Vec<f64> = [0.25, 0.5, 0.75].iter().map(|x| x * h).collect();
            let d = dense_at(0.0, acc.width, &[1.0], &acc.dense_coefficients(), &qs).unwrap();
            qs.iter()
                .zip(d)
                .map(|(q, v)| (v - (-q).exp()).abs())
                .fold(0.0, f64::max)
        };
        let ratio = err(0.4) / err(0.2);
        assert!(
            ratio.log2() > 4.6,
            "observed dense order {}",
            ratio.log2() - 1.0
        );
    }

    #[test]
    fn dense_output_hits_both_endpoints() {
        let acc = one_step(oscillator, &[1.0, 0.0], 0.3);
        let d = dense_at(
            0.0,
            acc.width,
            &[1.0, 0.0],
            &acc.dense_coefficients(),
            &[0.0, 0.3],
        )
        .unwrap();
        // Rows per state, columns per query.
        assert!((d[0] - 1.0).abs() < 1e-15 && d[2].abs() < 1e-15);
        assert!((d[1] - acc.state[0]).abs() < 1e-14 && (d[3] - acc.state[1]).abs() < 1e-14);
    }

    #[test]
    fn a_backward_trial_clips_at_the_bound() {
        // y' = t^3, y(2) = 5: both embedded orders integrate a cubic exactly; y = 1 + t^4/4.
        let acc = advance(
            Trial {
                time: 2.0,
                bound: 0.5,
                proposed_width: 3.0,
                max_width: 4.0,
                state: &[5.0],
                initial_rate: &[8.0],
                relative: &[1e-10],
                absolute: &[1e-12],
            },
            |t: f64, _: &[f64]| Ok::<_, ()>(vec![t.powi(3)]),
        )
        .unwrap()
        .unwrap();
        assert_eq!(acc.time, 0.5);
        assert_eq!(acc.width, -1.5);
        assert!((acc.state[0] - 1.015_625).abs() < 2e-14);
        let ts = [2.0, 1.75, 1.0, 0.5];
        let d = dense_at(2.0, acc.width, &[5.0], &acc.dense_coefficients(), &ts).unwrap();
        for (t, v) in ts.iter().zip(d) {
            assert!((v - (1.0 + t.powi(4) / 4.0)).abs() < 3e-14);
        }
    }

    #[test]
    fn misaligned_channels_are_refused() {
        let r = advance(
            Trial {
                time: 0.0,
                bound: 1.0,
                proposed_width: 0.1,
                max_width: 1.0,
                state: &[1.0],
                initial_rate: &[1.0, 2.0],
                relative: &[1e-6],
                absolute: &[1e-6],
            },
            decay,
        );
        assert!(r.is_err());
    }
}

/// A two-state BDF2 history with previous spacing `h`, ready for a step of any size.
fn bdf2_history(h: f64) -> IntegratorState {
    IntegratorState {
        us: vec![vec![1.0], vec![0.9]],
        t: h,
        v: None,
        a: None,
        steps: vec![h],
    }
}

#[test]
fn bdf2_refuses_a_step_ratio_at_or_past_the_zero_stability_bound() {
    // Parasitic root r^2/(1+2r) has modulus >= 1 from r = 1+sqrt(2) on (Lean: parasitic_stable_iff).
    for r in [2.5, 3.0, BDF2_MAX_STEP_RATIO] {
        let state = bdf2_history(1.0);
        let err = Bdf2.prepare(&state, r, 1.0 + r).unwrap_err();
        assert!(
            matches!(err, IntegratorError::UnstableStepRatio { .. }),
            "r = {r}: {err:?}"
        );
        let text = err.to_string();
        assert!(text.contains("zero-stability limit"), "{text}");
        assert!(
            text.contains("restart with a single-step BDF1 bootstrap"),
            "{text}"
        );
    }
}

#[test]
fn bdf2_accepts_step_ratios_below_the_bound() {
    for r in [1.0, 2.4, 0.25] {
        let state = bdf2_history(0.1);
        assert!(
            Bdf2.prepare(&state, r * 0.1, 0.1 + r * 0.1).is_ok(),
            "r = {r}"
        );
    }
}
