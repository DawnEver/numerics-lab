use numerics::lti::identification::{
    fit_arx, fit_oe, fit_tf, nrmse, simulate, zoh_response, ArxError, ArxOrders, OutputErrorError,
    TfFitError, TfOrders,
};

/// A deterministic, persistently exciting input (a pseudo-random binary-ish sequence).
fn excitation(n: usize) -> Vec<f64> {
    let mut state: u32 = 0x2545_f491;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state % 2001) / 1000.0 - 1.0
        })
        .collect()
}

/// `y[k] = 1.5 y[k-1] - 0.7 y[k-2] + 0.5 u[k-2] - 0.25 u[k-3]`: na = 2, nb = 2, nk = 2.
fn plant(u: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; u.len()];
    for k in 3..u.len() {
        y[k] = 1.5 * y[k - 1] - 0.7 * y[k - 2] + 0.5 * u[k - 2] - 0.25 * u[k - 3];
    }
    y
}

#[test]
fn arx_recovers_a_noise_free_second_order_delayed_plant() {
    let u = excitation(200);
    let model = fit_arx(
        &u,
        &plant(&u),
        ArxOrders {
            na: 2,
            nb: 2,
            nk: 2,
        },
    )
    .unwrap();
    for (a, e) in model.denominator.iter().zip([1.0, -1.5, 0.7]) {
        assert!((a - e).abs() < 1e-10, "{model:?}");
    }
    for (b, e) in model.numerator.iter().zip([0.5, -0.25]) {
        assert!((b - e).abs() < 1e-10, "{model:?}");
    }
    assert_eq!(model.delay, 2);
}

#[test]
fn a_finite_impulse_response_fit_is_exact_with_no_output_lag() {
    let u = excitation(50);
    let y: Vec<f64> = (0..u.len())
        .map(|k| 2.0 * u[k] + if k > 0 { 3.0 * u[k - 1] } else { 0.0 })
        .collect();
    let model = fit_arx(
        &u,
        &y,
        ArxOrders {
            na: 0,
            nb: 2,
            nk: 0,
        },
    )
    .unwrap();
    assert_eq!(model.denominator, vec![1.0]);
    assert!(
        (model.numerator[0] - 2.0).abs() < 1e-12 && (model.numerator[1] - 3.0).abs() < 1e-12,
        "{model:?}"
    );
}

#[test]
fn a_constant_input_does_not_excite_two_taps() {
    let u = vec![1.0; 40];
    let y = vec![2.0; 40];
    let err = fit_arx(
        &u,
        &y,
        ArxOrders {
            na: 0,
            nb: 2,
            nk: 0,
        },
    )
    .unwrap_err();
    assert!(matches!(err, ArxError::RankDeficient(_)), "{err:?}");
    // Planted control: one tap is excited by the same constant.
    let model = fit_arx(
        &u,
        &y,
        ArxOrders {
            na: 0,
            nb: 1,
            nk: 0,
        },
    )
    .unwrap();
    assert!((model.numerator[0] - 2.0).abs() < 1e-14);
}

#[test]
fn refusals_name_their_cause() {
    let u = excitation(10);
    assert_eq!(
        fit_arx(
            &u,
            &u[..9],
            ArxOrders {
                na: 1,
                nb: 1,
                nk: 0
            }
        ),
        Err(ArxError::LengthMismatch {
            input: 10,
            output: 9
        })
    );
    assert_eq!(
        fit_arx(
            &u,
            &u,
            ArxOrders {
                na: 1,
                nb: 0,
                nk: 0
            }
        ),
        Err(ArxError::NoNumeratorTap)
    );
    assert_eq!(
        fit_arx(
            &u,
            &u,
            ArxOrders {
                na: 4,
                nb: 4,
                nk: 0
            }
        ),
        Err(ArxError::TooShort {
            rows: 6,
            coefficients: 8
        })
    );
    let mut bad = u.clone();
    bad[3] = f64::NAN;
    assert_eq!(
        fit_arx(
            &bad,
            &u,
            ArxOrders {
                na: 1,
                nb: 1,
                nk: 0
            }
        ),
        Err(ArxError::NotFinite)
    );
}

/// Deterministic zero-mean output noise of amplitude `level`.
fn noise(n: usize, level: f64) -> Vec<f64> {
    let mut state: u32 = 0x9e37_79b9;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            level * (f64::from(state % 2001) / 1000.0 - 1.0)
        })
        .collect()
}

/// `y = q^-1 (0.5 + 0.3 q^-1) / (1 - 1.2 q^-1 + 0.5 q^-2) u` plus white output noise.
fn oe_record(n: usize, level: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let u = excitation(n);
    let clean = simulate(&[0.5, 0.3], &[1.0, -1.2, 0.5], 1, &u);
    let y = clean
        .iter()
        .zip(noise(n, level))
        .map(|(c, e)| c + e)
        .collect();
    (u, y, clean)
}

#[test]
fn output_error_recovers_a_noisy_plant_that_biases_arx() {
    let (u, y, _) = oe_record(1500, 0.3);
    let orders = ArxOrders {
        na: 2,
        nb: 2,
        nk: 1,
    };
    let truth = [1.0, -1.2, 0.5];
    let oe = fit_oe(&u, &y, orders).unwrap();
    let arx = fit_arx(&u, &y, orders).unwrap();
    let error = |den: &[f64]| {
        den.iter()
            .zip(truth)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f64::max)
    };
    assert!(error(&oe.denominator) < 0.03, "{oe:?}");
    assert!(
        error(&arx.denominator) > 3.0 * error(&oe.denominator),
        "{arx:?} vs {oe:?}"
    );
    for (b, e) in oe.numerator.iter().zip([0.5, 0.3]) {
        assert!((b - e).abs() < 0.03, "{oe:?}");
    }
}

#[test]
fn output_error_is_exact_on_noise_free_data_and_a_wrong_order_shows_in_the_fit() {
    let (u, y, _) = oe_record(400, 0.0);
    let oe = fit_oe(
        &u,
        &y,
        ArxOrders {
            na: 2,
            nb: 2,
            nk: 1,
        },
    )
    .unwrap();
    assert!(oe.nrmse.unwrap() < 1e-6, "{oe:?}");
    // Planted control: one pole cannot reproduce the resonant pair.
    let low = fit_oe(
        &u,
        &y,
        ArxOrders {
            na: 1,
            nb: 2,
            nk: 1,
        },
    )
    .unwrap();
    assert!(low.nrmse.unwrap() > 0.05, "{low:?}");
}

#[test]
fn nrmse_and_simulation_are_analytic() {
    assert_eq!(
        simulate(&[1.0], &[1.0, -0.5], 0, &[1.0, 0.0, 0.0]),
        vec![1.0, 0.5, 0.25]
    );
    assert_eq!(
        simulate(&[2.0], &[1.0], 2, &[1.0, 1.0, 1.0]),
        vec![0.0, 0.0, 2.0]
    );
    assert_eq!(nrmse(&[1.0, 3.0], &[1.0, 3.0]), Some(0.0));
    assert_eq!(nrmse(&[1.0, 3.0], &[2.0, 2.0]), Some(1.0));
    assert_eq!(nrmse(&[2.0, 2.0], &[2.0, 2.0]), None);
}

#[test]
fn a_refused_arx_start_is_named() {
    let u = excitation(10);
    assert_eq!(
        fit_oe(
            &u,
            &u,
            ArxOrders {
                na: 1,
                nb: 0,
                nk: 0
            }
        ),
        Err(OutputErrorError::Start(ArxError::NoNumeratorTap))
    );
}

/// `H(s) = 6 / (s^2 + 3 s + 2)` (poles -1, -2) behind `delay` samples, ZOH-sampled at 0.1 s.
fn tf_record(delay: usize) -> (Vec<f64>, Vec<f64>) {
    let u: Vec<f64> = excitation(300).iter().map(|v| v.signum()).collect();
    let y = zoh_response(&[6.0], &[1.0, 3.0, 2.0], 0.1, delay, &u).unwrap();
    (u, y)
}

#[test]
fn a_continuous_second_order_plant_and_its_delay_are_recovered() {
    let (u, y) = tf_record(3);
    let fit = fit_tf(&u, &y, 0.1, TfOrders { poles: 2, zeros: 0 }, 0..=5).unwrap();
    assert_eq!(fit.delay, 3, "{fit:?}");
    for (a, e) in fit.denominator.iter().zip([1.0, 3.0, 2.0]) {
        assert!((a - e).abs() < 1e-4, "{fit:?}");
    }
    assert!((fit.numerator[0] - 6.0).abs() < 1e-4, "{fit:?}");
    assert!(fit.nrmse.unwrap() < 1e-6, "{fit:?}");
}

#[test]
fn a_wrong_pole_count_or_fixed_wrong_delay_shows_in_the_fit() {
    let (u, y) = tf_record(3);
    let low = fit_tf(&u, &y, 0.1, TfOrders { poles: 1, zeros: 0 }, 3..=3).unwrap();
    assert!(low.nrmse.unwrap() > 1e-3, "{low:?}");
    let late = fit_tf(&u, &y, 0.1, TfOrders { poles: 2, zeros: 0 }, 0..=0).unwrap();
    assert!(late.nrmse.unwrap() > 1e-3, "{late:?}");
}

#[test]
fn transfer_function_fit_refusals_name_their_cause() {
    let (u, y) = tf_record(0);
    let improper = TfOrders { poles: 1, zeros: 2 };
    assert_eq!(
        fit_tf(&u, &y, 0.1, improper, 0..=0),
        Err(TfFitError::Improper(improper))
    );
    assert_eq!(
        fit_tf(&u, &y, 0.0, TfOrders { poles: 1, zeros: 0 }, 0..=0),
        Err(TfFitError::Period(0.0))
    );
    #[allow(clippy::reversed_empty_ranges, reason = "the planted empty range")]
    let empty = 2..=1;
    assert_eq!(
        fit_tf(&u, &y, 0.1, TfOrders { poles: 1, zeros: 0 }, empty),
        Err(TfFitError::NoDelay)
    );
}
