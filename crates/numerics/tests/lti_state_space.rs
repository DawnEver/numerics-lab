use faer::c64;
use numerics::lti::state_space::{transfer_function, zoh_flow, StateSpace, StateSpaceError};

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-12, "{a:?} vs {b:?}");
    }
}

#[test]
fn a_transfer_function_realizes_in_controllable_canonical_form() {
    // H(s) = (2 s + 3) / (s^2 + 4 s + 5)
    let sys = transfer_function(&[2.0, 3.0], &[1.0, 4.0, 5.0]).unwrap();
    assert_eq!((sys.states(), sys.inputs(), sys.outputs()), (2, 1, 1));
    close(sys.a(), &[0.0, 1.0, -5.0, -4.0]);
    close(sys.b(), &[0.0, 1.0]);
    close(sys.c(), &[3.0, 2.0]);
    close(sys.d(), &[0.0]);
    assert!(!sys.feedthrough());
}

#[test]
fn a_biproper_transfer_function_carries_its_direct_term_and_normalizes_the_denominator() {
    // H(s) = (4 s + 2) / (2 s + 1) = 2: a = -1/2, b = 1, c = 1 - 1/2 * 2 = 0, d = 2
    let sys = transfer_function(&[4.0, 2.0], &[2.0, 1.0]).unwrap();
    close(sys.a(), &[-0.5]);
    close(sys.c(), &[0.0]);
    close(sys.d(), &[2.0]);
    assert!(sys.feedthrough());
    // a pure gain has no state; a numerator's leading zeros are not a degree
    let gain = transfer_function(&[0.0, 3.0], &[2.0]).unwrap();
    assert_eq!(gain.states(), 0);
    close(gain.d(), &[1.5]);
}

#[test]
fn an_improper_or_degenerate_transfer_function_refuses_by_name() {
    assert!(matches!(
        transfer_function(&[1.0, 0.0, 0.0], &[1.0, 1.0]),
        Err(StateSpaceError::Improper {
            numerator_degree: 2,
            denominator_degree: 1
        })
    ));
    assert!(matches!(
        transfer_function(&[1.0], &[0.0, 1.0]),
        Err(StateSpaceError::LeadingZero { .. })
    ));
    assert!(matches!(
        transfer_function(&[1.0], &[]),
        Err(StateSpaceError::Empty { .. })
    ));
    assert!(matches!(
        transfer_function(&[f64::NAN], &[1.0]),
        Err(StateSpaceError::NonFinite { .. })
    ));
}

#[test]
fn a_state_space_checks_its_sizes_and_expands_a_scalar_direct_term() {
    let sys = StateSpace::new(
        vec![-1.0],
        vec![1.0, 2.0],
        vec![1.0, 3.0],
        vec![0.5],
        1,
        2,
        2,
    )
    .unwrap();
    close(sys.d(), &[0.5, 0.5, 0.5, 0.5]);
    assert!(matches!(
        StateSpace::new(vec![-1.0, 0.0], vec![1.0], vec![1.0], vec![0.0], 1, 1, 1),
        Err(StateSpaceError::Width {
            what: "state-space A",
            expected: 1,
            found: 2
        })
    ));
}

#[test]
fn a_continuous_system_gives_its_output_and_derivative() {
    let sys = transfer_function(&[2.0, 3.0], &[1.0, 4.0, 5.0]).unwrap();
    let x = [1.0, -1.0];
    close(&sys.output(&x, &[7.0]).unwrap(), &[1.0]);
    close(&sys.dynamics(&x, &[7.0]).unwrap(), &[-1.0, 6.0]);
    assert!(matches!(
        sys.dynamics(&[1.0], &[7.0]),
        Err(StateSpaceError::Width {
            what: "state-space state",
            ..
        })
    ));
}

#[test]
fn zoh_of_a_first_order_lag_is_its_exact_discrete_pole_and_gain() {
    // 1 / (1 + tau s): A = -1/tau, B = 1, C = 1/tau. ZOH: Phi = exp(-T/tau), Gamma = tau (1 - exp(-T/tau)).
    let (tau, period) = (2e-3, 5e-4);
    let sys = transfer_function(&[1.0], &[tau, 1.0])
        .unwrap()
        .zoh(period)
        .unwrap();
    let pole = (-period / tau).exp();
    close(sys.a(), &[pole]);
    close(sys.b(), &[tau * (1.0 - pole)]);
    // The DC gain is kept: C Gamma / (1 - Phi) = 1.
    assert!((sys.c()[0] * sys.b()[0] / (1.0 - sys.a()[0]) - 1.0).abs() < 1e-12);
}

#[test]
fn zoh_of_a_double_integrator_is_the_kinematic_pair() {
    // x1' = x2, x2' = u: Phi = [[1, T], [0, 1]], Gamma = [T^2 / 2, T].
    let t = 0.1;
    let (phi, gamma) = zoh_flow(&[0.0, 1.0, 0.0, 0.0], &[0.0, 1.0], 2, 1, t).unwrap();
    close(&phi, &[1.0, t, 0.0, 1.0]);
    close(&gamma, &[t * t / 2.0, t]);
}

#[test]
fn zoh_keeps_c_and_d_and_planted_control_a_short_period_is_near_euler() {
    let sys = transfer_function(&[2.0, 3.0], &[1.0, 4.0, 5.0]).unwrap();
    let d = sys.zoh(1e-6).unwrap();
    close(d.c(), sys.c());
    close(d.d(), sys.d());
    // Phi = I + A T + O(T^2): planted control that the exponential is not an identity.
    let euler: Vec<f64> = [1.0, 0.0, 0.0, 1.0]
        .iter()
        .zip(sys.a())
        .map(|(i, a)| i + a * 1e-6)
        .collect();
    for (x, y) in d.a().iter().zip(&euler) {
        assert!((x - y).abs() < 1e-11, "{:?}", d.a());
    }
    assert!((d.a()[2] - (-5e-6)).abs() < 1e-11 && d.a()[2] != 0.0);
}

#[test]
fn zoh_refusals_name_their_cause() {
    let sys = transfer_function(&[1.0], &[1.0, 1.0]).unwrap();
    for period in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(sys.zoh(period), Err(StateSpaceError::SampleTime { .. })),
            "{period}"
        );
    }
    assert!(matches!(
        zoh_flow(&[0.0; 3], &[1.0], 2, 1, 1.0),
        Err(StateSpaceError::Width { what: "A", .. })
    ));
    assert!(matches!(
        zoh_flow(&[0.0; 4], &[1.0], 2, 1, 1.0),
        Err(StateSpaceError::Width { what: "B", .. })
    ));
    assert!(matches!(
        zoh_flow(&[f64::NAN], &[1.0], 1, 1, 1.0),
        Err(StateSpaceError::Discretization { .. })
    ));
}

fn siso_at(sys: &StateSpace, s: c64) -> c64 {
    sys.transfer_at(s).unwrap()[0]
}

fn near(a: c64, b: c64) {
    assert!((a - b).norm() <= 1e-12, "{a} vs {b}");
}

#[test]
fn series_and_parallel_multiply_and_add_transfer_functions() {
    let g1 = transfer_function(&[1.0], &[1.0, 1.0]).unwrap();
    let g2 = transfer_function(&[1.0, 3.0], &[1.0, 2.0]).unwrap(); // biproper: carries D
    let s = c64::new(0.3, 1.7);
    let (h1, h2) = (1.0 / (s + 1.0), (s + 3.0) / (s + 2.0));
    let series = g1.series(&g2).unwrap();
    assert_eq!(series.states(), 2);
    near(siso_at(&series, s), h1 * h2);
    near(siso_at(&g2.series(&g1).unwrap(), s), h1 * h2);
    near(siso_at(&g1.parallel(&g2).unwrap(), s), h1 + h2);
    // planted control: a width mismatch refuses by name
    let two = StateSpace::new(vec![], vec![], vec![], vec![1.0, 0.0, 0.0, 1.0], 0, 2, 2).unwrap();
    assert!(matches!(
        g1.series(&two),
        Err(StateSpaceError::Width { .. })
    ));
    assert!(matches!(
        g1.parallel(&two),
        Err(StateSpaceError::Width { .. })
    ));
}

#[test]
fn feedback_closes_the_loop_including_its_algebraic_part() {
    // 1/s under unit negative feedback is 1/(s + 1)
    let integrator = transfer_function(&[1.0], &[1.0, 0.0]).unwrap();
    let unit = transfer_function(&[1.0], &[1.0]).unwrap();
    let closed = integrator.feedback(&unit, -1.0).unwrap();
    close(closed.a(), &[-1.0]);
    // G = (s + 3)/(s + 2), H = 2/(s + 1), negative and positive: G / (1 -+ G H)
    let g = transfer_function(&[1.0, 3.0], &[1.0, 2.0]).unwrap();
    let h = transfer_function(&[2.0], &[1.0, 1.0]).unwrap();
    let s = c64::new(-0.2, 0.9);
    let (gs, hs) = ((s + 3.0) / (s + 2.0), 2.0 / (s + 1.0));
    near(
        siso_at(&g.feedback(&h, -1.0).unwrap(), s),
        gs / (1.0 + gs * hs),
    );
    near(
        siso_at(&g.feedback(&h, 1.0).unwrap(), s),
        gs / (1.0 - gs * hs),
    );
    // a static gain 2 under unit negative feedback is 2/3 (purely algebraic loop)
    let two = transfer_function(&[2.0], &[1.0]).unwrap();
    close(two.feedback(&unit, -1.0).unwrap().d(), &[2.0 / 3.0]);
    // planted control: unit gain under unit positive feedback is an ill-posed loop
    assert!(matches!(
        unit.feedback(&unit, 1.0),
        Err(StateSpaceError::Singular { .. })
    ));
}

#[test]
fn transfer_at_gives_dc_gain_and_refuses_a_pole() {
    let sys = transfer_function(&[2.0, 3.0], &[1.0, 4.0, 5.0]).unwrap();
    near(siso_at(&sys, c64::new(0.0, 0.0)), c64::new(0.6, 0.0));
    let integrator = transfer_function(&[1.0], &[1.0, 0.0]).unwrap();
    assert!(matches!(
        integrator.transfer_at(c64::new(0.0, 0.0)),
        Err(StateSpaceError::Singular { .. })
    ));
    // a 2x2 MIMO static map reads back entry by entry
    let mimo = StateSpace::new(
        vec![-1.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 0.0, 0.0, 5.0],
        1,
        2,
        2,
    );
    let g = mimo.unwrap().transfer_at(c64::new(0.0, 0.0)).unwrap();
    near(g[0], c64::new(1.0, 0.0));
    near(g[3], c64::new(5.0, 0.0));
}

#[test]
fn bode_reads_the_first_order_corner_and_unwraps_a_third_order_lag() {
    let lag = transfer_function(&[1.0], &[1.0, 1.0]).unwrap();
    let corner = lag.bode(&[1.0], None).unwrap();
    assert!((corner.magnitude_db[0][0] + 10.0 * 2f64.log10()).abs() <= 1e-12);
    assert!((corner.phase_deg[0][0] + 45.0).abs() <= 1e-12);
    // 1/(s+1)^3: phase falls through -180 continuously to near -270
    let cubic = transfer_function(&[1.0], &[1.0, 3.0, 3.0, 1.0]).unwrap();
    let grid: Vec<f64> = (0..=60)
        .map(|k| 10f64.powf(-1.0 + f64::from(k) / 20.0))
        .collect();
    let bode = cubic.bode(&grid, None).unwrap();
    let phase = &bode.phase_deg[0];
    assert!(phase.windows(2).all(|w| w[1] < w[0]), "{phase:?}");
    assert!((phase[60] + 3.0 * 100f64.atan().to_degrees()).abs() <= 1e-9);
    // discrete: x[k+1] = 0.5 x[k] + u, y = x is 1/(z - 0.5); at w = 0 (z = 1) the gain is 2
    let discrete = StateSpace::new(vec![0.5], vec![1.0], vec![1.0], vec![0.0], 1, 1, 1).unwrap();
    let dc = discrete.bode(&[0.0], Some(1.0)).unwrap();
    assert!((dc.magnitude_db[0][0] - 20.0 * 2f64.log10()).abs() <= 1e-12);
    assert!(matches!(
        discrete.bode(&[0.0], Some(0.0)),
        Err(StateSpaceError::SampleTime { .. })
    ));
}

#[test]
fn a_discrete_system_steps_its_state() {
    // y[k] = x[k], x[k+1] = 0.5 x[k] + u[k]: from 4 under u = 1, 1 the state is 0.5 (0.5 * 4 + 1) + 1 = 2.5.
    let sys = StateSpace::new(vec![0.5], vec![1.0], vec![1.0], vec![0.0], 1, 1, 1).unwrap();
    let mut x = vec![4.0];
    for u in [1.0, 1.0] {
        x = sys.dynamics(&x, &[u]).unwrap();
    }
    close(&x, &[2.5]);
}
