use super::*;
use crate::integrators::{Bdf1, GeneralizedAlpha, Newmark};

/// March a single torsional spring `J q'' = -k q` (the field stand-in) staggered to `t_end`.
fn spring(
    integ: &dyn TimeIntegrator,
    prediction: ForcePrediction,
    t_end: f64,
    steps: usize,
) -> Vec<StaggeredState> {
    let (j, k) = (1.0, 1.0);
    let march = StaggeredMarch::new(1, vec![j], None, prediction).unwrap();
    march
        .march(
            integ,
            vec![1.0],
            vec![0.0],
            0.0,
            t_end / f64::from(u32::try_from(steps).unwrap()),
            steps,
            |q, _, _| vec![-k * q[0]],
        )
        .unwrap()
}

fn spring_error(integ: &dyn TimeIntegrator, prediction: ForcePrediction, steps: usize) -> f64 {
    let t_end = 2.0;
    let last = spring(integ, prediction, t_end, steps).pop().unwrap();
    (last.q()[0] - t_end.cos()).abs()
}

fn observed_order(integ: &dyn TimeIntegrator, prediction: ForcePrediction) -> f64 {
    (spring_error(integ, prediction, 100) / spring_error(integ, prediction, 200)).log2()
}

#[test]
fn constant_torque_spin_up_is_exact_with_average_acceleration() {
    let (j, torque) = (0.02, 3.0);
    let march = StaggeredMarch::new(1, vec![j], None, ForcePrediction::Hold).unwrap();
    let states = march
        .march(
            &Newmark::default(),
            vec![0.0],
            vec![0.0],
            0.0,
            0.01,
            50,
            |_, _, _| vec![torque],
        )
        .unwrap();
    for s in &states {
        let t = s.t();
        let exact = torque * t * t / (2.0 * j);
        assert!((s.q()[0] - exact).abs() <= 1e-12 * exact.max(1.0), "t={t}");
        assert!((s.v()[0] - torque * t / j).abs() <= 1e-11 * (torque * t / j).max(1.0));
    }
}

#[test]
fn viscous_spin_up_reaches_the_terminal_speed_on_the_exact_exponential() {
    let (j, c, torque) = (0.5, 2.0, 4.0);
    let tau = j / c;
    let exact_v = |t: f64| torque / c * (1.0 - (-t / tau).exp());
    let exact_q = |t: f64| torque / c * (t - tau * (1.0 - (-t / tau).exp()));
    let error = |steps: usize| {
        let t_end = 10.0 * tau;
        let march = StaggeredMarch::new(1, vec![j], Some(vec![c]), ForcePrediction::Hold).unwrap();
        let states = march
            .march(
                &Newmark::default(),
                vec![0.0],
                vec![0.0],
                0.0,
                t_end / f64::from(u32::try_from(steps).unwrap()),
                steps,
                |_, _, _| vec![torque],
            )
            .unwrap();
        states
            .iter()
            .map(|s| {
                (s.q()[0] - exact_q(s.t()))
                    .abs()
                    .max((s.v()[0] - exact_v(s.t())).abs())
            })
            .fold(0.0_f64, f64::max)
    };
    let (e1, e2) = (error(200), error(400));
    assert!(e1 < 1e-3, "error {e1}");
    let order = (e1 / e2).log2();
    assert!((1.8..2.2).contains(&order), "viscous order {order}");
    // The terminal speed T / c.
    let march = StaggeredMarch::new(1, vec![j], Some(vec![c]), ForcePrediction::Hold).unwrap();
    let last = march
        .march(
            &Newmark::default(),
            vec![0.0],
            vec![0.0],
            0.0,
            0.01,
            2000,
            |_, _, _| vec![torque],
        )
        .unwrap()
        .pop()
        .unwrap();
    assert!((last.v()[0] - torque / c).abs() < 1e-10);
}

#[test]
fn a_geared_pair_reduced_by_its_ratio_spins_up_on_the_reduced_inertia() {
    // q = P q1 with P = [1, ratio]^T: body 2 turns `ratio` times body 1.
    let (j1, j2, ratio) = (0.3, 0.05, 4.0);
    let (t1, t2) = (2.0, -0.1);
    let p = [1.0, ratio];
    let m_r = congruence(&p, 2, 1, &[j1, 0.0, 0.0, j2]).unwrap();
    assert!((m_r[0] - (j1 + ratio * ratio * j2)).abs() < 1e-15);
    let f_r = p[0] * t1 + p[1] * t2;
    let march = StaggeredMarch::new(1, m_r.clone(), None, ForcePrediction::Linear).unwrap();
    let last = march
        .march(
            &Newmark::default(),
            vec![0.0],
            vec![0.0],
            0.0,
            0.01,
            100,
            |_, _, _| vec![f_r],
        )
        .unwrap()
        .pop()
        .unwrap();
    let t = last.t();
    let exact = f_r * t * t / (2.0 * (j1 + ratio * ratio * j2));
    assert!((last.q()[0] - exact).abs() < 1e-12 * exact);
    let q2 = ratio * last.q()[0];
    assert!((q2 - ratio * exact).abs() < 1e-11 * ratio * exact);
}

#[test]
fn staggered_spring_is_first_order_holding_and_second_order_extrapolating() {
    for integ in [
        Box::new(Newmark::default()) as Box<dyn TimeIntegrator>,
        Box::new(GeneralizedAlpha::new(0.8).unwrap()),
    ] {
        let hold = observed_order(integ.as_ref(), ForcePrediction::Hold);
        let linear = observed_order(integ.as_ref(), ForcePrediction::Linear);
        eprintln!(
            "{}: hold order {hold:.3}, linear order {linear:.3}",
            integ.name()
        );
        assert!(
            (0.85..1.2).contains(&hold),
            "{} hold order {hold}",
            integ.name()
        );
        assert!(
            (1.8..2.3).contains(&linear),
            "{} linear order {linear}",
            integ.name()
        );
    }
}

#[test]
fn the_spring_energy_does_not_drift_beyond_the_staggering_error() {
    // 20 periods of the unit spring with average acceleration; E = (v^2 + q^2) / 2, E0 = 1/2.
    let energy = |dt_steps: usize| {
        let t_end = 20.0 * std::f64::consts::TAU;
        let states = spring(
            &Newmark::default(),
            ForcePrediction::Linear,
            t_end,
            dt_steps,
        );
        states
            .iter()
            .map(|s| (f64::midpoint(s.v()[0].powi(2), s.q()[0].powi(2)) - 0.5).abs() / 0.5)
            .fold(0.0_f64, f64::max)
    };
    let (coarse, fine) = (energy(2000), energy(4000));
    eprintln!("energy deviation: {coarse:e} (dt ~ 0.063), {fine:e} (dt ~ 0.031)");
    assert!(coarse < 5e-2, "energy deviation {coarse}");
    // Newmark alone conserves this energy exactly; the deviation is the explicit (staggered) force
    // lag, a slow O(dt^3)-per-period gain: it falls at least fourfold per halving of dt.
    assert!(fine < 0.25 * coarse, "deviation {fine} vs {coarse}");
}

#[test]
fn refusals_are_named() {
    let ok = || StaggeredMarch::new(2, vec![2.0, 0.1, 0.1, 1.0], None, ForcePrediction::Hold);
    assert!(matches!(
        StaggeredMarch::new(2, vec![1.0; 3], None, ForcePrediction::Hold),
        Err(StaggeredError::NotSquare { what: "M", .. })
    ));
    assert!(matches!(
        StaggeredMarch::new(2, vec![1.0, 2.0, 2.0, 1.0], None, ForcePrediction::Hold),
        Err(StaggeredError::InertiaNotSpd(_))
    ));
    assert!(matches!(
        StaggeredMarch::new(2, vec![1.0, 0.0, 0.5, 1.0], None, ForcePrediction::Hold),
        Err(StaggeredError::InertiaNotSymmetric { .. })
    ));
    assert!(matches!(
        StaggeredMarch::new(1, vec![f64::NAN], None, ForcePrediction::Hold),
        Err(StaggeredError::NonFinite { what: "M" })
    ));
    let m = ok().unwrap();
    let nm = Newmark::default();
    assert!(matches!(
        m.start(&nm, vec![0.0], vec![0.0, 0.0], 0.0, &[0.0, 0.0]),
        Err(StaggeredError::ShapeMismatch { what: "q0", .. })
    ));
    let s = m
        .start(&nm, vec![0.0; 2], vec![0.0; 2], 0.0, &[1.0, 0.0])
        .unwrap();
    assert!(matches!(
        m.step(&nm, &s, 0.0, &[1.0, 0.0]),
        Err(StaggeredError::Integrator(
            IntegratorError::NonPositiveStep { .. }
        ))
    ));
    assert!(matches!(
        m.step(&nm, &s, f64::NAN, &[1.0, 0.0]),
        Err(StaggeredError::Integrator(
            IntegratorError::NonPositiveStep { .. }
        ))
    ));
    assert!(matches!(
        m.step(&nm, &s, 0.1, &[f64::INFINITY, 0.0]),
        Err(StaggeredError::NonFinite { what: "force" })
    ));
    assert!(matches!(
        m.step(&nm, &s, 0.1, &[1.0]),
        Err(StaggeredError::ShapeMismatch { what: "force", .. })
    ));
    let s1 = m
        .start(&Bdf1, vec![0.0; 2], vec![0.0; 2], 0.0, &[1.0, 0.0])
        .unwrap();
    assert!(matches!(
        m.step(&Bdf1, &s1, 0.1, &[1.0, 0.0]),
        Err(StaggeredError::FirstOrderScheme { name: "bdf1" })
    ));
}
