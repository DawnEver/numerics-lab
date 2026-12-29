//! Stiff integrators judged against analytic solutions and published reference values.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use super::radau::{Attempt, Radau};
use super::{integrate, Context, StiffMethod, StiffOptions, StiffProblem, StiffStats};
use crate::integrators::dormand_prince::{advance, Trial};

const METHODS: [StiffMethod; 9] = [
    StiffMethod::RadauIIA,
    StiffMethod::Bdf {
        max_order: 5,
        ndf: false,
    },
    StiffMethod::Bdf {
        max_order: 5,
        ndf: true,
    },
    StiffMethod::Rodas3,
    StiffMethod::Rodas4,
    StiffMethod::Rosenbrock23,
    StiffMethod::Rosenbrock34,
    StiffMethod::Seulex,
    StiffMethod::Sibs,
];

/// `y' = A y` with `A = P diag(-1, -1e4) P^-1`, `P = [[1, 1], [1, -1]]`; no Jacobian supplied,
/// so the finite-difference fallback is exercised.
struct Linear;

const FAST: f64 = 1e4;

impl Linear {
    fn exact(t: f64) -> [f64; 2] {
        let (slow, fast) = ((-t).exp(), (-FAST * t).exp());
        [slow + fast, slow - fast]
    }
}

impl StiffProblem for Linear {
    type Error = ();
    fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        let (p, q) = ((-1.0 - FAST) / 2.0, f64::midpoint(-1.0, FAST));
        Ok(vec![p * y[0] + q * y[1], q * y[0] + p * y[1]])
    }
}

#[test]
fn the_linear_stiff_system_matches_its_exact_solution() {
    for method in METHODS {
        let options = StiffOptions::uniform(2, 1e-7, 1e-10);
        let run = integrate(&mut Linear, method, 0.0, &[2.0, 0.0], 5.0, &options).unwrap();
        let mut worst = 0.0f64;
        for (i, &t) in run.times.iter().enumerate() {
            let exact = Linear::exact(t);
            for k in 0..2 {
                worst = worst.max((run.states[2 * i + k] - exact[k]).abs());
            }
        }
        eprintln!("{method:?} linear max error {worst:e} {:?}", run.stats);
        assert!(worst < 1e-5, "{method:?} max error {worst}");
        assert!((*run.times.last().unwrap() - 5.0).abs() < f64::EPSILON);
    }
}

/// Count Dormand-Prince right-hand-side evaluations over `[0, end]` on [`Linear`].
fn dopri_evals(end: f64) -> usize {
    let mut evals = 0;
    let mut rhs = |t: f64, y: &[f64]| {
        evals += 1;
        Linear.rhs(t, y)
    };
    let (mut t, mut y, mut h) = (0.0, vec![2.0, 0.0], 1e-4);
    let mut rate = rhs(t, &y).unwrap();
    while t < end {
        let step = advance(
            Trial {
                time: t,
                bound: end,
                proposed_width: h,
                max_width: end,
                state: &y,
                initial_rate: &rate,
                relative: &[1e-7; 2],
                absolute: &[1e-10; 2],
            },
            &mut rhs,
        )
        .unwrap()
        .unwrap();
        (t, h) = (step.time, step.next_width);
        rate = step.stages[step.stages.len() - 2..].to_vec();
        y = step.state;
    }
    evals
}

#[test]
fn stiffness_is_handled_with_a_bounded_evaluation_count() {
    let explicit = dopri_evals(10.0);
    for method in METHODS {
        let options = StiffOptions::uniform(2, 1e-7, 1e-10);
        let s: StiffStats = integrate(&mut Linear, method, 0.0, &[2.0, 0.0], 10.0, &options)
            .unwrap()
            .stats;
        eprintln!("{method:?} {s:?} vs Dormand-Prince {explicit} evaluations");
        match method {
            // Linearly implicit Rosenbrock methods evaluate the exact Jacobian once per accepted
            // step (no frozen-Jacobian Newton loop). The order 3(2) pairs take O(tol^-1/3) steps
            // and still beat explicit by >30x; Rodas4 (order 4(3)) stays under 3000 rhs evals.
            StiffMethod::Rodas3 | StiffMethod::Rosenbrock23 => {
                assert!(
                    s.rhs_evals * 30 < explicit && s.jacobian_evals == s.accepted,
                    "{method:?} {s:?} vs explicit {explicit}"
                );
            }
            StiffMethod::Rodas4 | StiffMethod::Rosenbrock34 => {
                assert!(
                    s.rhs_evals < 3000 && s.jacobian_evals == s.accepted,
                    "{method:?} {s:?}"
                );
            }
            _ => {
                assert!(
                    s.rhs_evals < 3000 && s.jacobian_evals < 200,
                    "{method:?} {s:?}"
                );
            }
        }
        assert!(
            s.rhs_evals * 10 < explicit,
            "{method:?} {s:?} vs explicit {explicit}"
        );
    }
}

#[test]
fn the_linearly_implicit_methods_converge_at_their_classical_orders() {
    // Smooth non-autonomous nonlinear ODE: y' = -y^2 + cos(t) on [0, 1], judged against a tight
    // RadauIIA reference, with fixed max_step halved from h to h/2 (so the step is pinned to h).
    struct Smooth;
    impl StiffProblem for Smooth {
        type Error = ();
        fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            Ok(vec![-y[0] * y[0] + t.cos()])
        }
        fn jacobian(&mut self, _t: f64, y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![-2.0 * y[0]]))
        }
    }
    let ref_opts = StiffOptions::uniform(1, 1e-13, 1e-15);
    let y_ref = integrate(
        &mut Smooth,
        StiffMethod::RadauIIA,
        0.0,
        &[1.0],
        1.0,
        &ref_opts,
    )
    .unwrap()
    .last()[0];

    // Rosenbrock12 and Rosenbrock23 need narrower steps before their leading error term rules.
    for (method, expected_order, widest) in [
        (StiffMethod::Rodas3, 3.0, 0.1),
        (StiffMethod::Rodas4, 4.0, 0.1),
        (StiffMethod::Rosenbrock12, 2.0, 0.0125),
        (StiffMethod::Rosenbrock23, 3.0, 0.05),
        (StiffMethod::Rosenbrock34, 4.0, 0.1),
        (StiffMethod::EulerImplicit, 2.0, 0.1),
    ] {
        let mut errors = Vec::new();
        for h in [widest, widest / 2.0, widest / 4.0] {
            let mut opts = StiffOptions::uniform(1, 1.0, 1.0);
            opts.first_step = Some(h);
            opts.max_step = h;
            let y_end = integrate(&mut Smooth, method, 0.0, &[1.0], 1.0, &opts)
                .unwrap()
                .last()[0];
            errors.push((y_end - y_ref).abs());
        }
        let p1 = (errors[0] / errors[1]).log2();
        let p2 = (errors[1] / errors[2]).log2();
        assert!(
            p1 > expected_order - 0.15 && p2 > expected_order - 0.15,
            "{method:?} observed orders ({p1:.2}, {p2:.2}) from {errors:?}, expected ~{expected_order}"
        );
    }
}

#[test]
fn the_l_stable_rosenbrock_methods_damp_extreme_stiffness_in_one_step() {
    // Dynamic L-stability: y' = -1e10 y, y(0) = 1, single step h = 1 must land at |y(1)| ~ 0
    // (autonomous flag skips df/dt). Also verify forced variant y' = -1e10 (y - 1), y(0) = 0 -> y(1) ~ 1.
    struct Decay;
    impl StiffProblem for Decay {
        type Error = ();
        fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            Ok(vec![-1e10 * y[0]])
        }
        fn jacobian(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![-1e10]))
        }
        fn is_autonomous(&self) -> bool {
            true
        }
    }
    struct ForcedEquilibrium;
    impl StiffProblem for ForcedEquilibrium {
        type Error = ();
        fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            Ok(vec![-1e10 * (y[0] - 1.0)])
        }
        fn jacobian(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![-1e10]))
        }
        fn is_autonomous(&self) -> bool {
            true
        }
    }
    for method in [
        StiffMethod::Rodas3,
        StiffMethod::Rodas4,
        StiffMethod::Rosenbrock12,
        StiffMethod::Rosenbrock23,
    ] {
        let mut opts = StiffOptions::uniform(1, 1.0, 1.0);
        opts.first_step = Some(1.0);
        opts.max_step = 1.0;
        let decay = integrate(&mut Decay, method, 0.0, &[1.0], 1.0, &opts).unwrap();
        assert_eq!(decay.stats.accepted, 1, "{method:?} should take one step");
        assert!(
            decay.last()[0].abs() < 1e-8,
            "{method:?} dynamic L-stability failed: y(1) = {:e}",
            decay.last()[0]
        );
        let forced = integrate(&mut ForcedEquilibrium, method, 0.0, &[0.0], 1.0, &opts).unwrap();
        assert_eq!(forced.stats.accepted, 1);
        assert!(
            (forced.last()[0] - 1.0).abs() < 1e-8,
            "{method:?} forced L-stability failed: y(1) = {:e}",
            forced.last()[0]
        );
    }
}

/// Non-autonomous forced stiff problem: `y' = -1e4 (y - cos(t)) - sin(t)`, `y(0) = 2`,
/// whose exact solution is `y(t) = cos(t) + exp(-1e4 t)`. Pins `df/dt` handling in Rosenbrock.
struct ForcedStiff;

impl StiffProblem for ForcedStiff {
    type Error = ();
    fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        Ok(vec![-1e4 * (y[0] - t.cos()) - t.sin()])
    }
    fn jacobian(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
        Some(Ok(vec![-1e4]))
    }
}

#[test]
fn non_autonomous_forced_stiff_problem_tracks_exact_solution() {
    for method in METHODS {
        let options = StiffOptions::uniform(1, 1e-7, 1e-10);
        let run = integrate(&mut ForcedStiff, method, 0.0, &[2.0], 2.0, &options).unwrap();
        let mut worst = 0.0_f64;
        for (i, &t) in run.times.iter().enumerate() {
            let exact = t.cos() + (-1e4 * t).exp();
            worst = worst.max((run.states[i] - exact).abs());
        }
        assert!(worst < 5e-6, "{method:?} max error {worst:e}");
        assert!((*run.times.last().unwrap() - 2.0).abs() < f64::EPSILON);
    }
}

/// Robertson's chemical kinetics, with its analytic Jacobian.
struct Robertson;

impl StiffProblem for Robertson {
    type Error = ();
    fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        let a = -0.04 * y[0] + 1e4 * y[1] * y[2];
        let c = 3e7 * y[1] * y[1];
        Ok(vec![a, -a - c, c])
    }
    fn jacobian(&mut self, _t: f64, y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
        Some(Ok(vec![
            -0.04,
            1e4 * y[2],
            1e4 * y[1],
            0.04,
            -1e4 * y[2] - 6e7 * y[1],
            -1e4 * y[1],
            0.0,
            6e7 * y[1],
            0.0,
        ]))
    }
}

/// Reference values: the SUNDIALS CVODE example `cvRoberts_dns` (Hindmarsh et al., "Example
/// Programs for CVODE", LLNL; its published output `cvRoberts_dns.out`, the same problem as
/// the ODEPACK DLSODE demonstration). Five significant digits, so the check is relative `1e-4`.
const ROBERTSON: [(f64, [f64; 3]); 2] = [
    (40.0, [7.1583e-1, 9.1855e-6, 2.8416e-1]),
    (4e10, [5.2083e-8, 2.0833e-13, 1.0]),
];

#[test]
fn robertson_matches_the_published_reference_values() {
    for method in METHODS {
        for (end, reference) in ROBERTSON {
            let options = StiffOptions {
                relative: vec![1e-8; 3],
                absolute: vec![1e-14, 1e-20, 1e-12],
                ..StiffOptions::uniform(3, 0.0, 0.0)
            };
            let run =
                integrate(&mut Robertson, method, 0.0, &[1.0, 0.0, 0.0], end, &options).unwrap();
            let y = run.last();
            for k in 0..3 {
                let rel = (y[k] - reference[k]).abs() / reference[k];
                eprintln!(
                    "{method:?} t={end:e} y{} = {:.7e} relative error {rel:.2e} {:?}",
                    k + 1,
                    y[k],
                    run.stats
                );
                assert!(
                    rel < 1e-4,
                    "{method:?} t={end} y{} {} vs {}",
                    k + 1,
                    y[k],
                    reference[k]
                );
            }
        }
    }
}

/// Van der Pol, `y1'' - mu (1 - y1^2) y1' + y1 = 0`, as a first-order system.
struct VanDerPol(f64);

impl StiffProblem for VanDerPol {
    type Error = ();
    fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        Ok(vec![y[1], self.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]])
    }
    fn jacobian(&mut self, _t: f64, y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
        let mu = self.0;
        Some(Ok(vec![
            0.0,
            1.0,
            -2.0 * mu * y[0] * y[1] - 1.0,
            mu * (1.0 - y[0] * y[0]),
        ]))
    }
}

#[test]
fn van_der_pol_relaxation_period_matches_the_asymptotic_formula() {
    let mu = 1e3;
    // Relaxation-oscillation period to two terms (Dorodnitsyn 1947; Grasman, "Asymptotic
    // methods for relaxation oscillations", 1987):
    // T = (3 - 2 ln 2) mu + 3 a mu^(-1/3), a = 2.338107 the first zero of Ai(-x).
    // The neglected terms are O(ln(mu) / mu), about 1e-2 at mu = 1e3.
    let asymptotic = (3.0 - 2.0 * 2f64.ln()) * mu + 3.0 * 2.338_107 * mu.powf(-1.0 / 3.0);
    for method in METHODS {
        let options = StiffOptions::uniform(2, 1e-6, 1e-6);
        let run = integrate(
            &mut VanDerPol(mu),
            method,
            0.0,
            &[2.0, 0.0],
            3.0 * asymptotic,
            &options,
        )
        .unwrap();
        let crossings: Vec<f64> = (1..run.times.len())
            .filter_map(|i| {
                let (a, b) = (run.states[2 * (i - 1)], run.states[2 * i]);
                (a > 0.0 && b <= 0.0).then(|| {
                    let (t0, t1) = (run.times[i - 1], run.times[i]);
                    t0 + (t1 - t0) * a / (a - b)
                })
            })
            .collect();
        assert!(crossings.len() >= 2, "{method:?} {crossings:?}");
        let period = crossings[1] - crossings[0];
        eprintln!(
            "{method:?} period {period} vs asymptotic {asymptotic} {:?}",
            run.stats
        );
        assert!(
            (period - asymptotic).abs() < 1.0,
            "{method:?} period {period} vs {asymptotic}"
        );
    }
}

/// The harmonic oscillator, smooth and non-stiff, for the order measurement.
struct Oscillator;

impl StiffProblem for Oscillator {
    type Error = ();
    fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
        Ok(vec![y[1], -y[0]])
    }
}

/// Global error at `t = 2` after fixed Radau IIA steps of width `h`, Newton converged tightly.
fn radau_global_error(h: f64) -> f64 {
    let (relative, absolute) = (vec![1e-13; 2], vec![1e-13; 2]);
    let mut problem = Oscillator;
    let mut ctx = Context {
        problem: &mut problem,
        n: 2,
        relative: &relative,
        absolute: &absolute,
        stats: StiffStats::default(),
        times: vec![],
        states: vec![],
        suggested_next_step: None,
    };
    let mut radau = Radau::new(vec![0.0, 1.0, -1.0, 0.0]);
    let mut y = vec![1.0, 0.0];
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (2.0 / h).round() as usize;
    for i in 0..steps {
        #[allow(clippy::cast_precision_loss)]
        let t = i as f64 * h;
        let f0 = ctx.rhs(t, &y).unwrap();
        match radau.attempt(&mut ctx, t, &y, &f0, h, false).unwrap() {
            Attempt::Converged { state, .. } => y = state,
            Attempt::Diverged => {
                panic!("Newton diverged on a linear problem with its exact Jacobian")
            }
        }
    }
    (y[0] - 2f64.cos()).hypot(y[1] + 2f64.sin())
}

#[test]
fn radau_iia_converges_at_order_five() {
    let errors = [0.4, 0.2, 0.1].map(radau_global_error);
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        eprintln!("Radau IIA observed order {order:.3} ({pair:?})");
        assert!((order - 5.0).abs() < 0.3, "observed order {order}");
    }
}

#[test]
fn every_bdf_order_cap_is_selectable_and_a_bad_cap_is_refused() {
    let options = StiffOptions::uniform(2, 1e-6, 1e-9);
    for max_order in 1..=5 {
        for ndf in [false, true] {
            let method = StiffMethod::Bdf { max_order, ndf };
            let run = integrate(&mut Linear, method, 0.0, &[2.0, 0.0], 1.0, &options).unwrap();
            let err = (run.last()[0] - Linear::exact(1.0)[0]).abs();
            assert!(err < 1e-3, "order {max_order} ndf {ndf}: {err}");
        }
    }
    for max_order in [0, 6] {
        let method = StiffMethod::Bdf {
            max_order,
            ndf: true,
        };
        assert!(integrate(&mut Linear, method, 0.0, &[2.0, 0.0], 1.0, &options).is_err());
    }
}

#[test]
fn rosenbrock12_tracks_the_forced_stiff_solution_within_its_low_order() {
    let options = StiffOptions::uniform(1, 1e-5, 1e-8);
    let run = integrate(
        &mut ForcedStiff,
        StiffMethod::Rosenbrock12,
        0.0,
        &[2.0],
        2.0,
        &options,
    )
    .unwrap();
    for (&t, y) in run.times.iter().zip(&run.states) {
        let exact = t.cos() + (-1e4 * t).exp();
        assert!((y - exact).abs() < 1e-3, "t = {t}: {y} vs {exact}");
    }
}

#[test]
fn rosenbrock34_reuses_stage_three_so_one_autonomous_step_costs_three_rhs_evals() {
    struct AutoDecay;
    impl StiffProblem for AutoDecay {
        type Error = ();
        fn rhs(&mut self, _t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            Ok(vec![-2.0 * y[0]])
        }
        fn jacobian(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![-2.0]))
        }
        fn is_autonomous(&self) -> bool {
            true
        }
    }
    let mut opts = StiffOptions::uniform(1, 1.0, 1.0);
    opts.first_step = Some(0.1);
    opts.max_step = 0.1;
    let run = integrate(
        &mut AutoDecay,
        StiffMethod::Rosenbrock34,
        0.0,
        &[1.0],
        0.1,
        &opts,
    )
    .unwrap();
    assert_eq!(run.stats.accepted, 1);
    assert_eq!(
        run.stats.rhs_evals, 3,
        "Rosenbrock34 stage reuse must evaluate rhs only 3 times on one accepted autonomous step"
    );
}

#[test]
fn the_linearly_implicit_methods_honor_a_supplied_time_derivative() {
    // Forced stiff nonlinear decay: y' = -1e3 (y - cos(t)) - sin(t) - 0.1 (y - cos(t))^3,
    // exact solution y(t) = cos(t) when y(0) = 1.
    struct ForcedNonlinear {
        td_calls: usize,
    }
    impl StiffProblem for ForcedNonlinear {
        type Error = ();
        fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            let d = y[0] - t.cos();
            Ok(vec![-1.0e3 * d - t.sin() - 0.1 * d.powi(3)])
        }
        fn jacobian(&mut self, t: f64, y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            let d = y[0] - t.cos();
            Some(Ok(vec![-1.0e3 - 0.3 * d * d]))
        }
        fn time_derivative(&mut self, t: f64, y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            self.td_calls += 1;
            let d = y[0] - t.cos();
            let s = t.sin();
            Some(Ok(vec![-1.0e3 * s - t.cos() - 0.3 * d * d * s]))
        }
    }
    struct BadTimeDeriv;
    impl StiffProblem for BadTimeDeriv {
        type Error = ();
        fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, ()> {
            Ok(vec![-y[0] + t])
        }
        fn jacobian(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![-1.0]))
        }
        fn time_derivative(&mut self, _t: f64, _y: &[f64]) -> Option<Result<Vec<f64>, ()>> {
            Some(Ok(vec![1.0, 2.0]))
        }
    }

    for (method, rtol, atol, tol_check) in [
        (StiffMethod::Seulex, 1e-8, 1e-11, 1e-6),
        (StiffMethod::Sibs, 1e-8, 1e-11, 1e-6),
        (StiffMethod::EulerImplicit, 1e-5, 1e-8, 5e-4),
        (StiffMethod::Rosenbrock34, 1e-7, 1e-10, 1e-5),
    ] {
        let mut prob = ForcedNonlinear { td_calls: 0 };
        let opts = StiffOptions::uniform(1, rtol, atol);
        let run = integrate(&mut prob, method, 0.0, &[1.0], 1.5, &opts).unwrap();
        assert!(
            prob.td_calls > 0,
            "{method:?} did not call supplied time_derivative"
        );
        let err = (run.last()[0] - 1.5_f64.cos()).abs();
        assert!(
            err < tol_check,
            "{method:?} error {err:e} exceeded {tol_check:e}"
        );
    }

    // Wrong-length `time_derivative` is refused cleanly.
    let opts = StiffOptions::uniform(1, 1e-5, 1e-8);
    assert!(integrate(
        &mut BadTimeDeriv,
        StiffMethod::Rosenbrock34,
        0.0,
        &[1.0],
        1.0,
        &opts
    )
    .is_err());
}

#[test]
fn clipped_final_step_preserves_unclipped_suggested_next_step_across_all_stiff_methods() {
    let all_methods = [
        StiffMethod::RadauIIA,
        StiffMethod::Bdf {
            max_order: 5,
            ndf: false,
        },
        StiffMethod::Bdf {
            max_order: 5,
            ndf: true,
        },
        StiffMethod::Rodas3,
        StiffMethod::Rodas4,
        StiffMethod::Rosenbrock12,
        StiffMethod::Rosenbrock23,
        StiffMethod::Rosenbrock34,
        StiffMethod::Seulex,
        StiffMethod::Sibs,
        StiffMethod::EulerImplicit,
    ];

    for method in all_methods {
        let mut opts = StiffOptions::uniform(2, 1e-5, 1e-8);
        opts.max_step = 0.75;
        // First run to t = 2.0 to discover an interior accepted step time `t_prev` and natural width.
        let probe = integrate(&mut Linear, method, 0.0, &[2.0, 0.0], 2.0, &opts).unwrap();
        assert!(
            probe.times.len() >= 3,
            "{method:?} took too few steps: {:?}",
            probe.times
        );
        let idx = probe.times.len() - 2;
        let t_prev = probe.times[idx];
        let natural_width = (probe.times[idx + 1] - t_prev).min(opts.max_step);
        assert!(
            natural_width > 1e-3,
            "{method:?} natural width too small: {natural_width}"
        );

        // Plant t_end at t_prev + 1e-5 * natural_width so the final step is clipped by 1e5x.
        let t_clipped = t_prev + 1.0e-5 * natural_width;
        let clipped_run =
            integrate(&mut Linear, method, 0.0, &[2.0, 0.0], t_clipped, &opts).unwrap();
        let actual_last_dt = clipped_run.times[clipped_run.times.len() - 1]
            - clipped_run.times[clipped_run.times.len() - 2];
        let suggested = clipped_run
            .suggested_next_step
            .expect("every stiff method must populate suggested_next_step");

        assert!(
            suggested.is_finite() && suggested > 0.0 && suggested <= opts.max_step,
            "{method:?} invalid suggested_next_step = {suggested}"
        );
        assert!(
            suggested > 1.0e3 * actual_last_dt,
            "{method:?} inferred suggested_next_step ({suggested:e}) from clipped final step ({actual_last_dt:e}); natural width was {natural_width:e}"
        );
    }
}
