//! Hilber-Hughes-Taylor alpha against its references: average-acceleration Newmark at
//! `alpha = 0`, the closed-form spectral radius `(1 - alpha)/(1 + alpha)` at `omega dt -> inf`,
//! second-order accuracy on an undamped oscillator, and the algorithmic damping ratio and
//! period elongation read from the eigenvalues of the single-DOF amplification matrix against
//! their leading-order expansions in `omega dt`. Definitions and scheme: Hilber, Hughes and
//! Taylor, "Improved numerical dissipation for time integration algorithms in structural
//! dynamics", Earthquake Eng. Struct. Dyn. 5 (1977) 283-292.

use numerics::integrators::{
    get_integrator, Hht, IntegratorError, IntegratorState, Newmark, TimeIntegrator,
};

/// One step of the undamped single-DOF oscillator `u'' + omega^2 u = 0`.
///
/// The residual `a_arg + omega^2 u_arg = 0` with `a_arg = alpha2 u + h_ddot` and
/// `u_arg = alpha0 u + h_u` is linear in the unknown, so it is solved in closed form from the
/// numbers the integrator hands any driver.
fn step(
    integ: &dyn TimeIntegrator,
    omega: f64,
    state: &IntegratorState,
    dt: f64,
) -> IntegratorState {
    let t_new = state.t + dt;
    let form = integ.prepare(state, dt, t_new).unwrap();
    let w2 = omega * omega;
    let a0 = form.weights.alpha0.re;
    let a2 = form.weights.alpha2.re;
    let u = -(form.h_ddot[0] + w2 * form.h_u[0]) / (a2 + w2 * a0);
    integ.advance(state, vec![u], dt, t_new).unwrap()
}

/// The consistent start `u0 = 1`, `v0 = 0`, `a0 = -omega^2`.
fn start(integ: &dyn TimeIntegrator, omega: f64) -> IntegratorState {
    integ
        .start(vec![1.0], 0.0, Some(vec![0.0]), Some(vec![-omega * omega]))
        .unwrap()
}

/// The 3x3 amplification matrix on `(u, dt v, dt^2 a)` at `omega dt = big_omega` (dt = 1).
fn amplification(integ: &dyn TimeIntegrator, big_omega: f64) -> [[f64; 3]; 3] {
    let mut amp = [[0.0; 3]; 3];
    for col in 0..3 {
        let mut basis = [0.0; 3];
        basis[col] = 1.0;
        let state = integ
            .start(
                vec![basis[0]],
                0.0,
                Some(vec![basis[1]]),
                Some(vec![basis[2]]),
            )
            .unwrap();
        let next = step(integ, big_omega, &state, 1.0);
        let col_out = [next.us[0][0], next.v.unwrap()[0], next.a.unwrap()[0]];
        for (row, &value) in col_out.iter().enumerate() {
            amp[row][col] = value;
        }
    }
    amp
}

/// The eigenvalues of a real 3x3 matrix as `(re, im)`: one real root by bisection on the
/// characteristic cubic, the other two from the deflated quadratic.
fn eigenvalues(mat: &[[f64; 3]; 3]) -> [(f64, f64); 3] {
    let tr = mat[0][0] + mat[1][1] + mat[2][2];
    let minors = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0] + mat[0][0] * mat[2][2]
        - mat[0][2] * mat[2][0]
        + mat[1][1] * mat[2][2]
        - mat[1][2] * mat[2][1];
    let det = mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
    // poly(x) = x^3 - tr x^2 + minors x - det; every root of a stable scheme lies in [-2, 2].
    let poly = |x: f64| ((x - tr) * x + minors) * x - det;
    let (mut lo, mut hi) = (-2.0, 2.0);
    assert!(poly(lo) < 0.0 && poly(hi) > 0.0);
    for _ in 0..200 {
        let mid = f64::midpoint(lo, hi);
        if poly(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = f64::midpoint(lo, hi);
    // x^3 - tr x^2 + minors x - det = (x - root)(x^2 + lin x + con), matching the x^2 and x^1 terms.
    let lin = root - tr;
    let con = minors + root * lin;
    let disc = lin * lin - 4.0 * con;
    let pair = if disc < 0.0 {
        let im = (-disc).sqrt() / 2.0;
        [(-lin / 2.0, im), (-lin / 2.0, -im)]
    } else {
        [
            (f64::midpoint(-lin, disc.sqrt()), 0.0),
            ((-lin - disc.sqrt()) / 2.0, 0.0),
        ]
    };
    [(root, 0.0), pair[0], pair[1]]
}

fn spectral_radius(integ: &dyn TimeIntegrator, big_omega: f64) -> f64 {
    eigenvalues(&amplification(integ, big_omega))
        .iter()
        .map(|&(re, im)| re.hypot(im))
        .fold(0.0, f64::max)
}

/// Algorithmic damping ratio and period elongation `(T_bar - T)/T` from the principal
/// (complex) eigenvalue pair `exp(Omega_bar (-xi_bar +- i))`, the HHT 1977 definitions:
/// `Omega_bar = arg(lambda)`, `xi_bar = -ln|lambda| / Omega_bar`.
fn damping_and_elongation(integ: &dyn TimeIntegrator, big_omega: f64) -> (f64, f64) {
    let (re, im) = eigenvalues(&amplification(integ, big_omega))
        .into_iter()
        .find(|&(_, im)| im > 0.0)
        .expect("a complex principal pair");
    let omega_bar = im.atan2(re);
    let xi = -re.hypot(im).ln() / omega_bar;
    (xi, big_omega / omega_bar - 1.0)
}

#[test]
fn hht_at_alpha_zero_is_average_acceleration_newmark_bit_for_bit() {
    let hht = Hht::new(0.0).unwrap();
    let newmark = Newmark::default();
    let (omega, dt) = (2.0, 0.05);
    let (mut a, mut b) = (start(&hht, omega), start(&newmark, omega));
    for _ in 0..200 {
        a = step(&hht, omega, &a, dt);
        b = step(&newmark, omega, &b, dt);
        assert_eq!(a, b);
    }
}

#[test]
fn the_spectral_radius_at_infinite_omega_dt_is_the_closed_form() {
    for (alpha, tol) in [
        (0.0, 1e-9),
        (0.05, 1e-9),
        (0.1, 1e-9),
        (0.2, 1e-9),
        // At alpha = 1/3 the principal pair coalesces into a double root at infinity, so the
        // finite-Omega radius approaches the limit like sqrt(1/Omega) rather than 1/Omega.
        (1.0 / 3.0, 2e-4),
    ] {
        let hht = Hht::new(alpha).unwrap();
        let rho = spectral_radius(&hht, 1e6);
        let closed = (1.0 - alpha) / (1.0 + alpha);
        println!("alpha {alpha}: rho(1e6) = {rho:.12}, (1-alpha)/(1+alpha) = {closed:.12}");
        assert!(
            (rho - closed).abs() < tol,
            "alpha {alpha}: {rho} vs {closed}"
        );
    }
}

#[test]
fn hht_is_second_order_on_an_undamped_oscillator() {
    let omega = 2.0;
    let t_end = 1.0;
    let error = |n: u32| {
        let hht = Hht::new(0.2).unwrap();
        let dt = t_end / f64::from(n);
        let mut s = start(&hht, omega);
        for _ in 0..n {
            s = step(&hht, omega, &s, dt);
        }
        (s.us[0][0] - (omega * t_end).cos()).abs()
    };
    let order = (error(80) / error(160)).log2();
    println!("observed order {order:.4}");
    assert!((order - 2.0).abs() < 0.05, "observed order {order}");
}

#[test]
fn damping_and_period_elongation_match_their_closed_forms_and_expansions() {
    // alpha = 0 is the trapezoidal rule: no damping and Omega_bar = 2 atan(Omega/2) exactly.
    for big_omega in [0.1, 1.0] {
        let (xi, elong) = damping_and_elongation(&Hht::new(0.0).unwrap(), big_omega);
        let exact = big_omega / (2.0 * (big_omega / 2.0).atan()) - 1.0;
        println!("alpha 0, Omega {big_omega}: xi {xi:.3e}, elongation {elong:.6e} vs {exact:.6e}");
        assert!(xi.abs() < 1e-12);
        assert!((elong - exact).abs() < 1e-12);
    }
    // For alpha > 0 the leading terms of the principal root's expansion in Omega:
    //   xi_bar             = alpha (1 - alpha)^2 Omega^3 / 8
    //   (T_bar - T) / T    = (1/12 + alpha/4 - 3 alpha^2 / 8) Omega^2
    // (damping is third order in Omega: HHT keeps second-order accuracy, unlike Newmark with
    // gamma > 1/2, whose damping is first order). At Omega = 1 the expansion no longer holds;
    // there the eigenvalues are the reference and damping must grow with alpha.
    let mut previous = (0.0, 0.0);
    for alpha in [0.05, 0.1, 0.2, 1.0 / 3.0] {
        let hht = Hht::new(alpha).unwrap();
        let (xi_small, el_small) = damping_and_elongation(&hht, 0.1);
        let (xi_one, el_one) = damping_and_elongation(&hht, 1.0);
        let xi_lead = alpha * (1.0 - alpha).powi(2) * 0.1_f64.powi(3) / 8.0;
        let el_lead = (1.0 / 12.0 + alpha / 4.0 - 3.0 * alpha * alpha / 8.0) * 0.01;
        println!(
            "alpha {alpha:.4}: Omega 0.1 xi {xi_small:.6e} (lead {xi_lead:.6e}), elongation \
             {el_small:.6e} (lead {el_lead:.6e}); Omega 1 xi {xi_one:.6e}, elongation {el_one:.6e}"
        );
        assert!(
            (xi_small / xi_lead - 1.0).abs() < 0.02,
            "{xi_small} vs {xi_lead}"
        );
        assert!(
            (el_small / el_lead - 1.0).abs() < 0.02,
            "{el_small} vs {el_lead}"
        );
        assert!(xi_one > previous.0 && el_one > previous.1);
        previous = (xi_one, el_one);
    }
}

/// The amplitude an oscillator keeps after 20 steps of `omega dt = 100`.
fn high_frequency_amplitude(integ: &dyn TimeIntegrator) -> f64 {
    let mut s = start(integ, 1.0);
    for _ in 0..20 {
        s = step(integ, 1.0, &s, 100.0);
    }
    let v = s.v.as_ref().unwrap()[0];
    s.us[0][0].hypot(v)
}

#[test]
fn hht_damps_the_high_frequencies_more_as_alpha_grows_and_is_average_acceleration_at_zero() {
    let newmark = high_frequency_amplitude(&Newmark::default());
    let amplitudes: Vec<f64> = [0.0, 0.1, 0.2, 1.0 / 3.0]
        .iter()
        .map(|&alpha| high_frequency_amplitude(&Hht::new(alpha).unwrap()))
        .collect();
    assert!(
        (amplitudes[0] - newmark).abs() < 1e-10,
        "{amplitudes:?} vs {newmark}"
    );
    for pair in amplitudes.windows(2) {
        assert!(pair[1] < pair[0], "{amplitudes:?} must fall as alpha grows");
    }
}

#[test]
fn an_alpha_outside_zero_to_one_third_is_refused_by_name() {
    for bad in [-0.1, 0.5, f64::NAN] {
        let err = Hht::new(bad).unwrap_err();
        assert!(matches!(err, IntegratorError::HhtAlphaOutOfRange { .. }));
        assert!(err.to_string().contains("alpha in [0, 1/3]"), "{err}");
    }
    assert!(Hht::new(1.0 / 3.0).is_ok());
}

#[test]
fn hht_resolves_by_name_and_samples_the_residual_at_t_new_minus_alpha_dt() {
    let hht = get_integrator("hht").unwrap();
    assert_eq!(hht.name(), "hht");
    assert_eq!(hht.order(), 2);
    let s = start(hht.as_ref(), 1.0);
    let form = hht.prepare(&s, 0.1, 0.1).unwrap();
    assert!((form.t_eval - (0.1 - 0.1 * 0.1)).abs() < 1e-15);
}
