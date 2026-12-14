use numerics::dense::{expm, logm, LogmError};
use numerics::lti::zoh_flow;

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol),
        "{a:?} vs {b:?}"
    );
}

#[test]
fn closed_forms_diagonal_identity_and_rotation() {
    let e = 1f64.exp();
    close(
        &logm(&[e, 0.0, 0.0, e * e], 2).unwrap(),
        &[1.0, 0.0, 0.0, 2.0],
        1e-14,
    );
    close(&logm(&[1.0, 0.0, 0.0, 1.0], 2).unwrap(), &[0.0; 4], 0.0);
    // A rotation by 1 rad is expm of the generator [[0, -1], [1, 0]].
    let (c, s) = (1f64.cos(), 1f64.sin());
    close(
        &logm(&[c, -s, s, c], 2).unwrap(),
        &[0.0, -1.0, 1.0, 0.0],
        1e-14,
    );
    close(&logm(&[3.0], 1).unwrap(), &[3f64.ln()], 1e-15);
}

#[test]
fn logm_inverts_expm_on_a_small_spectrum() {
    // Nonsymmetric 3x3 with a complex pair -0.5 +- i and a real -1 (|Im| < pi: the principal branch).
    let a = [-0.5, 1.0, 0.0, -1.0, -0.5, 0.2, 0.0, 0.3, -1.0];
    close(&logm(&expm(&a, 3).unwrap(), 3).unwrap(), &a, 1e-13);
    // A non-normal 2x2 far from the identity (several square roots taken).
    let b = [-1.0, 20.0, 0.0, -3.0];
    close(&logm(&expm(&b, 2).unwrap(), 2).unwrap(), &b, 1e-11);
}

#[test]
fn the_zoh_lift_recovers_the_continuous_flow() {
    // [[Phi, Gamma], [0, I]] = expm([[A, B], [0, 0]] T): logm of the lifted pair over T is [[A, B], [0, 0]].
    let (a, b, t) = ([0.0, 1.0, -2.0, -3.0], [0.0, 1.0], 0.1);
    let (phi, gamma) = zoh_flow(&a, &b, 2, 1, t).unwrap();
    let lifted = [
        phi[0], phi[1], gamma[0], phi[2], phi[3], gamma[1], 0.0, 0.0, 1.0,
    ];
    let flow: Vec<f64> = logm(&lifted, 3).unwrap().iter().map(|v| v / t).collect();
    close(
        &flow,
        &[0.0, 1.0, 0.0, -2.0, -3.0, 1.0, 0.0, 0.0, 0.0],
        1e-12,
    );
}

#[test]
fn no_real_logarithm_and_malformed_input_are_refused_by_name() {
    assert_eq!(
        logm(&[-1.0, 0.0, 0.0, 2.0], 2),
        Err(LogmError::NoRealLogarithm { eigenvalue: -1.0 })
    );
    assert!(matches!(
        logm(&[0.0, 0.0, 0.0, 1.0], 2),
        Err(LogmError::NoRealLogarithm { .. })
    ));
    assert_eq!(
        logm(&[1.0, 2.0, 3.0], 2),
        Err(LogmError::Shape { len: 3, n: 2 })
    );
    assert_eq!(
        logm(&[f64::INFINITY], 1),
        Err(LogmError::NonFinite { index: 0 })
    );
}
