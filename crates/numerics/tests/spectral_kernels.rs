//! Analytic references for the dense and sparse spectral kernels.
#![cfg(feature = "threaded")]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // small systems indexed by hand

use faer::c64;
use numerics::dense::{
    authored_real_polynomial, complex_singular_values, eigenvalues, monic_polynomial,
    spectral_radius,
};
use numerics::lti::transfer_matrix;
use numerics::modes::{nearest, ModesOptions};
use numerics::sparse::{Coo, Csr};

fn complex(entries: &[[f64; 2]]) -> Vec<c64> {
    entries.iter().map(|&[re, im]| c64::new(re, im)).collect()
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} != {b}");
}

#[test]
fn complex_singular_values_of_a_unitary_times_diagonal() {
    // A = U diag(3, 1) with U = [[1, i], [i, 1]] / sqrt(2) unitary: singular values 3, 1.
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let a = [[3.0 * r, 0.0], [0.0, r], [0.0, 3.0 * r], [r, 0.0]];
    let s = complex_singular_values(&a, 2, 2).unwrap();
    close(s[0], 3.0, 1e-14);
    close(s[1], 1.0, 1e-14);
    // A column vector's one singular value is its Euclidean norm.
    let s = complex_singular_values(&[[3.0, 4.0], [0.0, 12.0]], 2, 1).unwrap();
    close(s[0], 13.0, 1e-15);
    assert!(complex_singular_values(&[[1.0, 0.0]], 2, 2).is_err());
    assert!(complex_singular_values(&[[f64::NAN, 0.0]], 1, 1).is_err());
}

#[test]
fn the_resolvent_matches_the_direct_inverse() {
    // A = [[0, 1], [-2, -3]], B = [0, 1]^T, C = [1, 0], D = 0: H(s) = 1 / (s^2 + 3 s + 2).
    let (a, b, c, d) = ([0.0, 1.0, -2.0, -3.0], [0.0, 1.0], [1.0, 0.0], [0.0]);
    for omega in [0.0, 0.5, 2.0, -7.0] {
        let h = transfer_matrix(&a, &b, &c, &d, (2, 1, 1), c64::new(0.0, omega)).unwrap();
        let (re, im) = (2.0 - omega * omega, 3.0 * omega);
        let den = re * re + im * im;
        close(h[0].re, re / den, 1e-14);
        close(h[0].im, -im / den, 1e-14);
    }
    // A singular pencil (pole at s = 0) is refused at omega = 0.
    assert!(transfer_matrix(
        &[0.0],
        &[1.0],
        &[1.0],
        &[0.0],
        (1, 1, 1),
        c64::new(0.0, 0.0)
    )
    .is_err());
}

#[test]
fn the_real_spectrum_of_known_matrices() {
    let mut roots = eigenvalues(&[0.0, 1.0, -2.0, -3.0], 2).unwrap();
    roots.sort_by(|x, y| x.re.total_cmp(&y.re));
    close(roots[0].re, -2.0, 1e-14);
    close(roots[1].re, -1.0, 1e-14);
    // A rotation by theta has eigenvalues exp(+-i theta) and radius 1.
    let (s, c) = 0.7_f64.sin_cos();
    close(spectral_radius(&[c, -s, s, c], 2).unwrap(), 1.0, 1e-15);
    // (s + 1)(s^2 + 2 s + 5).
    let p = monic_polynomial(&complex(&[[-1.0, 0.0], [-1.0, 2.0], [-1.0, -2.0]])).unwrap();
    assert_eq!(p, [1.0, 3.0, 7.0, 5.0]);
}

fn laplacian(n: usize) -> Csr {
    let mut coo = Coo::with_capacity(n, n, 3 * n);
    for i in 0..n as u32 {
        coo.push(i, i, 2.0).unwrap();
        if i + 1 < n as u32 {
            coo.push(i, i + 1, -1.0).unwrap();
            coo.push(i + 1, i, -1.0).unwrap();
        }
    }
    coo.to_csr().unwrap()
}

#[test]
fn the_lowest_modes_of_a_dirichlet_laplacian_with_unit_mass() {
    let n = 400;
    let (k, m) = (laplacian(n), {
        let ids: Vec<u32> = (0..n as u32).collect();
        Coo::from_triplets(n, n, ids.clone(), ids, vec![1.0; n])
            .unwrap()
            .to_csr()
            .unwrap()
    });
    let modes = nearest(&k, &m, 3, 0.0, &ModesOptions::default()).unwrap();
    for (j, value) in modes.values.iter().enumerate() {
        let exact = 4.0
            * (((j + 1) as f64) * std::f64::consts::PI / (2.0 * (n + 1) as f64))
                .sin()
                .powi(2);
        close(*value, exact, 1e-10);
    }
}

#[test]
fn authored_realness_uses_polynomial_coefficients_not_root_distance() {
    let good = [[-2.0, 3.0], [-2.0, -3.0], [1.0, 0.0]];
    // (s^2 + 4 s + 13)(s - 1), regardless of order of the supplied roots.
    assert_eq!(
        authored_real_polynomial(&complex(&good), 0.0).unwrap(),
        [1.0, 3.0, 9.0, -13.0]
    );
    let near = [[-1.0, 1.0], [-1.0, -(1.0 + 4e-13)]];
    assert!(authored_real_polynomial(&complex(&near), 1e-12).is_ok());
    assert!(authored_real_polynomial(&complex(&near), 1e-13).is_err());
}

#[test]
fn conjugate_modes_are_invariant_under_state_unit_scaling() {
    let scale = 2.0_f64.powi(40);
    let mut roots = eigenvalues(&[-2.0, -3.0 * scale, 3.0 / scale, -2.0], 2).unwrap();
    roots.sort_by(|a, b| a.im.total_cmp(&b.im));
    for (actual, expected) in roots.iter().zip([[-2.0, -3.0], [-2.0, 3.0]]) {
        for (&x, y) in [actual.re, actual.im].iter().zip(expected) {
            assert!((x - y).abs() <= 8.0 * f64::EPSILON, "{roots:?}");
        }
    }
}
