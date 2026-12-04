//! Analytic references for the dense and sparse spectral kernels.

use numerics::sparse::{Coo, Csr};
use numerics::spectral::{complex_resolvent, complex_svd, real_spectrum, sparse_modes, symmetric};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} != {b}");
}

#[test]
fn complex_singular_values_of_a_unitary_times_diagonal() {
    // A = U diag(3, 1) with U = [[1, i], [i, 1]] / sqrt(2) unitary: singular values 3, 1.
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let a = [[3.0 * r, 0.0], [0.0, r], [0.0, 3.0 * r], [r, 0.0]];
    let s = complex_svd::singular_values(&a, 2, 2).unwrap();
    close(s[0], 3.0, 1e-14);
    close(s[1], 1.0, 1e-14);
    // A column vector's one singular value is its Euclidean norm.
    let s = complex_svd::singular_values(&[[3.0, 4.0], [0.0, 12.0]], 2, 1).unwrap();
    close(s[0], 13.0, 1e-15);
    assert!(complex_svd::singular_values(&[[1.0, 0.0]], 2, 2).is_err());
    assert!(complex_svd::singular_values(&[[f64::NAN, 0.0]], 1, 1).is_err());
}

#[test]
fn the_resolvent_matches_the_direct_inverse() {
    // A = [[0, 1], [-2, -3]], B = [0, 1]^T, C = [1, 0], D = 0: H(s) = 1 / (s^2 + 3 s + 2).
    let (a, b, c, d) = ([0.0, 1.0, -2.0, -3.0], [0.0, 1.0], [1.0, 0.0], [0.0]);
    for omega in [0.0, 0.5, 2.0, -7.0] {
        let h = complex_resolvent::projected(&a, &b, &c, &d, (2, 1, 1), omega).unwrap();
        let (re, im) = (2.0 - omega * omega, 3.0 * omega);
        let den = re * re + im * im;
        close(h[0][0], re / den, 1e-14);
        close(h[0][1], -im / den, 1e-14);
    }
    // A singular pencil (pole at s = 0) is refused at omega = 0.
    assert!(complex_resolvent::projected(&[0.0], &[1.0], &[1.0], &[0.0], (1, 1, 1), 0.0).is_err());
}

#[test]
fn the_real_spectrum_of_known_matrices() {
    let mut roots = real_spectrum::eigenvalues(&[0.0, 1.0, -2.0, -3.0], 2).unwrap();
    roots.sort_by(|x, y| x[0].total_cmp(&y[0]));
    close(roots[0][0], -2.0, 1e-14);
    close(roots[1][0], -1.0, 1e-14);
    // A rotation by theta has eigenvalues exp(+-i theta) and radius 1.
    let (s, c) = 0.7_f64.sin_cos();
    close(
        real_spectrum::spectral_radius(&[c, -s, s, c], 2).unwrap(),
        1.0,
        1e-15,
    );
    // (s + 1)(s^2 + 2 s + 5).
    let p = real_spectrum::monic_polynomial(&[[-1.0, 0.0], [-1.0, 2.0], [-1.0, -2.0]]).unwrap();
    assert_eq!(p, [1.0, 3.0, 7.0, 5.0]);
}

#[test]
fn the_symmetric_eigen_and_pseudoinverse_of_a_known_matrix() {
    let (values, _) = symmetric::symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2).unwrap();
    close(values[0], 1.0, 1e-15);
    close(values[1], 3.0, 1e-15);
    // diag(2, 0) has pseudoinverse diag(1/2, 0).
    assert_eq!(
        symmetric::pseudoinverse(&[2.0, 0.0, 0.0, 0.0], 2, 1e-12).unwrap(),
        [0.5, 0.0, 0.0, 0.0]
    );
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
    let modes = sparse_modes::nearest(&k, &m, 3, 0.0).unwrap().unwrap();
    for (j, value) in modes.values.iter().enumerate() {
        let exact = 4.0
            * (((j + 1) as f64) * std::f64::consts::PI / (2.0 * (n + 1) as f64))
                .sin()
                .powi(2);
        close(*value, exact, 1e-10);
    }
}
