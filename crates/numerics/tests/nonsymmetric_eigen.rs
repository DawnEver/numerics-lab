use faer::c64;
use numerics::dense::{eigenvalues, polynomial_roots, EigenError};

/// Sorted by real then imaginary part, compared entry by entry within `tol`.
fn assert_spectrum(mut got: Vec<c64>, expected: &[(f64, f64)], tol: f64) {
    got.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    let mut want: Vec<c64> = expected.iter().map(|&(re, im)| c64::new(re, im)).collect();
    want.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).norm() <= tol, "got {got:?}, want {want:?}");
    }
}

#[test]
fn a_two_by_two_with_real_eigenvalues() {
    // [[0, 1], [-2, -3]]: s^2 + 3 s + 2 = (s + 1)(s + 2).
    assert_spectrum(
        eigenvalues(&[0.0, 1.0, -2.0, -3.0], 2).unwrap(),
        &[(-1.0, 0.0), (-2.0, 0.0)],
        1e-14,
    );
}

#[test]
fn a_two_by_two_rotation_has_the_conjugate_pair() {
    // [[a, -b], [b, a]] has a +- i b.
    assert_spectrum(
        eigenvalues(&[0.5, -2.0, 2.0, 0.5], 2).unwrap(),
        &[(0.5, 2.0), (0.5, -2.0)],
        1e-14,
    );
}

#[test]
fn a_three_by_three_circulant_has_the_cube_roots_of_unity_shifted() {
    // 2 I + P (P the cyclic shift): 2 + w, w^3 = 1.
    let a = [2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 2.0];
    let h = 3f64.sqrt() / 2.0;
    assert_spectrum(
        eigenvalues(&a, 3).unwrap(),
        &[(3.0, 0.0), (1.5, h), (1.5, -h)],
        1e-13,
    );
}

#[test]
fn a_triangular_matrix_has_its_diagonal() {
    let a = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0];
    assert_spectrum(
        eigenvalues(&a, 3).unwrap(),
        &[(1.0, 0.0), (4.0, 0.0), (6.0, 0.0)],
        1e-13,
    );
}

#[test]
fn a_one_by_one_and_an_empty_matrix() {
    assert_spectrum(eigenvalues(&[-7.0], 1).unwrap(), &[(-7.0, 0.0)], 0.0);
    assert_eq!(eigenvalues(&[], 0).unwrap(), [] as [faer::c64; 0]);
}

#[test]
fn companion_roots_of_a_cubic_with_known_roots() {
    // 2 (s - 1)(s - 2)(s - 3) = 2 s^3 - 12 s^2 + 22 s - 12.
    assert_spectrum(
        polynomial_roots(&[2.0, -12.0, 22.0, -12.0]).unwrap(),
        &[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
        1e-12,
    );
}

#[test]
fn companion_roots_of_the_fourth_roots_of_unity() {
    let roots = polynomial_roots(&[1.0, 0.0, 0.0, 0.0, -1.0]).unwrap();
    assert_spectrum(
        roots,
        &[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)],
        1e-14,
    );
}

#[test]
fn companion_roots_keep_a_root_at_the_origin_and_a_constant_has_none() {
    // s (s + 4) = s^2 + 4 s.
    assert_spectrum(
        polynomial_roots(&[1.0, 4.0, 0.0]).unwrap(),
        &[(0.0, 0.0), (-4.0, 0.0)],
        1e-14,
    );
    assert_spectrum(polynomial_roots(&[3.0, 6.0]).unwrap(), &[(-2.0, 0.0)], 0.0);
    assert_eq!(polynomial_roots(&[5.0]).unwrap(), [] as [faer::c64; 0]);
}

#[test]
fn malformed_input_is_refused_by_name() {
    assert_eq!(
        eigenvalues(&[1.0, 2.0, 3.0], 2),
        Err(EigenError::Shape { len: 3, n: 2 })
    );
    assert_eq!(
        eigenvalues(&[1.0, f64::NAN, 0.0, 1.0], 2),
        Err(EigenError::NonFinite { index: 1 })
    );
    assert_eq!(polynomial_roots(&[]), Err(EigenError::Empty));
    assert_eq!(
        polynomial_roots(&[0.0, 1.0, 2.0]),
        Err(EigenError::LeadingZero)
    );
}

#[test]
fn roots_under_coefficients_of_unlike_size_keep_their_digits() {
    // The loop modes of a current-controlled drive; the roots by mpmath at 50 digits.
    let coefficients = [
        1.5e-09,
        9.325e-06,
        0.016_071_996_000_000_005,
        3.821_146_400_000_001,
        276.150_000_000_000_03,
        4500.0,
    ];
    let expected = [
        (-22.817_270_949_099_186, 0.0),
        (-101.387_909_011_033_37, 0.0),
        (-142.371_820_457_185_5, 0.0),
        (-2_975.044_833_124_674_4, -507.561_299_237_192_26),
        (-2_975.044_833_124_674_4, 507.561_299_237_192_26),
    ];
    let mut roots = polynomial_roots(&coefficients).unwrap();
    roots.sort_by(|a, b| {
        a.re.abs()
            .total_cmp(&b.re.abs())
            .then(a.im.total_cmp(&b.im))
    });
    for (root, (re, im)) in roots.iter().zip(expected) {
        let off = (root.re - re).hypot(root.im - im) / re.hypot(im);
        assert!(off < 1e-13, "{root:?} is off {re} + {im}i by {off:e}");
    }
}
