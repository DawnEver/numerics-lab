use faer::c64;
use numerics::dense::pencil::{generalized_modes, PencilMode};

fn complex([re, im]: [f64; 2]) -> c64 {
    c64::new(re, im)
}

/// Both residuals of one mode, relative to `|beta| |A| + |alpha| |E|` (max-entry norms).
fn check_residuals(mode: &PencilMode, a: &[f64], e: &[f64]) {
    let n = mode.right.len();
    let alpha = complex(mode.alpha);
    let beta = complex(mode.beta);
    let largest = |m: &[f64]| m.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let scale = beta.norm() * largest(a) + alpha.norm() * largest(e);
    for i in 0..n {
        let mut left = c64::new(0.0, 0.0);
        let mut right = left;
        for j in 0..n {
            let row = i * n + j;
            let column = j * n + i;
            right += (beta * a[row] - alpha * e[row]) * complex(mode.right[j]);
            left += complex(mode.left[j]).conj() * (beta * a[column] - alpha * e[column]);
        }
        assert!(left.norm() <= 1e-12 * scale, "left mode residual: {left:?}");
        assert!(
            right.norm() <= 1e-12 * scale,
            "right mode residual: {right:?}"
        );
    }
}

/// `|uᴴ v|` of two unit vectors: 1 when parallel, 0 when orthogonal.
fn overlap(u: &[[f64; 2]], v: &[[f64; 2]]) -> f64 {
    u.iter()
        .zip(v)
        .map(|(&u, &v)| complex(u).conj() * complex(v))
        .sum::<c64>()
        .norm()
}

#[test]
fn a_regular_pencil_with_singular_mass_keeps_the_infinite_mode() {
    let a = [2.0, 3.0, 0.0, 1.0];
    let e = [1.0, 0.0, 0.0, 0.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    assert_eq!(modes.len(), 2);
    let finite = modes
        .iter()
        .find(|mode| complex(mode.beta) != c64::new(0.0, 0.0))
        .unwrap();
    assert!((complex(finite.alpha) / complex(finite.beta) - c64::new(2.0, 0.0)).norm() < 1e-12);
    assert_eq!(
        modes
            .iter()
            .filter(|mode| complex(mode.beta) == c64::new(0.0, 0.0))
            .count(),
        1
    );
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn a_nonsymmetric_ordinary_matrix_keeps_both_complex_left_and_right_modes() {
    let a = [0.0, -2.0, 8.0, 0.0];
    let e = [1.0, 0.0, 0.0, 1.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    let mut imaginary: Vec<_> = modes
        .iter()
        .map(|mode| {
            let eigenvalue = complex(mode.alpha) / complex(mode.beta);
            assert!(eigenvalue.re.abs() < 1e-12);
            eigenvalue.im
        })
        .collect();
    imaginary.sort_by(f64::total_cmp);
    assert_eq!(imaginary.len(), 2);
    assert!((imaginary[0] + 4.0).abs() < 1e-12);
    assert!((imaginary[1] - 4.0).abs() < 1e-12);
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn malformed_inputs_and_indeterminate_modes_are_refused() {
    assert!(generalized_modes(&[1.0], &[], 1).is_err());
    assert!(generalized_modes(&[f64::NAN], &[1.0], 1).is_err());
    assert!(generalized_modes(&[0.0], &[0.0], 1).is_err());
}

#[test]
fn small_pencils_from_1x1_through_8x8_solve_without_scratch_underflow() {
    // The QZ workspace must cover every dimension down to 1x1 (faer 0.24.4 under-sized its own eigenvector pass).
    let scalar = generalized_modes(&[6.0], &[2.0], 1).unwrap();
    assert_eq!(scalar.len(), 1);
    let lam = complex(scalar[0].alpha) / complex(scalar[0].beta);
    assert!((lam.re - 3.0).abs() < 1e-12 && lam.im.abs() < 1e-12);

    // 1x1 infinite mode (singular E with nonzero A) must also work without panicking.
    let inf = generalized_modes(&[5.0], &[0.0], 1).unwrap();
    assert_eq!(inf.len(), 1);
    assert!(complex(inf[0].beta).norm() < 1e-12);
    assert!(complex(inf[0].alpha).norm() > 0.0);

    // Non-trivial real pencils with distinct eigenvalues 2..=n+1 across n = 1..=8.
    for n in 1..=8 {
        let mut a = vec![0.0; n * n];
        let mut e = vec![0.0; n * n];
        for i in 0..n {
            let idx = f64::from(u32::try_from(i).unwrap());
            let mass = idx + 1.0;
            let eig = idx + 2.0;
            a[i * n + i] = eig * mass;
            e[i * n + i] = mass;
            if i + 1 < n {
                a[i * n + (i + 1)] = 0.25;
            }
        }
        let modes = generalized_modes(&a, &e, n).unwrap();
        assert_eq!(modes.len(), n);
        let mut eigs: Vec<f64> = modes
            .iter()
            .map(|mode| {
                let lam = complex(mode.alpha) / complex(mode.beta);
                assert!(lam.im.abs() < 1e-10, "n={n}: unexpected imag {lam}");
                lam.re
            })
            .collect();
        eigs.sort_by(f64::total_cmp);
        for (i, &got) in eigs.iter().enumerate() {
            let want = f64::from(u32::try_from(i).unwrap()) + 2.0;
            assert!((got - want).abs() < 1e-10, "n={n}: got {got}, want {want}");
        }
    }
}

#[test]
fn a_one_by_one_zero_pencil_is_refused_as_indeterminate() {
    let why = generalized_modes(&[0.0], &[0.0], 1).unwrap_err();
    assert!(why.contains("indeterminate"), "{why}");
}

#[test]
fn an_rc_descriptor_pencil_keeps_its_finite_pole_and_two_infinite_modes() {
    // Source node, output node, source branch current: E is singular in two algebraic rows, det(sE - A) = sC + G.
    let (g, c) = (1.0e-3, 1.0e-6);
    let a = [-g, g, -1.0, g, -g, 0.0, 1.0, 0.0, 0.0];
    let e = [0.0, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, 0.0];
    let modes = generalized_modes(&a, &e, 3).unwrap();
    let zero = c64::new(0.0, 0.0);
    let (infinite, finite): (Vec<_>, Vec<_>) =
        modes.iter().partition(|mode| complex(mode.beta) == zero);
    assert_eq!((finite.len(), infinite.len()), (1, 2));
    let pole = complex(finite[0].alpha) / complex(finite[0].beta);
    assert!(
        (pole - c64::new(-g / c, 0.0)).norm() <= 1e-12 * g / c,
        "pole {pole}"
    );
    for mode in &infinite {
        assert!(
            complex(mode.alpha) != zero,
            "an infinite mode keeps a nonzero alpha"
        );
    }
    // The algebraic eigenspace is two-dimensional (ker E): both infinite modes carry independent vectors.
    assert!(overlap(&infinite[0].right, &infinite[1].right) < 1.0 - 1e-6);
    assert!(overlap(&infinite[0].left, &infinite[1].left) < 1.0 - 1e-6);
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn a_repeated_semisimple_eigenvalue_keeps_independent_finite_vectors() {
    // A = 2I, E = I: the shifted diagonal vanishes exactly, which a division without a floor turns into NaN.
    let a = [2.0, 0.0, 0.0, 2.0];
    let e = [1.0, 0.0, 0.0, 1.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    for mode in &modes {
        let eigenvalue = complex(mode.alpha) / complex(mode.beta);
        assert!((eigenvalue - c64::new(2.0, 0.0)).norm() < 1e-14);
        check_residuals(mode, &a, &e);
    }
    assert!(overlap(&modes[0].right, &modes[1].right) < 1e-12);
}

#[test]
fn a_singular_pencil_is_refused_by_name() {
    // det(sE - A) = det((s - 1) E) = 0 for every s: no eigenvalue is determined.
    let a = [1.0, 2.0, 2.0, 4.0];
    let why = generalized_modes(&a, &a, 2).unwrap_err();
    assert!(why.contains("singular"), "{why}");
    // A shared null vector in a larger pencil: x = e3 solves (sE - A) x = 0 for every s.
    let a = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0];
    let e = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let why = generalized_modes(&a, &e, 3).unwrap_err();
    assert!(why.contains("singular"), "{why}");
}
