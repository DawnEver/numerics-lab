use faer::c64;
use numerics::dense::pencil::{generalized_eigenvalues, generalized_modes, PencilMode};

fn complex([re, im]: [f64; 2]) -> c64 {
    c64::new(re, im)
}

fn check_residuals(mode: &PencilMode, a: [f64; 4], e: [f64; 4]) {
    let alpha = complex(mode.alpha);
    let beta = complex(mode.beta);
    for i in 0..2 {
        let mut left = c64::new(0.0, 0.0);
        let mut right = left;
        for j in 0..2 {
            let row = i * 2 + j;
            let column = j * 2 + i;
            right += (beta * a[row] - alpha * e[row]) * complex(mode.right[j]);
            left += complex(mode.left[j]).conj() * (beta * a[column] - alpha * e[column]);
        }
        assert!(
            left.re.hypot(left.im) < 1e-10,
            "left mode residual: {left:?}"
        );
        assert!(
            right.re.hypot(right.im) < 1e-10,
            "right mode residual: {right:?}"
        );
    }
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
        check_residuals(mode, a, e);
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
        check_residuals(mode, a, e);
    }
}

#[test]
fn malformed_inputs_and_indeterminate_modes_are_refused() {
    assert!(generalized_modes(&[1.0], &[], 1).is_err());
    assert!(generalized_modes(&[f64::NAN], &[1.0], 1).is_err());
    assert!(generalized_modes(&[0.0], &[0.0], 1).is_err());
}

/// Two identical decoupled oscillators (an isotropic rotor's whirl pair): every eigenvalue is exactly double, which
/// faer's triangular back-solve turns into nonfinite vectors; each double pair gets independent null vectors.
#[test]
fn an_exactly_repeated_eigenvalue_gets_independent_finite_vectors() {
    let n = 4;
    let (k, m) = (4.0e4, 4.0);
    let mut a = vec![0.0; n * n];
    let mut e = vec![0.0; n * n];
    for i in 0..2 {
        a[i * n + 2 + i] = 1.0;
        a[(2 + i) * n + i] = -k;
        e[i * n + i] = 1.0;
        e[(2 + i) * n + 2 + i] = m;
    }
    let modes = generalized_modes(&a, &e, n).unwrap();
    assert_eq!(modes.len(), 4);
    let exact = (k / m).sqrt();
    for mode in &modes {
        let (alpha, beta) = (complex(mode.alpha), complex(mode.beta));
        let s = alpha / beta;
        assert!(
            s.re.abs() <= 1e-9 * exact && (s.im.abs() - exact).abs() <= 1e-12 * exact,
            "{s:?}"
        );
        for i in 0..n {
            let (mut right, mut left) = (c64::new(0.0, 0.0), c64::new(0.0, 0.0));
            for j in 0..n {
                right += (beta * a[i * n + j] - alpha * e[i * n + j]) * complex(mode.right[j]);
                left += complex(mode.left[j]).conj() * (beta * a[j * n + i] - alpha * e[j * n + i]);
            }
            assert!(
                right.norm() < 1e-10 && left.norm() < 1e-10,
                "residuals {right:?} {left:?}"
            );
        }
    }
    // The two modes at +j omega span a two-dimensional right eigenspace.
    let upper: Vec<&PencilMode> = modes
        .iter()
        .filter(|mode| (complex(mode.alpha) / complex(mode.beta)).im > 0.0)
        .collect();
    assert_eq!(upper.len(), 2);
    let overlap: c64 = (0..n)
        .map(|i| complex(upper[0].right[i]).conj() * complex(upper[1].right[i]))
        .sum();
    let norms: f64 = upper
        .iter()
        .map(|mode| {
            mode.right
                .iter()
                .map(|&v| complex(v).norm_sqr())
                .sum::<f64>()
                .sqrt()
        })
        .product();
    assert!(
        overlap.norm() <= 1e-10 * norms,
        "dependent vectors: {overlap:?}"
    );

    // The spectrum alone is the same QZ reduction's.
    let mut spectrum: Vec<f64> = generalized_eigenvalues(&a, &e, n)
        .unwrap()
        .into_iter()
        .map(|(alpha, beta)| (complex(alpha) / complex(beta)).im)
        .collect();
    spectrum.sort_by(f64::total_cmp);
    for (value, expected) in spectrum.iter().zip([-exact, -exact, exact, exact]) {
        assert!((value - expected).abs() <= 1e-12 * exact, "{spectrum:?}");
    }
}

/// A 5-inertia free-free torsional chain (stiffness `k`), each inertia tied to a carrier (`kc`), with one algebraic
/// output `y = x_0` making `E` singular: one infinite mode (`beta = 0`) beside the five finite
/// `omega^2 = 4 sin^2(m pi / 10) k / J + kc / J`, which the spectrum-only sweep reports without refusing.
#[test]
fn eigenvalues_report_an_infinite_mode_beside_the_exact_chain_spectrum() {
    let (k, kc, inertia, n) = (3.0e4, 5.0e2, 0.2, 6);
    let mut a = vec![0.0; n * n];
    let mut e = vec![0.0; n * n];
    for i in 0..5 {
        let links = if i == 0 || i == 4 { 1.0 } else { 2.0 };
        a[i * n + i] = links * k + kc;
        if i + 1 < 5 {
            a[i * n + i + 1] = -k;
            a[(i + 1) * n + i] = -k;
        }
        e[i * n + i] = inertia;
    }
    a[5 * n + 5] = 1.0;
    a[5 * n] = -1.0;
    let pairs = generalized_eigenvalues(&a, &e, n).unwrap();
    let infinite = pairs.iter().filter(|(_, beta)| beta == &[0.0, 0.0]).count();
    assert_eq!(infinite, 1, "{pairs:?}");
    let mut finite: Vec<f64> = pairs
        .iter()
        .filter(|(_, beta)| beta != &[0.0, 0.0])
        .map(|&(alpha, beta)| {
            let value = complex(alpha) / complex(beta);
            assert!(value.im.abs() <= 1e-9 * value.norm(), "{value:?}");
            value.re
        })
        .collect();
    finite.sort_by(f64::total_cmp);
    let exact: Vec<f64> = (0..5)
        .map(|m| {
            4.0 * (m as f64 * std::f64::consts::PI / 10.0).sin().powi(2) * k / inertia
                + kc / inertia
        })
        .collect();
    assert_eq!(finite.len(), 5);
    for (value, expected) in finite.iter().zip(&exact) {
        assert!(
            (value - expected).abs() <= 1e-10 * exact[4],
            "{finite:?} vs {exact:?}"
        );
    }
}
