use faer::c64;
use numerics::dense::pencil::{generalized_modes, PencilMode};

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

#[test]
fn a_one_by_one_pencil_is_its_own_ratio() {
    // (A, E) = (6, 2): the one finite mode 3, both vectors the unit vector.
    let modes = generalized_modes(&[6.0], &[2.0], 1).unwrap();
    assert_eq!(modes.len(), 1);
    let mode = &modes[0];
    assert_eq!(complex(mode.alpha) / complex(mode.beta), c64::new(3.0, 0.0));
    assert_eq!(mode.left, vec![[1.0, 0.0]]);
    assert_eq!(mode.right, vec![[1.0, 0.0]]);
}

#[test]
fn a_one_by_one_pencil_with_zero_mass_is_infinite() {
    let modes = generalized_modes(&[-4.0], &[0.0], 1).unwrap();
    assert_eq!(modes[0].beta, [0.0, 0.0]);
    assert_eq!(modes[0].alpha, [-4.0, 0.0]);
}

#[test]
fn a_one_by_one_zero_pencil_is_refused_as_indeterminate() {
    let why = generalized_modes(&[0.0], &[0.0], 1).unwrap_err();
    assert!(why.contains("indeterminate"), "{why}");
}
