//! Reusable dense factors: Cholesky with triangular solves and LU with many right-hand sides, against analytic
//! references.

// Test fixtures: indices and counts are small, so every cast is exact.
#![allow(clippy::cast_precision_loss)]

use numerics::dense::{solve, CholeskyError, CholeskyOptions, DenseCholesky, DenseLu};

const SPD: [f64; 9] = [4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0];

fn hilbert(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|q| 1.0 / ((q / n + q % n + 1) as f64))
        .collect()
}

#[test]
fn a_known_three_by_three_factors_exactly_and_reconstructs() {
    let c = DenseCholesky::factor(&SPD, 3, CholeskyOptions::default()).unwrap();
    assert_eq!(c.lower(), &[2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0]);
    let l = c.lower();
    for i in 0..3 {
        for j in 0..3 {
            let llt: f64 = (0..3).map(|k| l[i * 3 + k] * l[j * 3 + k]).sum();
            assert_eq!(llt, SPD[i * 3 + j]);
        }
    }
}

#[test]
fn the_triangular_solves_reproduce_known_systems() {
    let c = DenseCholesky::factor(&SPD, 3, CholeskyOptions::default()).unwrap();
    // L y = [2, 7, 0] -> y = [1, 1, 1]; L^T x = [3, 4, 3] -> x = [1, 1, 1]
    assert_eq!(c.solve_lower(&[2.0, 7.0, 0.0]), vec![1.0, 1.0, 1.0]);
    assert_eq!(c.solve_upper(&[0.0, 6.0, 3.0]), vec![1.0, 1.0, 1.0]);
    // A x = A 1
    let x = c.solve(&[0.0, 6.0, 39.0]);
    assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-13), "{x:?}");
}

#[test]
fn many_right_hand_sides_equal_the_per_column_solves() {
    let c = DenseCholesky::factor(&SPD, 3, CholeskyOptions::default()).unwrap();
    let lu = DenseLu::factor(&SPD, 3).unwrap();
    // row-major 3 x 2
    let b = [1.0, -2.0, 0.5, 3.0, 7.0, 0.25];
    let col = |k: usize| vec![b[k], b[2 + k], b[4 + k]];
    let (fl, fu, fs, fx) = (
        c.solve_lower_many(&b, 2),
        c.solve_upper_many(&b, 2),
        c.solve_many(&b, 2),
        lu.solve_many(&b, 2),
    );
    for k in 0..2 {
        let pick = |m: &[f64]| vec![m[k], m[2 + k], m[4 + k]];
        assert_eq!(pick(&fl), c.solve_lower(&col(k)));
        assert_eq!(pick(&fu), c.solve_upper(&col(k)));
        assert_eq!(pick(&fs), c.solve(&col(k)));
        assert_eq!(pick(&fx), lu.solve(&col(k)));
        assert_eq!(lu.solve(&col(k)), solve(&SPD, 3, &col(k)).unwrap());
        let cs = c.solve(&col(k));
        assert!(cs
            .iter()
            .zip(lu.solve(&col(k)))
            .all(|(a, b)| (a - b).abs() < 1e-12));
    }
}

#[test]
fn a_non_spd_matrix_is_refused_by_its_pivot_and_jitter_is_opt_in() {
    let e =
        DenseCholesky::factor(&[1.0, 2.0, 2.0, 1.0], 2, CholeskyOptions::default()).unwrap_err();
    assert!(
        matches!(e, CholeskyError::NotPositiveDefinite { column: 1, .. }),
        "{e:?}"
    );
    assert!(e.to_string().contains("not positive definite"));
    // a singular PSD matrix: refused bare, factored with jitter on the diagonal
    let psd = [1.0, 1.0, 1.0, 1.0];
    assert!(DenseCholesky::factor(&psd, 2, CholeskyOptions::default()).is_err());
    let opts = CholeskyOptions {
        jitter: 1e-6,
        ..CholeskyOptions::default()
    };
    assert!(DenseCholesky::factor(&psd, 2, opts).is_ok());
}

#[test]
fn a_hilbert_matrix_is_refused_past_the_condition_bound() {
    let tight = CholeskyOptions {
        max_condition: 1e8,
        ..CholeskyOptions::default()
    };
    let e = DenseCholesky::factor(&hilbert(8), 8, tight).unwrap_err();
    assert!(matches!(e, CholeskyError::IllConditioned { .. }), "{e:?}");
    assert!(DenseCholesky::factor(&hilbert(8), 8, CholeskyOptions::default()).is_ok());
    assert!(DenseCholesky::factor(&hilbert(14), 14, CholeskyOptions::default()).is_err());
}

#[test]
fn a_singular_matrix_has_no_lu() {
    assert!(DenseLu::factor(&[1.0, 2.0, 2.0, 4.0], 2).is_none());
}
