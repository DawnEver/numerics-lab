//! The minimum-norm solution of `solve_linear_least_squares` under `LeastSquaresMethod::Svd`, against the
//! pseudo-inverse closed form on rank-deficient systems.
use numerics::dense::matrix::Dense;
use numerics::dense::{default_rcond, solve_linear_least_squares, LeastSquaresMethod};

fn min_norm(a: &[f64], rows: usize, cols: usize, b: &[f64], rcond: f64) -> (Vec<f64>, usize) {
    let design = Dense::new(rows, cols, a.to_vec()).unwrap();
    let fit = solve_linear_least_squares(&design, b, None, LeastSquaresMethod::Svd, rcond).unwrap();
    (fit.coefficients, fit.rank)
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol),
        "{a:?} vs {b:?}"
    );
}

#[test]
fn a_rank_one_tall_system_is_the_pseudo_inverse() {
    // A = 1_3 1_2^T has pinv A^T / 6: x = A^T b / 6 = [1, 1] for b = [1, 2, 3].
    let (x, rank) = min_norm(&[1.0; 6], 3, 2, &[1.0, 2.0, 3.0], default_rcond(3, 2));
    close(&x, &[1.0, 1.0], 1e-14);
    assert_eq!(rank, 1);
}

#[test]
fn a_singular_square_system_is_the_pseudo_inverse() {
    // A = u v^T, u = v = [1, 2]: pinv = v u^T / 25, so x = [1, 2] / 25 for b = [1, 0].
    let (x, rank) = min_norm(
        &[1.0, 2.0, 2.0, 4.0],
        2,
        2,
        &[1.0, 0.0],
        default_rcond(2, 2),
    );
    close(&x, &[1.0 / 25.0, 2.0 / 25.0], 1e-15);
    assert_eq!(rank, 1);
}

#[test]
fn an_underdetermined_system_takes_the_least_norm() {
    // x1 + x2 + x3 = 3: the least-norm x is [1, 1, 1].
    let (x, rank) = min_norm(&[1.0, 1.0, 1.0], 1, 3, &[3.0], default_rcond(1, 3));
    close(&x, &[1.0, 1.0, 1.0], 1e-14);
    assert_eq!(rank, 1);
}

#[test]
fn the_cutoff_decides_the_numerical_rank() {
    // diag(1, 1e-12): rcond = 1e-14 keeps both values, rcond = 1e-10 drops the small one.
    let a = [1.0, 0.0, 0.0, 1e-12];
    let (kept, rank) = min_norm(&a, 2, 2, &[1.0, 1.0], 1e-14);
    assert_eq!(rank, 2);
    close(&kept, &[1.0, 1e12], 1e-2);
    let (dropped, rank) = min_norm(&a, 2, 2, &[1.0, 1.0], 1e-10);
    assert_eq!(rank, 1);
    close(&dropped, &[1.0, 0.0], 1e-15);
}

#[test]
fn several_right_hand_sides_equal_column_by_column() {
    // Singular A = [[1, 2], [2, 4]], B = [[1, 3], [0, 6]] (row-major): each column as its own solve.
    let a = [1.0, 2.0, 2.0, 4.0];
    let design = Dense::new(2, 2, a.to_vec()).unwrap();
    let both = solve_linear_least_squares(
        &design,
        &[1.0, 3.0, 0.0, 6.0],
        None,
        LeastSquaresMethod::Svd,
        1e-12,
    )
    .unwrap();
    let (first, _) = min_norm(&a, 2, 2, &[1.0, 0.0], 1e-12);
    let (second, _) = min_norm(&a, 2, 2, &[3.0, 6.0], 1e-12);
    // Closed form: x = v (u . b) / 25, u = v = [1, 2]: [1, 2]/25 and [15, 30]/25.
    close(&first, &[0.04, 0.08], 1e-15);
    close(&second, &[0.6, 1.2], 1e-14);
    close(
        &both.coefficients,
        &[first[0], second[0], first[1], second[1]],
        1e-15,
    );
    assert_eq!(both.residuals.len(), 4);
    // The second column is consistent ([3, 6] = 3 [1, 2]): its residuals vanish.
    assert!(both.residuals[1].abs() < 1e-14 && both.residuals[3].abs() < 1e-14);
    // QR solves the same full-rank multi-column system.
    let eye = Dense::new(3, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let qr = solve_linear_least_squares(
        &eye,
        &[1.0, 0.0, 2.0, 0.0, 4.0, 0.0],
        None,
        LeastSquaresMethod::Qr,
        1e-12,
    )
    .unwrap();
    close(&qr.coefficients, &[4.0 / 3.0, 0.0, 7.0 / 3.0, 0.0], 1e-14);
}

#[test]
fn the_svd_method_returns_the_singular_values() {
    // diag(3, -2, 0.5) has singular values 3, 2, 0.5; the rank-one 1_3 1_2^T has sqrt(6) and 0.
    let diagonal = Dense::new(3, 3, vec![3.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.5]).unwrap();
    let fit = solve_linear_least_squares(
        &diagonal,
        &[1.0, 1.0, 1.0],
        None,
        LeastSquaresMethod::Svd,
        1e-12,
    )
    .unwrap();
    close(&fit.singular_values, &[3.0, 2.0, 0.5], 1e-14);
    let rank_one = Dense::new(3, 2, vec![1.0; 6]).unwrap();
    let fit = solve_linear_least_squares(
        &rank_one,
        &[1.0, 2.0, 3.0],
        None,
        LeastSquaresMethod::Svd,
        1e-12,
    )
    .unwrap();
    close(&fit.singular_values, &[6f64.sqrt(), 0.0], 1e-14);
    // QR reads no singular values.
    let qr = solve_linear_least_squares(
        &diagonal,
        &[1.0, 1.0, 1.0],
        None,
        LeastSquaresMethod::Qr,
        1e-12,
    )
    .unwrap();
    assert_eq!(qr.singular_values, [] as [f64; 0]);
}
