use numerics::dense::{minimum_norm_least_squares, LeastSquaresError};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol), "{a:?} vs {b:?}");
}

#[test]
fn a_rank_one_tall_system_is_the_pseudo_inverse() {
    // A = 1_3 1_2^T has pinv A^T / 6: x = A^T b / 6 = [1, 1] for b = [1, 2, 3].
    let s = minimum_norm_least_squares(&[1.0; 6], 3, 2, &[1.0, 2.0, 3.0], None).unwrap();
    close(&s.x, &[1.0, 1.0], 1e-14);
    assert_eq!(s.rank, 1);
    close(&s.singular_values, &[6f64.sqrt(), 0.0], 1e-14);
}

#[test]
fn a_singular_square_system_is_the_pseudo_inverse() {
    // A = u v^T, u = v = [1, 2]: pinv = v u^T / 25, so x = v (u . b) / 25 = [1, 2] / 25 for b = [1, 0].
    let s = minimum_norm_least_squares(&[1.0, 2.0, 2.0, 4.0], 2, 2, &[1.0, 0.0], None).unwrap();
    close(&s.x, &[1.0 / 25.0, 2.0 / 25.0], 1e-15);
    assert_eq!(s.rank, 1);
}

#[test]
fn a_full_rank_system_is_the_normal_equation_solution() {
    // Overdetermined: (A^T A)^-1 A^T b = [4/3, 7/3]; underdetermined: the least-norm x = [1, 1, 1] of x1+x2+x3 = 3.
    let tall = minimum_norm_least_squares(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2, &[1.0, 2.0, 4.0], None).unwrap();
    close(&tall.x, &[4.0 / 3.0, 7.0 / 3.0], 1e-14);
    let wide = minimum_norm_least_squares(&[1.0, 1.0, 1.0], 1, 3, &[3.0], None).unwrap();
    close(&wide.x, &[1.0, 1.0, 1.0], 1e-14);
}

#[test]
fn several_right_hand_sides_solve_column_by_column() {
    // b = [[1, 2], [0, 0]] (row-major 2 x 2) against the singular A above: columns [1, 2]/25 and [2, 4]/25.
    let s = minimum_norm_least_squares(&[1.0, 2.0, 2.0, 4.0], 2, 2, &[1.0, 2.0, 0.0, 0.0], None).unwrap();
    close(&s.x, &[0.04, 0.08, 0.08, 0.16], 1e-15);
}

#[test]
fn the_cutoff_decides_the_numerical_rank() {
    // diag(1, 1e-12): the default cutoff keeps both values, rcond = 1e-10 drops the small one.
    let a = [1.0, 0.0, 0.0, 1e-12];
    let kept = minimum_norm_least_squares(&a, 2, 2, &[1.0, 1.0], None).unwrap();
    assert_eq!(kept.rank, 2);
    close(&kept.x, &[1.0, 1e12], 1e-2);
    let dropped = minimum_norm_least_squares(&a, 2, 2, &[1.0, 1.0], Some(1e-10)).unwrap();
    assert_eq!(dropped.rank, 1);
    close(&dropped.x, &[1.0, 0.0], 0.0);
}

#[test]
fn malformed_input_is_refused_by_name() {
    assert!(matches!(minimum_norm_least_squares(&[1.0; 3], 2, 2, &[1.0, 1.0], None), Err(LeastSquaresError::Shape { what: "A", .. })));
    assert!(matches!(minimum_norm_least_squares(&[1.0; 4], 2, 2, &[1.0], None), Err(LeastSquaresError::Shape { what: "b", .. })));
    assert_eq!(
        minimum_norm_least_squares(&[1.0, f64::NAN, 0.0, 1.0], 2, 2, &[1.0, 1.0], None),
        Err(LeastSquaresError::NonFinite { what: "A", index: 1 })
    );
    assert_eq!(minimum_norm_least_squares(&[1.0], 1, 1, &[1.0], Some(-1.0)), Err(LeastSquaresError::Cutoff { rcond: -1.0 }));
}
