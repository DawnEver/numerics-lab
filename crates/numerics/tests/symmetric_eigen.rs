use numerics::dense::{symmetric_eigen, SymmetricEigenMethod};

const JACOBI: SymmetricEigenMethod = SymmetricEigenMethod::CyclicJacobi { max_sweeps: 64 };

#[test]
fn analytic_eigenpairs_at_tiny_and_large_scales_have_small_relative_residuals() {
    for scale in [1e-160, 1.0, 1e160] {
        let (values, vectors) = symmetric_eigen(&[0.0, scale, scale, 0.0], 2, JACOBI).unwrap();
        assert_eq!(values, [-scale, scale]);
        for (k, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let (x, y) = (vectors[k], vectors[2 + k]);
            assert!((y - sign * x).abs() < 1e-14);
            assert!((x.hypot(y) - 1.0).abs() < 1e-14);
        }
        assert!((vectors[0] * vectors[1] + vectors[2] * vectors[3]).abs() < 1e-14);
    }
}

#[test]
fn repeated_eigenvalues_preserve_the_subspace_not_a_chosen_basis() {
    // I + ones(3,3): eigenvalue 4 along (1,1,1), and eigenvalue 1 on its orthogonal plane.
    let matrix = [2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0];
    let (values, vectors) = symmetric_eigen(&matrix, 3, JACOBI).unwrap();
    for (k, expected) in [1.0, 1.0, 4.0].into_iter().enumerate() {
        assert!((values[k] - expected).abs() < 1e-13);
        for row in 0..3 {
            let applied: f64 = (0..3)
                .map(|i| matrix[3 * row + i] * vectors[3 * i + k])
                .sum();
            assert!((applied - values[k] * vectors[3 * row + k]).abs() < 1e-13);
        }
        for j in 0..3 {
            let dot: f64 = (0..3)
                .map(|i| vectors[3 * i + j] * vectors[3 * i + k])
                .sum();
            assert!((dot - if j == k { 1.0 } else { 0.0 }).abs() < 1e-13);
        }
    }
}

#[test]
fn invalid_input_and_exhausted_sweeps_are_named() {
    assert!(symmetric_eigen(&[1.0], 2, JACOBI)
        .unwrap_err()
        .contains("shape"));
    assert!(symmetric_eigen(&[1.0, 2.0, 3.0, 4.0], 2, JACOBI)
        .unwrap_err()
        .contains("symmetric"));
    assert!(symmetric_eigen(&[f64::NAN], 1, JACOBI)
        .unwrap_err()
        .contains("finite"));
    let one_sweep = SymmetricEigenMethod::CyclicJacobi { max_sweeps: 1 };
    let coupled = [2.0, 0.2, 0.5, 0.2, 5.0, 1.0, 0.5, 1.0, 1.0];
    assert!(symmetric_eigen(&coupled, 3, one_sweep)
        .unwrap_err()
        .contains("sweeps"));
    assert!(symmetric_eigen(&[f64::MAX; 4], 2, JACOBI)
        .unwrap_err()
        .contains("range"));
}
