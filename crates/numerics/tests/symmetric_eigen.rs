use numerics::dense::{symmetric_eigen, symmetric_pseudoinverse, SymmetricEigenMethod};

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
fn signed_off_diagonal_with_unequal_diagonals_preserves_eigenvector_columns() {
    // The columns are proportional to (1, 2) and (2, -1), not just either
    // choice of signs in the equal-diagonal shortcut.
    let (values, vectors) = symmetric_eigen(&[3.0, -2.0, -2.0, 0.0], 2, JACOBI).unwrap();
    assert!((values[0] + 1.0).abs() < 1e-14);
    assert!((values[1] - 4.0).abs() < 1e-14);
    assert!((vectors[2] - 2.0 * vectors[0]).abs() < 1e-14);
    assert!((vectors[1] + 2.0 * vectors[3]).abs() < 1e-14);
}

#[test]
fn diagonal_matrices_preserve_the_full_finite_range_without_scaling() {
    let smallest = f64::from_bits(1);
    let (values, vectors) = symmetric_eigen(&[f64::MAX, 0.0, 0.0, -smallest], 2, JACOBI).unwrap();
    assert_eq!(values, [-smallest, f64::MAX]);
    assert_eq!(vectors, [0.0, 1.0, 1.0, 0.0]);

    let coupled = [f64::MAX, smallest, smallest, -smallest];
    assert!(symmetric_eigen(&coupled, 2, JACOBI)
        .unwrap_err()
        .contains("loses entries"));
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

#[cfg(feature = "threaded")]
#[test]
fn the_tridiagonal_method_resolves_a_repeated_spectrum_at_any_unit() {
    // 2 I + v v^T with |v|^2 = 1 has n - 1 eigenvalues 2 and one 3, at every scale of the operator's unit.
    let n = 144;
    let nf = f64::from(144_u16);
    for scale in [1e-140, 1.0, 1e140] {
        let matrix: Vec<f64> = (0..n)
            .flat_map(|i| (0..n).map(move |j| scale * (2.0 * f64::from(i == j) + 1.0 / nf)))
            .collect();
        let (values, vectors) =
            symmetric_eigen(&matrix, n, SymmetricEigenMethod::Tridiagonal).unwrap();
        let mut worst: f64 = 0.0;
        for j in 0..n {
            let lambda = values[j] / scale;
            let expected = if j == n - 1 { 3.0 } else { 2.0 };
            worst = worst.max((lambda - expected).abs());
            let mean = (0..n).map(|i| vectors[i * n + j]).sum::<f64>() / nf;
            for i in 0..n {
                worst = worst.max(((2.0 - lambda) * vectors[i * n + j] + mean).abs());
            }
        }
        eprintln!("tridiagonal, scale {scale:e}: worst eigen error {worst:.3e}");
        assert!(worst < 2e-13, "{worst:.3e}");
    }
}

#[cfg(feature = "threaded")]
#[test]
fn the_tridiagonal_and_jacobi_methods_agree() {
    let coupled = [2.0, 0.2, 0.5, 0.2, 5.0, 1.0, 0.5, 1.0, 1.0];
    let (a, _) = symmetric_eigen(&coupled, 3, JACOBI).unwrap();
    let (b, _) = symmetric_eigen(&coupled, 3, SymmetricEigenMethod::Tridiagonal).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() <= 1e-14 * 6.0, "{x} vs {y}");
    }
}

#[cfg(not(feature = "threaded"))]
#[test]
fn tridiagonal_refuses_with_named_unsupported_without_threaded_feature() {
    let coupled = [2.0, 0.2, 0.5, 0.2, 5.0, 1.0, 0.5, 1.0, 1.0];
    let err = symmetric_eigen(&coupled, 3, SymmetricEigenMethod::Tridiagonal).unwrap_err();
    assert!(err.contains("UNSUPPORTED"), "got {err}");
    assert!(err.contains("threaded"), "got {err}");
}

#[test]
fn invalid_spectral_thresholds_are_refused() {
    for cutoff in [f64::NAN, f64::INFINITY, -f64::EPSILON] {
        assert!(symmetric_pseudoinverse(&[1.0], 1, cutoff, JACOBI).is_err());
    }
    assert!(symmetric_pseudoinverse(&[1.0, 2.0], 2, 0.0, JACOBI).is_err());
}

#[test]
fn known_spectra_and_pseudoinverses() {
    let (values, _) = symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2, JACOBI).unwrap();
    assert!((values[0] - 1.0).abs() < 1e-15 && (values[1] - 3.0).abs() < 1e-15);
    // Rank-deficient: pinv(diag(2, 0)) = diag(1/2, 0).
    let p = symmetric_pseudoinverse(&[2.0, 0.0, 0.0, 0.0], 2, 1e-12, JACOBI).unwrap();
    assert_eq!(p, [0.5, 0.0, 0.0, 0.0]);
    // Invertible: pinv equals the inverse, [[2,1],[1,2]]^-1 = [[2,-1],[-1,2]]/3; the lower triangle defines it.
    for upper in [1.0, 7.0] {
        let p = symmetric_pseudoinverse(&[2.0, upper, 1.0, 2.0], 2, 1e-12, JACOBI).unwrap();
        for (g, e) in p.iter().zip([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0]) {
            assert!((g - e).abs() < 1e-15, "{p:?}");
        }
    }
}

#[cfg(feature = "threaded")]
#[test]
#[allow(clippy::cast_precision_loss)]
fn a_repeated_dense_spectrum_is_invariant_to_operator_units() {
    let n = 144;
    // 2I + vv^T, with ||v||^2 = 1, has n-1 modes at 2 and one at 3.
    for scale in [1e-140, 1e140] {
        let matrix: Vec<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| scale * (2.0 * f64::from(i == j) + 1.0 / n as f64)))
            .collect();
        let (values, vectors) =
            symmetric_eigen(&matrix, n, SymmetricEigenMethod::Tridiagonal).unwrap();
        for j in 0..n {
            let lambda = values[j] / scale;
            let expected = if j == n - 1 { 3.0 } else { 2.0 };
            assert!((lambda - expected).abs() < 2e-13);
            let mean = (0..n).map(|i| vectors[i * n + j]).sum::<f64>() / n as f64;
            assert!((0..n).all(|i| ((2.0 - lambda) * vectors[i * n + j] + mean).abs() < 2e-13));
        }
    }
}
