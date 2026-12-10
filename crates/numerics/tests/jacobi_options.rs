//! The Jacobi options of `symmetric_eigen` (moved from downstream geometry fits): every preset against analytic eigenpairs.
use numerics::dense::{
    pseudo_inverse_diagonal, symmetric_eigen, EigenOrder, JacobiCap, JacobiOptions, JacobiPivot,
    JacobiReference, SymmetricEigenMethod,
};

fn check_pairs(matrix: &[f64], n: usize, values: &[f64], vectors: &[f64]) {
    for k in 0..n {
        for row in 0..n {
            let applied: f64 = (0..n)
                .map(|i| matrix[n * row + i] * vectors[n * i + k])
                .sum();
            assert!((applied - values[k] * vectors[n * row + k]).abs() < 1e-12);
        }
        for j in 0..n {
            let dot: f64 = (0..n)
                .map(|i| vectors[n * i + k] * vectors[n * i + j])
                .sum();
            assert!((dot - if j == k { 1.0 } else { 0.0 }).abs() < 1e-12);
        }
    }
}

const PRESETS: [JacobiOptions; 4] = [
    JacobiOptions::CYCLIC,
    JacobiOptions::SORTED_3X3,
    JacobiOptions::CLASSICAL_3X3,
    JacobiOptions::PSEUDO_INVERSE,
];

#[test]
fn every_preset_finds_the_eigenpairs_of_a_known_3x3() {
    // eigenvalues 1, 2, 4 of [[2,0,0],[0,3,1],[0,1,3]] -> 2, 2, 4; use a fuller one: tridiag(-1,2,-1)
    // has eigenvalues 2 - sqrt(2), 2, 2 + sqrt(2).
    let matrix = [2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0];
    let expected = [2.0 - 2f64.sqrt(), 2.0, 2.0 + 2f64.sqrt()];
    for options in PRESETS {
        let (values, vectors) =
            symmetric_eigen(&matrix, 3, SymmetricEigenMethod::Jacobi(options)).unwrap();
        check_pairs(&matrix, 3, &values, &vectors);
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        for (v, e) in sorted.iter().zip(expected) {
            assert!((v - e).abs() < 1e-13, "{options:?}");
        }
        if options.order == EigenOrder::Ascending {
            assert_eq!(values, sorted);
        }
    }
}

#[test]
fn unsorted_keeps_the_rotation_order_and_ascending_sorts() {
    // [[3,0],[0,1]] is already diagonal: unsorted keeps (3, 1), ascending gives (1, 3).
    let matrix = [3.0, 0.0, 0.0, 1.0];
    let unsorted = symmetric_eigen(
        &matrix,
        2,
        SymmetricEigenMethod::Jacobi(JacobiOptions::CYCLIC),
    )
    .unwrap();
    assert_eq!(unsorted.0, [3.0, 1.0]);
    let sorted = symmetric_eigen(
        &matrix,
        2,
        SymmetricEigenMethod::Jacobi(JacobiOptions::SORTED_3X3),
    )
    .unwrap();
    assert_eq!(sorted.0, [1.0, 3.0]);
    assert_eq!(sorted.1, [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn the_cap_returns_or_refuses_as_chosen() {
    let matrix = [2.0, 1.0, 1.0, 2.0];
    let base = JacobiOptions {
        pivot: JacobiPivot::Largest,
        max_iterations: 0,
        tolerance: 1e-15,
        reference: JacobiReference::Absolute,
        order: EigenOrder::Unsorted,
        cap: JacobiCap::Return,
    };
    let (values, _) = symmetric_eigen(&matrix, 2, SymmetricEigenMethod::Jacobi(base)).unwrap();
    assert_eq!(values, [2.0, 2.0]);
    let refuse = JacobiOptions {
        cap: JacobiCap::Refuse,
        ..base
    };
    let err = symmetric_eigen(&matrix, 2, SymmetricEigenMethod::Jacobi(refuse)).unwrap_err();
    assert!(err.contains("did not converge"), "{err}");
    // one classical rotation diagonalizes a 2x2 exactly: 1 and 3
    let one = JacobiOptions {
        max_iterations: 1,
        cap: JacobiCap::Refuse,
        ..base
    };
    let (values, _) = symmetric_eigen(&matrix, 2, SymmetricEigenMethod::Jacobi(one)).unwrap();
    let mut values = values;
    values.sort_by(f64::total_cmp);
    assert!((values[0] - 1.0).abs() < 1e-15 && (values[1] - 3.0).abs() < 1e-15);
}

#[test]
fn pseudo_inverse_diagonal_of_full_and_rank_deficient_normals() {
    // J columns (2,0), (0,1): J^T J = diag(4, 1), inverse diagonal 1/4 and 1.
    let columns = [vec![2.0, 0.0], vec![0.0, 1.0]];
    assert!((pseudo_inverse_diagonal(&columns, 0) - 0.25).abs() < 1e-15);
    assert!((pseudo_inverse_diagonal(&columns, 1) - 1.0).abs() < 1e-15);
    // equal columns (1,0): J^T J = ones(2,2), eigenvalue 2 along (1,1)/sqrt2, 0 cut: pinv = ones/4.
    let columns = [vec![1.0, 0.0], vec![1.0, 0.0]];
    assert!((pseudo_inverse_diagonal(&columns, 0) - 0.25).abs() < 1e-15);
}
