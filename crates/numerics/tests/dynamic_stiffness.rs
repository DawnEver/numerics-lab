//! Analytic checks for derivative-weighted phasor operators and the two solve coordinates.

use numerics::lti::dynamic_stiffness::{DynamicStiffness, SolveCoordinates};
use numerics::sparse::{c64, Coo, Scalar};

fn close(actual: &[c64], expected: &[c64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (*actual - *expected).modulus() < 1e-13,
            "actual {actual:?}, expected {expected:?}"
        );
    }
}

#[test]
fn real_oscillator_has_the_analytic_dynamic_stiffness_and_dc_limit() {
    let diagonal = |value| {
        Coo::from_triplets(1, 1, vec![0], vec![0], vec![value])
            .unwrap()
            .to_csr()
            .unwrap()
    };
    let (spring, damper, mass) = (diagonal(18.0), diagonal(2.0), diagonal(3.0));
    let operators = [&spring, &damper, &mass];
    let dc = DynamicStiffness::assemble_real(1, 0.0, &operators).unwrap();
    assert_eq!(dc.matrix().values(), [c64::new(18.0, 0.0)]);

    // At omega=2 the scalar oscillator is K - omega^2 M + i omega C = 6 + 4i.
    let driven = DynamicStiffness::assemble_real(1, 2.0, &operators).unwrap();
    assert_eq!(driven.matrix().values(), [c64::new(6.0, 4.0)]);
    let response = driven
        .solve_columns(&[[c64::new(4.0, 6.0)]], SolveCoordinates::Complex)
        .unwrap();
    assert_eq!(response.len(), 1);
    close(&response[0], &[c64::new(12.0 / 13.0, 5.0 / 13.0)]);
}

#[test]
fn scattered_contributions_share_one_canonical_pattern_even_when_they_cancel() {
    let matrix = DynamicStiffness::assemble(
        2,
        2.0,
        [
            vec![
                (1, 0, c64::new(2.0, 3.0)),
                (0, 1, c64::new(1.0, -2.0)),
                (1, 1, c64::new(2.0, 0.0)),
                (1, 0, c64::new(-2.0, -3.0)),
            ],
            vec![(0, 1, c64::new(5.0, 6.0)), (1, 1, c64::new(0.0, 1.0))],
            vec![(0, 1, c64::new(-2.0, 1.0))],
        ],
    )
    .unwrap();
    assert_eq!(matrix.matrix().shape(), (2, 2));
    assert_eq!(matrix.matrix().indptr(), [0, 1, 3]);
    assert_eq!(matrix.matrix().indices(), [1, 0, 1]);
    // (1 - 2i) + 2i (5 + 6i) - 4 (-2 + i) = -3 + 4i.
    assert_eq!(
        matrix.matrix().values(),
        [c64::new(-3.0, 4.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)]
    );

    let block = matrix.real_block().unwrap();
    assert_eq!(block.shape(), (4, 4));
    // In real-first order the only nonzero complex row is (-3 + 4i)(5 + 7i) = -43 - i.
    assert_eq!(
        block.matvec(&[0.0, 5.0, 0.0, 7.0]).unwrap(),
        [-43.0, 0.0, -1.0, 0.0]
    );
}

#[test]
fn empty_derivative_operators_do_not_renumber_higher_orders() {
    let matrix = DynamicStiffness::assemble(
        1,
        2.0,
        [
            vec![(0, 0, c64::new(3.0, 0.0))],
            vec![],
            vec![],
            vec![(0, 0, c64::new(2.0, -1.0))],
        ],
    )
    .unwrap();
    // K + (2i)^3 A3 = 3 - 8i(2 - i) = -5 - 16i.
    assert_eq!(matrix.matrix().values(), [c64::new(-5.0, -16.0)]);
}

#[test]
fn both_solve_coordinates_preserve_order_and_phase_of_complex_loads() {
    let matrix = DynamicStiffness::assemble(
        2,
        0.0,
        [[
            (0, 0, c64::new(2.0, 1.0)),
            (0, 1, c64::new(-1.0, 2.0)),
            (1, 0, c64::new(4.0, -1.0)),
            (1, 1, c64::new(3.0, 0.5)),
        ]],
    )
    .unwrap();
    // Products of the stated nonsymmetric matrix with columns (1+2i, -2+i) and (3, -i).
    let loads = [
        [c64::new(0.0, 0.0), c64::new(-0.5, 9.0)],
        [c64::new(8.0, 4.0), c64::new(12.5, -6.0)],
    ];
    for coordinates in [SolveCoordinates::Complex, SolveCoordinates::RealBlock] {
        let answer = matrix.solve_columns(&loads, coordinates).unwrap();
        assert_eq!(answer.len(), 2);
        close(&answer[0], &[c64::new(1.0, 2.0), c64::new(-2.0, 1.0)]);
        close(&answer[1], &[c64::new(3.0, 0.0), c64::new(0.0, -1.0)]);
    }
}

#[test]
fn a_real_operator_keeps_each_channel_of_mixed_complex_loads() {
    let real = Coo::from_triplets(
        2,
        2,
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 1],
        vec![2.0, 1.0, 3.0, 4.0],
    )
    .unwrap()
    .to_csr()
    .unwrap();
    let matrix = DynamicStiffness::assemble_real(2, 0.0, &[&real]).unwrap();
    // The real factor sees ordered real-only, mixed, and imaginary-only loads in one call.
    let loads = [
        [c64::new(4.0, 0.0), c64::new(11.0, 0.0)],
        [c64::new(2.0, 0.0), c64::new(3.0, -5.0)],
        [c64::new(0.0, 1.0), c64::new(0.0, 9.0)],
    ];
    for coordinates in [SolveCoordinates::Complex, SolveCoordinates::RealBlock] {
        let answer = matrix.solve_columns(&loads, coordinates).unwrap();
        assert_eq!(answer.len(), 3);
        close(&answer[0], &[c64::new(1.0, 0.0), c64::new(2.0, 0.0)]);
        close(&answer[1], &[c64::new(1.0, 1.0), c64::new(0.0, -2.0)]);
        close(&answer[2], &[c64::new(0.0, -1.0), c64::new(0.0, 3.0)]);
    }
}

#[test]
fn operator_shapes_and_load_shapes_are_checked_before_solving() {
    let wrong_shape = Coo::<f64>::new(1, 2).to_csr().unwrap();
    assert!(DynamicStiffness::assemble_real(2, 0.0, &[&wrong_shape]).is_err());
    let entries = [[(0, 0, c64::new(1.0, 0.0))]];
    assert!(DynamicStiffness::assemble(1, -1.0, entries).is_err());
    assert!(DynamicStiffness::assemble(1, f64::NAN, entries).is_err());
    let matrix = DynamicStiffness::assemble(1, 0.0, entries).unwrap();
    assert!(matrix
        .solve_columns(&[[c64::new(0.0, 0.0); 2]], SolveCoordinates::Complex)
        .is_err());
    assert!(matrix
        .solve_columns(&[[c64::new(0.0, f64::INFINITY)]], SolveCoordinates::Complex)
        .is_err());
}

#[test]
fn overflow_during_coalescing_is_refused_even_with_finite_entries() {
    let doubled = [[(0, 0, c64::new(f64::MAX, 0.0)); 2]];
    assert!(DynamicStiffness::assemble(1, 0.0, doubled).is_err());
}
