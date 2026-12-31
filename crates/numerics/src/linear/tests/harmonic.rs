//! The steady harmonic solve against the closed-form response of spring-mass-damper chains.
//!
//! The references are Cramer's rule on the 1- and 2-degree-of-freedom dynamic stiffness written out by
//! hand in complex arithmetic, sharing no code with the sparse assembly or the factorization.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)] // small fixed test systems indexed and valued by hand

use crate::linear::harmonic::{
    dynamic_stiffness, real_block, solve_harmonic, solve_harmonic_columns, HarmonicError,
    SolveCoordinates,
};
use crate::sparse::{c64, Coo, Csr, Scalar};

const BOTH: [SolveCoordinates; 2] = [SolveCoordinates::Complex, SolveCoordinates::RealBlock];

/// Both sides are backward-stable solves of systems with `kappa <= 1e2`: `kappa * eps` with two orders of
/// headroom.
const RTOL: f64 = 1e-12;

fn csr(n: usize, entries: &[(u32, u32, f64)]) -> Csr {
    let mut coo = Coo::new(n, n);
    for &(r, c, v) in entries {
        coo.push(r, c, v).unwrap();
    }
    coo.to_csr().unwrap()
}

/// Wall -- k1, c1 -- m1 -- k2, c2 -- m2: stiffness, damping and mass in derivative order.
fn chain(k: [f64; 2], c: [f64; 2], m: [f64; 2]) -> [Csr; 3] {
    let coupling = |a: [f64; 2]| {
        csr(
            2,
            &[
                (0, 0, a[0] + a[1]),
                (0, 1, -a[1]),
                (1, 0, -a[1]),
                (1, 1, a[1]),
            ],
        )
    };
    [
        coupling(k),
        coupling(c),
        csr(2, &[(0, 0, m[0]), (1, 1, m[1])]),
    ]
}

fn relative_error(got: &[c64], exact: &[c64]) -> f64 {
    let diff: f64 = got
        .iter()
        .zip(exact)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum();
    let scale: f64 = exact.iter().map(c64::norm_sqr).sum();
    (diff / scale).sqrt()
}

#[test]
fn one_oscillator_matches_its_receptance() {
    let (k, c, m, f) = (4.0e3, 12.0, 2.5, c64::new(3.0, -1.0));
    for omega in [0.0, 10.0, 40.0, 250.0] {
        let ops = [
            csr(1, &[(0, 0, k)]),
            csr(1, &[(0, 0, c)]),
            csr(1, &[(0, 0, m)]),
        ];
        let refs: Vec<&Csr> = ops.iter().collect();
        let exact = f / c64::new(k - omega * omega * m, omega * c);
        for coordinates in BOTH {
            let x = solve_harmonic(omega, &refs, &[f], coordinates).unwrap();
            let err = relative_error(&x, &[exact]);
            eprintln!("omega={omega} {coordinates:?}: relative error {err:.3e}");
            assert!(err <= RTOL, "omega={omega} {coordinates:?}: {err:.3e}");
        }
    }
}

#[test]
fn a_two_mass_chain_matches_cramer() {
    let (k, c, m) = ([5.0e3, 2.0e3], [8.0, 3.0], [1.5, 0.75]);
    let ops = chain(k, c, m);
    let refs: Vec<&Csr> = ops.iter().collect();
    let f = [c64::new(0.0, 0.0), c64::new(10.0, 2.0)];
    // Through both resonances (about 33 and 82 rad/s) and well past them.
    for omega in [0.0, 20.0, 33.0, 60.0, 82.0, 500.0] {
        let spring = |i: usize| c64::new(k[i], omega * c[i]);
        let d00 = spring(0) + spring(1) - omega * omega * m[0];
        let d01 = -spring(1);
        let d11 = spring(1) - omega * omega * m[1];
        let det = d00 * d11 - d01 * d01;
        let exact = [
            (d11 * f[0] - d01 * f[1]) / det,
            (d00 * f[1] - d01 * f[0]) / det,
        ];
        for coordinates in BOTH {
            let x = solve_harmonic(omega, &refs, &f, coordinates).unwrap();
            let err = relative_error(&x, &exact);
            eprintln!("omega={omega} {coordinates:?}: relative error {err:.3e}");
            assert!(err <= RTOL, "omega={omega} {coordinates:?}: {err:.3e}");
        }
    }
}

#[test]
fn the_assembled_operator_is_k_plus_i_omega_c_minus_omega_squared_m() {
    let ops = chain([5.0, 2.0], [0.5, 0.25], [1.0, 3.0]);
    let refs: Vec<&Csr> = ops.iter().collect();
    let omega = 2.0;
    let z = dynamic_stiffness(omega, &refs).unwrap();
    let dense = |a: &Csr<c64>, r: usize, col: usize| {
        (a.indptr()[r] as usize..a.indptr()[r + 1] as usize)
            .find(|&p| a.indices()[p] as usize == col)
            .map_or(c64::new(0.0, 0.0), |p| a.values()[p])
    };
    assert_eq!(dense(&z, 0, 0), c64::new(7.0 - 4.0, 1.5));
    assert_eq!(dense(&z, 0, 1), c64::new(-2.0, -0.5));
    assert_eq!(dense(&z, 1, 1), c64::new(2.0 - 12.0, 0.5));
}

#[test]
fn columns_share_one_factor_and_agree_with_single_solves() {
    let ops = chain([5.0e3, 2.0e3], [8.0, 3.0], [1.5, 0.75]);
    let refs: Vec<&Csr> = ops.iter().collect();
    let loads = vec![
        vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0)],
        vec![c64::new(0.0, 0.0), c64::new(-2.0, 5.0)],
    ];
    for coordinates in BOTH {
        let columns = solve_harmonic_columns(45.0, &refs, &loads, coordinates).unwrap();
        for (load, column) in loads.iter().zip(&columns) {
            let single = solve_harmonic(45.0, &refs, load, coordinates).unwrap();
            assert!(relative_error(column, &single) <= RTOL);
        }
    }
}

#[test]
fn refusals_name_their_cause() {
    let ops = chain([1.0, 1.0], [0.0, 0.0], [1.0, 1.0]);
    let refs: Vec<&Csr> = ops.iter().collect();
    assert!(matches!(
        dynamic_stiffness::<f64>(1.0, &[]),
        Err(HarmonicError::NoOperators)
    ));
    assert!(matches!(
        dynamic_stiffness(f64::NAN, &refs),
        Err(HarmonicError::NonFiniteFrequency { .. })
    ));
    let odd = csr(3, &[(0, 0, 1.0)]);
    assert!(matches!(
        dynamic_stiffness(1.0, &[&ops[0], &odd]),
        Err(HarmonicError::Shape(_))
    ));
    // An undamped chain AT a resonance is singular: omega^2 = (3 -+ sqrt 5) / 2.
    let resonance = ((3.0 - 5f64.sqrt()) / 2.0).sqrt();
    let load = [c64::new(1.0, 0.0), c64::new(0.0, 0.0)];
    for coordinates in BOTH {
        assert!(matches!(
            solve_harmonic(resonance, &refs, &load, coordinates),
            Err(HarmonicError::Solve(_))
        ));
    }
}

// The cases below are ported from PR #106 (`lti::dynamic_stiffness`), folded into this one implementation.

/// A complex operator from triplets, duplicates summed and cancellations kept.
fn csr_c(n: usize, entries: &[(u32, u32, c64)]) -> Csr<c64> {
    let mut coo = Coo::new(n, n);
    for &(r, c, v) in entries {
        coo.push(r, c, v).unwrap();
    }
    coo.to_csr().unwrap()
}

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
    let (spring, damper, mass) = (
        csr(1, &[(0, 0, 18.0)]),
        csr(1, &[(0, 0, 2.0)]),
        csr(1, &[(0, 0, 3.0)]),
    );
    let operators = [&spring, &damper, &mass];
    assert_eq!(
        dynamic_stiffness(0.0, &operators).unwrap().values(),
        [c64::new(18.0, 0.0)]
    );
    // At omega = 2 the scalar oscillator is K - omega^2 M + i omega C = 6 + 4i.
    assert_eq!(
        dynamic_stiffness(2.0, &operators).unwrap().values(),
        [c64::new(6.0, 4.0)]
    );
    let response = solve_harmonic_columns(
        2.0,
        &operators,
        &[[c64::new(4.0, 6.0)]],
        SolveCoordinates::Complex,
    )
    .unwrap();
    assert_eq!(response.len(), 1);
    close(&response[0], &[c64::new(12.0 / 13.0, 5.0 / 13.0)]);
}

#[test]
fn scattered_contributions_share_one_canonical_pattern_even_when_they_cancel() {
    let a0 = csr_c(
        2,
        &[
            (1, 0, c64::new(2.0, 3.0)),
            (0, 1, c64::new(1.0, -2.0)),
            (1, 1, c64::new(2.0, 0.0)),
            (1, 0, c64::new(-2.0, -3.0)),
        ],
    );
    let a1 = csr_c(2, &[(0, 1, c64::new(5.0, 6.0)), (1, 1, c64::new(0.0, 1.0))]);
    let a2 = csr_c(2, &[(0, 1, c64::new(-2.0, 1.0))]);
    let z = dynamic_stiffness(2.0, &[&a0, &a1, &a2]).unwrap();
    assert_eq!(z.shape(), (2, 2));
    assert_eq!(z.indptr(), [0, 1, 3]);
    assert_eq!(z.indices(), [1, 0, 1]);
    // (1 - 2i) + 2i (5 + 6i) - 4 (-2 + i) = -3 + 4i; row 1 cancels to explicit zeros.
    assert_eq!(
        z.values(),
        [c64::new(-3.0, 4.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)]
    );

    let block = real_block(&z).unwrap();
    assert_eq!(block.shape(), (4, 4));
    // In real-first order the only nonzero complex row is (-3 + 4i)(5 + 7i) = -43 - i.
    assert_eq!(
        block.matvec(&[0.0, 5.0, 0.0, 7.0]).unwrap(),
        [-43.0, 0.0, -1.0, 0.0]
    );
}

#[test]
fn empty_derivative_operators_do_not_renumber_higher_orders() {
    let (k, empty, a3) = (
        csr_c(1, &[(0, 0, c64::new(3.0, 0.0))]),
        csr_c(1, &[]),
        csr_c(1, &[(0, 0, c64::new(2.0, -1.0))]),
    );
    let z = dynamic_stiffness(2.0, &[&k, &empty, &empty, &a3]).unwrap();
    // K + (2i)^3 A3 = 3 - 8i (2 - i) = -5 - 16i.
    assert_eq!(z.values(), [c64::new(-5.0, -16.0)]);
}

#[test]
fn both_solve_coordinates_preserve_order_and_phase_of_complex_loads() {
    let a = csr_c(
        2,
        &[
            (0, 0, c64::new(2.0, 1.0)),
            (0, 1, c64::new(-1.0, 2.0)),
            (1, 0, c64::new(4.0, -1.0)),
            (1, 1, c64::new(3.0, 0.5)),
        ],
    );
    // Products of the stated nonsymmetric matrix with columns (1+2i, -2+i) and (3, -i).
    let loads = [
        [c64::new(0.0, 0.0), c64::new(-0.5, 9.0)],
        [c64::new(8.0, 4.0), c64::new(12.5, -6.0)],
    ];
    for coordinates in BOTH {
        let answer = solve_harmonic_columns(0.0, &[&a], &loads, coordinates).unwrap();
        assert_eq!(answer.len(), 2);
        close(&answer[0], &[c64::new(1.0, 2.0), c64::new(-2.0, 1.0)]);
        close(&answer[1], &[c64::new(3.0, 0.0), c64::new(0.0, -1.0)]);
    }
}

#[test]
fn a_real_operator_keeps_each_channel_of_mixed_complex_loads() {
    let real = csr(2, &[(0, 0, 2.0), (0, 1, 1.0), (1, 0, 3.0), (1, 1, 4.0)]);
    // The real factor sees ordered real-only, mixed, and imaginary-only loads in one call.
    let loads = [
        [c64::new(4.0, 0.0), c64::new(11.0, 0.0)],
        [c64::new(2.0, 0.0), c64::new(3.0, -5.0)],
        [c64::new(0.0, 1.0), c64::new(0.0, 9.0)],
    ];
    for coordinates in BOTH {
        let answer = solve_harmonic_columns(0.0, &[&real], &loads, coordinates).unwrap();
        assert_eq!(answer.len(), 3);
        close(&answer[0], &[c64::new(1.0, 0.0), c64::new(2.0, 0.0)]);
        close(&answer[1], &[c64::new(1.0, 1.0), c64::new(0.0, -2.0)]);
        close(&answer[2], &[c64::new(0.0, -1.0), c64::new(0.0, 3.0)]);
    }
}

#[test]
fn operator_shapes_and_load_shapes_are_checked_before_solving() {
    let wrong_shape = Coo::<f64>::new(1, 2).to_csr().unwrap();
    assert!(matches!(
        dynamic_stiffness(0.0, &[&wrong_shape]),
        Err(HarmonicError::Shape(_))
    ));
    let one = csr(1, &[(0, 0, 1.0)]);
    assert!(matches!(
        dynamic_stiffness(f64::NAN, &[&one]),
        Err(HarmonicError::NonFiniteFrequency { .. })
    ));
    for coordinates in BOTH {
        assert!(matches!(
            solve_harmonic_columns(0.0, &[&one], &[[c64::new(0.0, 0.0); 2]], coordinates),
            Err(HarmonicError::Shape(_))
        ));
        assert_eq!(
            solve_harmonic_columns(
                0.0,
                &[&one],
                &[[c64::new(1.0, 0.0)], [c64::new(0.0, f64::INFINITY)]],
                coordinates
            ),
            Err(HarmonicError::NonFiniteLoad { column: 1, row: 0 })
        );
    }
    // PR #106 refused a negative frequency; here it is kept as the conjugate response of a real
    // system, (i(-omega))^k = conj((i omega)^k).
    let ops = chain([5.0e3, 2.0e3], [8.0, 3.0], [1.5, 0.75]);
    let refs: Vec<&Csr> = ops.iter().collect();
    let f = [c64::new(1.0, 0.0), c64::new(0.0, 0.0)];
    let plus = solve_harmonic(45.0, &refs, &f, SolveCoordinates::Complex).unwrap();
    let minus = solve_harmonic(-45.0, &refs, &f, SolveCoordinates::Complex).unwrap();
    let conj: Vec<c64> = plus.iter().map(c64::conj).collect();
    assert!(relative_error(&minus, &conj) <= RTOL);
}

#[test]
fn overflow_during_coalescing_is_refused_even_with_finite_entries() {
    // K = MAX and M = -MAX meet at (0, 0): K - omega^2 M at omega = 1 sums to 2 MAX.
    let (k, m) = (csr(1, &[(0, 0, f64::MAX)]), csr(1, &[(0, 0, -f64::MAX)]));
    let empty = csr(1, &[]);
    let refused = dynamic_stiffness(1.0, &[&k, &empty, &m]).unwrap_err();
    assert_eq!(refused, HarmonicError::NonFiniteSum { row: 0, col: 0 });
    assert!(refused.to_string().contains("entry (0, 0)"));
}

#[test]
fn coefficient_units_can_rescue_out_of_range_frequency_powers() {
    for exponent in [600, -600] {
        let omega = 2.0_f64.powi(exponent);
        let coefficient = 2.0_f64.powi(-exponent);
        // i^2 omega^2 (coefficient - 2i coefficient) = -omega + 2i omega. A stored zero at a distinct slot
        // keeps its slot even when omega^2 alone overflows (or underflows).
        let empty = csr_c(2, &[]);
        let a2 = csr_c(
            2,
            &[
                (0, 0, c64::new(coefficient, -2.0 * coefficient)),
                (1, 1, c64::new(0.0, 0.0)),
            ],
        );
        let z = dynamic_stiffness(omega, &[&empty, &empty, &a2]).unwrap();
        assert_eq!(z.indices(), [0, 1]);
        assert_eq!(
            z.values(),
            [c64::new(-omega, 2.0 * omega), c64::new(0.0, 0.0)]
        );
    }
}

#[test]
fn a_true_weighted_overflow_still_names_its_derivative_and_slot() {
    let empty = csr_c(1, &[]);
    let a2 = csr_c(1, &[(0, 0, c64::new(1.0, 0.0))]);
    let refused = dynamic_stiffness(2.0_f64.powi(600), &[&empty, &empty, &a2]).unwrap_err();
    assert!(matches!(
        refused,
        HarmonicError::NonFiniteEntry {
            derivative: 2,
            row: 0,
            col: 0,
            ..
        }
    ));
    let reason = refused.to_string();
    assert!(reason.contains("(0, 0)") && reason.contains("derivative order 2"));
}
