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
    dynamic_stiffness, solve_harmonic, solve_harmonic_columns, HarmonicError,
};
use crate::sparse::{c64, Coo, Csr};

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
        let x = solve_harmonic(omega, &refs, &[f]).unwrap();
        let exact = f / c64::new(k - omega * omega * m, omega * c);
        let err = relative_error(&x, &[exact]);
        eprintln!("omega={omega}: relative error {err:.3e}");
        assert!(err <= RTOL, "omega={omega}: {err:.3e}");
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
        let x = solve_harmonic(omega, &refs, &f).unwrap();
        let err = relative_error(&x, &exact);
        eprintln!("omega={omega}: relative error {err:.3e}");
        assert!(err <= RTOL, "omega={omega}: {err:.3e}");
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
    let columns = solve_harmonic_columns(45.0, &refs, &loads).unwrap();
    for (load, column) in loads.iter().zip(&columns) {
        let single = solve_harmonic(45.0, &refs, load).unwrap();
        assert!(relative_error(column, &single) <= RTOL);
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
    assert!(matches!(
        solve_harmonic(resonance, &refs, &load),
        Err(HarmonicError::Solve(_))
    ));
}
