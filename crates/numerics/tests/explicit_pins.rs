//! Symmetric pin elimination: the pinned system's free part IS the reduced system with the lifted load.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)] // small fixed test systems indexed and valued by hand

use numerics::linear::constrained::explicit_pins::{eliminate, PinError};
use numerics::linear::solve_direct;
use numerics::sparse::{c64, Coo, Csr};

/// Both solves are backward stable on an SPD system with `kappa ~ 1e1`.
const RTOL: f64 = 1e-13;

fn csr<T: numerics::sparse::Scalar>(n: usize, dense: &[T]) -> Csr<T> {
    let mut coo = Coo::new(n, n);
    for (k, &v) in dense.iter().enumerate() {
        if v != T::ZERO {
            coo.push((k / n) as u32, (k % n) as u32, v).unwrap();
        }
    }
    coo.to_csr().unwrap()
}

/// A dense SPD 5x5 (diagonally dominant, fully coupled).
fn spd() -> Vec<f64> {
    let n = 5;
    (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            if i == j {
                10.0 + i as f64
            } else {
                1.0 / (1.0 + (i + j) as f64)
            }
        })
        .collect()
}

#[test]
fn the_pinned_solution_is_the_reduced_solution() {
    let a = spd();
    let f = [1.0, -2.0, 0.5, 3.0, -1.0];
    let (pins, values) = ([1_u32, 3], [0.75, -1.25]);
    let (pinned, rhs) = eliminate(&csr(5, &a), &pins, Some((&f, &values))).unwrap();
    assert!(
        pinned.is_symmetric(0.0),
        "elimination keeps a symmetric operator symmetric"
    );
    let x = solve_direct(&pinned, &rhs.unwrap()).unwrap();
    // The reference: K_ff x_f = f_f - K_fp x_p, assembled by hand.
    let free = [0_usize, 2, 4];
    let fixed = [(1_usize, 0.75), (3, -1.25)];
    let reduced: Vec<f64> = free
        .iter()
        .flat_map(|&i| free.iter().map(move |&j| (i, j)))
        .map(|(i, j)| a[i * 5 + j])
        .collect();
    let lifted: Vec<f64> = free
        .iter()
        .map(|&i| f[i] - fixed.iter().map(|&(p, v)| a[i * 5 + p] * v).sum::<f64>())
        .collect();
    let xf = solve_direct(&csr(3, &reduced), &lifted).unwrap();
    for &(p, v) in &fixed {
        assert_eq!(
            x[p], v,
            "a pinned coordinate carries its prescribed value exactly"
        );
    }
    let err = free
        .iter()
        .zip(&xf)
        .map(|(&i, r)| (x[i] - r).abs() / r.abs())
        .fold(0.0, f64::max);
    eprintln!("pinned vs reduced: max relative error {err:.3e}");
    assert!(err <= RTOL, "{err:.3e}");
}

#[test]
fn without_a_state_the_pins_are_projected_out() {
    let (pinned, rhs) = eliminate(&csr(5, &spd()), &[0, 4], None).unwrap();
    assert!(rhs.is_none());
    for (row, bounds) in pinned.indptr().windows(2).enumerate() {
        for p in bounds[0] as usize..bounds[1] as usize {
            let col = pinned.indices()[p] as usize;
            assert!(
                ![0, 4].contains(&row) && ![0, 4].contains(&col),
                "({row}, {col}) survived"
            );
        }
    }
}

#[test]
fn a_complex_operator_pins_a_complex_value() {
    let a = [
        c64::new(4.0, 1.0),
        c64::new(-1.0, 0.5),
        c64::new(-1.0, 0.5),
        c64::new(3.0, -2.0),
    ];
    let value = c64::new(2.0, -3.0);
    let f = [c64::new(1.0, 1.0), c64::new(0.0, 0.0)];
    let (pinned, rhs) = eliminate(&csr(2, &a), &[0], Some((&f, &[value]))).unwrap();
    let x = solve_direct(&pinned, &rhs.unwrap()).unwrap();
    assert_eq!(x[0], value);
    let exact = (f[1] - a[2] * value) / a[3];
    assert!((x[1] - exact).norm() <= RTOL * exact.norm());
}

#[test]
fn refusals_name_their_cause() {
    let a = csr(5, &spd());
    let f = [0.0; 5];
    assert!(matches!(
        eliminate(&a, &[7], None),
        Err(PinError::OutOfRange { pin: 7, n: 5 })
    ));
    assert!(matches!(
        eliminate(&a, &[1, 1], Some((&f, &[0.0, 1.0]))),
        Err(PinError::Inconsistent { pin: 1, .. })
    ));
    assert!(matches!(
        eliminate(&a, &[1], Some((&f, &[f64::NAN]))),
        Err(PinError::NonFiniteValue { pin: 1 })
    ));
    assert!(matches!(
        eliminate(&a, &[1], Some((&f, &[]))),
        Err(PinError::ValueCount { .. })
    ));
    // The same pin twice with one value (including -0.0 and +0.0) is consistent and accepted.
    assert!(eliminate(&a, &[1, 1], Some((&f, &[2.0, 2.0]))).is_ok());
    assert!(eliminate(&a, &[1, 1], Some((&f, &[-0.0, 0.0]))).is_ok());
}
