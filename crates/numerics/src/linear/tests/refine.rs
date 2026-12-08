//! Factored refinement under each criterion, against exact solutions.
//!
//! * A factor of a PERTURBED operator (diagonal scaled by `1 + 1e-6`) solves the true operator only to ~1e-6;
//!   refining against the true operator must reach machine precision in the forward error.
//! * The scaled Hilbert matrix `H_ij = L / (i + j + 1)`, `L = lcm(1..19)`, n = 10, is integer, so with
//!   `x = 1` its load is exact; `kappa ~ 1.6e13` bounds the forward error by `kappa * eps`, and refinement must
//!   reach machine precision in the componentwise BACKWARD error.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)] // small fixed test systems indexed and valued by hand

use crate::linear::direct::DirectFactorization;
use crate::linear::refine::{
    refine_columns, BackwardErrorOptions, RefinementCriterion, RefinementError, StepSizeOptions,
};
use crate::sparse::{Coo, Csr};

fn criteria() -> [RefinementCriterion; 2] {
    [
        RefinementCriterion::BackwardError(BackwardErrorOptions::default()),
        RefinementCriterion::StepSize(StepSizeOptions::default()),
    ]
}

fn tridiagonal(n: usize, diagonal_scale: f64) -> Csr {
    let mut coo = Coo::new(n, n);
    for i in 0..n {
        coo.push(i as u32, i as u32, (4.0 + (i % 3) as f64) * diagonal_scale)
            .unwrap();
        if i + 1 < n {
            coo.push(i as u32, i as u32 + 1, -1.0).unwrap();
            coo.push(i as u32 + 1, i as u32, -1.0).unwrap();
        }
    }
    coo.to_csr().unwrap()
}

fn factor(a: &Csr) -> DirectFactorization {
    let mut f = DirectFactorization::new(a).unwrap();
    f.refactor(a).unwrap();
    f
}

fn max_abs_error(x: &[f64], exact: &[f64]) -> f64 {
    x.iter()
        .zip(exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_nearby_factor_refines_to_machine_precision_under_each_criterion() {
    let n = 40;
    let a = tridiagonal(n, 1.0);
    let held = factor(&tridiagonal(n, 1.0 + 1e-6));
    let exact: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
    let b = a.matvec(&exact).unwrap();
    let mut unrefined = b.clone();
    held.solve_in_place(&mut unrefined, 1).unwrap();
    let before = max_abs_error(&unrefined, &exact);
    for criterion in criteria() {
        let x = refine_columns(&a, &held, &b, 1, &criterion).unwrap();
        let after = max_abs_error(&x, &exact);
        eprintln!("nearby factor, {criterion:?}: max error {before:.3e} unrefined -> {after:.3e}");
        assert!(
            before > 1e-8,
            "the perturbed factor must actually be off: {before:.3e}"
        );
        assert!(after <= 8.0 * f64::EPSILON, "{after:.3e}");
    }
}

#[test]
fn an_ill_conditioned_hilbert_reaches_machine_backward_error_under_each_criterion() {
    let n = 10;
    let l = 232_792_560.0; // lcm(1..=19)
    let mut coo = Coo::new(n, n);
    for i in 0..n {
        for j in 0..n {
            coo.push(i as u32, j as u32, l / (i + j + 1) as f64)
                .unwrap();
        }
    }
    let a = coo.to_csr().unwrap();
    let ones = vec![1.0; n];
    let b = a.matvec(&ones).unwrap();
    let held = factor(&a);
    for criterion in criteria() {
        let x = refine_columns(&a, &held, &b, 1, &criterion).unwrap();
        let r: Vec<f64> = a
            .matvec(&x)
            .unwrap()
            .iter()
            .zip(&b)
            .map(|(ax, b)| b - ax)
            .collect();
        let omega = (0..n)
            .map(|i| {
                r[i].abs()
                    / ((0..n)
                        .map(|j| (l / (i + j + 1) as f64) * x[j].abs())
                        .sum::<f64>()
                        + b[i].abs())
            })
            .fold(0.0, f64::max);
        let forward = max_abs_error(&x, &ones);
        eprintln!("hilbert n=10, {criterion:?}: backward error {omega:.3e}, forward {forward:.3e}");
        assert!(omega <= 4.0 * f64::EPSILON, "{omega:.3e}");
        assert!(forward <= 1.6e13 * f64::EPSILON * 10.0, "{forward:.3e}");
    }
}

#[test]
fn one_factor_serves_independent_signed_columns() {
    let a = Coo::from_triplets(
        2,
        2,
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 1],
        vec![4., 1., 1., 3.],
    )
    .unwrap()
    .to_csr()
    .unwrap();
    let held = factor(&a);
    for criterion in criteria() {
        let x = refine_columns(&a, &held, &[2., -5., -9., 6.], 2, &criterion).unwrap();
        assert!(max_abs_error(&x, &[1., -2., -3., 3.]) <= 1e-14);
    }
}

#[test]
fn a_factor_that_does_not_contract_is_refused_under_each_criterion() {
    // A factor of 3 A for A: each step only removes 1/3 of the error, too slow for 3 (resp. 2) steps.
    let n = 5;
    let a = tridiagonal(n, 1.0);
    let mut far = a.clone();
    far.values_mut().iter_mut().for_each(|v| *v *= 3.0);
    let held = factor(&far);
    let b = a.matvec(&vec![1.0; n]).unwrap();
    let tight = BackwardErrorOptions {
        residual_rtol: 1e-12,
        move_rtol: 1e-12,
        ..BackwardErrorOptions::default()
    };
    let err =
        refine_columns(&a, &held, &b, 1, &RefinementCriterion::BackwardError(tight)).unwrap_err();
    assert!(
        matches!(&err, RefinementError::BackwardError { moves, .. } if moves.len() == 4),
        "{err}"
    );
    let short = StepSizeOptions {
        max_steps: 2,
        ..StepSizeOptions::default()
    };
    let err = refine_columns(&a, &held, &b, 1, &RefinementCriterion::StepSize(short)).unwrap_err();
    assert!(
        matches!(err, RefinementError::StepSize { max_steps: 2, .. }),
        "{err}"
    );
    assert!(matches!(
        refine_columns(&a, &held, &b, 2, &RefinementCriterion::StepSize(short)),
        Err(RefinementError::Shape(_))
    ));
}
