//! The secant updates against their defining equations: each keeps its secant equation, a symmetric
//! update stays exactly symmetric, and each skip rule skips with a planted control that does update.

use super::{
    bfgs_inverse_update, bfgs_update, broyden_apply, broyden_inverse_update, broyden_update,
    sr1_update, two_loop, DenseUpdateError, SecantPair, SECANT_FLOOR, SR1_SKIP,
};
use std::convert::Infallible;

const N: usize = 5;

/// A fixed SPD matrix: a tridiagonal Laplacian plus a ramp on its diagonal.
fn spd() -> Vec<f64> {
    let mut a = vec![0.0; N * N];
    for i in 0..N {
        #[allow(clippy::cast_precision_loss)]
        let ramp = i as f64;
        a[i * N + i] = 4.0 + ramp;
        if i + 1 < N {
            a[i * N + i + 1] = -1.0;
            a[(i + 1) * N + i] = -1.0;
        }
    }
    a
}

fn identity(scale: f64) -> Vec<f64> {
    (0..N * N)
        .map(|k| if k / N == k % N { scale } else { 0.0 })
        .collect()
}

fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(p, q)| p * q).sum())
        .collect()
}

fn matmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..N * N)
        .map(|k| (0..N).map(|m| a[(k / N) * N + m] * b[m * N + k % N]).sum())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

/// A deterministic, well-spread step.
fn step(k: usize) -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    (0..N)
        .map(|i| ((k * N + i) as f64 * 0.7 + 0.3).sin())
        .collect()
}

/// `(s, y = A s)`: a pair with positive curvature.
fn pair(k: usize) -> (Vec<f64>, Vec<f64>) {
    let s = step(k);
    let y = matvec(&spd(), &s);
    (s, y)
}

fn assert_close(got: &[f64], want: &[f64], tol: f64) {
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

fn assert_exactly_symmetric(m: &[f64]) {
    for i in 0..N {
        for j in 0..N {
            assert_eq!(m[i * N + j].to_bits(), m[j * N + i].to_bits(), "({i}, {j})");
        }
    }
}

/// Positive definite by an unpivoted Cholesky that meets no non-positive pivot.
fn positive_definite(m: &[f64]) -> bool {
    let mut l = [0.0; N * N];
    for j in 0..N {
        let d = m[j * N + j] - (0..j).map(|k| l[j * N + k] * l[j * N + k]).sum::<f64>();
        if d <= 0.0 {
            return false;
        }
        l[j * N + j] = d.sqrt();
        for i in j + 1..N {
            let o = m[i * N + j] - (0..j).map(|k| l[i * N + k] * l[j * N + k]).sum::<f64>();
            l[i * N + j] = o / l[j * N + j];
        }
    }
    true
}

#[test]
fn a_secant_pair_with_vanishing_curvature_is_skipped() {
    let (s, y) = pair(0);
    let kept = SecantPair::new(s.clone(), y.clone(), SECANT_FLOOR).expect("positive curvature");
    assert!((kept.rho - 1.0 / dot(&y, &s)).abs() <= f64::EPSILON * kept.rho.abs());
    let orthogonal = vec![s[1], -s[0], 0.0, 0.0, 0.0];
    assert!(SecantPair::new(s, orthogonal, SECANT_FLOOR).is_none());
}

#[test]
fn the_inverse_bfgs_update_keeps_the_secant_equation_and_exact_symmetry() {
    let (s, y) = pair(0);
    let h = bfgs_inverse_update(&identity(1.0), &s, &y, SECANT_FLOOR)
        .unwrap()
        .expect("positive curvature updates");
    assert_close(&matvec(&h, &y), &s, 1e-13);
    assert_exactly_symmetric(&h);
    assert!(positive_definite(&h));
}

#[test]
fn the_direct_and_inverse_bfgs_updates_are_inverses() {
    let (mut b, mut h) = (identity(1.0), identity(1.0));
    for k in 0..3 {
        let (s, y) = pair(k);
        b = bfgs_update(&b, &s, &y, SECANT_FLOOR, None)
            .unwrap()
            .unwrap();
        h = bfgs_inverse_update(&h, &s, &y, SECANT_FLOOR)
            .unwrap()
            .unwrap();
        assert_close(&matvec(&b, &s), &y, 1e-12);
        assert_exactly_symmetric(&b);
    }
    assert_close(&matmul(&b, &h), &identity(1.0), 1e-10);
}

#[test]
fn a_bfgs_pair_with_negative_curvature_is_skipped_unless_damped() {
    let s = vec![1.0; N];
    let y: Vec<f64> = s.iter().map(|v| -v).collect();
    assert_eq!(
        bfgs_inverse_update(&identity(1.0), &s, &y, SECANT_FLOOR),
        Ok(None)
    );
    assert_eq!(
        bfgs_update(&identity(1.0), &s, &y, SECANT_FLOOR, None),
        Ok(None)
    );
    // Planted control: the same pair with positive curvature does update.
    assert!(bfgs_inverse_update(&identity(1.0), &s, &s, SECANT_FLOOR)
        .unwrap()
        .is_some());
    // Powell's damping keeps the update: the damped curvature is theta s.B s, and B stays definite.
    let theta = 0.2;
    let b = bfgs_update(&identity(2.0), &s, &y, SECANT_FLOOR, Some(theta))
        .unwrap()
        .expect("a damped pair updates");
    let sbs = dot(&s, &matvec(&identity(2.0), &s));
    assert!((dot(&s, &matvec(&b, &s)) - theta * sbs).abs() <= 1e-12 * sbs);
    assert!(positive_definite(&b));
    // A pair already curved enough is not damped: the same update as undamped.
    let (s, y) = pair(1);
    assert_eq!(
        bfgs_update(&identity(1.0), &s, &y, SECANT_FLOOR, Some(theta)),
        bfgs_update(&identity(1.0), &s, &y, SECANT_FLOOR, None)
    );
}

#[test]
fn a_damping_floor_outside_the_unit_interval_is_refused() {
    let (s, y) = pair(0);
    for theta in [0.0, 1.0, -0.5, f64::NAN] {
        let refused = bfgs_update(&identity(1.0), &s, &y, SECANT_FLOOR, Some(theta));
        assert!(matches!(refused, Err(DenseUpdateError::DampingFloor(_))));
    }
}

#[test]
fn sr1_keeps_the_secant_equation_and_skips_a_vanishing_denominator() {
    let (s, y) = pair(0);
    let b = sr1_update(&identity(1.0), &s, &y, SR1_SKIP)
        .unwrap()
        .expect("a nondegenerate pair updates");
    assert_close(&matvec(&b, &s), &y, 1e-12);
    assert_exactly_symmetric(&b);
    // B s = y already: nothing to update.
    assert_eq!(sr1_update(&identity(1.0), &s, &s, SR1_SKIP), Ok(None));
}

#[test]
fn the_dense_broyden_update_is_the_matrix_free_one() {
    let a = spd();
    let mut h = identity(1.0);
    let mut updates = Vec::new();
    for k in 0..3 {
        let s = step(k);
        // An unsymmetric Jacobian: A plus a skew part.
        let y: Vec<f64> = matvec(&a, &s)
            .iter()
            .zip(&s)
            .enumerate()
            .map(|(i, (v, si))| v + if i % 2 == 0 { 0.5 * si } else { -0.5 * si })
            .collect();
        let h_y = broyden_apply(y.clone(), &updates);
        updates.push(broyden_update(&s, &h_y, SECANT_FLOOR).expect("nonvanishing"));
        h = broyden_inverse_update(&h, &s, &y, SECANT_FLOOR)
            .unwrap()
            .unwrap();
        assert_close(&matvec(&h, &y), &s, 1e-12);
    }
    for j in 0..N {
        let e: Vec<f64> = (0..N).map(|i| if i == j { 1.0 } else { 0.0 }).collect();
        let column: Vec<f64> = (0..N).map(|i| h[i * N + j]).collect();
        assert_close(&broyden_apply(e, &updates), &column, 1e-12);
    }
    assert!(broyden_update(&[1.0, 0.0], &[0.0, 1.0], SECANT_FLOOR).is_none());
}

#[test]
fn the_two_loop_equals_the_dense_inverse_bfgs_chain_from_the_same_h0() {
    let h0 = 0.5;
    let mut dense = identity(h0);
    let mut pairs = Vec::new();
    for k in 0..4 {
        let (s, y) = pair(k);
        dense = bfgs_inverse_update(&dense, &s, &y, SECANT_FLOOR)
            .unwrap()
            .unwrap();
        pairs.push(SecantPair::new(s, y, SECANT_FLOOR).unwrap());
    }
    let q = step(9);
    let scaled = |v: &[f64]| Ok::<_, Infallible>(v.iter().map(|x| h0 * x).collect());
    let matrix_free = two_loop(&q, &pairs, scaled).unwrap();
    assert_close(&matrix_free, &matvec(&dense, &q), 1e-12);
    // Planted control: dropping the oldest pair changes the answer.
    let short = two_loop(&q, &pairs[1..], scaled).unwrap();
    assert!(short
        .iter()
        .zip(matvec(&dense, &q))
        .any(|(a, b)| (a - b).abs() > 1e-6));
}

#[test]
fn a_model_of_the_wrong_order_is_refused_naming_it() {
    let (s, y) = pair(0);
    let refused = bfgs_inverse_update(&[1.0; 4], &s, &y, SECANT_FLOOR).unwrap_err();
    assert_eq!(
        refused,
        DenseUpdateError::Shape {
            what: "the model",
            expected: N * N,
            got: 4
        }
    );
    assert!(refused.to_string().contains("n x n"));
    let short = sr1_update(&identity(1.0), &s, &y[..2], SR1_SKIP).unwrap_err();
    assert!(matches!(short, DenseUpdateError::Shape { what: "y", .. }));
}
