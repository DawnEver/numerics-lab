//! The L-BFGS pair memory (one model in two forms) and the minimizer against analytic minima.

use super::{minimize, Controls, Error, LbfgsMemory, Stop};
use crate::nonlinear::line_search::WolfeFailure;
use crate::nonlinear::secant::SecantPair;
use std::convert::Infallible;

const N: usize = 6;

/// A fixed SPD matrix (a tridiagonal Laplacian plus a ramp on its diagonal).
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

fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(p, q)| p * q).sum())
        .collect()
}

/// A deterministic, well-spread sequence of steps.
fn step(k: usize) -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    (0..N)
        .map(|i| ((k * N + i) as f64 * 0.7 + 0.3).sin())
        .collect()
}

fn filled(count: usize, size: usize) -> LbfgsMemory {
    let a = spd();
    let mut memory = LbfgsMemory::new(size).unwrap();
    for k in 0..count {
        let s = step(k);
        assert!(memory.push(&s, &matvec(&a, &s)).unwrap());
    }
    memory
}

/// The textbook direct BFGS chain from `theta I` through the kept pairs: the reference.
fn dense_chain(memory: &LbfgsMemory) -> Vec<f64> {
    let mut b = vec![0.0; N * N];
    for i in 0..N {
        b[i * N + i] = 1.0 / memory.gamma();
    }
    for pair in memory.pairs() {
        let bs = matvec(&b, &pair.s);
        let sbs: f64 = pair.s.iter().zip(&bs).map(|(p, q)| p * q).sum();
        let ys: f64 = pair.y.iter().zip(&pair.s).map(|(p, q)| p * q).sum();
        for r in 0..N {
            for c in 0..N {
                b[r * N + c] += pair.y[r] * pair.y[c] / ys - bs[r] * bs[c] / sbs;
            }
        }
    }
    b
}

fn expanded(memory: &LbfgsMemory) -> Vec<f64> {
    let f = memory.compact_factors().unwrap();
    let mut b = vec![0.0; N * N];
    for r in 0..N {
        for c in 0..N {
            let mut wmw = 0.0;
            for i in 0..f.columns {
                for j in 0..f.columns {
                    wmw += f.w[r * f.columns + i] * f.m[i * f.columns + j] * f.w[c * f.columns + j];
                }
            }
            b[r * N + c] = if r == c { f.theta } else { 0.0 } - wmw;
        }
    }
    b
}

fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.iter()
        .zip(b)
        .all(|(p, q)| (p - q).abs() <= tol * (1.0 + q.abs()))
}

#[test]
fn the_compact_form_is_the_dense_bfgs_chain() {
    for (count, size) in [(1, 5), (4, 5), (9, 5)] {
        let memory = filled(count, size);
        assert_eq!(memory.pairs().len(), count.min(size));
        assert!(close(&expanded(&memory), &dense_chain(&memory), 1e-10));
    }
}

#[test]
fn the_two_loop_inverts_the_compact_form() {
    let memory = filled(4, 5);
    let q = step(17);
    let back = memory
        .inverse_apply(&matvec(&expanded(&memory), &q))
        .unwrap();
    assert!(close(&back, &q, 1e-9));
}

#[test]
fn a_non_positive_curvature_pair_is_skipped_and_gamma_follows_the_newest_kept() {
    let mut memory = filled(2, 5);
    let newest = memory.pairs()[1].clone();
    let ys: f64 = newest.s.iter().zip(&newest.y).map(|(p, q)| p * q).sum();
    let yy: f64 = newest.y.iter().map(|q| q * q).sum();
    assert_eq!(memory.gamma(), ys / yy);
    let s = step(9);
    let minus: Vec<f64> = s.iter().map(|v| -v).collect();
    assert!(!memory.push(&s, &minus).unwrap());
    assert_eq!(memory.pairs().len(), 2);
    assert_eq!(memory.pairs()[1], newest);
    memory.clear();
    assert_eq!(memory.pairs(), &[] as &[SecantPair]);
    assert_eq!(memory.gamma().to_bits(), 1.0_f64.to_bits());
    let f = memory.compact_factors().unwrap();
    assert_eq!((f.theta, f.n, f.columns), (1.0, N, 0));
}

#[test]
fn a_curvature_that_is_roundoff_against_y_is_rejected() {
    let mut memory = filled(3, 5);
    let reference = expanded(&memory);
    // s.y ~ 1e-18: far above SECANT_FLOOR, below CURVATURE_EPS |y|^2.
    let mut s = vec![0.0; N];
    let mut y = vec![0.0; N];
    s[0] = 1e-12;
    y[0] = 1e-6;
    y[1] = 1.0;
    assert!(!memory.push(&s, &y).unwrap());
    assert_eq!(expanded(&memory), reference);
}

#[test]
fn a_singular_middle_matrix_is_named_with_its_door() {
    let mut memory = filled(2, 5);
    let newest = memory.pairs()[1].clone();
    // A zero step: a null row and column of the middle matrix, planted past push's own filter.
    memory.pairs.push(SecantPair {
        s: vec![0.0; N],
        y: newest.y,
        rho: newest.rho,
    });
    let singular = memory.compact_factors().unwrap_err();
    assert_eq!(singular.order, 6);
    assert!(singular.to_string().contains("clear() the memory"));
}

#[test]
fn a_memory_of_no_pairs_and_a_vector_of_another_dimension_are_refused() {
    assert!(LbfgsMemory::new(0)
        .unwrap_err()
        .to_string()
        .contains("memory >= 1"));
    let mut memory = filled(1, 3);
    assert_eq!(memory.push(&[1.0], &[1.0]).unwrap_err().expected, N);
    assert_eq!(memory.push(&[1.0; N], &[1.0]).unwrap_err().what, "y");
    assert_eq!(memory.inverse_apply(&[1.0]).unwrap_err().what, "q");
}

// The textbook notation of the Rosenbrock function and its gradient.
#[allow(clippy::unnecessary_wraps, clippy::many_single_char_names)]
fn rosen(x: &[f64]) -> Result<(f64, Vec<f64>), Infallible> {
    let mut f = 0.0;
    let mut g = vec![0.0; x.len()];
    for i in 0..x.len() - 1 {
        let (a, b) = (1.0 - x[i], x[i + 1] - x[i] * x[i]);
        f += a * a + 100.0 * b * b;
        g[i] += -2.0 * a - 400.0 * x[i] * b;
        g[i + 1] += 200.0 * b;
    }
    Ok((f, g))
}

/// `0.5 sum k (x_k - 1/k)^2`, written about its minimizer `x_k = 1/k` so `f* = 0` exactly.
#[allow(clippy::unnecessary_wraps)]
fn quadratic(x: &[f64]) -> Result<(f64, Vec<f64>), Infallible> {
    #[allow(clippy::cast_precision_loss)]
    let k = |i: usize| (i + 1) as f64;
    let g: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| k(i) * (v - 1.0 / k(i)))
        .collect();
    let f = 0.5
        * x.iter()
            .zip(&g)
            .enumerate()
            .map(|(i, (v, gi))| (v - 1.0 / k(i)) * gi)
            .sum::<f64>();
    Ok((f, g))
}

fn controls(rtol: f64, atol: f64) -> Controls {
    Controls {
        rtol,
        atol,
        ..Controls::default()
    }
}

#[test]
fn the_minimum_is_the_analytic_one() {
    for x0 in [vec![-1.2, 1.0], vec![-0.5; 5]] {
        let found = minimize(x0, controls(0.0, 1e-10), rosen).unwrap();
        assert_eq!(found.stop, Stop::Atol);
        assert!(found.point.iter().all(|v| (v - 1.0).abs() <= 1e-6));
        assert!(found.value <= 1e-12);
        assert!(found.evaluations > found.iterations);
    }
    let found = minimize(vec![1.0; 6], controls(0.0, 1e-10), quadratic).unwrap();
    assert_eq!(found.stop, Stop::Atol);
    #[allow(clippy::cast_precision_loss)]
    let exact = found
        .point
        .iter()
        .enumerate()
        .all(|(i, v)| (v - 1.0 / (i + 1) as f64).abs() <= 1e-9);
    assert!(exact);
}

#[test]
fn the_stop_is_rtol_of_the_first_gradient_or_atol() {
    let x0 = vec![-1.2, 1.0];
    let g0 = rosen(&x0)
        .unwrap()
        .1
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let relative = minimize(x0.clone(), controls(1e-3, 0.0), rosen).unwrap();
    assert_eq!(relative.stop, Stop::Rtol);
    assert!(relative.gradient.iter().all(|v| v.abs() <= 1e-3 * g0));
    let absolute = minimize(x0, controls(0.0, 1e-6), rosen).unwrap();
    assert_eq!(absolute.stop, Stop::Atol);
    assert!(absolute.gradient.iter().all(|v| v.abs() <= 1e-6));
    assert!(absolute.iterations > relative.iterations);
}

#[test]
fn a_wrong_gradient_is_never_reported_converged() {
    let lying = |x: &[f64]| {
        let (f, g) = rosen(x).unwrap();
        Ok::<_, Infallible>((f, g.iter().map(|v| -v).collect()))
    };
    let found = minimize(vec![-1.2, 1.0], controls(1e-8, 0.0), lying).unwrap();
    assert!(!found.stop.converged());
    assert!(matches!(
        found.stop,
        Stop::LineSearchFailed(WolfeFailure::Budget { .. })
    ));
    assert_eq!(found.stop.reason(), "line search failed");
}

#[test]
fn the_iteration_budget_is_named() {
    let found = minimize(
        vec![-1.2, 1.0],
        Controls {
            max_iterations: 3,
            ..Controls::default()
        },
        rosen,
    )
    .unwrap();
    assert_eq!((found.stop, found.iterations), (Stop::IterationLimit, 3));
    assert_eq!(found.stop.reason(), "max_iter");
}

#[test]
fn settings_shapes_and_refusals_are_named() {
    let empty = Controls {
        memory: 0,
        ..Controls::default()
    };
    assert!(matches!(
        minimize(vec![0.0; 2], empty, rosen),
        Err(Error::EmptyMemory(_))
    ));
    for (rtol, atol) in [(0.0, 0.0), (-1.0, 1.0), (f64::NAN, 1.0)] {
        let refused = minimize(vec![0.0; 2], controls(rtol, atol), rosen).unwrap_err();
        assert!(refused.to_string().contains("rtol and atol"));
    }
    let short = |_: &[f64]| Ok::<_, Infallible>((0.0, vec![1.0]));
    let refused = minimize(vec![0.0; 2], Controls::default(), short).unwrap_err();
    assert!(matches!(
        refused,
        Error::WrongShape {
            expected: 2,
            got: 1
        }
    ));
    let failing = |_: &[f64]| Err::<(f64, Vec<f64>), _>("no value here");
    let refused = minimize(vec![0.0; 2], Controls::default(), failing).unwrap_err();
    assert!(matches!(refused, Error::Evaluation("no value here")));
}
