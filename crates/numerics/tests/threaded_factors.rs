//! The threaded factorizations are a SELECTABLE option beside the serial default: the serial default stays bit for
//! bit what it was, a threaded factor equals it to rounding and meets the same analytic references, and a thread
//! count of 0 is refused by name.

// Test fixtures: indices and counts are small, so every cast is exact.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use numerics::dense::{CholeskyError, CholeskyOptions, DenseCholesky, DenseLu};
use numerics::linear::direct::{DirectFactorization, FactorKind};
use numerics::parallel::{Parallelism, ParallelismError};
use numerics::sparse::{Coo, Csr};

/// A 2-D 5-point operator on a `side x side` grid; `skew` adds a convection term (nonsymmetric -> LU).
fn grid(side: usize, skew: f64) -> Csr {
    let n = side * side;
    let mut coo = Coo::new(n, n);
    let idx = |r: usize, c: usize| (r * side + c) as u32;
    for r in 0..side {
        for c in 0..side {
            let k = idx(r, c);
            coo.push(k, k, 4.0 + ((r * 31 + c * 17) % 7) as f64 * 0.01)
                .unwrap();
            if r > 0 {
                coo.push(k, idx(r - 1, c), -1.0 - skew).unwrap();
            }
            if r + 1 < side {
                coo.push(k, idx(r + 1, c), -1.0 + skew).unwrap();
            }
            if c > 0 {
                coo.push(k, idx(r, c - 1), -1.0).unwrap();
            }
            if c + 1 < side {
                coo.push(k, idx(r, c + 1), -1.0).unwrap();
            }
        }
    }
    coo.to_csr().unwrap()
}

/// A manufactured solution and its right-hand side `b = A x*`.
fn manufactured(a: &Csr) -> (Vec<f64>, Vec<f64>) {
    let n = a.shape().0;
    let x: Vec<f64> = (0..n)
        .map(|i| ((i * 7919) % 1009) as f64 / 1009.0 - 0.5)
        .collect();
    (x.clone(), a.matvec(&x).unwrap())
}

fn max_rel(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    got.iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

#[test]
fn a_thread_count_of_zero_is_refused_by_name() {
    let err = Parallelism::threads(0).unwrap_err();
    assert_eq!(err, ParallelismError::ZeroThreads);
    assert!(err.to_string().contains("thread count of 0"), "{err}");
    assert_eq!(Parallelism::threads(3).unwrap().thread_count(), 3);
    assert_eq!(Parallelism::Serial.thread_count(), 1);
}

#[test]
fn the_serial_option_is_bit_identical_to_the_default_sparse_factorization() {
    for skew in [0.0, 0.3] {
        let a = grid(40, skew);
        let (_, b) = manufactured(&a);
        let default = DirectFactorization::new(&a).unwrap().solve(&a, &b).unwrap();
        let serial = DirectFactorization::with_parallelism(&a, Parallelism::Serial)
            .unwrap()
            .solve(&a, &b)
            .unwrap();
        assert!(default
            .iter()
            .zip(&serial)
            .all(|(d, s)| d.to_bits() == s.to_bits()));
    }
}

#[test]
fn a_threaded_sparse_factorization_equals_the_serial_one_and_the_manufactured_solution() {
    // skew 0: exactly symmetric SPD -> Cholesky; skew 0.3: nonsymmetric -> LU. Large enough for faer to split work.
    for (skew, kind) in [(0.0, FactorKind::Cholesky), (0.3, FactorKind::Lu)] {
        let a = grid(150, skew);
        let (x_star, b) = manufactured(&a);
        let mut serial = DirectFactorization::new(&a).unwrap();
        let reference = serial.solve(&a, &b).unwrap();
        assert_eq!(serial.kind(), Some(kind));
        for threads in [1, 2, 4] {
            let mut f =
                DirectFactorization::with_parallelism(&a, Parallelism::threads(threads).unwrap())
                    .unwrap();
            let x = f.solve(&a, &b).unwrap();
            assert_eq!(f.kind(), Some(kind));
            let vs_serial = max_rel(&x, &reference);
            let vs_exact = max_rel(&x, &x_star);
            assert!(
                vs_serial < 1e-12,
                "{kind:?} at {threads} threads: {vs_serial:e} from serial"
            );
            assert!(
                vs_exact < 1e-10,
                "{kind:?} at {threads} threads: {vs_exact:e} from x*"
            );
        }
    }
}

/// A dense, diagonally weighted but pivot-forcing `n x n` row-major matrix.
fn dense_general(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|q| {
            let (i, j) = (q / n, q % n);
            let v = (((i * 131 + j * 71) % 997) as f64) / 997.0 - 0.5;
            if i == j {
                v + 0.1
            } else {
                v
            }
        })
        .collect()
}

fn dense_spd(n: usize) -> Vec<f64> {
    let g = dense_general(n);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (0..n).map(|k| g[i * n + k] * g[j * n + k]).sum::<f64>();
        }
        a[i * n + i] += n as f64;
    }
    a
}

fn dense_matvec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    a.chunks_exact(n)
        .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

#[test]
fn a_threaded_dense_lu_equals_the_serial_one_and_the_manufactured_solution() {
    let n = 600;
    let a = dense_general(n);
    let x_star: Vec<f64> = (0..n).map(|i| (i % 13) as f64 - 6.0).collect();
    let b = dense_matvec(&a, n, &x_star);
    let reference = DenseLu::factor(&a, n).unwrap().solve(&b);
    let serial = DenseLu::factor_with(&a, n, &Parallelism::Serial)
        .unwrap()
        .solve(&b);
    assert!(reference
        .iter()
        .zip(&serial)
        .all(|(r, s)| r.to_bits() == s.to_bits()));
    // This matrix is not well conditioned: the serial transcription itself lands ~1e-9 from x*, so the threaded
    // factor is held to the serial factor's own forward error (x10), not to an absolute bound.
    let serial_error = max_rel(&reference, &x_star);
    assert!(serial_error < 1e-8, "serial vs x*: {serial_error:e}");
    for threads in [1, 2, 4] {
        let x = DenseLu::factor_with(&a, n, &Parallelism::threads(threads).unwrap())
            .unwrap()
            .solve(&b);
        assert!(
            max_rel(&x, &reference) < 1e-8,
            "{threads} threads vs serial: {:e}",
            max_rel(&x, &reference)
        );
        assert!(
            max_rel(&x, &x_star) <= 10.0 * serial_error.max(1e-13),
            "{threads} threads vs x*: {:e} (serial {serial_error:e})",
            max_rel(&x, &x_star)
        );
    }
}

#[test]
fn a_threaded_dense_lu_refuses_a_singular_matrix() {
    let a = [1.0, 2.0, 2.0, 4.0];
    assert!(DenseLu::factor_with(&a, 2, &Parallelism::threads(2).unwrap()).is_none());
}

#[test]
// Mathematical notation of the Cholesky factor `A = L L^T`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn a_threaded_dense_cholesky_reproduces_the_known_factor_and_the_serial_one() {
    let spd = [4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0];
    let two = Parallelism::threads(2).unwrap();
    let c = DenseCholesky::factor_with(&spd, 3, CholeskyOptions::default(), &two).unwrap();
    let known = [2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0];
    assert!(max_rel(c.lower(), &known) < 1e-14, "{:?}", c.lower());

    let n = 500;
    let a = dense_spd(n);
    let x_star: Vec<f64> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
    let b = dense_matvec(&a, n, &x_star);
    let reference = DenseCholesky::factor(&a, n, CholeskyOptions::default())
        .unwrap()
        .solve(&b);
    for threads in [1, 2, 4] {
        let par = Parallelism::threads(threads).unwrap();
        let x = DenseCholesky::factor_with(&a, n, CholeskyOptions::default(), &par)
            .unwrap()
            .solve(&b);
        assert!(
            max_rel(&x, &reference) < 1e-12,
            "{threads} threads vs serial"
        );
        assert!(max_rel(&x, &x_star) < 1e-11, "{threads} threads vs x*");
    }
}

#[test]
fn a_threaded_dense_cholesky_refuses_an_indefinite_matrix_at_its_column() {
    let indefinite = [1.0, 0.0, 0.0, -1.0];
    let err = DenseCholesky::factor_with(
        &indefinite,
        2,
        CholeskyOptions::default(),
        &Parallelism::threads(2).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, CholeskyError::NotPositiveDefinite { column: 1, .. }),
        "{err:?}"
    );
}
