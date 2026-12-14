//! Serial against threaded factorization wall times -- a MEASUREMENT, ignored by default; run it with
//! `--ignored --nocapture` on a quiet machine. Sparse: 2-D 5-point Poisson (SPD -> Cholesky), a 2-dof 9-point
//! elasticity-like SPD operator (Cholesky) and a convected Poisson (LU), 1e3..2e5 unknowns. Dense: LU and Cholesky,
//! n = 100..2000. Each cell is the median of `REPEATS` numeric refactorizations (the symbolic analysis is paid once,
//! as in a Newton loop) plus one solve.

// Test fixtures: indices and counts are small, so every cast is exact.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::time::Instant;

use numerics::dense::{CholeskyOptions, DenseCholesky, DenseLu};
use numerics::linear::direct::DirectFactorization;
use numerics::parallel::Parallelism;
use numerics::sparse::{Coo, Csr};

const REPEATS: usize = 3;
const THREADS: [usize; 5] = [1, 2, 4, 8, 16];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `dofs` unknowns per node on a `side x side` grid; `ring` 1 = 5-point, 2 = 9-point; `skew` makes it nonsymmetric.
fn operator(side: usize, dofs: usize, nine_point: bool, skew: f64) -> Csr {
    let n = side * side * dofs;
    let mut coo = Coo::new(n, n);
    let id = |r: usize, c: usize, d: usize| ((r * side + c) * dofs + d) as u32;
    for r in 0..side {
        for c in 0..side {
            for d in 0..dofs {
                let k = id(r, c, d);
                let diag = if nine_point {
                    8.0 + 0.4 * (dofs - 1) as f64
                } else {
                    4.0
                };
                coo.push(k, k, diag + 1e-3).unwrap();
                for (dr, dc) in [
                    (-1i64, 0i64),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (-1, 1),
                    (1, -1),
                    (1, 1),
                ] {
                    let corner = dr != 0 && dc != 0;
                    if corner && !nine_point {
                        continue;
                    }
                    let (rr, cc) = (r as i64 + dr, c as i64 + dc);
                    if rr < 0 || cc < 0 || rr >= side as i64 || cc >= side as i64 {
                        continue;
                    }
                    let (rr, cc) = (rr as usize, cc as usize);
                    let v = -1.0
                        + if dr == 1 {
                            skew
                        } else if dr == -1 {
                            -skew
                        } else {
                            0.0
                        };
                    coo.push(k, id(rr, cc, d), v).unwrap();
                    if corner && dofs == 2 {
                        // symmetric component coupling on the diagonal neighbors (sign by orientation)
                        coo.push(k, id(rr, cc, 1 - d), 0.1 * (dr * dc) as f64)
                            .unwrap();
                    }
                }
            }
        }
    }
    coo.to_csr().unwrap()
}

// Mathematical notation of the linear system `A x = b`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn time_sparse(a: &Csr, par: Parallelism) -> (f64, f64) {
    let n = a.shape().0;
    let b: Vec<f64> = (0..n)
        .map(|i| ((i * 7919) % 1009) as f64 / 1009.0 - 0.5)
        .collect();
    let mut f = DirectFactorization::with_parallelism(a, par).unwrap();
    f.refactor(a).unwrap(); // symbolic analysis paid here, once
    let factor = median(
        (0..REPEATS)
            .map(|_| {
                let t = Instant::now();
                f.refactor(a).unwrap();
                t.elapsed().as_secs_f64()
            })
            .collect(),
    );
    let solve = median(
        (0..REPEATS)
            .map(|_| {
                let mut x = b.clone();
                let t = Instant::now();
                f.solve_in_place(&mut x, 1).unwrap();
                t.elapsed().as_secs_f64()
            })
            .collect(),
    );
    (factor, solve)
}

fn row(label: &str, n: usize, times: &[(f64, f64)]) {
    let cells: Vec<String> = times
        .iter()
        .map(|(f, s)| format!("{:9.2}/{:7.2}", f * 1e3, s * 1e3))
        .collect();
    println!("| {label:<12} | {n:>7} | {} |", cells.join(" | "));
}

fn header(what: &str) {
    println!("\n{what}: factor/solve ms, median of {REPEATS}");
    let cols: Vec<String> = THREADS
        .iter()
        .map(|t| format!("{:>17}", format!("{t} threads")))
        .collect();
    println!(
        "| {:<12} | {:>7} | {:>17} | {} |",
        "case",
        "n",
        "serial",
        cols.join(" | ")
    );
}

#[test]
#[ignore = "a timing measurement, not a check: run with --ignored --nocapture"]
fn sparse_serial_against_threaded() {
    header("sparse direct");
    let pools: Vec<Parallelism> = THREADS
        .iter()
        .map(|&t| Parallelism::threads(t).unwrap())
        .collect();
    let cases: [(&str, usize, bool, f64); 3] = [
        ("poisson5", 1, false, 0.0),
        ("elastic9x2", 2, true, 0.0),
        ("convect5-LU", 1, false, 0.3),
    ];
    for (label, dofs, nine, skew) in cases {
        for target in [1_000usize, 10_000, 50_000, 100_000, 200_000] {
            let side = ((target / dofs) as f64).sqrt().round() as usize;
            let a = operator(side, dofs, nine, skew);
            let mut times = vec![time_sparse(&a, Parallelism::Serial)];
            times.extend(pools.iter().map(|p| time_sparse(&a, p.clone())));
            row(label, a.shape().0, &times);
        }
    }
}

fn dense_spd(n: usize) -> Vec<f64> {
    // diagonally dominant symmetric: SPD without an O(n^3) Gram product
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (((i * 131 + j * 131 + (i * j) % 7) % 997) as f64) / 997.0 - 0.5;
        }
    }
    for i in 0..n {
        for j in 0..i {
            a[i * n + j] = a[j * n + i];
        }
        a[i * n + i] = n as f64;
    }
    a
}

fn clock(f: impl Fn()) -> f64 {
    median(
        (0..REPEATS)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .collect(),
    )
}

#[test]
#[ignore = "a timing measurement, not a check: run with --ignored --nocapture"]
fn dense_serial_against_threaded() {
    let pools: Vec<Parallelism> = THREADS
        .iter()
        .map(|&t| Parallelism::threads(t).unwrap())
        .collect();
    println!("\ndense factor ms, median of {REPEATS}; serial = the bit-exact transcription, N threads = faer blocked");
    println!(
        "| kind     |    n |   serial | {} |",
        THREADS.map(|t| format!("{t:>4} threads")).join(" | ")
    );
    for n in [100usize, 250, 500, 1000, 2000] {
        let a = dense_spd(n);
        let mut lu = vec![clock(|| drop(DenseLu::factor(&a, n).unwrap()))];
        lu.extend(
            pools
                .iter()
                .map(|p| clock(|| drop(DenseLu::factor_with(&a, n, p).unwrap()))),
        );
        let o = CholeskyOptions::default();
        let mut ch = vec![clock(|| drop(DenseCholesky::factor(&a, n, o).unwrap()))];
        ch.extend(
            pools
                .iter()
                .map(|p| clock(|| drop(DenseCholesky::factor_with(&a, n, o, p).unwrap()))),
        );
        for (kind, t) in [("lu", lu), ("cholesky", ch)] {
            let cells: Vec<String> = t.iter().map(|s| format!("{:8.2}", s * 1e3)).collect();
            println!("| {kind:<8} | {n:>4} | {} |", cells.join(" | "));
        }
    }
}
