//! `numerics::dense::expm::expm` verified against `scipy.linalg.expm` (`SciPy` 1.18.1 over its bundled `OpenBLAS`,
//! SKYLAKEX) on `fixtures/expm_scipy_*.jsonl` (four cards by size): matrix sizes 2..33, every Pade degree, dense and triangular, stiff,
//! nilpotent, and held-march matrices.
//!
//! Within `MAX_N` (16) every fixture -- dense, triangular and diagonal alike -- is checked entrywise 0 ulp, bit for
//! bit, on every platform: the dense path is IEEE-754 arithmetic alone and the triangular/diagonal paths' scalar
//! exponentials are `numerics::elementary::exp`, correctly rounded. Past `MAX_N` the gate is `PAST_MAX_N_REL` (`1e-12`).
//!
//! Provenance: the rows were written by `SciPy` 1.18.1 on the Windows reference box, whose ucrt `exp` misrounds three
//! arguments of the triangular recompute by one ulp (`exp(2.1056642732517634)` +1, `exp(-0.13465216812699266)` +1,
//! `exp(-35.45465758434305)` -1; `fixtures/exp_correctly_rounded.jsonl` holds the correctly rounded values). The three
//! rows they reach -- `upper n=10`, `stiff n=10 h=0.001`, `bidiagonal n=12` -- were then corrected to what the same
//! `SciPy` computes over a correctly rounded `exp` (as on glibc): exactly those rows' `e`, from this crate's `expm`,
//! and no other row moved. Regenerating from scratch means `SciPy` 1.18.1 over the same `OpenBLAS` on a host whose
//! `exp` is correctly rounded.

use numerics::dense::expm::{expm, MAX_N};

/// Past `MAX_N`, the largest entry error relative to the exponential's largest entry (measured 4..512 ulp on 20..33).
const PAST_MAX_N_REL: f64 = 1e-12;

struct Case {
    name: String,
    n: usize,
    a: Vec<f64>,
    e: Vec<f64>,
}

fn bits(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .expect("a hex list")
        .iter()
        .map(|h| f64::from_bits(u64::from_str_radix(h.as_str().expect("hex"), 16).expect("a u64")))
        .collect()
}

fn cases() -> Vec<Case> {
    let cards = [
        include_str!("fixtures/expm_scipy_n2_11.jsonl"),
        include_str!("fixtures/expm_scipy_n12_16.jsonl"),
        include_str!("fixtures/expm_scipy_n20_28.jsonl"),
        include_str!("fixtures/expm_scipy_n32_33.jsonl"),
    ];
    let rows: Vec<serde_json::Value> = cards
        .iter()
        .flat_map(|card| card.lines())
        .map(|line| serde_json::from_str(line).expect("one fixture row per line"))
        .collect();
    rows.iter()
        .map(|r| Case {
            name: r["name"].as_str().expect("name").to_owned(),
            n: usize::try_from(r["n"].as_u64().expect("n")).expect("n"),
            a: bits(&r["a"]),
            e: bits(&r["e"]),
        })
        .collect()
}

/// True when `a` (`n x n` row-major) is upper triangular, lower triangular, or diagonal, matching the
/// re-exponentiation dispatch in `numerics::dense::expm`.
fn is_triangular(a: &[f64], n: usize) -> bool {
    let mut has_lower = false;
    let mut has_upper = false;
    for i in 0..n {
        for j in 0..n {
            if a[i * n + j] != 0.0 {
                if i > j {
                    has_lower = true;
                } else if j > i {
                    has_upper = true;
                }
            }
        }
    }
    !has_lower || !has_upper
}

fn check_bit_exact(name: &str, got: &[f64], expected: &[f64]) -> Option<String> {
    let worst = got
        .iter()
        .zip(expected)
        .map(|(x, y)| x.to_bits().abs_diff(y.to_bits()))
        .max()
        .unwrap_or(0);
    if worst == 0 {
        return None;
    }
    let k = got
        .iter()
        .zip(expected)
        .position(|(x, y)| x.to_bits() != y.to_bits())
        .unwrap_or(0);
    Some(format!(
        "{name}: {worst} ulp (first at {k}: {:e} vs {:e})",
        got[k], expected[k]
    ))
}

#[derive(Clone, Copy)]
enum Perturbation {
    None,
    OneUlpFirstEntry,
    DiagonalShift(f64),
}

fn misses(perturbation: Perturbation) -> Vec<String> {
    let mut out = Vec::new();
    for c in cases() {
        let mut a = c.a.clone();
        match perturbation {
            Perturbation::None => {}
            Perturbation::OneUlpFirstEntry => {
                a[0] = f64::from_bits(a[0].to_bits() + 1);
            }
            Perturbation::DiagonalShift(delta) => {
                for i in 0..c.n {
                    a[i * c.n + i] += delta;
                }
            }
        }
        if c.n > MAX_N {
            // Past the measured identity the same transcription runs and matches SciPy to round-off, not to the bit:
            // every entry within `PAST_MAX_N_REL` of the matrix's largest (dimensionless, as the exponential is).
            let got = expm(&a, c.n).expect("an exponential past MAX_N");
            let scale = c.e.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&c.e)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            if !matches!(
                worst.partial_cmp(&(PAST_MAX_N_REL * scale)),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ) {
                out.push(format!(
                    "{}: past MAX_N off by {worst:e} of {scale:e} (bound {PAST_MAX_N_REL:e})",
                    c.name
                ));
            }
            continue;
        }
        let got = expm(&a, c.n).expect("an exponential");
        if let Some(miss) = check_bit_exact(&c.name, &got, &c.e) {
            out.push(miss);
        }
    }
    out
}

#[test]
fn every_fixture_exponential_within_max_n_is_scipys_bit_for_bit() {
    let m = misses(Perturbation::None);
    assert!(m.is_empty(), "{} misses: {}", m.len(), m.join("; "));
}

#[test]
fn planted_past_max_n_a_relative_move_of_1e_10_is_seen() {
    let past: Vec<Case> = cases().into_iter().filter(|c| c.n > MAX_N).collect();
    assert!(!past.is_empty(), "the fixture carries sizes past MAX_N");
    for c in past {
        let got = expm(&c.a, c.n).expect("an exponential past MAX_N");
        let scale = c.e.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&c.e)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y * (1.0 + 1e-10)).abs()));
        assert!(
            worst > PAST_MAX_N_REL * scale,
            "{}: a 1e-10 move passes",
            c.name
        );
    }
}

#[test]
fn planted_a_triangular_diagonal_shift_is_seen() {
    // `A + delta I` stays triangular and scales `exp(A)` by `e^delta`: `delta = 1e-12` moves every entry by ~4500 ulp,
    // so the bit gate reports every triangular and diagonal row within `MAX_N`.
    let expected: Vec<String> = cases()
        .into_iter()
        .filter(|c| c.n <= MAX_N && is_triangular(&c.a, c.n))
        .map(|c| c.name)
        .collect();
    assert!(
        !expected.is_empty(),
        "the fixture carries triangular rows within MAX_N"
    );
    let reported = misses(Perturbation::DiagonalShift(1e-12));
    for name in &expected {
        let prefix = format!("{name}:");
        assert!(
            reported.iter().any(|line| line.starts_with(&prefix)),
            "{name}: a 1e-12 diagonal shift passed the bit gate"
        );
    }
}

#[test]
fn planted_a_one_ulp_input_move_is_seen() {
    let moved = misses(Perturbation::OneUlpFirstEntry);
    let dense = moved
        .iter()
        .filter(|m| m.starts_with("dense") && !m.contains("past MAX_N"))
        .count();
    // 8 sizes x 10 scales of dense matrices are transcribed; a one-ulp entry moves half of them (40 measured)
    assert!(dense >= 30, "{dense}: {}", moved.join("; "));
}
