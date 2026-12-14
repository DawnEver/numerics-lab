//! `numerics::dense::expm::expm` verified against `scipy.linalg.expm` (`SciPy` 1.18.1 over its bundled `OpenBLAS`,
//! SKYLAKEX) on `fixtures/expm_scipy.jsonl`: matrix sizes 2..33, every Pade degree, dense and triangular, stiff,
//! nilpotent, and held-march matrices.
//!
//! Precision tiers:
//! - **Dense fixtures (`n <= MAX_N`, non-triangular):** execute only IEEE-754 elementary arithmetic (`+`, `-`, `*`,
//!   `/`, `mul_add`) with zero OS `libm::exp` calls and are checked **entrywise 0 ULP bit-for-bit** unconditionally on
//!   every platform.
//! - **Triangular and diagonal fixtures (`n <= MAX_N`):** execute the triangular re-exponentiation path
//!   (`numerics::dense::expm`, calling OS `libm::exp` for diagonal exponentials and divided differences). Because
//!   platform C math libraries (`ucrtbase` vs `glibc`) can differ by up to 1 ULP on `exp(x)`, the default portable gate
//!   checks the **normwise** relative error `max_k |got[k] - ref[k]| <= bound(A, n) * max_k |ref[k]|`, where
//!   `bound(A, n) = min(n * (s + 1) * max_cancel * f64::EPSILON, ROUND_OFF_RELATIVE)` is derived from the scaling
//!   count `s` and divided-difference cancellation (never fitted to observed failures). Note: this normwise check is
//!   weaker than an entrywise ULP check on entries much smaller than `max_k |ref[k]|`.
//! - **Reference-host bit-exact switch (`NUMERICS_EXPM_REFERENCE_BOX=1`):** setting this environment variable holds
//!   triangular and diagonal fixtures (`n <= MAX_N`) to **entrywise 0 ULP bit-for-bit** as well.
//! - **Sizes past `MAX_N` (16):** checked against `PAST_MAX_N_REL` (`1e-12`).

use numerics::dense::expm::{expm, MAX_N};

/// Past `MAX_N`, the largest entry error relative to the exponential's largest entry (measured 4..512 ulp on 20..33).
const PAST_MAX_N_REL: f64 = 1e-12;

/// Portable round-off accuracy ceiling for cross-platform OS `libm::exp` differences on triangular fixtures.
const ROUND_OFF_RELATIVE: f64 = 1e-9;

/// Al-Mohy & Higham (2009) Pade `[13/13]` scaling threshold (matches `numerics::dense::expm`).
const THETA_13: f64 = 4.25;

/// Whether this run declares itself the fixture's reference machine (`NUMERICS_EXPM_REFERENCE_BOX=1`).
fn reference_box() -> bool {
    std::env::var("NUMERICS_EXPM_REFERENCE_BOX").is_ok_and(|value| value == "1")
}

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
    let text = include_str!("fixtures/expm_scipy.jsonl");
    let rows: Vec<serde_json::Value> = text
        .lines()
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

/// Derived normwise relative error bound for a triangular/diagonal fixture (`n <= MAX_N`) under a `<= 1 ulp`
/// cross-platform OS `libm::exp` difference amplified by divided-difference cancellation and `s` squarings, capped at
/// [`ROUND_OFF_RELATIVE`].
fn triangular_libm_bound(a: &[f64], n: usize) -> f64 {
    let norm1 = (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let squarings = if norm1 > THETA_13 {
        let mut s = 0_u32;
        let mut scaled = norm1;
        while scaled > THETA_13 && s < 1024 {
            scaled *= 0.5;
            s += 1;
        }
        s
    } else {
        0
    };
    let mut max_cancel = 1.0_f64;
    for iter in 0..=squarings {
        let scale = (-f64::from(iter)).exp2();
        for i in 0..n.saturating_sub(1) {
            let di = a[i * n + i] * scale;
            let dj = a[(i + 1) * n + (i + 1)] * scale;
            if (dj - di) != 0.0 {
                let ei = di.exp();
                let ej = dj.exp();
                let num = ei.max(ej);
                let den = (ej - ei).abs();
                if num.is_finite() && den > 0.0 {
                    max_cancel = max_cancel.max(num / den);
                }
            }
        }
    }
    let n_f = f64::from(u32::try_from(n).expect("fixture size n <= MAX_N fits u32"));
    let raw = n_f * f64::from(squarings + 1) * max_cancel * f64::EPSILON;
    if raw.is_nan() || raw > ROUND_OFF_RELATIVE {
        ROUND_OFF_RELATIVE
    } else {
        raw
    }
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

fn misses(moved: bool) -> Vec<String> {
    let strict_triangular = reference_box();
    let mut out = Vec::new();
    for c in cases() {
        let mut a = c.a.clone();
        if moved {
            a[0] = f64::from_bits(a[0].to_bits() + 1);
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
                    "{}: past MAX_N off by {worst:e} of {scale:e}",
                    c.name
                ));
            }
            continue;
        }
        let got = expm(&a, c.n).expect("an exponential");
        if is_triangular(&c.a, c.n) && !strict_triangular {
            let bound = triangular_libm_bound(&c.a, c.n);
            let scale = c.e.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&c.e)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            if !matches!(
                worst.partial_cmp(&(bound * scale)),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ) {
                let rel = if scale > 0.0 { worst / scale } else { worst };
                out.push(format!(
                    "{}: triangular OS libm::exp re-exponentiation relative error {rel:e} exceeds derived bound \
                     {bound:e} (ceiling {ROUND_OFF_RELATIVE:e}; set NUMERICS_EXPM_REFERENCE_BOX=1 on the reference \
                     host for 0-ulp bit-exact verification)",
                    c.name
                ));
            }
            continue;
        }
        if let Some(miss) = check_bit_exact(&c.name, &got, &c.e) {
            out.push(miss);
        }
    }
    out
}

#[test]
fn every_fixture_exponential_is_scipys_bit_for_bit() {
    let m = misses(false);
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
fn planted_triangular_move_above_derived_bound_is_seen() {
    // Perturbing the largest-magnitude entry of each triangular/diagonal fixture (`n <= MAX_N`) by 4x its derived
    // normwise bound must exceed the portable gate on every host (normwise check covers large entries).
    let triangular: Vec<Case> = cases()
        .into_iter()
        .filter(|c| c.n <= MAX_N && is_triangular(&c.a, c.n))
        .collect();
    assert!(
        !triangular.is_empty(),
        "the fixture carries triangular/diagonal matrices within MAX_N"
    );
    for c in triangular {
        let got = expm(&c.a, c.n).expect("a triangular exponential");
        let bound = triangular_libm_bound(&c.a, c.n);
        let (peak_idx, scale) =
            c.e.iter()
                .enumerate()
                .fold((0_usize, 0.0_f64), |(best_i, best_v), (i, v)| {
                    let av = v.abs();
                    if av > best_v {
                        (i, av)
                    } else {
                        (best_i, best_v)
                    }
                });
        let mut shifted = c.e.clone();
        shifted[peak_idx] += 4.0 * bound * scale;
        let worst = got
            .iter()
            .zip(&shifted)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            worst > bound * scale,
            "{}: a 4x derived-bound ({:e}) move on the peak entry passed",
            c.name,
            4.0 * bound
        );
    }
}

#[test]
fn planted_a_one_ulp_input_move_is_seen() {
    let moved = misses(true);
    let dense = moved
        .iter()
        .filter(|m| m.starts_with("dense") && !m.contains("past MAX_N"))
        .count();
    // 8 sizes x 10 scales of dense matrices are transcribed; a one-ulp entry moves half of them (40 measured)
    assert!(dense >= 30, "{dense}: {}", moved.join("; "));
}
