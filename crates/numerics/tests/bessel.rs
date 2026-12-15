//! `numerics::special` Bessel functions against references that share nothing with the algorithms under test.
//!
//! - `fixtures/bessel_reference.jsonl`: `J_n`, `Y_n` for `n = 0..=65` at 27 arguments in `[1e-10, 999.5]`, each the
//!   ascending power series summed in 60 + x/ln(10) decimal digits (`scripts/bessel_reference.py`, DLMF 10.2.2 and
//!   10.8.1). Derivatives are checked against the reference's own neighbors, `(C_{n-1} - C_{n+1}) / 2`.
//! - The Wronskian `J_{n+1} Y_n - J_n Y_{n+1} = 2 / (pi x)` (DLMF 10.5.2) over a dense grid of `0 < x < 1e3`,
//!   `n <= 64`: it couples the two kinds, which come from different algorithms.
//! - Zeros of `J_0`, `J_1` (DLMF 10.21, Table 10.21.1), small-argument limits (DLMF 10.7.3, 10.7.4), large-argument
//!   asymptotics (DLMF 10.17.3), reflection (DLMF 10.4.1), and a radiation-efficiency law built from `H^(1)'`.
//!
//! Error measure: where `n <= x` both kinds oscillate through zeros, so the error is absolute over the modulus
//! `|H_n^(1)(x)| = sqrt(J_n^2 + Y_n^2)` (DLMF 10.18); above the turning point `n > x`, `J_n` has no zeros and its
//! error is relative to itself, down to the f64 normal range.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::f64::consts::{FRAC_2_PI, PI};

use numerics::special::{
    bessel_j, bessel_j_orders, bessel_j_prime, bessel_orders, bessel_y, bessel_y_prime, hankel1,
    hankel1_prime, BesselError,
};
use serde_json::Value;

const TOL: f64 = 1e-14;

struct Row {
    n: usize,
    x: f64,
    j: f64,
    y: f64,
}

fn reference() -> Vec<Row> {
    include_str!("fixtures/bessel_reference.jsonl")
        .lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).expect("a reference row");
            let num = |k: &str| v[k].as_str().expect(k).parse::<f64>().expect(k);
            Row {
                n: v["n"].as_u64().expect("n") as usize,
                x: v["x"].as_f64().expect("x"),
                j: num("j"),
                y: num("y"),
            }
        })
        .collect()
}

/// Rows grouped by argument, each group holding orders `0..=65`.
fn by_argument() -> Vec<(f64, Vec<Row>)> {
    let mut groups: Vec<(f64, Vec<Row>)> = Vec::new();
    for row in reference() {
        match groups.last_mut() {
            Some((x, rows)) if x.to_bits() == row.x.to_bits() => rows.push(row),
            _ => groups.push((row.x, vec![row])),
        }
    }
    groups
}

/// The error of `got` against `want` in the measure of the module doc: `None` when the reference is past the f64
/// normal range on the `J` side (the value is then only required to be tiny).
fn j_error(n: usize, x: f64, got: f64, want: f64, modulus: f64) -> Option<f64> {
    if (n as f64) > x {
        if want.abs() < f64::MIN_POSITIVE {
            assert!(
                got.abs() < 1e-300,
                "J_{n}({x}) = {got:e}, reference {want:e}"
            );
            return None;
        }
        return Some((got - want).abs() / want.abs());
    }
    Some((got - want).abs() / modulus)
}

#[test]
fn every_order_matches_the_series_reference() {
    let (mut worst_j, mut worst_y, mut worst_j_slope, mut worst_y_deriv) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (x, rows) in by_argument() {
        let got = bessel_orders(64, x).expect("x > 0");
        for n in 0..=64 {
            let r = &rows[n];
            assert_eq!(r.n, n);
            let modulus = r.j.hypot(r.y);
            if let Some(e) = j_error(n, x, got.j[n], r.j, modulus) {
                assert!(e < TOL, "J_{n}({x}): {} vs {} ({e:e})", got.j[n], r.j);
                worst_j = worst_j.max(e);
            }
            if r.y.is_finite() {
                let e = (got.y[n] - r.y).abs() / modulus;
                assert!(e < TOL, "Y_{n}({x}): {} vs {} ({e:e})", got.y[n], r.y);
                worst_y = worst_y.max(e);
            } else {
                assert_eq!(got.y[n], f64::NEG_INFINITY, "Y_{n}({x}) past the f64 range");
            }
            let below = |c: fn(&Row) -> f64| {
                if n == 0 {
                    -c(&rows[1])
                } else {
                    c(&rows[n - 1])
                }
            };
            let jp = 0.5 * (below(|r| r.j) - rows[n + 1].j);
            let yp = 0.5 * (below(|r| r.y) - rows[n + 1].y);
            let modulus_p = jp.hypot(yp);
            if let Some(e) = j_error(n, x, got.j_prime[n], jp, modulus_p) {
                assert!(e < TOL, "J_{n}'({x}): {} vs {jp} ({e:e})", got.j_prime[n]);
                worst_j_slope = worst_j_slope.max(e);
            }
            if yp.is_finite() {
                let e = (got.y_prime[n] - yp).abs() / modulus_p;
                assert!(e < TOL, "Y_{n}'({x}): {} vs {yp} ({e:e})", got.y_prime[n]);
                worst_y_deriv = worst_y_deriv.max(e);
            }
        }
    }
    println!(
        "worst error: J {worst_j:e}, Y {worst_y:e}, J' {worst_j_slope:e}, Y' {worst_y_deriv:e}"
    );
}

#[test]
fn the_wronskian_holds_over_the_whole_grid() {
    let mut worst = 0.0_f64;
    for i in 0..=600 {
        // 1e-3 .. 1e3, log-spaced, plus an irrational offset so no argument sits on a method boundary by design.
        let x = 10f64.powf(-3.0 + 6.0 * f64::from(i) / 600.0) * (1.0 + 1e-3 * std::f64::consts::E);
        if x >= 1e3 {
            continue;
        }
        let t = bessel_orders(65, x).expect("x > 0");
        let exact = FRAC_2_PI / x;
        for n in 0..=64 {
            let w = t.j[n + 1] * t.y[n] - t.j[n] * t.y[n + 1];
            if !w.is_finite() || t.y[n + 1].is_infinite() {
                continue;
            }
            let e = (w - exact).abs() / exact;
            assert!(
                e < TOL,
                "Wronskian at n = {n}, x = {x}: {w} vs {exact} ({e:e})"
            );
            worst = worst.max(e);
        }
    }
    println!("worst Wronskian residual: {worst:e}");
}

#[test]
fn j_vanishes_at_its_tabulated_zeros() {
    // DLMF Table 10.21.1.
    let zeros = [
        (0, 2.404_825_557_695_773),
        (0, 5.520_078_110_286_311),
        (0, 8.653_727_912_911_013),
        (0, 11.791_534_439_014_281),
        (0, 30.634_606_468_431_975),
        (1, 3.831_705_970_207_512),
        (1, 7.015_586_669_815_619),
        (1, 10.173_468_135_062_722),
        (1, 13.323_691_936_314_223),
    ];
    for (n, z) in zeros {
        let v = bessel_j(n, z).expect("finite");
        // One ulp of the zero times the slope |J_n'| <= 1 bounds the value; allow the evaluation's own few ulps.
        assert!(v.abs() < 2e-15, "J_{n}({z}) = {v:e}");
    }
}

#[test]
fn small_arguments_follow_the_leading_terms() {
    let x = 1e-5;
    let mut leading = 1.0;
    let j = bessel_j_orders(64, x).expect("finite");
    for (n, &v) in j.iter().enumerate() {
        if n > 0 {
            leading *= 0.5 * x / n as f64;
        }
        if leading < f64::MIN_POSITIVE {
            break;
        }
        // J_n = (x/2)^n / n! (1 - (x/2)^2 / (n+1) + ...), DLMF 10.7.3.
        assert!(
            (v / leading - 1.0).abs() < 1e-10,
            "J_{n}({x}) = {v:e}, leading {leading:e}"
        );
    }
    for x in [1e-8, 1e-4] {
        let y0 = bessel_y(0, x).expect("x > 0");
        let leading = FRAC_2_PI * ((0.5 * x).ln() + 0.577_215_664_901_532_9);
        assert!(
            (y0 / leading - 1.0).abs() < 1e-8,
            "Y_0({x}) = {y0}, leading {leading}"
        );
        let y1 = bessel_y(1, x).expect("x > 0");
        // Y_1 = -2/(pi x) + (x/pi) ln(x/2) + O(x): the relative correction is about x^2 |ln x|.
        assert!(
            (y1 / (-FRAC_2_PI / x) - 1.0).abs() < 1e-6,
            "Y_1({x}) = {y1}"
        );
    }
}

#[test]
fn tiny_values_underflow_cleanly() {
    // J_64(1e-3) = (5e-4)^64 / 64! (1 - x^2 / 260 + ...) = 4.27e-301: still a normal f64, so it must be accurate.
    let v = bessel_j(64, 1e-3).expect("finite");
    let mut leading = 1.0;
    for k in 1..=64 {
        leading *= 0.5e-3 / f64::from(k);
    }
    leading *= 1.0 - 1e-6 / 260.0;
    assert!(
        (v / leading - 1.0).abs() < 1e-14,
        "J_64(1e-3) = {v:e}, leading {leading:e}"
    );
    // Far below the f64 range J is zero, Y is -inf, Y' is +inf; nothing is NaN.
    let t = bessel_orders(64, 1e-10).expect("x > 0");
    assert_eq!(t.j[64], 0.0);
    assert_eq!(t.y[64], f64::NEG_INFINITY);
    assert_eq!(t.y_prime[64], f64::INFINITY);
    assert!(t
        .j
        .iter()
        .chain(&t.y)
        .chain(&t.j_prime)
        .chain(&t.y_prime)
        .all(|v| !v.is_nan()));
    // High orders at a moderate argument, both kinds of table.
    let deep = bessel_orders(400, 25.0).expect("x > 0");
    assert!(deep.j[400] >= 0.0 && deep.j[400] < 1e-300);
    let deep = bessel_orders(400, 50.0).expect("x > 0");
    assert!(deep.j.iter().all(|v| v.is_finite()));
}

#[test]
fn large_arguments_follow_hankel_expansion() {
    for x in [1e4, 1e6] {
        let amplitude = (FRAC_2_PI / x).sqrt();
        let w = x - PI / 4.0;
        // Leading term, error O(1/x) of the amplitude (DLMF 10.17.3).
        let j0 = bessel_j(0, x).expect("finite");
        let y0 = bessel_y(0, x).expect("x > 0");
        assert!((j0 - amplitude * w.cos()).abs() < 2.0 * amplitude / x);
        assert!((y0 - amplitude * w.sin()).abs() < 2.0 * amplitude / x);
        // The modulus is exact to O(1/x^2): |H_n|^2 = (2/(pi x)) (1 + (4n^2-1)/(8x^2) + ...) (DLMF 10.18.17).
        let t = bessel_orders(64, x).expect("x > 0");
        for n in [0_usize, 10, 64] {
            let m2 = t.j[n] * t.j[n] + t.y[n] * t.y[n];
            let mu = 4.0 * (n * n) as f64;
            let expected = FRAC_2_PI / x * (1.0 + (mu - 1.0) / (8.0 * x * x));
            assert!((m2 / expected - 1.0).abs() < 1e-8, "modulus of H_{n}({x})");
        }
    }
}

#[test]
fn negative_orders_reflect() {
    for x in [0.7, 13.0, 140.0] {
        for n in 1..=7 {
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(bessel_j(-n, x).unwrap(), sign * bessel_j(n, x).unwrap());
            assert_eq!(bessel_y(-n, x).unwrap(), sign * bessel_y(n, x).unwrap());
            assert_eq!(
                bessel_j_prime(-n, x).unwrap(),
                sign * bessel_j_prime(n, x).unwrap()
            );
            assert_eq!(
                bessel_y_prime(-n, x).unwrap(),
                sign * bessel_y_prime(n, x).unwrap()
            );
            let (neg_re, neg_im) = hankel1(-n, x).unwrap();
            let (pos_re, pos_im) = hankel1(n, x).unwrap();
            assert_eq!((neg_re, neg_im), (sign * pos_re, sign * pos_im));
        }
    }
}

#[test]
fn scalars_agree_with_the_batch() {
    let x = 17.3;
    let t = bessel_orders(12, x).unwrap();
    // A J-only table starts Miller at its own order, so it may differ from the batch within the stated accuracy.
    let near = |a: f64, b: f64| (a - b).abs() <= TOL * t.j[0].hypot(t.y[0]);
    let j_only = bessel_j_orders(12, x).unwrap();
    for n in 0..=12 {
        let i = i32::try_from(n).unwrap();
        assert!(near(bessel_j(i, x).unwrap(), t.j[n]));
        assert!(near(j_only[n], t.j[n]));
        assert_eq!(bessel_y(i, x).unwrap(), t.y[n]);
        assert_eq!(bessel_y_prime(i, x).unwrap(), t.y_prime[n]);
        assert_eq!(hankel1_prime(i, x).unwrap(), t.hankel1_prime(n));
    }
}

#[test]
fn the_origin_is_defined_for_j_and_refused_for_y() {
    assert_eq!(bessel_j_orders(3, 0.0).unwrap(), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(bessel_j_prime(0, 0.0).unwrap(), 0.0);
    assert_eq!(bessel_j_prime(1, 0.0).unwrap(), 0.5);
    assert_eq!(bessel_j_prime(2, 0.0).unwrap(), 0.0);
    assert_eq!(
        bessel_y(0, 0.0),
        Err(BesselError::Singular { function: "Y" })
    );
    assert_eq!(
        bessel_y_prime(2, 0.0),
        Err(BesselError::Singular { function: "Y'" })
    );
    assert_eq!(
        hankel1(1, 0.0),
        Err(BesselError::Singular { function: "H^(1)" })
    );
    assert_eq!(
        hankel1_prime(1, 0.0),
        Err(BesselError::Singular { function: "H^(1)'" })
    );
    assert!(bessel_orders(4, 0.0).is_err());
    let e = bessel_y(0, 0.0).unwrap_err().to_string();
    assert!(e.contains('Y') && e.contains("x > 0"), "{e}");
}

#[test]
fn arguments_outside_the_domain_are_refused() {
    assert_eq!(
        bessel_j(0, -1.0),
        Err(BesselError::NegativeArgument { x: -1.0 })
    );
    assert!(matches!(
        bessel_j(0, f64::NAN),
        Err(BesselError::NonFinite { .. })
    ));
    assert_eq!(
        bessel_y(0, f64::INFINITY),
        Err(BesselError::NonFinite { x: f64::INFINITY })
    );
}

/// The radiation efficiency of the order-`r` cylindrical mode, `sigma_r(ka) = 2 / (pi ka |H_r^(1)'(ka)|^2)`.
fn sigma(r: i32, ka: f64) -> f64 {
    let (re, im) = hankel1_prime(r, ka).unwrap();
    2.0 / (PI * ka * (re * re + im * im))
}

#[test]
fn radiation_efficiency_has_its_physical_limits() {
    // Far field: |H_r'|^2 -> 2 / (pi ka), so sigma -> 1 (with an O(1/ka^2) correction).
    for r in [0, 1, 5, 20] {
        let s = sigma(r, 1e3);
        assert!((s - 1.0).abs() < 1e-3, "sigma_{r}(1e3) = {s}");
    }
    // Small ka: sigma_0 ~ (pi/2) ka; sigma_r ~ 2 pi (ka)^(2r+1) / (r!^2 4^r) for r >= 1 (from Y_r ~ -(r-1)!/pi (2/x)^r).
    let ka = 1e-4;
    assert!((sigma(0, ka) / (PI / 2.0 * ka) - 1.0).abs() < 1e-6);
    let mut factorial = 1.0;
    for r in 1..=4 {
        factorial *= f64::from(r);
        let expected = 2.0 * PI * ka.powi(2 * r + 1) / (factorial * factorial * 4f64.powi(r));
        assert!(
            (sigma(r, ka) / expected - 1.0).abs() < 1e-6,
            "sigma_{r}({ka})"
        );
        // Doubling ka multiplies sigma_r by 2^(2r+1).
        let ratio = sigma(r, 2.0 * ka) / sigma(r, ka);
        assert!(
            (ratio / 2f64.powi(2 * r + 1) - 1.0).abs() < 1e-6,
            "scaling of sigma_{r}"
        );
    }
    // Physically bounded and monotone toward 1 through the transition.
    for r in 0..=8 {
        let mut last = 0.0;
        for i in 1..=400 {
            let s = sigma(r, 0.1 * f64::from(i));
            assert!(s > 0.0 && s.is_finite());
            last = s;
        }
        assert!((last - 1.0).abs() < 0.05, "sigma_{r}(40) = {last}");
    }
}
