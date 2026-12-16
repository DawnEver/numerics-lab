//! `numerics::special` complex-argument `J_n`, `J_0 / J_1` and Kelvin functions against references that share nothing
//! with the algorithms under test.
//!
//! - `fixtures/bessel_complex_reference.jsonl`: `J_n(z)`, `n = 0..=16`, at 32 arguments: the ray `arg z = -pi/4`
//!   for `1.4e-3 <= |z| <= 1e3`, its mirror `3 pi / 4`, and points elsewhere in the plane (both axes, near the real
//!   axis, the region boundaries `|z| = 1, 20`). Each is the power series DLMF 10.2.2 in 60 + |z|/ln(10) decimal
//!   digits (`scripts/bessel_reference.py complex`).
//! - `fixtures/kelvin_reference.jsonl`: `ber_n`, `bei_n`, `ber_n'`, `bei_n'`, `n = 0..=4`, `0.5 <= x <= 1000`, by the
//!   Kelvin series DLMF 10.65.1 in decimal (`scripts/bessel_reference.py kelvin`); A&S Table 9.12 spot values.
//! - Identities: `ber_0' = (ber_1 + bei_1)/sqrt 2`, `bei_0' = (bei_1 - ber_1)/sqrt 2` (DLMF 10.63.1 at nu = 0),
//!   the sum `J_0^2 + 2 sum J_k^2 = 1` (DLMF 10.23.3), symmetries (DLMF 10.11.1, 10.11.9).
//! - The round-wire skin-effect impedance `Z = k J_0(ka) / (2 pi a sigma J_1(ka))`: DC resistance and internal
//!   inductance `mu / (8 pi)` as `omega -> 0`, and `(1 + i)/(2 pi a sigma delta) (1 - i/(2 k a))` as `omega -> inf`.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use numerics::special::{
    bessel_j0_over_j1, bessel_j_complex, bessel_j_complex_orders, bessel_j_complex_scaled_orders,
    kelvin, kelvin_scaled, BesselError,
};
use numerics::Complex64 as c64;
use serde_json::Value;

const TOL: f64 = 1e-14;

fn num(v: &Value, k: &str) -> f64 {
    v[k].as_str().expect(k).parse::<f64>().expect(k)
}

/// `(z, [J_0..J_16] scaled by e^{-|Im z|})` per argument; the scaling is applied to the parsed reference in f64,
/// so rows past the f64 range compare through their logarithm instead (`ln_scale`).
fn complex_reference() -> Vec<(c64, Vec<(f64, f64)>)> {
    let mut groups: Vec<(c64, Vec<(f64, f64)>)> = Vec::new();
    for line in include_str!("fixtures/bessel_complex_reference.jsonl").lines() {
        let v: Value = serde_json::from_str(line).expect("a reference row");
        let z = c64::new(v["re"].as_f64().expect("re"), v["im"].as_f64().expect("im"));
        let j = (num(&v, "j_re"), num(&v, "j_im"));
        match groups.last_mut() {
            Some((at, rows)) if *at == z => rows.push(j),
            _ => groups.push((z, vec![j])),
        }
    }
    groups
}

/// The reference string times `e^{-(s + s_lo)}`, `s_lo` a correction below the last bit of `s` (every reference
/// value up to `|z| = 1e3` fits in f64 unscaled).
fn scaled_part(text: &str, s: f64, s_lo: f64) -> f64 {
    let v: f64 = text.parse().expect("a number");
    assert!(v.is_finite(), "{text} past the f64 range");
    v * (-s).exp() * (1.0 - s_lo)
}

fn complex_reference_scaled() -> Vec<(c64, Vec<c64>)> {
    let mut groups: Vec<(c64, Vec<c64>)> = Vec::new();
    for line in include_str!("fixtures/bessel_complex_reference.jsonl").lines() {
        let v: Value = serde_json::from_str(line).expect("a reference row");
        let z = c64::new(v["re"].as_f64().expect("re"), v["im"].as_f64().expect("im"));
        let (s, s_lo) = (z.im.abs(), 0.0);
        let part = |k: &str| scaled_part(v[k].as_str().expect(k), s, s_lo);
        let j = c64::new(part("j_re"), part("j_im"));
        match groups.last_mut() {
            Some((at, rows)) if *at == z => rows.push(j),
            _ => groups.push((z, vec![j])),
        }
    }
    groups
}

fn on_kelvin_line(z: c64) -> bool {
    z.re.abs().to_bits() == z.im.abs().to_bits() && z.re * z.im < 0.0
}

#[test]
fn every_order_matches_the_complex_series_reference() {
    let (mut worst_ray, mut worst_plane, mut worst_ratio) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (z, want) in complex_reference_scaled() {
        let got = bessel_j_complex_scaled_orders(16, z).expect("finite z");
        // The envelope e^{-|Im z|} |J| <= sqrt(2 / (pi |z|)) for large |z|, <= 1 for small: the absolute measure.
        let envelope = (2.0 / (PI * z.norm())).sqrt().min(1.0);
        for n in 0..=16 {
            let (g, w) = (got[n], want[n]);
            if on_kelvin_line(z) {
                if w.norm() < 1e-290 {
                    assert!(g.norm() < 1e-280, "J_{n}({z}) = {g}, reference {w}");
                    continue;
                }
                let e = (g - w).norm() / w.norm();
                assert!(e < TOL, "J_{n}({z}): {g} vs {w} ({e:e})");
                worst_ray = worst_ray.max(e);
            } else {
                let e = (g - w).norm() / w.norm().max(envelope);
                assert!(e < TOL, "J_{n}({z}): {g} vs {w} ({e:e})");
                worst_plane = worst_plane.max(e);
            }
        }
        if z.norm() > 0.0 {
            let ratio = bessel_j0_over_j1(z).expect("z != 0");
            let w = want[0] / want[1];
            let e = (ratio - w).norm() / w.norm();
            assert!(e < TOL, "J_0/J_1({z}): {ratio} vs {w} ({e:e})");
            worst_ratio = worst_ratio.max(e);
        }
    }
    println!("worst error: ray {worst_ray:e}, plane {worst_plane:e}, J0/J1 {worst_ratio:e}");
}

#[test]
fn unscaled_values_match_where_they_fit_in_f64() {
    for (z, want) in complex_reference() {
        let got = bessel_j_complex_orders(16, z).expect("finite z");
        for (n, &(re, im)) in want.iter().enumerate() {
            let w = c64::new(re, im);
            if !(re.is_finite() && im.is_finite()) {
                assert!(!got[n].re.is_finite() || !got[n].im.is_finite());
                continue;
            }
            if w.norm() < 1e-290 {
                continue;
            }
            let envelope = (2.0 / (PI * z.norm())).sqrt().min(1.0) * z.im.abs().exp();
            let e = (got[n] - w).norm() / w.norm().max(envelope);
            assert!(e < 4.0 * TOL, "J_{n}({z}): {} vs {w} ({e:e})", got[n]);
        }
    }
}

struct KelvinRow {
    n: usize,
    x: f64,
    values: [f64; 4],
}

fn kelvin_reference() -> Vec<KelvinRow> {
    include_str!("fixtures/kelvin_reference.jsonl")
        .lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).expect("a reference row");
            let x = v["x"].as_f64().expect("x");
            // x / sqrt 2 as a double-double: its rounding alone would be 1e3 ulps of the scale at x = 1e3.
            let s = x * FRAC_1_SQRT_2;
            let s_lo = x.mul_add(FRAC_1_SQRT_2, -s) + x * -4.833_646_656_726_457e-17;
            let part = |k: &str| scaled_part(v[k].as_str().expect(k), s, s_lo);
            KelvinRow {
                n: v["n"].as_u64().expect("n") as usize,
                x,
                values: [
                    part("ber"),
                    part("bei"),
                    part("ber_prime"),
                    part("bei_prime"),
                ],
            }
        })
        .collect()
}

#[test]
fn kelvin_functions_match_the_series_reference() {
    let (mut worst, mut worst_prime) = (0.0_f64, 0.0_f64);
    for row in kelvin_reference() {
        let k = kelvin_scaled(i32::try_from(row.n).unwrap(), row.x).expect("x >= 0");
        let [ber, bei, real_deriv, imag_deriv] = row.values;
        // ber and bei oscillate through zeros: the error is relative to the modulus |ber + i bei|.
        let modulus = ber.hypot(bei);
        let e = (k.ber - ber).hypot(k.bei - bei) / modulus;
        assert!(
            e < TOL,
            "ber/bei_{}({}): {k:?} vs {ber}, {bei} ({e:e})",
            row.n,
            row.x
        );
        worst = worst.max(e);
        let modulus_p = real_deriv.hypot(imag_deriv);
        let e = (k.ber_prime - real_deriv).hypot(k.bei_prime - imag_deriv) / modulus_p;
        assert!(e < TOL, "ber'/bei'_{}({}): {k:?} ({e:e})", row.n, row.x);
        worst_prime = worst_prime.max(e);
    }
    println!("worst error: ber/bei {worst:e}, ber'/bei' {worst_prime:e}");
}

#[test]
fn kelvin_functions_match_abramowitz_and_stegun_table_9_12() {
    // A&S Table 9.12, ber x and bei x to the printed ten digits.
    for (x, ber, bei) in [
        (1.0, 0.984_381_781_2, 0.249_566_040_0),
        (2.0, 0.751_734_182_7, 0.972_291_627_3),
    ] {
        let k = kelvin(0, x).expect("x >= 0");
        assert!((k.ber - ber).abs() < 1e-10, "ber({x}) = {}", k.ber);
        assert!((k.bei - bei).abs() < 1e-10, "bei({x}) = {}", k.bei);
    }
    // Small x: ber_0 = 1 - x^4/64, bei_0 = x^2/4 - x^6/2304 (DLMF 10.65.1).
    let x = 1e-3_f64;
    let k = kelvin(0, x).unwrap();
    assert!((k.ber - (1.0 - x.powi(4) / 64.0)).abs() < 1e-16);
    assert!((k.bei - x * x / 4.0).abs() / (x * x / 4.0) < 4e-15, "{k:?}");
    let origin = kelvin(0, 0.0).unwrap();
    assert_eq!(
        (origin.ber, origin.bei, origin.ber_prime, origin.bei_prime),
        (1.0, 0.0, 0.0, 0.0)
    );
}

#[test]
fn kelvin_derivatives_obey_the_order_one_identity() {
    // ber_0' = (ber_1 + bei_1)/sqrt 2, bei_0' = (bei_1 - ber_1)/sqrt 2 (DLMF 10.63.1 at nu = 0).
    for i in 1..=400 {
        let x = f64::from(i) * 2.5;
        let k0 = kelvin_scaled(0, x).unwrap();
        let k1 = kelvin_scaled(1, x).unwrap();
        let real_deriv = (k1.ber + k1.bei) * FRAC_1_SQRT_2;
        let imag_deriv = (k1.bei - k1.ber) * FRAC_1_SQRT_2;
        let modulus = k0.ber_prime.hypot(k0.bei_prime);
        let e = (k0.ber_prime - real_deriv).hypot(k0.bei_prime - imag_deriv) / modulus;
        assert!(e < TOL, "x = {x}: {e:e}");
    }
}

#[test]
fn kelvin_negative_orders_reflect_and_unscaled_overflows_to_inf() {
    let k3 = kelvin(3, 7.5).unwrap();
    let km3 = kelvin(-3, 7.5).unwrap();
    assert_eq!(km3.ber, -k3.ber);
    assert_eq!(km3.bei_prime, -k3.bei_prime);
    assert_eq!(kelvin(-2, 7.5).unwrap(), kelvin(2, 7.5).unwrap());
    let far = kelvin(0, 1100.0).unwrap();
    assert!(far.ber.is_infinite() || far.bei.is_infinite());
    let scaled = kelvin_scaled(0, 1100.0).unwrap();
    assert!(scaled.ber.is_finite() && scaled.ber.hypot(scaled.bei) > 1e-3);
}

#[test]
fn the_sum_of_squares_identity_holds_for_moderate_imaginary_part() {
    // J_0^2 + 2 sum_k J_k^2 = 1 (DLMF 10.23.3): its terms are e^{2|Im z|} against a sum of 1, so only |Im z| <= 3.
    for (re, im) in [
        (0.5, 0.2),
        (3.0, -1.0),
        (8.0, 2.5),
        (15.0, -3.0),
        (30.0, 0.5),
        (60.0, -2.0),
    ] {
        let z = c64::new(re, im);
        let j = bessel_j_complex_orders(140, z).unwrap();
        let mut sum = j[0] * j[0];
        let mut size = j[0].norm_sqr();
        for v in &j[1..] {
            sum += *v * *v * 2.0;
            size += 2.0 * v.norm_sqr();
        }
        let e = (sum - c64::new(1.0, 0.0)).norm() / size;
        assert!(e < 1e-14, "z = {z}: {sum} ({e:e})");
    }
}

#[test]
fn symmetries_and_the_real_axis() {
    let z = c64::new(12.5, -9.0);
    let j = bessel_j_complex_scaled_orders(6, z).unwrap();
    let conj = bessel_j_complex_scaled_orders(6, z.conj()).unwrap();
    let minus = bessel_j_complex_scaled_orders(6, -z).unwrap();
    for n in 0..=6 {
        assert_eq!(conj[n], j[n].conj());
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        assert_eq!(minus[n], j[n] * sign);
    }
    assert_eq!(
        bessel_j_complex(-3, z).unwrap(),
        -bessel_j_complex(3, z).unwrap()
    );
    for x in [0.25, 3.0, 19.0, 45.0] {
        let got = bessel_j_complex(1, c64::new(x, 0.0)).unwrap();
        let want = numerics::special::bessel_j(1, x).unwrap();
        assert!(
            got.im.abs() < 1e-16 && (got.re - want).abs() < 2e-15,
            "x = {x}: {got} vs {want}"
        );
    }
}

#[test]
fn non_finite_arguments_and_the_ratio_pole_are_refused() {
    assert!(matches!(
        bessel_j_complex(0, c64::new(f64::NAN, 1.0)),
        Err(BesselError::NonFiniteComplex { im, .. }) if im.to_bits() == 1.0_f64.to_bits()
    ));
    assert_eq!(
        bessel_j0_over_j1(c64::new(1.0, f64::INFINITY)),
        Err(BesselError::NonFiniteComplex {
            re: 1.0,
            im: f64::INFINITY
        })
    );
    assert_eq!(
        bessel_j0_over_j1(c64::new(0.0, 0.0)),
        Err(BesselError::Singular {
            function: "J_0/J_1"
        })
    );
    assert_eq!(
        kelvin(0, -1.0),
        Err(BesselError::NegativeArgument { x: -1.0 })
    );
    assert!(matches!(
        kelvin_scaled(1, f64::NAN),
        Err(BesselError::NonFinite { .. })
    ));
    let e = bessel_j0_over_j1(c64::new(f64::NAN, 0.0))
        .unwrap_err()
        .to_string();
    assert!(e.contains("not finite"), "{e}");
}

/// Internal impedance per length of a round wire, `Z = k J_0(ka) / (2 pi a sigma J_1(ka))`, `k = (1 - i)/delta`.
fn wire_impedance(a: f64, sigma: f64, delta: f64) -> c64 {
    let k = c64::new(1.0, -1.0) / delta;
    k * bessel_j0_over_j1(k * a).unwrap() / (2.0 * PI * a * sigma)
}

#[test]
fn round_wire_impedance_reaches_its_dc_and_skin_limits() {
    let (a, sigma, mu) = (1e-3, 5.8e7, 4e-7 * PI);
    let r_dc = 1.0 / (PI * a * a * sigma);
    // delta = sqrt(2 / (omega mu sigma)): omega = 2 / (mu sigma delta^2).
    for ratio in [1e-3, 1e-2] {
        let delta = a / ratio;
        let z = wire_impedance(a, sigma, delta);
        let omega = 2.0 / (mu * sigma * delta * delta);
        assert!(
            (z.re - r_dc).abs() / r_dc < 2.0 * ratio.powi(4),
            "a/delta = {ratio}: {z}"
        );
        // Internal inductance mu / (8 pi) per length.
        let l = z.im / omega;
        assert!(
            (l - mu / (8.0 * PI)).abs() / (mu / (8.0 * PI)) < ratio * ratio,
            "L = {l}"
        );
    }
    for ratio in [1e1, 1e2, 1e3, 5e3] {
        let delta = a / ratio;
        let z = wire_impedance(a, sigma, delta);
        let skin = c64::new(1.0, 1.0) / (2.0 * PI * a * sigma * delta);
        assert!(
            (z / skin - 1.0).norm() < 1.0 / ratio,
            "a/delta = {ratio}: {z} vs {skin}"
        );
        // Next order of Hankel's expansion: J_0/J_1 -> i (1 - i / (2 k a)).
        let ka = c64::new(1.0, -1.0) * ratio;
        let refined = skin * (c64::new(1.0, 0.0) - c64::new(0.0, 1.0) / (ka * 2.0));
        assert!(
            (z / refined - 1.0).norm() < 1.0 / (ratio * ratio),
            "a/delta = {ratio}"
        );
    }
}
