//! The generic real-number layer: every transcendental is bit-reproducible across platforms, and the dual numbers
//! carry the analytic slope.
//!
//! `f64::{sin, cos, atan2, acos, hypot, powf}` lower to the C runtime -- the MSVC CRT on Windows, glibc on Linux --
//! whose last-ulp rounding differs; a decision that sits on a threshold then flips by OS. `numerics::real::fmath`
//! routes them through the pure-Rust `libm`, identical on every target, and every [`Real`] (`f64`, [`Dual`],
//! [`Lanes`]) computes its transcendentals through it. Every bit-reproducibility comparison is on `to_bits`.

use core::f64::consts::{E, FRAC_PI_2, FRAC_PI_4, LN_2, PI};

use numerics::real::fmath;
use numerics::real::{asin, Dual, Lanes, Real, LANES};

/// `count` deterministic arguments spread over `[-span, span]` (a 64-bit LCG, so the sweep is the same everywhere).
fn sweep(count: usize, span: f64, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            span * (2.0 * unit - 1.0)
        })
        .collect()
}

/// The arguments every routing check runs over: small, moderate and large magnitudes (large arguments are where the
/// argument reduction of different runtimes parts ways).
fn arguments() -> Vec<f64> {
    let mut all = sweep(4_000, 4.0, 1);
    all.extend(sweep(4_000, 1.0e3, 2));
    all.extend(sweep(2_000, 1.0e22, 3));
    all
}

#[test]
fn fmath_returns_the_exact_and_correctly_rounded_values() {
    // Exact in real arithmetic, so exact in every correct implementation.
    assert_eq!(fmath::sin(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(fmath::cos(0.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(fmath::sin_cos(0.0), (0.0, 1.0));
    assert_eq!(fmath::hypot(3.0, 4.0).to_bits(), 5.0_f64.to_bits());
    assert_eq!(fmath::hypot(5.0, 12.0).to_bits(), 13.0_f64.to_bits());
    assert_eq!(fmath::powf(2.0, 10.0).to_bits(), 1024.0_f64.to_bits());
    assert_eq!(fmath::powf(2.0, -2.0).to_bits(), 0.25_f64.to_bits());
    assert_eq!(fmath::powf(9.0, 0.5).to_bits(), 3.0_f64.to_bits());
    assert_eq!(fmath::acos(1.0).to_bits(), 0.0_f64.to_bits());
    // The double nearest the exact angle.
    assert_eq!(fmath::atan2(1.0, 1.0).to_bits(), FRAC_PI_4.to_bits());
    assert_eq!(fmath::atan2(1.0, 0.0).to_bits(), FRAC_PI_2.to_bits());
    assert_eq!(fmath::atan2(0.0, -1.0).to_bits(), PI.to_bits());
    assert_eq!(fmath::acos(0.0).to_bits(), FRAC_PI_2.to_bits());
    assert_eq!(fmath::acos(-1.0).to_bits(), PI.to_bits());
    // The double nearest sin/cos of the double nearest pi (sin(pi_64) = pi - pi_64 + O(1e-48)).
    assert_eq!(
        fmath::sin(PI).to_bits(),
        1.224_646_799_147_353_2e-16_f64.to_bits()
    );
    assert_eq!(fmath::cos(PI).to_bits(), (-1.0_f64).to_bits());
    // The double nearest sin(1e22) = -0.852200849767188801772705893...: the classic large-argument reduction case.
    assert_eq!(
        fmath::sin(1.0e22).to_bits(),
        (-0.852_200_849_767_188_8_f64).to_bits()
    );
}

#[test]
fn fmath_is_the_pure_rust_libm_bit_for_bit() {
    let args = arguments();
    let mut mismatches = Vec::new();
    for (k, &x) in args.iter().enumerate() {
        let y = args[(k * 7 + 3) % args.len()];
        let (s, c) = fmath::sin_cos(x);
        let pairs = [
            ("sin", fmath::sin(x), libm::sin(x)),
            ("cos", fmath::cos(x), libm::cos(x)),
            ("sin_cos.0", s, libm::sin(x)),
            ("sin_cos.1", c, libm::cos(x)),
            ("atan2", fmath::atan2(y, x), libm::atan2(y, x)),
            ("acos", fmath::acos(x / 1.0e22), libm::acos(x / 1.0e22)),
            ("hypot", fmath::hypot(x, y), libm::hypot(x, y)),
            ("tan", fmath::tan(x), libm::tan(x)),
            ("asin", fmath::asin(x / 1.0e22), libm::asin(x / 1.0e22)),
            ("atan", fmath::atan(x), libm::atan(x)),
            ("sinh", fmath::sinh(x / 1.0e3), libm::sinh(x / 1.0e3)),
            ("cosh", fmath::cosh(x / 1.0e3), libm::cosh(x / 1.0e3)),
            ("tanh", fmath::tanh(x), libm::tanh(x)),
            ("log10", fmath::log10(x.abs()), libm::log10(x.abs())),
            ("log2", fmath::log2(x.abs()), libm::log2(x.abs())),
            ("exp2", fmath::exp2(x / 1.0e3), libm::exp2(x / 1.0e3)),
            ("cbrt", fmath::cbrt(x), libm::cbrt(x)),
            (
                "powf",
                fmath::powf(x.abs(), y / 1.0e3),
                libm::pow(x.abs(), y / 1.0e3),
            ),
        ];
        mismatches.extend(
            pairs
                .into_iter()
                .filter(|(_, ours, reference)| ours.to_bits() != reference.to_bits())
                .map(|(name, _, _)| (name, x)),
        );
    }
    assert!(
        mismatches.is_empty(),
        "fmath differs from libm at {} points: {:?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(8)]
    );
}

#[test]
fn every_real_computes_its_transcendentals_through_fmath() {
    let args = arguments();
    let mut mismatches = Vec::new();
    let mut check = |name: &'static str, x: f64, ours: f64, reference: f64| {
        if ours.to_bits() != reference.to_bits() {
            mismatches.push((name, x));
        }
    };
    for (k, &x) in args.iter().enumerate() {
        let y = args[(k * 7 + 3) % args.len()];
        check("f64 sin", x, Real::sin(x), fmath::sin(x));
        check("f64 cos", x, Real::cos(x), fmath::cos(x));
        check("f64 atan2", x, Real::atan2(y, x), fmath::atan2(y, x));

        let dual = Dual::new(x, 1.0);
        check("Dual sin value", x, dual.sin().0, fmath::sin(x));
        check("Dual sin slope", x, dual.sin().1, fmath::cos(x));
        check("Dual cos value", x, dual.cos().0, fmath::cos(x));
        check("Dual cos slope", x, dual.cos().1, -fmath::sin(x));
        check(
            "Dual atan2 value",
            x,
            Dual::new(y, 0.0).atan2(dual).0,
            fmath::atan2(y, x),
        );

        let lanes = Lanes::seeded(x, Some(LANES - 1));
        check("Lanes sin value", x, lanes.sin().v, fmath::sin(x));
        check(
            "Lanes sin slope",
            x,
            lanes.sin().d[LANES - 1],
            fmath::cos(x),
        );
        check("Lanes cos value", x, lanes.cos().v, fmath::cos(x));
        check(
            "Lanes cos slope",
            x,
            lanes.cos().d[LANES - 1],
            -fmath::sin(x),
        );
        check(
            "Lanes atan2 value",
            x,
            Lanes::seeded(y, None).atan2(lanes).v,
            fmath::atan2(y, x),
        );
    }
    assert!(
        mismatches.is_empty(),
        "a Real bypasses fmath at {} points: {:?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(8)]
    );
}

#[test]
fn exp_and_ln_return_fixed_bit_patterns() {
    assert_eq!(fmath::exp(0.0).to_bits(), 1.0_f64.to_bits());
    // libm rounds exp(1) one ulp above the double nearest e: pinned, so a drift on any target is caught.
    assert_eq!(fmath::exp(1.0).to_bits(), E.to_bits() + 1);
    assert_eq!(fmath::exp(1.0).to_bits(), 0x4005_bf0a_8b14_576a);
    assert_eq!(fmath::ln(1.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(fmath::ln(2.0).to_bits(), LN_2.to_bits());
    assert_eq!(fmath::ln(E).to_bits(), 1.0_f64.to_bits());
}

#[test]
fn erf_and_erfc_route_through_libm_and_are_exported_in_special() {
    assert_eq!(fmath::erf(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(fmath::erfc(0.0).to_bits(), 1.0_f64.to_bits());
    for &x in &[-4.0, -1.25, -0.25, 0.25, 1.25, 4.0] {
        assert_eq!(fmath::erf(x).to_bits(), libm::erf(x).to_bits());
        assert_eq!(fmath::erfc(x).to_bits(), libm::erfc(x).to_bits());
        assert_eq!(numerics::special::erf(x).to_bits(), fmath::erf(x).to_bits());
        assert_eq!(
            numerics::special::erfc(x).to_bits(),
            fmath::erfc(x).to_bits()
        );
        assert_eq!(fmath::erf(-x).to_bits(), (-fmath::erf(x)).to_bits());
        assert!((fmath::erf(x) + fmath::erfc(x) - 1.0).abs() <= 2.0 * f64::EPSILON);
    }
}

/// A dual seeded with slope 1 returns the bit-exact value and the analytic derivative.
fn assert_slope(name: &str, x: f64, got: Dual, value: f64, slope: f64) {
    let tol = 1e-14 * (1.0 + slope.abs());
    assert_eq!(got.0.to_bits(), value.to_bits(), "{name} value at {x}");
    assert!(
        (got.1 - slope).abs() <= tol,
        "{name} slope at {x}: {} vs {slope}",
        got.1
    );
}

#[test]
fn a_dual_carries_the_analytic_slope_of_every_transcendental() {
    for &x in &[-2.5, -0.7, 0.3, 0.9, 1.7, 3.0] {
        let d = Dual::new(x, 1.0);
        assert_slope("sin", x, d.sin(), fmath::sin(x), fmath::cos(x));
        assert_slope("cos", x, d.cos(), fmath::cos(x), -fmath::sin(x));
        let a = f64::abs(x);
        assert_slope(
            "sqrt",
            a,
            Dual::new(a, 1.0).sqrt(),
            a.sqrt(),
            0.5 / a.sqrt(),
        );
        // d/dx atan2(y, x) = -y / (x^2 + y^2); d/dy atan2(y, x) = x / (x^2 + y^2).
        let y = 0.8;
        let r2 = x * x + y * y;
        assert_slope(
            "atan2 dx",
            x,
            Dual::new(y, 0.0).atan2(d),
            fmath::atan2(y, x),
            -y / r2,
        );
        assert_slope(
            "atan2 dy",
            x,
            d.atan2(Dual::new(y, 0.0)),
            fmath::atan2(x, y),
            y / r2,
        );
        let s = x / 4.0;
        let slope = 0.25 / (1.0 - s * s).sqrt();
        let got = asin(Dual::new(s, 0.25));
        assert!((got.1 - slope).abs() <= 1e-14, "asin slope at {s}");
        assert!((got.0 - libm::asin(s)).abs() <= 1e-15, "asin value at {s}");
    }
    // The chain rule through arithmetic: d/dx [x sin(x) / (1 + x^2)].
    let x = 1.3;
    let d = Dual::new(x, 1.0);
    let f = d * d.sin() / (Dual::constant(1.0) + d * d);
    let (sin_x, cos_x) = fmath::sin_cos(x);
    let denom = 1.0 + x * x;
    let slope = ((sin_x + x * cos_x) * denom - x * sin_x * 2.0 * x) / (denom * denom);
    assert!(
        (f.1 - slope).abs() <= 1e-14,
        "chain slope {} vs {slope}",
        f.1
    );
    // The degenerate points take the documented zero slope.
    assert_eq!(Dual::new(0.0, 1.0).sqrt().1.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        Dual::new(0.0, 1.0).atan2(Dual::new(0.0, 1.0)).1.to_bits(),
        0.0_f64.to_bits()
    );
}

/// `x sin(x) / (1 + x^2) - atan2(cos x, sqrt(x)) - x`, generic over every [`Real`].
fn kernel<T: Real>(x: T) -> T {
    let one = T::constant(1.0);
    x * x.sin() / (one + x * x) - x.cos().atan2(x.sqrt()) + (-x)
}

#[test]
fn every_lane_is_bit_identical_to_a_scalar_dual() {
    for &x in &[0.2, 1.1, 2.9, 7.5] {
        for lane in 0..LANES {
            #[allow(clippy::cast_precision_loss)]
            let seed = 1.0 + lane as f64 * 0.5;
            let mut d = [0.0; LANES];
            d[lane] = seed;
            let lanes = kernel(Lanes::new(x, d));
            let dual = kernel(Dual::new(x, seed));
            assert_eq!(lanes.v.to_bits(), dual.0.to_bits(), "value at {x}");
            assert_eq!(
                lanes.d[lane].to_bits(),
                dual.1.to_bits(),
                "lane {lane} at {x}"
            );
            for (other, dv) in lanes.d.iter().enumerate().filter(|&(i, _)| i != lane) {
                assert_eq!(dv.abs().to_bits(), 0, "unseeded lane {other} at {x}");
            }
            assert_eq!(kernel(x).to_bits(), dual.0.to_bits(), "f64 value at {x}");
        }
    }
}

#[test]
fn the_binary_logarithm_and_power_are_exact_at_integers() {
    for n in -1022..=1023 {
        let power = f64::from_bits(((n + 1023) as u64) << 52);
        assert_eq!(fmath::exp2(f64::from(n)), power, "{n}");
        assert_eq!(fmath::log2(power), f64::from(n), "{n}");
    }
}
