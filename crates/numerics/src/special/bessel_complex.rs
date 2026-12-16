//! Integer-order Bessel functions `J_n(z)` of a complex argument, the ratio `J_0(z) / J_1(z)`, and the Kelvin
//! functions `ber_n x`, `bei_n x` (with `ber_n' x`, `bei_n' x`) of a real `x >= 0`.
//!
//! The line these serve is the skin effect: in a round wire of radius `a` and conductivity `sigma`,
//! `k = sqrt(-i omega mu sigma) = (1 - i) / delta` and the internal impedance per length is
//! `Z = k J_0(k a) / (2 pi a sigma J_1(k a))`, so `z = k a` lies on the ray `arg z = -pi/4`. That ray is the Kelvin
//! line: `ber_n x + i bei_n x = J_n(x e^{3 pi i / 4}) = (-1)^n J_n(x e^{-pi i / 4})` (DLMF 10.61.1, 10.4.1).
//!
//! `|J_n(z)|` grows like `e^{|Im z|}` (DLMF 10.17.3), past the `f64` range once `|Im z| > 709`, so every value is
//! built SCALED, `e^{-|Im z|} J_n(z)`, and the unscaled forms multiply the factor back in last (a value past the
//! range is then `inf` with the true sign of each part). The impedance needs only `J_0 / J_1`, a ratio of two
//! values with the same scale: [`bessel_j0_over_j1`] returns it from the scaled pair, finite at every `z != 0`
//! off the real zeros of `J_1`.
//!
//! The symmetries `J_n(conj z) = conj J_n(z)` (DLMF 10.11.9) and `J_n(-z) = (-1)^n J_n(z)` (DLMF 10.11.1) carry
//! every `z` to the quadrant `Re z >= 0, Im z <= 0`, where the methods are (references as in the real module:
//! DLMF chapter 10, A&S chapter 9):
//!
//! - `|z| <= 1`: the ascending power series DLMF 10.2.2, summed per order (terms fall by `|z|^2 / 4` at least).
//! - `1 < |z| < 20`: Miller's backward recurrence (DLMF 3.6(vi), 10.74(iv)) of `J_{n-1} = (2n/z) J_n - J_{n+1}`,
//!   complex, from a start order far above both `N` and `|z|`; `J` is the minimal solution of the recurrence for
//!   every complex `z`. The normalization is NOT the real module's `1 = J_0 + 2 sum J_{2k}`: off the real axis its
//!   terms are `e^{|Im z|}` and the sum is 1, a cancellation of `|Im z| / ln 10` digits. It is the generating
//!   function at `theta = 0` (DLMF 10.12.2), `e^{i z} = J_0(z) + 2 sum_{k >= 1} i^k J_k(z)`, whose left side has
//!   the same size `e^{|Im z|}` as its terms when `Im z <= 0`; scaled, the left side is `e^{i Re z}`.
//! - `|z| >= 20`: Hankel's expansion DLMF 10.17.3 for `J_0, J_1` (for the Kelvin line this is DLMF 10.67.1-2, the
//!   same expansion written for `x e^{3 pi i / 4}`), `P` and `Q` summed in powers of `1/z` until a term falls below
//!   `1e-17` or stops decreasing. `cos omega`, `sin omega` of the complex phase `omega = z - nu pi/2 - pi/4` are
//!   formed scaled from `e^{2 Im z}`, with the real part of the phase by angle addition on `sin Re z`, `cos Re z`.
//!   Higher orders come from a Miller sequence matched to `J_0, J_1` in the least-squares sense.
//! - Kelvin derivatives: `d/dx J_n(c x) = c J_n'(c x)`, `c = e^{3 pi i / 4}`, with `J_n' = (J_{n-1} - J_{n+1}) / 2`,
//!   `J_0' = -J_1` (DLMF 10.6.1-2); negative orders by `C_{-n} = (-1)^n C_n` (DLMF 10.4.1, 10.61.6). The Kelvin
//!   argument `u = x e^{-pi i / 4}` carries `x / sqrt 2` as a double-double (Dekker product) into the phase: at
//!   `x = 1e3` the rounding of `x / sqrt 2` alone would shift the phase by `1e-13`.
//!
//! Accuracy against a decimal power-series reference (`tests/bessel_complex.rs`, `scripts/bessel_reference.py`),
//! measured worst in parentheses: on the rays `arg z = -pi/4` and `3 pi / 4` for `|z| <= 1e3`, `n <= 16`, relative
//! error below `1e-14` (`1.6e-15`), and for `J_0 / J_1` (`6.1e-16`); Kelvin `ber_n + i bei_n` and its derivative,
//! `n <= 4`, `x <= 1e3`, relative to the modulus (`5e-16`), each part alone to a few ulps of the modulus.
//! Elsewhere in the plane the error is below `1e-14` of `max(|J_n|, e^{|Im z|} min(1, sqrt(2 / (pi |z|))))`
//! (`1.1e-15`), the envelope being the honest measure where `J_n` oscillates through zeros on and near the real
//! axis; relative error degrades only near those zeros.
//!
//! A NaN or infinite part of `z` is refused by name ([`BesselError::NonFiniteComplex`]); `J_0 / J_1` is singular
//! at `z = 0` ([`BesselError::Singular`]). A Kelvin argument `x` must be finite and `>= 0`.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};

use crate::complex::Complex64;

use super::bessel::{miller_start, BesselError};

/// At and above this modulus `J_0, J_1` come from Hankel's expansion.
const ASYMPTOTIC_FROM: f64 = 20.0;

/// At and below this modulus `J_n` comes from the power series.
const SERIES_UP_TO: f64 = 1.0;

/// Miller's running values are rescaled by `1 / RESCALE` once their modulus passes it.
const RESCALE: f64 = 1e200;

/// `1 / sqrt 2 - FRAC_1_SQRT_2`: the low half of `1 / sqrt 2` as a double-double.
const FRAC_1_SQRT_2_LO: f64 = -4.833_646_656_726_457e-17;

/// `ber_n x`, `bei_n x` and their `x`-derivatives at one `x`, for one order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kelvin {
    /// `ber_n x = Re J_n(x e^{3 pi i / 4})`.
    pub ber: f64,
    /// `bei_n x = Im J_n(x e^{3 pi i / 4})`.
    pub bei: f64,
    /// `ber_n' x`.
    pub ber_prime: f64,
    /// `bei_n' x`.
    pub bei_prime: f64,
}

/// `e^{-|Im z|} J_n(z)` for `n = 0..=order_max`: finite for every finite `z`.
///
/// # Errors
/// [`BesselError::NonFiniteComplex`] for a NaN or infinite part of `z`.
pub fn bessel_j_complex_scaled_orders(
    order_max: usize,
    z: Complex64,
) -> Result<Vec<Complex64>, BesselError> {
    admit(z)?;
    Ok(scaled_table(order_max, z))
}

/// `J_n(z)` for `n = 0..=order_max`; a part past the `f64` range (`|Im z|` above about 709) is `inf`.
///
/// # Errors
/// As [`bessel_j_complex_scaled_orders`].
pub fn bessel_j_complex_orders(
    order_max: usize,
    z: Complex64,
) -> Result<Vec<Complex64>, BesselError> {
    let growth = z.im.abs().exp();
    Ok(bessel_j_complex_scaled_orders(order_max, z)?
        .into_iter()
        .map(|v| unscale(v, growth))
        .collect())
}

/// `J_n(z)`, any integer order.
///
/// # Errors
/// As [`bessel_j_complex_scaled_orders`].
pub fn bessel_j_complex(n: i32, z: Complex64) -> Result<Complex64, BesselError> {
    let order = n.unsigned_abs() as usize;
    Ok(bessel_j_complex_orders(order, z)?[order] * reflect(n))
}

/// `J_0(z) / J_1(z)`, from the scaled pair, so finite wherever `J_1(z) != 0` however large `|Im z|` is; on the
/// skin-effect ray it is the whole Bessel content of the round-wire impedance.
///
/// # Errors
/// [`BesselError::Singular`] at `z = 0` (where `J_1` vanishes); otherwise as [`bessel_j_complex_scaled_orders`].
pub fn bessel_j0_over_j1(z: Complex64) -> Result<Complex64, BesselError> {
    admit(z)?;
    if z == Complex64::new(0.0, 0.0) {
        return Err(BesselError::Singular {
            function: "J_0/J_1",
        });
    }
    let j = scaled_table(1, z);
    Ok(j[0] / j[1])
}

/// The Kelvin functions `ber_n x`, `bei_n x`, `ber_n' x`, `bei_n' x`, any integer order, `x >= 0`; a value past
/// the `f64` range (`x` above about 1003) is `inf`.
///
/// # Errors
/// [`BesselError::NegativeArgument`] or [`BesselError::NonFinite`] for an `x` outside `[0, inf)`.
pub fn kelvin(n: i32, x: f64) -> Result<Kelvin, BesselError> {
    let k = kelvin_scaled(n, x)?;
    let growth = (x * FRAC_1_SQRT_2).exp();
    let up = |v: f64| if v == 0.0 { 0.0 } else { v * growth };
    Ok(Kelvin {
        ber: up(k.ber),
        bei: up(k.bei),
        ber_prime: up(k.ber_prime),
        bei_prime: up(k.bei_prime),
    })
}

/// [`kelvin`] times `e^{-x / sqrt 2}`: finite for every `x >= 0`.
///
/// # Errors
/// As [`kelvin`].
pub fn kelvin_scaled(n: i32, x: f64) -> Result<Kelvin, BesselError> {
    if !x.is_finite() {
        return Err(BesselError::NonFinite { x });
    }
    if x < 0.0 {
        return Err(BesselError::NegativeArgument { x });
    }
    let order = n.unsigned_abs() as usize;
    // u = x e^{-pi i / 4}; J_n(x e^{3 pi i / 4}) = (-1)^n J_n(u) and J_n'(-u) = (-1)^{n+1} J_n'(u).
    // x / sqrt 2 as r + r_lo (Dekker): the phase of J at |u| = 1e3 is x / sqrt 2 itself, and its rounding alone
    // would cost 1e3 ulps.
    let radius = x * FRAC_1_SQRT_2;
    let r_lo = x.mul_add(FRAC_1_SQRT_2, -radius) + x * FRAC_1_SQRT_2_LO;
    let values = quadrant_table(order + 1, Complex64::new(radius, -radius), r_lo);
    let parity = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
    let value = values[order] * parity;
    let below = if order == 0 {
        -values[1]
    } else {
        values[order - 1]
    };
    let j_prime = (below - values[order + 1]) * 0.5;
    let rot = Complex64::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let slope = rot * j_prime * (-parity);
    let sign = reflect(n);
    Ok(Kelvin {
        ber: sign * value.re,
        bei: sign * value.im,
        ber_prime: sign * slope.re,
        bei_prime: sign * slope.im,
    })
}

fn admit(z: Complex64) -> Result<(), BesselError> {
    if z.re.is_finite() && z.im.is_finite() {
        Ok(())
    } else {
        Err(BesselError::NonFiniteComplex { re: z.re, im: z.im })
    }
}

/// `(-1)^n` for a negative order, `1` otherwise (DLMF 10.4.1).
fn reflect(n: i32) -> f64 {
    if n < 0 && n % 2 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `v * growth` part by part, a zero part staying zero when `growth` is `inf`.
fn unscale(v: Complex64, growth: f64) -> Complex64 {
    let up = |p: f64| if p == 0.0 { 0.0 } else { p * growth };
    Complex64::new(up(v.re), up(v.im))
}

/// `e^{-|Im z|} J_n(z)`, `n = 0..=top`, any finite `z`, by reduction to `Re z >= 0, Im z <= 0`.
fn scaled_table(top: usize, z: Complex64) -> Vec<Complex64> {
    let flip = z.re < 0.0;
    let w = if flip { -z } else { z };
    let mirror = w.im > 0.0;
    let w = if mirror { w.conj() } else { w };
    let mut j = quadrant_table(top, w, 0.0);
    for (n, v) in j.iter_mut().enumerate() {
        if mirror {
            *v = v.conj();
        }
        if flip && n % 2 == 1 {
            *v = -*v;
        }
    }
    j
}

/// `e^{Im w} J_n(w)`, `n = 0..=top`, for `Re w >= 0`, `Im w <= 0`; `re_lo` is a correction below the last bit of
/// `Re w`, carried into the phase `sin, cos (Re w)` (the only place where it shows above the `f64` resolution).
#[allow(clippy::cast_precision_loss)]
fn quadrant_table(top: usize, w: Complex64, re_lo: f64) -> Vec<Complex64> {
    let zero = Complex64::new(0.0, 0.0);
    let r = w.norm();
    if r == 0.0 {
        let mut j = vec![zero; top + 1];
        j[0] = Complex64::new(1.0, 0.0);
        return j;
    }
    if r <= SERIES_UP_TO {
        let decay = w.im.exp();
        let half = w * 0.5;
        let mut prefactor = Complex64::new(decay, 0.0);
        return (0..=top)
            .map(|n| {
                if n > 0 {
                    prefactor = prefactor * half / n as f64;
                }
                prefactor * series_sum(n, w)
            })
            .collect();
    }
    if r >= ASYMPTOTIC_FROM {
        let j0 = hankel_scaled(0, w, re_lo);
        let j1 = hankel_scaled(1, w, re_lo);
        if top <= 1 {
            let mut j = vec![j0, j1];
            j.truncate(top + 1);
            return j;
        }
        let (b, _) = miller(top, w);
        // Least squares on b scaled to modulus <= 1 first, so the squares cannot overflow.
        let size = b[0].norm().max(b[1].norm());
        let (b0, b1) = (b[0] / size, b[1] / size);
        let scale = (b0.conj() * j0 + b1.conj() * j1) / ((b0.norm_sqr() + b1.norm_sqr()) * size);
        return b.into_iter().map(|v| v * scale).collect();
    }
    let (b, sum) = miller(top.max(1), w);
    // e^{i w} e^{Im w} = e^{i Re w}.
    let (sin, cos) = sin_cos_split(w.re, re_lo);
    let scale = Complex64::new(cos, sin) / sum;
    let mut j: Vec<Complex64> = b.into_iter().map(|v| v * scale).collect();
    j.truncate(top + 1);
    j
}

/// `sum_k (-w^2/4)^k n! / (k! (n+k)!)`, the power series of `J_n` without its prefactor (DLMF 10.2.2).
#[allow(clippy::cast_precision_loss)]
fn series_sum(n: usize, w: Complex64) -> Complex64 {
    let q = w * w * -0.25;
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    for k in 1.. {
        term = term * q / (k as f64 * (n + k) as f64);
        sum += term;
        if term.norm() < 1e-17 * sum.norm() {
            break;
        }
    }
    sum
}

/// The backward recurrence from a start above `top` and `|w|`, proportional to `J_n(w)` for `n = 0..=top`, and
/// with it the generating-function sum `b_0 + 2 sum_{k >= 1} i^k b_k` over every order it passed (DLMF 10.12.2),
/// both on the same arbitrary scale; the running values are rescaled before they overflow.
#[allow(clippy::cast_precision_loss)]
fn miller(top: usize, w: Complex64) -> (Vec<Complex64>, Complex64) {
    let zero = Complex64::new(0.0, 0.0);
    let start = miller_start(top, w.norm());
    let inverse = Complex64::new(1.0, 0.0) / w;
    let mut b = vec![zero; top + 1];
    let (mut above, mut here) = (zero, Complex64::new(1.0, 0.0));
    // i^k for k = start, then stepped down by multiplying with -i.
    let mut phase = match start % 4 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    };
    let mut sum = phase * here * 2.0;
    for n in (0..start).rev() {
        let next = inverse * here * (2.0 * (n + 1) as f64) - above;
        above = here;
        here = next;
        phase *= Complex64::new(0.0, -1.0);
        if n <= top {
            b[n] = here;
        }
        sum += if n == 0 { here } else { phase * here * 2.0 };
        if here.norm() > RESCALE {
            here /= RESCALE;
            above /= RESCALE;
            sum /= RESCALE;
            for v in &mut b[n.min(top + 1)..] {
                *v /= RESCALE;
            }
        }
    }
    (b, sum)
}

/// `e^{Im w} J_nu(w)` for `nu` in `{0, 1}`, `Re w >= 0`, `Im w <= 0`, by Hankel's expansion (DLMF 10.17.3 with the
/// coefficients `a_k(nu)` of DLMF 10.17.1).
fn hankel_scaled(nu: u8, w: Complex64, re_lo: f64) -> Complex64 {
    let mu = 4.0 * f64::from(nu) * f64::from(nu);
    let (mut p, mut q) = (Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0));
    let mut term = Complex64::new(1.0, 0.0);
    let inverse = Complex64::new(1.0, 0.0) / (w * 8.0);
    let mut k = 1_u32;
    loop {
        let odd = f64::from(2 * k - 1);
        let next = term * inverse * ((mu - odd * odd) / f64::from(k));
        if next.norm() > term.norm() {
            break; // past the smallest term: the expansion is asymptotic, not convergent
        }
        term = next;
        // P = a_0 - a_2/w^2 + a_4/w^4 - ..., Q = a_1/w - a_3/w^3 + ...: the sign flips every second k.
        let signed = if (k / 2).is_multiple_of(2) {
            term
        } else {
            -term
        };
        if k.is_multiple_of(2) {
            p += signed;
        } else {
            q += signed;
        }
        if term.norm() < 1e-17 {
            break;
        }
        k += 1;
    }
    // omega = w - nu pi/2 - pi/4 = a + i b, b = Im w <= 0; the real phase a by angle addition.
    let (sin_x, cos_x) = sin_cos_split(w.re, re_lo);
    let (cos_a, sin_a) = if nu == 0 {
        (
            (cos_x + sin_x) * FRAC_1_SQRT_2,
            (sin_x - cos_x) * FRAC_1_SQRT_2,
        )
    } else {
        (
            (sin_x - cos_x) * FRAC_1_SQRT_2,
            -(sin_x + cos_x) * FRAC_1_SQRT_2,
        )
    };
    // e^{b} cosh b = (1 + e^{2b}) / 2, e^{b} sinh b = (e^{2b} - 1) / 2.
    let e2 = (2.0 * w.im).exp();
    let (ch, sh) = (f64::midpoint(1.0, e2), 0.5 * (e2 - 1.0));
    let cos_w = Complex64::new(cos_a * ch, -sin_a * sh);
    let sin_w = Complex64::new(sin_a * ch, cos_a * sh);
    let amplitude = (Complex64::new(FRAC_2_PI, 0.0) / w).sqrt();
    amplitude * (p * cos_w - q * sin_w)
}

/// `(sin, cos)` of `hi + lo` with `|lo|` below an ulp of `hi`: first order in `lo`, exact to `f64` there.
fn sin_cos_split(hi: f64, lo: f64) -> (f64, f64) {
    let (sin, cos) = hi.sin_cos();
    (lo.mul_add(cos, sin), (-lo).mul_add(sin, cos))
}
