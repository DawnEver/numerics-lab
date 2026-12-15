//! Integer-order Bessel functions `J_n(x)`, `Y_n(x)` of a real argument `x >= 0`, their derivatives, and the Hankel
//! function `H_n^(1)(x) = J_n(x) + i Y_n(x)`.
//!
//! Every value comes from one table of orders `0..=N` at one `x`, built by the method each region needs
//! (references: DLMF = NIST Digital Library of Mathematical Functions, chapter 10; A&S = Abramowitz and Stegun,
//! chapter 9):
//!
//! - `J_n`, `x <= 1`: the ascending power series, DLMF 10.2.2, summed per order. Its terms alternate with ratio
//!   at most `x^2 / 4`, so no cancellation; the prefactor `(x/2)^n / n!` is a running product, so a value below
//!   the normal range underflows gradually to its true tiny value (or zero), never to noise.
//! - `J_n`, `1 < x < 20`: Miller's backward recurrence (DLMF 3.6(vi), 10.74(iv)) of `J_{n-1} = (2n/x) J_n -
//!   J_{n+1}` from a start order far above both `N` and `x`, normalized by the sum identity
//!   `1 = J_0 + 2 sum_k J_{2k}` (DLMF 10.12.4). Backward recurrence is stable for the minimal solution `J`; the
//!   running values are rescaled before they can overflow.
//! - `J_0, J_1, Y_0, Y_1`, `x >= 20`: Hankel's asymptotic expansion DLMF 10.17.3 with the coefficients
//!   `a_k(nu)` of DLMF 10.17.1, summed until a term falls below `1e-17` (the smallest term at `x = 20` is about
//!   `7e-17`). The phase `x - nu pi/2 - pi/4` is taken by the angle-addition formula on `sin x`, `cos x`, so no
//!   rounded multiple of `pi` enters.
//! - `J_n`, `x >= 20`: forward recurrence from `J_0, J_1` while `n <= x` (both solutions of the recurrence have
//!   the same size there, so errors do not grow exponentially); above `x`, where forward recurrence is unstable for
//!   `J`, a Miller backward sequence is matched to the forward values at orders `floor(x) - 1` and `floor(x)` in
//!   the least-squares sense (the two cannot vanish together, DLMF 10.21(i) interlacing).
//! - `Y_0, Y_1`, `x < 20`: the Neumann series (A&S 9.1.88)
//!   `Y_0 = (2/pi) [ (ln(x/2) + gamma) J_0 - 2 sum_{k>=1} (-1)^k J_{2k} / k ]`, and `Y_1 = -Y_0'` (DLMF 10.6.2)
//!   differentiated term by term with the `J` derivative rule below,
//!   `Y_1 = (2/pi) [ -J_0/x + (ln(x/2) + gamma) J_1 + sum_{k>=1} (-1)^k (J_{2k-1} - J_{2k+1}) / k ]`,
//!   both over the `J` table above.
//! - `Y_n`, every `x`: forward recurrence (DLMF 10.6.1), stable because `Y` is the dominant solution. A value past
//!   the `f64` range is `-inf` (the true sign: `Y_n < 0` wherever `n >> x`).
//! - Derivatives: `C_n' = (C_{n-1} - C_{n+1}) / 2`, `C_0' = -C_1` (DLMF 10.6.1-2), so a table of `0..=N` builds
//!   orders through `N + 1`.
//! - Negative orders: `C_{-n} = (-1)^n C_n` (DLMF 10.4.1), for `J`, `Y`, their derivatives and `H^(1)`.
//!
//! Accuracy against a high-precision series reference (`tests/bessel.rs`) over `0 < x < 1e3`, `0 <= n <= 64`:
//! absolute error below `5e-15` of the modulus `|H_n^(1)(x)|` (the honest measure where `J` or `Y` oscillates
//! through zero), and relative error below `2e-15` for `J_n` above its turning point `n > x`, where it has no zeros.
//!
//! `Y_n` and `H_n^(1)` are singular at `x = 0` and refuse it by name ([`BesselError::Singular`]); `J_n` is defined
//! there. A negative or non-finite `x` is refused.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};

/// The Euler-Mascheroni constant (DLMF 5.2.3).
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// At and above this argument `J_0, J_1, Y_0, Y_1` come from Hankel's expansion; below it from Miller and Neumann.
const ASYMPTOTIC_FROM: f64 = 20.0;

/// At and below this argument `J_n` comes from the power series.
const SERIES_UP_TO: f64 = 1.0;

/// Miller's running values are rescaled by `1 / RESCALE` once they pass it.
const RESCALE: f64 = 1e200;

/// Why a Bessel value was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BesselError {
    /// `x < 0`: these functions are real only for `x >= 0`.
    NegativeArgument { x: f64 },
    /// A NaN or infinite `x`.
    NonFinite { x: f64 },
    /// A complex argument `z = re + i im` with a NaN or infinite part.
    NonFiniteComplex { re: f64, im: f64 },
    /// `function` (`"Y"`, `"H^(1)"` or a derivative of one, or the ratio `"J_0/J_1"`) is singular at `x = 0`
    /// (`z = 0`).
    Singular { function: &'static str },
}

impl std::fmt::Display for BesselError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NegativeArgument { x } => {
                write!(
                    f,
                    "Bessel argument x = {x} is negative; only x >= 0 is supported"
                )
            }
            Self::NonFinite { x } => write!(f, "Bessel argument x = {x} is not finite"),
            Self::NonFiniteComplex { re, im } => {
                write!(f, "Bessel argument z = {re} + {im}i is not finite")
            }
            Self::Singular { function } => {
                write!(
                    f,
                    "Bessel function {function} is singular at x = 0; pass x > 0 (z != 0)"
                )
            }
        }
    }
}

impl std::error::Error for BesselError {}

/// Every order `0..=order_max` of `J`, `Y` and their derivatives at one `x > 0`, indexed by order.
#[derive(Debug, Clone, PartialEq)]
pub struct BesselOrders {
    /// The argument.
    pub x: f64,
    /// `J_n(x)`.
    pub j: Vec<f64>,
    /// `Y_n(x)`.
    pub y: Vec<f64>,
    /// `J_n'(x)`.
    pub j_prime: Vec<f64>,
    /// `Y_n'(x)`.
    pub y_prime: Vec<f64>,
}

impl BesselOrders {
    /// `H_n^(1)(x) = J_n(x) + i Y_n(x)` as `(re, im)`; panics past `order_max`.
    #[must_use]
    pub fn hankel1(&self, n: usize) -> (f64, f64) {
        (self.j[n], self.y[n])
    }

    /// `H_n^(1)'(x) = J_n'(x) + i Y_n'(x)` as `(re, im)`; panics past `order_max`.
    #[must_use]
    pub fn hankel1_prime(&self, n: usize) -> (f64, f64) {
        (self.j_prime[n], self.y_prime[n])
    }
}

/// `J_n(x)` for `n = 0..=order_max` at `x >= 0`.
///
/// # Errors
/// [`BesselError::NegativeArgument`] or [`BesselError::NonFinite`] for an `x` outside `[0, inf)`.
pub fn bessel_j_orders(order_max: usize, x: f64) -> Result<Vec<f64>, BesselError> {
    admit(x)?;
    Ok(j_table(order_max, x))
}

/// `J_n`, `Y_n`, `J_n'`, `Y_n'` for `n = 0..=order_max` at `x > 0`.
///
/// # Errors
/// [`BesselError::Singular`] at `x = 0`; [`BesselError::NegativeArgument`] or [`BesselError::NonFinite`] for an
/// `x` outside `[0, inf)`.
pub fn bessel_orders(order_max: usize, x: f64) -> Result<BesselOrders, BesselError> {
    admit(x)?;
    singular_at_zero(x, "Y")?;
    let top = order_max + 1;
    let (j, y) = jy_tables(top, x);
    let j_prime = derivative(&j);
    let y_prime = derivative(&y);
    let keep = |mut v: Vec<f64>| {
        v.truncate(order_max + 1);
        v
    };
    Ok(BesselOrders {
        x,
        j: keep(j),
        y: keep(y),
        j_prime,
        y_prime,
    })
}

/// `J_n(x)`, any integer order, `x >= 0`.
///
/// # Errors
/// As [`bessel_j_orders`].
pub fn bessel_j(n: i32, x: f64) -> Result<f64, BesselError> {
    let order = n.unsigned_abs() as usize;
    Ok(reflect(n) * bessel_j_orders(order, x)?[order])
}

/// `J_n'(x)`, any integer order, `x >= 0`.
///
/// # Errors
/// As [`bessel_j_orders`].
pub fn bessel_j_prime(n: i32, x: f64) -> Result<f64, BesselError> {
    let order = n.unsigned_abs() as usize;
    let j = bessel_j_orders(order + 1, x)?;
    Ok(reflect(n) * derivative(&j)[order])
}

/// `Y_n(x)`, any integer order, `x > 0`.
///
/// # Errors
/// As [`bessel_orders`].
pub fn bessel_y(n: i32, x: f64) -> Result<f64, BesselError> {
    let order = n.unsigned_abs() as usize;
    Ok(reflect(n) * bessel_orders(order, x)?.y[order])
}

/// `Y_n'(x)`, any integer order, `x > 0`.
///
/// # Errors
/// As [`bessel_orders`], naming `Y'` at `x = 0`.
pub fn bessel_y_prime(n: i32, x: f64) -> Result<f64, BesselError> {
    singular_at_zero(x, "Y'")?;
    let order = n.unsigned_abs() as usize;
    Ok(reflect(n) * bessel_orders(order, x)?.y_prime[order])
}

/// `H_n^(1)(x) = J_n(x) + i Y_n(x)` as `(re, im)`, any integer order, `x > 0`.
///
/// # Errors
/// As [`bessel_orders`], naming `H^(1)` at `x = 0`.
pub fn hankel1(n: i32, x: f64) -> Result<(f64, f64), BesselError> {
    singular_at_zero(x, "H^(1)")?;
    let order = n.unsigned_abs() as usize;
    let (re, im) = bessel_orders(order, x)?.hankel1(order);
    let s = reflect(n);
    Ok((s * re, s * im))
}

/// `H_n^(1)'(x) = J_n'(x) + i Y_n'(x)` as `(re, im)`, any integer order, `x > 0`.
///
/// # Errors
/// As [`bessel_orders`], naming `H^(1)'` at `x = 0`.
pub fn hankel1_prime(n: i32, x: f64) -> Result<(f64, f64), BesselError> {
    singular_at_zero(x, "H^(1)'")?;
    let order = n.unsigned_abs() as usize;
    let (re, im) = bessel_orders(order, x)?.hankel1_prime(order);
    let s = reflect(n);
    Ok((s * re, s * im))
}

fn admit(x: f64) -> Result<(), BesselError> {
    if !x.is_finite() {
        return Err(BesselError::NonFinite { x });
    }
    if x < 0.0 {
        return Err(BesselError::NegativeArgument { x });
    }
    Ok(())
}

fn singular_at_zero(x: f64, function: &'static str) -> Result<(), BesselError> {
    if x == 0.0 {
        return Err(BesselError::Singular { function });
    }
    Ok(())
}

/// `(-1)^n` for a negative order, `1` otherwise (DLMF 10.4.1).
fn reflect(n: i32) -> f64 {
    if n < 0 && n % 2 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `C_n' = (C_{n-1} - C_{n+1}) / 2`, `C_0' = -C_1`, for `n = 0..table.len() - 1`.
fn derivative(table: &[f64]) -> Vec<f64> {
    (0..table.len() - 1)
        .map(|n| {
            let below = if n == 0 { -table[1] } else { table[n - 1] };
            let above = table[n + 1];
            let half_difference = 0.5 * (below - above);
            if half_difference.is_nan() {
                // Both past the f64 range on the dominant (Y) side: the derivative is past it with the other sign.
                -above
            } else {
                half_difference
            }
        })
        .collect()
}

/// `J_n(x)` for `n = 0..=top`, `x >= 0`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn j_table(top: usize, x: f64) -> Vec<f64> {
    if x == 0.0 {
        let mut j = vec![0.0; top + 1];
        j[0] = 1.0;
        return j;
    }
    if x <= SERIES_UP_TO {
        return (0..=top)
            .scan(1.0, |prefactor, n| {
                if n > 0 {
                    *prefactor *= 0.5 * x / n as f64;
                }
                Some(*prefactor * series_sum(n, x))
            })
            .collect();
    }
    if x < ASYMPTOTIC_FROM {
        return miller_normalized(top, x);
    }
    let mut j = vec![0.0; top.max(1) + 1];
    let (p0, q0) = hankel_pq(0.0, x);
    let (p1, q1) = hankel_pq(1.0, x);
    let (j0, _) = hankel_jy(0, p0, q0, x);
    let (j1, _) = hankel_jy(1, p1, q1, x);
    j[0] = j0;
    j[1] = j1;
    let turning = x.floor() as usize;
    for n in 1..top.min(turning) {
        j[n + 1] = 2.0 * n as f64 / x * j[n] - j[n - 1];
    }
    if top > turning {
        let backward = miller(top, x, turning - 1);
        let (j_low, j_high) = (j[turning - 1], j[turning]);
        let scale = (j_low * j_low + j_high * j_high)
            / (backward[turning - 1] * j_low + backward[turning] * j_high);
        for n in turning + 1..=top {
            j[n] = backward[n] * scale;
        }
    }
    j.truncate(top + 1);
    j
}

/// `sum_k (-x^2/4)^k n! / (k! (n+k)!)`, the power series of `J_n` without its prefactor (DLMF 10.2.2).
#[allow(clippy::cast_precision_loss)]
fn series_sum(n: usize, x: f64) -> f64 {
    let q = -0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1.. {
        term *= q / (k as f64 * (n + k) as f64);
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    sum
}

/// Miller's start order for a table through `top` at `x`: far enough above both that the start's error has decayed
/// below the `f64` resolution at every order kept (DLMF 3.6(vi)).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(super) fn miller_start(top: usize, x: f64) -> usize {
    let reach = x.ceil() as usize;
    let start = top.max(reach) + 30 + reach + (40.0 * top as f64).sqrt() as usize;
    start + start % 2
}

/// The backward recurrence from a start above `top`, proportional to `J_n` for `n = low..=top` (entries below `low`
/// are zero); the scale is arbitrary and the values are rescaled before they overflow.
#[allow(clippy::cast_precision_loss)]
fn miller(top: usize, x: f64, low: usize) -> Vec<f64> {
    let start = miller_start(top, x);
    let mut b = vec![0.0; top + 1];
    let (mut above, mut here) = (0.0, 1.0_f64);
    for n in (low..start).rev() {
        let next = 2.0 * (n + 1) as f64 / x * here - above;
        above = here;
        here = next;
        if n <= top {
            b[n] = here;
        }
        if here.abs() > RESCALE {
            here /= RESCALE;
            above /= RESCALE;
            for v in &mut b[n.min(top + 1)..] {
                *v /= RESCALE;
            }
        }
    }
    b
}

/// `J_n(x)`, `n = 0..=top`, by Miller's recurrence normalized with `1 = J_0 + 2 sum_k J_{2k}` (DLMF 10.12.4).
#[allow(clippy::cast_precision_loss)]
fn miller_normalized(top: usize, x: f64) -> Vec<f64> {
    let start = miller_start(top, x);
    let mut b = vec![0.0; top + 1];
    let (mut above, mut here) = (0.0, 1.0_f64);
    // `start` is even, so the sum collects J_start first and every even order below it.
    let mut sum = 2.0 * here;
    for n in (0..start).rev() {
        let next = 2.0 * (n + 1) as f64 / x * here - above;
        above = here;
        here = next;
        if n <= top {
            b[n] = here;
        }
        if n % 2 == 0 {
            sum += if n == 0 { here } else { 2.0 * here };
        }
        if here.abs() > RESCALE {
            here /= RESCALE;
            above /= RESCALE;
            sum /= RESCALE;
            for v in &mut b[n.min(top + 1)..] {
                *v /= RESCALE;
            }
        }
    }
    for v in &mut b {
        *v /= sum;
    }
    b
}

/// Hankel's `P(nu, x)`, `Q(nu, x)` of DLMF 10.17.3 with the coefficients `a_k(nu)` of DLMF 10.17.1.
#[allow(clippy::cast_precision_loss)]
fn hankel_pq(nu: f64, x: f64) -> (f64, f64) {
    let mu = 4.0 * nu * nu;
    let (mut p, mut q) = (1.0, 0.0);
    let mut term = 1.0_f64;
    let mut k = 1_u32;
    loop {
        let odd = f64::from(2 * k - 1);
        let next = term * (mu - odd * odd) / (f64::from(k) * 8.0 * x);
        if next.abs() > term.abs() {
            break; // past the smallest term: the expansion is asymptotic, not convergent
        }
        term = next;
        // P = a_0 - a_2/x^2 + a_4/x^4 - ..., Q = a_1/x - a_3/x^3 + ...: the sign flips every second k.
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
        if term.abs() < 1e-17 {
            break;
        }
        k += 1;
    }
    (p, q)
}

/// `(J_nu, Y_nu)` for `nu` in `{0, 1}` from Hankel's `P`, `Q` (DLMF 10.17.3), with `omega = x - nu pi/2 - pi/4`
/// expanded by angle addition.
fn hankel_jy(nu: u8, p: f64, q: f64, x: f64) -> (f64, f64) {
    let (sin_x, cos_x) = x.sin_cos();
    let (cos_w, sin_w) = if nu == 0 {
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
    let amplitude = (FRAC_2_PI / x).sqrt();
    (
        amplitude * (p * cos_w - q * sin_w),
        amplitude * (p * sin_w + q * cos_w),
    )
}

/// `J_n` and `Y_n` for `n = 0..=top` (`top >= 1`) at `x > 0`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn jy_tables(top: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0.0; top + 1];
    let j = if x < ASYMPTOTIC_FROM {
        // The Neumann series needs J_{2k} until it is negligible against J_0, J_1: 40 orders past x.
        let reach = top.max(x.ceil() as usize + 40);
        let mut j = j_table(reach, x);
        let log_term = (0.5 * x).ln() + EULER_GAMMA;
        let (mut s0, mut s1) = (0.0, 0.0);
        let mut k = 1;
        while 2 * k < reach {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            s0 += sign * j[2 * k] / k as f64;
            s1 += sign * (j[2 * k - 1] - j[2 * k + 1]) / k as f64;
            k += 1;
        }
        y[0] = FRAC_2_PI * (log_term * j[0] - 2.0 * s0);
        y[1] = FRAC_2_PI * (-j[0] / x + log_term * j[1] + s1);
        j.truncate(top + 1);
        j
    } else {
        let (p0, q0) = hankel_pq(0.0, x);
        let (p1, q1) = hankel_pq(1.0, x);
        y[0] = hankel_jy(0, p0, q0, x).1;
        y[1] = hankel_jy(1, p1, q1, x).1;
        j_table(top, x)
    };
    for n in 1..top {
        y[n + 1] = if y[n].is_finite() {
            2.0 * n as f64 / x * y[n] - y[n - 1]
        } else {
            f64::NEG_INFINITY
        };
    }
    (j, y)
}
