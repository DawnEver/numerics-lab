//! Platform-independent transcendentals: bit-identical results on every target.
//!
//! `f64::{sin, cos, atan2, acos, hypot, powf, exp, ln}` lower to the C runtime, whose last-ulp rounding differs
//! between the MSVC CRT and glibc; a decision near a threshold then differs by OS. These route through the pure-Rust
//! `libm` crate, bit-identical on every target, and every [`Real`](super::Real) computes its transcendentals through
//! them. `sqrt` is IEEE-754 correctly rounded and stays `f64::sqrt`. The guard is `tests/real_numbers.rs`.

/// The sine.
#[inline]
#[must_use]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

/// The cosine.
#[inline]
#[must_use]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// The sine and cosine from one argument reduction, bit-identical to [`sin`] and [`cos`].
#[inline]
#[must_use]
pub fn sin_cos(x: f64) -> (f64, f64) {
    libm::sincos(x)
}

/// The four-quadrant arctangent of `y / x`, in `[-pi, pi]`.
#[inline]
#[must_use]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// The arccosine, in `[0, pi]`.
#[inline]
#[must_use]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

/// `sqrt(x^2 + y^2)` without intermediate overflow or underflow.
#[inline]
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// `x` raised to the real power `y`.
#[inline]
#[must_use]
pub fn powf(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// The natural exponential.
#[inline]
#[must_use]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// The natural logarithm.
#[inline]
#[must_use]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// The error function `(2 / sqrt(pi)) * int_0^x exp(-t^2) dt`.
#[inline]
#[must_use]
pub fn erf(x: f64) -> f64 {
    libm::erf(x)
}

/// The complementary error function `1 - erf(x)`, accurate for large positive `x`.
#[inline]
#[must_use]
pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}
