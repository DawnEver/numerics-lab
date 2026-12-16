//! Pure-Rust double-precision complex scalar (`Complex64`), available regardless of feature flags.
//!
//! Keeps thread-free modules such as [`crate::special`] independent of optional linear-algebra
//! dependencies while converting cleanly to and from `faer::c64` when the `threaded` feature is on.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A double-precision complex number `re + i im`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Imaginary unit `0 + 1i`.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Construct `re + i im`.
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex conjugate `re - i im`.
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Euclidean modulus `sqrt(re^2 + im^2)`, overflow-safe via `f64::hypot`.
    #[must_use]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Squared modulus `re^2 + im^2`.
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re.mul_add(self.re, self.im * self.im)
    }

    /// Principal square root with non-negative real part and imaginary part sharing the sign of `im`.
    #[must_use]
    pub fn sqrt(self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return Self::new(0.0, self.im);
        }
        let r = self.norm();
        if self.re >= 0.0 {
            let u = f64::midpoint(r, self.re).sqrt();
            Self::new(u, self.im / (2.0 * u))
        } else {
            let v = f64::midpoint(r, -self.re).sqrt().copysign(self.im);
            Self::new(self.im / (2.0 * v), v)
        }
    }
}

impl fmt::Display for Complex64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im.is_sign_negative() {
            write!(f, "{} - {}i", self.re, -self.im)
        } else {
            write!(f, "{} + {}i", self.re, self.im)
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Add for Complex64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Add<f64> for Complex64 {
    type Output = Self;

    fn add(self, rhs: f64) -> Self {
        Self::new(self.re + rhs, self.im)
    }
}

impl AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Sub<f64> for Complex64 {
    type Output = Self;

    fn sub(self, rhs: f64) -> Self {
        Self::new(self.re - rhs, self.im)
    }
}

impl SubAssign for Complex64 {
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl MulAssign for Complex64 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Div for Complex64 {
    type Output = Self;

    /// Overflow-safe complex division (Smith's scaling).
    fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            let ratio = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * ratio;
            Self::new(
                (self.re + self.im * ratio) / denom,
                (self.im - self.re * ratio) / denom,
            )
        } else {
            let ratio = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * ratio;
            Self::new(
                (self.re * ratio + self.im) / denom,
                (self.im * ratio - self.re) / denom,
            )
        }
    }
}

impl Div<f64> for Complex64 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

impl DivAssign<f64> for Complex64 {
    fn div_assign(&mut self, rhs: f64) {
        self.re /= rhs;
        self.im /= rhs;
    }
}

#[cfg(feature = "threaded")]
impl From<faer::c64> for Complex64 {
    fn from(z: faer::c64) -> Self {
        Self::new(z.re, z.im)
    }
}

#[cfg(feature = "threaded")]
impl From<Complex64> for faer::c64 {
    fn from(z: Complex64) -> Self {
        Self::new(z.re, z.im)
    }
}

#[cfg(test)]
mod tests {
    use super::Complex64;

    #[test]
    fn smith_division_survives_large_magnitudes() {
        let a = Complex64::new(1e200, -2e200);
        let b = Complex64::new(3e200, 4e200);
        let q = a / b;
        // (1 - 2i) / (3 + 4i) = (3 - 8 + (-6 - 4)i) / 25 = -0.2 - 0.4i
        assert!((q.re - (-0.2)).abs() < 1e-15);
        assert!((q.im - (-0.4)).abs() < 1e-15);
    }

    #[test]
    fn principal_square_root_matches_all_quadrants() {
        for (re, im) in [
            (3.0, 4.0),
            (3.0, -4.0),
            (-3.0, 4.0),
            (-3.0, -4.0),
            (-9.0, 0.0),
            (0.0, 2.0),
            (0.0, -2.0),
            (0.0, 0.0),
        ] {
            let z = Complex64::new(re, im);
            let s = z.sqrt();
            assert!(s.re >= 0.0);
            let sq = s * s;
            assert!((sq.re - z.re).abs() < 1e-14);
            assert!((sq.im - z.im).abs() < 1e-14);
        }
    }

    #[cfg(feature = "threaded")]
    #[test]
    fn agrees_with_faer_c64_across_operations() {
        let pairs = [
            ((1.25, -2.5), (-0.75, 3.125)),
            ((-4.0, -0.5), (0.25, -1.5)),
            ((1e-8, 2.0), (-3.0, 1e-8)),
        ];
        for ((ar, ai), (br, bi)) in pairs {
            let (a, b) = (Complex64::new(ar, ai), Complex64::new(br, bi));
            let (fa, fb) = (faer::c64::new(ar, ai), faer::c64::new(br, bi));
            for (got, want) in [
                (a + b, Complex64::from(fa + fb)),
                (a - b, Complex64::from(fa - fb)),
                (a * b, Complex64::from(fa * fb)),
                (a / b, Complex64::from(fa / fb)),
                (a.conj(), Complex64::from(fa.conj())),
                (a.sqrt(), Complex64::from(fa.sqrt())),
            ] {
                let scale = 1.0 + want.norm();
                assert!((got - want).norm() <= 1e-14 * scale, "{got} vs {want}");
            }
            assert!((a.norm() - fa.norm()).abs() <= 1e-15 * (1.0 + fa.norm()));
            assert_eq!(faer::c64::from(a), fa);
        }
    }
}
