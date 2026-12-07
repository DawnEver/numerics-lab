//! The single-direction forward-mode dual number.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::{fmath, Real};

/// A single-direction forward-mode dual number `0 + 1 * eps` (`eps^2 = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual(pub f64, pub f64);

impl Dual {
    /// Construct a dual number from `(value, derivative)`.
    #[must_use]
    pub const fn new(v: f64, d: f64) -> Self {
        Self(v, d)
    }
}

impl PartialOrd for Dual {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0, self.1 * o.0 + self.0 * o.1)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Dual {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        Self(self.0 / o.0, (self.1 * o.0 - self.0 * o.1) / (o.0 * o.0))
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}

impl Real for Dual {
    fn constant(value: f64) -> Self {
        Self(value, 0.0)
    }

    fn value(self) -> f64 {
        self.0
    }

    fn sin(self) -> Self {
        let (s, c) = fmath::sin_cos(self.0);
        Self(s, self.1 * c)
    }

    fn cos(self) -> Self {
        let (s, c) = fmath::sin_cos(self.0);
        Self(c, -self.1 * s)
    }

    fn sqrt(self) -> Self {
        let root = self.0.sqrt();
        let d = if root > 0.0 {
            self.1 / (2.0 * root)
        } else {
            0.0
        };
        Self(root, d)
    }

    fn atan2(self, x: Self) -> Self {
        let r2 = self.0 * self.0 + x.0 * x.0;
        let d = if r2 > 0.0 {
            (x.0 * self.1 - self.0 * x.1) / r2
        } else {
            0.0
        };
        Self(fmath::atan2(self.0, x.0), d)
    }
}
