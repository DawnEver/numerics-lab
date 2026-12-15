//! The multi-lane forward-mode dual number: one primal value, [`LANES`] directional derivatives.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::{fmath, Real};

/// Number of directional derivative lanes carried in one [`Lanes`] forward pass.
pub const LANES: usize = 8;

/// Multi-lane forward-mode dual number `v + sum_i d[i] eps_i` (`eps_i eps_j = 0`).
///
/// Each lane evaluates the exact same formula on the same `f64` operands as [`Dual`](super::Dual), so lane `i`
/// is bit-for-bit identical to a single-lane [`Dual`](super::Dual) pass seeded identically while computing the
/// primal value `v` once for all [`LANES`] directions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lanes {
    pub v: f64,
    pub d: [f64; LANES],
}

impl Lanes {
    /// Construct from explicit `(value, derivatives)`.
    #[must_use]
    pub const fn new(v: f64, d: [f64; LANES]) -> Self {
        Self { v, d }
    }

    /// Construct `v` seeded with `1.0` in `lane` (or all zeros when `None`).
    #[must_use]
    pub fn seeded(v: f64, lane: Option<usize>) -> Self {
        let mut d = [0.0; LANES];
        if let Some(i) = lane {
            d[i] = 1.0;
        }
        Self { v, d }
    }

    fn map(self, f: impl Fn(f64) -> f64) -> [f64; LANES] {
        self.d.map(f)
    }

    fn zip(self, o: Self, f: impl Fn(f64, f64) -> f64) -> [f64; LANES] {
        std::array::from_fn(|i| f(self.d[i], o.d[i]))
    }
}

impl PartialOrd for Lanes {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.v.partial_cmp(&other.v)
    }
}

impl Add for Lanes {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.v + o.v, self.zip(o, |a, b| a + b))
    }
}

impl Sub for Lanes {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.v - o.v, self.zip(o, |a, b| a - b))
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for Lanes {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let (sv, ov) = (self.v, o.v);
        Self::new(sv * ov, self.zip(o, |a, b| a * ov + sv * b))
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Lanes {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let (sv, ov) = (self.v, o.v);
        Self::new(sv / ov, self.zip(o, |a, b| (a * ov - sv * b) / (ov * ov)))
    }
}

impl Neg for Lanes {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.v, self.map(|a| -a))
    }
}

impl Real for Lanes {
    fn constant(value: f64) -> Self {
        Self::new(value, [0.0; LANES])
    }

    fn value(self) -> f64 {
        self.v
    }

    fn sin(self) -> Self {
        let (s, c) = fmath::sin_cos(self.v);
        Self::new(s, self.map(|a| a * c))
    }

    fn cos(self) -> Self {
        let (s, c) = fmath::sin_cos(self.v);
        Self::new(c, self.map(|a| -a * s))
    }

    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        Self::new(r, self.map(|a| if r > 0.0 { a / (2.0 * r) } else { 0.0 }))
    }

    fn atan2(self, x: Self) -> Self {
        let (sv, xv) = (self.v, x.v);
        let r2 = sv * sv + xv * xv;
        Self::new(
            fmath::atan2(sv, xv),
            self.zip(x, |a, b| {
                if r2 > 0.0 {
                    (xv * a - sv * b) / r2
                } else {
                    0.0
                }
            }),
        )
    }
}
