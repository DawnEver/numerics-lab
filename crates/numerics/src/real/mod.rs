//! The number type a kernel is generic over, so a gradient comes from evaluating the same kernel on a dual number.
//!
//! [`Real`] is implemented for `f64`, the forward-mode [`Dual`] and the multi-lane [`Lanes`]. Every transcendental
//! (value and slope) is computed through [`fmath`], so each implementation is bit-reproducible across platforms.

use std::ops::{Add, Div, Mul, Neg, Sub};

mod dual;
pub mod finite;
pub mod fmath;
mod lanes;

pub use dual::Dual;
pub use finite::{
    finite_argmax, finite_argmin, finite_clamp, finite_cmp, finite_max, finite_max_pair,
    finite_min, finite_min_pair, sort_finite, Finite, FiniteError, NonNegative, Positive,
};
pub use lanes::{Lanes, LANES};

/// A real number a generic kernel computes with.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The constant `value` (no derivative part).
    fn constant(value: f64) -> Self;
    /// The value part, for decisions (comparisons, branch choices) that never carry a derivative.
    fn value(self) -> f64;
    /// The sine.
    #[must_use]
    fn sin(self) -> Self;
    /// The cosine.
    #[must_use]
    fn cos(self) -> Self;
    /// The square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// The four-quadrant arctangent of `self / x`.
    #[must_use]
    fn atan2(self, x: Self) -> Self;
}

/// THE arcsine, in `[-pi/2, pi/2]`: `atan2(x, sqrt(1 - x^2))`, so it carries the derivative of any
/// [`Real`] through the trait's own [`Real::atan2`] and [`Real::sqrt`].
#[must_use]
pub fn asin<T: Real>(x: T) -> T {
    x.atan2((T::constant(1.0) - x * x).sqrt())
}

impl Real for f64 {
    fn constant(value: f64) -> Self {
        value
    }

    fn value(self) -> f64 {
        self
    }

    fn sin(self) -> Self {
        fmath::sin(self)
    }

    fn cos(self) -> Self {
        fmath::cos(self)
    }

    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    fn atan2(self, x: Self) -> Self {
        fmath::atan2(self, x)
    }
}
