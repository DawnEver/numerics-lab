//! Checked finite real values and NaN-refusing comparisons and reductions.
//!
//! Raw IEEE-754 operations such as `f64::min`, `f64::max`, `f64::clamp`, and
//! `partial_cmp(...).unwrap_or(Ordering::Equal)` can silently absorb `NaN` or treat
//! non-finite values as ordered. This module provides:
//!
//! - Total-ordered newtypes [`Finite`], [`NonNegative`], and [`Positive`] that reject
//!   non-finite (and out-of-domain) values at construction, normalizing `-0.0` to `+0.0`
//!   so [`Eq`], [`Ord`], and [`std::hash::Hash`] are mutually consistent.
//! - NaN-refusing pair and slice operations ([`finite_cmp`], [`finite_min_pair`],
//!   [`finite_max_pair`], [`finite_clamp`], [`finite_min`], [`finite_max`],
//!   [`finite_argmin`], [`finite_argmax`], and [`sort_finite`]) that return a named
//!   [`FiniteError`] instead of dropping `NaN` or panicking.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Refusal returned when a finite-domain invariant or ordered comparison fails.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FiniteError {
    /// A scalar operand was `NaN`, `+inf`, or `-inf`.
    NonFinite {
        /// The offending floating-point value.
        value: f64,
    },
    /// An element of a slice was `NaN`, `+inf`, or `-inf`.
    NonFiniteAt {
        /// Zero-based index of the first non-finite element.
        index: usize,
        /// The offending floating-point value.
        value: f64,
    },
    /// A value required to be strictly positive was zero or negative.
    NotPositive {
        /// The offending floating-point value.
        value: f64,
    },
    /// A value required to be non-negative was strictly negative.
    Negative {
        /// The offending floating-point value.
        value: f64,
    },
    /// A reduction requiring at least one element received an empty slice.
    Empty,
    /// A clamping interval had `low > high`.
    InvertedBounds {
        /// Lower bound supplied.
        low: f64,
        /// Upper bound supplied.
        high: f64,
    },
}

impl fmt::Display for FiniteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite { value } => write!(f, "expected a finite real value, got {value}"),
            Self::NonFiniteAt { index, value } => {
                write!(
                    f,
                    "expected finite real values, got {value} at index {index}"
                )
            }
            Self::NotPositive { value } => {
                write!(f, "expected a strictly positive finite value, got {value}")
            }
            Self::Negative { value } => {
                write!(f, "expected a non-negative finite value, got {value}")
            }
            Self::Empty => f.write_str("expected a non-empty slice of finite values"),
            Self::InvertedBounds { low, high } => {
                write!(
                    f,
                    "expected clamp bounds with low <= high, got [{low}, {high}]"
                )
            }
        }
    }
}

impl std::error::Error for FiniteError {}

/// Canonicalize `-0.0` to `+0.0` so `Eq`, `Ord`, and `Hash` agree on zero.
#[inline]
const fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// A guaranteed-finite `f64` with canonical zero (`+0.0`), total ordering, and hashing.
#[derive(Debug, Clone, Copy)]
pub struct Finite(f64);

impl Finite {
    /// Additive identity (`0.0`).
    pub const ZERO: Self = Self(0.0);
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(1.0);

    /// Construct a [`Finite`] value, refusing `NaN` and infinities.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if `value` is not finite.
    #[inline]
    pub fn new(value: f64) -> Result<Self, FiniteError> {
        if !value.is_finite() {
            return Err(FiniteError::NonFinite { value });
        }
        Ok(Self(normalize_zero(value)))
    }

    /// Return the underlying finite `f64`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Return the non-negative magnitude `|self|`.
    #[inline]
    #[must_use]
    pub const fn abs(self) -> NonNegative {
        NonNegative(self.0.abs())
    }

    /// Return the negated finite value (`-0.0` normalized to `+0.0`).
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        Self(normalize_zero(-self.0))
    }

    /// Checked addition, refusing overflow to infinity.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if the sum overflows to non-finite.
    #[inline]
    pub fn checked_add(self, rhs: Self) -> Result<Self, FiniteError> {
        Self::new(self.0 + rhs.0)
    }

    /// Checked subtraction, refusing overflow to infinity.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if the difference overflows to non-finite.
    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Result<Self, FiniteError> {
        Self::new(self.0 - rhs.0)
    }

    /// Checked multiplication, refusing overflow to infinity.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if the product overflows to non-finite.
    #[inline]
    pub fn checked_mul(self, rhs: Self) -> Result<Self, FiniteError> {
        Self::new(self.0 * rhs.0)
    }

    /// Checked division, refusing division by zero and overflow to infinity.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if the quotient is not finite.
    #[inline]
    pub fn checked_div(self, rhs: Self) -> Result<Self, FiniteError> {
        Self::new(self.0 / rhs.0)
    }
}

impl PartialEq for Finite {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Finite {}

impl PartialOrd for Finite {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Finite {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for Finite {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for Finite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl From<Finite> for f64 {
    #[inline]
    fn from(value: Finite) -> Self {
        value.0
    }
}

impl TryFrom<f64> for Finite {
    type Error = FiniteError;

    #[inline]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// A guaranteed-finite, non-negative `f64` (`>= 0.0`, canonical `+0.0`).
#[derive(Debug, Clone, Copy)]
pub struct NonNegative(f64);

impl NonNegative {
    /// Zero (`0.0`).
    pub const ZERO: Self = Self(0.0);

    /// Construct a [`NonNegative`] value.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if `value` is not finite, or
    /// [`FiniteError::Negative`] if `value < 0.0`.
    #[inline]
    pub fn new(value: f64) -> Result<Self, FiniteError> {
        if !value.is_finite() {
            return Err(FiniteError::NonFinite { value });
        }
        if value < 0.0 {
            return Err(FiniteError::Negative { value });
        }
        Ok(Self(normalize_zero(value)))
    }

    /// Return the underlying non-negative `f64`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// View this value as a [`Finite`].
    #[inline]
    #[must_use]
    pub const fn as_finite(self) -> Finite {
        Finite(self.0)
    }

    /// Return the non-negative square root (always finite for finite non-negative input).
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        Self(normalize_zero(self.0.sqrt()))
    }
}

impl PartialEq for NonNegative {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for NonNegative {}

impl PartialOrd for NonNegative {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NonNegative {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for NonNegative {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for NonNegative {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl From<NonNegative> for Finite {
    #[inline]
    fn from(value: NonNegative) -> Self {
        value.as_finite()
    }
}

impl From<NonNegative> for f64 {
    #[inline]
    fn from(value: NonNegative) -> Self {
        value.0
    }
}

impl TryFrom<f64> for NonNegative {
    type Error = FiniteError;

    #[inline]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// A guaranteed-finite, strictly positive `f64` (`> 0.0`).
#[derive(Debug, Clone, Copy)]
pub struct Positive(f64);

impl Positive {
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(1.0);

    /// Construct a [`Positive`] value.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if `value` is not finite, or
    /// [`FiniteError::NotPositive`] if `value <= 0.0`.
    #[inline]
    pub fn new(value: f64) -> Result<Self, FiniteError> {
        if !value.is_finite() {
            return Err(FiniteError::NonFinite { value });
        }
        if value <= 0.0 {
            return Err(FiniteError::NotPositive { value });
        }
        Ok(Self(value))
    }

    /// Return the underlying positive `f64`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// View this value as a [`Finite`].
    #[inline]
    #[must_use]
    pub const fn as_finite(self) -> Finite {
        Finite(self.0)
    }

    /// View this value as a [`NonNegative`].
    #[inline]
    #[must_use]
    pub const fn as_non_negative(self) -> NonNegative {
        NonNegative(self.0)
    }

    /// Checked reciprocal `1.0 / self`, refusing overflow to infinity or underflow to zero.
    ///
    /// # Errors
    /// Returns [`FiniteError::NonFinite`] if `1.0 / self` overflows to infinity, or
    /// [`FiniteError::NotPositive`] if it underflows to `0.0`.
    #[inline]
    pub fn recip(self) -> Result<Self, FiniteError> {
        Self::new(self.0.recip())
    }
}

impl PartialEq for Positive {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Positive {}

impl PartialOrd for Positive {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Positive {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for Positive {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for Positive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl From<Positive> for NonNegative {
    #[inline]
    fn from(value: Positive) -> Self {
        value.as_non_negative()
    }
}

impl From<Positive> for Finite {
    #[inline]
    fn from(value: Positive) -> Self {
        value.as_finite()
    }
}

impl From<Positive> for f64 {
    #[inline]
    fn from(value: Positive) -> Self {
        value.0
    }
}

impl TryFrom<f64> for Positive {
    type Error = FiniteError;

    #[inline]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Compare two `f64` values, refusing any non-finite operand and treating `-0.0 == +0.0`.
///
/// # Errors
/// Returns [`FiniteError::NonFinite`] if either `a` or `b` is not finite.
#[inline]
pub fn finite_cmp(a: f64, b: f64) -> Result<Ordering, FiniteError> {
    let lhs = Finite::new(a)?;
    let rhs = Finite::new(b)?;
    Ok(lhs.cmp(&rhs))
}

/// Minimum of two finite `f64` values, refusing `NaN` and infinities.
///
/// # Errors
/// Returns [`FiniteError::NonFinite`] if either `a` or `b` is not finite.
#[inline]
pub fn finite_min_pair(a: f64, b: f64) -> Result<f64, FiniteError> {
    let lhs = Finite::new(a)?;
    let rhs = Finite::new(b)?;
    Ok(lhs.min(rhs).get())
}

/// Maximum of two finite `f64` values, refusing `NaN` and infinities.
///
/// # Errors
/// Returns [`FiniteError::NonFinite`] if either `a` or `b` is not finite.
#[inline]
pub fn finite_max_pair(a: f64, b: f64) -> Result<f64, FiniteError> {
    let lhs = Finite::new(a)?;
    let rhs = Finite::new(b)?;
    Ok(lhs.max(rhs).get())
}

/// Clamp `value` to `[low, high]`, refusing non-finite operands and inverted bounds `low > high`.
///
/// # Errors
/// Returns [`FiniteError::NonFinite`] if any operand is not finite, or
/// [`FiniteError::InvertedBounds`] if `low > high`.
#[inline]
pub fn finite_clamp(value: f64, low: f64, high: f64) -> Result<f64, FiniteError> {
    let val = Finite::new(value)?;
    let lo = Finite::new(low)?;
    let hi = Finite::new(high)?;
    if lo > hi {
        return Err(FiniteError::InvertedBounds {
            low: lo.get(),
            high: hi.get(),
        });
    }
    Ok(val.max(lo).min(hi).get())
}

/// Index of the first minimum value in a non-empty slice of finite `f64`s.
///
/// Every element is checked for finiteness; ties preserve the earliest index.
///
/// # Errors
/// Returns [`FiniteError::Empty`] if `values` is empty, or [`FiniteError::NonFiniteAt`] naming
/// the first non-finite element.
pub fn finite_argmin(values: &[f64]) -> Result<usize, FiniteError> {
    if values.is_empty() {
        return Err(FiniteError::Empty);
    }
    let mut best_index = 0_usize;
    let mut best_value = Finite::new(values[0]).map_err(|_| FiniteError::NonFiniteAt {
        index: 0,
        value: values[0],
    })?;
    for (index, &raw) in values.iter().enumerate().skip(1) {
        let candidate =
            Finite::new(raw).map_err(|_| FiniteError::NonFiniteAt { index, value: raw })?;
        if candidate < best_value {
            best_index = index;
            best_value = candidate;
        }
    }
    Ok(best_index)
}

/// Index of the first maximum value in a non-empty slice of finite `f64`s.
///
/// Every element is checked for finiteness; ties preserve the earliest index.
///
/// # Errors
/// Returns [`FiniteError::Empty`] if `values` is empty, or [`FiniteError::NonFiniteAt`] naming
/// the first non-finite element.
pub fn finite_argmax(values: &[f64]) -> Result<usize, FiniteError> {
    if values.is_empty() {
        return Err(FiniteError::Empty);
    }
    let mut best_index = 0_usize;
    let mut best_value = Finite::new(values[0]).map_err(|_| FiniteError::NonFiniteAt {
        index: 0,
        value: values[0],
    })?;
    for (index, &raw) in values.iter().enumerate().skip(1) {
        let candidate =
            Finite::new(raw).map_err(|_| FiniteError::NonFiniteAt { index, value: raw })?;
        if candidate > best_value {
            best_index = index;
            best_value = candidate;
        }
    }
    Ok(best_index)
}

/// Minimum value in a non-empty slice of finite `f64`s (`-0.0` normalized to `+0.0`).
///
/// # Errors
/// Returns [`FiniteError::Empty`] if `values` is empty, or [`FiniteError::NonFiniteAt`] naming
/// the first non-finite element.
pub fn finite_min(values: &[f64]) -> Result<f64, FiniteError> {
    let idx = finite_argmin(values)?;
    Ok(normalize_zero(values[idx]))
}

/// Maximum value in a non-empty slice of finite `f64`s (`-0.0` normalized to `+0.0`).
///
/// # Errors
/// Returns [`FiniteError::Empty`] if `values` is empty, or [`FiniteError::NonFiniteAt`] naming
/// the first non-finite element.
pub fn finite_max(values: &[f64]) -> Result<f64, FiniteError> {
    let idx = finite_argmax(values)?;
    Ok(normalize_zero(values[idx]))
}

/// Sort `values` in ascending order after verifying every entry is finite.
///
/// On error `values` is left unmodified.
///
/// # Errors
/// Returns [`FiniteError::NonFiniteAt`] naming the first non-finite element.
pub fn sort_finite(values: &mut [f64]) -> Result<(), FiniteError> {
    for (index, &raw) in values.iter().enumerate() {
        if !raw.is_finite() {
            return Err(FiniteError::NonFiniteAt { index, value: raw });
        }
    }
    for value in values.iter_mut() {
        *value = normalize_zero(*value);
    }
    values.sort_by(f64::total_cmp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn finite_normalizes_negative_zero_and_refuses_non_finite() {
        let pos_zero = Finite::new(0.0).unwrap();
        let neg_zero = Finite::new(-0.0).unwrap();
        assert_eq!(pos_zero, neg_zero);
        assert_eq!(pos_zero.cmp(&neg_zero), Ordering::Equal);
        assert_eq!(neg_zero.get().to_bits(), 0.0_f64.to_bits());
        let mut set = HashSet::new();
        set.insert(pos_zero);
        assert!(set.contains(&neg_zero));

        assert!(matches!(
            Finite::new(f64::NAN),
            Err(FiniteError::NonFinite { .. })
        ));
        assert_eq!(
            Finite::new(f64::INFINITY),
            Err(FiniteError::NonFinite {
                value: f64::INFINITY
            })
        );
        assert_eq!(
            Finite::new(f64::NEG_INFINITY),
            Err(FiniteError::NonFinite {
                value: f64::NEG_INFINITY
            })
        );
    }

    #[test]
    fn finite_checked_arithmetic_refuses_overflow_and_zero_division() {
        let big = Finite::new(f64::MAX).unwrap();
        assert!(big.checked_add(big).is_err());
        assert!(big.checked_mul(Finite::new(2.0).unwrap()).is_err());
        assert!(Finite::ONE.checked_div(Finite::ZERO).is_err());
        assert_eq!(
            Finite::new(3.0)
                .unwrap()
                .checked_sub(Finite::new(1.5).unwrap())
                .unwrap()
                .get(),
            1.5
        );
    }

    #[test]
    fn positive_and_non_negative_enforce_domains() {
        assert_eq!(NonNegative::new(-0.0).unwrap(), NonNegative::ZERO);
        assert_eq!(
            NonNegative::new(-1e-12),
            Err(FiniteError::Negative { value: -1e-12 })
        );
        assert_eq!(NonNegative::new(9.0).unwrap().sqrt().get(), 3.0);

        assert_eq!(
            Positive::new(0.0),
            Err(FiniteError::NotPositive { value: 0.0 })
        );
        assert_eq!(
            Positive::new(-0.0),
            Err(FiniteError::NotPositive { value: -0.0 })
        );
        assert_eq!(
            Positive::new(-1.0),
            Err(FiniteError::NotPositive { value: -1.0 })
        );
        assert!(matches!(
            Positive::new(f64::NAN),
            Err(FiniteError::NonFinite { .. })
        ));
        let p = Positive::new(4.0).unwrap();
        assert_eq!(p.recip().unwrap().get(), 0.25);
        assert!(Positive::new(f64::MIN_POSITIVE * 1e-10)
            .unwrap()
            .recip()
            .is_err());
    }

    #[test]
    fn pair_and_clamp_refuse_nan_and_inverted_bounds() {
        assert_eq!(finite_cmp(-0.0, 0.0).unwrap(), Ordering::Equal);
        assert_eq!(finite_min_pair(3.0, -2.0).unwrap(), -2.0);
        assert_eq!(finite_max_pair(3.0, -2.0).unwrap(), 3.0);
        assert!(finite_min_pair(1.0, f64::NAN).is_err());
        assert!(finite_max_pair(f64::NAN, 1.0).is_err());
        assert!(finite_cmp(1.0, f64::INFINITY).is_err());

        assert_eq!(finite_clamp(5.0, 0.0, 2.0).unwrap(), 2.0);
        assert_eq!(finite_clamp(-1.0, 0.0, 2.0).unwrap(), 0.0);
        assert_eq!(finite_clamp(1.25, 0.0, 2.0).unwrap(), 1.25);
        assert_eq!(
            finite_clamp(1.0, 2.0, 0.0),
            Err(FiniteError::InvertedBounds {
                low: 2.0,
                high: 0.0
            })
        );
        assert!(finite_clamp(f64::NAN, 0.0, 1.0).is_err());
    }

    #[test]
    fn slice_reductions_and_sort_refuse_nan_and_preserve_first_tie() {
        assert_eq!(finite_min(&[]), Err(FiniteError::Empty));
        assert_eq!(finite_max(&[]), Err(FiniteError::Empty));
        assert_eq!(finite_argmin(&[]), Err(FiniteError::Empty));
        assert_eq!(finite_argmax(&[]), Err(FiniteError::Empty));

        let data = [2.0, -3.0, 5.0, -3.0, 5.0];
        assert_eq!(finite_argmin(&data).unwrap(), 1);
        assert_eq!(finite_argmax(&data).unwrap(), 2);
        assert_eq!(finite_min(&data).unwrap(), -3.0);
        assert_eq!(finite_max(&data).unwrap(), 5.0);

        let with_nan = [1.0, 2.0, f64::NAN, -5.0];
        assert!(matches!(
            finite_min(&with_nan),
            Err(FiniteError::NonFiniteAt { index: 2, .. })
        ));
        assert!(matches!(
            finite_max(&with_nan),
            Err(FiniteError::NonFiniteAt { index: 2, .. })
        ));

        let mut untouched = [3.0, f64::INFINITY, 1.0];
        assert_eq!(
            sort_finite(&mut untouched),
            Err(FiniteError::NonFiniteAt {
                index: 1,
                value: f64::INFINITY
            })
        );
        assert_eq!(untouched[0], 3.0);
        assert_eq!(untouched[2], 1.0);

        let mut sortable = [3.0, -0.0, -2.5, 0.0, 1.0];
        sort_finite(&mut sortable).unwrap();
        assert_eq!(sortable, [-2.5, 0.0, 0.0, 1.0, 3.0]);
        assert_eq!(sortable[1].to_bits(), 0.0_f64.to_bits());
    }
}
