//! Exact dyadic numbers `±m 2^e`, the range-safe fallback of the directional line search's slope.
//!
//! Every finite `f64` is dyadic, and so are their sums, products and halvings, so a slope whose
//! float dot product overflows is carried EXACTLY here: no rescaling discards a small component,
//! and a large cancellation leaves the small remainder intact. Only the bounded secant parameter
//! crosses back to `f64` ([`ratio`]).

use std::cmp::Ordering;

/// `(-1)^negative * magnitude * 2^exponent`; `magnitude` is little-endian 32-bit limbs with no
/// high zero limb, empty for zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Dyadic {
    negative: bool,
    magnitude: Vec<u32>,
    exponent: i64,
}

impl Dyadic {
    /// The exact value of a finite `x`.
    pub(crate) fn from_f64(x: f64) -> Self {
        debug_assert!(x.is_finite(), "a dyadic is formed from a finite float");
        let bits = x.to_bits();
        let biased = i64::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
        let fraction = bits & ((1 << 52) - 1);
        let (mantissa, exponent) = if biased == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1 << 52), biased - 1075)
        };
        #[allow(clippy::cast_possible_truncation)] // the two halves of a u64, each < 2^32
        let magnitude = vec![mantissa as u32, (mantissa >> 32) as u32];
        Self::normalized(bits >> 63 == 1, magnitude, exponent)
    }

    /// The canonical form: odd magnitude (or zero, exponent 0), no high zero limb.
    fn normalized(negative: bool, mut magnitude: Vec<u32>, mut exponent: i64) -> Self {
        if let Some(low) = magnitude.iter().position(|&l| l != 0) {
            let zeros = 32 * low + magnitude[low].trailing_zeros() as usize;
            if zeros > 0 {
                magnitude = shifted_right(&magnitude, i64::try_from(zeros).unwrap_or(0));
                exponent += i64::try_from(zeros).unwrap_or(0);
            }
        } else {
            magnitude.clear();
            exponent = 0;
        }
        while magnitude.last() == Some(&0) {
            magnitude.pop();
        }
        let negative = negative && !magnitude.is_empty();
        Self {
            negative,
            magnitude,
            exponent,
        }
    }

    fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    /// The sign against zero.
    pub(crate) fn signum(&self) -> Ordering {
        if self.is_zero() {
            Ordering::Equal
        } else if self.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }

    #[must_use]
    pub(crate) fn neg(&self) -> Self {
        Self::normalized(!self.negative, self.magnitude.clone(), self.exponent)
    }

    #[must_use]
    pub(crate) fn abs(&self) -> Self {
        Self::normalized(false, self.magnitude.clone(), self.exponent)
    }

    #[must_use]
    pub(crate) fn mul(&self, other: &Self) -> Self {
        let mut product = vec![0u32; self.magnitude.len() + other.magnitude.len()];
        for (i, &a) in self.magnitude.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.magnitude.iter().enumerate() {
                let t = u64::from(a) * u64::from(b) + u64::from(product[i + j]) + carry;
                #[allow(clippy::cast_possible_truncation)] // the low limb
                {
                    product[i + j] = t as u32;
                }
                carry = t >> 32;
            }
            let mut k = i + other.magnitude.len();
            while carry != 0 {
                let t = u64::from(product[k]) + carry;
                #[allow(clippy::cast_possible_truncation)] // the low limb
                {
                    product[k] = t as u32;
                }
                carry = t >> 32;
                k += 1;
            }
        }
        Self::normalized(
            self.negative != other.negative,
            product,
            self.exponent + other.exponent,
        )
    }

    #[must_use]
    pub(crate) fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let exponent = self.exponent.min(other.exponent);
        let a = shifted_left(&self.magnitude, self.exponent - exponent);
        let b = shifted_left(&other.magnitude, other.exponent - exponent);
        if self.negative == other.negative {
            return Self::normalized(self.negative, add_magnitudes(&a, &b), exponent);
        }
        match compare_magnitudes(&a, &b) {
            Ordering::Equal => Self::normalized(false, Vec::new(), 0),
            Ordering::Greater => Self::normalized(self.negative, sub_magnitudes(&a, &b), exponent),
            Ordering::Less => Self::normalized(other.negative, sub_magnitudes(&b, &a), exponent),
        }
    }

    #[must_use]
    pub(crate) fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    /// `self / 2`, exactly.
    #[must_use]
    pub(crate) fn half(&self) -> Self {
        Self::normalized(self.negative, self.magnitude.clone(), self.exponent - 1)
    }

    /// The exact order of two dyadics.
    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        self.sub(other).signum()
    }

    /// `(t, e)` with `|self| ~ t 2^e`, `t` the top 64 bits as a float (relative error < 2^-52).
    fn scaled(&self) -> (f64, i64) {
        let top = self.magnitude.len() - 1;
        let width = i64::from(32 * u32::try_from(top).unwrap_or(u32::MAX))
            + i64::from(32 - self.magnitude[top].leading_zeros());
        let shift = width - 64;
        let head = if shift >= 0 {
            shifted_right(&self.magnitude, shift)
        } else {
            shifted_left(&self.magnitude, -shift)
        };
        let mut word = 0u64;
        for (k, limb) in head.iter().take(2).enumerate() {
            word |= u64::from(*limb) << (32 * k);
        }
        #[allow(clippy::cast_precision_loss)] // the float IS the rounded head
        let t = word as f64;
        (t, self.exponent + shift)
    }
}

/// `numerator / denominator` rounded to `f64` (within two ulps; the caller bounds it to `[-1, 0]`).
pub(crate) fn ratio(numerator: &Dyadic, denominator: &Dyadic) -> f64 {
    if numerator.is_zero() {
        return 0.0;
    }
    let (tn, en) = numerator.scaled();
    let (td, ed) = denominator.scaled();
    let power = i32::try_from((en - ed).clamp(-2200, 2200)).unwrap_or(0);
    let magnitude = libm::scalbn(tn / td, power);
    if numerator.negative == denominator.negative {
        magnitude
    } else {
        -magnitude
    }
}

/// The exact sum of `a_i b_i` over finite floats.
pub(crate) fn exact_dot(a: &[f64], b: &[Dyadic]) -> Dyadic {
    a.iter().zip(b).fold(Dyadic::from_f64(0.0), |sum, (x, y)| {
        sum.add(&Dyadic::from_f64(*x).mul(y))
    })
}

fn shifted_left(magnitude: &[u32], bits: i64) -> Vec<u32> {
    let bits = usize::try_from(bits).unwrap_or(0);
    let (limbs, offset) = (bits / 32, bits % 32);
    let mut out = vec![0u32; limbs];
    out.reserve(magnitude.len() + 1);
    let mut carry = 0u32;
    for &limb in magnitude {
        if offset == 0 {
            out.push(limb);
        } else {
            out.push((limb << offset) | carry);
            carry = limb >> (32 - offset);
        }
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

fn shifted_right(magnitude: &[u32], bits: i64) -> Vec<u32> {
    let bits = usize::try_from(bits).unwrap_or(0);
    let (limbs, offset) = (bits / 32, bits % 32);
    let rest = magnitude.get(limbs..).unwrap_or(&[]);
    (0..rest.len())
        .map(|k| {
            let low = rest[k] >> offset;
            let high = if offset == 0 {
                0
            } else {
                rest.get(k + 1).map_or(0, |next| next << (32 - offset))
            };
            low | high
        })
        .collect()
}

fn compare_magnitudes(a: &[u32], b: &[u32]) -> Ordering {
    let significant = |m: &[u32]| m.iter().rposition(|&l| l != 0).map_or(0, |p| p + 1);
    let (la, lb) = (significant(a), significant(b));
    la.cmp(&lb)
        .then_with(|| a[..la].iter().rev().cmp(b[..lb].iter().rev()))
}

fn add_magnitudes(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for k in 0..a.len().max(b.len()) {
        let t = u64::from(*a.get(k).unwrap_or(&0)) + u64::from(*b.get(k).unwrap_or(&0)) + carry;
        #[allow(clippy::cast_possible_truncation)] // the low limb
        out.push(t as u32);
        carry = t >> 32;
    }
    if carry != 0 {
        out.push(1);
    }
    out
}

/// `a - b` for `a >= b`.
fn sub_magnitudes(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (k, &limb) in a.iter().enumerate() {
        let mut t = i64::from(limb) - i64::from(*b.get(k).unwrap_or(&0)) - borrow;
        borrow = i64::from(t < 0);
        if t < 0 {
            t += 1 << 32;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0 <= t < 2^32
        out.push(t as u32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowed_products_cancel_without_erasing_the_small_slope() {
        let max = f64::MAX;
        let direction: Vec<Dyadic> = [max, max, 1.0]
            .iter()
            .map(|v| Dyadic::from_f64(*v))
            .collect();
        let slope = exact_dot(&[max, -max, -1.0], &direction);
        assert_eq!(slope, Dyadic::from_f64(-1.0));
    }

    #[test]
    fn the_secant_ratio_is_the_float_quotient_when_both_are_floats() {
        for (n, d) in [(-1.0, 3.0), (-0.25, 0.5), (1e-300, -7e300), (-5.0, 5.0)] {
            let q = ratio(&Dyadic::from_f64(n), &Dyadic::from_f64(d));
            assert!(
                (q - n / d).abs() <= 2.0 * f64::EPSILON * (n / d).abs(),
                "{n}/{d}: {q}"
            );
        }
        let tiny = Dyadic::from_f64(f64::MAX).mul(&Dyadic::from_f64(f64::MAX));
        assert!((ratio(&tiny.neg(), &tiny.add(&tiny)) + 0.5).abs() < 1e-15);
    }

    #[test]
    fn order_and_halving_are_exact_across_the_whole_range() {
        let sub = Dyadic::from_f64(f64::from_bits(1));
        let big = Dyadic::from_f64(f64::MAX);
        assert_eq!(big.add(&sub).compare(&big), Ordering::Greater);
        assert_eq!(big.add(&sub).sub(&big), sub);
        assert_eq!(Dyadic::from_f64(3.0).half(), Dyadic::from_f64(1.5));
        assert_eq!(Dyadic::from_f64(-2.0).abs(), Dyadic::from_f64(2.0));
        assert_eq!(Dyadic::from_f64(-0.0).signum(), Ordering::Equal);
    }
}
