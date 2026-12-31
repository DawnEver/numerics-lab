//! Correctly rounded elementary functions: the result is the IEEE-754 binary64 value nearest the exact one (ties to
//! even), on every platform, independent of the C library's `libm`.
//!
//! * [`exp`] -- `e^x`.
//!
//! Method (Ziv's strategy over exact fixed-point arithmetic): `x = k ln2 + r` with `0 <= r < ln2`, `e^r` by its Taylor
//! series, both in fixed point with `P` fraction bits and a RIGOROUS bound `err` (in units of `2^-P`) on the distance
//! between the computed `Y` and the exact `e^r`. When `Y - err` and `Y + err` round to the same binary64 value
//! (after the exact scaling by `2^k`), that value is the correctly rounded `e^x`; otherwise `P` doubles. The loop ends:
//! for `x != 0`, `e^x` is transcendental (Lindemann-Weierstrass), so it is never a rounding boundary (a dyadic
//! rational), and some finite `P` separates it from every boundary. `ln2` is its own series,
//! `ln2 = 2 atanh(1/3) = sum_j 2 / ((2j + 1) 3^(2j + 1))`, at the same precision -- no stored constant to trust.
//! No floating-point operation enters the value: only integer arithmetic and the exact decomposition of `x`.

/// `e^x`, correctly rounded to nearest (ties to even) in binary64: `exp(0) = 1`, `exp(-inf) = 0`, `exp(+inf) = +inf`,
/// `NaN` in, `NaN` out; overflow gives `+inf` and underflow `0` or a correctly rounded subnormal.
#[must_use]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    // e^710 > f64::MAX and e^-746 < 2^-1075 (half the least subnormal): saturated, with no rounding to decide.
    if x > 710.0 {
        return f64::INFINITY;
    }
    if x < -746.0 {
        return 0.0;
    }
    let mut limbs = 2;
    loop {
        if let Some(v) = exp_at(x, limbs) {
            return v;
        }
        limbs *= 2;
    }
}

/// One Ziv attempt with `64 * frac` fraction bits: the rounded `e^x` when the error interval decides it.
fn exp_at(x: f64, frac: usize) -> Option<f64> {
    let (ln2, ln2_err) = ln2_fixed(frac);
    let ax = Fixed::from_f64_abs(x, frac);
    // x is exact unless it carries bits below 2^-P: then one unit of truncation.
    let ax_err = u64::from(!ax.1);
    let ax = ax.0;
    // k = floor(x / ln2), first estimated in binary64, then corrected exactly so that 0 <= r < ln2.
    let mut k = k_estimate(x);
    let (r, r_err) = loop {
        let kl = ln2.mul_small(k.unsigned_abs());
        // r = x - k ln2: with x >= 0 (k >= 0) r = |x| - |k| ln2, with x < 0 (k < 0) r = |k| ln2 - |x|.
        let (big, small) = if x >= 0.0 { (&ax, &kl) } else { (&kl, &ax) };
        if big.cmp(small) == std::cmp::Ordering::Less {
            k -= 1;
            continue;
        }
        let r = big.sub(small);
        if r.cmp(&ln2) != std::cmp::Ordering::Less {
            k += 1;
            continue;
        }
        break (r, ax_err + k.unsigned_abs() * ln2_err);
    };
    let (y, y_err) = exp_series(&r, frac);
    // |e^(r + d) - e^r| <= e^r (e^|d| - 1) < 2 * 1.01 |d| for e^r < 2 and |d| tiny: three units per unit of r error.
    let err = y_err + 3 * r_err;
    let lo = round_scaled(&y.sub_small(err), k, frac);
    let hi = round_scaled(&y.add_small(err), k, frac);
    (lo.to_bits() == hi.to_bits()).then_some(lo)
}

/// `floor(x / ln2)` in binary64 arithmetic: within one of the exact quotient's floor, which the caller corrects.
// |x| <= 746: the quotient's floor is an integer below 2^11, exact in an i64.
#[allow(clippy::cast_possible_truncation)]
fn k_estimate(x: f64) -> i64 {
    (x / std::f64::consts::LN_2).floor() as i64
}

/// `ln2` in fixed point and its error bound in units of the last place.
fn ln2_fixed(frac: usize) -> (Fixed, u64) {
    let mut p = Fixed::one(frac).mul_small(2).div_small(3);
    let mut sum = Fixed::zero(frac);
    let mut j = 0u64;
    let mut terms = 0u64;
    while !p.is_zero() {
        sum = sum.add(&p.div_small(2 * j + 1));
        p = p.div_small(9);
        j += 1;
        terms += 1;
    }
    // Each term: p carries <= 1.2 units (each /9 truncates one unit, earlier error shrinks ninefold), its division
    // one more; the tail after p reaches zero is below one unit (p < 1 unit, ratio 1/9).
    (sum, 3 * terms + 2)
}

/// `e^r` for `0 <= r < ln2` by its Taylor series in fixed point, and the error bound in units of the last place.
fn exp_series(r: &Fixed, frac: usize) -> (Fixed, u64) {
    let mut term = Fixed::one(frac);
    let mut sum = term.clone();
    let mut j = 1u64;
    while !term.is_zero() {
        term = term.mul(r).div_small(j);
        sum = sum.add(&term);
        j += 1;
    }
    // Each term t_j = trunc(trunc(t_(j-1) r) / j): two truncations, the inherited error scaled by r / j < 1, so the
    // error of t_j stays below 4 units; the tail after a zero term is below 2 units (t_j < 1 unit, ratio < 1/2).
    (sum, 4 * j + 4)
}

/// `y 2^k` (`y` in units of `2^(-64 frac)`) rounded to nearest-even binary64, `+inf` on overflow.
fn round_scaled(y: &Fixed, k: i64, frac: usize) -> f64 {
    let p = i64::try_from(64 * frac).expect("a fraction width");
    let len = i64::try_from(y.bit_len()).expect("a bit length");
    if len == 0 {
        return 0.0;
    }
    // value = Y 2^(k - p); its binary exponent is len - 1 + k - p.
    let exponent = len - 1 + k - p;
    // Keep 53 significant bits when normal, else the bits down to the subnormal unit 2^-1074.
    let drop = if exponent >= -1022 {
        len - 53
    } else {
        p - k - 1074
    };
    if drop > len {
        // value < 2^(drop - 1 + k - p) = half the least subnormal: rounds to zero
        return 0.0;
    }
    let q = y.round_shift(u64::try_from(drop).expect("a positive shift: P exceeds 53 bits"));
    let e2 = k - p + drop;
    compose(q, e2)
}

/// The binary64 `q 2^e2` for `q <= 2^53` exactly representable (or overflowing to `+inf`).
fn compose(mut q: u64, mut e2: i64) -> f64 {
    if q == 0 {
        return 0.0;
    }
    if q == 1 << 53 {
        q >>= 1;
        e2 += 1;
    }
    if q < 1 << 52 {
        // subnormal: e2 = -1074, the bits are the significand
        return f64::from_bits(q);
    }
    let biased = e2 + 1075;
    if biased >= 2047 {
        return f64::INFINITY;
    }
    f64::from_bits((u64::try_from(biased).expect("a normal exponent") << 52) | (q - (1 << 52)))
}

/// An unsigned fixed-point number: little-endian 64-bit limbs, the last one the integer part, the rest fraction.
#[derive(Clone)]
struct Fixed(Vec<u64>);

impl Fixed {
    fn zero(frac: usize) -> Self {
        Self(vec![0; frac + 1])
    }

    fn one(frac: usize) -> Self {
        let mut v = vec![0; frac + 1];
        v[frac] = 1;
        Self(v)
    }

    /// `|x|` truncated to `frac` fraction limbs, and whether the truncation was exact.
    fn from_f64_abs(x: f64, frac: usize) -> (Self, bool) {
        let bits = x.to_bits() & !(1 << 63);
        let biased = bits >> 52;
        let mantissa = bits & ((1 << 52) - 1);
        let (m, e) = if biased == 0 {
            (mantissa, -1074_i64)
        } else {
            (
                mantissa | (1 << 52),
                i64::try_from(biased).expect("an exponent") - 1075,
            )
        };
        // |x| = m 2^e; in units of 2^-P it is m 2^(e + P).
        let shift = e + i64::try_from(64 * frac).expect("a fraction width");
        let mut out = Self::zero(frac);
        if shift >= 0 {
            let s = usize::try_from(shift).expect("a shift");
            let wide = u128::from(m) << (s % 64);
            let limb = s / 64;
            out.0[limb] = low(wide);
            if limb + 1 < out.0.len() {
                out.0[limb + 1] = high(wide);
            }
            (out, true)
        } else {
            let s = shift.unsigned_abs();
            if s >= 64 {
                return (out, m == 0);
            }
            out.0[0] = m >> s;
            (out, m & ((1 << s) - 1) == 0)
        }
    }

    fn is_zero(&self) -> bool {
        self.0.iter().all(|&l| l == 0)
    }

    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn add(&self, other: &Self) -> Self {
        let mut carry = 0u128;
        let v = self
            .0
            .iter()
            .zip(&other.0)
            .map(|(&a, &b)| {
                let s = u128::from(a) + u128::from(b) + carry;
                carry = s >> 64;
                low(s)
            })
            .collect();
        Self(v)
    }

    /// `self - other` for `self >= other`.
    fn sub(&self, other: &Self) -> Self {
        let mut borrow = false;
        let v = self
            .0
            .iter()
            .zip(&other.0)
            .map(|(&a, &b)| {
                let (d, b1) = a.overflowing_sub(b);
                let (d, b2) = d.overflowing_sub(u64::from(borrow));
                borrow = b1 || b2;
                d
            })
            .collect();
        Self(v)
    }

    fn add_small(&self, units: u64) -> Self {
        let mut other = Self(vec![0; self.0.len()]);
        other.0[0] = units;
        self.add(&other)
    }

    fn sub_small(&self, units: u64) -> Self {
        let mut other = Self(vec![0; self.0.len()]);
        other.0[0] = units;
        self.sub(&other)
    }

    fn mul_small(&self, k: u64) -> Self {
        let mut carry = 0u128;
        let v = self
            .0
            .iter()
            .map(|&a| {
                let s = u128::from(a) * u128::from(k) + carry;
                carry = s >> 64;
                low(s)
            })
            .collect();
        Self(v)
    }

    /// `self / d`, truncated.
    fn div_small(&self, d: u64) -> Self {
        let mut rem = 0u128;
        let mut v = vec![0; self.0.len()];
        for (i, &a) in self.0.iter().enumerate().rev() {
            let cur = (rem << 64) | u128::from(a);
            v[i] = low(cur / u128::from(d));
            rem = cur % u128::from(d);
        }
        Self(v)
    }

    /// `self * other`, truncated to the same fraction width.
    fn mul(&self, other: &Self) -> Self {
        let n = self.0.len();
        let mut wide = vec![0u64; 2 * n];
        for (i, &a) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.0.iter().enumerate() {
                let s = u128::from(a) * u128::from(b) + u128::from(wide[i + j]) + carry;
                wide[i + j] = low(s);
                carry = s >> 64;
            }
            wide[i + n] = low(carry);
        }
        // drop the frac = n - 1 lowest limbs
        Self(wide[n - 1..2 * n - 1].to_vec())
    }

    fn bit_len(&self) -> usize {
        self.0.iter().rposition(|&l| l != 0).map_or(0, |i| {
            64 * i + 64 - usize::try_from(self.0[i].leading_zeros()).expect("a bit count")
        })
    }

    fn bit(&self, i: u64) -> bool {
        let limb = usize::try_from(i / 64).expect("a limb index");
        self.0.get(limb).is_some_and(|l| (l >> (i % 64)) & 1 == 1)
    }

    /// `self / 2^shift` rounded to nearest, ties to even; the result fits 54 bits by the caller's choice of `shift`.
    fn round_shift(&self, shift: u64) -> u64 {
        let mut q = 0u64;
        for b in (shift..shift + 54).rev() {
            q = (q << 1) | u64::from(self.bit(b));
        }
        if shift == 0 {
            return q;
        }
        let half = self.bit(shift - 1);
        let sticky = (0..shift - 1).any(|b| self.bit(b));
        if half && (sticky || q & 1 == 1) {
            q += 1;
        }
        q
    }
}

fn low(v: u128) -> u64 {
    u64::try_from(v & u128::from(u64::MAX)).expect("the low limb")
}

fn high(v: u128) -> u64 {
    u64::try_from(v >> 64).expect("the high limb")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln2_matches_the_binary64_constant_when_rounded() {
        let (l, _) = ln2_fixed(2);
        assert_eq!(round_scaled(&l, 0, 2), std::f64::consts::LN_2);
    }

    #[test]
    fn the_special_values_hold() {
        assert_eq!(exp(0.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(exp(-0.0).to_bits(), 1.0f64.to_bits());
        assert!(exp(f64::NAN).is_nan());
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp(f64::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp(709.8), f64::INFINITY);
        assert_eq!(exp(-745.2).to_bits(), 0);
        assert_eq!(exp(-745.1).to_bits(), 1);
        assert_eq!(exp(1.0), std::f64::consts::E);
    }
}
