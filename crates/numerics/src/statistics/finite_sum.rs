//! Exact accumulation in units of the least positive subnormal, rounded only at the end.

use std::cmp::Ordering;

use super::StatisticsError;

const FRACTION_BITS: usize = 52;
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;
const SIGN: u64 = 1 << 63;
const EXPONENT_MASK: u64 = 0x7ff;
// A finite binary64 term occupies at most 2098 bits in these units. A slice can
// have at most usize::MAX terms, so 34 limbs suffice on all <=64-bit targets.
const LIMBS: usize = (2098 + usize::BITS as usize).div_ceil(64);
type Limbs = [u64; LIMBS];

/// Return the sum of finite terms, rounded once to binary64, ties to even.
///
/// Cancellation is exact and independent of input order. An empty or exactly
/// cancelling sum returns positive zero.
///
/// # Errors
/// Refuses a nonfinite term or a sum whose correctly rounded value is infinite.
pub fn sum(terms: &[f64]) -> Result<f64, StatisticsError> {
    let (mut positive, mut negative) = ([0; LIMBS], [0; LIMBS]);
    for (index, term) in terms.iter().enumerate() {
        let bits = term.to_bits();
        let exponent = (bits >> FRACTION_BITS) & EXPONENT_MASK;
        if exponent == EXPONENT_MASK {
            return Err(StatisticsError::Input(format!(
                "sum term {index} must be finite; check the input terms"
            )));
        }
        let mut significand = bits & FRACTION_MASK;
        if exponent != 0 {
            significand |= 1 << FRACTION_BITS;
        }
        let shift = exponent.saturating_sub(1) as usize;
        let subtotal = if bits & SIGN == 0 {
            &mut positive
        } else {
            &mut negative
        };
        let offset = shift % 64;
        add_word(subtotal, shift / 64, significand << offset);
        if offset != 0 {
            add_word(subtotal, shift / 64 + 1, significand >> (64 - offset));
        }
    }
    let (large, small, sign) = match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Equal => return Ok(0.0),
        Ordering::Greater => (positive, negative, 0),
        Ordering::Less => (negative, positive, SIGN),
    };
    let mut magnitude = [0; LIMBS];
    let mut borrow = false;
    for ((out, a), b) in magnitude.iter_mut().zip(large).zip(small) {
        let (value, first) = a.overflowing_sub(b);
        let (value, second) = value.overflowing_sub(u64::from(borrow));
        *out = value;
        borrow = first || second;
    }
    encode(&magnitude, sign).ok_or_else(|| {
        StatisticsError::Input("sum is outside binary64 range; rescale the input terms".into())
    })
}

fn add_word(words: &mut Limbs, mut index: usize, mut value: u64) {
    while value != 0 {
        let (next, carry) = words[index].overflowing_add(value);
        words[index] = next;
        value = u64::from(carry);
        index += 1;
    }
}

fn encode(words: &Limbs, sign: u64) -> Option<f64> {
    let top = words.iter().rposition(|&word| word != 0)?;
    let highest = 64 * top + (63 - words[top].leading_zeros() as usize);
    if highest < FRACTION_BITS {
        return Some(f64::from_bits(sign | words[0]));
    }
    let shift = highest - FRACTION_BITS;
    let offset = shift % 64;
    let mut rounded = words[shift / 64] >> offset;
    if offset != 0 && shift / 64 < top {
        rounded |= words[shift / 64 + 1] << (64 - offset);
    }
    let mut exponent = (shift + 1) as u64;
    if shift != 0 {
        let guard = shift - 1;
        let (limb, bit) = (guard / 64, guard % 64);
        let is_half = words[limb] & (1 << bit) != 0;
        let sticky = words[limb] & ((1 << bit) - 1) != 0 || words[..limb].iter().any(|&w| w != 0);
        if is_half && (sticky || rounded & 1 != 0) {
            rounded += 1;
        }
        if rounded == 1 << (FRACTION_BITS + 1) {
            exponent += 1;
        }
    }
    (exponent < EXPONENT_MASK)
        .then(|| f64::from_bits(sign | (exponent << FRACTION_BITS) | (rounded & FRACTION_MASK)))
}

/// Return the IEEE-754 binary64 unbiased exponent `e` matching `frexp(|x|)` (`0.5 <= m < 1.0`, `|x| = m * 2^e`).
///
/// Caller guarantees `value` is finite and non-zero.
fn frexp_exponent(value: f64) -> i32 {
    const FRACTION_BITS_I32: i32 = 52;
    let bits = value.abs().to_bits();
    let raw_exp = i32::try_from((bits >> FRACTION_BITS) & EXPONENT_MASK).expect("11-bit exponent");
    if raw_exp != 0 {
        raw_exp - 1022
    } else {
        // Subnormal: mantissa has leading bit at position `63 - leading_zeros` (< 52).
        let mantissa = bits & FRACTION_MASK;
        let leading = i32::try_from(mantissa.leading_zeros()).expect("u64 leading zeros <= 64");
        let msb = 63 - leading; // in 0..=51
        -1021 - (FRACTION_BITS_I32 - msb)
    }
}

/// Conservatively certify that a polynomial of degree at most `degree` with at most `terms` summed terms
/// evaluated over binary64 `operands` stays strictly within normal-or-exact-zero binary64 arithmetic,
/// including its unit-roundoff error bound.
///
/// A binary64 operand with `frexp` exponent `e` has quantum `2^(e - 53)`. No product of at most `degree`
/// operands can create a finer quantum than `degree * min(e - 53)`, regardless of contraction order; retaining
/// an extra 53 exponent bits covers multiplication by unit roundoff (`2^-53`) without subnormal underflow.
/// Likewise, `degree * max(e) + ceil(log2(max(terms, 1))) < 1024` excludes intermediate overflow.
///
/// Safe inputs may be declined (conservative); any non-finite operand returns `false`. Division is not a
/// polynomial and requires a separate check.
#[must_use]
pub fn normal_polynomial_domain(operands: &[&[f64]], degree: u32, terms: usize) -> bool {
    const MIN_NORMAL_EXP: i64 = -1022;
    const MAX_NORMAL_EXP: i64 = 1024;
    const PRECISION_BITS: i64 = 53;

    let mut lower: i32 = 0;
    let mut upper: i32 = 0;
    for slice in operands {
        for &value in *slice {
            if !value.is_finite() {
                return false;
            }
            if value != 0.0 {
                let exp = frexp_exponent(value);
                lower = lower.min(exp - 53);
                upper = upper.max(exp);
            }
        }
    }
    let deg = i64::from(degree);
    let term_bits = if terms <= 1 {
        0_i64
    } else {
        i64::from(usize::BITS - (terms - 1).leading_zeros())
    };
    deg.saturating_mul(i64::from(lower)) >= MIN_NORMAL_EXP + PRECISION_BITS
        && deg
            .saturating_mul(i64::from(upper))
            .saturating_add(term_bits)
            < MAX_NORMAL_EXP
}

#[cfg(test)]
mod tests {
    use super::{normal_polynomial_domain, sum};

    #[test]
    fn cancels_out_of_range_subtotals_and_keeps_a_subnormal_in_either_order() {
        let least = f64::from_bits(1);
        let max = f64::MAX;
        assert_eq!(sum(&[max, least, max, -max, -max]).unwrap().to_bits(), 1);
        assert_eq!(
            sum(&[-max, -least, -max, max, max]).unwrap().to_bits(),
            1 << 63 | 1
        );
        assert_eq!(sum(&[max, -max, -0.0]).unwrap().to_bits(), 0);
    }

    #[test]
    fn fitted_terms_and_intercept_cancel_in_any_order() {
        // The two fitted terms overflow a running subtotal before the intercept
        // cancels one of them. Reordering the model must not change the result.
        let term = f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
        for sign in [1.0, -1.0] {
            let a = sign * term;
            for terms in [[a, a, -a], [a, -a, a], [-a, a, a]] {
                assert_eq!(sum(&terms).unwrap().to_bits(), a.to_bits());
            }
        }
    }

    #[test]
    fn cancellation_crosses_the_normal_subnormal_boundary_in_both_directions() {
        let high_subnormal = f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1);
        let least = f64::from_bits(1);
        assert_eq!(
            sum(&[high_subnormal, least]).unwrap().to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );
        assert_eq!(
            sum(&[least, -f64::MIN_POSITIVE]).unwrap().to_bits(),
            (-high_subnormal).to_bits()
        );
    }

    #[test]
    fn rounds_ties_to_even_and_keeps_sticky_bits_across_limbs() {
        let half = 2.0_f64.powi(-53);
        let least = f64::from_bits(1);
        let even = 1.0_f64.to_bits();
        assert_eq!(sum(&[1.0, half]).unwrap().to_bits(), even);
        assert_eq!(sum(&[1.0, half, least]).unwrap().to_bits(), even + 1);
        assert_eq!(
            sum(&[f64::from_bits(even + 1), half]).unwrap().to_bits(),
            even + 2
        );
    }

    #[test]
    fn refuses_only_nonfinite_terms_or_rounded_overflow() {
        assert_eq!(
            sum(&[f64::MAX, 2.0_f64.powi(969)]).unwrap().to_bits(),
            f64::MAX.to_bits()
        );
        assert!(sum(&[f64::MAX, 2.0_f64.powi(970)])
            .unwrap_err()
            .to_string()
            .contains("range"));
        assert!(sum(&[1.0, f64::NAN])
            .unwrap_err()
            .to_string()
            .contains("term 1"));
    }

    #[test]
    fn normal_polynomial_domain_certifies_safe_ranges_and_declines_underflow_overflow_or_nonfinite()
    {
        let mid = [1.0, -3.5, 1e-6, 1e6, 0.0];
        assert!(normal_polynomial_domain(&[&mid], 3, 16));
        assert!(normal_polynomial_domain(&[&[0.0, -0.0]], 4, 1));
        assert!(!normal_polynomial_domain(&[&[1.0, f64::NAN]], 1, 2));
        assert!(!normal_polynomial_domain(&[&[1.0, f64::INFINITY]], 1, 2));

        // Near-underflow: 2^-300 cubed with 53-bit quantum + 53-bit gamma margin crosses -1022.
        let tiny = [2.0_f64.powi(-300)];
        assert!(normal_polynomial_domain(&[&tiny], 2, 4));
        assert!(!normal_polynomial_domain(&[&tiny], 3, 4));

        // Near-overflow: 2^510 squared = 2^1020; summing 16 terms adds 4 bits -> 1024 (declined).
        let huge = [2.0_f64.powi(510)];
        assert!(normal_polynomial_domain(&[&huge], 2, 1));
        assert!(!normal_polynomial_domain(&[&huge], 2, 16));
    }
}
