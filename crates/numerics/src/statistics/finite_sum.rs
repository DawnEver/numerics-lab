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

#[cfg(test)]
mod tests {
    use super::sum;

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
        assert!(
            sum(&[f64::MAX, 2.0_f64.powi(970)])
                .unwrap_err()
                .to_string()
                .contains("range")
        );
        assert!(
            sum(&[1.0, f64::NAN])
                .unwrap_err()
                .to_string()
                .contains("term 1")
        );
    }
}
