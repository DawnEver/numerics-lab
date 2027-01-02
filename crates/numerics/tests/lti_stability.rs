use numerics::lti::stability::{
    is_hurwitz, is_kharitonov_hurwitz, is_schur, routh_hurwitz, RouthHurwitzError,
};

#[test]
fn stable_cubic_has_hurwitz_first_column() {
    // (s+1)(s+2)(s+3) = s^3 + 6 s^2 + 11 s + 6: column [1, 6, 6*11-6, 6] = [1, 6, 60, 6].
    let r = routh_hurwitz(&[1.0, 6.0, 11.0, 6.0]).unwrap();
    assert_eq!(r.first_column, vec![1.0, 6.0, 60.0, 6.0]);
    assert!(r.stable());
    assert!(r.margin > 0.0);
}

#[test]
fn unstable_quartic_names_the_violation() {
    // s^4 + s^3 + s^2 + 2 s + 1: Delta_2 = 1*1 - 1*2 = -1 < 0 (unstable).
    let r = routh_hurwitz(&[1.0, 1.0, 1.0, 2.0, 1.0]).unwrap();
    assert!(!r.stable());
    assert_eq!(r.violated_index, Some(2));
    // Delta_3 = Delta_2 * 2 - 1 * (1 * 1 - 1 * 0) = -3: the margin is the scaled column minimum.
    assert_eq!(r.first_column, vec![1.0, 1.0, -1.0, -3.0, 1.0]);
    let min = r
        .scaled_first_column
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert_eq!(r.margin, min);
    assert!(r.margin < 0.0);
}

#[test]
fn stable_quintic_uses_the_bareiss_divisor() {
    // (s+1)^5 = s^5 + 5 s^4 + 10 s^3 + 10 s^2 + 5 s + 1.
    let r = routh_hurwitz(&[1.0, 5.0, 10.0, 10.0, 5.0, 1.0]).unwrap();
    assert!(r.stable());
    assert_eq!(r.first_column.len(), 6);
    // Delta_2 = 5*10 - 1*10 = 40; Delta_3 = 40*10 - 5*(5*5 - 1*1) = 280.
    assert_eq!(&r.first_column[..4], &[1.0, 5.0, 40.0, 280.0]);
}

#[test]
fn negative_leading_coefficient_is_normalized() {
    let r = routh_hurwitz(&[-1.0, -3.0, -2.0]).unwrap();
    assert!(r.stable());
    assert_eq!(r.first_column, vec![1.0, 3.0, 2.0]);
}

#[test]
fn zero_pivot_is_not_hurwitz() {
    // s^2 + 1: roots on the imaginary axis.
    let r = routh_hurwitz(&[1.0, 0.0, 1.0]).unwrap();
    assert!(!r.stable());
    assert_eq!(r.violated_index, Some(1));
}

#[test]
fn bad_inputs_are_refused_by_name() {
    assert_eq!(
        routh_hurwitz(&[1.0]),
        Err(RouthHurwitzError::DegreeBelowOne { len: 1 })
    );
    assert_eq!(
        routh_hurwitz(&[0.0, 1.0]),
        Err(RouthHurwitzError::ZeroLeadingCoefficient)
    );
    assert!(matches!(
        routh_hurwitz(&[1.0, f64::NAN]),
        Err(RouthHurwitzError::NonFiniteCoefficient { index: 1, .. })
    ));
}

#[test]
fn a_tiny_scale_stable_polynomial_is_not_rejected_by_underflow() {
    // 1e-200 (s + 1)^3: raw products are ~1e-400 and underflow; the scaled table still reads Hurwitz.
    let r = routh_hurwitz(&[1e-200, 3e-200, 3e-200, 1e-200]).unwrap();
    assert!(r.stable(), "{r:?}");
    // (s + 1e-60)^5: the raw Bareiss rows underflow; frequency scaling keeps the verdict.
    let a = [1.0, 5e-60, 10e-120, 10e-180, 5e-240, 1e-300];
    let r = routh_hurwitz(&a).unwrap();
    assert!(r.stable(), "{r:?}");
    // The verdict is not vacuous: (s - 1e-60)(s + 1e-60)^4 is still refused.
    let b = [1.0, 3e-60, 2e-120, -2e-180, -3e-240, -1e-300];
    assert!(!routh_hurwitz(&b).unwrap().stable());
}

#[test]
fn a_marginal_cubic_keeps_its_exact_zero_after_scaling() {
    // 1e-200 (s^3 + s^2 + s + 1): roots on the imaginary axis, row 2 is exactly 0 in the scaled table.
    let r = routh_hurwitz(&[1e-200, 1e-200, 1e-200, 1e-200]).unwrap();
    assert!(!r.stable());
    assert_eq!(r.violated_index, Some(2));
}

#[test]
fn the_margin_sign_agrees_with_the_verdict_when_the_raw_table_overflows() {
    // 1e200 (s^3 + s^2 + s + 1): marginal; raw row 2 is 1e400 - 1e400 = inf - inf = NaN, which f64::min would drop.
    let r = routh_hurwitz(&[1e200, 1e200, 1e200, 1e200]).unwrap();
    assert!(r.first_column[2].is_nan());
    assert!(!r.stable());
    assert!(
        r.margin <= 0.0,
        "margin {} disagrees with the verdict",
        r.margin
    );
    // 1e200 (s + 1)^3: stable; raw row 2 overflows to +inf, the margin stays positive and finite.
    let s = routh_hurwitz(&[1e200, 3e200, 3e200, 1e200]).unwrap();
    assert!(s.stable());
    assert!(s.margin > 0.0 && s.margin.is_finite());
}

/// Descending coefficients of `prod (z - r_i)` for real roots.
fn from_roots(roots: &[f64]) -> Vec<f64> {
    roots.iter().fold(vec![1.0], |p, r| {
        let mut out = vec![0.0; p.len() + 1];
        for (i, c) in p.iter().enumerate() {
            out[i] += c;
            out[i + 1] -= r * c;
        }
        out
    })
}

#[test]
fn roots_inside_the_unit_disk_are_schur() {
    assert!(is_schur(&from_roots(&[0.5, -0.9, 0.1])));
    // z^2 - z + 0.5: complex pair of modulus sqrt(0.5).
    assert!(is_schur(&[1.0, -1.0, 0.5]));
    // A negative leading coefficient carries the same roots.
    assert!(is_schur(&[-2.0, 1.0]));
}

#[test]
fn planted_unstable_and_marginal_roots_are_refused() {
    assert!(!is_schur(&from_roots(&[0.5, 1.1])));
    assert!(!is_schur(&from_roots(&[0.5, -1.2, 0.0])));
    // Complex pair of modulus sqrt(1.5).
    assert!(!is_schur(&[1.0, -1.0, 1.5]));
    // On the circle: z = 1, z = -1, z = +-j.
    assert!(!is_schur(&from_roots(&[0.2, 1.0])));
    assert!(!is_schur(&from_roots(&[-1.0, 0.3])));
    assert!(!is_schur(&[1.0, 0.0, 1.0]));
}

#[test]
fn degenerate_inputs_are_refused() {
    assert!(!is_schur(&[]));
    assert!(!is_schur(&[0.0, 1.0]));
    assert!(!is_schur(&[1.0, f64::NAN]));
}

#[test]
fn interval_cubic_holds_while_every_vertex_meets_the_cubic_condition() {
    // s^3 + a2 s^2 + a1 s + a0 is Hurwitz iff a2 a1 > a0 (all positive). Worst vertex: low a2, a1, high a0.
    assert!(is_kharitonov_hurwitz(
        &[1.0, 2.0, 2.0, 1.0],
        &[1.0, 3.0, 3.0, 3.9]
    ));
    // Planted: a0 reaching 4 = 2 * 2 makes the worst vertex marginal; above, unstable.
    assert!(!is_kharitonov_hurwitz(
        &[1.0, 2.0, 2.0, 1.0],
        &[1.0, 3.0, 3.0, 4.0]
    ));
    assert!(!is_kharitonov_hurwitz(
        &[1.0, 2.0, 2.0, 1.0],
        &[1.0, 3.0, 3.0, 5.0]
    ));
}

#[test]
fn point_box_reduces_to_routh_and_negative_lead_is_normalized() {
    let p = [1.0, 6.0, 11.0, 6.0];
    assert!(is_kharitonov_hurwitz(&p, &p));
    let n = p.map(|c| -c);
    assert!(is_kharitonov_hurwitz(&n, &n));
    // Planted (s - 1)(s + 2)(s + 3) at a point box.
    let q = [1.0, 4.0, 1.0, -6.0];
    assert!(!is_kharitonov_hurwitz(&q, &q));
}

#[test]
fn quartic_family_with_a_dipping_middle_coefficient_is_refused() {
    // (s + 1)^4 = s^4 + 4 s^3 + 6 s^2 + 4 s + 1; Hurwitz quartic: a3 a2 a1 > a1^2 + a3^2 a0.
    let c = [1.0, 4.0, 6.0, 4.0, 1.0];
    assert!(is_kharitonov_hurwitz(&c, &[1.0, 4.5, 6.5, 4.5, 1.5]));
    // Planted: a2 down to 1 with a1 = a3 = 4: 16 < 16 + 16 a0 for every a0 > 0.
    assert!(!is_kharitonov_hurwitz(&[1.0, 4.0, 1.0, 4.0, 1.0], &c));
}

#[test]
fn malformed_boxes_are_refused() {
    assert!(!is_kharitonov_hurwitz(&[], &[]));
    assert!(!is_kharitonov_hurwitz(&[1.0, 1.0], &[1.0]));
    assert!(!is_kharitonov_hurwitz(&[1.0, 2.0], &[1.0, 1.0]));
    assert!(!is_kharitonov_hurwitz(&[-1.0, 1.0], &[1.0, 2.0]));
    assert!(!is_kharitonov_hurwitz(&[1.0, 1.0], &[1.0, f64::INFINITY]));
}

#[test]
fn routh_reads_strict_stability() {
    assert!(
        is_hurwitz(&[1.0, 1.0, 4.0, 3.0]),
        "planted control: a stable cubic"
    );
    assert!(
        !is_hurwitz(&[1.0, 1.0, 4.0, 4.0]),
        "(s + 1)(s^2 + 4): an imaginary pair"
    );
    assert!(
        !is_hurwitz(&[1.0, 1.0, 4.0, 5.0]),
        "a right-half-plane pair"
    );
    assert!(!is_hurwitz(&[1.0, 1.0, 0.0]), "a pole at the origin");
    // The verdict depends on the roots, not on the sign of the polynomial.
    assert!(is_hurwitz(&[-1.0, -3.0, -2.0]));
    assert!(!is_hurwitz(&[1.0, -1.0]));
    // A nonzero constant has no root; the zero polynomial and an empty or non-finite one are refused.
    assert!(is_hurwitz(&[2.0]));
    assert!(!is_hurwitz(&[0.0]) && !is_hurwitz(&[]) && !is_hurwitz(&[1.0, f64::NAN]));
}

#[test]
fn a_stable_cubic_within_rounding_of_the_boundary_reads_margin_zero() {
    // a1 a2 - a0 a3 = (1 + 2^-52)^2 - (1 + 2^-51) = 2^-104 > 0: strictly Hurwitz, but the product a1 a2 rounds to
    // 1 + 2^-51 = a0 a3, so the computed row 2 is exactly 0 and stops the table.
    let e = f64::EPSILON;
    let r = routh_hurwitz(&[1.0, 1.0 + e, 1.0 + e, 1.0 + 2.0 * e]).unwrap();
    assert_eq!(r.scaled_first_column, vec![1.0, 1.0 + e, 0.0, 0.0]);
    assert_eq!(r.margin, 0.0);
    assert_eq!(r.violated_index, Some(2));
    assert!(!r.stable());
    // One unit in the last place less on a3 clears the rounding, and the verdict is stable.
    let inside = routh_hurwitz(&[1.0, 1.0 + e, 1.0 + e, 1.0 + e]).unwrap();
    assert!(inside.stable());
    assert_eq!(inside.margin, e);
}
