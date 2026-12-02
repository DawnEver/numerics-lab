//! Dense projected complex resolvent with a common factor for all columns.

use faer::{c64, cx128, fx128, linalg::solvers::Solve, Mat};

fn widen(z: c64) -> cx128 {
    cx128::new(fx128::from_f64(z.re), fx128::from_f64(z.im))
}

fn narrow(z: cx128) -> c64 {
    c64::new(z.re.0 + z.re.1, z.im.0 + z.im.1)
}

/// Evaluate `C(jωI-A)⁻¹B+D` in row-major order. The coefficient matrices
/// are real with shape `(n,n), (n,m), (p,n), (p,m)`; the signed angular
/// frequency is in radians per second.
pub fn projected(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    (n, m, p): (usize, usize, usize),
    omega: f64,
) -> Result<Vec<[f64; 2]>, String> {
    if n.checked_mul(n) != Some(a.len())
        || n.checked_mul(m) != Some(b.len())
        || p.checked_mul(n) != Some(c.len())
        || p.checked_mul(m) != Some(d.len())
    {
        return Err("dense resolvent has incompatible input and output shapes".into());
    }
    if !omega.is_finite() || a.iter().chain(b).chain(c).chain(d).any(|z| !z.is_finite()) {
        return Err("dense resolvent requires finite coefficients and angular frequency".into());
    }
    if n == 0 || m == 0 || p == 0 {
        return Ok(d.iter().map(|&value| [value, 0.0]).collect());
    }

    let op = Mat::from_fn(n, n, |i, j| {
        c64::new(-a[i * n + j], if i == j { omega } else { 0.0 })
    });
    let rhs = Mat::from_fn(n, m, |i, j| c64::new(b[i * m + j], 0.0));
    let factor = op.partial_piv_lu();
    if (0..n).any(|i| factor.U()[(i, i)] == c64::ZERO) {
        return Err("the dense frequency pencil is singular".into());
    }
    let solved = factor.solve(&rhs);
    // The dynamic terms can nearly cancel, especially near resonance.
    // Reuse the factor for one correction calculated from a wider residual.
    let residual = Mat::from_fn(n, m, |i, j| {
        narrow((0..n).fold(widen(rhs[(i, j)]), |r, k| {
            r - widen(op[(i, k)]) * widen(solved[(k, j)])
        }))
    });
    let correction = factor.solve(&residual);
    let mut response = Vec::with_capacity(d.len());
    for i in 0..p {
        for j in 0..m {
            // Project x+dx before rounding. A sub-ulp state correction can
            // still dominate a cancelling output or a direct-feedthrough zero.
            let value = narrow(
                (0..n).fold(widen(c64::new(d[i * m + j], 0.0)), |result, k| {
                    result
                        + widen(c64::new(c[i * n + k], 0.0))
                            * (widen(solved[(k, j)]) + widen(correction[(k, j)]))
                }),
            );
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err("the dense frequency response is non-finite".into());
            }
            response.push([value.re, value.im]);
        }
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::projected;

    #[test]
    fn a_feedthrough_zero_keeps_the_authored_sub_ulp_residual() {
        // The binary64 coefficient -1/3 is one rational rounding away
        // from exact cancellation of the DC state gain 1/3.
        let h = projected(&[-3.0], &[1.0], &[1.0], &[-1.0 / 3.0], (1, 1, 1), 0.0).unwrap();
        let expected = 2.0_f64.powi(-54) / 3.0;
        assert!(
            (h[0][0] - expected).abs() <= f64::EPSILON * expected,
            "{h:?}"
        );
        assert_eq!(h[0][1], 0.0);
    }
}
