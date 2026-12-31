//! The transfer matrix `C (s I - A)^-1 B + D` of a dense real system: one complex LU for every input column and one
//! correction from a residual in twice the working precision.

use faer::{c64, cx128, fx128, linalg::solvers::Solve, Mat};

use super::state_space::{finite, sized, StateSpaceError};

fn wide(x: f64) -> fx128 {
    fx128::from_f64(x)
}

fn widen(z: c64) -> cx128 {
    cx128::new(wide(z.re), wide(z.im))
}

fn narrow(z: cx128) -> c64 {
    c64::new(z.re.0 + z.re.1, z.im.0 + z.im.1)
}

/// Evaluate `G(s) = C (s I - A)^-1 B + D`, row-major `p x m`, from row-major `A` (`n x n`), `B` (`n x m`), `C`
/// (`p x n`) and `D` (`p x m`). `s = j omega` is the frequency response at the signed angular frequency `omega`.
///
/// The dynamic terms can nearly cancel, near a resonance or against `D`. The factor is therefore reused for one
/// correction, and `x + dx` is projected before it is rounded.
///
/// # Errors
/// `Width` or `MatrixShape` (a matrix of the wrong size); `NonFinite` (an entry or `s`); `Singular` (`s` is a pole:
/// `s I - A` exactly singular, or a response past the finite range).
#[allow(clippy::many_single_char_names)] // the system's own (A, B, C, D), (n, m, p) and s
pub fn transfer_matrix(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    (n, m, p): (usize, usize, usize),
    s: c64,
) -> Result<Vec<c64>, StateSpaceError> {
    for (what, v, rows, cols) in [
        ("A", a, n, n),
        ("B", b, n, m),
        ("C", c, p, n),
        ("D", d, p, m),
    ] {
        sized(what, v, rows, cols)?;
        finite(what, v)?;
    }
    finite("transfer evaluation point", &[s.re, s.im])?;
    if n == 0 || m == 0 || p == 0 {
        return Ok(d.iter().map(|&value| c64::new(value, 0.0)).collect());
    }
    let singular = || StateSpaceError::Singular {
        what: "transfer evaluation (s I - A)",
    };
    let shift = |i: usize, j: usize| {
        if i == j {
            s
        } else {
            c64::new(0.0, 0.0)
        }
    };
    let rhs = Mat::from_fn(n, m, |i, j| c64::new(b[i * m + j], 0.0));
    let factor =
        Mat::from_fn(n, n, |i, j| shift(i, j) - c64::new(a[i * n + j], 0.0)).partial_piv_lu();
    if (0..n).any(|i| factor.U()[(i, i)] == c64::new(0.0, 0.0)) {
        return Err(singular());
    }
    let solved = factor.solve(&rhs);
    let residual = Mat::from_fn(n, m, |i, j| {
        narrow((0..n).fold(widen(rhs[(i, j)]), |r, k| {
            let entry = widen(shift(i, k)) - widen(c64::new(a[i * n + k], 0.0));
            r - entry * widen(solved[(k, j)])
        }))
    });
    let correction = factor.solve(&residual);
    let mut response = Vec::with_capacity(d.len());
    for i in 0..p {
        for j in 0..m {
            let value = narrow((0..n).fold(widen(c64::new(d[i * m + j], 0.0)), |sum, k| {
                sum + widen(c64::new(c[i * n + k], 0.0))
                    * (widen(solved[(k, j)]) + widen(correction[(k, j)]))
            }));
            if !value.is_finite() {
                return Err(singular());
            }
            response.push(value);
        }
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::{c64, transfer_matrix};

    #[test]
    fn a_feedthrough_zero_keeps_the_authored_sub_ulp_residual() {
        // The binary64 coefficient -1/3 is one rational rounding away
        // from exact cancellation of the DC state gain 1/3.
        let h = transfer_matrix(
            &[-3.0],
            &[1.0],
            &[1.0],
            &[-1.0 / 3.0],
            (1, 1, 1),
            c64::new(0.0, 0.0),
        )
        .unwrap();
        let expected = 2.0_f64.powi(-54) / 3.0;
        assert!(
            (h[0].re - expected).abs() <= f64::EPSILON * expected,
            "{h:?}"
        );
        assert_eq!(h[0].im, 0.0);
    }

    #[test]
    fn a_real_shift_keeps_the_digits_its_rounded_diagonal_loses() {
        // s - a = 1 + 2^-60 rounds to 1; G = 1 / (1 + 2^-60), and against D = -1 only -2^-60 is left.
        let tiny = 2.0_f64.powi(-60);
        let h = transfer_matrix(
            &[-tiny],
            &[1.0],
            &[1.0],
            &[-1.0],
            (1, 1, 1),
            c64::new(1.0, 0.0),
        )
        .unwrap();
        assert!((h[0].re + tiny).abs() <= 1e-15 * tiny, "{h:?}");
    }
}
