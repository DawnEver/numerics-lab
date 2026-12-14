//! Stability of real characteristic polynomials: the ONE Routh-Hurwitz table, and the certificates that reduce to it.
//!
//! Coefficients are in descending powers. [`routh_hurwitz`] is the verdict and margin of strict Hurwitz stability
//! (every root in the open left half-plane); [`is_hurwitz`] reads its verdict; [`is_schur`] (every root in the open
//! unit disk) and [`is_kharitonov_hurwitz`] (every member of an interval polynomial) reduce to it.
//!
//! The table. The inequality convention is `g >= 0`: [`RouthHurwitz::margin`] `> 0` means strictly Hurwitz, `<= 0`
//! unstable or marginal -- for every accepted input, because the margin is read off the same scaled table as the
//! verdict.
//! - The first column is built by the fraction-free Bareiss-Routh recurrence, so every entry is a Hurwitz-minor-like
//!   quantity free of nested pivot denominators: rows 0 and 1 are the even and odd coefficients; row `i` in `2..n` is
//!   `(r[i-1][0] r[i-2][j+1] - r[i-2][0] r[i-1][j+1]) / d` with `d = 1` for `i <= 3`, else `r[i-3][0]`; row `n` is the
//!   constant coefficient. A zero pivot stops the table (the entry 0 is recorded: not strictly Hurwitz, an
//!   imaginary-axis root is refused rather than continued).
//! - A negative leading coefficient is normalized by negating the polynomial (same roots).
//! - Neither the verdict nor the margin is read off the raw products: on `1e-200 (s + 1)^3` they underflow to zero,
//!   and on `1e200 (s^3 + s^2 + s + 1)` an entry is `inf - inf = NaN`. They are read off the table of the scaled
//!   polynomial `a_k w^(n-k) / c` (`s = w sigma`, `w` and `c` powers of two: `w ~ (a_n / a_0)^(1/n)` balances the
//!   ends, `c` the largest coefficient magnitude), whose roots are the originals over `w > 0`; its first non-positive
//!   entry is the witness (`violated_index`) and its minimum is the margin. The raw column is kept, informative only.
//!
//! Schur: `P(z)` of degree `n` is Schur iff its Mobius transform `Q(w) = (1 - w)^n P((1 + w)/(1 - w))` is Hurwitz;
//! `Q(0) = P(1)` and the leading coefficient of `Q` is `(-1)^n P(-1)`, so a root on `z = +-1` surfaces as a zero
//! coefficient, which the table refuses.
//!
//! Kharitonov: an interval polynomial `sum [l_k, u_k] s^k` with a sign-definite leading interval is Hurwitz for every
//! member iff its four vertex polynomials are, ascending coefficient `k` taken from the bound pattern `(l, l, u, u)`,
//! `(u, u, l, l)`, `(l, u, u, l)`, `(u, l, l, u)` repeated with period 4. A reversed or non-finite bound, or a leading
//! interval containing zero, is refused.

use core::fmt;

/// The Routh-Hurwitz verdict of one polynomial.
#[derive(Debug, Clone, PartialEq)]
pub struct RouthHurwitz {
    /// The Bareiss-Routh first column, after leading-coefficient normalization (coefficient units; may under- or
    /// overflow to 0, inf or NaN on extreme scales: informative only, never judged).
    pub first_column: Vec<f64>,
    /// `min(scaled_first_column)`: dimensionless (the table of the polynomial scaled by exact powers of two), always
    /// finite, and `> 0` exactly when [`Self::stable`].
    pub margin: f64,
    /// The first column of the scaled polynomial (dimensionless), the one the verdict reads.
    pub scaled_first_column: Vec<f64>,
    /// The first non-positive entry of `scaled_first_column`, if any.
    pub violated_index: Option<usize>,
}

impl RouthHurwitz {
    /// Strictly Hurwitz: every scaled first-column entry is positive.
    #[must_use]
    pub fn stable(&self) -> bool {
        self.violated_index.is_none()
    }
}

/// A polynomial the criterion cannot judge, by name.
#[derive(Debug, Clone, PartialEq)]
pub enum RouthHurwitzError {
    /// Fewer than two coefficients: degree below 1.
    DegreeBelowOne { len: usize },
    /// The leading coefficient is zero: the degree is not what was given.
    ZeroLeadingCoefficient,
    /// A coefficient is NaN or infinite.
    NonFiniteCoefficient { index: usize, value: f64 },
    /// A scaled table entry overflowed `f64`.
    NonFiniteEntry { row: usize },
    /// a nonzero coefficient the frequency and magnitude scaling cannot carry in `f64`.
    UnresolvableScale { index: usize },
}

impl fmt::Display for RouthHurwitzError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegreeBelowOne { len } => {
                write!(
                    f,
                    "Routh-Hurwitz needs degree >= 1 (at least 2 coefficients), got {len}"
                )
            }
            Self::ZeroLeadingCoefficient => {
                write!(f, "Routh-Hurwitz: the leading coefficient is zero; drop it")
            }
            Self::NonFiniteCoefficient { index, value } => {
                write!(
                    f,
                    "Routh-Hurwitz: coefficient {index} is not finite ({value})"
                )
            }
            Self::NonFiniteEntry { row } => {
                write!(f, "Routh-Hurwitz: first-column entry {row} overflows f64")
            }
            Self::UnresolvableScale { index } => write!(
                f,
                "Routh-Hurwitz: coefficient {index} under- or overflows f64 once the polynomial is scaled"
            ),
        }
    }
}

impl std::error::Error for RouthHurwitzError {}

/// The Routh-Hurwitz verdict of `coefficients` (descending powers of `s`, leading first).
///
/// # Errors
/// [`RouthHurwitzError`] by name: degree below 1, zero leading coefficient, a non-finite coefficient or entry.
pub fn routh_hurwitz(coefficients: &[f64]) -> Result<RouthHurwitz, RouthHurwitzError> {
    if coefficients.len() < 2 {
        return Err(RouthHurwitzError::DegreeBelowOne {
            len: coefficients.len(),
        });
    }
    if let Some((index, &value)) = coefficients
        .iter()
        .enumerate()
        .find(|(_, c)| !c.is_finite())
    {
        return Err(RouthHurwitzError::NonFiniteCoefficient { index, value });
    }
    if coefficients[0] == 0.0 {
        return Err(RouthHurwitzError::ZeroLeadingCoefficient);
    }
    let sign = coefficients[0].signum();
    let a: Vec<f64> = coefficients.iter().map(|c| sign * c).collect();
    let scaled = scale(&a)?;
    let scaled_first_column = table(&scaled);
    if let Some(row) = scaled_first_column.iter().position(|v| !v.is_finite()) {
        return Err(RouthHurwitzError::NonFiniteEntry { row });
    }
    let violated_index = scaled_first_column.iter().position(|&v| v <= 0.0);
    let margin = scaled_first_column
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let first_column = table(&a);
    Ok(RouthHurwitz {
        first_column,
        margin,
        scaled_first_column,
        violated_index,
    })
}

/// `a_k w^(n-k) / c` (descending `a_k`, `s = w sigma`) with `w = 2^round(log2(a_n / a_0) / n)` (1 when `a_n = 0`) and `c` the power of two nearest the
/// largest scaled magnitude: the same roots over `w`, ends balanced, magnitudes near one.
fn scale(a: &[f64]) -> Result<Vec<f64>, RouthHurwitzError> {
    let n = a.len() - 1;
    // log2 w, an integer so `w` is a power of two.
    #[expect(
        clippy::cast_precision_loss,
        reason = "a polynomial degree is far below 2^52"
    )]
    let log_w = if a[n] == 0.0 {
        0.0
    } else {
        ((a[n].abs().log2() - a[0].abs().log2()) / n as f64).round()
    };
    // log2 of each |a_k w^(n-k)|, computed in logs so the scaling itself never under- or overflows.
    #[expect(
        clippy::cast_precision_loss,
        reason = "a polynomial degree is far below 2^52"
    )]
    let logs: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(k, c)| {
            if *c == 0.0 {
                f64::NEG_INFINITY
            } else {
                ((n - k) as f64).mul_add(log_w, c.abs().log2())
            }
        })
        .collect();
    let top = logs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .round();
    a.iter()
        .enumerate()
        .map(|(index, c)| {
            if *c == 0.0 {
                return Ok(0.0);
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "integral exponents far inside i32"
            )]
            let e = (k_log_w(n - index, log_w) - top) as i32;
            let v = ldexp(*c, e);
            if v == 0.0 || !v.is_finite() {
                Err(RouthHurwitzError::UnresolvableScale { index })
            } else {
                Ok(v)
            }
        })
        .collect()
}

/// `j log2 w`, exact for an integral `log2 w`.
#[expect(
    clippy::cast_precision_loss,
    reason = "a polynomial degree is far below 2^52"
)]
fn k_log_w(j: usize, log_w: f64) -> f64 {
    j as f64 * log_w
}

/// `x 2^e`, exact unless the result leaves the normal range, applied in steps that never overflow the factor.
fn ldexp(mut x: f64, mut e: i32) -> f64 {
    while e != 0 {
        let step = e.clamp(-1000, 1000);
        x *= 2.0_f64.powi(step);
        e -= step;
    }
    x
}

/// The fraction-free Bareiss-Routh first column of `a` (leading coefficient positive).
fn table(a: &[f64]) -> Vec<f64> {
    let n = a.len() - 1;
    let width = a.len().div_ceil(2);
    let take = |start: usize| -> Vec<f64> {
        let mut row: Vec<f64> = a.iter().skip(start).step_by(2).copied().collect();
        row.resize(width, 0.0);
        row
    };
    let mut rows = vec![take(0), take(1)];
    let mut first_column = vec![rows[0][0], rows[1][0]];
    for i in 2..=n {
        let (prev, prev2) = (&rows[i - 1], &rows[i - 2]);
        if prev[0] == 0.0 {
            first_column.push(0.0);
            break;
        }
        if i == n {
            first_column.push(a[n]);
            break;
        }
        let divisor = if i <= 3 { 1.0 } else { rows[i - 3][0] };
        let mut row: Vec<f64> = (0..width - 1)
            .map(|j| (prev[0] * prev2[j + 1] - prev2[0] * prev[j + 1]) / divisor)
            .collect();
        row.push(0.0);
        first_column.push(row[0]);
        rows.push(row);
    }
    first_column
}

/// Every root of `p` (descending powers) in the OPEN left half-plane: a nonzero constant has no root; otherwise the
/// verdict of [`routh_hurwitz`], a polynomial it refuses (non-finite, zero leading coefficient) being not Hurwitz.
#[must_use]
pub fn is_hurwitz(p: &[f64]) -> bool {
    match p {
        [] => false,
        [constant] => constant.is_finite() && *constant != 0.0,
        _ => routh_hurwitz(p).is_ok_and(|verdict| verdict.stable()),
    }
}

/// Every root of `p` (descending powers) strictly inside the unit circle, by the bilinear transform and Routh.
#[must_use]
pub fn is_schur(p: &[f64]) -> bool {
    let Some(n) = p.len().checked_sub(1) else {
        return false;
    };
    if p.iter().any(|c| !c.is_finite()) || p[0] == 0.0 {
        return false;
    }
    // q (ascending in w) = sum_k a_k (1 + w)^k (1 - w)^(n - k), a_k the ascending coefficient of z^k.
    let mut q = vec![0.0; n + 1];
    for k in 0..=n {
        let a_k = p[n - k];
        if a_k == 0.0 {
            continue;
        }
        let mut term = vec![a_k];
        for _ in 0..k {
            term = mul_linear(&term, 1.0);
        }
        for _ in k..n {
            term = mul_linear(&term, -1.0);
        }
        for (qi, ti) in q.iter_mut().zip(&term) {
            *qi += ti;
        }
    }
    let sign = if q[n] < 0.0 { -1.0 } else { 1.0 };
    let descending: Vec<f64> = q.iter().rev().map(|c| sign * c).collect();
    is_hurwitz(&descending)
}

/// Every polynomial with coefficients in `[lower[i], upper[i]]` (descending powers) strictly Hurwitz, by the four
/// Kharitonov vertex polynomials.
#[must_use]
pub fn is_kharitonov_hurwitz(lower: &[f64], upper: &[f64]) -> bool {
    const PATTERNS: [[bool; 4]; 4] = [
        [false, false, true, true],
        [true, true, false, false],
        [false, true, true, false],
        [true, false, false, true],
    ];
    let n = lower.len();
    if n == 0 || upper.len() != n {
        return false;
    }
    if lower
        .iter()
        .zip(upper)
        .any(|(l, u)| !l.is_finite() || !u.is_finite() || l > u)
    {
        return false;
    }
    let (l, u): (Vec<f64>, Vec<f64>) = if lower[0] > 0.0 {
        (lower.to_vec(), upper.to_vec())
    } else if upper[0] < 0.0 {
        (
            upper.iter().map(|c| -c).collect(),
            lower.iter().map(|c| -c).collect(),
        )
    } else {
        return false;
    };
    PATTERNS.iter().all(|pattern| {
        let vertex: Vec<f64> = (0..n)
            .map(|i| if pattern[(n - 1 - i) % 4] { u[i] } else { l[i] })
            .collect();
        is_hurwitz(&vertex)
    })
}

/// `t (1 + s w)`, ascending powers of `w`.
fn mul_linear(t: &[f64], s: f64) -> Vec<f64> {
    let mut out = vec![0.0; t.len() + 1];
    for (i, c) in t.iter().enumerate() {
        out[i] += c;
        out[i + 1] += s * c;
    }
    out
}
