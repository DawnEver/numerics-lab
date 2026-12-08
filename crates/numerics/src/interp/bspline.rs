//! The general B-spline basis on a validated knot vector: span search and Cox-de Boor values with every derivative
//! (Piegl and Tiller, *The NURBS Book*, algorithms A2.1, A2.2 and A2.3).
//!
//! A [`KnotVector`] of degree `p` and `m + 1` knots carries `n + 1 = m - p` basis functions on the parameter domain
//! `[u_p, u_(n+1)]`. It is built from explicit knots ([`KnotVector::new`]) or by a [`KnotKind`]
//! ([`KnotVector::of_kind`]); either way it is refused with a named [`KnotError`] unless it is finite,
//! non-decreasing, no knot repeats more than `p + 1` times, and the domain is non-empty.

use std::fmt;

/// How [`KnotVector::of_kind`] places the knots of `count` basis functions on `[a, b]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnotKind {
    /// Open (clamped): `a` and `b` repeated `p + 1` times, the interior knots equally spaced; the curve
    /// interpolates its end control points.
    OpenUniform,
    /// Uniform (floating): every knot equally spaced, `p` of them below `a` and `p` above `b`.
    Uniform,
}

/// Why a knot vector, or a parameter on it, was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KnotError {
    /// Fewer knots than the `2 (p + 1)` a single degree-`p` function needs.
    TooFew { len: usize, least: usize },
    /// The knot at `index` is NaN or infinite.
    NotFinite { index: usize },
    /// The knot at `index` is below its predecessor.
    Decreasing { index: usize },
    /// The knot first appearing at `index` repeats `multiplicity` times, above the `limit = p + 1`.
    Multiplicity {
        index: usize,
        multiplicity: usize,
        limit: usize,
    },
    /// The parameter domain `[u_p, u_(n+1)]` is empty (or `b <= a` was asked of [`KnotVector::of_kind`]).
    EmptyDomain,
    /// The parameter `u` lies outside the domain `[low, high]` (or is NaN).
    OutsideDomain { u: f64, low: f64, high: f64 },
}

impl fmt::Display for KnotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFew { len, least } => {
                write!(f, "{len} knots, a degree needs at least {least}")
            }
            Self::NotFinite { index } => write!(f, "knot {index} is not finite"),
            Self::Decreasing { index } => write!(f, "knot {index} is below its predecessor"),
            Self::Multiplicity {
                index,
                multiplicity,
                limit,
            } => write!(
                f,
                "knot {index} repeats {multiplicity} times, above degree + 1 = {limit}"
            ),
            Self::EmptyDomain => write!(f, "the parameter domain is empty"),
            Self::OutsideDomain { u, low, high } => {
                write!(f, "parameter {u} is outside the domain [{low}, {high}]")
            }
        }
    }
}

impl std::error::Error for KnotError {}

/// A validated knot vector with its degree.
#[derive(Debug, Clone, PartialEq)]
pub struct KnotVector {
    degree: usize,
    knots: Vec<f64>,
}

/// `n` as a float (a knot count is far below 2^32).
fn real(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

impl KnotVector {
    /// The degree-`degree` basis on the explicit `knots`.
    ///
    /// # Errors
    /// [`KnotError::TooFew`], [`KnotError::NotFinite`], [`KnotError::Decreasing`], [`KnotError::Multiplicity`],
    /// [`KnotError::EmptyDomain`].
    pub fn new(degree: usize, knots: Vec<f64>) -> Result<Self, KnotError> {
        let least = 2 * (degree + 1);
        if knots.len() < least {
            return Err(KnotError::TooFew {
                len: knots.len(),
                least,
            });
        }
        if let Some(index) = knots.iter().position(|k| !k.is_finite()) {
            return Err(KnotError::NotFinite { index });
        }
        if let Some(index) = (1..knots.len()).find(|&i| knots[i] < knots[i - 1]) {
            return Err(KnotError::Decreasing { index });
        }
        let mut index = 0;
        while index < knots.len() {
            let first = knots[index];
            let multiplicity = knots[index..]
                .iter()
                .take_while(|&&k| k.total_cmp(&first).is_eq())
                .count();
            if multiplicity > degree + 1 {
                return Err(KnotError::Multiplicity {
                    index,
                    multiplicity,
                    limit: degree + 1,
                });
            }
            index += multiplicity;
        }
        let k = Self { degree, knots };
        let (low, high) = k.domain();
        if high <= low {
            return Err(KnotError::EmptyDomain);
        }
        Ok(k)
    }

    /// `count` degree-`degree` basis functions on the domain `[a, b]`, knots placed by `kind`.
    ///
    /// # Errors
    /// [`KnotError::EmptyDomain`] for `b <= a`; [`KnotError::TooFew`] for `count <= degree`; otherwise as
    /// [`KnotVector::new`].
    pub fn of_kind(
        kind: KnotKind,
        degree: usize,
        count: usize,
        a: f64,
        b: f64,
    ) -> Result<Self, KnotError> {
        // reject a and b both finite-and-ordered (NaN fails the comparison too)
        if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
            return Err(KnotError::EmptyDomain);
        }
        let len = count + degree + 1;
        if count <= degree {
            return Err(KnotError::TooFew {
                len,
                least: 2 * (degree + 1),
            });
        }
        let spans = real(count - degree);
        let at = |i: f64| a + (b - a) * i / spans;
        let knots = match kind {
            KnotKind::OpenUniform => (0..len)
                .map(|i| {
                    if i <= degree {
                        a
                    } else if i >= count {
                        b
                    } else {
                        at(real(i - degree))
                    }
                })
                .collect(),
            KnotKind::Uniform => (0..len).map(|i| at(real(i) - real(degree))).collect(),
        };
        Self::new(degree, knots)
    }

    /// The degree `p`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The knots `u_0 ..= u_m`.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// The number `n + 1 = m - p` of basis functions (control points).
    #[must_use]
    pub fn count(&self) -> usize {
        self.knots.len() - self.degree - 1
    }

    /// The parameter domain `[u_p, u_(n+1)]`.
    #[must_use]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.count()])
    }

    /// The non-empty knot spans of the domain, as `(span index i, u_i, u_(i+1))`, ascending.
    #[must_use]
    pub fn spans(&self) -> Vec<(usize, f64, f64)> {
        (self.degree..self.count())
            .filter(|&i| self.knots[i + 1] > self.knots[i])
            .map(|i| (i, self.knots[i], self.knots[i + 1]))
            .collect()
    }

    /// A2.1: the span `i` with `u_i <= u < u_(i+1)` and `u_i < u_(i+1)`; the domain's right end belongs to the last
    /// non-empty span.
    ///
    /// # Errors
    /// [`KnotError::OutsideDomain`] for `u` outside the domain or NaN.
    pub fn find_span(&self, u: f64) -> Result<usize, KnotError> {
        let (low, high) = self.domain();
        if !(low..=high).contains(&u) {
            return Err(KnotError::OutsideDomain { u, low, high });
        }
        let n = self.count() - 1;
        if u >= high {
            // the last span with positive length
            return Ok((self.degree..=n)
                .rev()
                .find(|&i| self.knots[i] < self.knots[i + 1])
                .unwrap_or(n));
        }
        let (mut lo, mut hi) = (self.degree, n + 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if u < self.knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(lo)
    }

    /// A2.2: the `p + 1` non-zero basis values `N_(i-p,p)(u) ..= N_(i,p)(u)` with their span `i`.
    ///
    /// # Errors
    /// As [`KnotVector::find_span`].
    pub fn basis(&self, u: f64) -> Result<(usize, Vec<f64>), KnotError> {
        let span = self.find_span(u)?;
        let p = self.degree;
        let (mut left, mut right) = (vec![0.0; p + 1], vec![0.0; p + 1]);
        let mut n = vec![0.0; p + 1];
        n[0] = 1.0;
        for j in 1..=p {
            left[j] = u - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let temp = n[r] / (right[r + 1] + left[j - r]);
                n[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            n[j] = saved;
        }
        Ok((span, n))
    }

    /// A2.3: the non-zero basis functions and their derivatives up to `order` at `u`: `d[k][j] = N^(k)_(i-p+j,p)(u)`
    /// for `k = 0 ..= order`, with the span `i`. Rows above the degree are zero.
    ///
    /// # Errors
    /// As [`KnotVector::find_span`].
    #[allow(clippy::many_single_char_names, clippy::similar_names)] // the book's names
    pub fn basis_derivatives(
        &self,
        u: f64,
        order: usize,
    ) -> Result<(usize, Vec<Vec<f64>>), KnotError> {
        let span = self.find_span(u)?;
        let p = self.degree;
        let k_top = order.min(p);
        // ndu: basis values (upper triangle incl. diagonal) and knot differences (lower triangle)
        let mut ndu = vec![vec![0.0; p + 1]; p + 1];
        let (mut left, mut right) = (vec![0.0; p + 1], vec![0.0; p + 1]);
        ndu[0][0] = 1.0;
        for j in 1..=p {
            left[j] = u - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                ndu[j][r] = right[r + 1] + left[j - r];
                let temp = ndu[r][j - 1] / ndu[j][r];
                ndu[r][j] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            ndu[j][j] = saved;
        }
        let mut ders = vec![vec![0.0; p + 1]; order + 1];
        for j in 0..=p {
            ders[0][j] = ndu[j][p];
        }
        let mut a = [vec![0.0; p + 1], vec![0.0; p + 1]];
        for r in 0..=p {
            let (mut s1, mut s2) = (0, 1);
            a[0][0] = 1.0;
            for k in 1..=k_top {
                let mut d = 0.0;
                let pk = p - k;
                if r >= k {
                    let rk = r - k;
                    a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                    d = a[s2][0] * ndu[rk][pk];
                }
                // j runs over 1 ..= j2 where r - k + j stays in 0 ..= pk
                let j1 = if r + 1 >= k { 1 } else { k - r };
                let j2 = if r <= pk + 1 { k - 1 } else { p - r };
                for j in j1..=j2 {
                    let rkj = r + j - k;
                    a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rkj];
                    d += a[s2][j] * ndu[rkj][pk];
                }
                if r <= pk {
                    a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                    d += a[s2][k] * ndu[r][pk];
                }
                ders[k][r] = d;
                std::mem::swap(&mut s1, &mut s2);
            }
        }
        let mut factor = real(p);
        for (k, row) in ders.iter_mut().enumerate().take(k_top + 1).skip(1) {
            for x in row {
                *x *= factor;
            }
            factor *= real(p - k);
        }
        Ok((span, ders))
    }
}

#[cfg(test)]
mod tests;
