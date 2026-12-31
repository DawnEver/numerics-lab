//! Non-uniform B-spline and rational NURBS basis evaluation, derivatives, and knot insertion.
//!
//! Implements Piegl & Tiller, *The NURBS Book* (2nd ed., 1997):
//! - Algorithm A2.1: knot-span binary search ([`BSplineBasis::span`]).
//! - Algorithm A2.2: non-vanishing Cox-de Boor basis evaluation ([`BSplineBasis::eval`]).
//! - Algorithm A2.3: arbitrary-order basis derivatives ([`BSplineBasis::eval_derivatives`]).
//! - Equation 4.8 / Algorithm A4.2: rational NURBS basis and derivatives
//!   ([`BSplineBasis::eval_rational_derivatives`]).
//! - Algorithm A5.1: Boehm single-knot insertion ([`BSplineBasis::insert_knot`]).

use std::fmt;

#[cfg(test)]
mod tests;

/// Why a B-spline knot vector, parameter, or weight slice is invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BSplineError {
    /// Knot vector, degree, continuity, or break specification is malformed.
    Invalid(String),
    /// Evaluation or insertion parameter lies outside the basis domain.
    OutOfDomain(String),
}

impl fmt::Display for BSplineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(why) | Self::OutOfDomain(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for BSplineError {}

/// How [`BSplineBasis::of_kind`] places the knots of `count` basis functions on `[start, end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnotKind {
    /// Open (clamped): `start` and `end` repeated `degree + 1` times, interior knots equally spaced.
    OpenUniform,
    /// Uniform (floating): every knot equally spaced, `degree` of them below `start` and `degree` above `end`.
    Uniform,
}

/// A validated univariate non-uniform B-spline basis of polynomial degree `p`.
///
/// The basis spans `[knots[p], knots[count]]` with `count = knots.len() - p - 1` basis functions.
///
/// A knot may repeat more than `p + 1` times, and the first or last domain span may have zero width. A function whose
/// knots all coincide then has zero support: under the convention `0 / 0 := 0` of the Cox-de Boor recurrence it is
/// zero everywhere, with every derivative, so it is never among the live functions of an evaluation, and the others
/// keep summing to one. Every evaluation happens on a span of positive width, where no such quotient is formed.
#[derive(Debug, Clone, PartialEq)]
pub struct BSplineBasis {
    degree: usize,
    knots: Vec<f64>,
}

/// Sparse two-point affine operator produced by Boehm knot insertion ([`BSplineBasis::insert_knot`]).
///
/// For each refined control index `i` in `0..new_count`, the refined control value is
/// `alpha * P[right] + (1 - alpha) * P[left]` (when `left == right`, `alpha == 1.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct KnotInsertion {
    /// Span index `k` of the original knot vector where the new knot was inserted.
    pub span: usize,
    /// Inserted knot coordinate.
    pub knot: f64,
    /// Per-refined-control-point combination `(left_index, right_index, alpha)`.
    pub weights: Vec<(usize, usize, f64)>,
}

impl KnotInsertion {
    /// Apply this knot insertion to scalar control coefficients.
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if `controls.len()` does not match the pre-insertion basis count.
    pub fn apply_scalars(&self, controls: &[f64]) -> Result<Vec<f64>, BSplineError> {
        let expected = self.weights.len().saturating_sub(1);
        if controls.len() != expected {
            return Err(BSplineError::Invalid(format!(
                "knot insertion expects {expected} control values, got {}",
                controls.len()
            )));
        }
        Ok(self
            .weights
            .iter()
            .map(|&(left, right, alpha)| (1.0 - alpha) * controls[left] + alpha * controls[right])
            .collect())
    }

    /// Apply this knot insertion to row-major control rows of `width` entries (homogeneous or not).
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if `controls` is not one row per pre-insertion basis function.
    pub fn apply_rows(&self, controls: &[f64], width: usize) -> Result<Vec<f64>, BSplineError> {
        let expected = self.weights.len().saturating_sub(1);
        if width == 0 || expected.checked_mul(width) != Some(controls.len()) {
            return Err(BSplineError::Invalid(format!(
                "knot insertion expects {expected} control rows of width {width}, got {} entries",
                controls.len()
            )));
        }
        Ok(self
            .weights
            .iter()
            .flat_map(|&(left, right, alpha)| {
                (0..width).map(move |d| {
                    (1.0 - alpha) * controls[left * width + d] + alpha * controls[right * width + d]
                })
            })
            .collect())
    }

    /// Apply this knot insertion to fixed-dimension control points `[f64; D]`.
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if `controls.len()` does not match the pre-insertion basis count.
    pub fn apply_points<const D: usize>(
        &self,
        controls: &[[f64; D]],
    ) -> Result<Vec<[f64; D]>, BSplineError> {
        let expected = self.weights.len().saturating_sub(1);
        if controls.len() != expected {
            return Err(BSplineError::Invalid(format!(
                "knot insertion expects {expected} control points, got {}",
                controls.len()
            )));
        }
        Ok(self
            .weights
            .iter()
            .map(|&(left, right, alpha)| {
                std::array::from_fn(|d| {
                    (1.0 - alpha) * controls[left][d] + alpha * controls[right][d]
                })
            })
            .collect())
    }
}

impl BSplineBasis {
    /// Construct a validated B-spline basis from its polynomial `degree` and non-decreasing `knots`.
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] when `knots` has fewer than `2 * (degree + 1)` entries, contains
    /// non-finite or decreasing values, or spans a domain `[knots[degree], knots[count]]` of zero width.
    pub fn new(degree: usize, knots: Vec<f64>) -> Result<Self, BSplineError> {
        let min_knots = degree
            .checked_add(1)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BSplineError::Invalid("spline degree overflows knot count".into()))?;
        if knots.len() < min_knots
            || knots.iter().any(|x| !x.is_finite())
            || knots.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(BSplineError::Invalid(
                "give finite non-decreasing knots and at least degree + 1 basis functions".into(),
            ));
        }
        let count = knots.len() - degree - 1;
        if knots[degree] >= knots[count] {
            return Err(BSplineError::Invalid(
                "give a spline domain [knots[degree], knots[count]] of positive width".into(),
            ));
        }
        Ok(Self { degree, knots })
    }

    /// Build a clamped B-spline basis over strictly increasing `breaks` with interior continuity
    /// `C^continuity` (`None` yields discontinuous `C^-1` interior breaks of multiplicity
    /// `degree + 1`).
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if `breaks` has fewer than 2 entries, is non-finite or not
    /// strictly increasing, or `continuity >= Some(degree)`.
    pub fn clamped_from_breaks(
        degree: usize,
        continuity: Option<usize>,
        breaks: &[f64],
    ) -> Result<Self, BSplineError> {
        if breaks.len() < 2
            || breaks.iter().any(|x| !x.is_finite())
            || breaks.windows(2).any(|pair| pair[0] >= pair[1])
            || continuity.is_some_and(|c| c >= degree)
        {
            return Err(BSplineError::Invalid(
                "give strictly increasing finite breaks and interior continuity below the degree"
                    .into(),
            ));
        }
        let end_mult = degree
            .checked_add(1)
            .ok_or_else(|| BSplineError::Invalid("spline degree overflows knot count".into()))?;
        let interior_mult = continuity.map_or(end_mult, |c| degree - c);
        let interior_count = breaks.len() - 2;
        let total = end_mult
            .checked_mul(2)
            .and_then(|v| {
                interior_count
                    .checked_mul(interior_mult)
                    .and_then(|m| v.checked_add(m))
            })
            .ok_or_else(|| BSplineError::Invalid("clamped knot vector length overflow".into()))?;
        let mut knots = Vec::with_capacity(total);
        knots.extend(std::iter::repeat_n(breaks[0], end_mult));
        for &brk in &breaks[1..breaks.len() - 1] {
            knots.extend(std::iter::repeat_n(brk, interior_mult));
        }
        knots.extend(std::iter::repeat_n(breaks[breaks.len() - 1], end_mult));
        Self::new(degree, knots)
    }

    /// Build a B-spline basis of `degree` with `count` basis functions on `[start, end]` placed
    /// according to `kind` ([`KnotKind::OpenUniform`] or floating [`KnotKind::Uniform`]).
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if `count <= degree`, `start` or `end` is non-finite, or
    /// `end <= start`.
    pub fn of_kind(
        kind: KnotKind,
        degree: usize,
        count: usize,
        start: f64,
        end: f64,
    ) -> Result<Self, BSplineError> {
        if count <= degree || !start.is_finite() || !end.is_finite() || end <= start {
            return Err(BSplineError::Invalid(
                "give count > degree and a finite non-empty domain [start, end]".into(),
            ));
        }
        let spans = count - degree;
        let span_width = (end - start) / usize_to_f64(spans);
        let knots = match kind {
            KnotKind::OpenUniform => {
                let mut knots = Vec::with_capacity(count + degree + 1);
                knots.extend(std::iter::repeat_n(start, degree + 1));
                for i in 1..spans {
                    knots.push(start + usize_to_f64(i) * span_width);
                }
                knots.extend(std::iter::repeat_n(end, degree + 1));
                knots
            }
            KnotKind::Uniform => {
                let total = count + degree + 1;
                (0..total)
                    .map(|i| {
                        let offset = usize_to_f64(i) - usize_to_f64(degree);
                        start + offset * span_width
                    })
                    .collect()
            }
        };
        Self::new(degree, knots)
    }

    /// Polynomial degree `p`.
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Full knot vector including endpoint multiplicities.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Number of basis functions (`knots.len() - degree - 1`).
    #[must_use]
    pub fn count(&self) -> usize {
        self.knots.len() - self.degree - 1
    }

    /// Active parameter domain `[knots[degree], knots[count]]`.
    #[must_use]
    pub fn domain(&self) -> [f64; 2] {
        [self.knots[self.degree], self.knots[self.count()]]
    }

    /// Whether the start (`last == false`) or end (`last == true`) is clamped with multiplicity
    /// `degree + 1`.
    #[must_use]
    #[allow(clippy::float_cmp)] // clamping is exact knot repetition
    pub fn is_clamped(&self, last: bool) -> bool {
        if last {
            self.knots[self.count()] == self.knots[self.knots.len() - 1]
        } else {
            self.knots[0] == self.knots[self.degree]
        }
    }

    /// Non-empty knot spans `[u_k, u_{k+1}]` in parameter order, skipping repeated knots.
    pub fn spans(&self) -> impl Iterator<Item = [f64; 2]> + '_ {
        self.knots[self.degree..=self.count()]
            .windows(2)
            .filter(|pair| pair[0] < pair[1])
            .map(|pair| [pair[0], pair[1]])
    }

    /// Verify that `self` and `other` share identical domain endpoints.
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if the two domains differ.
    #[allow(clippy::float_cmp)] // identical partition domains require exact endpoint equality
    pub fn require_same_domain(&self, other: &Self) -> Result<(), BSplineError> {
        let (first, second) = (self.domain(), other.domain());
        if first != second {
            return Err(BSplineError::Invalid(format!(
                "give spline bases with the same parameter domain, not {first:?} and {second:?}"
            )));
        }
        Ok(())
    }

    /// Common integration spans formed by merging every distinct knot of `self` and `other`.
    ///
    /// # Errors
    /// [`BSplineError::Invalid`] if the two domains differ.
    pub fn common_spans(&self, other: &Self) -> Result<Vec<[f64; 2]>, BSplineError> {
        self.require_same_domain(other)?;
        let mut breaks: Vec<f64> = self.spans().chain(other.spans()).flatten().collect();
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        Ok(breaks.windows(2).map(|pair| [pair[0], pair[1]]).collect())
    }

    /// Greville abscissae `g_i` (`i = 0..count`): `sum_i g_i N_i(u) = u` on `[u_p, u_n]` for `p >= 1`.
    ///
    /// For `p == 0`, returns the knot span midpoints `(u_i + u_{i+1}) / 2`.
    #[must_use]
    pub fn greville_abscissae(&self) -> Vec<f64> {
        let n = self.count();
        if self.degree == 0 {
            return (0..n)
                .map(|i| f64::midpoint(self.knots[i], self.knots[i + 1]))
                .collect();
        }
        let inv_p = 1.0 / usize_to_f64(self.degree);
        (0..n)
            .map(|i| self.knots[i + 1..=i + self.degree].iter().sum::<f64>() * inv_p)
            .collect()
    }

    /// Locate the knot span `i` satisfying `knots[i] <= u < knots[i + 1]` (Piegl & Tiller A2.1),
    /// or, for `u == knots[count]`, the last span of positive width: the final endpoint takes its left trace.
    ///
    /// # Errors
    /// [`BSplineError::OutOfDomain`] if `u` is non-finite or outside [`BSplineBasis::domain`].
    pub fn span(&self, u: f64) -> Result<usize, BSplineError> {
        let [lo, hi] = self.domain();
        if !(lo..=hi).contains(&u) {
            return Err(BSplineError::OutOfDomain(format!(
                "parameter {u} is outside [{lo}, {hi}]"
            )));
        }
        Ok(find_span_unchecked(self.degree, &self.knots, u))
    }

    /// Evaluate the `degree + 1` non-vanishing B-spline basis functions at `u` (Piegl & Tiller A2.2).
    ///
    /// Returns `(first_active_index, values)` where `values[j] = N_{first + j, p}(u)`.
    ///
    /// # Errors
    /// [`BSplineError::OutOfDomain`] if `u` is non-finite or outside [`BSplineBasis::domain`].
    pub fn eval(&self, u: f64) -> Result<(usize, Vec<f64>), BSplineError> {
        let span = self.span(u)?;
        let p = self.degree;
        let mut values = vec![0.0; p + 1];
        let mut left = vec![0.0; p + 1];
        let mut right = vec![0.0; p + 1];
        values[0] = 1.0;
        for j in 1..=p {
            left[j] = u - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let temp = values[r] / (right[r + 1] + left[j - r]);
                values[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            values[j] = saved;
        }
        Ok((span - p, values))
    }

    /// Evaluate all basis derivatives `d^k N_{first + j, p}(u) / du^k` for `0 <= k <= max_order`
    /// (Piegl & Tiller Algorithm A2.3).
    ///
    /// Returns `(first_active_index, ders)` where `ders[k][j]` is the `k`-th derivative of
    /// `N_{first + j, p}` at `u`. Rows with `k > degree` are identically zero.
    ///
    /// # Errors
    /// [`BSplineError::OutOfDomain`] if `u` is non-finite or outside [`BSplineBasis::domain`].
    pub fn eval_derivatives(
        &self,
        u: f64,
        max_order: usize,
    ) -> Result<(usize, Vec<Vec<f64>>), BSplineError> {
        let span = self.span(u)?;
        let p = self.degree;
        let n_ders = max_order.min(p);
        let mut ndu = vec![vec![0.0; p + 1]; p + 1];
        let mut left = vec![0.0; p + 1];
        let mut right = vec![0.0; p + 1];
        ndu[0][0] = 1.0;
        for j in 1..=p {
            left[j] = u - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                // Lower triangle: knot differences; upper triangle: basis functions.
                ndu[j][r] = right[r + 1] + left[j - r];
                let temp = ndu[r][j - 1] / ndu[j][r];
                ndu[r][j] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            ndu[j][j] = saved;
        }

        let mut ders = vec![vec![0.0; p + 1]; max_order + 1];
        for j in 0..=p {
            ders[0][j] = ndu[j][p];
        }

        let mut a = [vec![0.0; p + 1], vec![0.0; p + 1]];
        for r in 0..=p {
            let mut s1 = 0usize;
            let mut s2 = 1usize;
            a[0][0] = 1.0;
            for k in 1..=n_ders {
                let mut d = 0.0;
                let rk_is_neg = r < k;
                let pk = p - k;
                if !rk_is_neg {
                    let rk = r - k;
                    a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                    d = a[s2][0] * ndu[rk][pk];
                }
                let j1 = if rk_is_neg { k - r } else { 1 };
                let j2 = if r <= pk + 1 { k - 1 } else { p - r };
                if j1 <= j2 {
                    for j in j1..=j2 {
                        // Safe: r + j >= k (from j >= j1) and r + j - k <= p.
                        let idx = r + j - k;
                        a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][idx];
                        d += a[s2][j] * ndu[idx][pk];
                    }
                }
                if r <= pk {
                    a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                    d += a[s2][k] * ndu[r][pk];
                }
                ders[k][r] = d;
                std::mem::swap(&mut s1, &mut s2);
            }
        }

        // Scale by p! / (p - k)! directly in f64 to avoid integer overflow or u32 saturation.
        let mut scale = 1.0_f64;
        for (k, row) in ders.iter_mut().enumerate().skip(1).take(n_ders) {
            scale *= usize_to_f64(p + 1 - k);
            for val in row {
                *val *= scale;
            }
        }

        Ok((span - p, ders))
    }

    /// Convenience evaluation returning `(first_active_index, [(N_j(u), N'_j(u))])`.
    ///
    /// # Errors
    /// [`BSplineError::OutOfDomain`] if `u` is non-finite or outside [`BSplineBasis::domain`].
    pub fn eval_value_and_slope(&self, u: f64) -> Result<(usize, Vec<[f64; 2]>), BSplineError> {
        let (first, ders) = self.eval_derivatives(u, 1)?;
        let pairs = ders[0]
            .iter()
            .zip(&ders[1])
            .map(|(&n, &dn)| [n, dn])
            .collect();
        Ok((first, pairs))
    }

    /// Evaluate the rational NURBS basis functions `R_{first + j}(u)` and their derivatives up to
    /// `max_order` using the Leibniz quotient rule (Piegl & Tiller eq. 4.8).
    ///
    /// # Errors
    /// - [`BSplineError::Invalid`] if `weights.len() != self.count()` or any weight is non-finite
    ///   or `<= 0.0`.
    /// - [`BSplineError::OutOfDomain`] if `u` is non-finite or outside [`BSplineBasis::domain`].
    pub fn eval_rational_derivatives(
        &self,
        u: f64,
        weights: &[f64],
        max_order: usize,
    ) -> Result<(usize, Vec<Vec<f64>>), BSplineError> {
        if weights.len() != self.count() {
            return Err(BSplineError::Invalid(format!(
                "rational basis expects {} weights, got {}",
                self.count(),
                weights.len()
            )));
        }
        if let Some(at) = weights.iter().position(|&w| !w.is_finite() || w <= 0.0) {
            return Err(BSplineError::Invalid(format!(
                "weight {at} must be finite and positive, got {}",
                weights[at]
            )));
        }
        let (first, nders) = self.eval_derivatives(u, max_order)?;
        let width = self.degree + 1;
        let local_w = &weights[first..first + width];

        // Denominator derivatives W^{(k)} = sum_j N_j^{(k)} w_j.
        let mut w_ders = vec![0.0; max_order + 1];
        for k in 0..=max_order {
            w_ders[k] = nders[k].iter().zip(local_w).map(|(&nk, &w)| nk * w).sum();
        }
        let inv_w0 = 1.0 / w_ders[0];

        let mut r_ders = vec![vec![0.0; width]; max_order + 1];
        for k in 0..=max_order {
            for j in 0..width {
                let mut v = nders[k][j] * local_w[j];
                for i in 1..=k {
                    v -= binomial_f64(k, i) * w_ders[i] * r_ders[k - i][j];
                }
                r_ders[k][j] = v * inv_w0;
            }
        }
        Ok((first, r_ders))
    }

    /// Insert a single knot `u` into the knot vector using Boehm's algorithm (Piegl & Tiller A5.1).
    ///
    /// Returns the refined [`BSplineBasis`] and the sparse [`KnotInsertion`] operator mapping
    /// original control points/coefficients to refined ones while preserving the represented curve
    /// or function identically.
    ///
    /// # Errors
    /// - [`BSplineError::OutOfDomain`] if `u` is outside the basis domain.
    /// - [`BSplineError::Invalid`] if `u` already has multiplicity `degree + 1` (including any
    ///   clamped domain endpoint).
    #[allow(clippy::float_cmp)] // knot multiplicity is exact knot equality
    pub fn insert_knot(&self, u: f64) -> Result<(Self, KnotInsertion), BSplineError> {
        let span = self.span(u)?;
        let p = self.degree;
        let n = self.count();
        let existing_mult = self.knots.iter().filter(|&&k| k == u).count();
        if existing_mult > p {
            let [lo, hi] = self.domain();
            let detail = if u == lo || u == hi {
                "clamped endpoint already has maximum multiplicity"
            } else {
                "knot already has maximum multiplicity"
            };
            return Err(BSplineError::Invalid(format!(
                "cannot insert knot {u}: {detail} {existing_mult} (degree + 1 = {})",
                p + 1
            )));
        }

        let mut new_knots = Vec::with_capacity(self.knots.len() + 1);
        new_knots.extend_from_slice(&self.knots[..=span]);
        new_knots.push(u);
        new_knots.extend_from_slice(&self.knots[span + 1..]);
        let refined = Self::new(p, new_knots)?;

        let mut weights = Vec::with_capacity(n + 1);
        for i in 0..=n {
            if i <= span.saturating_sub(p) {
                weights.push((i, i, 1.0));
            } else if i <= span {
                let denom = self.knots[i + p] - self.knots[i];
                let alpha = if denom > 0.0 {
                    (u - self.knots[i]) / denom
                } else {
                    0.0
                };
                weights.push((i - 1, i, alpha));
            } else {
                weights.push((i - 1, i - 1, 1.0));
            }
        }
        Ok((
            refined,
            KnotInsertion {
                span,
                knot: u,
                weights,
            },
        ))
    }
}

/// The clamped knot vector of a field of `degree` on the breaks of a geometry's `source` knots of `source_degree`:
/// every interior break keeps the geometry's continuity, its multiplicity raised or lowered with the degree and held
/// within `1..=degree`.
///
/// # Errors
/// [`BSplineError::Invalid`] for an empty, unordered or non-finite `source`, or one of zero length.
#[allow(clippy::float_cmp)] // knot multiplicity is exact knot equality
pub fn field_knots(
    source: &[f64],
    source_degree: usize,
    degree: usize,
) -> Result<Vec<f64>, BSplineError> {
    let invalid = |why: &str| BSplineError::Invalid(why.into());
    let (&lo, &hi) = source
        .first()
        .zip(source.last())
        .ok_or_else(|| invalid("field knots need a source interval"))?;
    if lo >= hi || source.iter().any(|x| !x.is_finite()) || source.windows(2).any(|w| w[0] > w[1]) {
        return Err(invalid("field knots need a finite ordered source interval"));
    }
    let end = degree
        .checked_add(1)
        .ok_or_else(|| invalid("field degree is too large"))?;
    let mut out = vec![lo; end];
    for run in source.chunk_by(|a, b| a == b) {
        if run[0] > lo && run[0] < hi {
            let count = if degree >= source_degree {
                run.len().saturating_add(degree - source_degree)
            } else {
                run.len().saturating_sub(source_degree - degree)
            };
            out.extend(std::iter::repeat_n(run[0], count.max(1).min(degree)));
        }
    }
    out.extend(std::iter::repeat_n(hi, end));
    Ok(out)
}

/// Binary search for the knot span `i` with `knots[i] <= u < knots[i + 1]` (Piegl & Tiller A2.1), for `u` in the
/// domain; the right endpoint takes the last span of positive width, which a domain of positive width has.
fn find_span_unchecked(degree: usize, knots: &[f64], u: f64) -> usize {
    let end = knots.len() - degree - 1;
    if u >= knots[end] {
        knots.partition_point(|&k| k < knots[end]) - 1
    } else {
        knots.partition_point(|&k| k <= u) - 1
    }
}

/// Convert a spline degree or derivative order (`usize`, always far below `2^53`) to `f64`.
#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

/// Exact binomial coefficient `C(n, k)` as `f64` for small derivative orders.
fn binomial_f64(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut num = 1.0;
    for i in 1..=k {
        num = num * usize_to_f64(n + 1 - i) / usize_to_f64(i);
    }
    num
}
