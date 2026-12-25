//! A piecewise polynomial in `SciPy` `PPoly`'s local power basis -- evaluation, derivatives and the
//! exact antiderivative.
//!
//! Interval `i` holds `p_i(x) = sum_k c[i][k] (x - x_i)^(order-1-k)` (highest power first, scipy's
//! layout). Built from the ONE PCHIP slope rule ([`super::pchip_slopes`]) with scipy
//! `CubicHermiteSpline`'s coefficient formula, from the natural cubic spline's curvatures, or from
//! straight segments. Pure numerics: no unit, no material.

use super::pchip_slopes;

/// Piecewise polynomial over strictly ascending breakpoints `x`.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewisePoly {
    x: Vec<f64>,
    c: Vec<Vec<f64>>,
}

impl PiecewisePoly {
    /// The monotone PCHIP through `(x, y)`, as scipy's `PchipInterpolator`.
    #[must_use]
    pub fn pchip(x: &[f64], y: &[f64]) -> Self {
        let m = pchip_slopes(x, y);
        let c = (0..x.len() - 1)
            .map(|i| {
                let dx = x[i + 1] - x[i];
                let slope = (y[i + 1] - y[i]) / dx;
                let t = (m[i] + m[i + 1] - 2.0 * slope) / dx;
                vec![t / dx, (slope - m[i]) / dx - t, m[i], y[i]]
            })
            .collect();
        Self { x: x.to_vec(), c }
    }

    /// The natural cubic spline through `(x, y)`: two continuous derivatives, zero curvature at both
    /// ends, as scipy's `CubicSpline(x, y, bc_type="natural")`. It is no shape-preserving curve: it
    /// may overshoot the samples ([`Self::pchip`] does not). Two samples give the straight segment.
    #[must_use]
    pub fn natural_cubic(x: &[f64], y: &[f64]) -> Self {
        let n = x.len();
        let step: Vec<f64> = x.windows(2).map(|p| p[1] - p[0]).collect();
        let secant: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / step[i]).collect();
        // Curvature m of the knots: h_{i-1} m_{i-1} + 2 (h_{i-1} + h_i) m_i + h_i m_{i+1} =
        // 6 (s_i - s_{i-1}), m_0 = m_{n-1} = 0. Strictly diagonally dominant, so elimination
        // without pivoting is stable.
        let mut m = vec![0.0; n];
        let mut upper = vec![0.0; n];
        for i in 1..n - 1 {
            let pivot = 2.0 * (step[i - 1] + step[i]) - step[i - 1] * upper[i - 1];
            upper[i] = step[i] / pivot;
            m[i] = (6.0 * (secant[i] - secant[i - 1]) - step[i - 1] * m[i - 1]) / pivot;
        }
        m[n - 1] = 0.0;
        for i in (1..n - 1).rev() {
            m[i] -= upper[i] * m[i + 1];
        }
        let c = (0..n - 1)
            .map(|i| {
                let slope = secant[i] - step[i] * (2.0 * m[i] + m[i + 1]) / 6.0;
                vec![(m[i + 1] - m[i]) / (6.0 * step[i]), 0.5 * m[i], slope, y[i]]
            })
            .collect();
        Self { x: x.to_vec(), c }
    }

    /// Straight segments through `(x, y)`.
    #[must_use]
    pub fn linear(x: &[f64], y: &[f64]) -> Self {
        let c = (0..x.len() - 1)
            .map(|i| vec![(y[i + 1] - y[i]) / (x[i + 1] - x[i]), y[i]])
            .collect();
        Self { x: x.to_vec(), c }
    }

    /// The breakpoints.
    #[must_use]
    pub fn breakpoints(&self) -> &[f64] {
        &self.x
    }

    /// Each interval's coefficients, highest power first (scipy `PPoly.c[:, i]`).
    #[must_use]
    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.c
    }

    /// The leading (highest-power) coefficient of each interval.
    #[must_use]
    pub fn leading(&self) -> Vec<f64> {
        self.c.iter().map(|c| c[0]).collect()
    }

    /// scipy's interval: `x_i <= xq < x_{i+1}`, the last interval at and past the right end, the
    /// first before the left.
    fn interval(&self, xq: f64) -> usize {
        self.x
            .partition_point(|&v| v <= xq)
            .clamp(1, self.x.len() - 1)
            - 1
    }

    /// The `nu`-th derivative at `xq` (Horner in the local coordinate, as scipy evaluates).
    #[must_use]
    // A polynomial power converts to f64 exactly.
    #[allow(clippy::cast_precision_loss)]
    pub fn eval(&self, xq: f64, nu: usize) -> f64 {
        let i = self.interval(xq);
        let c = &self.c[i];
        let order = c.len();
        if nu >= order {
            return 0.0;
        }
        let dx = xq - self.x[i];
        let mut acc = 0.0;
        for (k, &ck) in c[..order - nu].iter().enumerate() {
            let power = order - 1 - k;
            let factor: f64 = (power - nu + 1..=power).map(|p| p as f64).product();
            acc = acc * dx + ck * factor;
        }
        acc
    }

    /// The exact antiderivative, zero at `x_0` and continuous across every breakpoint (scipy's
    /// `PPoly.antiderivative`: coefficients over their new powers, constants fixed left to right).
    ///
    /// # Panics
    /// Never: every interval carries a constant term.
    #[must_use]
    // A polynomial order converts to f64 exactly.
    #[allow(clippy::cast_precision_loss)]
    pub fn antiderivative(&self) -> Self {
        let mut c: Vec<Vec<f64>> = self
            .c
            .iter()
            .map(|ci| {
                let order = ci.len();
                let mut out: Vec<f64> = ci
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| v / (order - k) as f64)
                    .collect();
                out.push(0.0);
                out
            })
            .collect();
        for i in 1..c.len() {
            let dx = self.x[i] - self.x[i - 1];
            let end = c[i - 1].iter().fold(0.0, |acc, &v| acc * dx + v);
            *c[i].last_mut().expect("a constant term") = end;
        }
        Self {
            x: self.x.clone(),
            c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_antiderivative_differentiates_back_and_is_continuous() {
        let x = [0.0, 0.5, 1.5, 2.0];
        let y = [0.0, 0.4, 1.9, 2.1];
        let p = PiecewisePoly::pchip(&x, &y);
        let f = p.antiderivative();
        for &q in &[0.1, 0.5, 0.9, 1.5, 1.99] {
            assert!((f.eval(q, 1) - p.eval(q, 0)).abs() < 1e-14);
        }
        let left = f.c[0].iter().fold(0.0, |a, &v| a * 0.5 + v);
        assert!(
            (f.eval(0.5, 0) - left).abs() < 1e-15,
            "a jump at a breakpoint"
        );
    }

    #[test]
    fn the_pchip_passes_through_its_knots_and_a_line_is_a_line() {
        let x = [0.0, 1.0, 3.0];
        let y = [1.0, 2.0, 2.5];
        let p = PiecewisePoly::pchip(&x, &y);
        for (xi, yi) in x.iter().zip(&y) {
            assert!((p.eval(*xi, 0) - yi).abs() < 1e-15);
        }
        let l = PiecewisePoly::linear(&x, &y);
        assert_eq!(l.eval(2.0, 0), 2.25);
        assert_eq!(l.eval(2.0, 2), 0.0);
    }

    #[test]
    fn the_natural_spline_is_scipys() {
        // scipy 1.x: CubicSpline([0, 1, 1.5, 3, 4], [0, 2, 2.5, 7, 8], bc_type="natural")
        let x = [0.0, 1.0, 1.5, 3.0, 4.0];
        let y = [0.0, 2.0, 2.5, 7.0, 8.0];
        let p = PiecewisePoly::natural_cubic(&x, &y);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-14 * b.abs().max(1.0), "{a} {b}");
        near(p.eval(2.2, 0), 4.439_897_435_897_437);
        near(p.eval(2.2, 1), 3.508_076_923_076_922_4);
        near(p.antiderivative().eval(4.0, 0), 16.882_211_538_461_537);
        for (xi, yi) in x.iter().zip(&y) {
            near(p.eval(*xi, 0), *yi);
        }
    }

    #[test]
    fn the_natural_spline_has_two_continuous_derivatives_and_flat_ends() {
        let x = [0.0, 0.3, 1.1, 1.4, 2.0];
        let y = [1.0, -0.5, 0.7, 0.6, 2.0];
        let p = PiecewisePoly::natural_cubic(&x, &y);
        for i in 1..x.len() - 1 {
            let (h, c) = (x[i] - x[i - 1], &p.c[i - 1]);
            let from_left = [
                (3.0 * c[0] * h + 2.0 * c[1]) * h + c[2],
                6.0 * c[0] * h + 2.0 * c[1],
            ];
            for (nu, left) in from_left.into_iter().enumerate() {
                assert!((p.eval(x[i], nu + 1) - left).abs() < 1e-12, "knot {i}");
            }
        }
        assert_eq!(p.eval(0.0, 2), 0.0);
        assert!(p.eval(2.0, 2).abs() < 1e-12);
    }

    #[test]
    fn the_natural_spline_of_a_line_is_the_line_and_two_samples_are_a_segment() {
        let x = [0.0, 0.7, 1.0, 4.0];
        let y = x.map(|v| 3.0 * v - 1.0);
        let line = PiecewisePoly::natural_cubic(&x, &y);
        let pair = PiecewisePoly::natural_cubic(&[1.0, 3.0], &[2.0, 6.0]);
        for q in [0.0, 0.35, 0.9, 2.5, 4.0] {
            assert!((line.eval(q, 0) - (3.0 * q - 1.0)).abs() < 1e-14);
            assert!((pair.eval(q, 0) - 2.0 * q).abs() < 1e-14);
        }
    }
}
