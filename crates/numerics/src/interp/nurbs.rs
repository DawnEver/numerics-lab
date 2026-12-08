//! Rational (NURBS) bases and planar NURBS surface patches: rational basis derivatives by the quotient rule
//! (Piegl and Tiller eq. 4.8 on the A2.3 jets), the tensor-product patch's basis, parametric and physical gradients
//! and geometric Jacobian, and element-wise Gauss-Legendre quadrature over its non-empty knot spans.
//!
//! The quadrature reuses [`crate::quadrature::gauss_legendre`] on `[0, 1]`, mapped onto each span
//! `[u_i, u_(i+1)] x [v_j, v_(j+1)]`; the points per axis are the caller's option.
//!
//! [`chart`] pulls back any basis jets (1 to 3 axes, with Hessians) through a chart under selectable singularity
//! and orientation conventions.

pub mod chart;

use super::bspline::{KnotError, KnotVector};
use crate::quadrature::{gauss_legendre, Interval, QuadratureError};
use std::fmt;

/// Why a rational basis, a patch, or its quadrature was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NurbsError {
    /// The knot vector refused, or a parameter outside its domain.
    Knots(KnotError),
    /// `got` entries of `what` where the knot vectors need `expected`.
    Count {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// The weight at `index` is not positive and finite.
    NonPositiveWeight { index: usize },
    /// The geometric Jacobian at `(u, v)` has determinant `determinant` (zero or not finite).
    SingularJacobian { u: f64, v: f64, determinant: f64 },
    /// The Gauss-Legendre rule refused the order.
    Quadrature(QuadratureError),
}

impl fmt::Display for NurbsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Knots(e) => write!(f, "{e}"),
            Self::Count {
                what,
                expected,
                got,
            } => write!(f, "{got} {what}, the knot vectors need {expected}"),
            Self::NonPositiveWeight { index } => {
                write!(f, "weight {index} is not positive and finite")
            }
            Self::SingularJacobian { u, v, determinant } => write!(
                f,
                "the patch Jacobian at ({u}, {v}) is singular (determinant {determinant})"
            ),
            Self::Quadrature(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for NurbsError {}

impl From<KnotError> for NurbsError {
    fn from(e: KnotError) -> Self {
        Self::Knots(e)
    }
}

impl From<QuadratureError> for NurbsError {
    fn from(e: QuadratureError) -> Self {
        Self::Quadrature(e)
    }
}

fn check_weights(weights: &[f64], expected: usize) -> Result<(), NurbsError> {
    if weights.len() != expected {
        return Err(NurbsError::Count {
            what: "weights",
            expected,
            got: weights.len(),
        });
    }
    match weights.iter().position(|&w| !(w.is_finite() && w > 0.0)) {
        Some(index) => Err(NurbsError::NonPositiveWeight { index }),
        None => Ok(()),
    }
}

/// `C(n, k)` as a float.
fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| {
        acc * f64::from(u32::try_from(n - i).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(i + 1).unwrap_or(u32::MAX))
    })
}

/// The quotient rule on jets: from `d[k][j] = N^(k)_j` and weights `w_j` (of the `p + 1` live functions), the
/// rational `R^(k)_j = (A^(k)_j - sum_(i=1..k) C(k, i) W^(i) R^(k-i)_j) / W`, `A = N w`, `W = sum A`.
fn quotient(d: &[Vec<f64>], w: &[f64]) -> Vec<Vec<f64>> {
    let a: Vec<Vec<f64>> = d
        .iter()
        .map(|row| row.iter().zip(w).map(|(n, w)| n * w).collect())
        .collect();
    let big_w: Vec<f64> = a.iter().map(|row| row.iter().sum()).collect();
    let mut r: Vec<Vec<f64>> = Vec::with_capacity(d.len());
    for k in 0..d.len() {
        let row = (0..w.len())
            .map(|j| {
                let lower: f64 = (1..=k)
                    .map(|i| binomial(k, i) * big_w[i] * r[k - i][j])
                    .sum();
                (a[k][j] - lower) / big_w[0]
            })
            .collect();
        r.push(row);
    }
    r
}

/// The rational basis `R_j = N_j w_j / sum N w` on `knots` with one weight per basis function, and its derivatives
/// up to `order` at `u`: `r[k][j] = R^(k)_(i-p+j)(u)` with the span `i` (as [`KnotVector::basis_derivatives`]).
///
/// # Errors
/// [`NurbsError::Count`] or [`NurbsError::NonPositiveWeight`] for the weights; [`NurbsError::Knots`] for `u`
/// outside the domain.
pub fn rational_basis_derivatives(
    knots: &KnotVector,
    weights: &[f64],
    u: f64,
    order: usize,
) -> Result<(usize, Vec<Vec<f64>>), NurbsError> {
    check_weights(weights, knots.count())?;
    let (span, d) = knots.basis_derivatives(u, order)?;
    let p = knots.degree();
    Ok((span, quotient(&d, &weights[span - p..=span])))
}

/// A planar tensor-product NURBS surface `x(u, v) = sum_(a,b) R_(a,b)(u, v) P_(a,b)`. Control points and weights
/// are stored with the `u` index fastest: entry `a + b * nu` for `nu = u.count()`.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsSurface {
    u: KnotVector,
    v: KnotVector,
    points: Vec<[f64; 2]>,
    weights: Vec<f64>,
}

/// The patch at one parameter: the live basis functions with their global indices, values and gradients, the
/// mapped point and the geometric Jacobian `jacobian[i][j] = d x_i / d xi_j` (`xi = (u, v)`).
#[derive(Debug, Clone, PartialEq)]
pub struct PatchPoint {
    /// Global control indices `a + b * nu` of the `(p + 1)(q + 1)` live functions, `u` fastest.
    pub indices: Vec<usize>,
    /// `R_(a,b)(u, v)`.
    pub values: Vec<f64>,
    /// `(dR/du, dR/dv)`.
    pub parametric_gradient: Vec<[f64; 2]>,
    /// `(dR/dx, dR/dy) = J^-T (dR/du, dR/dv)`.
    pub physical_gradient: Vec<[f64; 2]>,
    /// `x(u, v)`.
    pub point: [f64; 2],
    /// `d x_i / d xi_j`.
    pub jacobian: [[f64; 2]; 2],
    /// `det J` (signed).
    pub determinant: f64,
}

/// One point of a patch quadrature: `sum f(point) weight` approximates the integral of `f` over the mapped patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchQuadraturePoint {
    /// `(u, v)`.
    pub parameter: [f64; 2],
    /// `x(u, v)`.
    pub point: [f64; 2],
    /// The Gauss weight times the span area times `|det J|`.
    pub weight: f64,
    /// The span pair `(i, j)` (knot indices) the point lies in.
    pub element: [usize; 2],
}

impl NurbsSurface {
    /// The surface on knot vectors `u`, `v` with control `points` and `weights`, `u` index fastest.
    ///
    /// # Errors
    /// [`NurbsError::Count`] unless both hold `u.count() * v.count()` entries; [`NurbsError::NonPositiveWeight`].
    pub fn new(
        u: KnotVector,
        v: KnotVector,
        points: Vec<[f64; 2]>,
        weights: Vec<f64>,
    ) -> Result<Self, NurbsError> {
        let expected = u.count() * v.count();
        if points.len() != expected {
            return Err(NurbsError::Count {
                what: "control points",
                expected,
                got: points.len(),
            });
        }
        check_weights(&weights, expected)?;
        Ok(Self {
            u,
            v,
            points,
            weights,
        })
    }

    /// The `u` knot vector.
    #[must_use]
    pub fn u_knots(&self) -> &KnotVector {
        &self.u
    }

    /// The `v` knot vector.
    #[must_use]
    pub fn v_knots(&self) -> &KnotVector {
        &self.v
    }

    /// The control points, `u` index fastest.
    #[must_use]
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }

    /// The weights, `u` index fastest.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The basis, gradients, point and Jacobian at `(u, v)`.
    ///
    /// # Errors
    /// [`NurbsError::Knots`] outside the domain; [`NurbsError::SingularJacobian`] where `det J` is zero or not
    /// finite (the physical gradient is undefined there).
    #[allow(clippy::many_single_char_names)] // the patch's (u, v, p, q, w)
    pub fn evaluate(&self, u: f64, v: f64) -> Result<PatchPoint, NurbsError> {
        let (su, nu) = self.u.basis_derivatives(u, 1)?;
        let (sv, nv) = self.v.basis_derivatives(v, 1)?;
        let (p, q, count_u) = (self.u.degree(), self.v.degree(), self.u.count());
        let mut indices = Vec::with_capacity((p + 1) * (q + 1));
        // weighted tensor terms A = N M w and their u, v derivatives
        let mut terms = Vec::with_capacity((p + 1) * (q + 1));
        for b in 0..=q {
            for a in 0..=p {
                let index = (su - p + a) + (sv - q + b) * count_u;
                let w = self.weights[index];
                indices.push(index);
                terms.push([
                    nu[0][a] * nv[0][b] * w,
                    nu[1][a] * nv[0][b] * w,
                    nu[0][a] * nv[1][b] * w,
                ]);
            }
        }
        let big_w = terms
            .iter()
            .fold([0.0; 3], |s, t| [s[0] + t[0], s[1] + t[1], s[2] + t[2]]);
        let values: Vec<f64> = terms.iter().map(|t| t[0] / big_w[0]).collect();
        let parametric_gradient: Vec<[f64; 2]> = terms
            .iter()
            .zip(&values)
            .map(|(t, r)| {
                [
                    (t[1] - r * big_w[1]) / big_w[0],
                    (t[2] - r * big_w[2]) / big_w[0],
                ]
            })
            .collect();
        let mut point = [0.0; 2];
        let mut jacobian = [[0.0; 2]; 2];
        for ((&index, r), g) in indices.iter().zip(&values).zip(&parametric_gradient) {
            let c = self.points[index];
            for i in 0..2 {
                point[i] += r * c[i];
                jacobian[i][0] += g[0] * c[i];
                jacobian[i][1] += g[1] * c[i];
            }
        }
        let determinant = jacobian[0][0] * jacobian[1][1] - jacobian[0][1] * jacobian[1][0];
        if determinant == 0.0 || !determinant.is_finite() {
            return Err(NurbsError::SingularJacobian { u, v, determinant });
        }
        // J^-T g: solve J^T y = g
        let physical_gradient = parametric_gradient
            .iter()
            .map(|g| {
                [
                    (jacobian[1][1] * g[0] - jacobian[1][0] * g[1]) / determinant,
                    (-jacobian[0][1] * g[0] + jacobian[0][0] * g[1]) / determinant,
                ]
            })
            .collect();
        Ok(PatchPoint {
            indices,
            values,
            parametric_gradient,
            physical_gradient,
            point,
            jacobian,
            determinant,
        })
    }

    /// Element-wise Gauss-Legendre quadrature over the mapped patch: `orders[0]` points along `u` and `orders[1]`
    /// along `v` on every non-empty knot span pair, `v` spans outermost.
    ///
    /// # Errors
    /// [`NurbsError::Quadrature`] for a zero order; [`NurbsError::SingularJacobian`] at a Gauss point.
    pub fn quadrature(&self, orders: [u32; 2]) -> Result<Vec<PatchQuadraturePoint>, NurbsError> {
        let gu = gauss_legendre(orders[0], Interval::Unit)?;
        let gv = gauss_legendre(orders[1], Interval::Unit)?;
        let (spans_u, spans_v) = (self.u.spans(), self.v.spans());
        let mut out = Vec::with_capacity(spans_u.len() * spans_v.len() * gu.len() * gv.len());
        for &(j, v0, v1) in &spans_v {
            for &(i, u0, u1) in &spans_u {
                for &(tv, wv) in &gv {
                    for &(tu, wu) in &gu {
                        let (u, v) = (u0 + (u1 - u0) * tu, v0 + (v1 - v0) * tv);
                        let at = self.evaluate(u, v)?;
                        out.push(PatchQuadraturePoint {
                            parameter: [u, v],
                            point: at.point,
                            weight: wu * wv * (u1 - u0) * (v1 - v0) * at.determinant.abs(),
                            element: [i, j],
                        });
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
