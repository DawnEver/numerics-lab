//! Tensor-product B-spline jets over one to three directions, their rational quotients, and the control layout they
//! index. The first direction varies fastest.
//!
//! The univariate jets are [`BSplineBasis::eval_derivatives`]; a physical pullback of the result is
//! [`super::chart::pullback`].

use super::bspline::{BSplineBasis, BSplineError};

fn invalid(why: &str) -> BSplineError {
    BSplineError::Invalid(why.into())
}

/// The number of tensor basis functions on axes given as `(knot count, degree)`.
///
/// # Errors
/// [`BSplineError::Invalid`] for a knot vector too short for its degree, or a count past `isize::MAX`.
pub fn layout_count(axes: &[(usize, usize)]) -> Result<usize, BSplineError> {
    axes.iter().try_fold(1usize, |n, &(length, degree)| {
        let count = degree
            .checked_add(1)
            .and_then(|p| length.checked_sub(p))
            .ok_or_else(|| invalid("spline knot vector too short for the degree"))?;
        n.checked_mul(count)
            .filter(|&v| isize::try_from(v).is_ok())
            .ok_or_else(|| invalid("too many spline basis functions"))
    })
}

/// The tensor grid of Greville abscissae ([`BSplineBasis::greville_abscissae`]), one row of coordinates per control
/// point.
///
/// # Errors
/// [`BSplineError::Invalid`] when the grid's size overflows.
pub fn greville_grid(bases: &[&BSplineBasis]) -> Result<Vec<f64>, BSplineError> {
    let axes: Vec<Vec<f64>> = bases.iter().map(|b| b.greville_abscissae()).collect();
    let count = axes
        .iter()
        .try_fold(1usize, |n, axis| n.checked_mul(axis.len()))
        .ok_or_else(|| invalid("too many Greville points"))?;
    let size = count
        .checked_mul(axes.len())
        .ok_or_else(|| invalid("too many Greville coordinates"))?;
    let mut out = Vec::with_capacity(size);
    for i in 0..count {
        let mut ordinal = i;
        for axis in &axes {
            out.push(axis[ordinal % axis.len()]);
            ordinal /= axis.len();
        }
    }
    Ok(out)
}

/// The live tensor functions of each query: `support` entries per query, `columns` naming their global functions;
/// derivative axes follow the support axis.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorBasis {
    pub values: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
    pub columns: Vec<usize>,
    pub support: usize,
    pub basis_count: usize,
}

/// One to three directions, mixed degrees, and orders zero through two. Points are row-major `(query, direction)`.
/// An interior repeated knot takes its right trace, the final endpoint the last span.
///
/// # Errors
/// [`BSplineError::Invalid`] for another dimension or order, ragged points or an overflowing size;
/// [`BSplineError::OutOfDomain`] for a point outside its basis.
pub fn tensor_basis(
    bases: &[&BSplineBasis],
    points: &[f64],
    order: usize,
) -> Result<TensorBasis, BSplineError> {
    let dim = bases.len();
    if !(1..=3).contains(&dim) || !points.len().is_multiple_of(dim) || order > 2 {
        return Err(invalid(
            "invalid spline tensor dimension or derivative order",
        ));
    }
    let layout: Vec<_> = bases
        .iter()
        .map(|b| (b.knots().len(), b.degree()))
        .collect();
    let basis_count = layout_count(&layout)?;
    let overflow = || invalid("too many spline queries");
    let support = bases
        .iter()
        .try_fold(1usize, |n, b| n.checked_mul(b.degree() + 1))
        .ok_or_else(overflow)?;
    let len = (points.len() / dim)
        .checked_mul(support)
        .ok_or_else(overflow)?;
    let n_grad = len.checked_mul(dim).ok_or_else(overflow)?;
    let n_hess = n_grad.checked_mul(dim).ok_or_else(overflow)?;
    let mut out = TensorBasis {
        values: Vec::with_capacity(len),
        columns: Vec::with_capacity(len),
        gradients: (order >= 1).then(|| Vec::with_capacity(n_grad)),
        hessians: (order >= 2).then(|| Vec::with_capacity(n_hess)),
        support,
        basis_count,
    };
    for point in points.chunks_exact(dim) {
        let axes = bases
            .iter()
            .zip(point)
            .map(|(basis, &x)| basis.eval_derivatives(x, order))
            .collect::<Result<Vec<_>, _>>()?;
        for slot in 0..support {
            let (mut tail, mut column, mut stride) = (slot, 0usize, 1usize);
            let mut local = [0usize; 3];
            for (d, (basis, (first, _))) in bases.iter().zip(&axes).enumerate() {
                let width = basis.degree() + 1;
                local[d] = tail % width;
                tail /= width;
                column += (first + local[d]) * stride;
                stride *= basis.count();
            }
            // The derivative along axes `a` and `b`; `dim` names no axis.
            let product = |a: usize, b: usize| -> f64 {
                axes.iter()
                    .enumerate()
                    .map(|(d, (_, jet))| jet[usize::from(d == a) + usize::from(d == b)][local[d]])
                    .product()
            };
            out.columns.push(column);
            out.values.push(product(dim, dim));
            if let Some(g) = &mut out.gradients {
                g.extend((0..dim).map(|d| product(d, dim)));
            }
            if let Some(h) = &mut out.hessians {
                for d in 0..dim {
                    h.extend((0..dim).map(|e| product(d, e)));
                }
            }
        }
    }
    Ok(out)
}

/// A rational quotient jet in the layout of the polynomial jet it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct RationalBasis {
    pub values: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
}

/// One quotient jet of a weighted polynomial basis, on its local support only.
///
/// Local row layout is `(query, support[, dim[, dim]])`, in increasing derivative order.
/// If `W = sum_i w_i N_i`, use `W R_i = w_i N_i` at each derivative order. In particular,
/// the Hessian retains both cross-gradient terms and the curvature of `W` itself.
///
/// # Errors
/// Arrays that disagree with the declared sizes, or a weight sum that is not positive and finite.
pub fn rational_basis(
    queries: usize,
    support: usize,
    dim: usize,
    values: &[f64],
    weights: &[f64],
    gradients: Option<&[f64]>,
    hessians: Option<&[f64]>,
) -> Result<RationalBasis, String> {
    let n = queries.checked_mul(support);
    let n_grad = n.and_then(|n| n.checked_mul(dim));
    let n_hess = n_grad.and_then(|n| n.checked_mul(dim));
    if support == 0
        || n != Some(values.len())
        || n != Some(weights.len())
        || gradients.is_some_and(|g| !(1..=3).contains(&dim) || n_grad != Some(g.len()))
        || hessians.is_some_and(|h| gradients.is_none() || n_hess != Some(h.len()))
    {
        return Err("invalid rational spline basis jet dimensions".into());
    }
    let mut out = RationalBasis {
        values: vec![0.0; values.len()],
        gradients: gradients.map(|g| vec![0.0; g.len()]),
        hessians: hessians.map(|h| vec![0.0; h.len()]),
    };
    let mut denominator_grad = vec![0.0; if gradients.is_some() { dim } else { 0 }];
    let mut denominator_hess = vec![0.0; if hessians.is_some() { dim * dim } else { 0 }];
    for q in 0..queries {
        let row = q * support..(q + 1) * support;
        let denominator: f64 = row.clone().map(|i| values[i] * weights[i]).sum();
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(format!(
                "rational spline basis row {q} has invalid weight sum {denominator}"
            ));
        }
        denominator_grad.fill(0.0);
        denominator_hess.fill(0.0);
        for i in row.clone() {
            let w = weights[i];
            out.values[i] = values[i] * w / denominator;
            if let Some(g) = gradients {
                for (d, sum) in denominator_grad.iter_mut().enumerate() {
                    *sum += g[i * dim + d] * w;
                }
            }
            if let Some(h) = hessians {
                for (de, sum) in denominator_hess.iter_mut().enumerate() {
                    *sum += h[i * dim * dim + de] * w;
                }
            }
        }
        if let (Some(g), Some(d_r)) = (gradients, &mut out.gradients) {
            for i in row.clone() {
                for (d, &w_d) in denominator_grad.iter().enumerate() {
                    let k = i * dim + d;
                    d_r[k] = (g[k] * weights[i] - out.values[i] * w_d) / denominator;
                }
            }
            if let (Some(h), Some(dd_r)) = (hessians, &mut out.hessians) {
                for i in row {
                    for d in 0..dim {
                        for e in 0..dim {
                            let de = d * dim + e;
                            let k = i * dim * dim + de;
                            let correction = d_r[i * dim + d] * denominator_grad[e]
                                + d_r[i * dim + e] * denominator_grad[d]
                                + out.values[i] * denominator_hess[de];
                            dd_r[k] = (h[k] * weights[i] - correction) / denominator;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unequal_weight_rational_line_has_a_nonzero_hessian() {
        let u: f64 = 0.25;
        let w = 1.0 + u;
        let jet = rational_basis(
            1,
            2,
            1,
            &[1.0 - u, u],
            &[1.0, 2.0],
            Some(&[-1.0, 1.0]),
            Some(&[0.0, 0.0]),
        )
        .unwrap();
        assert_eq!(jet.values, [(1.0 - u) / w, 2.0 * u / w]);
        let first = jet.gradients.unwrap();
        let second = jet.hessians.unwrap();
        assert!((first[1] - 2.0 / w.powi(2)).abs() < 1e-15);
        assert!((second[1] + 4.0 / w.powi(3)).abs() < 1e-15);
        assert!((first[0] + first[1]).abs() < 1e-15);
        assert!((second[0] + second[1]).abs() < 1e-15);
        assert!(rational_basis(1, 2, 0, &[0.0, 0.0], &[1.0, 2.0], None, None).is_err());
    }

    #[test]
    fn a_crease_uses_right_trace_and_the_terminal_knot_uses_left_trace() {
        let basis = BSplineBasis::new(1, vec![0.0, 0.0, 0.25, 1.0, 1.0]).unwrap();
        let jet = tensor_basis(&[&basis], &[0.0, 0.25, 1.0], 2).unwrap();
        assert_eq!(jet.columns, [0, 1, 1, 2, 1, 2]);
        assert_eq!(jet.values, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            jet.gradients.unwrap(),
            [-4.0, 4.0, -4.0 / 3.0, 4.0 / 3.0, -4.0 / 3.0, 4.0 / 3.0]
        );
        assert_eq!(jet.hessians.unwrap(), [0.0; 6]);
        assert!(tensor_basis(&[&basis], &[1.1], 1).is_err());
    }
}
