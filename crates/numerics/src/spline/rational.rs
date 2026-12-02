//! One quotient jet of a weighted polynomial basis, on its local support only.

pub struct RationalBasis {
    pub values: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
}

/// Local row layout is `(query, support[, dim[, dim]])`, in increasing derivative order.
/// If `W = Σ w_i N_i`, use `W R_i = w_i N_i` at each derivative order. In particular,
/// the Hessian retains both cross-gradient terms and the curvature of `W` itself.
pub fn evaluate(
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
        let jet = evaluate(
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
        assert!(evaluate(1, 2, 0, &[0.0, 0.0], &[1.0, 2.0], None, None).is_err());
    }
}
