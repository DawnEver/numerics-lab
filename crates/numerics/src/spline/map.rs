//! Physical pullback of issued spline jets on one planar or volumetric chart.

// Determinants carry units. Compare to the largest determinant on this same rule.
const SINGULAR_JACOBIAN_RATIO: f64 = 1e-12;

pub struct Mapping {
    pub jacobian: Vec<f64>,
    pub determinants: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
}

/// Pivoted elimination on a chart block (at most three coordinates), reading the
/// same square part that defines the oriented volume. Retain the full 3D Jacobian
/// separately, even when a line or planar field uses fewer chart coordinates.
fn invert(jac: &[f64], dim: usize) -> (f64, [[f64; 3]; 3]) {
    let mut a = [[0.0; 6]; 3];
    for r in 0..dim {
        a[r][..dim].copy_from_slice(&jac[r * dim..(r + 1) * dim]);
        a[r][dim + r] = 1.0;
    }
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return (f64::NAN, [[0.0; 3]; 3]);
    }
    let mut det = 1.0;
    for c in 0..dim {
        let mut pivot = c;
        for r in c + 1..dim {
            if a[r][c].abs() > a[pivot][c].abs() {
                pivot = r;
            }
        }
        if pivot != c {
            a.swap(c, pivot);
            det = -det;
        }
        let value = a[c][c];
        if value == 0.0 {
            return (0.0, [[0.0; 3]; 3]);
        }
        det *= value;
        for k in c + 1..2 * dim {
            a[c][k] /= value;
        }
        a[c][c] = 1.0;
        for r in 0..dim {
            if r != c {
                let weight = a[r][c];
                for k in c + 1..2 * dim {
                    a[r][k] -= weight * a[c][k];
                }
                a[r][c] = 0.0;
            }
        }
    }
    let mut inverse = [[0.0; 3]; 3];
    for r in 0..dim {
        inverse[r][..dim].copy_from_slice(&a[r][dim..2 * dim]);
    }
    (det, inverse)
}

/// Read geometry and field on their independently issued support widths. Array
/// layouts are `(query, support, parametric_axis[, parametric_axis])`; geometry
/// control positions always have three coordinate components.
pub fn map(
    [queries, geo_width, field_width, dim]: [usize; 4],
    coordinates: &[[f64; 3]],
    columns: &[isize],
    geo_grad: &[f64],
    geo_hess: Option<&[f64]>,
    field_grad: Option<&[f64]>,
    field_hess: Option<&[f64]>,
) -> Result<Mapping, String> {
    let geo_n = queries.checked_mul(geo_width);
    let field_n = queries.checked_mul(field_width);
    let geo_first = geo_n.and_then(|n| n.checked_mul(dim));
    let field_first = field_n.and_then(|n| n.checked_mul(dim));
    if queries == 0
        || geo_width == 0
        || !(1..=3).contains(&dim)
        || geo_n != Some(columns.len())
        || geo_first != Some(geo_grad.len())
        || geo_hess.is_some_and(|h| geo_first.and_then(|n| n.checked_mul(dim)) != Some(h.len()))
        || field_grad.is_some_and(|g| field_width == 0 || field_first != Some(g.len()))
        || field_hess.is_some_and(|h| {
            field_grad.is_none()
                || geo_hess.is_none()
                || field_first.and_then(|n| n.checked_mul(dim)) != Some(h.len())
        })
        || columns
            .iter()
            .any(|&i| i < 0 || i as usize >= coordinates.len())
    {
        return Err("invalid geometry or field spline jet support".into());
    }
    let mut out = Mapping {
        jacobian: vec![0.0; queries * 3 * dim],
        determinants: Vec::with_capacity(queries),
        gradients: field_grad.map(|x| vec![0.0; x.len()]),
        hessians: field_hess.map(|x| vec![0.0; x.len()]),
    };
    let mut inverses = Vec::with_capacity(queries);
    for (q, jac) in out.jacobian.chunks_exact_mut(3 * dim).enumerate() {
        for i in q * geo_width..(q + 1) * geo_width {
            for c in 0..3 {
                for d in 0..dim {
                    jac[c * dim + d] += geo_grad[i * dim + d] * coordinates[columns[i] as usize][c];
                }
            }
        }
        let (det, inverse) = invert(jac, dim);
        out.determinants.push(det);
        inverses.push(inverse);
    }
    let scale = out.determinants.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for (q, &det) in out.determinants.iter().enumerate() {
        if !det.is_finite() || det.abs() <= SINGULAR_JACOBIAN_RATIO * scale {
            return Err(format!("the geometry map is singular (or non-finite) at requested point {q}: Jacobian determinant {det} against largest magnitude {scale} on this rule"));
        }
    }
    let orientation = out.determinants[0].is_sign_positive();
    if let Some(q) = out
        .determinants
        .iter()
        .position(|d| d.is_sign_positive() != orientation)
    {
        return Err(format!("the geometry map FOLDS: the Jacobian determinant changes sign across the patch at requested point {q}"));
    }
    if let (Some(d_param), Some(d_phys)) = (field_grad, &mut out.gradients) {
        for (q, inverse) in inverses.iter().enumerate() {
            let mut curvature = [[[0.0; 3]; 3]; 3];
            if let (Some(h), Some(_)) = (geo_hess, field_hess) {
                for i in q * geo_width..(q + 1) * geo_width {
                    for c in 0..dim {
                        for d in 0..dim {
                            for e in 0..dim {
                                curvature[c][d][e] += h[(i * dim + d) * dim + e]
                                    * coordinates[columns[i] as usize][c];
                            }
                        }
                    }
                }
            }
            for i in q * field_width..(q + 1) * field_width {
                for c in 0..dim {
                    d_phys[i * dim + c] =
                        (0..dim).map(|d| d_param[i * dim + d] * inverse[d][c]).sum();
                }
                if let (Some(h_param), Some(h_phys)) = (field_hess, &mut out.hessians) {
                    // H_phys = J^-T (H_param - grad_phys · H_geometry) J^-1.
                    let mut corrected = [[0.0; 3]; 3];
                    for d in 0..dim {
                        for e in 0..dim {
                            corrected[d][e] = h_param[(i * dim + d) * dim + e]
                                - (0..dim)
                                    .map(|c| d_phys[i * dim + c] * curvature[c][d][e])
                                    .sum::<f64>();
                        }
                    }
                    let mut right = [[0.0; 3]; 3];
                    for d in 0..dim {
                        for b in 0..dim {
                            right[d][b] = (0..dim).map(|e| corrected[d][e] * inverse[e][b]).sum();
                        }
                    }
                    for a in 0..dim {
                        for b in 0..dim {
                            h_phys[(i * dim + a) * dim + b] =
                                (0..dim).map(|d| inverse[d][a] * right[d][b]).sum();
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
    fn pivot_keeps_signed_volume_and_inverse() {
        let (det, inverse) = invert(&[0.0, 2.0, 3.0, 4.0, 0.0, 0.0], 2);
        assert_eq!(det, -6.0);
        assert_eq!(inverse[0], [-2.0 / 3.0, 1.0 / 3.0, 0.0]);
        assert_eq!(inverse[1], [0.5, 0.0, 0.0]);
    }

    #[test]
    fn an_oriented_rule_accepts_reversed_geometry_but_refuses_a_fold_or_singular_relative_row() {
        let coords = [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]];
        let call = |gradient: &[f64]| {
            map(
                [2, 2, 0, 1],
                &coords,
                &[0, 1, 0, 1],
                gradient,
                None,
                None,
                None,
            )
        };
        let reversed = call(&[1.0, -1.0, 1.0, -1.0]).unwrap();
        assert_eq!(reversed.determinants, [-1.0, -1.0]);
        assert_eq!(reversed.jacobian, [-1.0, -2.0, 0.0, -1.0, -2.0, 0.0]);
        assert!(call(&[-1.0, 1.0, 1.0, -1.0])
            .err()
            .unwrap()
            .contains("FOLDS"));
        assert!(call(&[-1.0, 1.0, -1e-13, 1e-13])
            .err()
            .unwrap()
            .contains("singular"));
    }
}
