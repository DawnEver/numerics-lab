//! The physical pullback of basis jets through one chart of 1 to 3 parametric axes: the geometry Jacobian, its
//! signed determinant, and a field's physical gradients and Hessians
//! `H_phys = J^-T (H_param - grad_phys . H_geometry) J^-1`.
//!
//! It works on jets of any basis (B-spline, NURBS, tensor or not) issued per query point; geometry and field may
//! have different support widths. [`super::NurbsSurface::evaluate`] is the planar, first-order case with
//! `PullbackOptions { singular_ratio: 0.0, orientation: Orientation::Any }`; [`PullbackOptions::default`] is the
//! rule-wide convention (relative singularity, consistent orientation).

use std::fmt;

/// Which sign pattern of the determinant across the queries is admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Every query on one sign (reversed charts admitted); a sign change is [`ChartError::Folds`].
    Consistent,
    /// Any sign at each query.
    Any,
}

/// The pullback's refusal conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PullbackOptions {
    /// A determinant with `|det| <= singular_ratio * max |det|` over the queries is singular (determinants carry
    /// units, so the scale is the rule's own); `0.0` refuses only an exact zero.
    pub singular_ratio: f64,
    /// See [`Orientation`].
    pub orientation: Orientation,
}

impl Default for PullbackOptions {
    fn default() -> Self {
        Self {
            singular_ratio: 1e-12,
            orientation: Orientation::Consistent,
        }
    }
}

/// The sizes of the jet arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChartShape {
    /// Query points.
    pub queries: usize,
    /// Live geometry basis functions per query.
    pub geometry_width: usize,
    /// Live field basis functions per query (unused without a field).
    pub field_width: usize,
    /// Parametric axes, 1 to 3.
    pub dim: usize,
}

/// Parametric jets laid out `(query, support, axis[, axis])`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jets<'a> {
    /// `d N / d xi_d`.
    pub gradients: &'a [f64],
    /// `d2 N / d xi_d d xi_e`, when the Hessian is wanted.
    pub hessians: Option<&'a [f64]>,
}

/// The pullback: `jacobian` laid out `(query, coordinate 0..3, axis)`, one determinant per query, and the field's
/// physical gradients and Hessians in the field jets' layout.
#[derive(Debug, Clone, PartialEq)]
pub struct ChartPullback {
    pub jacobian: Vec<f64>,
    pub determinants: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
}

/// Why a pullback was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChartError {
    /// The array lengths disagree with the [`ChartShape`], a column is out of range, `dim` is not 1 to 3, or a
    /// field Hessian is asked without the field gradient or the geometry Hessian.
    Layout,
    /// The determinant at `query` is not finite or `|determinant| <= ratio * scale`.
    Singular {
        query: usize,
        determinant: f64,
        scale: f64,
    },
    /// The determinant changes sign at `query` under [`Orientation::Consistent`].
    Folds { query: usize },
}

impl fmt::Display for ChartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout => write!(f, "the jet arrays disagree with the chart shape"),
            Self::Singular {
                query,
                determinant,
                scale,
            } => write!(
                f,
                "the chart is singular at query {query}: determinant {determinant} against largest {scale}"
            ),
            Self::Folds { query } => write!(
                f,
                "the chart folds: the determinant changes sign at query {query}"
            ),
        }
    }
}

impl std::error::Error for ChartError {}

/// Pivoted Gauss-Jordan on the square `dim x dim` block `jac` (row-major): its signed determinant and inverse.
/// A zero pivot gives `(0, 0)`; a non-finite entry gives `(NaN, 0)`.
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
        let pivot = (c..dim)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap_or(c);
        if pivot != c {
            a.swap(c, pivot);
            det = -det;
        }
        let value = a[c][c];
        if value == 0.0 {
            return (0.0, [[0.0; 3]; 3]);
        }
        det *= value;
        for x in &mut a[c][c + 1..2 * dim] {
            *x /= value;
        }
        a[c][c] = 1.0;
        let row = a[c];
        for (r, other) in a.iter_mut().enumerate().take(dim) {
            if r != c {
                let weight = other[c];
                for k in c + 1..2 * dim {
                    other[k] -= weight * row[k];
                }
                other[c] = 0.0;
            }
        }
    }
    let mut inverse = [[0.0; 3]; 3];
    for r in 0..dim {
        inverse[r][..dim].copy_from_slice(&a[r][dim..2 * dim]);
    }
    (det, inverse)
}

fn layout_ok(
    shape: ChartShape,
    coordinates: usize,
    columns: &[usize],
    geometry: Jets<'_>,
    field: Option<Jets<'_>>,
) -> bool {
    let ChartShape {
        queries,
        geometry_width,
        field_width,
        dim,
    } = shape;
    let geo_first = queries * geometry_width * dim;
    let field_first = queries * field_width * dim;
    queries > 0
        && geometry_width > 0
        && (1..=3).contains(&dim)
        && columns.len() == queries * geometry_width
        && columns.iter().all(|&i| i < coordinates)
        && geometry.gradients.len() == geo_first
        && geometry.hessians.is_none_or(|h| h.len() == geo_first * dim)
        && field.is_none_or(|f| {
            field_width > 0
                && f.gradients.len() == field_first
                && f.hessians
                    .is_none_or(|h| geometry.hessians.is_some() && h.len() == field_first * dim)
        })
}

/// The pullback of `geometry` jets over the control `coordinates` (three components each, `columns` naming the
/// control point of each geometry support entry), and of the optional `field` jets, under `options`.
///
/// # Errors
/// [`ChartError::Layout`], [`ChartError::Singular`], [`ChartError::Folds`].
#[allow(clippy::many_single_char_names, clippy::too_many_lines)] // the tensor indices a..e; one pass per query
pub fn pullback(
    shape: ChartShape,
    coordinates: &[[f64; 3]],
    columns: &[usize],
    geometry: Jets<'_>,
    field: Option<Jets<'_>>,
    options: PullbackOptions,
) -> Result<ChartPullback, ChartError> {
    if !layout_ok(shape, coordinates.len(), columns, geometry, field) {
        return Err(ChartError::Layout);
    }
    let ChartShape {
        queries,
        geometry_width,
        field_width,
        dim,
    } = shape;
    let mut out = ChartPullback {
        jacobian: vec![0.0; queries * 3 * dim],
        determinants: Vec::with_capacity(queries),
        gradients: field.map(|f| vec![0.0; f.gradients.len()]),
        hessians: field.and_then(|f| f.hessians).map(|h| vec![0.0; h.len()]),
    };
    let mut inverses = Vec::with_capacity(queries);
    for (q, jac) in out.jacobian.chunks_exact_mut(3 * dim).enumerate() {
        for i in q * geometry_width..(q + 1) * geometry_width {
            let x = coordinates[columns[i]];
            for c in 0..3 {
                for d in 0..dim {
                    jac[c * dim + d] += geometry.gradients[i * dim + d] * x[c];
                }
            }
        }
        let (det, inverse) = invert(jac, dim);
        out.determinants.push(det);
        inverses.push(inverse);
    }
    let scale = out.determinants.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for (query, &determinant) in out.determinants.iter().enumerate() {
        if !determinant.is_finite()
            || determinant == 0.0
            || determinant.abs() <= options.singular_ratio * scale
        {
            return Err(ChartError::Singular {
                query,
                determinant,
                scale,
            });
        }
    }
    if options.orientation == Orientation::Consistent {
        let sign = out.determinants[0].is_sign_positive();
        if let Some(query) = out
            .determinants
            .iter()
            .position(|d| d.is_sign_positive() != sign)
        {
            return Err(ChartError::Folds { query });
        }
    }
    let (Some(field), Some(d_phys)) = (field, &mut out.gradients) else {
        return Ok(out);
    };
    for (q, inverse) in inverses.iter().enumerate() {
        let mut curvature = [[[0.0; 3]; 3]; 3];
        if let (Some(h), Some(_)) = (geometry.hessians, field.hessians) {
            for i in q * geometry_width..(q + 1) * geometry_width {
                let x = coordinates[columns[i]];
                for (c, plane) in curvature.iter_mut().enumerate().take(dim) {
                    for d in 0..dim {
                        for e in 0..dim {
                            plane[d][e] += h[(i * dim + d) * dim + e] * x[c];
                        }
                    }
                }
            }
        }
        for i in q * field_width..(q + 1) * field_width {
            for c in 0..dim {
                d_phys[i * dim + c] = (0..dim)
                    .map(|d| field.gradients[i * dim + d] * inverse[d][c])
                    .sum();
            }
            if let (Some(h_param), Some(h_phys)) = (field.hessians, &mut out.hessians) {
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
    Ok(out)
}

#[cfg(test)]
mod tests {
    //! The chart pullback against analytic references: the pivoted signed volume and inverse, a reversed chart, a
    //! fold and a relatively singular row (each refused or admitted by its option), the constant determinant of a
    //! bilinear rectangle, and the chain-rule gradient and Hessian of a field through a curved 1-D chart.

    #![allow(clippy::many_single_char_names)] // the references' own names

    use super::{invert, pullback, ChartError, ChartShape, Jets, Orientation, PullbackOptions};
    use crate::interp::{BSplineBasis, KnotKind};

    #[test]
    fn the_pivot_keeps_the_signed_volume_and_the_inverse() {
        let (det, inverse) = invert(&[0.0, 2.0, 3.0, 4.0, 0.0, 0.0], 2);
        assert_eq!(det, -6.0);
        assert_eq!(inverse[0], [-2.0 / 3.0, 1.0 / 3.0, 0.0]);
        assert_eq!(inverse[1], [0.5, 0.0, 0.0]);
    }

    const COORDS: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]];

    fn line(
        gradients: &[f64],
        options: PullbackOptions,
    ) -> Result<super::ChartPullback, ChartError> {
        pullback(
            ChartShape {
                queries: 2,
                geometry_width: 2,
                field_width: 0,
                dim: 1,
            },
            &COORDS,
            &[0, 1, 0, 1],
            Jets {
                gradients,
                hessians: None,
            },
            None,
            options,
        )
    }

    #[test]
    fn a_consistent_chart_admits_reversed_geometry_but_refuses_a_fold_or_a_relatively_singular_row()
    {
        let strict = PullbackOptions::default();
        let reversed = line(&[1.0, -1.0, 1.0, -1.0], strict).unwrap();
        assert_eq!(reversed.determinants, [-1.0, -1.0]);
        assert_eq!(reversed.jacobian, [-1.0, -2.0, 0.0, -1.0, -2.0, 0.0]);
        assert_eq!(
            line(&[-1.0, 1.0, 1.0, -1.0], strict),
            Err(ChartError::Folds { query: 1 })
        );
        assert!(matches!(
            line(&[-1.0, 1.0, -1e-13, 1e-13], strict),
            Err(ChartError::Singular { query: 1, .. })
        ));
        // the options: any orientation admits the fold, a zero ratio admits the small row (only exact zero refuses)
        let any = PullbackOptions {
            orientation: Orientation::Any,
            ..strict
        };
        assert_eq!(
            line(&[-1.0, 1.0, 1.0, -1.0], any).unwrap().determinants,
            [1.0, -1.0]
        );
        let exact = PullbackOptions {
            singular_ratio: 0.0,
            orientation: Orientation::Any,
        };
        assert!(line(&[-1.0, 1.0, -1e-13, 1e-13], exact).is_ok());
        assert!(matches!(
            line(&[0.0, 0.0, 1.0, -1.0], exact),
            Err(ChartError::Singular { query: 0, .. })
        ));
        assert_eq!(line(&[1.0], strict).map(|_| ()), Err(ChartError::Layout));
        assert_ne!(ChartError::Folds { query: 1 }.to_string(), "");
    }

    #[test]
    fn a_bilinear_chart_onto_a_rectangle_has_the_constant_area_determinant() {
        let k = BSplineBasis::new(1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
        let coords = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [2.0, 3.0, 0.0],
        ];
        let (mut columns, mut gradients) = (Vec::new(), Vec::new());
        for (u, v) in [(0.25, 0.5), (0.9, 0.1)] {
            let (_, nu) = k.eval_derivatives(u, 1).unwrap();
            let (_, nv) = k.eval_derivatives(v, 1).unwrap();
            for b in 0..2 {
                for a in 0..2 {
                    columns.push(a + 2 * b);
                    gradients.extend([nu[1][a] * nv[0][b], nu[0][a] * nv[1][b]]);
                }
            }
        }
        let m = pullback(
            ChartShape {
                queries: 2,
                geometry_width: 4,
                field_width: 0,
                dim: 2,
            },
            &coords,
            &columns,
            Jets {
                gradients: &gradients,
                hessians: None,
            },
            None,
            PullbackOptions::default(),
        )
        .unwrap();
        assert_eq!(m.determinants, [6.0, 6.0]);
    }

    #[test]
    fn a_curved_chart_pulls_back_a_field_gradient_and_hessian_by_the_chain_rule() {
        // x(xi) = sum N_i(xi) x_i on uneven control positions, f(xi) = sum N_i(xi) c_i; the reference is the chain
        // rule on the same jets:
        // df/dx = f'/x', d2f/dx2 = (f'' - df/dx x'') / x'^2.
        let k = BSplineBasis::of_kind(KnotKind::OpenUniform, 2, 5, 0.0, 1.0).unwrap();
        let x = [0.0, 0.2, 0.7, 1.1, 2.0];
        let c = [1.0, -0.5, 0.3, 2.0, 0.4];
        let coords: Vec<[f64; 3]> = x.iter().map(|&x| [x, 0.0, 0.0]).collect();
        let params = [0.05, 0.4, 0.77];
        let (mut columns, mut grad, mut hess) = (Vec::new(), Vec::new(), Vec::new());
        for &u in &params {
            let (first, d) = k.eval_derivatives(u, 2).unwrap();
            for j in 0..3 {
                columns.push(first + j);
                grad.push(d[1][j]);
                hess.push(d[2][j]);
            }
        }
        let field = Jets {
            gradients: &grad,
            hessians: Some(&hess),
        };
        let m = pullback(
            ChartShape {
                queries: 3,
                geometry_width: 3,
                field_width: 3,
                dim: 1,
            },
            &coords,
            &columns,
            Jets {
                gradients: &grad,
                hessians: Some(&hess),
            },
            Some(field),
            PullbackOptions::default(),
        )
        .unwrap();
        let (g, h) = (m.gradients.unwrap(), m.hessians.unwrap());
        let mut worst = 0.0_f64;
        for q in 0..3 {
            let s = |v: &[f64], w: &[f64]| {
                (0..3)
                    .map(|j| v[3 * q + j] * w[columns[3 * q + j]])
                    .sum::<f64>()
            };
            let (x1, x2, f1, f2) = (s(&grad, &x), s(&hess, &x), s(&grad, &c), s(&hess, &c));
            let df = f1 / x1;
            let d2f = (f2 - df * x2) / (x1 * x1);
            worst = worst
                .max((s(&g, &c) - df).abs())
                .max((s(&h, &c) - d2f).abs());
            // the geometry itself pulls back to d x/dx = 1, d2x/dx2 = 0
            worst = worst.max((s(&g, &x) - 1.0).abs()).max(s(&h, &x).abs());
        }
        eprintln!("chart pullback: worst defect {worst:e}");
        assert!(worst < 1e-13, "worst {worst:e}");
    }
}
