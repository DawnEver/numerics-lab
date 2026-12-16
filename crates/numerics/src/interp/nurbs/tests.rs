//! The rational basis and the NURBS patch against analytic references: the exact quarter circle, the quarter
//! annulus area, central differences of the rational derivatives, and the patch refusals.

#![allow(clippy::many_single_char_names)] // the references' own names (k, h, u, w)

use super::{NurbsError, NurbsSurface};
use crate::interp::{BSplineBasis, BSplineError, KnotKind};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

fn arc_knots() -> BSplineBasis {
    BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap()
}

const ARC: [[f64; 2]; 3] = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
const ARC_W: [f64; 3] = [1.0, FRAC_1_SQRT_2, 1.0];

#[test]
fn the_degree_two_quarter_circle_has_unit_radius_at_every_parameter() {
    let k = arc_knots();
    let mut worst = 0.0_f64;
    for i in 0..=200 {
        let u = f64::from(i) / 200.0;
        let (first, r) = k.eval_rational_derivatives(u, &ARC_W, 1).unwrap();
        let point = |row: &[f64]| {
            (0..3).fold([0.0, 0.0], |acc, j| {
                let c = ARC[first + j];
                [acc[0] + row[j] * c[0], acc[1] + row[j] * c[1]]
            })
        };
        let (x, t) = (point(&r[0]), point(&r[1]));
        worst = worst.max((x[0].hypot(x[1]) - 1.0).abs());
        // the tangent is orthogonal to the radius
        worst = worst.max((x[0] * t[0] + x[1] * t[1]).abs());
    }
    eprintln!("quarter circle: worst radius / tangent defect {worst:e}");
    assert!(worst < 1e-15, "worst {worst:e}");
}

#[test]
fn the_rational_derivatives_match_central_differences_and_sum_to_zero() {
    let k = BSplineBasis::of_kind(KnotKind::OpenUniform, 3, 6, 0.0, 1.0).unwrap();
    let w = [1.0, 0.5, 2.0, 0.7, 1.3, 1.0];
    let h = 1e-6;
    let mut worst = 0.0_f64;
    for i in 1..40 {
        let u = f64::from(i) / 40.0 + 0.003;
        let (s, r) = k.eval_rational_derivatives(u, &w, 3).unwrap();
        let (sp, rp) = k.eval_rational_derivatives(u + h, &w, 3).unwrap();
        let (sm, rm) = k.eval_rational_derivatives(u - h, &w, 3).unwrap();
        assert!(s == sp && s == sm);
        worst = worst.max((r[0].iter().sum::<f64>() - 1.0).abs());
        for order in 1..=3 {
            worst = worst.max(r[order].iter().sum::<f64>().abs() / 1e3);
            for j in 0..4 {
                let fd = (rp[order - 1][j] - rm[order - 1][j]) / (2.0 * h);
                worst = worst.max((fd - r[order][j]).abs() / (1.0 + r[order][j].abs()) / 1e3);
            }
        }
    }
    eprintln!("rational derivatives: worst scaled defect {worst:e}");
    assert!(worst < 1e-9, "worst {worst:e}");
}

#[test]
fn floating_uniform_knot_kind_builds_valid_partition_of_unity() {
    let k = BSplineBasis::of_kind(KnotKind::Uniform, 3, 6, 0.0, 3.0).unwrap();
    assert!(!k.is_clamped(false));
    assert!(!k.is_clamped(true));
    assert_eq!(k.domain(), [0.0, 3.0]);
    for i in 0..=30 {
        let u = f64::from(i) / 10.0;
        let (_, vals) = k.eval(u).unwrap();
        assert!((vals.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    }
}

/// The quarter annulus `r <= |x| <= R`, first quadrant: the degree-2 arc in `u`, linear in `v`.
fn annulus(r: f64, big: f64) -> NurbsSurface {
    let v = BSplineBasis::new(1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let points = [r, big]
        .iter()
        .flat_map(|&rho| ARC.iter().map(move |c| [rho * c[0], rho * c[1]]))
        .collect();
    let weights = [ARC_W, ARC_W].concat();
    NurbsSurface::new(arc_knots(), v, points, weights).unwrap()
}

#[test]
fn the_quarter_annulus_area_by_patch_quadrature_is_exact() {
    let (r, big) = (0.4, 1.7);
    let s = annulus(r, big);
    let exact = PI * (big * big - r * r) / 4.0;
    let area: f64 = s
        .quadrature([12, 2])
        .unwrap()
        .iter()
        .map(|q| q.weight)
        .sum();
    let error = (area - exact).abs();
    eprintln!("quarter annulus area: |error| {error:e}");
    assert!(error < 1e-13, "area {area} vs {exact}");
    let zero = s.quadrature([0, 2]);
    assert!(matches!(zero, Err(NurbsError::Quadrature(_))));
}

#[test]
fn the_patch_jacobian_and_physical_gradient_match_the_polar_map() {
    let (r, big) = (0.4, 1.7);
    let s = annulus(r, big);
    let mut worst = 0.0_f64;
    for (u, v) in [(0.1, 0.2), (0.5, 0.5), (0.93, 0.71), (1.0, 1.0)] {
        let at = s.evaluate(u, v).unwrap();
        let rho = r + (big - r) * v;
        worst = worst.max((at.point[0].hypot(at.point[1]) - rho).abs());
        // partition of unity of the values, zero sum of the gradients
        worst = worst.max((at.values.iter().sum::<f64>() - 1.0).abs());
        for axis in 0..2 {
            worst = worst.max(
                at.parametric_gradient
                    .iter()
                    .map(|g| g[axis])
                    .sum::<f64>()
                    .abs(),
            );
            worst = worst.max(
                at.physical_gradient
                    .iter()
                    .map(|g| g[axis])
                    .sum::<f64>()
                    .abs(),
            );
        }
        // x = sum R_a P_a has physical gradient the identity: sum P_a (grad R_a)^T = I
        for (i, row) in [[1.0, 0.0], [0.0, 1.0]].iter().enumerate() {
            for (j, want) in row.iter().enumerate() {
                let g: f64 = at
                    .indices
                    .iter()
                    .zip(&at.physical_gradient)
                    .map(|(&a, grad)| s.points()[a][i] * grad[j])
                    .sum();
                worst = worst.max((g - want).abs());
            }
        }
        // dx/dv is radial with length R - r
        let dv = [at.jacobian[0][1], at.jacobian[1][1]];
        worst = worst.max((dv[0].hypot(dv[1]) - (big - r)).abs());
        worst = worst.max((dv[0] * at.point[1] - dv[1] * at.point[0]).abs());
    }
    eprintln!("annulus map: worst defect {worst:e}");
    assert!(worst < 1e-14, "worst {worst:e}");
}

#[test]
fn a_malformed_patch_is_refused_by_name() {
    let v = BSplineBasis::new(1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let points = vec![[0.0, 0.0]; 6];
    assert_eq!(
        NurbsSurface::new(arc_knots(), v.clone(), points[..5].to_vec(), vec![1.0; 5]),
        Err(NurbsError::Count {
            what: "control points",
            expected: 6,
            got: 5
        })
    );
    assert_eq!(
        NurbsSurface::new(arc_knots(), v.clone(), points.clone(), vec![1.0; 4]),
        Err(NurbsError::Count {
            what: "weights",
            expected: 6,
            got: 4
        })
    );
    assert_eq!(
        NurbsSurface::new(arc_knots(), v, points, vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
        Err(NurbsError::NonPositiveWeight { index: 2 })
    );
    assert!(matches!(
        arc_knots().eval_rational_derivatives(0.5, &ARC_W[..2], 1),
        Err(BSplineError::Invalid(_))
    ));
    assert!(matches!(
        arc_knots().eval_rational_derivatives(2.0, &ARC_W, 1),
        Err(BSplineError::OutOfDomain(_))
    ));
    // a degenerate (collapsed) patch has a singular Jacobian
    let collapsed = annulus(0.0, 1.0);
    assert!(matches!(
        collapsed.evaluate(0.3, 0.0),
        Err(NurbsError::SingularJacobian { .. })
    ));
    assert_ne!(NurbsError::NonPositiveWeight { index: 2 }.to_string(), "");
}
