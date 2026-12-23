//! Batched tensor-product spline jets, their rational quotient and their chart pullback against analytic references.
#![allow(clippy::cast_precision_loss)] // small hand-sized grids

use numerics::interp::chart::{pullback, ChartShape, Jets, PullbackOptions};
use numerics::interp::{
    field_knots, greville_grid, layout_count, rational_basis, tensor_basis, BSplineBasis,
};

const KNOTS: [f64; 11] = [0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
fn cubic() -> BSplineBasis {
    BSplineBasis::new(3, KNOTS.to_vec()).unwrap()
}
const POINTS: [f64; 7] = [0.0, 0.1, 0.3, 0.42, 0.5, 0.77, 1.0];

#[test]
fn a_cubic_basis_is_a_partition_of_unity_with_vanishing_derivative_sums() {
    let jet = tensor_basis(&[&cubic()], &POINTS, 2).unwrap();
    let (g, h) = (jet.gradients.unwrap(), jet.hessians.unwrap());
    for q in 0..POINTS.len() {
        let row = q * jet.support..(q + 1) * jet.support;
        assert!((jet.values[row.clone()].iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!(g[row.clone()].iter().sum::<f64>().abs() < 1e-11);
        assert!(h[row].iter().sum::<f64>().abs() < 1e-9);
    }
}

#[test]
fn greville_abscissae_reproduce_the_linear_polynomial() {
    let greville = greville_grid(&[&cubic()]).unwrap();
    let jet = tensor_basis(&[&cubic()], &POINTS, 1).unwrap();
    let g = jet.gradients.unwrap();
    for (q, &x) in POINTS.iter().enumerate() {
        let row = q * jet.support..(q + 1) * jet.support;
        let value: f64 = row
            .clone()
            .map(|i| jet.values[i] * greville[jet.columns[i]])
            .sum();
        let slope: f64 = row.map(|i| g[i] * greville[jet.columns[i]]).sum();
        assert!((value - x).abs() < 1e-14 && (slope - 1.0).abs() < 1e-12);
    }
}

fn dense_row(basis: &BSplineBasis, x: f64, order: usize) -> Vec<f64> {
    let jet = tensor_basis(&[basis], &[x], order).unwrap();
    let source = match order {
        0 => jet.values,
        1 => jet.gradients.unwrap(),
        _ => jet.hessians.unwrap(),
    };
    let mut row = vec![0.0; jet.basis_count];
    for (i, &c) in jet.columns.iter().enumerate() {
        row[c] += source[i];
    }
    row
}

#[test]
fn basis_derivatives_match_central_differences() {
    let eps = 1e-6;
    for &x in &[0.12, 0.37, 0.61, 0.9] {
        for order in 1..=2 {
            let exact = dense_row(&cubic(), x, order);
            let (lo, hi) = (
                dense_row(&cubic(), x - eps, order - 1),
                dense_row(&cubic(), x + eps, order - 1),
            );
            for i in 0..exact.len() {
                assert!(
                    (exact[i] - (hi[i] - lo[i]) / (2.0 * eps)).abs()
                        < 1e-5 * (1.0 + exact[i].abs())
                );
            }
        }
    }
}

#[test]
fn a_bicubic_by_quadratic_tensor_basis_is_a_partition_of_unity() {
    let other = BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]).unwrap();
    let points = [0.2, 0.7, 0.5, 0.5, 1.0, 0.0];
    let jet = tensor_basis(&[&cubic(), &other], &points, 1).unwrap();
    assert_eq!(jet.support, 12);
    for row in jet.values.chunks(jet.support) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    }
}

#[test]
fn knot_insertion_leaves_the_curve_unchanged() {
    let poles: Vec<f64> = (0..7).flat_map(|i| [i as f64, (i as f64).sin()]).collect();
    let (knots, insertion) = cubic().insert_knot(0.66).unwrap();
    let refined = insertion.apply_rows(&poles, 2).unwrap();
    assert!(insertion.apply_rows(&poles, 3).is_err());
    let curve = |knots: &BSplineBasis, poles: &[f64], x: f64| {
        let row = dense_row(knots, x, 0);
        (0..2)
            .map(|d| {
                row.iter()
                    .enumerate()
                    .map(|(i, n)| n * poles[2 * i + d])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    for &x in &POINTS[..6] {
        let (a, b) = (curve(&cubic(), &poles, x), curve(&knots, &refined, x));
        assert!((a[0] - b[0]).abs() < 1e-14 && (a[1] - b[1]).abs() < 1e-14);
    }
}

#[test]
fn a_quadratic_nurbs_reproduces_the_exact_circle_quarter() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let basis = BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let poles = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let us: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
    let jet = tensor_basis(&[&basis], &us, 2).unwrap();
    let weights: Vec<f64> = jet.columns.iter().map(|&c| [1.0, w, 1.0][c]).collect();
    let r = rational_basis(
        us.len(),
        3,
        1,
        &jet.values,
        &weights,
        jet.gradients.as_deref(),
        jet.hessians.as_deref(),
    )
    .unwrap();
    let (g, h) = (r.gradients.unwrap(), r.hessians.unwrap());
    for q in 0..us.len() {
        let at = |s: &[f64], d: usize| {
            (0..3)
                .map(|k| s[3 * q + k] * poles[jet.columns[3 * q + k]][d])
                .sum::<f64>()
        };
        let (x, y) = (at(&r.values, 0), at(&r.values, 1));
        let (dx, dy) = (at(&g, 0), at(&g, 1));
        let (ddx, ddy) = (at(&h, 0), at(&h, 1));
        assert!((x.hypot(y) - 1.0).abs() < 1e-15);
        assert!((x * dx + y * dy).abs() < 1e-14);
        // d²/du² |C|² = 2(|C'|² + C·C'') = 0 on the circle.
        assert!((dx * dx + dy * dy + x * ddx + y * ddy).abs() < 1e-13);
        assert!((r.values[3 * q..3 * q + 3].iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }
}

#[test]
fn a_bilinear_chart_onto_a_rectangle_has_the_constant_area_determinant() {
    let k = BSplineBasis::new(1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let points = [0.25, 0.5, 0.9, 0.1];
    let jet = tensor_basis(&[&k, &k], &points, 1).unwrap();
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [2.0, 3.0, 0.0],
    ];
    let m = pullback(
        ChartShape {
            queries: 2,
            geometry_width: 4,
            field_width: 0,
            dim: 2,
        },
        &coords,
        &jet.columns,
        Jets {
            gradients: jet.gradients.as_ref().unwrap(),
            hessians: None,
        },
        None,
        PullbackOptions::default(),
    )
    .unwrap();
    assert_eq!(m.determinants, [6.0, 6.0]);
}

#[test]
fn field_knots_keep_the_geometry_continuity_under_a_degree_change() {
    // C^1 at 0.3 and C^0 at 0.5 of a quadratic geometry.
    let source = [0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0];
    assert_eq!(
        field_knots(&source, 2, 3).unwrap(),
        [0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        field_knots(&source, 2, 1).unwrap(),
        [0.0, 0.0, 0.3, 0.5, 1.0, 1.0]
    );
    assert!(field_knots(&[1.0, 0.0], 1, 1).is_err());
}

#[test]
fn a_layout_counts_the_tensor_functions_or_refuses() {
    assert_eq!(layout_count(&[(11, 3), (7, 2)]).unwrap(), 28);
    assert!(layout_count(&[(2, 3)]).is_err());
    assert!(layout_count(&[(usize::MAX, 0), (usize::MAX, 0)]).is_err());
}

#[test]
fn a_tensor_axis_with_zero_support_functions_keeps_its_jets_and_their_columns() {
    // The second axis has zero-width end spans: functions 0 and 3 of its 4 are dead.
    let plain = BSplineBasis::new(1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let padded = BSplineBasis::new(1, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let points = [0.2, 0.7, 0.5, 0.0, 1.0, 1.0];
    let want = tensor_basis(&[&cubic(), &plain], &points, 2).unwrap();
    let got = tensor_basis(&[&cubic(), &padded], &points, 2).unwrap();
    assert_eq!(got.values, want.values);
    assert_eq!(got.gradients, want.gradients);
    assert_eq!(got.hessians, want.hessians);
    assert_eq!((got.basis_count, want.basis_count), (28, 14));
    assert!(got
        .columns
        .iter()
        .zip(&want.columns)
        .all(|(g, w)| *g == w + 7));
}
