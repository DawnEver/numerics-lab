use super::basis::{greville_grid, insert_knot, tensor_basis};
use super::map::map;
use super::rational::evaluate;

const KNOTS: &[f64] = &[0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
const POINTS: [f64; 7] = [0.0, 0.1, 0.3, 0.42, 0.5, 0.77, 1.0];

#[test]
fn a_cubic_basis_is_a_partition_of_unity_with_vanishing_derivative_sums() {
    let jet = tensor_basis(&[KNOTS], &[3], &POINTS, 2).unwrap();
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
    let greville = greville_grid(&[(KNOTS, 3)]).unwrap();
    let jet = tensor_basis(&[KNOTS], &[3], &POINTS, 1).unwrap();
    let g = jet.gradients.unwrap();
    for (q, &x) in POINTS.iter().enumerate() {
        let row = q * jet.support..(q + 1) * jet.support;
        let value: f64 = row
            .clone()
            .map(|i| jet.values[i] * greville[jet.columns[i] as usize])
            .sum();
        let slope: f64 = row.map(|i| g[i] * greville[jet.columns[i] as usize]).sum();
        assert!((value - x).abs() < 1e-14 && (slope - 1.0).abs() < 1e-12);
    }
}

fn dense_row(knots: &[f64], x: f64, order: usize) -> Vec<f64> {
    let jet = tensor_basis(&[knots], &[3], &[x], order).unwrap();
    let source = match order {
        0 => jet.values,
        1 => jet.gradients.unwrap(),
        _ => jet.hessians.unwrap(),
    };
    let mut row = vec![0.0; jet.basis_count];
    for (i, &c) in jet.columns.iter().enumerate() {
        row[c as usize] += source[i];
    }
    row
}

#[test]
fn basis_derivatives_match_central_differences() {
    let eps = 1e-6;
    for &x in &[0.12, 0.37, 0.61, 0.9] {
        for order in 1..=2 {
            let exact = dense_row(KNOTS, x, order);
            let (lo, hi) = (
                dense_row(KNOTS, x - eps, order - 1),
                dense_row(KNOTS, x + eps, order - 1),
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
    let other: &[f64] = &[0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    let points = [0.2, 0.7, 0.5, 0.5, 1.0, 0.0];
    let jet = tensor_basis(&[KNOTS, other], &[3, 2], &points, 1).unwrap();
    assert_eq!(jet.support, 12);
    for row in jet.values.chunks(jet.support) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    }
}

#[test]
fn knot_insertion_leaves_the_curve_unchanged() {
    let poles: Vec<f64> = (0..7).flat_map(|i| [i as f64, (i as f64).sin()]).collect();
    let (knots, refined) = insert_knot(KNOTS, 3, &poles, 2, 0.66).unwrap();
    let curve = |knots: &[f64], poles: &[f64], x: f64| {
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
        let (a, b) = (curve(KNOTS, &poles, x), curve(&knots, &refined, x));
        assert!((a[0] - b[0]).abs() < 1e-14 && (a[1] - b[1]).abs() < 1e-14);
    }
}

#[test]
fn a_quadratic_nurbs_reproduces_the_exact_circle_quarter() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let knots: &[f64] = &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let poles = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let us: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
    let jet = tensor_basis(&[knots], &[2], &us, 2).unwrap();
    let weights: Vec<f64> = jet
        .columns
        .iter()
        .map(|&c| [1.0, w, 1.0][c as usize])
        .collect();
    let r = evaluate(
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
                .map(|k| s[3 * q + k] * poles[jet.columns[3 * q + k] as usize][d])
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
    let k: &[f64] = &[0.0, 0.0, 1.0, 1.0];
    let points = [0.25, 0.5, 0.9, 0.1];
    let jet = tensor_basis(&[k, k], &[1, 1], &points, 1).unwrap();
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [2.0, 3.0, 0.0],
    ];
    let m = map(
        [2, 4, 0, 2],
        &coords,
        &jet.columns,
        jet.gradients.as_ref().unwrap(),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(m.determinants, [6.0, 6.0]);
}
