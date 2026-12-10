//! The periodic uniform B-spline basis (moved from downstream geometry fits) against its analytic values.
use numerics::interp::periodic_basis;

#[test]
fn cubic_at_a_knot_is_one_sixth_two_thirds_one_sixth() {
    let basis = periodic_basis(5, 3, 7.0);
    let values: Vec<f64> = basis.iter().map(|b| b.1).collect();
    let indices: Vec<usize> = basis.iter().map(|b| b.0).collect();
    assert_eq!(indices, [4, 0, 1, 2]); // span 7, poles 4..=7 mod 5
    for (v, e) in values.iter().zip([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 0.0]) {
        assert!((v - e).abs() < 1e-15);
    }
    let slopes: Vec<f64> = basis.iter().map(|b| b.2).collect();
    for (v, e) in slopes.iter().zip([-0.5, 0.0, 0.5, 0.0]) {
        assert!((v - e).abs() < 1e-15);
    }
}

#[test]
fn every_degree_is_a_partition_of_unity_with_matching_slopes() {
    for degree in 0..=5 {
        for k in 0..40 {
            let u = -3.0 + 0.173 * f64::from(k);
            let basis = periodic_basis(degree + 4, degree, u);
            assert_eq!(basis.len(), degree + 1);
            assert!((basis.iter().map(|b| b.1).sum::<f64>() - 1.0).abs() < 1e-14);
            assert!(basis.iter().map(|b| b.2).sum::<f64>().abs() < 1e-13);
            if degree >= 2 {
                let h = 1e-6;
                let (plus, minus) = (
                    periodic_basis(degree + 4, degree, u + h),
                    periodic_basis(degree + 4, degree, u - h),
                );
                // match by basis index: a stencil across a knot shifts the span, so positions differ
                let value = |set: &[(usize, f64, f64)], i: usize| {
                    set.iter().find(|q| q.0 == i).map_or(0.0, |q| q.1)
                };
                for b in &basis {
                    // O(h) where a curvature jump (degree 2) falls inside the stencil
                    let slope = (value(&plus, b.0) - value(&minus, b.0)) / (2.0 * h);
                    assert!(
                        (b.2 - slope).abs() < 1e-5,
                        "degree {degree} u {u} basis {}",
                        b.0
                    );
                }
            }
        }
    }
}

#[test]
fn the_basis_is_periodic_in_the_pole_count() {
    let (a, b) = (periodic_basis(6, 3, 1.3), periodic_basis(6, 3, 7.3));
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.0, y.0);
        assert!((x.1 - y.1).abs() < 1e-14 && (x.2 - y.2).abs() < 1e-14);
    }
}
