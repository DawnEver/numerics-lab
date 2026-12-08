//! The B-spline basis against references: Piegl and Tiller's worked examples, partition of unity, central
//! differences, Marsden's identity (exact polynomial reproduction), and the knot-vector refusals.

#![allow(clippy::many_single_char_names)] // the references' own names (k, h, u, w)

use super::{KnotError, KnotKind, KnotVector};

/// Piegl and Tiller, *The NURBS Book*, Ex. 2.3 / 2.4: `U = {0,0,0,1,2,3,4,4,5,5,5}`, `p = 2`.
fn book() -> KnotVector {
    KnotVector::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0],
    )
    .unwrap()
}

#[test]
fn the_book_example_basis_and_derivatives_at_five_halves() {
    let k = book();
    assert_eq!(k.find_span(2.5).unwrap(), 4);
    let (span, d) = k.basis_derivatives(2.5, 2).unwrap();
    assert_eq!(span, 4);
    let want = [
        [1.0 / 8.0, 6.0 / 8.0, 1.0 / 8.0],
        [-0.5, 0.0, 0.5],
        [1.0, -2.0, 1.0],
    ];
    for (row, w) in d.iter().zip(&want) {
        for (a, b) in row.iter().zip(w) {
            assert!((a - b).abs() < 1e-15, "{a} vs {b}");
        }
    }
    let (_, n) = k.basis(2.5).unwrap();
    assert_eq!(n, d[0]);
}

#[test]
fn the_span_search_finds_the_half_open_span_and_closes_the_last() {
    let k = book();
    assert_eq!(k.find_span(0.0).unwrap(), 2);
    assert_eq!(k.find_span(0.999).unwrap(), 2);
    assert_eq!(k.find_span(1.0).unwrap(), 3);
    assert_eq!(k.find_span(4.0).unwrap(), 7);
    assert_eq!(k.find_span(5.0).unwrap(), 7);
    assert!(matches!(
        k.find_span(5.1),
        Err(KnotError::OutsideDomain { .. })
    ));
    assert!(matches!(
        k.find_span(f64::NAN),
        Err(KnotError::OutsideDomain { .. })
    ));
}

fn samples(k: &KnotVector) -> Vec<f64> {
    let (a, b) = k.domain();
    (0..=40)
        .map(|i| a + (b - a) * f64::from(i) / 40.0)
        .collect()
}

fn kinds() -> Vec<KnotVector> {
    vec![
        book(),
        KnotVector::of_kind(KnotKind::OpenUniform, 3, 7, 0.0, 2.0).unwrap(),
        KnotVector::of_kind(KnotKind::Uniform, 2, 6, -1.0, 1.0).unwrap(),
        KnotVector::new(
            4,
            vec![0., 0., 0., 0., 0., 0.3, 0.3, 0.7, 1.1, 1.1, 1.1, 1.1, 1.1],
        )
        .unwrap(),
    ]
}

#[test]
fn the_basis_is_a_partition_of_unity_and_its_derivatives_sum_to_zero() {
    let mut worst = 0.0_f64;
    for k in kinds() {
        for u in samples(&k) {
            let (_, d) = k.basis_derivatives(u, k.degree() + 1).unwrap();
            worst = worst.max((d[0].iter().sum::<f64>() - 1.0).abs());
            for row in &d[1..] {
                worst = worst.max(row.iter().sum::<f64>().abs() / 1e2);
            }
            assert!(d[k.degree() + 1].iter().all(|&x| x == 0.0));
        }
    }
    eprintln!("bspline: worst defect {worst:e}");
    assert!(worst < 1e-13, "worst {worst:e}");
}

#[test]
fn every_derivative_matches_a_central_difference_of_the_order_below() {
    let h = 1e-6;
    let mut worst = 0.0_f64;
    for k in kinds() {
        let (a, b) = k.domain();
        for u in samples(&k) {
            let u = u.clamp(a + 2.0 * h, b - 2.0 * h);
            let (span, d) = k.basis_derivatives(u, k.degree()).unwrap();
            let (sp, dp) = k.basis_derivatives(u + h, k.degree()).unwrap();
            let (sm, dm) = k.basis_derivatives(u - h, k.degree()).unwrap();
            if sp != span || sm != span {
                continue; // a knot inside the stencil: the derivative jumps there
            }
            for order in 1..=k.degree() {
                for j in 0..=k.degree() {
                    let fd = (dp[order - 1][j] - dm[order - 1][j]) / (2.0 * h);
                    let scale = 1.0 + d[order][j].abs();
                    worst = worst.max((fd - d[order][j]).abs() / scale);
                }
            }
        }
    }
    eprintln!("bspline central difference: worst scaled defect {worst:e}");
    assert!(worst < 1e-6, "worst {worst:e}");
}

/// The `k`-th elementary symmetric polynomial of `t`.
fn elementary(t: &[f64], k: usize) -> f64 {
    let mut e = vec![0.0; k + 1];
    e[0] = 1.0;
    for &x in t {
        for j in (1..=k).rev() {
            e[j] += x * e[j - 1];
        }
    }
    e[k]
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| {
        acc * f64::from(u32::try_from(n - i).unwrap()) / f64::from(u32::try_from(i + 1).unwrap())
    })
}

#[test]
fn every_polynomial_up_to_the_degree_is_reproduced_exactly_by_marsden_coefficients() {
    // Marsden: u^m = sum_i c_i N_(i,p)(u) with c_i = e_m(u_(i+1), .., u_(i+p)) / C(p, m), m <= p.
    let mut worst = 0.0_f64;
    for k in kinds() {
        let p = k.degree();
        for m in 0..=p {
            let c: Vec<f64> = (0..k.count())
                .map(|i| elementary(&k.knots()[i + 1..=i + p], m) / binomial(p, m))
                .collect();
            for u in samples(&k) {
                let (span, n) = k.basis(u).unwrap();
                let s: f64 = (0..=p).map(|j| c[span - p + j] * n[j]).sum();
                let exact = u.powi(i32::try_from(m).unwrap());
                worst = worst.max((s - exact).abs() / (1.0 + exact.abs()));
            }
        }
    }
    eprintln!("bspline: worst defect {worst:e}");
    assert!(worst < 1e-13, "worst {worst:e}");
}

#[test]
fn the_knot_kinds_build_the_textbook_vectors() {
    let open = KnotVector::of_kind(KnotKind::OpenUniform, 2, 5, 0.0, 3.0).unwrap();
    assert_eq!(open.knots(), &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
    assert_eq!(open.domain(), (0.0, 3.0));
    let uniform = KnotVector::of_kind(KnotKind::Uniform, 1, 3, 0.0, 1.0).unwrap();
    assert_eq!(uniform.knots(), &[-0.5, 0.0, 0.5, 1.0, 1.5]);
    assert_eq!(uniform.domain(), (0.0, 1.0));
    assert_eq!(uniform.count(), 3);
}

#[test]
fn a_malformed_knot_vector_is_refused_by_name() {
    assert_eq!(
        KnotVector::new(1, vec![0.0, 0.0, 2.0, 1.0, 3.0, 3.0]),
        Err(KnotError::Decreasing { index: 3 })
    );
    assert_eq!(
        KnotVector::new(1, vec![0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0]),
        Err(KnotError::Multiplicity {
            index: 2,
            multiplicity: 3,
            limit: 2
        })
    );
    assert_eq!(
        KnotVector::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0]),
        Err(KnotError::TooFew { len: 5, least: 6 })
    );
    assert_eq!(
        KnotVector::new(1, vec![0.0, f64::INFINITY, 1.0, 1.0]),
        Err(KnotError::NotFinite { index: 1 })
    );
    assert_eq!(
        KnotVector::new(1, vec![0.0, 1.0, 1.0, 1.0]).map(|_| ()),
        Err(KnotError::Multiplicity {
            index: 1,
            multiplicity: 3,
            limit: 2
        })
    );
    assert_eq!(
        KnotVector::of_kind(KnotKind::OpenUniform, 3, 3, 0.0, 1.0),
        Err(KnotError::TooFew { len: 7, least: 8 })
    );
    assert_eq!(
        KnotVector::of_kind(KnotKind::Uniform, 1, 3, 1.0, 1.0),
        Err(KnotError::EmptyDomain)
    );
    for e in [KnotError::EmptyDomain, KnotError::Decreasing { index: 3 }] {
        assert_ne!(e.to_string(), "");
    }
}
