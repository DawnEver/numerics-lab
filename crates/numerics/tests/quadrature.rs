//! Quadrature rules: exactness on monomials, weight sums, and agreement with the previous tables.

// Test fixtures: indices and counts are small, so every cast is exact.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use numerics::quadrature::{
    collapsed_tetrahedron, gauss_legendre, grundmann_moeller, rule, tensor_cube, tensor_square,
    tetrahedron_of_degree, triangle_of_degree, Interval, QuadratureError, RuleFamily, SimplexRule,
};

fn factorial(k: u32) -> f64 {
    (1..=k).map(f64::from).product()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

/// Previous n-point Gauss-Legendre tables on [0, 1], (node, weight).
const PREVIOUS_GL: [&[(f64, f64)]; 4] = [
    &[(0.5, 1.0)],
    &[
        (0.211_324_865_405_187_13, 0.500_000_000_000_000_1),
        (0.788_675_134_594_812_9, 0.500_000_000_000_000_1),
    ],
    &[
        (0.112_701_665_379_258_3, 0.277_777_777_777_777_6),
        (0.5, 0.444_444_444_444_444_4),
        (0.887_298_334_620_741_7, 0.277_777_777_777_777_6),
    ],
    &[
        (0.046_910_077_030_668_02, 0.118_463_442_528_094_5),
        (0.230_765_344_947_158_45, 0.239_314_335_249_683_24),
        (0.5, 0.284_444_444_444_444_44),
        (0.769_234_655_052_841_5, 0.239_314_335_249_683_24),
        (0.953_089_922_969_331_9, 0.118_463_442_528_094_5),
    ],
];
const PREVIOUS_GL_N: [u32; 4] = [1, 2, 3, 5];

#[test]
fn gauss_legendre_matches_the_previous_tables_and_is_exact() {
    for (n, table) in PREVIOUS_GL_N.iter().zip(PREVIOUS_GL) {
        let unit = gauss_legendre(*n, Interval::Unit).unwrap();
        assert_eq!(unit.len(), table.len());
        for (got, want) in unit.iter().zip(table) {
            assert!(close(got.0, want.0, 1e-15) && close(got.1, want.1, 1e-15));
        }
        // The square rule's axis: -1 + 2 t, 2 w.
        let sym = gauss_legendre(*n, Interval::Symmetric).unwrap();
        for (got, want) in sym.iter().zip(table) {
            assert!(close(got.0, -1.0 + 2.0 * want.0, 1e-15) && close(got.1, 2.0 * want.1, 1e-15));
        }
    }
    for n in 1..=24u32 {
        for (interval, low) in [(Interval::Unit, 0.0f64), (Interval::Symmetric, -1.0)] {
            let r = gauss_legendre(n, interval).unwrap();
            assert!(r.windows(2).all(|p| p[0].0 < p[1].0), "ascending");
            for p in 0..2 * n {
                let q: f64 = r.iter().map(|(x, w)| w * x.powi(p as i32)).sum();
                let exact = (1.0 - low.powi(p as i32 + 1)) / f64::from(p + 1);
                assert!((q - exact).abs() < 1e-13, "n={n} p={p}: {q} vs {exact}");
            }
        }
    }
    assert_eq!(
        gauss_legendre(0, Interval::Unit),
        Err(QuadratureError::ZeroPoints)
    );
}

#[test]
// Rule nodes are compared exactly on purpose.
#[allow(clippy::float_cmp)]
fn tensor_rules_order_first_axis_fastest_and_are_exact() {
    let g = PREVIOUS_GL[1];
    let sq = tensor_square(2, Interval::Symmetric).unwrap();
    for (k, (p, w)) in sq.iter().enumerate() {
        let (a, b) = (g[k % 2], g[k / 2]);
        assert!(close(p[0], -1.0 + 2.0 * a.0, 1e-15) && close(p[1], -1.0 + 2.0 * b.0, 1e-15));
        assert!(close(*w, 4.0 * a.1 * b.1, 1e-15));
    }
    let mono = |p: u32| (1.0 - (-1f64).powi(p as i32 + 1)) / f64::from(p + 1);
    for n in 1..=4u32 {
        let sq = tensor_square(n, Interval::Symmetric).unwrap();
        let cu = tensor_cube(n, Interval::Symmetric).unwrap();
        for a in 0..2 * n {
            for b in 0..2 * n {
                let q: f64 = sq
                    .iter()
                    .map(|(x, w)| w * x[0].powi(a as i32) * x[1].powi(b as i32))
                    .sum();
                assert!((q - mono(a) * mono(b)).abs() < 1e-13);
                for c in 0..2 * n {
                    let q: f64 = cu
                        .iter()
                        .map(|(x, w)| {
                            w * x[0].powi(a as i32) * x[1].powi(b as i32) * x[2].powi(c as i32)
                        })
                        .sum();
                    assert!((q - mono(a) * mono(b) * mono(c)).abs() < 1e-13);
                }
            }
        }
    }
    let cu = tensor_cube(2, Interval::Unit).unwrap();
    assert!((cu.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-15);
    assert!(cu[1].0[0] > cu[0].0[0] && cu[1].0[1] == cu[0].0[1]);
}

/// Exactness on every barycentric monomial up to the rule's degree: mean of `l^a` is `n! prod(a_k!) / (n + |a|)!`.
fn exact_on_simplex<const N: usize>(r: &SimplexRule<N>, tol: f64) {
    assert!((r.points.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-14);
    let n = (N - 1) as u32;
    let mut stack = vec![(vec![], 0u32)];
    while let Some((a, used)) = stack.pop() {
        if a.len() == N {
            let q: f64 = r
                .points
                .iter()
                .map(|(l, w)| w * (0..N).map(|k| l[k].powi(a[k] as i32)).product::<f64>())
                .sum();
            let exact = factorial(n) * a.iter().map(|&k| factorial(k)).product::<f64>()
                / factorial(n + used);
            assert!(
                (q - exact).abs() < tol,
                "degree {} a={a:?}: {q} vs {exact}",
                r.degree
            );
            continue;
        }
        for k in 0..=r.degree - used {
            let mut b = a.clone();
            b.push(k);
            stack.push((b, used + k));
        }
    }
}

/// The previous triangle tables (barycentric, weight as fraction of area).
const A: f64 = 0.445_948_490_915_965;
const WA: f64 = 0.223_381_589_678_011;
const B: f64 = 0.091_576_213_509_771;
const WB: f64 = 0.109_951_743_655_322;

/// A rule of the given order: barycentric nodes with their weights.
type TriangleRule = (u32, &'static [([f64; 3], f64)]);

const PREVIOUS_TRIANGLES: [TriangleRule; 3] = [
    (1, &[([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 1.0)]),
    (
        2,
        &[
            ([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], 1.0 / 3.0),
            ([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], 1.0 / 3.0),
            ([1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0], 1.0 / 3.0),
        ],
    ),
    (
        4,
        &[
            ([1.0 - 2.0 * A, A, A], WA),
            ([A, 1.0 - 2.0 * A, A], WA),
            ([A, A, 1.0 - 2.0 * A], WA),
            ([1.0 - 2.0 * B, B, B], WB),
            ([B, 1.0 - 2.0 * B, B], WB),
            ([B, B, 1.0 - 2.0 * B], WB),
        ],
    ),
];

#[test]
fn triangle_rules_match_the_previous_tables_and_are_exact() {
    for (degree, table) in PREVIOUS_TRIANGLES {
        let r = triangle_of_degree(degree).unwrap();
        assert_eq!(r.degree, degree);
        assert_eq!(r.points.len(), table.len());
        for (got, want) in r.points.iter().zip(table) {
            // The previous degree-4 constants carry 15 digits; the new ones are full precision.
            for k in 0..3 {
                assert!(close(got.0[k], want.0[k], 1e-15), "{got:?} vs {want:?}");
            }
            assert!(close(got.1, want.1, 1e-15), "{got:?} vs {want:?}");
        }
    }
    for asked in 0..=6 {
        let r = triangle_of_degree(asked).unwrap();
        assert!(r.degree >= asked);
        assert!(r
            .points
            .iter()
            .all(|p| p.1 > 0.0 && p.0.iter().all(|&l| l > 0.0)));
        exact_on_simplex(&r, 1e-14);
    }
    assert_eq!(
        triangle_of_degree(7),
        Err(QuadratureError::UnsupportedDegree {
            shape: "triangle",
            degree: 7,
            highest: 6
        })
    );
    let reference = triangle_of_degree(2).unwrap().reference();
    assert!((reference.iter().map(|p| p.1).sum::<f64>() - 0.5).abs() < 1e-15);
    assert_eq!(reference[0].0, vec![1.0 / 6.0, 1.0 / 6.0]);
}

#[test]
fn tetrahedron_rules_match_the_previous_collapsed_rule_and_are_exact() {
    for n in [2u32, 3] {
        let g = PREVIOUS_GL[n as usize - 1];
        let r = collapsed_tetrahedron(n).unwrap();
        let mut k = 0;
        for &(xi, wx) in g {
            for &(eta, wy) in g {
                for &(zeta, wz) in g {
                    let l1 = xi;
                    let l2 = (1.0 - xi) * eta;
                    let l3 = (1.0 - xi) * (1.0 - eta) * zeta;
                    let w = 6.0 * wx * wy * wz * (1.0 - xi).powi(2) * (1.0 - eta);
                    let want = [1.0 - l1 - l2 - l3, l1, l2, l3];
                    for d in 0..4 {
                        assert!(close(r.points[k].0[d], want[d], 1e-15));
                    }
                    assert!(close(r.points[k].1, w, 1e-15));
                    k += 1;
                }
            }
        }
    }
    for n in 2..=6 {
        exact_on_simplex(&collapsed_tetrahedron(n).unwrap(), 1e-14);
    }
    for asked in 0..=8 {
        let r = tetrahedron_of_degree(asked).unwrap();
        assert!(r.degree >= asked);
        exact_on_simplex(&r, 1e-14);
    }
    let reference = tetrahedron_of_degree(2).unwrap().reference();
    assert!((reference.iter().map(|p| p.1).sum::<f64>() - 1.0 / 6.0).abs() < 1e-15);
    assert_eq!(collapsed_tetrahedron(0), Err(QuadratureError::ZeroPoints));
}

#[test]
fn grundmann_moeller_is_exact_through_its_degree() {
    for s in 0..=3 {
        exact_on_simplex(&grundmann_moeller::<3>(s), 1e-13);
        exact_on_simplex(&grundmann_moeller::<4>(s), 1e-13);
    }
}

#[test]
// Rule nodes and weights are compared exactly on purpose.
#[allow(clippy::float_cmp)]
fn every_family_is_selectable_by_order() {
    let families = [
        (RuleFamily::GaussLegendre(Interval::Unit), 5, 5),
        (RuleFamily::GaussLegendre(Interval::Symmetric), 5, 5),
        (RuleFamily::TensorSquare(Interval::Symmetric), 2, 4),
        (RuleFamily::TensorCube(Interval::Unit), 3, 27),
        (RuleFamily::Triangle, 3, 6),
        (RuleFamily::Tetrahedron, 2, 4),
        (RuleFamily::CollapsedTetrahedron, 2, 8),
        (RuleFamily::GrundmannMoellerTriangle, 1, 4),
        (RuleFamily::GrundmannMoellerTetrahedron, 1, 5),
    ];
    for (family, order, count) in families {
        assert_eq!(
            rule(family, order).unwrap().points.len(),
            count,
            "{family:?}"
        );
    }
    let sq = rule(RuleFamily::TensorSquare(Interval::Symmetric), 2).unwrap();
    let typed = tensor_square(2, Interval::Symmetric).unwrap();
    assert!(sq
        .points
        .iter()
        .zip(&typed)
        .all(|(a, b)| a.0 == b.0.to_vec() && a.1 == b.1));
    assert!(rule(RuleFamily::Triangle, 9).is_err());
}
