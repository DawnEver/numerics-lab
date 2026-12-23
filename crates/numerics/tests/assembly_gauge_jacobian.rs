//! Analytic references for fixed CSR patterns, explicit pins, floating gauges, edge-load
//! projection and the forward-difference Jacobian with an exact linear corner.

use numerics::linear::constrained::explicit_pins::eliminate;
use numerics::linear::constrained::floating_gauge::{references, references_rows, Connectivity};
use numerics::linear::edge_projection::project_edge_load;
use numerics::linear::solve_linear_system;
use numerics::modes::floating_components;
use numerics::nonlinear::forward_jacobian::{with_linear_corner, Error};
use numerics::sparse::pattern::CsrPattern;
use numerics::sparse::{Coo, Csr};

fn csr(n: usize, entries: &[(u32, u32, f64)]) -> Csr {
    let (r, c, v) = entries.iter().fold(
        (vec![], vec![], vec![]),
        |(mut r, mut c, mut v), &(i, j, x)| {
            r.push(i);
            c.push(j);
            v.push(x);
            (r, c, v)
        },
    );
    Coo::from_triplets(n, n, r, c, v).unwrap().to_csr().unwrap()
}

fn laplacian_1d(n: u32) -> Csr {
    let mut e = vec![];
    for i in 0..n {
        e.push((i, i, 2.0));
        if i + 1 < n {
            e.push((i, i + 1, -1.0));
            e.push((i + 1, i, -1.0));
        }
    }
    csr(n as usize, &e)
}

#[test]
fn csr_pattern_matches_a_fresh_conversion_for_every_value_set() {
    let (rows, cols) = ([1u32, 0, 2, 1, 0], [1u32, 0, 2, 1, 2]);
    let pattern = CsrPattern::new((3, 3), &rows, &cols).unwrap();
    let values = [2.0, 1.0, 5.0, 3.0, -4.0];
    let fresh = Coo::from_triplets(3, 3, rows.to_vec(), cols.to_vec(), values.to_vec())
        .unwrap()
        .to_csr()
        .unwrap();
    assert_eq!(pattern.indptr(), fresh.indptr());
    assert_eq!(pattern.indices(), fresh.indices());
    assert_eq!(pattern.accumulate(&values).unwrap(), fresh.values());
}

#[test]
fn explicit_pin_elimination_reproduces_the_linear_profile() {
    // -u'' = 0 on 4 nodes with u0 = 1, u3 = 0: interior values 2/3 and 1/3.
    let (matrix, rhs) =
        eliminate(&laplacian_1d(4), &[0, 3], Some((&[0.0; 4], &[1.0, 0.0]))).unwrap();
    assert!(matrix.is_symmetric(0.0));
    let x = solve_linear_system(&matrix, &rhs.unwrap(), Some("direct"), None, None).unwrap();
    for (a, e) in x.iter().zip([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0]) {
        assert!((a - e).abs() < 1e-14, "{x:?}");
    }
}

#[test]
fn homogeneous_pins_zero_rows_and_columns_without_identity() {
    let (matrix, rhs) = eliminate(&laplacian_1d(3), &[0], None).unwrap();
    assert!(rhs.is_none());
    let y = matrix.matvec(&[7.0, 1.0, 1.0]).unwrap();
    assert_eq!(y, [0.0, 1.0, 1.0]);
    assert!(eliminate(&laplacian_1d(3), &[0, 0], Some((&[0.0; 3], &[1.0, 2.0]))).is_err());
    assert!(eliminate(&laplacian_1d(3), &[3], None).is_err());
}

#[test]
fn floating_gauge_finds_one_reference_per_unanchored_block() {
    // Two disconnected Neumann Laplacians (null space: constants) and one grounded block.
    let neumann = [(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)];
    let mut e: Vec<_> = neumann.to_vec();
    e.extend(neumann.iter().map(|&(i, j, v)| (i + 2, j + 2, v)));
    e.push((4, 4, 3.0));
    let op = csr(5, &e);
    assert_eq!(
        references(&op, None, Connectivity::StoredPattern).unwrap(),
        [0, 2]
    );
    assert_eq!(
        references_rows(
            (5, 5),
            op.indptr(),
            op.indices(),
            op.values(),
            None,
            Connectivity::NonzeroCoefficients
        )
        .unwrap(),
        [0, 2]
    );
    let (labels, rank) = floating_components(4, &[0, 1, 2, 3], 2, &[3]).unwrap();
    assert_eq!((labels, rank), (vec![Some(0), Some(0), None, None], 1));
}

#[test]
fn edge_projection_is_divergence_free_at_free_nodes() {
    // Square loop plus diagonal; node 0 grounded. Result must have zero net flux at nodes 1..3
    // and differ from the load by a nodal gradient.
    let edges = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]];
    let load = [1.0, 2.0, -0.5, 4.0, 3.0];
    let out = project_edge_load(&load, &edges, &[false, true, true, true]).unwrap();
    for node in 1..4 {
        let flux: f64 = edges
            .iter()
            .zip(&out)
            .map(|(&[a, b], f)| {
                if a == node {
                    -f
                } else if b == node {
                    *f
                } else {
                    0.0
                }
            })
            .sum();
        assert!(flux.abs() < 1e-13, "node {node}: {flux}");
    }
    // A pure gradient load projects to zero.
    let phi = [0.0, 1.0, 3.0, -2.0];
    let grad: Vec<_> = edges.iter().map(|&[a, b]| phi[b] - phi[a]).collect();
    let zero = project_edge_load(&grad, &edges, &[false, true, true, true]).unwrap();
    assert!(zero.iter().all(|v| v.abs() < 1e-13), "{zero:?}");
}

#[test]
fn forward_jacobian_adds_the_exact_corner_to_the_differenced_remainder() {
    // r(x) = [x0 x1, x1^3], exact block [[2]] on x0. At (1, 2): J = [[2 + 2, 1], [0, 12]].
    let mut calls = 0;
    let j = with_linear_corner::<()>(&[1.0, 2.0], &[1.0, 1.0], &[2.0], 1, |x| {
        calls += 1;
        Ok(vec![x[0] * x[1], x[1].powi(3)])
    })
    .unwrap();
    assert_eq!(calls, 3);
    for (a, e) in j.iter().zip([4.0, 1.0, 0.0, 12.0]) {
        assert!((a - e).abs() < 1e-6, "{j:?}");
    }
    assert!(matches!(
        with_linear_corner(&[1.0], &[1.0], &[], 0, |_| Err("boom")),
        Err(Error::Callback("boom"))
    ));
    assert!(matches!(
        with_linear_corner::<()>(&[1.0], &[-1.0], &[], 0, |x| Ok(x.to_vec())),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        with_linear_corner::<()>(&[0.0], &[0.0], &[], 0, |x| Ok(x.to_vec())),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn cell_incidence_joins_interleaved_domains_and_preserves_isolated_nodes() {
    let (labels, n) = floating_components(8, &[4, 1, 3, 7, 0, 5, 6, 7, 5], 3, &[]).unwrap();
    assert_eq!(labels, [0, 1, 2, 1, 1, 0, 0, 0].map(Some));
    assert_eq!(n, 3);
    assert!(floating_components(2, &[0, 2], 2, &[]).is_err());
}

#[test]
fn a_pin_removes_the_constant_on_its_entire_issued_domain_only() {
    let (labels, rank) = floating_components(6, &[0, 2, 4, 1, 3, 5], 3, &[2]).unwrap();
    assert_eq!(rank, 1);
    assert_eq!(labels, [None, Some(0), None, Some(0), None, Some(0)]);
    assert!(floating_components(6, &[0, 2, 4, 1, 3, 5], 3, &[6]).is_err());
}
