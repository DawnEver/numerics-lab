//! `Csr::transpose` against a hand-built matrix and against the matvec identity y.(A x) = (A^T y).x.

use numerics::sparse::{Coo, Csr};

fn sample() -> Csr {
    // [[1, 0, 2], [0, 3, 0]] -- 2 x 3, rectangular on purpose.
    let mut coo = Coo::with_capacity(2, 3, 3);
    coo.push(0, 0, 1.0).unwrap();
    coo.push(0, 2, 2.0).unwrap();
    coo.push(1, 1, 3.0).unwrap();
    coo.to_csr().unwrap()
}

#[test]
fn the_transpose_swaps_shape_and_entries() {
    let t = sample().transpose();
    assert_eq!(t.shape(), (3, 2));
    assert_eq!(t.indptr(), &[0, 1, 2, 3]);
    assert_eq!(t.indices(), &[0, 1, 0]);
    assert_eq!(t.values(), &[1.0, 3.0, 2.0]);
    assert!(t.check_invariants());
}

#[test]
fn the_transpose_satisfies_the_adjoint_identity() {
    let a = sample();
    let x = [0.5, -1.0, 2.0];
    let y = [3.0, -0.25];
    let ax = a.matvec(&x).unwrap();
    let aty = a.transpose().matvec(&y).unwrap();
    let left: f64 = y.iter().zip(&ax).map(|(p, q)| p * q).sum();
    let right: f64 = aty.iter().zip(&x).map(|(p, q)| p * q).sum();
    assert!((left - right).abs() < 1e-15);
}

#[test]
fn transposing_twice_is_the_identity() {
    let a = sample();
    assert_eq!(a.transpose().transpose(), a);
}
