//! Balanced truncation within its bound, and the moments a Krylov basis matches, on a resistor-capacitor ladder.

#![allow(clippy::many_single_char_names)] // the system's own K, E, B, n and w

use faer::c64;
use numerics::dense::matrix::dot;
use numerics::linear::solve_direct;
use numerics::lti::reduction::{balanced_basis, moment_basis, ReductionError};
use numerics::sparse::{Coo, Csr};

type System = (Csr, Csr, Vec<Vec<f64>>);

fn csr(n: usize, entries: &[(usize, usize, f64)]) -> Csr {
    let at = |i: usize| u32::try_from(i).unwrap();
    let rows = entries.iter().map(|e| at(e.0)).collect();
    let cols = entries.iter().map(|e| at(e.1)).collect();
    let values = entries.iter().map(|e| e.2).collect();
    Coo::from_triplets(n, n, rows, cols, values)
        .unwrap()
        .to_csr()
        .unwrap()
}

/// A ladder of `n` unlike cells, held to ground at its end, seen at its first and a middle node.
fn ladder(n: usize) -> System {
    let mut k = Vec::new();
    let mut e = Vec::new();
    for i in 0..n {
        let x = f64::from(u32::try_from(i).unwrap());
        let g = 2.0 + (0.7 * x).sin();
        k.push((i, i, g));
        if i + 1 < n {
            k.extend([(i + 1, i + 1, g), (i, i + 1, -g), (i + 1, i, -g)]);
        }
        e.push((i, i, 0.3 + 0.1 * (1.3 * x).cos()));
    }
    let unit = |at: usize| (0..n).map(|i| f64::from(u8::from(i == at))).collect();
    (csr(n, &k), csr(n, &e), vec![unit(0), unit(n / 2)])
}

fn projected((k, e, ports): &System, basis: &[Vec<f64>]) -> System {
    let r = basis.len();
    let square = |m: &Csr| {
        let mut out = Vec::new();
        for (j, v) in basis.iter().enumerate() {
            let image = m.matvec(v).unwrap();
            out.extend(
                basis
                    .iter()
                    .enumerate()
                    .map(|(i, w)| (i, j, dot(w, &image))),
            );
        }
        csr(r, &out)
    };
    let seen = |b: &Vec<f64>| basis.iter().map(|v| dot(v, b)).collect();
    (square(k), square(e), ports.iter().map(seen).collect())
}

/// `B^T (K + j w E)^-1 B`.
fn transfer((k, e, ports): &System, w: f64) -> Vec<c64> {
    let n = k.shape().0;
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (m, scale) in [(k, c64::new(1.0, 0.0)), (e, c64::new(0.0, w))] {
        for i in 0..n {
            for at in m.indptr()[i] as usize..m.indptr()[i + 1] as usize {
                rows.push(u32::try_from(i).unwrap());
                cols.push(m.indices()[at]);
                values.push(scale * m.values()[at]);
            }
        }
    }
    let pencil = Coo::from_triplets(n, n, rows, cols, values)
        .unwrap()
        .to_csr()
        .unwrap();
    let mut out = Vec::new();
    for b in ports {
        let right: Vec<c64> = b.iter().map(|&v| c64::new(v, 0.0)).collect();
        let x = solve_direct(&pencil, &right).unwrap();
        for c in ports {
            out.push(c.iter().zip(&x).map(|(&c, &x)| x * c).sum());
        }
    }
    out
}

/// The Frobenius distance of the two transfer functions at `w`: at least their spectral one, at most sqrt(2) of it.
fn apart(a: &System, b: &System, w: f64) -> f64 {
    transfer(a, w)
        .iter()
        .zip(transfer(b, w))
        .map(|(x, y)| (*x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

const RATES: [f64; 9] = [0.0, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0];

#[test]
fn balanced_truncation_keeps_every_frequency_within_its_bound() {
    let full = ladder(40);
    let balanced = balanced_basis(&full.0, &full.1, &full.2).unwrap();
    assert!(balanced.hankel.windows(2).all(|pair| pair[0] >= pair[1]));
    for kept in [2, 4, 6, 8] {
        let reduced = projected(&full, &balanced.vectors[..kept]);
        let worst = RATES
            .iter()
            .map(|&w| apart(&full, &reduced, w))
            .fold(0.0, f64::max);
        let bound = balanced.error_bound(kept);
        assert!(
            worst <= 2.0_f64.sqrt() * bound,
            "{kept}: {worst:e} over {bound:e}"
        );
        // and it is no empty bound
        assert!(
            worst >= 0.05 * bound,
            "{kept}: {worst:e} far under {bound:e}"
        );
    }
}

#[test]
fn the_order_within_an_error_is_the_fewest_that_the_bound_admits() {
    let (k, e, ports) = ladder(40);
    let balanced = balanced_basis(&k, &e, &ports).unwrap();
    let kept = balanced.order_within(1e-3);
    assert!(kept > 0 && kept < 40);
    assert!(balanced.error_bound(kept) <= 1e-3);
    assert!(balanced.error_bound(kept - 1) > 1e-3);
    assert_eq!(balanced.order_within(f64::INFINITY), 0);
}

#[test]
fn every_basis_is_orthonormal_in_the_mass() {
    let (k, e, ports) = ladder(24);
    let balanced = balanced_basis(&k, &e, &ports).unwrap().vectors;
    for basis in [balanced, moment_basis(&k, &e, &ports, 0.1, 4).unwrap()] {
        for (i, v) in basis.iter().enumerate() {
            let image = e.matvec(v).unwrap();
            for (j, w) in basis.iter().enumerate() {
                let expected = f64::from(u8::from(i == j));
                assert!((dot(w, &image) - expected).abs() < 1e-12, "({i}, {j})");
            }
        }
    }
}

/// The first `count` moments at `shift`, `B^T ((K + s E)^-1 E)^m (K + s E)^-1 B`, of the first port's row.
fn moments((k, e, ports): &System, shift: f64, count: usize) -> Vec<Vec<f64>> {
    let n = k.shape().0;
    let mut entries = Vec::new();
    for (m, scale) in [(k, 1.0), (e, shift)] {
        for i in 0..n {
            for at in m.indptr()[i] as usize..m.indptr()[i + 1] as usize {
                entries.push((i, m.indices()[at] as usize, scale * m.values()[at]));
            }
        }
    }
    let operator = csr(n, &entries);
    let mut x = solve_direct(&operator, &ports[0]).unwrap();
    (0..count)
        .map(|_| {
            let seen = ports.iter().map(|c| dot(c, &x)).collect();
            x = solve_direct(&operator, &e.matvec(&x).unwrap()).unwrap();
            seen
        })
        .collect()
}

#[test]
fn a_krylov_basis_matches_twice_its_depth_in_moments_and_no_more() {
    let full = ladder(40);
    for shift in [0.0, 0.2] {
        let depth = 2;
        let basis = moment_basis(&full.0, &full.1, &full.2, shift, depth).unwrap();
        assert_eq!(basis.len(), 2 * depth);
        let reduced = projected(&full, &basis);
        let off: Vec<f64> = moments(&full, shift, 2 * depth + 1)
            .iter()
            .zip(moments(&reduced, shift, 2 * depth + 1))
            .map(|(a, b)| {
                let size = a.iter().map(|v| v.abs()).fold(0.0, f64::max);
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs() / size)
                    .fold(0.0, f64::max)
            })
            .collect();
        let matched = off[..2 * depth].iter().copied().fold(0.0, f64::max);
        assert!(matched < 1e-12, "{shift}: {off:?}");
        // The slowest mode rules the high moments, so the first one missed is off by little, yet by no rounding.
        assert!(off[2 * depth] > 1e3 * matched, "{shift}: {off:?}");
    }
}

#[test]
fn a_krylov_basis_stops_where_the_system_ends() {
    let (k, e, ports) = ladder(6);
    let basis = moment_basis(&k, &e, &ports, 0.0, 10).unwrap();
    assert_eq!(basis.len(), 6);
    // the same port twice adds nothing
    let twice = vec![ports[0].clone(), ports[0].clone()];
    assert_eq!(moment_basis(&k, &e, &twice, 0.0, 2).unwrap().len(), 2);
}

#[test]
fn a_system_neither_holds_for_is_refused_by_name() {
    let (k, e, ports) = ladder(4);
    let floating = csr(2, &[(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)]);
    let unit = csr(2, &[(0, 0, 1.0), (1, 1, 1.0)]);
    assert!(matches!(
        balanced_basis(&floating, &unit, &[vec![1.0, 0.0]]),
        Err(ReductionError::NotDefinite {
            matrix: "stiffness",
            ..
        })
    ));
    let turned = csr(2, &[(0, 0, 1.0), (0, 1, 0.5), (1, 1, 1.0)]);
    for refused in [
        balanced_basis(&turned, &unit, &[vec![1.0, 0.0]]).err(),
        balanced_basis(&k, &e, &[]).err(),
        balanced_basis(&k, &unit, &ports).err(),
        moment_basis(&k, &e, &ports, 0.0, 0).err(),
        moment_basis(&k, &e, &ports, -1.0, 1).err(),
        moment_basis(&k, &e, &[vec![f64::NAN; 4]], 0.0, 1).err(),
    ] {
        assert!(
            matches!(refused, Some(ReductionError::Input(_))),
            "{refused:?}"
        );
    }
}
