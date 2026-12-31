//! The sparse modal extractor against references: closed-form chain spectra, a dense whitened eigensolve, and
//! hand-solved small pencils. Every value carries its measured error in the test output.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::float_cmp
)] // small fixed systems indexed and valued by hand; exact zeros are exact by construction

use super::*;
use crate::dense::{symmetric_eigen, SymmetricEigenMethod};
use crate::sparse::{Coo, Csr};
use std::f64::consts::PI;

fn diagonal(values: Vec<f64>) -> Csr {
    let n = values.len();
    let indices: Vec<_> = (0..n as u32).collect();
    Coo::from_triplets(n, n, indices.clone(), indices, values)
        .unwrap()
        .to_csr()
        .unwrap()
}

/// A spring chain of stiffness `scale`: `ends` is the diagonal at the two ends (2: fixed-fixed, 1: free-free).
fn chain(n: usize, scale: f64, ends: f64) -> Csr {
    let mut coo = Coo::new(n, n);
    for i in 0..n {
        let end = i == 0 || i == n - 1;
        coo.push(i as u32, i as u32, scale * if end { ends } else { 2.0 })
            .unwrap();
        if i + 1 < n {
            coo.push(i as u32, i as u32 + 1, -scale).unwrap();
            coo.push(i as u32 + 1, i as u32, -scale).unwrap();
        }
    }
    coo.to_csr().unwrap()
}

fn mass_orthonormal(modes: &Modes, m: &Csr) -> f64 {
    let mut worst: f64 = 0.0;
    for (i, x) in modes.vectors.iter().enumerate() {
        let mx = m.matvec(x).unwrap();
        for (j, y) in modes.vectors.iter().enumerate() {
            worst = worst.max((dot(y, &mx) - f64::from(i == j)).abs());
        }
    }
    worst
}

#[test]
fn a_fixed_fixed_chain_has_the_closed_form_spectrum() {
    // lambda_j = 4 k sin^2(j pi / (2 (n + 1))), at a stiffness unit of 1e10.
    let n = 199;
    let k = chain(n, 1e10, 2.0);
    let m = diagonal(vec![1.0; n]);
    let modes = nearest(&k, &m, 4, 0.0, &ModesOptions::default()).unwrap();
    let mut worst: f64 = 0.0;
    for (j, actual) in modes.values.iter().enumerate() {
        let theta = PI * (j + 1) as f64 / (2 * (n + 1)) as f64;
        worst = worst.max((actual / (4e10 * theta.sin().powi(2)) - 1.0).abs());
    }
    let orthogonality = mass_orthonormal(&modes, &m);
    eprintln!("fixed-fixed chain n={n}: worst relative eigenvalue error {worst:.3e}, M-orthonormality {orthogonality:.3e}");
    assert!(worst < 1e-10, "{worst:.3e}");
    assert!(orthogonality < 1e-12);
}

/// Every mode of a pencil, its rigid one included, of an order below the sparse basis and of one above it.
#[test]
fn a_request_for_every_mode_is_solved_densely() {
    for n in [6, 90] {
        // Free ends: the first mode is rigid, mode j has the eigenvalue 2 - 2 cos(pi j / n).
        let (k, m) = (chain(n, 1.0, 1.0), diagonal(vec![1.0; n]));
        let modes = nearest(&k, &m, n, 0.0, &ModesOptions::default()).unwrap();
        assert_eq!((modes.values.len(), modes.vectors.len()), (n, n));
        for (j, value) in modes.values.iter().enumerate() {
            let half = (std::f64::consts::PI * j as f64 / (2 * n) as f64).sin();
            assert!(
                (value - 4.0 * half * half).abs() < 1e-13,
                "{n} {j}: {value}"
            );
        }
    }
    let (k, m) = (chain(6, 1.0, 1.0), diagonal(vec![1.0; 6]));
    assert!(nearest(&k, &m, 7, 0.0, &ModesOptions::default()).is_err());
}

#[test]
fn a_free_free_chain_keeps_its_rigid_mode_through_the_declared_kernel() {
    // lambda_j = 4 k sin^2(j pi / (2 n)), j = 0..: j = 0 is the rigid translation.
    let n = 80;
    let scale = 1e10;
    let k = chain(n, scale, 1.0);
    let m = diagonal(vec![1.0; n]);
    let opts = ModesOptions::default();
    // The kernel is the constant on the chain's one floating component (two-node cells, nothing pinned).
    let cells: Vec<usize> = (0..n - 1).flat_map(|i| [i, i + 1]).collect();
    let kernel = constant_component_basis(n, &cells, 2, &[], &opts)
        .unwrap()
        .unwrap();
    assert_eq!(kernel, vec![vec![1.0; n]]);
    let modes = nearest_with_kernel(&k, &m, 4, -1.0, &kernel, &opts).unwrap();
    let rigid = modes.values[0].abs() / scale;
    let mut worst: f64 = 0.0;
    for (j, value) in modes.values.iter().enumerate().skip(1) {
        let theta = PI * j as f64 / (2 * n) as f64;
        worst = worst.max((value / (4.0 * scale * theta.sin().powi(2)) - 1.0).abs());
    }
    eprintln!("free-free chain n={n}: rigid |lambda_0|/k {rigid:.3e}, worst elastic relative error {worst:.3e}");
    assert!(rigid < 1e-17);
    assert!(worst < 1e-11, "{worst:.3e}");
    // A false kernel is refused, not deflated.
    let mut false_kernel = vec![1.0; n];
    false_kernel[0] += 0.01;
    let refusal = nearest_with_kernel(&k, &m, 4, -1.0, &[false_kernel], &opts);
    eprintln!("false kernel: {}", refusal.as_ref().unwrap_err());
    assert!(
        matches!(refusal, Err(ModesError::FalseKernel { index: 0, residual }) if residual > 1.0)
    );
    // A kernel missing a component: two disconnected chains declared with only the first one's constant.
    let mut two = Coo::new(2 * n, 2 * n);
    for (offset, block) in [(0, &k), (n, &k)] {
        for (row, bounds) in block.indptr().windows(2).enumerate() {
            for p in bounds[0] as usize..bounds[1] as usize {
                two.push(
                    (row + offset) as u32,
                    block.indices()[p] + offset as u32,
                    block.values()[p],
                )
                .unwrap();
            }
        }
    }
    let two = two.to_csr().unwrap();
    let first: Vec<f64> = (0..2 * n).map(|i| f64::from(i < n)).collect();
    let refusal = nearest_with_kernel(&two, &diagonal(vec![1.0; 2 * n]), 4, -1.0, &[first], &opts);
    eprintln!("undeclared mechanism: {}", refusal.as_ref().unwrap_err());
    assert!(matches!(refusal, Err(ModesError::UndeclaredMechanism)));
    // Only a negative shift is admitted (see nearest_with_kernel's docs).
    for shift in [0.0, 1.0] {
        let refusal = nearest_with_kernel(&k, &m, 4, shift, &kernel_of(n), &opts);
        assert!(
            matches!(refusal, Err(ModesError::KernelShift { .. })),
            "{refusal:?}"
        );
    }
    // A kernel past max_deflation_rank names the limit and the option.
    let tight = ModesOptions {
        max_deflation_rank: 0,
        ..opts
    };
    let refusal = nearest_with_kernel(&k, &m, 4, -1.0, &kernel_of(n), &tight);
    eprintln!("deflation rank: {}", refusal.as_ref().unwrap_err());
    assert!(matches!(
        refusal,
        Err(ModesError::Capacity {
            limit: 0,
            requested: 1,
            option: "max_deflation_rank"
        })
    ));
    // An indefinite mass is named, not silently declined.
    let mut negative = vec![1.0; n];
    negative[3] = -1.0;
    let refusal = nearest_with_kernel(&k, &diagonal(negative), 4, -1.0, &kernel_of(n), &opts);
    assert!(matches!(refusal, Err(ModesError::IndefiniteMass)));
}

fn kernel_of(n: usize) -> Vec<Vec<f64>> {
    vec![vec![1.0; n]]
}

#[test]
fn a_pinned_component_has_no_constant_column() {
    // Two chains 0-1-2 and 3-4, and an isolated node 5; pinning node 4 grounds the second chain.
    let cells = [0, 1, 1, 2, 3, 4];
    let opts = ModesOptions::default();
    let (labels, count) = floating_components(6, &cells, 2, &[4]).unwrap();
    assert_eq!(count, 2);
    assert_eq!(labels, [Some(0), Some(0), Some(0), None, None, Some(1)]);
    let basis = constant_component_basis(6, &cells, 2, &[4], &opts)
        .unwrap()
        .unwrap();
    assert_eq!(
        basis,
        vec![
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        ]
    );
    // Everything grounded: no kernel at all.
    assert!(constant_component_basis(6, &cells, 2, &[0, 3, 5], &opts)
        .unwrap()
        .is_none());
    assert!(matches!(
        floating_components(6, &[0, 9], 2, &[]),
        Err(ModesError::Invalid(_))
    ));
}

#[test]
fn the_sparse_pencil_matches_the_dense_whitened_eigensolve() {
    // K: a pentadiagonal SPD band; M: an unequal diagonal. Reference: eig(M^-1/2 K M^-1/2) by Jacobi.
    let n = 24;
    let mut coo = Coo::new(n, n);
    for i in 0..n {
        coo.push(i as u32, i as u32, 6.0 + (i % 4) as f64).unwrap();
        for (d, v) in [(1, -1.5), (2, 0.4)] {
            if i + d < n {
                coo.push(i as u32, (i + d) as u32, v).unwrap();
                coo.push((i + d) as u32, i as u32, v).unwrap();
            }
        }
    }
    let k = coo.to_csr().unwrap();
    let masses: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i % 5) as f64).collect();
    let m = diagonal(masses.clone());
    let mut whitened = vec![0.0; n * n];
    for (row, bounds) in k.indptr().windows(2).enumerate() {
        for p in bounds[0] as usize..bounds[1] as usize {
            let col = k.indices()[p] as usize;
            whitened[row * n + col] = k.values()[p] / (masses[row] * masses[col]).sqrt();
        }
    }
    let (reference, _) = symmetric_eigen(
        &whitened,
        n,
        SymmetricEigenMethod::CyclicJacobi { max_sweeps: 64 },
    )
    .unwrap();
    for method in [
        SymmetricEigenMethod::Tridiagonal,
        SymmetricEigenMethod::CyclicJacobi { max_sweeps: 64 },
    ] {
        let opts = ModesOptions {
            projected: method,
            ..ModesOptions::default()
        };
        let modes = nearest(&k, &m, 3, 0.0, &opts).unwrap();
        let worst = modes
            .values
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a / b - 1.0).abs())
            .fold(0.0, f64::max);
        eprintln!("pencil vs dense, projected {method:?}: worst relative error {worst:.3e}");
        assert!(worst < 1e-12, "{worst:.3e}");
    }
}

#[test]
fn shift_invert_picks_the_modes_nearest_an_interior_shift() {
    // diag(m_i i) against diag(m_i) with lambda_101 moved onto 102: nearest 101.4 is {100, 102, 102}.
    let n = 300;
    let mass: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 / n as f64).collect();
    let mut eigen: Vec<f64> = (0..n).map(|i| i as f64).collect();
    eigen[101] = 102.0;
    let k = diagonal(mass.iter().zip(&eigen).map(|(m, x)| m * x).collect());
    let m = diagonal(mass);
    let modes = nearest(&k, &m, 3, 101.4, &ModesOptions::default()).unwrap();
    let worst = modes
        .values
        .iter()
        .zip([100.0, 102.0, 102.0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let orthogonality = mass_orthonormal(&modes, &m);
    eprintln!("interior shift 101.4: worst eigenvalue error {worst:.3e}, M-orthonormality {orthogonality:.3e}");
    assert!(worst < 1e-10);
    assert!(orthogonality < 1e-12);
}

#[test]
fn a_semidefinite_mass_has_only_its_finite_modes() {
    let k = diagonal((1..=600).map(f64::from).collect());
    let m = diagonal(
        (1..=600)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect(),
    );
    let opts = ModesOptions::default();
    let modes = nearest_finite(&k, &m, 3, 17.2, &opts).unwrap();
    for (actual, exact) in modes.values.iter().zip([16.0, 18.0, 20.0]) {
        assert!((actual - exact).abs() < 1e-10);
    }
    for vector in &modes.vectors {
        assert!(vector.iter().step_by(2).all(|v| v.abs() < 1e-14));
    }
    // A coupled massless coordinate is recovered: K = [[4,1],[1,2]] (+) 9, M = diag(1, 0, 3) -> 3 and 3.5.
    let k = Coo::from_triplets(
        3,
        3,
        vec![0, 0, 1, 1, 2],
        vec![0, 1, 0, 1, 2],
        vec![4.0, 1.0, 1.0, 2.0, 9.0],
    )
    .unwrap()
    .to_csr()
    .unwrap();
    let m = diagonal(vec![1.0, 0.0, 3.0]);
    let modes = nearest_finite(&k, &m, 2, 0.0, &opts).unwrap();
    assert!((modes.values[0] - 3.0).abs() < 1e-13 && (modes.values[1] - 3.5).abs() < 1e-13);
    let x = &modes.vectors[1];
    assert!((x[1] + 0.5 * x[0]).abs() < 1e-13);
    assert!((x[0].abs() - 1.0).abs() < 1e-13);
    let interior = nearest_finite(&k, &m, 1, 3.45, &opts).unwrap();
    assert!((interior.values[0] - 3.5).abs() < 1e-13);
    assert!(matches!(
        nearest_finite(&k, &diagonal(vec![1.0, -1.0, 3.0]), 1, 0.0, &opts),
        Err(ModesError::IndefiniteMass)
    ));
    assert!(matches!(
        nearest_finite(&diagonal(vec![1.0, -1.0, 3.0]), &m, 1, 0.0, &opts),
        Err(ModesError::IndefiniteStiffness)
    ));
    for (order, count) in [(3, 2), (513, 512)] {
        let err = nearest_decay(
            &diagonal(vec![1.0; order]),
            &diagonal(vec![0.0; order]),
            count,
            0.0,
            &opts,
        );
        assert!(matches!(err, Err(ModesError::ZeroMass)));
    }
}

#[test]
fn pinned_decay_eliminates_rows_and_admits_only_roundoff_asymmetry() {
    let mass = diagonal(vec![1.0; 3]);
    let stiffness = |off: f64| {
        Coo::from_triplets(
            3,
            3,
            vec![0, 0, 1, 1, 1, 2],
            vec![0, 1, 0, 1, 2, 2],
            vec![2.0, -1.0, off, 2.0, 8.0, 1.0],
        )
        .unwrap()
        .to_csr()
        .unwrap()
    };
    let opts = ModesOptions::default();
    let modes = pinned_decay(&stiffness(-1.0 + f64::EPSILON), &mass, &[2], 1, 0.0, &opts).unwrap();
    assert!((modes.values[0] - 1.0).abs() < 1e-13);
    assert_eq!(modes.vectors[0][2], 0.0);
    assert!(matches!(
        pinned_decay(&stiffness(-0.9), &mass, &[2], 1, 0.0, &opts),
        Err(ModesError::NotSymmetric)
    ));
}

#[test]
fn admission_refusals_and_the_dense_route() {
    let opts = ModesOptions::default();
    let k = diagonal(vec![1.0, 2.0, 3.0]);
    assert!(matches!(
        nearest(&k, &diagonal(vec![1.0, 0.0, 1.0]), 2, 0.0, &opts),
        Err(ModesError::IndefiniteMass)
    ));
    // ... and nearest_decay takes that refusal as its door to the finite-mass route.
    let decay = nearest_decay(&k, &diagonal(vec![1.0, 0.0, 1.0]), 1, 0.0, &opts).unwrap();
    assert!((decay.values[0] - 1.0).abs() < 1e-13);
    let singular = nearest(&k, &diagonal(vec![1.0; 3]), 2, 2.0, &opts);
    // The factor may refuse, or accept and return a non-finite action: both name the shift as the cause.
    assert!(matches!(
        singular,
        Err(ModesError::Shift { .. } | ModesError::NonFiniteAction)
    ));
    let big = diagonal((1..=513).map(f64::from).collect());
    let refusal = nearest(&big, &diagonal(vec![1.0; 513]), 512, 0.0, &opts);
    eprintln!(
        "near-full sparse request: {}",
        refusal.as_ref().unwrap_err()
    );
    assert!(matches!(
        refusal,
        Err(ModesError::Capacity {
            limit: 512,
            requested: 513,
            option: "max_dense_order"
        })
    ));
    // A near-full request within the dense bound keeps a repeated target at an exact shift (block congruence).
    let n = 40;
    let mut truth: Vec<f64> = (1..=n as u32).map(f64::from).collect();
    truth[17] = 17.0;
    let pencil = |w: &[f64]| {
        let mut coo = Coo::new(n, n);
        for (block, ab) in w.chunks_exact(2).enumerate() {
            let j = (2 * block) as u32;
            for (r, c, v) in [
                (j, j, ab[0]),
                (j, j + 1, ab[0] / 4.0),
                (j + 1, j, ab[0] / 4.0),
                (j + 1, j + 1, ab[0] / 16.0 + 4.0 * ab[1]),
            ] {
                coo.push(r, c, v).unwrap();
            }
        }
        coo.to_csr().unwrap()
    };
    let modes = nearest(&pencil(&truth), &pencil(&vec![1.0; n]), 39, 17.0, &opts).unwrap();
    let worst = modes
        .values
        .iter()
        .zip(&truth[..39])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("near-full dense route n={n}: worst eigenvalue error {worst:.3e}");
    assert!(worst < 1e-12);
    let mut semidefinite = vec![1.0; n];
    semidefinite[0] = 0.0;
    assert!(matches!(
        nearest(&pencil(&truth), &pencil(&semidefinite), 39, 17.0, &opts),
        Err(ModesError::IndefiniteMass)
    ));
}

#[test]
fn constrained_modes_recover_the_multiplier() {
    // x0 = x1 tied: K = diag(2, 6, 10..), M = diag(1, 2, 1..): lambda = 8/3, x0 = 1/sqrt 3, y/x0 = 2/3.
    let n = 48;
    let mut values: Vec<f64> = (10..(10 + n as u32)).map(f64::from).collect();
    values[..2].copy_from_slice(&[2.0, 6.0]);
    let k = diagonal(values);
    let mut masses = vec![1.0; n];
    masses[1] = 2.0;
    let m = diagonal(masses);
    let c = Coo::from_triplets(1, n, vec![0, 0], vec![0, 1], vec![1.0, -1.0])
        .unwrap()
        .to_csr()
        .unwrap();
    let result = constrained_nearest(&k, &m, &c, 1, 0.25, &ModesOptions::default()).unwrap();
    let x = &result.modes.vectors[0];
    let errors = [
        (result.modes.values[0] - 8.0 / 3.0).abs(),
        (x[0].abs() - 1.0 / 3.0_f64.sqrt()).abs(),
        (x[0] - x[1]).abs(),
        (result.multipliers[0][0] / x[0] - 2.0 / 3.0).abs(),
    ];
    eprintln!("constrained pencil: errors {errors:?}");
    assert!(errors.iter().all(|e| *e < 1e-12));
}

#[test]
fn roundoff_symmetry_is_admitted_and_real_asymmetry_is_not() {
    let a = Coo::from_triplets(
        2,
        2,
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 1],
        vec![2.0, 1.0, 1.0 + 1e-14, 3.0],
    )
    .unwrap()
    .to_csr()
    .unwrap();
    let s = roundoff_symmetric(&a).unwrap().unwrap();
    assert!(s.is_symmetric(0.0));
    let b = Coo::from_triplets(
        2,
        2,
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 1],
        vec![2.0, 1.0, 1.1, 3.0],
    )
    .unwrap()
    .to_csr()
    .unwrap();
    assert!(roundoff_symmetric(&b).unwrap().is_none());
}

/// A sparse request that cannot be certified names the binding check and its worst value across every attempt.
fn uncertified(opts: &ModesOptions) -> Shortfall {
    let n = 199;
    match nearest(&chain(n, 1e10, 2.0), &diagonal(vec![1.0; n]), 4, 0.0, opts) {
        Err(ModesError::Uncertified { shortfall, .. }) => shortfall,
        other => panic!("expected Uncertified, got {other:?}"),
    }
}

#[test]
fn an_unreachable_residual_bound_is_named_with_its_worst_ratio() {
    let opts = ModesOptions {
        residual_rtol: 1e-300,
        roundoff_factor: 0.0,
        max_restarts: 2,
        ..ModesOptions::default()
    };
    let shortfall = uncertified(&opts);
    let error = ModesError::Uncertified {
        count: 4,
        shift: 0.0,
        shortfall,
    };
    eprintln!("{error}");
    assert!(shortfall.residual.is_some_and(|r| r > 1.0), "{shortfall:?}");
    assert_eq!(shortfall.orthogonality, None);
    assert_eq!(shortfall.fewest_candidates, None);
    assert!(error.to_string().contains("residual/bound"), "{error}");
}

#[test]
fn a_zero_orthogonality_tolerance_is_named_with_its_worst_deviation() {
    let opts = ModesOptions {
        orthogonality_tol: 0.0,
        max_restarts: 2,
        ..ModesOptions::default()
    };
    let shortfall = uncertified(&opts);
    let error = ModesError::Uncertified {
        count: 4,
        shift: 0.0,
        shortfall,
    };
    eprintln!("{error}");
    assert!(
        shortfall.orthogonality.is_some_and(|d| d > 0.0),
        "{shortfall:?}"
    );
    assert_eq!(shortfall.orthogonality_tol, 0.0);
    assert!(
        error.to_string().contains("mass-orthogonality deviation"),
        "{error}"
    );
}

#[test]
fn too_few_candidates_are_named_with_their_count() {
    let m = diagonal(vec![1.0; 3]);
    let k = diagonal(vec![1.0, 2.0, 3.0]);
    let one = vec![Vector::new(vec![1.0, 0.0, 0.0], &m).unwrap()];
    let mut shortfall = Shortfall::new(&ModesOptions::default());
    let published = certify(&k, 3.0, &one, 2, &mut shortfall, &ModesOptions::default()).unwrap();
    assert!(published.is_none());
    assert_eq!(shortfall.fewest_candidates, Some(1));
    let error = ModesError::Uncertified {
        count: 2,
        shift: 0.0,
        shortfall,
    };
    eprintln!("{error}");
    assert!(error.to_string().contains("only 1 candidate"), "{error}");
}

#[test]
fn the_shortfall_keeps_the_worst_of_every_attempt() {
    let mut shortfall = Shortfall::new(&ModesOptions::default());
    shortfall.saw_residual(3.0);
    shortfall.saw_residual(2.0);
    shortfall.saw_deviation(1e-9);
    shortfall.saw_deviation(1e-11);
    shortfall.saw_candidates(5);
    shortfall.saw_candidates(7);
    assert_eq!(shortfall.residual, Some(3.0));
    assert_eq!(shortfall.orthogonality, Some(1e-9));
    assert_eq!(shortfall.fewest_candidates, Some(5));
    shortfall.saw_residual(f64::NAN);
    assert_eq!(shortfall.residual, Some(f64::INFINITY));
}

/// The Ritz vectors a projection publishes are M-orthonormal to roundoff of the published set itself, not to the
/// roundoff of the combination: a wide, graded projection basis at a large order must not leak its Gram-Schmidt
/// error into `X^T M X` (the x8 duct's 1.18e-12 against the 1e-12 tolerance).
#[test]
fn published_ritz_vectors_are_mass_orthonormal_at_a_large_order() {
    let n = 200_000;
    let mut seed = 7_u64;
    let m = diagonal(
        (0..n)
            .map(|i| 1.0 + 1e4 * ((i * 7919) % n) as f64 / n as f64)
            .collect(),
    );
    let k = chain(n, 1e6, 2.0);
    let opts = ModesOptions::default();
    // A graded candidate set: smooth modes plus scaled noise, the shape of a restarted shift-invert block.
    let candidates: Vec<_> = (0..24)
        .map(|j| {
            let noise = probe(&mut seed, n);
            let x = (0..n)
                .map(|i| {
                    (PI * (j + 1) as f64 * (i + 1) as f64 / (n + 1) as f64).sin()
                        + 1e-6_f64.powi(j % 3) * noise[i]
                })
                .collect();
            Vector::new(x, &m).unwrap()
        })
        .collect();
    let published = physical_ritz(&k, &m, &candidates, 10, 0.0, &opts).unwrap();
    let deviation = mass_deviation(&published);
    eprintln!("n {n}: published X^T M X deviation {deviation:.3e}");
    assert!(deviation <= 1e-14, "{deviation:.3e}");
}

/// A slow-converging pencil (an interior shift in a dense chain spectrum, a narrow basis) needs more restart cycles
/// than a fixed budget gives; its residual ratio falls by about 5x per cycle, so the progress rule keeps restarting
/// and certifies, with the tolerances untouched.
#[test]
fn a_progressing_extraction_outlives_a_fixed_restart_budget() {
    let n = 400;
    let k = chain(n, 1.0, 2.0);
    let m = diagonal(vec![1.0; n]);
    let lambda = |j: usize| 2.0 - 2.0 * (PI * j as f64 / (n + 1) as f64).cos();
    let shift = f64::midpoint(lambda(100), lambda(101));
    let narrow = ModesOptions {
        min_capacity: 0,
        capacity_factor: 3,
        ..ModesOptions::default()
    };
    let fixed = ModesOptions {
        max_restarts: 8,
        stall_restarts: usize::MAX,
        ..narrow
    };
    match nearest(&k, &m, 4, shift, &fixed) {
        Err(ModesError::Uncertified { shortfall, .. }) => {
            assert!(shortfall.residual.is_some_and(|r| r > 1.0), "{shortfall:?}");
        }
        other => panic!("a fixed budget of 8 cycles should run out, got {other:?}"),
    }
    let modes = nearest(&k, &m, 4, shift, &narrow).unwrap();
    let mut reference: Vec<_> = (1..=n).map(lambda).collect();
    reference.sort_by(|a, b| (a - shift).abs().total_cmp(&(b - shift).abs()));
    reference.truncate(4);
    reference.sort_by(f64::total_cmp);
    for (value, exact) in modes.values.iter().zip(&reference) {
        let error = (value - exact).abs() / exact;
        eprintln!("lambda {value:.15e} exact {exact:.15e} rel {error:.1e}");
        assert!(error < 1e-10, "{value} vs {exact}");
    }
    assert!(mass_orthonormal(&modes, &m) <= narrow.orthogonality_tol);
}
