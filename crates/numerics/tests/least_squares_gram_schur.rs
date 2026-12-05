//! Analytic references for the dense least-squares, Gram assembly and bordered Schur kernels.

use numerics::linear::bordered_schur::BorderedSchur;
use numerics::linear::gram::{blocks, supported_triplets, GradientVolume};
use numerics::linear::least_squares::{
    evaluate_bivariate, fit_bivariate, fit_bivariate_channels, minimum_norm,
    minimum_norm_at_cutoff, minimum_norm_observations, sparse_full_rank,
};
use numerics::sparse::Coo;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

#[test]
fn a_consistent_square_system_is_solved_exactly() {
    // [[2, 1], [1, 3]] x = [3, 5] has x = [0.8, 1.4].
    let x = minimum_norm(2, 2, &[2., 1., 1., 3.], &[[3.], [5.]]).unwrap();
    assert!(close(x[0][0], 0.8, 1e-14) && close(x[1][0], 1.4, 1e-14));
}

#[test]
fn an_overdetermined_line_fit_matches_the_normal_equations_and_its_residual_is_orthogonal() {
    // Fit y = c0 + c1 t at t = 0,1,2,3 to y = 1,3,2,5: normal equations give c = [1.1, 1.1].
    let times = [0., 1., 2., 3.];
    let observed = [1., 3., 2., 5.];
    let design: Vec<f64> = times.iter().flat_map(|&t| [1.0, t]).collect();
    let rhs: Vec<[f64; 1]> = observed.iter().map(|&v| [v]).collect();
    let c = minimum_norm(4, 2, &design, &rhs).unwrap();
    assert!(
        close(c[0][0], 1.1, 1e-13) && close(c[1][0], 1.1, 1e-13),
        "{c:?}"
    );
    let residual: Vec<f64> = (0..4)
        .map(|i| observed[i] - c[0][0] - c[1][0] * times[i])
        .collect();
    for col in 0..2 {
        let dot: f64 = (0..4).map(|i| design[i * 2 + col] * residual[i]).sum();
        assert!(dot.abs() < 1e-12, "A^T r = {dot}");
    }
}

#[test]
fn a_rank_deficient_system_returns_the_minimum_norm_solution_and_its_rank() {
    // x0 + x1 = 2 (twice): minimum-norm solution [1, 1], rank 1.
    let (x, rank) = minimum_norm_at_cutoff(2, 2, &[1., 1., 1., 1.], &[[2.], [2.]], 1e-12).unwrap();
    assert_eq!(rank, 1);
    assert!(close(x[0][0], 1.0, 1e-14) && close(x[1][0], 1.0, 1e-14));
}

#[test]
fn observation_major_loads_agree_with_fixed_channels() {
    let a = [0.0, 2.0, 1.0, -2.0, 4.0, 3.0];
    let fixed = minimum_norm(3, 2, &a, &[[1.0, -4.0], [2.0, 5.0], [3.0, 6.0]]).unwrap();
    let dynamic = minimum_norm_observations(3, 2, &a, 2, &[1., 2., 3., -4., 5., 6.]).unwrap();
    assert_eq!(
        dynamic,
        [fixed[0][0], fixed[1][0], fixed[0][1], fixed[1][1]]
    );
}

#[test]
fn a_subnormal_column_is_rescaled_not_flushed() {
    let s = 1e-310;
    assert_eq!(
        minimum_norm(1, 1, &[s], &[[s, -s]]).unwrap(),
        vec![[1.0, -1.0]]
    );
}

#[test]
fn an_exact_bivariate_polynomial_is_recovered_and_evaluated() {
    // z = 1 + 2x - 3xy on a 3x3 grid; basis 1, x, y, xy.
    let powers = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let pts: Vec<[f64; 2]> = (0..9)
        .map(|k| [f64::from(k % 3), f64::from(k / 3)])
        .collect();
    let z: Vec<f64> = pts.iter().map(|&[x, y]| 1. + 2. * x - 3. * x * y).collect();
    let c = fit_bivariate(&pts, &z, &powers).unwrap();
    for (got, want) in c.iter().zip([1., 2., 0., -3.]) {
        assert!((got - want).abs() < 1e-12, "{c:?}");
    }
    let at = evaluate_bivariate([[0.5, 2.0]], &c, &powers).unwrap();
    assert!(close(at[0], 1. + 1. - 3., 1e-12));
    let zz: Vec<[f64; 2]> = z.iter().map(|&v| [v, 2. * v]).collect();
    let (cc, diag) = fit_bivariate_channels(&pts, &zz, &powers).unwrap();
    assert_eq!(diag.rank, 4);
    assert!(diag.condition.is_finite() && diag.condition >= 1.0);
    assert!((cc[3][1] + 6.0).abs() < 1e-12);
    assert!(fit_bivariate(&pts[..3], &z[..3], &powers).is_err());
}

#[test]
fn a_sparse_overdetermined_system_is_projected_not_overwritten() {
    let mut p = Coo::new(3, 2);
    for (r, c, v) in [(0, 0, 1.0), (1, 1, 1.0), (2, 0, 0.5), (2, 1, 0.5)] {
        p.push(r, c, v).unwrap();
    }
    let x = sparse_full_rank(&p.to_csr().unwrap(), &[0.0, 0.0, 3.0]).unwrap();
    assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-14), "{x:?}");
}

#[test]
fn the_p1_mass_matrix_on_the_unit_interval_is_spd_with_known_entries() {
    // Linear hat functions on [0, 1], 2-point Gauss: M = [[1/3, 1/6], [1/6, 1/3]].
    let g = 0.5 / 3f64.sqrt();
    let q = [0.5 - g, 0.5 + g];
    let m = blocks(
        [1, 2, 1],
        1,
        false,
        |_| 0..2,
        |_, k, a, _| if a == 0 { 1.0 - q[k] } else { q[k] },
        |_, _| 0.5,
        |_, _| 1.0,
    )
    .unwrap();
    for (got, want) in m.iter().zip([1. / 3., 1. / 6., 1. / 6., 1. / 3.]) {
        assert!(close(*got, want, 1e-15), "{m:?}");
    }
    assert!(m[0] > 0.0 && m[0] * m[3] - m[1] * m[2] > 0.0, "not SPD");
    let lumped = blocks(
        [1, 2, 1],
        1,
        true,
        |_| 0..2,
        |_, k, a, _| if a == 0 { 1.0 - q[k] } else { q[k] },
        |_, _| 0.5,
        |_, _| 1.0,
    )
    .unwrap();
    assert!(close(lumped[0], 0.5, 1e-15) && lumped[1] == 0.0 && close(lumped[3], 0.5, 1e-15));
}

#[test]
fn the_p1_stiffness_triplets_land_on_global_dofs() {
    // d/dx of hats on [0, 1] are -1, +1: K = [[1, -1], [-1, 1]] at dofs 4, 7.
    let k = supported_triplets(
        [1, 2, 1],
        &[4, 7],
        |_, a| a,
        |_, a, _| [-1., 1.][a],
        |_| 1.0,
        |_| 1.0,
    )
    .unwrap();
    assert_eq!(k, [(4, 4, 1.), (4, 7, -1.), (7, 4, -1.), (7, 7, 1.)]);
}

#[test]
fn a_gradient_volume_owns_its_energy_and_differential() {
    let g = |_: usize, a: usize, d: usize| [[-3., -4.], [3., 4.]][a][d];
    let dofs = [1, 3];
    let field = GradientVolume::sample(
        [1, 2, 2],
        &dofs,
        |_, a| a,
        g,
        |i| Some(f64::from(u8::try_from(i).unwrap()) / 2.0),
    )
    .unwrap();
    assert_eq!(field.magnitude(), [5.0]);
    let (secant, energy) = field
        .assemble(&dofs, |_, a| a, g, |_| 0.5, &[26.0], false)
        .unwrap();
    assert_eq!(energy, 162.5);
    assert_eq!(
        secant,
        [(1, 1, 325.), (1, 3, -325.), (3, 1, -325.), (3, 3, 325.)]
    );
    let (corr, _) = field
        .assemble(&dofs, |_, a| a, g, |_| 0.5, &[1.0], true)
        .unwrap();
    assert_eq!(
        corr,
        [(1, 1, 625.), (1, 3, -625.), (3, 1, -625.), (3, 3, 625.)]
    );
}

#[test]
fn the_bordered_schur_recovery_equals_the_full_solve() {
    // J11 = diag(2, 5), J12 = [[2, 4], [15, 20]], J21 = [[1, 5], [-4, 1]], J22 = [[3, 0], [1, 4]].
    let j = [
        2., 0., 2., 4., //
        0., 5., 15., 20., //
        1., 5., 3., 0., //
        -4., 1., 1., 4.,
    ];
    let b = [1., -2., 3., 4.];
    let full = numerics::dense::solve(&j, 4, &b).unwrap();
    let y = vec![1., 2., 3., 4.]; // J11^-1 J12
    let s = BorderedSchur::new(2, 2, y, vec![1., 5., -4., 1.], vec![3., 0., 1., 4.]).unwrap();
    let got = s.recover(&[b[0] / 2., b[1] / 5.], &b[2..]).unwrap();
    for (g, w) in got.iter().zip(&full) {
        assert!(close(*g, *w, 1e-12), "{got:?} vs {full:?}");
    }
    assert!(BorderedSchur::new(2, 2, vec![1.; 3], vec![1.; 4], vec![1.; 4]).is_err());
    assert!(s.recover(&[1.], &[1., 1.]).is_err());
}
