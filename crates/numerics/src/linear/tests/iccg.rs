use super::{assert_close, nonsymmetric_system, spd_system};
use crate::linear::{direct, solve_linear_system, Preconditioner};
use crate::sparse::Coo;

#[test]
fn iccg_and_auto_recover_the_direct_solution() {
    let (a, b) = spd_system(40);
    let exact = direct::solve(&a, &b).unwrap();
    for name in ["iccg", "auto"] {
        let actual = solve_linear_system(&a, &b, Some(name), None, None).unwrap();
        assert_close(&actual, &exact, 1e-10, name);
    }
    let m = Preconditioner::build("ic0", &a).unwrap();
    assert_close(&m.apply(&b), &exact, 1e-12, "tridiagonal IC0 exact");
}

#[test]
fn auto_falls_back_for_nonsymmetric_operator() {
    let (a, b) = nonsymmetric_system(20);
    assert!(Preconditioner::build("ic0", &a).is_err());
    let exact = direct::solve(&a, &b).unwrap();
    let actual = solve_linear_system(&a, &b, Some("auto"), None, None).unwrap();
    assert_close(&actual, &exact, 1e-12, "auto direct fallback");
}

#[test]
fn ic0_rejects_indefinite_and_accepts_only_relative_roundoff() {
    for scale in [1e-20, 1.0, 1e20] {
        for asymmetry in [1e-15, 1e-8] {
            let mut coo = Coo::new(2, 2);
            for (r, c, v) in [
                (0, 0, 3.0),
                (1, 1, 3.0),
                (0, 1, -1.0),
                (1, 0, -1.0 + asymmetry),
            ] {
                coo.push(r, c, v * scale).unwrap();
            }
            assert_eq!(
                Preconditioner::build("ic0", &coo.to_csr().unwrap()).is_ok(),
                asymmetry < 1e-14
            );
        }
    }
    let mut coo = Coo::new(2, 2);
    coo.push(0, 0, 1.0).unwrap();
    coo.push(1, 1, -1.0).unwrap();
    assert!(Preconditioner::build("ic0", &coo.to_csr().unwrap()).is_err());
}

#[test]
fn explicit_absolute_tolerance_can_stop_a_warm_seed() {
    let (a, b) = spd_system(20);
    let initial = vec![0.0; 20];
    let outcome = crate::linear::Method::Cg
        .solve_with_tolerances(&a, &b, Some(&initial), None, 1e-10, 100.)
        .unwrap();
    assert_eq!(outcome.iterations, 0);
    assert!(crate::linear::Method::Cg
        .solve_with_tolerances(&a, &b, None, None, -1.0, 0.0)
        .is_err());
}

#[test]
fn iccg_lifts_nonzero_identity_rows_without_altering_the_free_operator() {
    let mut coo = Coo::new(3, 3);
    for (r, c, v) in [
        (0, 0, 1.),
        (1, 0, -2.),
        (1, 1, 4.),
        (1, 2, -1.),
        (2, 0, 3.),
        (2, 1, -1.),
        (2, 2, 5.),
    ] {
        coo.push(r, c, v).unwrap();
    }
    let matrix = coo.to_csr().unwrap();
    let rhs = [2., 1., 3.];
    let expected = direct::solve(&matrix, &rhs).unwrap();
    let actual = solve_linear_system(&matrix, &rhs, Some("iccg"), None, None).unwrap();
    assert_close(&actual, &expected, 1e-12, "nonzero identity-row lifting");
}

#[test]
fn ic0_shifted_recovers_spd_non_m_matrix_where_strict_ic0_breaks_down_and_rejects_non_spd_diagonals(
) {
    use crate::linear::PreconditionerError;

    // 4x4 strictly SPD non-M-matrix (eigenvalues 1 +- sqrt(2)*0.65 in [0.08076, 1.91924]) modeling planar
    // elasticity Poisson cross-coupling: dropped fill at (2, 1) drives strict IC(0)'s row-3 pivot to -0.4632 < 0.
    for scale in [1.0_f64, 2.0e11_f64] {
        let mut coo = Coo::new(4, 4);
        for (r, c, v) in [
            (0, 0, 1.0),
            (0, 1, 0.65),
            (1, 0, 0.65),
            (0, 2, -0.65),
            (2, 0, -0.65),
            (1, 1, 1.0),
            (2, 2, 1.0),
            (1, 3, 0.65),
            (3, 1, 0.65),
            (2, 3, 0.65),
            (3, 2, 0.65),
            (3, 3, 1.0),
        ] {
            coo.push(r, c, v * scale).unwrap();
        }
        let matrix = coo.to_csr().unwrap();
        let rhs = [1.0 * scale, -2.0 * scale, 0.5 * scale, 3.0 * scale];

        // Plain strict IC(0) and default ICCG stay unshifted (keep-valuable-options) and refuse row 3.
        assert_eq!(
            Preconditioner::build("ic0", &matrix),
            Err(PreconditionerError::InvalidIc0 { row: 3 })
        );
        assert!(solve_linear_system(&matrix, &rhs, Some("iccg"), None, None).is_err());

        // Selectable Manteuffel-shifted IC(0) ("ic0-shifted") factors cleanly and converges under both ICCG and CG.
        let expected = direct::solve(&matrix, &rhs).unwrap();
        for solver in ["iccg", "cg"] {
            let actual =
                solve_linear_system(&matrix, &rhs, Some(solver), Some("ic0-shifted"), None)
                    .unwrap();
            assert_close(&actual, &expected, 1e-10, solver);
        }
    }

    // On an SPD M-matrix where shift = 0 succeeds, "ic0-shifted" produces the exact unshifted IC(0) factor.
    let (m_mat, m_rhs) = spd_system(30);
    let plain = Preconditioner::build("ic0", &m_mat).unwrap();
    let shifted = Preconditioner::build("ic0-shifted", &m_mat).unwrap();
    assert_eq!(plain.apply(&m_rhs), shifted.apply(&m_rhs));

    // Negative/zero diagonal or asymmetry is still refused by "ic0-shifted".
    let mut indef = Coo::new(2, 2);
    indef.push(0, 0, 1.0).unwrap();
    indef.push(1, 1, -1.0).unwrap();
    assert_eq!(
        Preconditioner::build("ic0-shifted", &indef.to_csr().unwrap()),
        Err(PreconditionerError::InvalidIc0 { row: 1 })
    );
    let (asym, _) = nonsymmetric_system(6);
    assert!(Preconditioner::build("ic0-shifted", &asym).is_err());
}
