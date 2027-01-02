//! The seam itself: the registry, the resolver, and BOTH halves of the singular guard.

use super::{assert_close, duplicate_row_system, spd_system, zero_row_system};
use crate::linear::{
    check_direct_residual, requires_symmetric, solve_linear_system,
    solve_linear_system_with_preconditioner, LinearSolveError, LinearSolver, Preconditioner,
    DIRECT_RESIDUAL_RTOL, KNOWN_LINEAR_SOLVERS, KNOWN_PRECONDITIONERS,
};
use crate::sparse::Coo;

#[test]
fn the_registry_covers_the_roadmap_backends() {
    // The Python's floor, carried over: the registry must never LOSE a roadmap backend.
    // 'pardiso' is deliberately absent here — see the module docs for why that is an absence
    // with a reason rather than an omission.
    for name in ["direct", "cg", "minres", "gmres", "bicgstab", "qmr"] {
        assert!(
            KNOWN_LINEAR_SOLVERS.contains(&name),
            "{name} left the registry"
        );
        LinearSolver::resolve(Some(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    assert_eq!(
        KNOWN_PRECONDITIONERS,
        ["ic0", "ic0-shifted", "ilu", "jacobi", "ssor"]
    );
}

#[test]
fn none_resolves_to_direct() {
    assert_eq!(LinearSolver::resolve(None).unwrap(), LinearSolver::Direct);
}

#[test]
fn an_unknown_backend_is_refused_by_name() {
    let err = LinearSolver::resolve(Some("nope")).expect_err("unknown backends are refused");
    assert!(
        err.to_string().contains("unknown linear solver"),
        "the refusal does not name the problem: {err}"
    );
    // The absence of 'pardiso' is REPORTED, not silent — the Python hints the install, and this
    // side hints why the name does not exist at all.
    let err = LinearSolver::resolve(Some("pardiso")).unwrap_err();
    assert!(err.to_string().contains("pypardiso"), "{err}");
}

#[test]
fn requires_symmetric_tags_cg_and_minres_and_nothing_else() {
    for name in KNOWN_LINEAR_SOLVERS {
        assert_eq!(
            requires_symmetric(name),
            name == "cg" || name == "iccg" || name == "minres",
            "{name} carries the wrong symmetry tag"
        );
    }
    assert!(!requires_symmetric("nope"), "an unknown name is not a tag");
}

#[test]
fn a_method_for_symmetric_matrices_refuses_another_and_names_what_takes_it() {
    let (asym, rhs) = super::nonsymmetric_system(20);
    let preconditioner = Preconditioner::build("jacobi", &asym).unwrap();
    for name in ["cg", "minres"] {
        for scale in [1e-9, 1.0, 1e9] {
            // the unit of the matrix decides nothing
            let mut scaled = Coo::new(20, 20);
            for row in 0..20 {
                for k in asym.indptr()[row] as usize..asym.indptr()[row + 1] as usize {
                    let value = scale * asym.values()[k];
                    scaled.push(row as u32, asym.indices()[k], value).unwrap();
                }
            }
            let scaled = scaled.to_csr().unwrap();
            let refused = solve_linear_system(&scaled, &rhs, Some(name), None, None).unwrap_err();
            assert_eq!(
                refused,
                LinearSolveError::NotSymmetric {
                    method: if name == "cg" { "cg" } else { "minres" },
                    entry: [0, 1]
                }
            );
            assert!(refused.to_string().contains("gmres"), "{refused}");
        }
        let given = solve_linear_system_with_preconditioner(
            &asym,
            &rhs,
            Some(name),
            Some(&preconditioner),
            None,
        );
        assert!(matches!(given, Err(LinearSolveError::NotSymmetric { .. })));
    }
    for name in ["gmres", "bicgstab", "qmr", "auto"] {
        solve_linear_system(&asym, &rhs, Some(name), None, None).expect(name);
    }
}

/// Rows held by writing the identity into them alone leave their columns standing: that matrix is unsymmetric and its
/// system is not.
#[test]
fn rows_held_by_the_identity_do_not_keep_a_symmetric_method_from_the_system() {
    let (spd, mut rhs) = spd_system(20);
    let mut held = Coo::new(20, 20);
    for row in 0..20_usize {
        if row % 7 == 3 {
            held.push(row as u32, row as u32, 1.0).unwrap();
            rhs[row] = 2.5;
            continue;
        }
        for k in spd.indptr()[row] as usize..spd.indptr()[row + 1] as usize {
            held.push(row as u32, spd.indices()[k], spd.values()[k])
                .unwrap();
        }
    }
    let held = held.to_csr().unwrap();
    let expected = solve_linear_system(&held, &rhs, None, None, None).unwrap();
    for name in ["cg", "minres"] {
        for preconditioner in [None, Some("jacobi")] {
            let found = solve_linear_system(&held, &rhs, Some(name), preconditioner, None).unwrap();
            assert_close(&found, &expected, 1e-8, name);
        }
    }
}

#[test]
fn the_direct_backend_solves_the_spd_system() {
    let (a, b) = spd_system(60);
    let x = solve_linear_system(&a, &b, None, None, None).expect("direct");
    let ax = a.matvec(&x).unwrap();
    assert_close(&ax, &b, 1e-10, "A x vs b");
    assert_eq!(
        x,
        solve_linear_system(&a, &b, Some("direct"), None, None).unwrap(),
        "None and 'direct' are not the same route"
    );
}

#[test]
fn a_structurally_singular_system_raises_rather_than_returning_nans() {
    let (a, b) = zero_row_system();
    let err = solve_linear_system(&a, &b, Some("direct"), None, None)
        .expect_err("a zero row must be refused");
    assert!(
        matches!(
            err,
            LinearSolveError::Direct(_)
                | LinearSolveError::NonFinite { .. }
                | LinearSolveError::DirectResidual { .. }
        ),
        "the refusal is the wrong shape: {err}"
    );
}

#[test]
fn a_rank_deficient_system_is_refused_by_one_of_the_two_halves() {
    // Two identical rows. The Python's SuperLU emits a MatrixRankWarning and may return NaNs OR
    // finite garbage; faer factorizes and produces non-finite values. Either way the seam must
    // refuse — which half fires is an implementation detail, that it fires is not.
    let (a, b) = duplicate_row_system();
    for route in [None, Some("direct")] {
        let err = solve_linear_system(&a, &b, route, None, None)
            .expect_err("a rank-deficient system must be refused");
        assert!(
            !matches!(err, LinearSolveError::UnknownSolver { .. }),
            "{err}"
        );
    }
}

#[test]
fn a_finite_but_wrong_direct_solution_is_rejected_by_the_residual_guard() {
    // THE SUSPENDERS, alone. This is the case that actually shipped as `status=ok` garbage: a
    // vector that passes every finiteness check and does not satisfy the system. The Python
    // reaches it by monkeypatching the registry; here the guard is public, so the fabricated
    // solution goes straight to it.
    let (a, b) = spd_system(8);
    let garbage = vec![1.0; 8];
    let err = check_direct_residual(&a, &b, &garbage).expect_err("finite garbage must be rejected");
    match err {
        LinearSolveError::DirectResidual { residual, bound } => {
            assert!(residual > bound);
            assert_eq!(bound, DIRECT_RESIDUAL_RTOL);
        }
        other => panic!("expected a residual refusal, got {other}"),
    }
    // The floor under the guard itself: the true solution must PASS, or the bound is meaningless.
    let good = crate::linear::direct::solve(&a, &b).unwrap();
    check_direct_residual(&a, &b, &good).expect("a well-conditioned solve clears the bound");
}

#[test]
fn a_zero_rhs_is_not_judged_by_the_relative_residual() {
    // ||b|| = 0 has no relative residual to compare against. Dividing anyway would make every
    // zero-rhs direct solve a refusal.
    let (a, _) = spd_system(8);
    check_direct_residual(&a, &[0.0; 8], &[0.0; 8]).expect("a zero rhs is not a failure");
}

#[test]
fn the_residual_guard_does_not_fire_on_a_krylov_backend() {
    // Deliberate: the Krylov backends already refuse on their own convergence test, and layering
    // a second (looser) residual on top would clash with their stop criterion.
    let (a, b) = spd_system(30);
    for name in ["cg", "gmres", "bicgstab", "minres", "qmr"] {
        solve_linear_system(&a, &b, Some(name), None, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn direct_failure_display_formats_every_variant_cleanly_in_linear_solve_error() {
    use crate::linear::direct::DirectFailure;
    use crate::sparse::SparseError;

    let cases = [
        (
            DirectFailure::Singular {
                detail: "zero pivot at column 4".to_owned(),
            },
            "zero pivot at column 4",
        ),
        (
            DirectFailure::Shape(SparseError::NotSquare {
                n_rows: 3,
                n_cols: 4,
            }),
            "shape mismatch",
        ),
        (DirectFailure::PatternChanged, "sparsity pattern differs"),
        (
            DirectFailure::NotFactored,
            "before a successful numeric factorization",
        ),
        (
            DirectFailure::OutOfMemory {
                stage: "lu numeric".to_owned(),
            },
            "out of memory",
        ),
    ];
    for (failure, needle) in cases {
        let is_singular = matches!(failure, DirectFailure::Singular { .. });
        let is_oom = matches!(failure, DirectFailure::OutOfMemory { .. });
        let direct_text = failure.to_string();
        assert!(
            direct_text.contains(needle),
            "DirectFailure display {direct_text:?} missing {needle:?}"
        );
        let wrapped = LinearSolveError::Direct(failure).to_string();
        assert!(
            wrapped.contains(&direct_text),
            "LinearSolveError::Direct {wrapped:?} did not embed Display {direct_text:?}"
        );
        assert!(
            !wrapped.contains("PatternChanged") && !wrapped.contains("OutOfMemory {"),
            "LinearSolveError::Direct leaked Debug representation: {wrapped}"
        );
        if is_singular {
            assert!(
                wrapped.contains("singular") && wrapped.contains("rank-deficient"),
                "Singular DirectFailure should name rank deficiency: {wrapped}"
            );
        } else {
            assert!(
                !wrapped.contains("singular") && !wrapped.contains("rank-deficient"),
                "non-singular DirectFailure falsely blamed rank deficiency: {wrapped}"
            );
        }
        if is_oom {
            assert!(
                wrapped.contains("out of memory") && wrapped.contains("door:"),
                "OutOfMemory DirectFailure missing OOM cause or door: {wrapped}"
            );
        }
    }
}

#[test]
fn solve_linear_system_with_preconditioner_dispatches_krylov_auto_direct_and_refuses_iccg() {
    use crate::linear::{
        direct, solve_linear_system_with_preconditioner, FsaiPreconditioner, Preconditioner,
    };

    let (a, b) = spd_system(32);
    let n = a.shape().0;
    let diag = a.diagonal().unwrap();
    let mut lower_vals = Vec::new();
    for i in 0..n {
        for p in a.indptr()[i] as usize..a.indptr()[i + 1] as usize {
            let j = a.indices()[p] as usize;
            if j < i {
                lower_vals.push(-a.values()[p] / (diag[i] * diag[j]).sqrt());
            }
        }
    }
    let fsai = FsaiPreconditioner::from_matrix_factors(&a, &vec![0.0; n], &lower_vals).unwrap();
    let expected = direct::solve(&a, &b).unwrap();

    for solver in ["cg", "gmres", "auto", "direct"] {
        let got = solve_linear_system_with_preconditioner(&a, &b, Some(solver), Some(&fsai), None)
            .unwrap_or_else(|e| panic!("{solver} + FSAI failed: {e}"));
        assert_close(&got, &expected, 1e-8, solver);
    }

    // `auto` with None preconditioner matches `solve_linear_system("auto")`, and on an asymmetric
    // operator with Some(&fsai) safely falls back to `direct`.
    let auto_none =
        solve_linear_system_with_preconditioner(&a, &b, Some("auto"), None, None).unwrap();
    assert_close(&auto_none, &expected, 1e-10, "auto None");

    let (asym, asym_b) = super::nonsymmetric_system(10);
    let asym_jacobi = Preconditioner::jacobi(&asym).unwrap();
    let asym_expected = direct::solve(&asym, &asym_b).unwrap();
    let asym_auto = solve_linear_system_with_preconditioner(
        &asym,
        &asym_b,
        Some("auto"),
        Some(&asym_jacobi),
        None,
    )
    .unwrap();
    assert_close(
        &asym_auto,
        &asym_expected,
        1e-10,
        "auto asymmetric fallback",
    );

    // `iccg` pins IC(0) and refuses any caller-supplied custom operator preconditioner.
    assert!(matches!(
        solve_linear_system_with_preconditioner(&a, &b, Some("iccg"), Some(&fsai), None),
        Err(LinearSolveError::UnknownPreconditioner(_))
    ));

    // `direct` refuses a shape-mismatched preconditioner instead of silently ignoring it.
    let wrong_fsai =
        FsaiPreconditioner::from_log_diagonal_and_lower(vec![1.0; 4], &[0.0; 4], &[], &[], &[])
            .unwrap();
    assert!(solve_linear_system_with_preconditioner(
        &a,
        &b,
        Some("direct"),
        Some(&wrong_fsai),
        None
    )
    .is_err());
}

/// A constraint's row has no diagonal to measure by: the rounding of its mirrored entries is still none.
#[test]
fn a_saddle_point_system_is_symmetric_to_the_rounding_of_its_constraint() {
    let mut saddle = Coo::new(3, 3);
    let third = 1.0 / 3.0;
    for (row, column, value) in [
        (0, 0, 2.0),
        (1, 1, 3.0),
        (0, 2, third),
        (2, 0, third + f64::EPSILON),
        (1, 2, 1.0),
        (2, 1, 1.0),
    ] {
        saddle.push(row, column, value).unwrap();
    }
    let saddle = saddle.to_csr().unwrap();
    let rhs = [1.0, 2.0, 0.5];
    let expected = solve_linear_system(&saddle, &rhs, None, None, None).unwrap();
    let found = solve_linear_system(&saddle, &rhs, Some("minres"), None, None).unwrap();
    assert_close(&found, &expected, 1e-9, "minres");
}
