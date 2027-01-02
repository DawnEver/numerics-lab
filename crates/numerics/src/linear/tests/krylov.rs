//! Every Krylov peer reaches the SAME solution as `direct` — the linear analogue of the
//! nonlinear "converge-to-reference" contract, mirroring `test_linear_solvers.py`.

use super::{assert_close, nonsymmetric_system, spd_system};
use crate::linear::krylov::{Method, KRYLOV_MAXITER_FACTOR, KRYLOV_RTOL};
use crate::linear::{direct, solve_linear_system, LinearSolveError};

const ALL: [&str; 5] = ["cg", "minres", "gmres", "bicgstab", "qmr"];
const GENERAL: [&str; 3] = ["gmres", "bicgstab", "qmr"];

#[test]
fn every_krylov_backend_reaches_the_direct_solution_on_the_spd_system() {
    let (a, b) = spd_system(60);
    let reference = direct::solve(&a, &b).expect("the SPD system factorizes");
    for name in ALL {
        let x = solve_linear_system(&a, &b, Some(name), None, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_close(&x, &reference, 1e-7, name);
    }
}

#[test]
fn the_general_backends_reach_the_direct_solution_on_a_non_symmetric_system() {
    let (a, b) = nonsymmetric_system(60);
    let reference = direct::solve(&a, &b).expect("the non-symmetric system factorizes");
    for name in GENERAL {
        let x = solve_linear_system(&a, &b, Some(name), None, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_close(&x, &reference, 1e-7, name);
    }
}

#[test]
fn a_warm_start_still_converges_to_the_direct_solution() {
    let (a, b) = spd_system(60);
    let reference = direct::solve(&a, &b).unwrap();
    let seed: Vec<f64> = reference.iter().map(|v| v + 1e-3).collect();
    let x = solve_linear_system(&a, &b, Some("cg"), None, Some(&seed)).unwrap();
    assert_close(&x, &reference, 1e-6, "cg warm start");
}

#[test]
fn a_warm_start_at_the_answer_converges_in_zero_iterations() {
    // The floor under the warm start itself: if `x0` were ignored, this would still pass on the
    // solution but NOT on the count.
    let (a, b) = spd_system(40);
    let reference = direct::solve(&a, &b).unwrap();
    let out = Method::Cg
        .solve(&a, &b, Some(&reference), None)
        .expect("an exact start is converged");
    assert_eq!(out.iterations, 0, "x0 was ignored");
}

#[test]
fn the_achieved_residual_meets_the_declared_rtol() {
    let (a, b) = spd_system(60);
    for name in ALL {
        let m = Method::from_name(name).unwrap();
        let out = m
            .solve(&a, &b, None, None)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(
            out.residual <= KRYLOV_RTOL * 10.0,
            "{name}: residual {:e} misses the declared rtol {KRYLOV_RTOL:e}",
            out.residual
        );
    }
}

#[test]
fn a_zero_rhs_converges_immediately_rather_than_burning_the_ceiling() {
    // atol = 0 makes the stop purely relative, so a zero rhs has a zero target — and x = 0 meets
    // it exactly. This is the boundary that an absolute floor would have blurred.
    let (a, _) = spd_system(20);
    let b = vec![0.0; 20];
    let out = Method::Cg.solve(&a, &b, None, None).unwrap();
    assert_eq!(out.iterations, 0);
    assert!(out.x.iter().all(|v| *v == 0.0));
}

#[test]
fn cg_and_minres_are_the_symmetric_assuming_backends() {
    for name in ALL {
        let m = Method::from_name(name).unwrap();
        assert_eq!(
            m.requires_symmetric(),
            matches!(m, Method::Cg | Method::Minres),
            "{name} carries the wrong symmetry tag"
        );
    }
}

#[test]
fn a_non_converging_krylov_solve_raises_rather_than_returning_a_wrong_x() {
    // A hostile operator: symmetric and indefinite, its first search direction carries no energy. The point is
    // the SHAPE of the failure, not the matrix — a wrong `x` returned as a success is the defect
    // this whole seam exists to refuse.
    let mut coo = crate::sparse::Coo::new(2, 2);
    coo.push(0, 1, 1.0).unwrap();
    coo.push(1, 0, 1.0).unwrap();
    let a = coo.to_csr().unwrap();
    let b = vec![1.0, 0.0];
    let err = solve_linear_system(&a, &b, Some("cg"), None, None)
        .expect_err("cg must not certify a solution it never reached");
    match err {
        LinearSolveError::Krylov { method, .. } => assert_eq!(method, "cg"),
        other => panic!("expected a Krylov failure, got {other}"),
    }
}

#[test]
fn the_iteration_ceiling_is_four_n() {
    let (a, b) = spd_system(8);
    let out = Method::Gmres.solve(&a, &b, None, None).unwrap();
    assert!(
        out.iterations <= KRYLOV_MAXITER_FACTOR * 8,
        "a converged solve exceeded its own ceiling"
    );
}

#[test]
fn gmres_refuses_zero_hessenberg_pivot_with_named_breakdown() {
    let zero = crate::sparse::Coo::<f64>::new(2, 2).to_csr().unwrap();
    let opts = crate::linear::GmresOptions {
        rtol: 1e-10,
        atol: 0.0,
        restart: 5,
        maxiter: 10,
        side: crate::linear::PreconditionSide::Right,
    };
    let err = crate::linear::gmres_solve(&zero, &[1.0, 0.0], None, None, opts)
        .expect_err("zero operator must trigger Hessenberg breakdown");
    assert!(matches!(
        err,
        crate::linear::KrylovFailure::Breakdown {
            quantity: "Hessenberg diagonal",
            iteration: 1,
        }
    ));
}

#[test]
fn gmres_supports_both_left_and_right_preconditioning_and_refuses_bad_x0() {
    use crate::linear::{gmres_solve, GmresOptions, PreconditionSide, Preconditioner};

    let (a, b) = nonsymmetric_system(40);
    let reference = direct::solve(&a, &b).expect("direct nonsymmetric");
    let ilu = Preconditioner::ilu0(&a).expect("ilu0");

    for side in [PreconditionSide::Right, PreconditionSide::Left] {
        let out = gmres_solve(
            &a,
            &b,
            None,
            Some(&ilu),
            GmresOptions {
                rtol: KRYLOV_RTOL,
                atol: 0.0,
                restart: 20,
                maxiter: 4 * 40,
                side,
            },
        )
        .unwrap_or_else(|e| panic!("gmres {side:?}: {e:?}"));
        assert_close(&out.x, &reference, 1e-7, "gmres preconditioned");
        assert!(out.residual <= KRYLOV_RTOL * 10.0);
    }

    // Wrong-length warm start x0 is explicitly refused on public gmres_solve.
    let err = gmres_solve(&a, &b, Some(&[0.0; 3]), Some(&ilu), GmresOptions::default())
        .expect_err("wrong-length x0 must refuse");
    assert!(matches!(
        err,
        crate::linear::KrylovFailure::Shape(crate::sparse::SparseError::ShapeMismatch {
            expected: 40,
            got: 3,
        })
    ));
}

#[test]
fn gmres_solve_operator_matches_csr_gmres_and_refuses_errors() {
    use crate::linear::{
        gmres_solve, gmres_solve_operator, GmresOptions, KrylovFailure, PreconditionSide,
        Preconditioner,
    };
    use crate::sparse::SparseError;

    // 1. Exact parity with CSR gmres_solve across Right and Left preconditioning.
    let (a, b) = nonsymmetric_system(32);
    let ilu = Preconditioner::ilu0(&a).expect("ilu0");
    for side in [PreconditionSide::Right, PreconditionSide::Left] {
        let opts = GmresOptions {
            rtol: KRYLOV_RTOL,
            atol: 0.0,
            restart: 16,
            maxiter: 4 * 32,
            side,
        };
        let csr_out = gmres_solve(&a, &b, None, Some(&ilu), opts).expect("csr gmres");
        let op_out = gmres_solve_operator(32, |v| a.matvec(v), &b, None, Some(&ilu), opts)
            .expect("operator gmres");
        assert_eq!(op_out.iterations, csr_out.iterations);
        assert_eq!(op_out.residual.to_bits(), csr_out.residual.to_bits());
        assert_eq!(op_out.x, csr_out.x);
    }

    // 2. Operator error and wrong output length are refused explicitly.
    let op_err = gmres_solve_operator(
        4,
        |_v: &[f64]| -> Result<Vec<f64>, &str> { Err("operator failed") },
        &[1.0; 4],
        None,
        None,
        GmresOptions::default(),
    )
    .expect_err("operator error must refuse");
    assert_eq!(
        op_err,
        KrylovFailure::Operator("operator failed".to_owned())
    );

    let len_err = gmres_solve_operator(
        4,
        |_v: &[f64]| -> Result<Vec<f64>, &str> { Ok(vec![0.0; 2]) },
        &[1.0; 4],
        None,
        None,
        GmresOptions::default(),
    )
    .expect_err("wrong output length must refuse");
    assert!(matches!(
        len_err,
        KrylovFailure::Shape(SparseError::ShapeMismatch {
            expected: 4,
            got: 2,
        })
    ));
}

fn solve_dense_complex_reference(
    n: usize,
    r_diag: f64,
    omega: f64,
    rhs: &[crate::sparse::c64],
    kernel: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    use crate::dense::DenseLu;
    let dim = 2 * n;
    let mut dense = vec![0.0; dim * dim];
    let mut dense_rhs = vec![0.0; dim];
    for i in 0..n {
        dense[i * dim + i] = r_diag;
        dense[(n + i) * dim + (n + i)] = r_diag;
        dense_rhs[i] = rhs[i].re;
        dense_rhs[n + i] = rhs[i].im;
        for j in 0..n {
            let wl = omega * kernel(i, j);
            dense[i * dim + (n + j)] = -wl;
            dense[(n + i) * dim + j] = wl;
        }
    }
    DenseLu::factor(&dense, dim)
        .expect("dense LU")
        .solve(&dense_rhs)
}

#[test]
fn gmres_solve_operator_solves_complex_hmatrix_2d_log_kernel() {
    use crate::linear::hmatrix::{HMatrix, HMatrixOptions};
    use crate::linear::{
        gmres_solve_operator, GmresOptions, LinearPreconditioner, PreconditionSide,
    };
    use crate::sparse::{c64, Scalar};

    struct ComplexDiagPrecond(c64);
    impl LinearPreconditioner<c64> for ComplexDiagPrecond {
        fn apply(&self, r: &[c64]) -> Result<Vec<c64>, String> {
            Ok(r.iter().map(|&v| v * self.0).collect())
        }
    }

    // Matrix-free complex solve (R + j * omega * L) x = b backed by an ACA HMatrix on a
    // 2-D logarithmic kernel with diagonal preconditioning.
    let n = 64usize;
    let mut coords = Vec::with_capacity(n);
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let x = i as f64 * 0.002;
        coords.push([x, 0.0]);
    }
    let self_ind = 1.5e-6;
    let kernel = |i: usize, j: usize| -> f64 {
        if i == j {
            self_ind
        } else {
            let dx = coords[i][0] - coords[j][0];
            let dy = coords[i][1] - coords[j][1];
            -2.0e-7 * dx.hypot(dy).ln()
        }
    };
    let hmat = HMatrix::build(
        &coords,
        HMatrixOptions {
            leaf_size: 8,
            admissibility: 0.8,
            tolerance: 1e-8,
            max_rank: 16,
        },
        kernel,
    )
    .expect("hmatrix build");
    let stats = hmat.stats();
    assert!(
        stats.low_rank_blocks > 0 && stats.compression_ratio < 1.0,
        "expected HMatrix compression, got {stats:?}"
    );

    let r_diag = 5.0;
    let omega = 2.0 * std::f64::consts::PI * 50_000.0;
    let precond = ComplexDiagPrecond(c64::new(1.0, 0.0) / c64::new(r_diag, omega * self_ind));
    let rhs: Vec<c64> = (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let phase = 0.1 * i as f64;
            c64::new(phase.cos(), phase.sin())
        })
        .collect();

    let hmat_out = gmres_solve_operator(
        n,
        |v: &[c64]| -> Result<Vec<c64>, crate::linear::hmatrix::HMatrixError> {
            let v_re: Vec<f64> = v.iter().map(|z| z.re).collect();
            let v_im: Vec<f64> = v.iter().map(|z| z.im).collect();
            let l_re = hmat.matvec(&v_re)?;
            let l_im = hmat.matvec(&v_im)?;
            Ok((0..n)
                .map(|i| {
                    c64::new(
                        r_diag * v_re[i] - omega * l_im[i],
                        r_diag * v_im[i] + omega * l_re[i],
                    )
                })
                .collect())
        },
        &rhs,
        None,
        Some(&precond),
        GmresOptions {
            rtol: 1e-10,
            atol: 0.0,
            restart: 30,
            maxiter: 120,
            side: PreconditionSide::Right,
        },
    )
    .expect("hmatrix complex gmres");

    let exact = solve_dense_complex_reference(n, r_diag, omega, &rhs, kernel);
    let max_err = (0..n)
        .map(|i| (hmat_out.x[i] - c64::new(exact[i], exact[n + i])).modulus())
        .fold(0.0_f64, f64::max);
    let exact_norm = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        max_err / exact_norm < 1e-6,
        "HMatrix GMRES relative error {} exceeds 1e-6",
        max_err / exact_norm
    );
}

#[test]
fn gmres_solve_operator_covers_zero_rhs_lucky_breakdown_and_not_converged() {
    use crate::linear::{gmres_solve_operator, GmresOptions, KrylovFailure, PreconditionSide};

    let base_opts = GmresOptions {
        rtol: 1e-10,
        atol: 0.0,
        restart: 10,
        maxiter: 50,
        side: PreconditionSide::Right,
    };

    // 1. Zero RHS exits immediately at x = 0 with 0 iterations.
    let zero_out = gmres_solve_operator(
        4,
        |v: &[f64]| -> Result<Vec<f64>, String> { Ok(v.iter().map(|x| 2.0 * x).collect()) },
        &[0.0; 4],
        None,
        None,
        base_opts,
    )
    .expect("zero rhs succeeds");
    assert_eq!(zero_out.iterations, 0);
    assert_eq!(zero_out.x, vec![0.0; 4]);
    assert_eq!(zero_out.residual, 0.0);

    // 2. Lucky breakdown: scalar multiple of identity A = 3 I puts A v in span(v) on step 1 (h_{2,1} == 0),
    // exiting cleanly in 1 iteration without division by zero.
    let rhs4 = [3.0, -6.0, 9.0, 12.0];
    let lucky = gmres_solve_operator(
        4,
        |v: &[f64]| -> Result<Vec<f64>, String> { Ok(v.iter().map(|x| 3.0 * x).collect()) },
        &rhs4,
        None,
        None,
        base_opts,
    )
    .expect("lucky breakdown converges in 1 step");
    assert_eq!(lucky.iterations, 1);
    for (got, expected) in lucky.x.iter().zip([1.0, -2.0, 3.0, 4.0]) {
        assert!((got - expected).abs() < 1e-13);
    }

    // 3. NotConverged when maxiter is exhausted before rtol on distinct eigenvalues.
    let not_conv = gmres_solve_operator(
        4,
        |v: &[f64]| -> Result<Vec<f64>, String> {
            Ok(vec![v[0], 2.0 * v[1], 4.0 * v[2], 8.0 * v[3]])
        },
        &[1.0, 1.0, 1.0, 1.0],
        None,
        None,
        GmresOptions {
            maxiter: 1,
            ..base_opts
        },
    )
    .expect_err("distinct 4x4 diagonal cannot converge in 1 step");
    assert!(matches!(
        not_conv,
        KrylovFailure::NotConverged { maxiter: 1, .. }
    ));
}

#[test]
fn gmres_solve_operator_restarts_across_cycles_and_refuses_nonfinite_output() {
    use crate::linear::{gmres_solve_operator, GmresOptions, KrylovFailure, PreconditionSide};

    // 1. Multi-cycle restart (restart = 2 on 8x8 nonsymmetric tridiagonal) measures true residual across cycles.
    let n = 8usize;
    let apply_tridiag = |v: &[f64]| -> Result<Vec<f64>, String> {
        let mut y = vec![0.0; n];
        for i in 0..n {
            y[i] = 4.0 * v[i];
            if i > 0 {
                y[i] -= 1.2 * v[i - 1];
            }
            if i + 1 < n {
                y[i] -= 0.8 * v[i + 1];
            }
        }
        Ok(y)
    };
    let rhs8 = [1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 1.25, -1.0];
    let restarted = gmres_solve_operator(
        n,
        apply_tridiag,
        &rhs8,
        None,
        None,
        GmresOptions {
            rtol: 1e-11,
            atol: 0.0,
            restart: 2,
            maxiter: 80,
            side: PreconditionSide::Right,
        },
    )
    .expect("multi-cycle restarted gmres converges");
    assert!(
        restarted.iterations > 2,
        "expected multiple restart cycles, took {}",
        restarted.iterations
    );
    let ax = apply_tridiag(&restarted.x).unwrap();
    let true_res: f64 = ax
        .iter()
        .zip(&rhs8)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let b_norm: f64 = rhs8.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(true_res / b_norm <= 1e-11);

    // 2. Non-finite operator output (NaN or +-inf) is refused where it happens as KrylovFailure::Operator.
    let base_opts = GmresOptions {
        rtol: 1e-10,
        atol: 0.0,
        restart: 10,
        maxiter: 50,
        side: PreconditionSide::Right,
    };
    for bad_val in [f64::NAN, f64::INFINITY] {
        let nan_err = gmres_solve_operator(
            4,
            |v: &[f64]| -> Result<Vec<f64>, String> { Ok(vec![v[0], v[1], bad_val, v[3]]) },
            &[1.0, 2.0, 3.0, 4.0],
            None,
            None,
            base_opts,
        )
        .expect_err("non-finite operator output must be refused");
        assert!(
            matches!(&nan_err, KrylovFailure::Operator(msg) if msg.contains("non-finite") && msg.contains("index 2")),
            "expected Operator non-finite refusal at index 2, got {nan_err:?}"
        );
    }
}

mod matrix_free {
    use crate::linear::krylov::{
        conjugate_gradient, minres, steihaug_cg, KrylovControls, KrylovError, SteihaugStop,
    };
    use std::convert::Infallible;

    /// `A = tridiag(-1, 4, -1)` (SPD) and `A - 3.5 I` (indefinite), the products matrix-free.
    fn tridiagonal(shift: f64) -> impl FnMut(&[f64]) -> Result<Vec<f64>, Infallible> {
        move |v: &[f64]| {
            let n = v.len();
            Ok((0..n)
                .map(|i| {
                    let left = if i > 0 { v[i - 1] } else { 0.0 };
                    let right = if i + 1 < n { v[i + 1] } else { 0.0 };
                    (4.0 - shift) * v[i] - left - right
                })
                .collect())
        }
    }

    fn controls(rtol: f64, max_iterations: Option<usize>) -> KrylovControls {
        KrylovControls {
            rtol,
            atol: 0.0,
            max_iterations,
        }
    }

    #[test]
    fn cg_reaches_an_spd_solution_and_refuses_no_indefinite_claim() {
        let b: Vec<f64> = (0..10).map(|i| f64::from(i) - 4.5).collect();
        let solved = conjugate_gradient(tridiagonal(0.0), &b, None, controls(1e-12, None)).unwrap();
        assert!(solved.converged && solved.iterations <= 10);
        let residual = tridiagonal(0.0)(&solved.x).unwrap();
        assert!(residual
            .iter()
            .zip(&b)
            .all(|(ax, bi)| (ax - bi).abs() < 1e-9));
        let indefinite =
            conjugate_gradient(tridiagonal(3.5), &b, None, controls(1e-12, None)).unwrap();
        assert!(!indefinite.converged);
    }

    #[test]
    fn minres_solves_an_indefinite_system_and_a_short_budget_says_so() {
        let b: Vec<f64> = (0..10).map(|i| 1.0 + f64::from(i % 3)).collect();
        let solved = minres(tridiagonal(3.5), &b, None, controls(1e-12, None)).unwrap();
        assert!(solved.converged, "{solved:?}");
        assert!(
            !minres(tridiagonal(3.5), &b, None, controls(1e-12, Some(2)))
                .unwrap()
                .converged
        );
    }

    #[test]
    fn the_primitives_refuse_bad_requests_with_their_cause() {
        let b = [1.0, 2.0];
        assert!(matches!(
            conjugate_gradient(tridiagonal(0.0), &b, None, controls(-1.0, None)),
            Err(KrylovError::InvalidTolerance { .. })
        ));
        assert!(matches!(
            minres(tridiagonal(0.0), &b, Some(&[0.0]), controls(1e-8, None)),
            Err(KrylovError::Shape {
                expected: 2,
                got: 1
            })
        ));
        assert!(matches!(
            conjugate_gradient(
                |_: &[f64]| Err::<Vec<f64>, _>("hard"),
                &b,
                None,
                controls(1e-8, None)
            ),
            Err(KrylovError::Operator("hard"))
        ));
        assert!(matches!(
            steihaug_cg(tridiagonal(0.0), &b, 0.0, 1e-8, None),
            Err(KrylovError::InvalidRadius { .. })
        ));
    }

    #[test]
    fn steihaug_reaches_newton_inside_stops_on_the_boundary_and_follows_negative_curvature() {
        let g = [1.0, -2.0, 0.5];
        let inside = steihaug_cg(tridiagonal(0.0), &g, 1e6, 1e-12, None).unwrap();
        assert_eq!(inside.stop, SteihaugStop::Converged);
        let bp = tridiagonal(0.0)(&inside.step).unwrap();
        assert!(bp.iter().zip(&g).all(|(b, gi)| (b + gi).abs() < 1e-10));
        let cut = steihaug_cg(tridiagonal(0.0), &g, 1e-3, 1e-8, None).unwrap();
        assert_eq!(cut.stop, SteihaugStop::Boundary);
        let length = cut.step.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((length - 1e-3).abs() < 1e-15);
        let negative = steihaug_cg(
            |v: &[f64]| Ok::<_, Infallible>(v.iter().map(|x| -x).collect()),
            &[1.0, 0.0, 0.0],
            2.0,
            1e-8,
            None,
        )
        .unwrap();
        assert_eq!(negative.stop, SteihaugStop::NegativeCurvature);
        assert_eq!(negative.step, vec![-2.0, 0.0, 0.0]);
    }
}
