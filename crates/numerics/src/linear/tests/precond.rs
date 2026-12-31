//! The preconditioners: they accelerate and they do NOT move the answer.
//!
//! The SSOR iteration-count assertions are the interesting ones. `ssor.py` claims for itself that
//! SSOR "roughly halves-or-better the CG iteration count (52->23, 77->31, 102->41 at
//! N = 256/576/1024) while Jacobi leaves it unchanged". That is a property of the PRECONDITIONER,
//! not a timing, so it is safe to assert on a shared box — the same fixture gives the same count
//! on any machine.

use super::{assert_close, laplacian_2d, spd_system};
use crate::linear::krylov::Method;
use crate::linear::precond::Preconditioner;
use crate::linear::{direct, solve_linear_system};

const PRECONDS: [&str; 3] = ["jacobi", "ilu", "ssor"];

#[test]
fn no_preconditioner_changes_the_converged_solution() {
    let (a, b) = spd_system(60);
    let reference = direct::solve(&a, &b).unwrap();
    for solver in ["cg", "gmres"] {
        for p in PRECONDS {
            let x = solve_linear_system(&a, &b, Some(solver), Some(p), None)
                .unwrap_or_else(|e| panic!("{solver}+{p}: {e}"));
            assert_close(&x, &reference, 1e-7, &format!("{solver}+{p}"));
        }
    }
}

#[test]
fn qmr_works_with_a_non_symmetric_preconditioner() {
    // ILU(0) is the one preconditioner whose transpose differs from itself, and `qmr` is the one
    // method that applies it. Without `apply_transpose` this converges to the wrong answer or not
    // at all, and nothing else in the suite would notice.
    let (a, b) = super::nonsymmetric_system(40);
    let reference = direct::solve(&a, &b).unwrap();
    let x = solve_linear_system(&a, &b, Some("qmr"), Some("ilu"), None).expect("qmr + ilu");
    assert_close(&x, &reference, 1e-7, "qmr+ilu");
}

fn cg_iterations(side: usize, preconditioner: Option<&str>) -> usize {
    let (a, b) = laplacian_2d(side);
    let m = preconditioner.map(|name| Preconditioner::build(name, &a).unwrap());
    Method::Cg
        .solve(&a, &b, None, m.as_ref())
        .expect("the 2D Laplacian is SPD")
        .iterations
}

#[test]
fn ssor_roughly_halves_the_cg_count_on_the_2d_laplacian() {
    // `ssor.py` measured 52->23, 77->31, 102->41 at N = 256/576/1024. This port measures
    // 57->26, 85->36, 113->47 on the same operator — the same ratios (2.19 / 2.36 / 2.40 against
    // the Python's 2.26 / 2.48 / 2.49), with every count ~10% higher because the stop here is the
    // TRUE residual where scipy carries a recurrence that drifts slightly optimistic.
    //
    // What is ASSERTED is the ratio, not the count. The count is a function of the stopping rule
    // and would have to be re-frozen every time that rule is touched; the ratio is the claim the
    // preconditioner actually makes for itself, and it is what a regression in SSOR would break.
    for side in [16usize, 24, 32] {
        let plain = cg_iterations(side, None);
        let ssor = cg_iterations(side, Some("ssor"));
        assert!(
            (plain as f64) / (ssor as f64) >= 1.8,
            "N = {}: SSOR took {ssor} against plain {plain}; the claimed >=2x acceleration is gone",
            side * side
        );
    }
    assert!(
        cg_iterations(16, None) < cg_iterations(32, None),
        "the CG count does not grow with the problem size, so the fixture is not the Laplacian"
    );
}

#[test]
fn jacobi_is_a_no_op_on_the_constant_diagonal_laplacian() {
    // The control for the test above. Jacobi scales every row by the same number on this
    // operator, so the Krylov space is identical and the count cannot move. If it DOES move, the
    // "SSOR beats Jacobi" claim would be measuring something other than the preconditioner.
    for side in [16usize, 24, 32] {
        assert_eq!(
            cg_iterations(side, Some("jacobi")),
            cg_iterations(side, None),
            "N = {}: Jacobi moved the count on a constant diagonal",
            side * side
        );
    }
}

#[test]
fn ilu0_also_accelerates_the_laplacian() {
    for side in [16usize, 24, 32] {
        let plain = cg_iterations(side, None);
        let ilu = cg_iterations(side, Some("ilu"));
        assert!(
            ilu < plain,
            "N = {}: ILU(0) took {ilu} against plain {plain}",
            side * side
        );
    }
}

#[test]
fn ssor_is_a_symmetric_operator() {
    // The property that makes SSOR the right auxiliary preconditioner for CG, and the one ILU
    // does not have: M must be symmetric or CG stops being a valid method on the SPD operator.
    let (a, _) = laplacian_2d(6);
    let n = a.shape().0;
    let m = Preconditioner::ssor(&a, 1.0).unwrap();
    for i in 0..n {
        for j in 0..n {
            let mut ei = vec![0.0; n];
            ei[i] = 1.0;
            let mut ej = vec![0.0; n];
            ej[j] = 1.0;
            let mij = m.apply(&ej)[i];
            let mji = m.apply(&ei)[j];
            assert!(
                (mij - mji).abs() <= 1e-12 * mij.abs().max(1.0),
                "M[{i},{j}] = {mij} but M[{j},{i}] = {mji}"
            );
        }
    }
}

#[test]
// Mathematical notation of the transpose identity `u^T M v = v^T M^T u`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn the_ilu0_transpose_apply_is_the_transpose_of_its_apply() {
    // `apply_transpose` is only exercised by qmr, so it needs its own floor: `<M^T u, v>` must
    // equal `<u, M v>`.
    let (a, _) = super::nonsymmetric_system(12);
    let n = a.shape().0;
    let m = Preconditioner::ilu0(&a).unwrap();
    let u: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.3).collect();
    let v: Vec<f64> = (0..n).map(|i| 2.0 - (i as f64) * 0.1).collect();
    let left: f64 = m
        .apply_transpose(&u)
        .iter()
        .zip(&v)
        .map(|(a, b)| a * b)
        .sum();
    let right: f64 = u.iter().zip(m.apply(&v)).map(|(a, b)| a * b).sum();
    assert!(
        (left - right).abs() <= 1e-10 * left.abs().max(1.0),
        "<M^T u, v> = {left} but <u, M v> = {right}"
    );
}

#[test]
fn an_unknown_preconditioner_is_refused_by_name() {
    let (a, b) = spd_system(8);
    let err = solve_linear_system(&a, &b, Some("cg"), Some("nope"), None)
        .expect_err("an unknown preconditioner must be refused");
    assert!(
        err.to_string().contains("unknown preconditioner"),
        "the refusal does not name the problem: {err}"
    );
}

#[test]
fn operator_preconditioner_accelerates_krylov_and_qmr_checks_transpose() {
    let (a, b) = super::nonsymmetric_system(16);
    let expected = solve_linear_system(&a, &b, Some("direct"), None, None).unwrap();
    let ilu = Preconditioner::ilu0(&a).unwrap();

    let one_sided = crate::linear::OperatorPreconditioner::new(|v: &[f64]| ilu.apply(v));
    let unprecond = Method::Gmres
        .solve_with_operator(&a, &b, None, None)
        .unwrap();
    let precond = Method::Gmres
        .solve_with_operator(&a, &b, None, Some(&one_sided))
        .unwrap();
    assert!(
        precond.iterations < unprecond.iterations,
        "operator preconditioner should reduce GMRES iterations: {} vs {}",
        precond.iterations,
        unprecond.iterations
    );
    let err_gmres: f64 = precond
        .x
        .iter()
        .zip(&expected)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(err_gmres < 1e-8, "GMRES max error {err_gmres}");

    let qmr_err = Method::Qmr
        .solve_with_operator(&a, &b, None, Some(&one_sided))
        .expect_err("QMR must refuse a one-sided operator preconditioner");
    assert_eq!(qmr_err, crate::linear::KrylovFailure::MissingTranspose);

    let two_sided = crate::linear::OperatorPreconditioner::with_transpose(
        |v: &[f64]| ilu.apply(v),
        |v: &[f64]| ilu.apply_transpose(v),
    );
    let qmr_ok = Method::Qmr
        .solve_with_operator(&a, &b, None, Some(&two_sided))
        .unwrap();
    let err_qmr: f64 = qmr_ok
        .x
        .iter()
        .zip(&expected)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(err_qmr < 1e-8, "QMR max error {err_qmr}");
}

#[test]
fn low_rank_correction_preconditioner_reduces_cg_iterations_and_preserves_transpose() {
    use crate::linear::{LinearPreconditioner, LowRankCorrectionPreconditioner};

    let (mat, rhs_vec) = spd_system(24);
    let size = rhs_vec.len();
    let expected = solve_linear_system(&mat, &rhs_vec, Some("direct"), None, None).unwrap();
    let jacobi = Preconditioner::jacobi(&mat).unwrap();

    // Smooth low-frequency mode (mimicking a learned coarse correction on a 1D Laplacian).
    let mut mode = vec![0.0; size];
    let denom = f64::from(u32::try_from(size + 1).unwrap());
    for (idx, entry) in mode.iter_mut().enumerate() {
        *entry = (std::f64::consts::PI * f64::from(u32::try_from(idx + 1).unwrap()) / denom).sin();
    }
    let norm_u = mode.iter().map(|v| v * v).sum::<f64>().sqrt();
    for entry in &mut mode {
        *entry /= norm_u;
    }
    let mat_mode = mat.matvec(&mode).unwrap();
    let rayleigh: f64 = mode.iter().zip(&mat_mode).map(|(p, q)| p * q).sum();
    let corr = LowRankCorrectionPreconditioner::symmetric(
        size,
        Some(jacobi.clone()),
        vec![mode],
        &[1.0 / rayleigh],
    )
    .unwrap();

    let plain = Method::Cg
        .solve_with_operator(&mat, &rhs_vec, None, Some(&jacobi))
        .unwrap();
    let boosted = Method::Cg
        .solve_with_operator(&mat, &rhs_vec, None, Some(&corr))
        .unwrap();
    assert!(
        boosted.iterations < plain.iterations,
        "low-rank correction should reduce CG iterations: {} vs {}",
        boosted.iterations,
        plain.iterations
    );
    let max_err: f64 = boosted
        .x
        .iter()
        .zip(&expected)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(max_err < 1e-8, "CG max error {max_err}");

    // General non-symmetric correction transpose identity <M^T x, y> == <x, M y>.
    let (an, _) = super::nonsymmetric_system(12);
    let size_ns = an.shape().0;
    let size_ns_f = f64::from(u32::try_from(size_ns).unwrap());
    let ilu = Preconditioner::ilu0(&an).unwrap();
    let left: Vec<f64> = (0..u32::try_from(size_ns).unwrap())
        .map(|i| 0.1 * (f64::from(i) + 1.0))
        .collect();
    let right: Vec<f64> = (0..u32::try_from(size_ns).unwrap())
        .map(|i| 0.2 * (size_ns_f - f64::from(i)))
        .collect();
    let gen =
        LowRankCorrectionPreconditioner::new(size_ns, Some(ilu), vec![left], vec![right]).unwrap();
    let vec_x: Vec<f64> = (0..u32::try_from(size_ns).unwrap())
        .map(|i| 1.0 + 0.3 * f64::from(i))
        .collect();
    let vec_y: Vec<f64> = (0..u32::try_from(size_ns).unwrap())
        .map(|i| 2.0 - 0.1 * f64::from(i))
        .collect();
    let lhs: f64 = gen
        .apply_transpose(&vec_x)
        .unwrap()
        .unwrap()
        .iter()
        .zip(&vec_y)
        .map(|(p, q)| p * q)
        .sum();
    let rhs: f64 = vec_x
        .iter()
        .zip(gen.apply(&vec_y).unwrap())
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        (lhs - rhs).abs() <= 1e-10 * lhs.abs().max(1.0),
        "transpose mismatch: {lhs} vs {rhs}"
    );
}

#[test]
fn fsai_zero_factors_equal_jacobi_and_arbitrary_factors_are_strictly_spd() {
    use crate::linear::{FsaiPreconditioner, LinearPreconditioner};

    let (mat, rhs_vec) = spd_system(18);
    let n = mat.shape().0;
    let lower_nnz = (0..n)
        .map(|i| {
            (mat.indptr()[i] as usize..mat.indptr()[i + 1] as usize)
                .filter(|&p| (mat.indices()[p] as usize) < i)
                .count()
        })
        .sum::<usize>();

    // Zero log_diag and zero lower_values reproduce exact Jacobi D^{-1}.
    let fsai_jacobi =
        FsaiPreconditioner::from_matrix_factors(&mat, &vec![0.0; n], &vec![0.0; lower_nnz])
            .unwrap();
    let jacobi = Preconditioner::jacobi(&mat).unwrap();
    assert_close(
        &fsai_jacobi.apply_vec(&rhs_vec).unwrap(),
        &jacobi.apply(&rhs_vec),
        1e-14,
        "FSAI(0, 0) vs Jacobi",
    );

    // Arbitrary non-trivial log_diag and strictly lower weights (including duplicate triplets)
    // produce a strictly symmetric positive-definite operator.
    let dim = 10usize;
    let scale: Vec<f64> = (0..dim).map(|i| 0.4 + 0.15 * (i as f64)).collect();
    let log_diag: Vec<f64> = (0..dim)
        .map(|i| -0.35 + 0.12 * (((i * 5) % 7) as f64))
        .collect();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for r in 1..dim {
        for c in 0..r {
            if (r + c) % 2 == 1 {
                rows.push(r);
                cols.push(c);
                vals.push(0.27 * (((r * 3 + c * 7) % 9) as f64 - 4.0) / 4.0);
            }
        }
    }
    // Add a duplicate entry to exercise canonical CSR coalescing.
    rows.push(3);
    cols.push(1);
    vals.push(-0.125);

    let fsai =
        FsaiPreconditioner::from_log_diagonal_and_lower(scale, &log_diag, &rows, &cols, &vals)
            .unwrap();

    let x: Vec<f64> = (0..dim).map(|i| ((i * 13 + 3) % 11) as f64 - 5.0).collect();
    let y: Vec<f64> = (0..dim).map(|i| 3.5 - ((i * 7 + 1) % 9) as f64).collect();
    let mx = fsai.apply(&x).unwrap();
    let my = fsai.apply(&y).unwrap();
    let mtx = fsai.apply_transpose(&x).unwrap().unwrap();
    assert_close(&mx, &mtx, 1e-15, "FSAI self-adjoint apply_transpose");

    let x_my: f64 = x.iter().zip(&my).map(|(a, b)| a * b).sum();
    let mx_y: f64 = mx.iter().zip(&y).map(|(a, b)| a * b).sum();
    assert!(
        (x_my - mx_y).abs() < 1e-13 * x_my.abs().max(1.0),
        "symmetry violated: <x, M y> = {x_my} vs <M x, y> = {mx_y}"
    );
    let quad: f64 = x.iter().zip(&mx).map(|(a, b)| a * b).sum();
    assert!(
        quad > 0.0,
        "positive definiteness violated: <x, M x> = {quad}"
    );
}

#[test]
fn fsai_accelerates_cg_on_2d_anisotropic_diffusion_and_refuses_invalid_inputs() {
    use crate::linear::{FsaiPreconditioner, PreconditionerError};
    use crate::sparse::Coo;

    // 2-D anisotropic diffusion on a 16x16 grid: -10 d^2/dx^2 - 1 d^2/dy^2.
    let side = 16usize;
    let n = side * side;
    let mut coo = Coo::new(n, n);
    let idx = |r: usize, c: usize| (r * side + c) as u32;
    for r in 0..side {
        for c in 0..side {
            let mut diag = 0.0;
            // Strong x-coupling (weight 10.0)
            diag += 20.0;
            if c > 0 {
                coo.push(idx(r, c), idx(r, c - 1), -10.0).unwrap();
            }
            if c + 1 < side {
                coo.push(idx(r, c), idx(r, c + 1), -10.0).unwrap();
            }
            // Weak y-coupling (weight 1.0)
            diag += 2.0;
            if r > 0 {
                coo.push(idx(r, c), idx(r - 1, c), -1.0).unwrap();
            }
            if r + 1 < side {
                coo.push(idx(r, c), idx(r + 1, c), -1.0).unwrap();
            }
            coo.push(idx(r, c), idx(r, c), diag).unwrap();
        }
    }
    let a = coo.to_csr().unwrap();
    let b: Vec<f64> = (0..n)
        .map(|i| (((i * 7919) % 1009) as f64) / 1009.0 - 0.5)
        .collect();

    // First-order Neumann FSAI approximation on the normalized operator A_norm = D^{-1/2} A D^{-1/2}:
    // I + C ~ I - L_norm, so C_{ij} = -A_{ij} / sqrt(A_{ii} A_{jj}) for j < i.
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
    let jacobi = Preconditioner::jacobi(&a).unwrap();

    let unprecond = Method::Cg.solve_with_operator(&a, &b, None, None).unwrap();
    let jacobi_run = Method::Cg
        .solve_with_operator(&a, &b, None, Some(&jacobi))
        .unwrap();
    let fsai_run = Method::Cg
        .solve_with_operator(&a, &b, None, Some(&fsai))
        .unwrap();
    let exact = direct::solve(&a, &b).unwrap();

    assert_close(&fsai_run.x, &exact, 1e-8, "FSAI CG solution");
    assert!(
        fsai_run.iterations < jacobi_run.iterations && fsai_run.iterations < unprecond.iterations,
        "FSAI iterations ({}) should beat Jacobi ({}) and unpreconditioned CG ({})",
        fsai_run.iterations,
        jacobi_run.iterations,
        unprecond.iterations
    );

    // Validation refusals: non-lower row <= col, non-positive scale, non-finite log_diag, asymmetric matrix.
    assert!(matches!(
        FsaiPreconditioner::from_log_diagonal_and_lower(
            vec![1.0, 1.0],
            &[0.0, 0.0],
            &[0],
            &[0],
            &[0.5],
        ),
        Err(PreconditionerError::InvalidFsai { .. })
    ));
    assert!(matches!(
        FsaiPreconditioner::from_log_diagonal_and_lower(vec![1.0, 0.0], &[0.0, 0.0], &[], &[], &[],),
        Err(PreconditionerError::InvalidFsai { .. })
    ));
    assert!(matches!(
        FsaiPreconditioner::from_log_diagonal_and_lower(
            vec![1.0, 1.0],
            &[0.0, f64::NAN],
            &[],
            &[],
            &[],
        ),
        Err(PreconditionerError::InvalidFsai { .. })
    ));
    let (asym, _) = super::nonsymmetric_system(6);
    assert!(matches!(
        FsaiPreconditioner::from_matrix_factors(&asym, &[0.0; 6], &[0.0; 5]),
        Err(PreconditionerError::InvalidFsai { .. })
    ));
}
