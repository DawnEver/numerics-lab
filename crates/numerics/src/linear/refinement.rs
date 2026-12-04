//! Iterative refinement policies on one issued sparse factor.

use crate::linear::direct::DirectFactorization;
use crate::sparse::Csr;

const BACKWARD_STEPS: usize = 3;
const BACKWARD_RESIDUAL: f64 = 1e-6;
const BACKWARD_MOVE: f64 = 1e-6;
const DIAGNOSTIC_STEPS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub enum Criterion {
    BackwardError,
    StepSize {
        max_steps: usize,
        step_rtol: f64,
        residual_rtol: f64,
    },
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

fn defect(a: &Csr, b: &[f64], x: &[f64]) -> Result<Vec<f64>, String> {
    Ok(a.matvec(x)
        .map_err(|e| e.to_string())?
        .into_iter()
        .zip(b)
        .map(|(ax, b)| b - ax)
        .collect())
}

fn score(a: &Csr, b: &[f64], x: &[f64], r: &[f64]) -> f64 {
    a.indptr()
        .windows(2)
        .enumerate()
        .map(|(i, offsets)| {
            let mut magnitude = 0.0;
            for p in offsets[0] as usize..offsets[1] as usize {
                magnitude += a.values()[p].abs() * x[a.indices()[p] as usize].abs();
            }
            magnitude += b[i].abs();
            if magnitude != 0.0 {
                r[i].abs() / magnitude
            } else if r[i] != 0.0 {
                f64::INFINITY
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max)
}

fn relative_residual(b: &[f64], r: &[f64]) -> f64 {
    let scale = norm(b);
    if scale == 0.0 {
        0.0
    } else {
        norm(r) / scale
    }
}

fn corrected(x: &[f64], dx: &[f64]) -> Vec<f64> {
    x.iter().zip(dx).map(|(x, dx)| x + dx).collect()
}

#[allow(clippy::many_single_char_names)]
fn backward(
    a: &Csr,
    b: &[f64],
    mut x: Vec<f64>,
    solve: impl Fn(&[f64]) -> Result<Vec<f64>, String>,
) -> Result<Vec<f64>, String> {
    let n = x.len();
    if !finite(&x) {
        return Err(format!(
            "backward-error refinement: the owned factor returned a non-finite answer on n={n}"
        ));
    }
    let mut r = defect(a, b, &x)?;
    let mut best = score(a, b, &x, &r);
    for _ in 0..BACKWARD_STEPS {
        if !r.iter().any(|v| v.abs() >= f64::MIN_POSITIVE) {
            break;
        }
        let candidate = corrected(&x, &solve(&r)?);
        if !finite(&candidate) {
            break;
        }
        let next = defect(a, b, &candidate)?;
        let candidate_score = score(a, b, &candidate, &next);
        if candidate_score >= best {
            break;
        }
        (x, r, best) = (candidate, next, candidate_score);
    }
    let residual = relative_residual(b, &r);
    if residual <= BACKWARD_RESIDUAL {
        return Ok(x);
    }
    let mut moves = Vec::new();
    let mut trial = x.clone();
    for _ in 0..DIAGNOSTIC_STEPS {
        let step = solve(&defect(a, b, &trial)?)?;
        trial = corrected(&trial, &step);
        let scale = norm(&trial);
        if !finite(&trial) || scale == 0.0 {
            break;
        }
        moves.push(norm(&step) / scale);
    }
    if moves.first().is_some_and(|&v| v <= BACKWARD_MOVE) {
        return Ok(x);
    }
    let shown = if moves.is_empty() {
        "unavailable".to_owned()
    } else {
        moves
            .iter()
            .map(|v| format!("{v:.3e}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(format!("backward-error refinement did not solve the n={n} operator on its owned factor: relative residual +        {residual:.3e} (bar {BACKWARD_RESIDUAL}) and further steps move the answer by [{shown}] of its norm +        (bar {BACKWARD_MOVE}) -- a stalling trajectory is a singular / rank-deficient operator, +        a collapsing one is a factor too inaccurate for this conditioning"))
}

fn step_size(
    a: &Csr,
    b: &[f64],
    mut x: Vec<f64>,
    solve: impl Fn(&[f64]) -> Result<Vec<f64>, String>,
    max_steps: usize,
    step_rtol: f64,
    residual_rtol: f64,
) -> Result<Vec<f64>, String> {
    for _ in 0..max_steps {
        if !finite(&x) {
            break;
        }
        let step = solve(&defect(a, b, &x)?)?;
        x = corrected(&x, &step);
        if norm(&step) <= step_rtol * norm(&x) {
            break;
        }
    }
    let residual = relative_residual(b, &defect(a, b, &x)?);
    if !finite(&x) || residual > residual_rtol {
        return Err(format!("step-size refinement did not solve the n={} operator: relative residual +            {residual:.3e} after at most {max_steps} steps on one factor (bar {residual_rtol}) -- +            the operator is singular", x.len()));
    }
    Ok(x)
}

/// Refine columns independently on the held factor and its original CSR.
///
/// # Errors
/// Mismatched or non-finite loads, a failed back-substitution, or a criterion refusal.
pub fn refine_columns(
    a: &Csr,
    factor: &DirectFactorization,
    loads: &[f64],
    cols: usize,
    criterion: Criterion,
) -> Result<Vec<f64>, String> {
    let n = a.shape().0;
    if n == 0 || n.checked_mul(cols) != Some(loads.len()) || !finite(loads) {
        return Err("factored refinement needs matching finite right-hand-side columns".into());
    }
    let solve = |b: &[f64]| {
        let mut x = b.to_vec();
        factor
            .solve_in_place(&mut x, 1)
            .map_err(|e| format!("owned factor back-substitution: {e:?}"))?;
        Ok::<_, String>(x)
    };
    let mut result = Vec::with_capacity(loads.len());
    for b in loads.chunks_exact(n) {
        let initial = solve(b)?;
        let refined = match criterion {
            Criterion::BackwardError => backward(a, b, initial, solve)?,
            Criterion::StepSize {
                max_steps,
                step_rtol,
                residual_rtol,
            } => step_size(a, b, initial, solve, max_steps, step_rtol, residual_rtol)?,
        };
        result.extend(refined);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::Coo;
    use std::cell::Cell;

    fn identity() -> Csr {
        Coo::from_triplets(1, 1, vec![0], vec![0], vec![1.])
            .unwrap()
            .to_csr()
            .unwrap()
    }

    #[test]
    fn a_backward_refusal_reports_four_more_moves_on_the_same_answer_path() {
        let a = identity();
        let calls = Cell::new(0);
        let err = backward(&a, &[1.], vec![2.], |r| {
            calls.set(calls.get() + 1);
            Ok(vec![r[0] / 2.])
        })
        .unwrap_err();
        assert_eq!(calls.get(), 7);
        assert!(err.contains("owned factor"));
        assert!(err.contains("1.250e-1"));
        assert!(
            err.contains("[5.882e-2, 3.030e-2, 1.538e-2, 7.752e-3]"),
            "{err}"
        );
    }

    #[test]
    fn the_backward_move_verdict_is_not_the_step_size_residual_verdict() {
        let a = identity();
        let correction = |r: &[f64]| Ok(vec![r[0] * 1e-8]);
        assert!(backward(&a, &[1.], vec![2.], correction).is_ok());
        assert!(step_size(&a, &[1.], vec![2.], correction, 8, 1e-10, 1e-6).is_err());
    }

    #[test]
    fn a_held_factor_serves_independent_signed_load_columns() {
        let a = Coo::from_triplets(
            2,
            2,
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![4., 1., 1., 3.],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let mut factor = DirectFactorization::new(&a).unwrap();
        factor.refactor(&a).unwrap();
        for criterion in [
            Criterion::BackwardError,
            Criterion::StepSize {
                max_steps: 8,
                step_rtol: 1e-10,
                residual_rtol: 1e-6,
            },
        ] {
            let x = refine_columns(&a, &factor, &[2., -5., -9., 6.], 2, criterion).unwrap();
            for (actual, expected) in x.iter().zip([1., -2., -3., 3.]) {
                assert!((actual - expected).abs() < 1e-14);
            }
        }
    }

    #[test]
    #[allow(clippy::many_single_char_names)]
    fn refinement_drives_an_ill_conditioned_hilbert_residual_to_machine_precision() {
        // Hilbert n=8, cond ~ 1.5e10: the componentwise backward error ends at round-off.
        let n = 8u32;
        let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
        for i in 0..n {
            for j in 0..n {
                rows.push(i);
                cols.push(j);
                vals.push(1.0 / f64::from(i + j + 1));
            }
        }
        let a = Coo::from_triplets(8, 8, rows, cols, vals)
            .unwrap()
            .to_csr()
            .unwrap();
        let b = a.matvec(&[1.0; 8]).unwrap();
        let mut factor = DirectFactorization::new(&a).unwrap();
        factor.refactor(&a).unwrap();
        for criterion in [
            Criterion::BackwardError,
            Criterion::StepSize {
                max_steps: 10,
                step_rtol: 1e-15,
                residual_rtol: 1e-12,
            },
        ] {
            let x = refine_columns(&a, &factor, &b, 1, criterion).unwrap();
            let r = defect(&a, &b, &x).unwrap();
            let backward_error = score(&a, &b, &x, &r);
            assert!(backward_error < 4.0 * f64::EPSILON, "{backward_error:e}");
            assert!(relative_residual(&b, &r) < 1e-14);
        }
    }
}
