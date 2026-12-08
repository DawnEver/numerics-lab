//! Iterative refinement on ONE held factor, stopped by a selectable criterion.
//!
//! The factor may be of the operator itself or of a nearby one (an earlier step's, a cheaper approximation);
//! every defect `b - A x` is measured against the operator `A` given beside it, so refinement converges to `A`'s
//! solution whenever the factor contracts the error. No refusal ever re-factorizes: its diagnostics are measured
//! on the held factor, which is the point of holding one.
//!
//! Two criteria, both kept ([`RefinementCriterion`]):
//!
//! * [`RefinementCriterion::BackwardError`]: a step is kept only while it LOWERS the componentwise backward error
//!   `max_i |r_i| / (|A| |x| + |b|)_i`, at most `max_steps` times. A relative residual past `residual_rtol` is then
//!   refused unless a further step would move the answer by at most `move_rtol` of it (a converged answer of an
//!   operator whose residual cannot be lowered); the refusal reports `diagnostic_steps` further moves, whose
//!   trajectory tells a singular operator (stalling) from a factor too inaccurate for the conditioning
//!   (collapsing).
//! * [`RefinementCriterion::StepSize`]: refine until a step moves the answer by at most `step_rtol` of it (at most
//!   `max_steps` steps), then refuse a relative residual past `residual_rtol`.

use super::direct::{DirectFactorization, DirectFailure};
use crate::sparse::{Csr, Scalar, SparseError};
use std::fmt;

/// The backward-error criterion's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackwardErrorOptions {
    /// At most this many kept steps.
    pub max_steps: usize,
    /// The relative residual `||b - A x|| / ||b||` accepted without a move test.
    pub residual_rtol: f64,
    /// A residual past its bar is still accepted when the next step moves the answer by at most this fraction.
    pub move_rtol: f64,
    /// How many further moves a refusal measures and reports.
    pub diagnostic_steps: usize,
}

impl Default for BackwardErrorOptions {
    fn default() -> Self {
        Self {
            max_steps: 3,
            residual_rtol: 1e-6,
            move_rtol: 1e-6,
            diagnostic_steps: 4,
        }
    }
}

/// The step-size criterion's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepSizeOptions {
    /// At most this many steps.
    pub max_steps: usize,
    /// Stop once a step moves the answer by at most this fraction of its norm.
    pub step_rtol: f64,
    /// Refuse a final relative residual past this.
    pub residual_rtol: f64,
}

impl Default for StepSizeOptions {
    fn default() -> Self {
        Self {
            max_steps: 8,
            step_rtol: 1e-10,
            residual_rtol: 1e-6,
        }
    }
}

/// When refinement stops, and what it accepts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefinementCriterion {
    /// Keep a step only while it lowers the componentwise backward error.
    BackwardError(BackwardErrorOptions),
    /// Step until the correction is small, then judge the residual.
    StepSize(StepSizeOptions),
}

/// Why refinement refused.
#[derive(Debug, Clone, PartialEq)]
pub enum RefinementError {
    /// The loads do not tile into columns of the operator's order, or the operator is not square.
    Shape(SparseError),
    /// A load entry is a NaN or an infinity.
    NonFiniteLoad,
    /// The held factor refused a back-substitution.
    Factor(DirectFailure),
    /// The held factor's first answer is not finite.
    NonFiniteAnswer {
        /// The order of the system.
        n: usize,
    },
    /// The backward-error criterion did not reach its residual bar and further steps still move the answer.
    BackwardError {
        /// The order of the system.
        n: usize,
        /// The relative residual reached.
        residual: f64,
        /// Its bar.
        residual_rtol: f64,
        /// The relative moves of the diagnostic steps.
        moves: Vec<f64>,
        /// Their bar.
        move_rtol: f64,
    },
    /// The step-size criterion ended with a residual past its bar (or a non-finite answer: residual NaN).
    StepSize {
        /// The order of the system.
        n: usize,
        /// The relative residual reached.
        residual: f64,
        /// Its bar.
        residual_rtol: f64,
        /// The step cap.
        max_steps: usize,
    },
}

impl fmt::Display for RefinementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(e) => write!(f, "factored refinement: {e}"),
            Self::NonFiniteLoad => write!(f, "factored refinement needs finite loads"),
            Self::Factor(e) => write!(f, "the held factor refused a back-substitution: {e:?}"),
            Self::NonFiniteAnswer { n } => write!(
                f,
                "backward-error refinement: the held factor returned a non-finite answer on n={n}"
            ),
            Self::BackwardError {
                n,
                residual,
                residual_rtol,
                moves,
                move_rtol,
            } => {
                let shown = if moves.is_empty() {
                    "unavailable".to_owned()
                } else {
                    moves
                        .iter()
                        .map(|v| format!("{v:.3e}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                write!(
                    f,
                    "backward-error refinement did not solve the n={n} operator on its held factor: relative \
                     residual {residual:.3e} (bar {residual_rtol}) and further steps move the answer by [{shown}] \
                     of its norm (bar {move_rtol}) -- a stalling trajectory is a singular / rank-deficient \
                     operator, a collapsing one is a factor too inaccurate for this conditioning"
                )
            }
            Self::StepSize {
                n,
                residual,
                residual_rtol,
                max_steps,
            } => write!(
                f,
                "step-size refinement did not solve the n={n} operator: relative residual {residual:.3e} after \
                 at most {max_steps} steps on one factor (bar {residual_rtol}) -- the operator is singular, or the \
                 factor does not contract the error"
            ),
        }
    }
}

impl std::error::Error for RefinementError {}

impl From<SparseError> for RefinementError {
    fn from(e: SparseError) -> Self {
        Self::Shape(e)
    }
}

fn norm<T: Scalar>(x: &[T]) -> f64 {
    x.iter().map(|v| v.modulus().powi(2)).sum::<f64>().sqrt()
}

fn finite<T: Scalar>(x: &[T]) -> bool {
    x.iter().all(|v| v.is_finite())
}

fn defect<T: Scalar>(a: &Csr<T>, b: &[T], x: &[T]) -> Result<Vec<T>, RefinementError> {
    Ok(a.matvec(x)?
        .into_iter()
        .zip(b)
        .map(|(ax, &b)| b - ax)
        .collect())
}

/// `max_i |r_i| / (|A| |x| + |b|)_i`, the componentwise backward error of `x` (Oettli-Prager).
#[allow(clippy::float_cmp)] // an exactly zero row magnitude is the one case a ratio cannot express
fn backward_error<T: Scalar>(a: &Csr<T>, b: &[T], x: &[T], r: &[T]) -> f64 {
    a.indptr()
        .windows(2)
        .enumerate()
        .map(|(i, bounds)| {
            let magnitude = (bounds[0] as usize..bounds[1] as usize)
                .map(|p| a.values()[p].modulus() * x[a.indices()[p] as usize].modulus())
                .sum::<f64>()
                + b[i].modulus();
            let ri = r[i].modulus();
            if magnitude != 0.0 {
                ri / magnitude
            } else if ri != 0.0 {
                f64::INFINITY
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max)
}

fn relative_residual<T: Scalar>(b: &[T], r: &[T]) -> f64 {
    let scale = norm(b);
    if scale == 0.0 {
        0.0
    } else {
        norm(r) / scale
    }
}

fn corrected<T: Scalar>(x: &[T], dx: &[T]) -> Vec<T> {
    x.iter().zip(dx).map(|(&x, &dx)| x + dx).collect()
}

#[allow(clippy::many_single_char_names)] // a, b, x, r, n: the textbook names of A x = b
fn backward<T: Scalar>(
    a: &Csr<T>,
    b: &[T],
    mut x: Vec<T>,
    solve: impl Fn(&[T]) -> Result<Vec<T>, RefinementError>,
    opts: &BackwardErrorOptions,
) -> Result<Vec<T>, RefinementError> {
    let n = x.len();
    if !finite(&x) {
        return Err(RefinementError::NonFiniteAnswer { n });
    }
    let mut r = defect(a, b, &x)?;
    let mut best = backward_error(a, b, &x, &r);
    for _ in 0..opts.max_steps {
        if !r.iter().any(|v| v.modulus() >= f64::MIN_POSITIVE) {
            break;
        }
        let candidate = corrected(&x, &solve(&r)?);
        if !finite(&candidate) {
            break;
        }
        let next = defect(a, b, &candidate)?;
        let score = backward_error(a, b, &candidate, &next);
        if score >= best {
            break;
        }
        (x, r, best) = (candidate, next, score);
    }
    let residual = relative_residual(b, &r);
    if residual <= opts.residual_rtol {
        return Ok(x);
    }
    let mut moves = Vec::new();
    let mut trial = x.clone();
    for _ in 0..opts.diagnostic_steps {
        let step = solve(&defect(a, b, &trial)?)?;
        trial = corrected(&trial, &step);
        let scale = norm(&trial);
        if !finite(&trial) || scale == 0.0 {
            break;
        }
        moves.push(norm(&step) / scale);
    }
    if moves.first().is_some_and(|&v| v <= opts.move_rtol) {
        return Ok(x);
    }
    Err(RefinementError::BackwardError {
        n,
        residual,
        residual_rtol: opts.residual_rtol,
        moves,
        move_rtol: opts.move_rtol,
    })
}

fn step_size<T: Scalar>(
    a: &Csr<T>,
    b: &[T],
    mut x: Vec<T>,
    solve: impl Fn(&[T]) -> Result<Vec<T>, RefinementError>,
    opts: &StepSizeOptions,
) -> Result<Vec<T>, RefinementError> {
    for _ in 0..opts.max_steps {
        if !finite(&x) {
            break;
        }
        let step = solve(&defect(a, b, &x)?)?;
        x = corrected(&x, &step);
        if norm(&step) <= opts.step_rtol * norm(&x) {
            break;
        }
    }
    let residual = if finite(&x) {
        relative_residual(b, &defect(a, b, &x)?)
    } else {
        f64::NAN
    };
    // Not `>`: a NaN residual is unordered and must be refused.
    if residual <= opts.residual_rtol {
        Ok(x)
    } else {
        Err(RefinementError::StepSize {
            n: x.len(),
            residual,
            residual_rtol: opts.residual_rtol,
            max_steps: opts.max_steps,
        })
    }
}

/// Solve every load column against `a` on the held `factor`, refining each independently under `criterion`.
///
/// `loads` holds `cols` columns of `a`'s order, column-major; the answer is laid out alike. `factor` must hold a
/// numeric factorization (of `a` or of a nearby operator of the same order).
///
/// # Errors
/// [`RefinementError::Shape`], [`RefinementError::NonFiniteLoad`], [`RefinementError::Factor`], and the
/// criterion's own refusal.
pub fn refine_columns<T: Scalar>(
    a: &Csr<T>,
    factor: &DirectFactorization<T>,
    loads: &[T],
    cols: usize,
    criterion: &RefinementCriterion,
) -> Result<Vec<T>, RefinementError> {
    let (n, n_cols) = a.shape();
    if n != n_cols {
        return Err(SparseError::NotSquare { n_rows: n, n_cols }.into());
    }
    if factor.n() != n || n.checked_mul(cols) != Some(loads.len()) {
        return Err(SparseError::ShapeMismatch {
            expected: factor.n().saturating_mul(cols),
            got: loads.len(),
        }
        .into());
    }
    if !finite(loads) {
        return Err(RefinementError::NonFiniteLoad);
    }
    let solve = |b: &[T]| {
        let mut x = b.to_vec();
        factor
            .solve_in_place(&mut x, 1)
            .map_err(RefinementError::Factor)?;
        Ok(x)
    };
    let mut result = Vec::with_capacity(loads.len());
    for b in loads.chunks_exact(n.max(1)).take(cols) {
        let initial = solve(b)?;
        result.extend(match criterion {
            RefinementCriterion::BackwardError(opts) => backward(a, b, initial, solve, opts)?,
            RefinementCriterion::StepSize(opts) => step_size(a, b, initial, solve, opts)?,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    //! The two criteria's private trajectories, driven by an exact stub correction (the reference values are
    //! closed form: each stub step halves, or barely moves, the error of `1 x = 1`).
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
        let err = backward(
            &a,
            &[1.],
            vec![2.],
            |r| {
                calls.set(calls.get() + 1);
                Ok(vec![r[0] / 2.])
            },
            &BackwardErrorOptions::default(),
        )
        .unwrap_err();
        // 3 kept steps take x = 2 -> 1.5 -> 1.25 -> 1.125; residual 0.125; the moves are 2^-k / x_k.
        assert_eq!(calls.get(), 7);
        let text = err.to_string();
        assert!(
            text.contains("held factor") && text.contains("1.250e-1"),
            "{text}"
        );
        assert!(
            text.contains("[5.882e-2, 3.030e-2, 1.538e-2, 7.752e-3]"),
            "{text}"
        );
    }

    #[test]
    fn the_backward_move_verdict_is_not_the_step_size_residual_verdict() {
        let a = identity();
        let creep = |r: &[f64]| Ok(vec![r[0] * 1e-8]);
        assert!(backward(&a, &[1.], vec![2.], creep, &BackwardErrorOptions::default()).is_ok());
        assert!(step_size(&a, &[1.], vec![2.], creep, &StepSizeOptions::default()).is_err());
    }
}
