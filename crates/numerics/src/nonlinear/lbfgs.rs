//! The unconstrained limited-memory BFGS minimizer on [`LbfgsMemory`] and the strong-Wolfe search.
//!
//! [`minimize`] minimizes a smooth `f` given `fun_and_grad(x) -> (f, grad)`. The direction is the
//! two-loop recursion over the last `memory` secant pairs on `H0 = gamma I` (`gamma = s.y / y.y` of
//! the newest pair); the step is a [`strong_wolfe`] search. A pair whose curvature is not positive
//! is skipped, and a direction that is not descent is replaced by `-grad` (the memory restarts).
//!
//! It stops converged when `|grad|_inf <= rtol |grad(x0)|_inf` ([`Stop::Rtol`]) or `<= atol`
//! ([`Stop::Atol`]), both declared by the caller; otherwise on the iteration budget or when the line
//! search fails, each named in [`Stop`] and never reported as convergence. A step the search returns
//! capped is taken like any other (it satisfies sufficient decrease).
//!
//! [`LbfgsMemory`] is also the pair memory of a bound-constrained (Cauchy point) method, which reads
//! the same model in its compact direct form ([`LbfgsMemory::compact_factors`]).
//! `numerics_lab.minimize.minimize_lbfgs` and `numerics_lab.quasi_newton.LbfgsMemory` are the Python
//! doors.

use std::fmt;

use super::line_search::{strong_wolfe, WolfeControls, WolfeError, WolfeFailure, WolfeStep};
use super::newton::dot;
use super::secant::{two_loop, SecantPair, SECANT_FLOOR};
use crate::dense::DenseLu;

/// A pair is kept only if `s . y > CURVATURE_EPS * y . y` (Byrd, Lu, Nocedal and Zhu 1995): a
/// curvature that is roundoff against `|y|^2` would scale `theta = y.y / s.y` past float range.
pub const CURVATURE_EPS: f64 = f64::EPSILON;

/// A vector's length disagrees with the memory's dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DimensionMismatch {
    /// What was handed in (`s`, `y` or `q`).
    pub what: &'static str,
    /// The length the memory holds its pairs at.
    pub expected: usize,
    /// The length handed in.
    pub got: usize,
}

impl fmt::Display for DimensionMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            what,
            expected,
            got,
        } = self;
        write!(
            f,
            "{what} has {got} entries but the L-BFGS memory holds pairs of {expected}: hand vectors \
             of the memory's dimension, or clear() it before changing the problem"
        )
    }
}

impl std::error::Error for DimensionMismatch {}

/// The compact middle matrix is singular in floating point: its inverse is not a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingularCompactModel {
    /// The middle matrix's order, twice the kept pairs.
    pub order: usize,
    /// Its reciprocal 1-norm condition number (zero when a pivot vanished).
    pub rcond: f64,
}

impl fmt::Display for SingularCompactModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { order, rcond } = self;
        write!(
            f,
            "the compact L-BFGS middle matrix ({order}x{order}) is singular (rcond {rcond:e} below \
             machine epsilon): clear() the memory (a restart, as the reference L-BFGS-B does) and \
             push fresh pairs"
        )
    }
}

impl std::error::Error for SingularCompactModel {}

/// The compact direct form `B = theta I - W M W^T` (Byrd, Nocedal and Schnabel 1994, eq. 3.5).
#[derive(Debug, Clone, PartialEq)]
pub struct CompactFactors {
    /// `1 / gamma`.
    pub theta: f64,
    /// `[Y, theta S]`, row-major `n x 2m`.
    pub w: Vec<f64>,
    /// The inverse middle matrix, row-major `2m x 2m`.
    pub m: Vec<f64>,
    /// The dimension `n`.
    pub n: usize,
    /// `2m`, the columns of `w` (zero for an empty memory).
    pub columns: usize,
}

/// The L-BFGS pair memory: the ONE bookkeeping behind every limited-memory BFGS model here.
///
/// Keeps the last `size` secant pairs (oldest first), SKIPS a pair whose curvature `y . s` is not
/// above [`SECANT_FLOOR`] and `CURVATURE_EPS * y . y`, and scales by `gamma = s.y / y.y` of the newest
/// kept pair (`1` when empty). One model, two forms: [`Self::inverse_apply`] is the two-loop `H q` on
/// `gamma I`; [`Self::compact_factors`] is the direct form with `theta = 1 / gamma`.
#[derive(Debug, Clone)]
pub struct LbfgsMemory {
    size: usize,
    pairs: Vec<SecantPair>,
    gamma: f64,
    dimension: Option<usize>,
}

/// A memory that would hold no pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmptyMemory;

impl fmt::Display for EmptyMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "an L-BFGS memory holds at least one secant pair, got 0: pass memory >= 1 (3 to 20 is \
             usual)",
        )
    }
}

impl std::error::Error for EmptyMemory {}

impl LbfgsMemory {
    /// An empty memory keeping at most `size` pairs.
    ///
    /// # Errors
    /// [`EmptyMemory`] for `size == 0`.
    pub fn new(size: usize) -> Result<Self, EmptyMemory> {
        if size == 0 {
            return Err(EmptyMemory);
        }
        Ok(Self {
            size,
            pairs: Vec::new(),
            gamma: 1.0,
            dimension: None,
        })
    }

    /// The most pairs kept.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The kept pairs, oldest first.
    #[must_use]
    pub fn pairs(&self) -> &[SecantPair] {
        &self.pairs
    }

    /// `s.y / y.y` of the newest kept pair; `1` when empty.
    #[must_use]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The length of the last pair offered (kept or not); it outlives [`Self::clear`].
    #[must_use]
    pub fn dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Keep `(s, y)` if `s.y` clears both [`SECANT_FLOOR`] and `CURVATURE_EPS * y.y`; `true` if kept.
    ///
    /// # Errors
    /// [`DimensionMismatch`] when `y` disagrees with `s`, or `s` with the kept pairs.
    pub fn push(&mut self, s: &[f64], y: &[f64]) -> Result<bool, DimensionMismatch> {
        if y.len() != s.len() {
            return Err(DimensionMismatch {
                what: "y",
                expected: s.len(),
                got: y.len(),
            });
        }
        if let Some(kept) = self.pairs.first() {
            if kept.s.len() != s.len() {
                return Err(DimensionMismatch {
                    what: "s",
                    expected: kept.s.len(),
                    got: s.len(),
                });
            }
        }
        self.dimension = Some(s.len());
        let ys = dot(y, s);
        let yy = dot(y, y);
        if !(ys > SECANT_FLOOR && ys > CURVATURE_EPS * yy) {
            return Ok(false);
        }
        if self.pairs.len() == self.size {
            self.pairs.remove(0);
        }
        self.pairs.push(SecantPair {
            s: s.to_vec(),
            y: y.to_vec(),
            rho: 1.0 / ys,
        });
        self.gamma = ys / yy;
        Ok(true)
    }

    /// Forget every pair (a restart): the model is the identity again.
    pub fn clear(&mut self) {
        self.pairs.clear();
        self.gamma = 1.0;
    }

    /// `H q`: the two-loop recursion over the kept pairs on `H0 = gamma I`.
    ///
    /// # Errors
    /// [`DimensionMismatch`] when `q` disagrees with the kept pairs.
    pub fn inverse_apply(&self, q: &[f64]) -> Result<Vec<f64>, DimensionMismatch> {
        if let Some(kept) = self.pairs.first() {
            if kept.s.len() != q.len() {
                return Err(DimensionMismatch {
                    what: "q",
                    expected: kept.s.len(),
                    got: q.len(),
                });
            }
        }
        let gamma = self.gamma;
        two_loop(q, &self.pairs, |v| {
            Ok::<_, DimensionMismatch>(v.iter().map(|x| gamma * x).collect())
        })
    }

    /// `(theta, W, M)` with `B = theta I - W M W^T`; `W = [Y, theta S]` is `n x 2m`.
    ///
    /// `M` is the inverse of the middle matrix `[[-D, L^T], [L, theta S^T S]]` (`D` the diagonal and
    /// `L` the strict lower triangle of `S^T Y`), one LU factor solved against the identity.
    ///
    /// # Errors
    /// [`SingularCompactModel`] when a pivot vanishes, the inverse is not finite, or the exact
    /// reciprocal 1-norm condition number `1 / (|A|_1 |A^-1|_1)` is below machine epsilon.
    pub fn compact_factors(&self) -> Result<CompactFactors, SingularCompactModel> {
        let theta = 1.0 / self.gamma;
        let pairs = &self.pairs;
        let n = pairs
            .first()
            .map_or(self.dimension.unwrap_or(0), |p| p.s.len());
        let m = pairs.len();
        if m == 0 {
            return Ok(CompactFactors {
                theta,
                w: Vec::new(),
                m: Vec::new(),
                n,
                columns: 0,
            });
        }
        let order = 2 * m;
        let mut middle = vec![0.0; order * order];
        for (i, pi) in pairs.iter().enumerate() {
            for (j, pj) in pairs.iter().enumerate() {
                let sy = dot(&pi.s, &pj.y);
                if i == j {
                    middle[i * order + j] = -sy;
                } else if i > j {
                    // L (lower-left block) and L^T (upper-right block).
                    middle[(m + i) * order + j] = sy;
                    middle[j * order + (m + i)] = sy;
                }
                middle[(m + i) * order + (m + j)] = theta * dot(&pi.s, &pj.s);
            }
        }
        let singular = |rcond: f64| SingularCompactModel { order, rcond };
        let lu = DenseLu::factor(&middle, order).ok_or(singular(0.0))?;
        let mut identity = vec![0.0; order * order];
        for k in 0..order {
            identity[k * order + k] = 1.0;
        }
        let inverse = lu.solve_many(&identity, order);
        if !inverse.iter().all(|v| v.is_finite()) {
            return Err(singular(0.0));
        }
        let rcond = 1.0 / (norm_1(&middle, order) * norm_1(&inverse, order));
        if rcond.is_nan() || rcond < f64::EPSILON {
            return Err(singular(rcond));
        }
        let mut w = vec![0.0; n * order];
        for (k, pair) in pairs.iter().enumerate() {
            for r in 0..n {
                w[r * order + k] = pair.y[r];
                w[r * order + m + k] = theta * pair.s[r];
            }
        }
        Ok(CompactFactors {
            theta,
            w,
            m: inverse,
            n,
            columns: order,
        })
    }
}

/// The 1-norm (largest absolute column sum) of a row-major `n x n` matrix.
fn norm_1(a: &[f64], n: usize) -> f64 {
    (0..n)
        .map(|c| (0..n).map(|r| a[r * n + c].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// The minimizer's memory depth, tolerances and budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Secant pairs kept, at least one.
    pub memory: usize,
    /// Converged at `|grad|_inf <= rtol |grad(x0)|_inf`.
    pub rtol: f64,
    /// Converged at `|grad|_inf <= atol`.
    pub atol: f64,
    /// The most accepted steps.
    pub max_iterations: usize,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            memory: 10,
            rtol: 1e-8,
            atol: 0.0,
            max_iterations: 1000,
        }
    }
}

/// Why the descent stopped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stop {
    /// `|grad|_inf <= rtol |grad(x0)|_inf`.
    Rtol,
    /// `|grad|_inf <= atol`.
    Atol,
    /// The iteration budget ran out short of either bar.
    IterationLimit,
    /// The strong-Wolfe search found no step from the last point.
    LineSearchFailed(WolfeFailure),
}

impl Stop {
    /// Whether the stop is convergence.
    #[must_use]
    pub fn converged(self) -> bool {
        matches!(self, Self::Rtol | Self::Atol)
    }

    /// The stop's one-word name: `rtol`, `atol`, `max_iter` or `line search failed`.
    #[must_use]
    pub fn reason(self) -> &'static str {
        match self {
            Self::Rtol => "rtol",
            Self::Atol => "atol",
            Self::IterationLimit => "max_iter",
            Self::LineSearchFailed(_) => "line search failed",
        }
    }
}

/// Where the descent stopped, `f` and its gradient there, the work spent, and why it stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// The last accepted point.
    pub point: Vec<f64>,
    /// `f` there.
    pub value: f64,
    /// The gradient there.
    pub gradient: Vec<f64>,
    /// Accepted steps.
    pub iterations: usize,
    /// `fun_and_grad` calls.
    pub evaluations: usize,
    /// Why it stopped.
    pub stop: Stop,
}

/// A refused request, or the caller's evaluation failing or answering in the wrong shape.
#[derive(Debug)]
pub enum Error<E> {
    /// The memory depth is zero.
    EmptyMemory(EmptyMemory),
    /// `rtol` and `atol` are not both `>= 0` with at least one `> 0`.
    InvalidTolerances {
        /// The relative tolerance passed.
        rtol: f64,
        /// The absolute tolerance passed.
        atol: f64,
    },
    /// `fun_and_grad` refused a point.
    Evaluation(E),
    /// The gradient's length is not the point's.
    WrongShape {
        /// The point's length.
        expected: usize,
        /// The gradient's length.
        got: usize,
    },
}

impl<E: fmt::Display> fmt::Display for Error<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMemory(empty) => empty.fmt(f),
            Self::InvalidTolerances { rtol, atol } => write!(
                f,
                "rtol and atol are >= 0 and at least one is > 0, got rtol={rtol:?} atol={atol:?}: \
                 declare the gradient bar the result must meet"
            ),
            Self::Evaluation(source) => write!(f, "fun_and_grad refused a point: {source}"),
            Self::WrongShape { expected, got } => write!(
                f,
                "fun_and_grad returned a gradient of {got} entries for a point of {expected}: \
                 return one partial derivative per coordinate"
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(source) => Some(source),
            _ => None,
        }
    }
}

/// `max_i |v_i|`, NaN when any entry is NaN, `0` for an empty vector.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |worst: f64, x| {
        if worst.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            worst.max(x.abs())
        }
    })
}

/// The accepted point and gradient of one strong-Wolfe search along `d` from `x`, and the calls spent.
type Searched<E> = (
    Result<(WolfeStep, Vec<f64>, Vec<f64>), WolfeError<Error<E>>>,
    usize,
);

/// One strong-Wolfe search along `d` from `x` (`f` and `slope` there), first trial `first`.
fn search_along<E>(
    x: &[f64],
    d: &[f64],
    (f, slope, first): (f64, f64, f64),
    evaluate: &mut impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), Error<E>>,
) -> Searched<E> {
    // The search returns the last trial it evaluated, so the newest one is the accepted point.
    let mut newest: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut calls = 0;
    let searched = strong_wolfe(
        |a| {
            let trial: Vec<f64> = x.iter().zip(d).map(|(xi, di)| xi + a * di).collect();
            calls += 1;
            let (value, gradient) = evaluate(&trial)?;
            let along = dot(&gradient, d);
            newest = Some((trial, gradient));
            Ok((value, along))
        },
        f,
        slope,
        WolfeControls {
            step: first,
            ..WolfeControls::default()
        },
    );
    let accepted = searched.map(|step| {
        let (point, gradient) = newest.expect("an accepted step was evaluated");
        (step, point, gradient)
    });
    (accepted, calls)
}

/// Minimize `f` from `point`; see the module documentation for the stop rules.
///
/// `fun_and_grad` is called once at `point` and once per line-search trial; a non-finite value
/// there is not refused (the search rejects such a trial), only a gradient of the wrong length is.
///
/// # Errors
/// Refuses an empty memory and tolerances that declare no bar; passes on `fun_and_grad`'s own
/// refusal and refuses a gradient of the wrong length.
///
/// # Panics
/// Never: every vector handed to the memory has the point's length, checked at each evaluation.
// The textbook notation: x, f, g, d, s, y.
#[allow(clippy::many_single_char_names)]
pub fn minimize<E>(
    point: Vec<f64>,
    controls: Controls,
    mut fun_and_grad: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
) -> Result<Solution, Error<E>> {
    let Controls {
        memory,
        rtol,
        atol,
        max_iterations,
    } = controls;
    let mut model = LbfgsMemory::new(memory).map_err(Error::EmptyMemory)?;
    if !(rtol >= 0.0 && atol >= 0.0) || (rtol == 0.0 && atol == 0.0) {
        return Err(Error::InvalidTolerances { rtol, atol });
    }
    let n = point.len();
    let mut evaluate = |x: &[f64]| -> Result<(f64, Vec<f64>), Error<E>> {
        let (value, gradient) = fun_and_grad(x).map_err(Error::Evaluation)?;
        if gradient.len() != n {
            return Err(Error::WrongShape {
                expected: n,
                got: gradient.len(),
            });
        }
        Ok((value, gradient))
    };
    let mut x = point;
    let (mut f, mut g) = evaluate(&x)?;
    let mut evaluations = 1;
    let bar_relative = rtol * max_abs(&g);
    let solution = |x, f, g, iterations, evaluations, stop| Solution {
        point: x,
        value: f,
        gradient: g,
        iterations,
        evaluations,
        stop,
    };

    for iteration in 0..max_iterations {
        let worst = max_abs(&g);
        if worst <= bar_relative {
            return Ok(solution(x, f, g, iteration, evaluations, Stop::Rtol));
        }
        if worst <= atol {
            return Ok(solution(x, f, g, iteration, evaluations, Stop::Atol));
        }
        let h_g = model
            .inverse_apply(&g)
            .expect("the gradient has the memory's dimension");
        let mut d: Vec<f64> = h_g.iter().map(|v| -v).collect();
        let mut slope = dot(&g, &d);
        if slope >= 0.0 || slope.is_nan() {
            model.clear();
            d = g.iter().map(|v| -v).collect();
            slope = -dot(&g, &g);
        }
        let first = if model.pairs().is_empty() && 1.0 / worst < 1.0 {
            1.0 / worst
        } else {
            1.0
        };
        let (searched, calls) = search_along(&x, &d, (f, slope, first), &mut evaluate);
        evaluations += calls;
        let (step, x_new, g_new) = match searched {
            Ok(accepted) => accepted,
            Err(WolfeError::Failed(failure)) => {
                let stop = Stop::LineSearchFailed(failure);
                return Ok(solution(x, f, g, iteration, evaluations, stop));
            }
            Err(WolfeError::Evaluation(error)) => return Err(error),
            Err(WolfeError::InvalidConstants { .. }) => {
                unreachable!("the default Wolfe constants satisfy 0 < c1 < c2 < 1")
            }
        };
        let s: Vec<f64> = d.iter().map(|di| step.step * di).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        model
            .push(&s, &y)
            .expect("the step and the gradient change have the point's dimension");
        x = x_new;
        f = step.phi;
        g = g_new;
    }
    let worst = max_abs(&g);
    let stop = if worst <= bar_relative {
        Stop::Rtol
    } else if worst <= atol {
        Stop::Atol
    } else {
        Stop::IterationLimit
    };
    Ok(solution(x, f, g, max_iterations, evaluations, stop))
}

#[cfg(test)]
#[path = "tests/lbfgs.rs"]
mod tests;
