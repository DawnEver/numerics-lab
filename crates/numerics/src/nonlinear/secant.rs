//! The secant updates: the one home of every quasi-Newton model here.
//!
//! A secant pair is `s = x_{k+1} - x_k` and `y = g_{k+1} - g_k` (`g` a gradient or a residual).
//!
//! * MATRIX-FREE, for the residual root-finders [`super::BfgsStrategy`] / [`super::LbfgsStrategy`] /
//!   [`super::BroydenStrategy`] and the objective minimizer's [`super::lbfgs::LbfgsMemory`]: [`two_loop`]
//!   applies the BFGS inverse model `H q` over [`SecantPair`]s on top of a caller-supplied `H0` action, and
//!   [`broyden_apply`] applies Broyden's ("good") inverse model as stored rank-1 [`BroydenUpdate`]s. No dense
//!   `H` is ever formed.
//! * DENSE, for the small model a trust-region or SQP strategy keeps: [`bfgs_update`] (direct, with Powell's
//!   damping as an option), [`bfgs_inverse_update`], [`sr1_update`] and [`broyden_inverse_update`], each on a
//!   row-major `n x n` model.
//!
//! Every update keeps its secant equation exactly in exact arithmetic (`H y = s` or `B s = y`), and an
//! update whose denominator fails its skip rule is SKIPPED (`None`), never divided through. A dense update of
//! a symmetric model returns an exactly symmetric one: each entry is formed in one order for `(i, j)` and
//! `(j, i)`.

use std::fmt;

use super::newton::{axpy, dot};

/// A curvature `y . s` (BFGS) or denominator `s . H y` (Broyden) at or below this magnitude carries
/// no information; the pair is skipped, never divided through.
pub const SECANT_FLOOR: f64 = 1e-30;

/// The SR1 skip ratio of Nocedal and Wright (eq. 6.26): skip when
/// `|(y - B s) . s| < SR1_SKIP |s| |y - B s|`.
pub const SR1_SKIP: f64 = 1e-8;

/// One BFGS secant pair with `rho = 1 / (y . s)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecantPair {
    /// The step `x_{k+1} - x_k`.
    pub s: Vec<f64>,
    /// The gradient (or residual) change `g_{k+1} - g_k`.
    pub y: Vec<f64>,
    /// `1 / (y . s)`.
    pub rho: f64,
}

impl SecantPair {
    /// The pair `(s, y)` with its `rho`, or `None` when `|y . s| <= floor` (a non-informative pair).
    #[must_use]
    pub fn new(s: Vec<f64>, y: Vec<f64>, floor: f64) -> Option<Self> {
        let ys = dot(&y, &s);
        (ys.abs() > floor).then(|| Self {
            s,
            y,
            rho: 1.0 / ys,
        })
    }
}

/// `H q` by the L-BFGS two-loop recursion over `pairs` (oldest first), `H0` applied by `apply_h0`.
///
/// Mathematically the dense `H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T` chain from `H0`;
/// BFGS and L-BFGS differ only in how many pairs they keep, so this one body serves both.
///
/// # Errors
/// Whatever `apply_h0` refuses, unchanged.
pub fn two_loop<E>(
    q: &[f64],
    pairs: &[SecantPair],
    apply_h0: impl FnOnce(&[f64]) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    let mut q = q.to_vec();
    let mut alphas = Vec::with_capacity(pairs.len());
    for pair in pairs.iter().rev() {
        let a = pair.rho * dot(&pair.s, &q);
        q = axpy(&q, -a, &pair.y);
        alphas.push(a);
    }
    let mut z = apply_h0(&q)?;
    // `alphas` was pushed newest first, so walking it backwards pairs it with `pairs` oldest first.
    for (pair, a) in pairs.iter().zip(alphas.iter().rev()) {
        let b = pair.rho * dot(&pair.y, &z);
        z = axpy(&z, a - b, &pair.s);
    }
    Ok(z)
}

/// One rank-1 term of Broyden's inverse model: `H <- H + u s^T H`, stored as `(s, u)`.
#[derive(Debug, Clone, PartialEq)]
pub struct BroydenUpdate {
    /// The step the term was formed from.
    pub s: Vec<f64>,
    /// `(s - H y) / (s . H y)`.
    pub u: Vec<f64>,
}

/// Broyden's "good" inverse update from `s` and the current model's `H y`; `None` when
/// `|s . H y| <= floor`. `H+ = H + (s - H y) s^T H / (s^T H y)`, so `H+ y = s`.
#[must_use]
pub fn broyden_update(s: &[f64], h_y: &[f64], floor: f64) -> Option<BroydenUpdate> {
    let denominator = dot(s, h_y);
    (denominator.abs() > floor).then(|| BroydenUpdate {
        s: s.to_vec(),
        u: s.iter()
            .zip(h_y)
            .map(|(a, b)| (a - b) / denominator)
            .collect(),
    })
}

/// Apply the stored updates (oldest first) to `v = H0 r`: the model's `H r`.
#[must_use]
pub fn broyden_apply(v: Vec<f64>, updates: &[BroydenUpdate]) -> Vec<f64> {
    updates
        .iter()
        .fold(v, |v, update| axpy(&v, dot(&update.s, &v), &update.u))
}

// -- The dense models ---------------------------------------------------------------------------

/// A dense update refused its inputs; the message names the input and what to pass instead.
#[derive(Debug, Clone, PartialEq)]
pub enum DenseUpdateError {
    /// The model is not `n x n` for the pair's `n`, or `s` and `y` disagree in length.
    Shape {
        /// What disagrees (`y`, or the model).
        what: &'static str,
        /// The entries the pair's dimension asks for.
        expected: usize,
        /// The entries handed in.
        got: usize,
    },
    /// Powell's damping floor is outside `(0, 1)`.
    DampingFloor(f64),
}

impl fmt::Display for DenseUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape {
                what,
                expected,
                got,
            } => write!(
                f,
                "{what} has {got} entries where the secant pair asks for {expected}: hand an n x n \
                 model and an s and y of length n"
            ),
            Self::DampingFloor(theta) => write!(
                f,
                "Powell's damping floor must lie in (0, 1), got {theta}; 0.2 is Nocedal and \
                 Wright's (Procedure 18.2)"
            ),
        }
    }
}

impl std::error::Error for DenseUpdateError {}

/// The pair's order `n`, after checking `y` and the row-major `n x n` model against `s`.
fn order(model: &[f64], s: &[f64], y: &[f64]) -> Result<usize, DenseUpdateError> {
    let n = s.len();
    if y.len() != n {
        return Err(DenseUpdateError::Shape {
            what: "y",
            expected: n,
            got: y.len(),
        });
    }
    if model.len() != n * n {
        return Err(DenseUpdateError::Shape {
            what: "the model",
            expected: n * n,
            got: model.len(),
        });
    }
    Ok(n)
}

/// `M v` for a row-major `n x n` `M`.
fn times(model: &[f64], v: &[f64]) -> Vec<f64> {
    model.chunks_exact(v.len()).map(|row| dot(row, v)).collect()
}

/// `M_ij + change(i, j)` over a row-major `n x n` `M`.
fn changed(model: &[f64], n: usize, change: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    model
        .iter()
        .enumerate()
        .map(|(k, m)| m + change(k / n, k % n))
        .collect()
}

/// Powell's damped `y` (Nocedal and Wright, Procedure 18.2): `y` itself when `s . y >= theta s . B s`, else
/// `t y + (1 - t) B s` with `t = (1 - theta) s.B s / (s.B s - s.y)`, so the damped curvature is `theta s.B s`.
fn powell_damped(y: &[f64], bs: &[f64], sy: f64, sbs: f64, theta: f64) -> Vec<f64> {
    if sy >= theta * sbs {
        return y.to_vec();
    }
    let t = (1.0 - theta) * sbs / (sbs - sy);
    y.iter()
        .zip(bs)
        .map(|(yi, bi)| t * yi + (1.0 - t) * bi)
        .collect()
}

/// The direct BFGS Hessian update `B - B s s^T B / (s^T B s) + y y^T / (y^T s)` of a row-major `n x n` `B`.
///
/// SKIPPED (`None`) unless both `y . s` and `s . B s` exceed `floor` ([`SECANT_FLOOR`] by default): a
/// non-positive curvature would destroy positive definiteness. `powell`, when given, is the floor `theta` in
/// `(0, 1)` of Powell's damping, which replaces `y` so that `s . y >= theta s . B s`: a Lagrangian's pair,
/// whose curvature may be negative, then still updates and keeps `B` positive definite.
///
/// # Errors
/// [`DenseUpdateError`] for a shape that disagrees or a damping floor outside `(0, 1)`.
pub fn bfgs_update(
    b: &[f64],
    s: &[f64],
    y: &[f64],
    floor: f64,
    powell: Option<f64>,
) -> Result<Option<Vec<f64>>, DenseUpdateError> {
    let n = order(b, s, y)?;
    if let Some(theta) = powell {
        if theta.is_nan() || theta <= 0.0 || theta >= 1.0 {
            return Err(DenseUpdateError::DampingFloor(theta));
        }
    }
    let bs = times(b, s);
    let sbs = dot(s, &bs);
    let y = match powell {
        Some(theta) => powell_damped(y, &bs, dot(s, y), sbs, theta),
        None => y.to_vec(),
    };
    let ys = dot(&y, s);
    if ys > floor && sbs > floor {
        return Ok(Some(changed(b, n, |i, j| {
            -(bs[i] * bs[j]) / sbs + y[i] * y[j] / ys
        })));
    }
    Ok(None)
}

/// The inverse BFGS update `(I - rho s y^T) H (I - rho y s^T) + rho s s^T` of a row-major `n x n` `H`.
///
/// SKIPPED (`None`) unless `y . s` exceeds `floor` ([`SECANT_FLOOR`] by default): a non-positive curvature
/// would destroy positive definiteness.
///
/// # Errors
/// [`DenseUpdateError::Shape`].
pub fn bfgs_inverse_update(
    h: &[f64],
    s: &[f64],
    y: &[f64],
    floor: f64,
) -> Result<Option<Vec<f64>>, DenseUpdateError> {
    let n = order(h, s, y)?;
    let ys = dot(y, s);
    if ys > floor {
        let rho = 1.0 / ys;
        let hy = times(h, y);
        let ss = rho * rho * dot(y, &hy) + rho;
        return Ok(Some(changed(h, n, |i, j| {
            -rho * (s[i] * hy[j] + hy[i] * s[j]) + ss * (s[i] * s[j])
        })));
    }
    Ok(None)
}

/// The symmetric rank-1 update `B + (y - B s)(y - B s)^T / ((y - B s)^T s)` of a row-major `n x n` `B`.
///
/// SKIPPED (`None`) when `|(y - B s) . s| < skip |s| |y - B s|` (Nocedal and Wright, eq. 6.26; [`SR1_SKIP`]
/// by default) or the denominator is zero: it is then too small to trust. SR1 does not keep positive
/// definiteness.
///
/// # Errors
/// [`DenseUpdateError::Shape`].
pub fn sr1_update(
    b: &[f64],
    s: &[f64],
    y: &[f64],
    skip: f64,
) -> Result<Option<Vec<f64>>, DenseUpdateError> {
    let n = order(b, s, y)?;
    let bs = times(b, s);
    // `y - B s`: how far the model misses the secant equation.
    let miss: Vec<f64> = y.iter().zip(&bs).map(|(a, c)| a - c).collect();
    let denominator = dot(&miss, s);
    let bar = skip * dot(s, s).sqrt() * dot(&miss, &miss).sqrt();
    if denominator.abs() < bar || denominator == 0.0 {
        return Ok(None);
    }
    Ok(Some(changed(b, n, |i, j| miss[i] * miss[j] / denominator)))
}

/// Broyden's "good" inverse update `H + (s - H y) s^T H / (s^T H y)` of a row-major `n x n` `H`: the dense
/// form of [`broyden_update`].
///
/// SKIPPED (`None`) when `|s . H y| <= floor` ([`SECANT_FLOOR`] by default).
///
/// # Errors
/// [`DenseUpdateError::Shape`].
pub fn broyden_inverse_update(
    h: &[f64],
    s: &[f64],
    y: &[f64],
    floor: f64,
) -> Result<Option<Vec<f64>>, DenseUpdateError> {
    let n = order(h, s, y)?;
    let hy = times(h, y);
    let denominator = dot(s, &hy);
    if denominator.abs() <= floor {
        return Ok(None);
    }
    let lead: Vec<f64> = s.iter().zip(&hy).map(|(a, b)| a - b).collect();
    // `s^T H`, a row.
    let row: Vec<f64> = (0..n)
        .map(|j| (0..n).map(|i| s[i] * h[i * n + j]).sum())
        .collect();
    Ok(Some(changed(h, n, |i, j| lead[i] * row[j] / denominator)))
}

#[cfg(test)]
#[path = "tests/secant.rs"]
mod tests;
