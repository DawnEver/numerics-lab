//! Weakly (staggered) coupled march of a small rigid-body system `M q'' + C q' = f(q, q', t)`.
//!
//! The generalized coordinates `q` of a few moving bodies (angles, translations) obey a small
//! dense second-order ODE whose force `f` comes from an EXPENSIVE outside solve (a field). The
//! march is staggered: each step the caller evaluates the force at the known state `(q_n, v_n,
//! t_n)`, and the mechanical step advances with that force predicted to the integrator's sample
//! time `t_eval` -- the field solve stays outside, one call per step, never iterated.
//!
//! Any second-order [`TimeIntegrator`] drives the step (Newmark, generalized-alpha, ...): its
//! [`super::StepForm`] makes `q'' = alpha2 q + h_ddot` and `q' = alpha1 q + h_dot` at the sample point,
//! so the step is the one small dense solve
//!
//! ```text
//! (alpha2 M + alpha1 C) q_{n+1} = f_pred - M h_ddot - C h_dot
//! ```
//!
//! # Force prediction ([`ForcePrediction`])
//!
//! * [`ForcePrediction::Hold`]: `f_pred = f_n`. The force lags by `O(dt)`, so the march is FIRST
//!   order globally whatever the integrator's own order.
//! * [`ForcePrediction::Linear`]: `f_pred = f_n + (t_eval - t_n)(f_n - f_{n-1})/(t_n - t_{n-1})`,
//!   the extrapolation from the last two supplied forces; the lag drops to `O(dt^2)` and a smooth
//!   force restores SECOND order. The first step has one force only and holds it (a one-off
//!   `O(dt^3)` local error, which does not change the global order).
//!
//! # Constraint elimination
//!
//! Bodies tied by kinematic constraints `q = P q_free + q0` march in the free coordinates with
//! the reduced `M_r = P^T M P`, `C_r = P^T C P`, `f_r = P^T f`; [`congruence`] forms `P^T A P`.

use super::{check_dt, IntegratorError, IntegratorState, TimeIntegrator};
use crate::dense::{CholeskyError, CholeskyOptions, DenseCholesky, DenseLu};
use std::fmt;

/// How the force, evaluated at the known state, is carried to the step's sample time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForcePrediction {
    /// Zeroth order: the force at `t_n` held over the step. Global order 1.
    #[default]
    Hold,
    /// Linear extrapolation from the last two forces. Global order 2 for a smooth force.
    Linear,
}

/// Every way the staggered march refuses.
#[derive(Debug, Clone, PartialEq)]
pub enum StaggeredError {
    /// A matrix whose length is not `n * n`.
    NotSquare {
        what: &'static str,
        len: usize,
        n: usize,
    },
    /// The inertia is not symmetric positive definite.
    InertiaNotSpd(CholeskyError),
    /// The inertia is not symmetric.
    InertiaNotSymmetric { row: usize, col: usize },
    /// A vector of the wrong length.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// A NaN or infinite entry.
    NonFinite { what: &'static str },
    /// A first-order scheme (no `q''` weight) cannot march a second-order system.
    FirstOrderScheme { name: &'static str },
    /// The step matrix `alpha2 M + alpha1 C` has an exactly zero pivot.
    SingularStep { t_eval: f64 },
    /// The integrator refused (non-positive step, missing history, ...).
    Integrator(IntegratorError),
}

impl fmt::Display for StaggeredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { what, len, n } => {
                write!(
                    f,
                    "{what} must be {n} x {n} row-major ({} entries); got {len}",
                    n * n
                )
            }
            Self::InertiaNotSpd(e) => write!(f, "the inertia M must be SPD: {e}"),
            Self::InertiaNotSymmetric { row, col } => {
                write!(
                    f,
                    "the inertia M must be symmetric; M[{row}][{col}] != M[{col}][{row}]"
                )
            }
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => {
                write!(f, "{what} must have length {expected}; got {got}")
            }
            Self::NonFinite { what } => write!(f, "{what} holds a NaN or infinite entry"),
            Self::FirstOrderScheme { name } => write!(
                f,
                "{name} is a first-order scheme (no q'' weight); march M q'' + C q' = f with a \
                 second-order one (newmark, generalized_alpha)"
            ),
            Self::SingularStep { t_eval } => {
                write!(
                    f,
                    "the step matrix alpha2 M + alpha1 C is singular at t = {t_eval}"
                )
            }
            Self::Integrator(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StaggeredError {}

impl From<IntegratorError> for StaggeredError {
    fn from(e: IntegratorError) -> Self {
        Self::Integrator(e)
    }
}

fn check_finite(what: &'static str, x: &[f64]) -> Result<(), StaggeredError> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(StaggeredError::NonFinite { what })
    }
}

fn check_len(what: &'static str, x: &[f64], expected: usize) -> Result<(), StaggeredError> {
    if x.len() == expected {
        Ok(())
    } else {
        Err(StaggeredError::ShapeMismatch {
            what,
            expected,
            got: x.len(),
        })
    }
}

fn mat_vec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
        .collect()
}

/// `P^T A P` for the row-major `n_full x n_free` `p` and `n_full x n_full` `a` -- the reduced
/// inertia/damping of constraint elimination `q = P q_free + q0`.
///
/// # Errors
/// [`StaggeredError::NotSquare`], [`StaggeredError::ShapeMismatch`], [`StaggeredError::NonFinite`].
pub fn congruence(
    p: &[f64],
    n_full: usize,
    n_free: usize,
    a: &[f64],
) -> Result<Vec<f64>, StaggeredError> {
    check_len("P", p, n_full * n_free)?;
    if a.len() != n_full * n_full {
        return Err(StaggeredError::NotSquare {
            what: "A",
            len: a.len(),
            n: n_full,
        });
    }
    check_finite("P", p)?;
    check_finite("A", a)?;
    let mut out = vec![0.0; n_free * n_free];
    for r in 0..n_free {
        for c in 0..n_free {
            let mut s = 0.0;
            for i in 0..n_full {
                for j in 0..n_full {
                    s += p[i * n_free + r] * a[i * n_full + j] * p[j * n_free + c];
                }
            }
            out[r * n_free + c] = s;
        }
    }
    Ok(out)
}

/// The staggered marcher's state: the integrator history plus the force history it predicts from.
#[derive(Debug, Clone, PartialEq)]
pub struct StaggeredState {
    /// The integrator history (`q`, `v`, `a`, `t`).
    pub integ: IntegratorState,
    /// The force supplied at the PREVIOUS step and its time (`None` at the start).
    pub previous_force: Option<(f64, Vec<f64>)>,
}

impl StaggeredState {
    /// The coordinates `q_n`.
    #[must_use]
    pub fn q(&self) -> &[f64] {
        self.integ.last_u()
    }
    /// The velocities `q'_n`.
    #[must_use]
    pub fn v(&self) -> &[f64] {
        self.integ.v.as_deref().unwrap_or(&[])
    }
    /// The time `t_n`.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.integ.t
    }
}

/// `M q'' + C q' = f` for a small dense SPD `M`, marched staggered by any second-order integrator.
#[derive(Debug, Clone)]
pub struct StaggeredMarch {
    n: usize,
    m: Vec<f64>,
    c: Vec<f64>,
    m_factor: DenseCholesky,
    prediction: ForcePrediction,
}

impl StaggeredMarch {
    /// Build from the row-major `n x n` inertia `m` and optional damping `c` (`None` = zero).
    ///
    /// # Errors
    /// [`StaggeredError::NotSquare`], [`StaggeredError::NonFinite`],
    /// [`StaggeredError::InertiaNotSymmetric`], [`StaggeredError::InertiaNotSpd`].
    pub fn new(
        n: usize,
        m: Vec<f64>,
        c: Option<Vec<f64>>,
        prediction: ForcePrediction,
    ) -> Result<Self, StaggeredError> {
        let c = c.unwrap_or_else(|| vec![0.0; n * n]);
        for (what, a) in [("M", &m), ("C", &c)] {
            if a.len() != n * n {
                return Err(StaggeredError::NotSquare {
                    what,
                    len: a.len(),
                    n,
                });
            }
            check_finite(what, a)?;
        }
        for i in 0..n {
            for j in 0..i {
                let (upper, lower) = (m[i * n + j], m[j * n + i]);
                if (upper - lower).abs()
                    > 1e-12 * upper.abs().max(lower.abs()).max(f64::MIN_POSITIVE)
                {
                    return Err(StaggeredError::InertiaNotSymmetric { row: i, col: j });
                }
            }
        }
        let m_factor = DenseCholesky::factor(&m, n, CholeskyOptions::default())
            .map_err(StaggeredError::InertiaNotSpd)?;
        Ok(Self {
            n,
            m,
            c,
            m_factor,
            prediction,
        })
    }

    /// The number of coordinates.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The chosen force prediction.
    #[must_use]
    pub fn prediction(&self) -> ForcePrediction {
        self.prediction
    }

    /// Start at `(q0, v0, t0)` with the force `f0` there; the acceleration is the consistent
    /// `a0 = M^-1 (f0 - C v0)`.
    ///
    /// # Errors
    /// [`StaggeredError::ShapeMismatch`], [`StaggeredError::NonFinite`],
    /// [`StaggeredError::FirstOrderScheme`] (detected at the first step), integrator refusals.
    pub fn start(
        &self,
        integ: &dyn TimeIntegrator,
        q0: Vec<f64>,
        v0: Vec<f64>,
        t0: f64,
        f0: &[f64],
    ) -> Result<StaggeredState, StaggeredError> {
        for (what, x) in [("q0", q0.as_slice()), ("v0", &v0), ("f0", f0)] {
            check_len(what, x, self.n)?;
            check_finite(what, x)?;
        }
        if !t0.is_finite() {
            return Err(StaggeredError::NonFinite { what: "t0" });
        }
        let cv = mat_vec(&self.c, self.n, &v0);
        let rhs: Vec<f64> = f0.iter().zip(&cv).map(|(f, c)| f - c).collect();
        let a0 = self.m_factor.solve(&rhs);
        Ok(StaggeredState {
            integ: integ.start(q0, t0, Some(v0), Some(a0))?,
            previous_force: None,
        })
    }

    /// One staggered step of size `dt` from `state`, with `force` the force the caller evaluated
    /// at the state itself (`f(q_n, q'_n, t_n)`, e.g. one field solve).
    ///
    /// # Errors
    /// [`StaggeredError::ShapeMismatch`], [`StaggeredError::NonFinite`],
    /// [`StaggeredError::FirstOrderScheme`], [`StaggeredError::SingularStep`],
    /// [`StaggeredError::Integrator`] (non-positive step among them).
    pub fn step(
        &self,
        integ: &dyn TimeIntegrator,
        state: &StaggeredState,
        dt: f64,
        force: &[f64],
    ) -> Result<StaggeredState, StaggeredError> {
        check_dt(dt)?;
        check_len("force", force, self.n)?;
        check_finite("force", force)?;
        let t_n = state.integ.t;
        let t_new = t_n + dt;
        let form = integ.prepare(&state.integ, dt, t_new)?;
        let (a1, a2) = (form.weights.alpha1.re, form.weights.alpha2.re);
        if a2 == 0.0 {
            return Err(StaggeredError::FirstOrderScheme { name: integ.name() });
        }
        let predicted: Vec<f64> = match (self.prediction, &state.previous_force) {
            (ForcePrediction::Linear, Some((t_prev, f_prev))) if *t_prev < t_n => {
                let s = (form.t_eval - t_n) / (t_n - t_prev);
                force
                    .iter()
                    .zip(f_prev)
                    .map(|(f, p)| f + s * (f - p))
                    .collect()
            }
            _ => force.to_vec(),
        };
        let n = self.n;
        let k: Vec<f64> = self
            .m
            .iter()
            .zip(&self.c)
            .map(|(m, c)| a2 * m + a1 * c)
            .collect();
        let mh = mat_vec(&self.m, n, &form.h_ddot);
        let ch = mat_vec(&self.c, n, &form.h_dot);
        let rhs: Vec<f64> = (0..n).map(|i| predicted[i] - mh[i] - ch[i]).collect();
        let q_new = DenseLu::factor(&k, n)
            .ok_or(StaggeredError::SingularStep {
                t_eval: form.t_eval,
            })?
            .solve(&rhs);
        check_finite("q_{n+1}", &q_new)?;
        Ok(StaggeredState {
            integ: integ.advance(&state.integ, q_new, dt, t_new)?,
            previous_force: Some((t_n, force.to_vec())),
        })
    }

    /// March `steps` steps of size `dt` from `(q0, v0, t0)`, calling `force(q, v, t)` once per
    /// step at the known state (and once at the start). Returns every state, the start first.
    ///
    /// # Errors
    /// As [`Self::start`] and [`Self::step`].
    // The initial condition is taken unpacked so the force at it is evaluated ONCE (an expensive
    // field solve) and shared by `start` and the first step.
    #[allow(clippy::too_many_arguments)]
    pub fn march(
        &self,
        integ: &dyn TimeIntegrator,
        q0: Vec<f64>,
        v0: Vec<f64>,
        t0: f64,
        dt: f64,
        steps: usize,
        mut force: impl FnMut(&[f64], &[f64], f64) -> Vec<f64>,
    ) -> Result<Vec<StaggeredState>, StaggeredError> {
        let mut f = force(&q0, &v0, t0);
        let first = self.start(integ, q0, v0, t0, &f)?;
        let mut states = Vec::with_capacity(steps + 1);
        states.push(first);
        for _ in 0..steps {
            let next = self.step(integ, &states[states.len() - 1], dt, &f)?;
            f = force(next.q(), next.v(), next.t());
            states.push(next);
        }
        Ok(states)
    }
}

#[cfg(test)]
mod tests;
