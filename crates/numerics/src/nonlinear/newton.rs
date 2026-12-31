//! Newton-family, quasi-Newton and continuation iteration strategies.

#[cfg(feature = "threaded")]
use crate::linear::{
    solve_krylov_with_named_preconditioner, KrylovOutcome, Method, KRYLOV_ATOL, KRYLOV_RTOL,
};
#[cfg(feature = "threaded")]
use crate::sparse::Csr;

use super::{
    convergence::{Judge, Shown},
    energy_error_pct, increment_ratio, local_change, newton_linear_tolerance, norm,
    stagnation::rounding_floor,
    DampedPicardStrategy, Ending, Factor, IterationResult, IterationStrategy, Judged,
    NonlinearError, NonlinearSystem, Reading, ResultOf, SolveOptions, StateOf, StopReference,
    StopRule,
};

/// `a + s * b`, elementwise.
pub(crate) fn axpy(a: &[f64], s: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(p, q)| p + s * q).collect()
}

pub(crate) fn neg(v: &[f64]) -> Vec<f64> {
    v.iter().map(|a| -a).collect()
}

pub(crate) fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(p, q)| p - q).collect()
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

/// Base residual scale fixed at the seed: `||r(x_0)||` under [`StopReference::InitialResidual`],
/// else `max(||r(x_0)||, ||rhs||)` (falling back to `||r(x_0)||` when
/// [`NonlinearSystem::rhs_norm`] is `None`).
fn base_residual_reference<S: NonlinearSystem>(
    system: &mut S,
    state: &StateOf<S>,
    seed_norm: f64,
    mode: StopReference,
) -> Result<f64, NonlinearError> {
    match mode {
        StopReference::InitialResidual => Ok(seed_norm),
        StopReference::RightHandSide | StopReference::BackwardError => {
            Ok(match system.rhs_norm(state)? {
                Some(rhs) => seed_norm.max(rhs),
                None => seed_norm,
            })
        }
    }
}

/// Step-level residual reference scale for `mode`: adds `||K|| * ||x||` under
/// [`StopReference::BackwardError`] and refuses missing/invalid operator norms rather than
/// silently dropping the backward-error scale or letting overflow claim convergence.
fn step_residual_reference<S: NonlinearSystem>(
    name: &'static str,
    system: &mut S,
    x: &[f64],
    state: &StateOf<S>,
    base_reference: f64,
    mode: StopReference,
) -> Result<f64, NonlinearError> {
    if mode != StopReference::BackwardError {
        return Ok(base_reference);
    }
    let op_norm = system.operator_norm(state)?.ok_or_else(|| {
        NonlinearError::UnsupportedSystem {
            strategy: name,
            need: "an operator norm ||K|| for StopReference::BackwardError -- implement NonlinearSystem::operator_norm or select StopReference::RightHandSide / StopReference::InitialResidual"
                .to_owned(),
        }
    })?;
    if !op_norm.is_finite() || op_norm < 0.0 {
        return Err(NonlinearError::Equation(format!(
            "operator_norm returned invalid scale {op_norm} (expected finite >= 0)"
        )));
    }
    let kx = op_norm * norm(x);
    if !kx.is_finite() {
        return Err(NonlinearError::Equation(format!(
            "backward-error scale ||K|| * ||x|| overflowed (||K|| = {op_norm})"
        )));
    }
    Ok(base_reference.max(kx))
}

/// Newton-Raphson with a backtracking line search -- THE Newton every family runs.
///
/// `J(x_k) dx = -r(x_k)`, then `x_{k+1} = x_k + lam dx` with the first `lam` in
/// `1, shrink, shrink^2, ...` meeting the Armijo decrease `||r(x + lam dx)|| <= (1 - c lam)
/// ||r(x)||` on the free-DOF residual norm. No accepted `lam` takes the FULL step (plain Newton's
/// move, so the search can only ever help). Convergence is the relative residual
/// `||r(x_k)|| / max(||r(x_0)||, ||rhs||)` AND the increment, both below `rtol_energy_pct / 100`
/// ([`super::has_converged_residual`]), unless [`SolveOptions::convergence`] selects the
/// increment or the residual alone ([`super::ConvergenceMeasure`]); the stagnation watch stays as
/// the floor escape. A system with no tangent is REFUSED ([`NonlinearError::UnsupportedSystem`]) -- the Picard step this used to take
/// ran a different algorithm under Newton's name. Port of the Python `NewtonStrategy` of
/// 2026-09-25; the golden trajectories are regenerated from it.
#[derive(Debug, Clone, Copy)]
pub struct NewtonStrategy {
    pub max_backtracks: usize,
    pub shrink: f64,
    pub armijo: f64,
    /// `None` is full Newton; `Some(k)` HOLDS the tangent for at most `k` iterations (the
    /// modified Newton, `newton-held-factor`, user ruling 2026-09-26). Mirrors the Python field.
    pub refactor_every: Option<usize>,
    /// A held tangent is refreshed for the next iteration when a step contracts the residual by
    /// less than this.
    pub stall_ratio: f64,
    /// `false` searches the step by the Armijo decrease of the residual NORM; `true` by the energy
    /// slope along the step (`newton-directional`, [`super::line_search::directional_line_search`]). Mirrors
    /// the Python `NewtonDirectionalStrategy._search`.
    pub directional: bool,
}

impl Default for NewtonStrategy {
    fn default() -> Self {
        Self {
            max_backtracks: 12,
            shrink: 0.5,
            armijo: 1e-4,
            refactor_every: None,
            stall_ratio: 0.5,
            directional: false,
        }
    }
}

impl NewtonStrategy {
    /// This Newton without its line search: every iteration takes the whole step, whatever the residual does there
    /// (the registry's `newton-full-step` and `newton-held-factor-full-step`). The search asks the norm of ALL rows to
    /// fall, and a norm mixes the units of its rows: one row's rounding can hide the descent of the others and shrink
    /// every step to nothing. It is also what a solver without a line search runs.
    #[must_use]
    pub fn full_step(self) -> Self {
        Self {
            max_backtracks: 0,
            ..self
        }
    }

    /// `searched`, or `whole` where this Newton takes the whole step unsearched.
    fn named(&self, searched: &'static str, whole: &'static str) -> &'static str {
        if self.max_backtracks == 0 && !self.directional {
            whole
        } else {
            searched
        }
    }
}

/// A line-search trial's outcome: `Ok(None)` when the equation reports
/// [`NonlinearError::TrialNotEvaluable`] (kept in `refused` so a search with no evaluable trial
/// refuses with it); every other error propagates.
fn evaluable<T>(
    outcome: Result<T, NonlinearError>,
    refused: &mut Option<NonlinearError>,
) -> Result<Option<T>, NonlinearError> {
    match outcome {
        Ok(v) => Ok(Some(v)),
        Err(e @ NonlinearError::TrialNotEvaluable(_)) => {
            *refused = Some(e);
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// A tangent a held-tangent Newton reuses, and its factor when the system supplies one.
struct HeldTangent<M> {
    matrix: M,
    factor: Option<Factor>,
}

impl<M> HeldTangent<M> {
    /// Hold `matrix`, factorized by the system when `factorize` and the system offers it.
    fn hold<S: NonlinearSystem<Matrix = M>>(
        system: &mut S,
        matrix: M,
        factorize: bool,
    ) -> Result<Self, NonlinearError> {
        let factor = if factorize {
            system.factorize(&matrix)?
        } else {
            None
        };
        Ok(Self { matrix, factor })
    }

    fn solve<S: NonlinearSystem<Matrix = M>>(
        &mut self,
        system: &mut S,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        if let Some(factor) = self.factor.as_mut() {
            factor(rhs)
        } else {
            system.solve_system(&self.matrix, rhs)
        }
    }
}

/// One Armijo search: `(lam, accepted, full-step trial, full-step norm)`.
type Search<S> = (
    f64,
    Option<(Vec<f64>, StateOf<S>, f64)>,
    Option<Vec<f64>>,
    f64,
);

impl NewtonStrategy {
    fn tangent_of<S: NonlinearSystem>(
        name: &'static str,
        system: &mut S,
        x: &[f64],
        state: &StateOf<S>,
    ) -> Result<S::Matrix, NonlinearError> {
        system.tangent(x, state)?.ok_or_else(|| NonlinearError::UnsupportedSystem {
            strategy: name,
            need: "a tangent (the Jacobian of the residual); select a fixed-point strategy by name instead"
                .to_owned(),
        })
    }

    fn search<S: NonlinearSystem>(
        &self,
        system: &mut S,
        x: &[f64],
        dx: &[f64],
        r_norm: f64,
        r: &[f64],
    ) -> Result<Search<S>, NonlinearError> {
        if self.directional {
            return Self::search_directional(system, x, dx, r);
        }
        let mut lam = 1.0_f64;
        let mut full_norm = f64::NAN;
        let mut full_trial: Option<Vec<f64>> = None;
        let mut refused = None;
        for _ in 0..=self.max_backtracks {
            let trial = axpy(x, lam, dx);
            // An unevaluable trial shrinks the step; the "full step" is the longest evaluable one.
            let Some(trial_state) = evaluable(system.assemble(&trial), &mut refused)? else {
                lam *= self.shrink;
                continue;
            };
            let Some(trial_norm) =
                evaluable(system.residual_norm(&trial, &trial_state), &mut refused)?
            else {
                lam *= self.shrink;
                continue;
            };
            if full_trial.is_none() {
                full_trial = Some(trial.clone());
                full_norm = trial_norm;
            }
            if trial_norm.is_finite() && trial_norm <= (1.0 - self.armijo * lam) * r_norm {
                return Ok((
                    lam,
                    Some((trial, trial_state, trial_norm)),
                    full_trial,
                    full_norm,
                ));
            }
            lam *= self.shrink;
        }
        if full_trial.is_none() {
            return Err(refused.expect("no trial was evaluable, so one was refused"));
        }
        Ok((lam, None, full_trial, full_norm))
    }

    /// The energy-slope search: always accepted at the point
    /// [`super::line_search::directional_line_search`] returns, re-assembled there; a search none of whose
    /// trials evaluates refuses with the last [`NonlinearError::TrialNotEvaluable`].
    fn search_directional<S: NonlinearSystem>(
        system: &mut S,
        x: &[f64],
        dx: &[f64],
        r: &[f64],
    ) -> Result<Search<S>, NonlinearError> {
        use super::line_search::{directional_line_search, Ray, DIRECTIONAL_CURVATURE};
        let mut refused = None;
        let point = directional_line_search(
            |p: &[f64]| -> Result<Option<Vec<f64>>, NonlinearError> {
                let Some(state) = evaluable(system.assemble(p), &mut refused)? else {
                    return Ok(None);
                };
                evaluable(system.residual(p, &state), &mut refused)
            },
            Ray::Step { start: x, step: dx },
            r,
            DIRECTIONAL_CURVATURE,
        )?;
        let Some(trial) = point else {
            return Err(refused.unwrap_or_else(|| {
                NonlinearError::TrialNotEvaluable(
                    "no directional trial along the Newton step evaluated".to_owned(),
                )
            }));
        };
        // RE-ASSEMBLED at the returned point: the search's last assembly may be another trial.
        let trial_state = system.assemble(&trial)?;
        let trial_norm = system.residual_norm(&trial, &trial_state)?;
        let denominator = dot(dx, dx);
        let lam = if denominator > 0.0 {
            dot(&sub(&trial, x), dx) / denominator
        } else {
            1.0
        };
        Ok((
            lam,
            Some((trial.clone(), trial_state, trial_norm)),
            Some(trial),
            trial_norm,
        ))
    }

    // A full step is detected by exact equality on purpose; one Newton loop kept whole.
    #[allow(clippy::float_cmp, clippy::too_many_lines)]
    fn drive<S: NonlinearSystem>(
        &self,
        name: &'static str,
        system: &mut S,
        opts: &SolveOptions,
    ) -> Result<ResultOf<S>, NonlinearError> {
        let rtol = opts.rtol_energy_pct;
        let mut x = opts.start(system);
        if opts.max_iter == 0 {
            // NO ITERATION RUNS NO ASSEMBLY, the contract every strategy keeps.
            return Ok(Judge::new(rtol).result(x, None, 0));
        }
        let mut state = system.assemble(&x)?;
        let mut r_norm = system.residual_norm(&x, &state)?;
        let base_reference = base_residual_reference(system, &state, r_norm, opts.stop_reference)?;
        let mut reference = step_residual_reference(
            name,
            system,
            &x,
            &state,
            base_reference,
            opts.stop_reference,
        )?;
        if r_norm == 0.0 || !reference.is_finite() {
            return Ok(IterationResult {
                x,
                state: Some(state),
                iterations: 1,
                ending: if r_norm == 0.0 {
                    Ending::BarMet
                } else {
                    Ending::Unjudged
                },
                last: Some(Reading {
                    judged: Judged::Residual,
                    value: r_norm,
                    bar: rtol / 100.0,
                }),
                floor: None,
            });
        }
        let mut last_energy = Some(state.total_energy);
        // THE TRACE STARTS AT THE SEED (user ruling 2026-10-04): `on_iteration` reports the state an
        // iteration STARTS from, beside the step out of it -- the Python `NewtonStrategy.solve`.
        // `start_err` is that state's own energy change against its predecessor, `inf` for the seed.
        let mut start_err = f64::INFINITY;
        let mut ran = 0;
        let mut judge = Judge::new(rtol);
        let mut held: Option<HeldTangent<S::Matrix>> = None;
        // Only a HELD tangent is worth factorizing once: full Newton solves each tangent once.
        let factorize = self.refactor_every.is_some();
        let mut age = 0_usize;
        let mut factor_stale = false;
        for i in 0..opts.max_iter {
            ran = i + 1;
            let previous_local = system.local_values(&state)?;
            system
                .set_linear_tolerance(reference * newton_linear_tolerance(r_norm / reference)?)?;
            // FULL NEWTON refreshes every iteration; the held (modified) one when its tangent is
            // `k` old or the last step stalled -- the Python `NewtonStrategy.solve`, rule for rule.
            let fresh =
                held.is_none() || self.refactor_every.is_none_or(|k| age >= k) || factor_stale;
            if fresh {
                let jac = Self::tangent_of(name, system, &x, &state)?;
                held = Some(HeldTangent::hold(system, jac, factorize)?);
                age = 0;
            }
            let r = system.residual(&x, &state)?;
            let rhs = neg(&r);
            let dx = held
                .as_mut()
                .expect("refreshed above")
                .solve(system, &rhs)?;
            let x_prev = x.clone();
            let (mut lam, mut accepted, mut full_trial, mut full_norm) =
                self.search(system, &x, &dx, r_norm, &r)?;
            if !(fresh || accepted.is_some() && lam == 1.0) {
                // A held tangent that needs a line search is no longer a Newton model here:
                // refresh and retake the step.
                let jac = Self::tangent_of(name, system, &x, &state)?;
                held = Some(HeldTangent::hold(system, jac, factorize)?);
                age = 0;
                let dx = held
                    .as_mut()
                    .expect("refreshed above")
                    .solve(system, &rhs)?;
                (lam, accepted, full_trial, full_norm) =
                    self.search(system, &x, &dx, r_norm, &r)?;
            }
            age += 1;
            let (next, next_state, next_norm) = if let Some(hit) = accepted {
                hit
            } else {
                // RE-ASSEMBLED at the full step: the last assembly was the smallest trial, and
                // an equation may keep per-element state from its latest assembly.
                lam = 1.0;
                let full = full_trial.expect("the search assembles at least one trial");
                let full_state = system.assemble(&full)?;
                (full, full_state, full_norm)
            };
            // A NaN norm counts as stale: only a norm that compares <= the bar keeps the factor.
            factor_stale = self.refactor_every.is_some()
                && !matches!(
                    next_norm.partial_cmp(&(self.stall_ratio * r_norm)),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                );
            x = next;
            r_norm = next_norm;
            reference = step_residual_reference(
                name,
                system,
                &x,
                &next_state,
                base_reference,
                opts.stop_reference,
            )?;
            let err = energy_error_pct(next_state.total_energy, last_energy);
            last_energy = Some(next_state.total_energy);
            let increment = increment_ratio(&x_prev, &x);
            let current_local = system.local_values(&next_state)?;
            let local =
                if system.is_linear() || previous_local.is_empty() && current_local.is_empty() {
                    None
                } else {
                    Some(local_change(&previous_local, &current_local)?)
                };
            judge.step(&Shown {
                energy_pct: err,
                increment,
                residual: Some((opts.convergence, r_norm / reference)),
                drift: &[(Judged::StateChange, next_state.state_change)],
                local,
                linear: system.is_linear(),
            });
            if judge.may_rest_on_floor() {
                if let Some(floor) = rounding_floor(system, &x, &next_state)? {
                    judge.rest_on_floor(r_norm / reference, floor / reference);
                }
            }
            system.on_iteration(i, &state, start_err, lam, increment);
            state = next_state;
            start_err = err;
            if judge.stops() {
                break;
            }
        }
        Ok(judge.result(x, Some(state), ran))
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for NewtonStrategy {
    fn name(&self) -> &'static str {
        self.named("newton", "newton-full-step")
    }

    fn stop_rule(&self) -> StopRule {
        StopRule::Residual
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        self.drive(IterationStrategy::<S>::name(self), system, opts)
    }
}

/// Newton reusing the cached tangent for `refresh_every` steps.
///
/// A full Newton re-forms and re-factorizes `tangent` every step; the modified Newton holds the
/// Jacobian fixed for `k` residual/solve steps between refreshes, trading quadratic convergence
/// for a much cheaper step. Uses only `tangent` / `residual` / `solve_system`; falls back to a
/// Picard step when `tangent` returns `None`. Converges to the same root as Newton; same
/// delayed-break energy bookkeeping.
///
/// EVERY STEP IS SEARCHED (2026-11-07, as the Python): Armijo backtracking on the RAW residual
/// norm, the full step when nothing is accepted, and a HELD step that needs any search refreshes
/// the tangent and is retaken. A refreshed step used to be trusted unsearched, and from a zero
/// field on a saturating map it diverged where full Newton converged. MANUAL-20260721-419 is the
/// held-step half of the same failure.
///
/// Deliberately the raw residual, not [`NonlinearSystem::residual_norm`]: that hook is
/// scale-RELATIVE, which is exactly blind to this failure mode — once a stale step has pushed `x`
/// far outside the physical range, `g(x)` saturates to a value that no longer scales with `x`, so
/// the RATIO plateaus near a fixed asymptote even as the ABSOLUTE residual keeps growing without
/// bound (measured: a stale sdm step took `||x||` 1.6e3 -> 1.4e8 while the relative residual read
/// a near-constant ~1.0 throughout). The raw norm has no such blind spot. `on_iteration` reports
/// the accepted `lam` as its alpha.
///
/// THE HELD FACTOR: each refreshed tangent is offered to [`NonlinearSystem::factorize`]; a system
/// that returns a factor serves every held step through it, one that does not
/// is solved through `solve_system` each step. Same iterate either way -- the factor buys TIME, not
/// accuracy (the Python caches an `splu` factor for the same reason).
#[derive(Debug, Clone, Copy)]
pub struct ModifiedNewtonStrategy {
    pub refresh_every: usize,
    pub max_backtracks: usize,
    pub shrink: f64,
    pub armijo: f64,
}

impl Default for ModifiedNewtonStrategy {
    fn default() -> Self {
        Self {
            refresh_every: 3,
            max_backtracks: 12,
            shrink: 0.5,
            armijo: 1e-4,
        }
    }
}

impl ModifiedNewtonStrategy {
    /// Armijo backtracking on the RAW residual norm: `(accepted, lam, trial)`, where `trial` is
    /// the full step when no `lam` is accepted (mirrors the Python `_search`).
    fn search<S: NonlinearSystem>(
        &self,
        system: &mut S,
        x: &[f64],
        dx: &[f64],
        r0: f64,
    ) -> Result<(bool, f64, Vec<f64>), NonlinearError> {
        let mut lam = 1.0_f64;
        let mut full: Option<Vec<f64>> = None;
        let mut refused = None;
        for _ in 0..=self.max_backtracks {
            let trial = axpy(x, lam, dx);
            // An unevaluable trial shrinks the step; the "full step" is the longest evaluable one.
            let Some(trial_state) = evaluable(system.assemble(&trial), &mut refused)? else {
                lam *= self.shrink;
                continue;
            };
            let Some(r) = evaluable(system.residual(&trial, &trial_state), &mut refused)? else {
                lam *= self.shrink;
                continue;
            };
            let r1 = norm(&r);
            if full.is_none() {
                full = Some(trial.clone());
            }
            if r1.is_finite() && r1 <= (1.0 - self.armijo * lam) * r0 {
                return Ok((true, lam, trial));
            }
            lam *= self.shrink;
        }
        match full {
            Some(full) => Ok((false, 1.0, full)),
            None => Err(refused.expect("no trial was evaluable, so one was refused")),
        }
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for ModifiedNewtonStrategy {
    fn name(&self) -> &'static str {
        if self.max_backtracks == 0 {
            "modified-newton-full-step"
        } else {
            "modified-newton"
        }
    }

    // A full step is detected by exact equality on purpose.
    #[allow(clippy::float_cmp)]
    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        let rtol = opts.rtol_energy_pct;
        let every = self.refresh_every.max(1);
        let mut x = opts.start(system);
        let mut state: Option<StateOf<S>> = None;
        let mut last_energy: Option<f64> = None;
        let mut ran = 0;
        let mut judge = Judge::new(rtol);
        let mut held: Option<HeldTangent<S::Matrix>> = None;
        for i in 0..opts.max_iter {
            ran = i + 1;
            let st = system.assemble(&x)?;
            if judge.stops() {
                state = Some(st);
                break;
            }
            let err = energy_error_pct(st.total_energy, last_energy);
            last_energy = Some(st.total_energy);
            let x_prev = x.clone();
            if i % every == 0 {
                held = None;
            }
            let fresh = held.is_none();
            if fresh {
                held = match system.tangent(&x, &st)? {
                    Some(jac) => Some(HeldTangent::hold(system, jac, true)?),
                    None => None,
                };
            }
            let mut lam = 1.0;
            match held.as_mut() {
                // No Jacobian -> Picard substitution.
                None => x = system.solve_linear(&st)?,
                Some(jac) => {
                    let r = system.residual(&x, &st)?;
                    let r0 = norm(&r);
                    let dx = jac.solve(system, &neg(&r))?;
                    let (mut accepted, mut step, mut trial) = self.search(system, &x, &dx, r0)?;
                    if !(fresh || accepted && step == 1.0) {
                        // A held step that needs a search is a stale tangent: refresh and retake.
                        held = match system.tangent(&x, &st)? {
                            Some(jac) => Some(HeldTangent::hold(system, jac, true)?),
                            None => None,
                        };
                        match held.as_mut() {
                            None => {
                                trial = system.solve_linear(&st)?;
                                accepted = true;
                                step = 1.0;
                            }
                            Some(jac) => {
                                let dx = jac.solve(system, &neg(&r))?;
                                (accepted, step, trial) = self.search(system, &x, &dx, r0)?;
                            }
                        }
                    }
                    // An unaccepted search takes the full step, as Newton does.
                    lam = if accepted { step } else { 1.0 };
                    x = trial;
                }
            }
            let increment = increment_ratio(&x_prev, &x);
            judge.step(&Shown {
                energy_pct: err,
                increment,
                residual: None,
                drift: &[(Judged::StateChange, st.state_change)],
                local: None,
                linear: system.is_linear(),
            });
            system.on_iteration(i, &st, err, lam, increment);
            state = Some(st);
        }
        Ok(judge.result(x, state, ran))
    }
}

/// The registry name `newton-linesearch` -- and it IS [`NewtonStrategy`], under its own name.
///
/// It was a second Newton loop until 2026-09-25 (the same backtracking search on the energy-change
/// stop, beside a full-step `newton`). The search is now part of `NewtonStrategy`, so this only
/// reports a different name; mirrors the Python subclass.
#[derive(Debug, Clone, Copy, Default)]
pub struct NewtonLineSearchStrategy {
    pub newton: NewtonStrategy,
}

impl<S: NonlinearSystem> IterationStrategy<S> for NewtonLineSearchStrategy {
    fn name(&self) -> &'static str {
        "newton-linesearch"
    }

    fn stop_rule(&self) -> StopRule {
        StopRule::Residual
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        self.newton.drive("newton-linesearch", system, opts)
    }
}

/// The registry name `newton-directional` (PROPOSED): [`NewtonStrategy`] searching its step by the
/// ENERGY slope along the Newton direction instead of the residual norm. For a residual that is the
/// gradient of a convex potential (a magnetostatic step with a monotone B-H law) the norm is not a
/// merit of the problem: measured on a saturating nonlinear system, the Armijo search accepted steps of
/// 0.002-0.031 every iteration. Same loop, tangent, stop rule and bar. Mirrors the Python
/// `NewtonDirectionalStrategy`.
#[derive(Debug, Clone, Copy)]
pub struct NewtonDirectionalStrategy {
    pub newton: NewtonStrategy,
}

impl Default for NewtonDirectionalStrategy {
    fn default() -> Self {
        Self {
            newton: NewtonStrategy {
                directional: true,
                ..NewtonStrategy::default()
            },
        }
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for NewtonDirectionalStrategy {
    fn name(&self) -> &'static str {
        "newton-directional"
    }

    fn stop_rule(&self) -> StopRule {
        StopRule::Residual
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        self.newton.drive("newton-directional", system, opts)
    }
}

/// The registry name `newton-held-factor`: [`NewtonStrategy`] holding its tangent for 4
/// iterations (the modified Newton, user ruling 2026-09-26). Mirrors the Python
/// `HeldFactorNewtonStrategy`, including its factor-once: a refreshed tangent is offered to
/// [`NonlinearSystem::factorize`] and its held steps solve against that factor; a system without
/// one re-solves through `solve_system` -- exactly what the Python does on the golden's plain-array
/// tangent, so the trajectories are the same.
#[derive(Debug, Clone, Copy)]
pub struct HeldFactorNewtonStrategy {
    pub newton: NewtonStrategy,
}

impl Default for HeldFactorNewtonStrategy {
    fn default() -> Self {
        Self {
            newton: NewtonStrategy {
                refactor_every: Some(4),
                ..NewtonStrategy::default()
            },
        }
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for HeldFactorNewtonStrategy {
    fn name(&self) -> &'static str {
        self.newton
            .named("newton-held-factor", "newton-held-factor-full-step")
    }

    fn stop_rule(&self) -> StopRule {
        StopRule::Residual
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        self.newton
            .drive(IterationStrategy::<S>::name(self), system, opts)
    }
}

#[cfg(feature = "threaded")]
/// Solve one exact sparse Newton tangent by the existing GMRES and preconditioner registry.
/// A requested preconditioner is built for the *current* values, never reused by pattern alone.
/// The returned evidence includes the achieved true residual and the inner iteration count.
///
/// # Errors
/// Refuses a malformed or nonconvergent solve, an unknown preconditioner, or a failed setup.
pub fn solve_sparse_newton_tangent(
    tangent: &Csr,
    rhs: &[f64],
    preconditioner: Option<&str>,
) -> Result<KrylovOutcome, NonlinearError> {
    solve_krylov_with_named_preconditioner(
        Method::Gmres,
        tangent,
        rhs,
        preconditioner,
        None,
        (KRYLOV_RTOL, KRYLOV_ATOL),
    )
    .map_err(|cause| {
        NonlinearError::Equation(format!("newton-krylov exact sparse tangent: {cause}"))
    })
}

/// Newton using the equation's tangent solve. Opaque tangents keep the equation's default solve;
/// exact sparse tangents can select the shared, optionally preconditioned GMRES through
/// [`NonlinearSystem::solve_krylov_tangent`].
///
/// Jacobian-free Newton-Krylov is not implemented here. Without a tangent the existing Picard
/// substitution is unchanged.
///
/// `eps` is retained (unused today) so the JFNK differencing parameter does not have to be
/// re-derived when the backend arrives.
#[derive(Debug, Clone, Copy)]
pub struct NewtonKrylovStrategy {
    pub eps: f64,
}

impl Default for NewtonKrylovStrategy {
    fn default() -> Self {
        Self { eps: 1e-7 }
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for NewtonKrylovStrategy {
    fn name(&self) -> &'static str {
        "newton-krylov"
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        let rtol = opts.rtol_energy_pct;
        let mut x = opts.start(system);
        let mut state: Option<StateOf<S>> = None;
        let mut last_energy: Option<f64> = None;
        let mut ran = 0;
        let mut judge = Judge::new(rtol);
        for i in 0..opts.max_iter {
            // The confirming assembly pass counts, as in the Python reference trajectory
            // (tests/goldens/nonlinear.jsonl: newton-krylov iterations = trace length + 1).
            ran = i + 1;
            let st = system.assemble(&x)?;
            if judge.stops() {
                state = Some(st);
                break;
            }
            let err = energy_error_pct(st.total_energy, last_energy);
            last_energy = Some(st.total_energy);
            let x_prev = x.clone();
            let r = system.residual(&x, &st)?;
            let dx = match system.tangent(&x, &st)? {
                Some(jac) => system.solve_krylov_tangent(&jac, &neg(&r))?,
                // No operator to apply: Picard substitution, expressed as an increment.
                None => sub(&system.solve_linear(&st)?, &x),
            };
            x = axpy(&x, 1.0, &dx);
            let increment = increment_ratio(&x_prev, &x);
            judge.step(&Shown {
                energy_pct: err,
                increment,
                residual: None,
                drift: &[(Judged::StateChange, st.state_change)],
                local: None,
                linear: system.is_linear(),
            });
            system.on_iteration(i, &st, err, 1.0, increment);
            // The next pass usually assembles the accepted iterate. At the
            // limit there is no next pass, but the returned state must still
            // describe the returned x (including a one-step linear solve).
            state = Some(if ran == opts.max_iter {
                system.assemble(&x)?
            } else {
                st
            });
        }
        Ok(judge.result(x, state, ran))
    }
}

/// Load / source stepping: solve a ramp `0 < lam_1 < ... < lam_n = 1` of the source.
///
/// An OUTER driver for strong-saturation / large-current operating points where a single solve of
/// the full source diverges. It scales the source (conductor current + magnet Br) by `lam` via
/// [`NonlinearSystem::scale_source`], solving each sub-problem seeded by the previous solution
/// (natural continuation). The last sub-solve (`lam = 1`) is the full problem, so the converged
/// field is the true solution. Degrades to a single full-source inner solve when the equation
/// cannot rescale its source.
///
/// The Python builds a rescaled COPY per step and a `_SeededSystem` wrapper around it; this scales
/// IN PLACE and passes the seed through [`SolveOptions::seed`]. Same ramp, same warm start, and
/// the system is restored to `lam = 1` before the final re-assembly — so a caller never gets a
/// scaled system back.
pub struct ContinuationStrategy<S: NonlinearSystem> {
    pub steps: usize,
    pub inner: Box<dyn IterationStrategy<S>>,
}

impl<S: NonlinearSystem + 'static> Default for ContinuationStrategy<S> {
    fn default() -> Self {
        Self {
            steps: 4,
            inner: Box::new(DampedPicardStrategy),
        }
    }
}

impl<S: NonlinearSystem + 'static> ContinuationStrategy<S> {
    #[must_use]
    pub fn new(steps: usize, inner: Box<dyn IterationStrategy<S>>) -> Self {
        Self {
            steps: steps.max(1),
            inner,
        }
    }
}

impl<S: NonlinearSystem> std::fmt::Debug for ContinuationStrategy<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContinuationStrategy")
            .field("steps", &self.steps)
            .field("inner", &self.inner.name())
            .finish()
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for ContinuationStrategy<S> {
    fn name(&self) -> &'static str {
        "continuation"
    }

    // Step counts convert to f64 exactly; a full step is detected by exact equality on purpose.
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        let steps = self.steps.max(1);
        let mut result: Option<ResultOf<S>> = None;
        let mut seed: Option<Vec<f64>> = opts.seed.clone();
        for k in 0..steps {
            let lam = (k + 1) as f64 / steps as f64;
            if !(lam == 1.0 && steps == 1) {
                match system.scale_source(lam) {
                    Ok(()) => {}
                    Err(NonlinearError::SourceNotScalable) => {
                        // The equation cannot rescale its source: solve the full problem directly.
                        return self.inner.solve(system, opts);
                    }
                    Err(e) => return Err(e),
                }
            }
            let sub_opts = SolveOptions {
                seed,
                ..opts.clone()
            };
            let r = self.inner.solve(system, &sub_opts)?;
            seed = Some(r.x.clone());
            result = Some(r);
        }
        let result = result.expect("steps >= 1, so at least one sub-solve ran");
        // The last sub-state came from the scaled sub-system; restore the full source and
        // re-assemble at the converged iterate so the returned payload/energy are the true
        // (lam = 1) fields.
        let _ = system.scale_source(1.0);
        let final_state = system.assemble(&result.x)?;
        Ok(IterationResult {
            x: result.x,
            state: Some(final_state),
            iterations: result.iterations,
            ending: result.ending,
            last: result.last,
            floor: result.floor,
        })
    }
}
