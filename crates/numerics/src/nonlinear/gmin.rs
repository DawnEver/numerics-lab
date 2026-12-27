//! Gmin stepping: a diagonal-shunt continuation for a solve whose seed tangent is singular.
//!
//! Source stepping ([`super::ContinuationStrategy`]) cannot leave a seed where the tangent is
//! rank-deficient: every `lam` step starts on the same singular tangent (an averaged inverter
//! with its bus at 0 V, whose pole voltage then does not depend on the duty). Gmin stepping
//! instead adds a conductance `g` from each marked unknown to its anchor,
//!
//! ```text
//! r_g(x) = r(x) + g * P (x - a),    J_g(x) = J(x) + g * P,
//! ```
//!
//! with `P` the diagonal selector of the shunted unknowns and `a` the anchor ([`GminAnchor`]).
//! A large `g` makes `J_g` diagonally dominant on those rows, so Newton converges from the seed;
//! `g` then falls geometrically to a floor, each sub-solve seeded by the previous one, and a last
//! plain Newton solve at `g = 0` returns the root of `r` itself. A failed step is retried at the
//! geometric midpoint of its reduction (the step HALVED in `log g`) up to a declared count, and
//! past it the solve refuses by name with the `g` it reached
//! ([`NonlinearError::ContinuationStalled`]).
//!
//! Numerics knows nothing of circuits: the caller names the shunted unknowns
//! ([`ShuntedUnknowns`]), the residual half is added here, and the tangent half crosses the
//! opaque-matrix seam through [`NonlinearSystem::shift_tangent_diagonal`].

use super::newton::NewtonStrategy;
use super::{
    norm, IterationResult, IterationStrategy, LocalFields, NonlinearError, NonlinearSystem,
    ResultOf, SolveOptions, StateOf, StopRule,
};

const NAME: &str = "gmin-stepping";

/// Which unknowns carry the shunt -- the caller's knowledge (a circuit marks its node voltages).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ShuntedUnknowns {
    /// Every unknown.
    #[default]
    All,
    /// Only these indices.
    Only(Vec<usize>),
}

/// What the shunt pulls each marked unknown toward.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GminAnchor {
    /// Zero: `g * x`, a conductance to ground -- the SPICE gmin stepping.
    #[default]
    Ground,
    /// The previous converged step's solution (the seed for the first step): `g * (x - x_prev)`,
    /// a proximal continuation that never pulls a converged unknown back toward zero.
    PreviousStep,
}

/// The unit of [`GminSteppingStrategy::start`] and [`GminSteppingStrategy::floor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GminScale {
    /// Fractions of the largest `|J_ii|` over EVERY unknown at the seed (the shunted rows are the
    /// ones lacking a pivot, so their own diagonal may be zero): scale-free, so one declaration
    /// serves a millivolt and a kilovolt network. Needs
    /// [`NonlinearSystem::tangent_diagonal`].
    #[default]
    TangentDiagonal,
    /// Conductances in the residual's own units per unknown unit (siemens for a nodal network).
    /// The choice when the seed tangent's diagonal is tiny (a diode at 0 V, `Is / Vt ~ 4e-13`).
    Absolute,
}

/// Gmin stepping (`gmin-stepping`): Newton on `r(x) + g P (x - a)` down a geometric schedule of
/// `g`, then plain Newton at `g = 0` (see the module docs).
///
/// Every parameter is an option; the defaults are SPICE practice as a consumer measured it
/// (numerics-lab#120): start `1e-3` and floor `1e-12` of the largest seed tangent diagonal,
/// divide by 10 per converged step, at most 8 halvings of a failing step.
#[derive(Debug, Clone)]
pub struct GminSteppingStrategy {
    /// The Newton every sub-solve runs (line search, held tangent, directional search).
    pub newton: NewtonStrategy,
    pub unknowns: ShuntedUnknowns,
    pub anchor: GminAnchor,
    pub scale: GminScale,
    /// The first conductance, in [`Self::scale`]'s unit; `> 0`.
    pub start: f64,
    /// The last shunted conductance before the final `g = 0` solve, in [`Self::scale`]'s unit;
    /// `0 < floor <= start`.
    pub floor: f64,
    /// `g_{k+1} = g_k / reduction` after a converged step; `> 1`.
    pub reduction: f64,
    /// Halvings (in `log g`) of one failing step before the solve refuses.
    pub max_halvings: usize,
}

impl Default for GminSteppingStrategy {
    fn default() -> Self {
        Self {
            newton: NewtonStrategy::default(),
            unknowns: ShuntedUnknowns::All,
            anchor: GminAnchor::Ground,
            scale: GminScale::TangentDiagonal,
            start: 1e-3,
            floor: 1e-12,
            reduction: 10.0,
            max_halvings: 8,
        }
    }
}

fn invalid(option: &'static str, detail: String) -> NonlinearError {
    NonlinearError::InvalidOption {
        strategy: NAME,
        option,
        detail,
    }
}

/// A sub-solve that ended in no answer, as the refusal's cause; any other error propagates. One that stagnated is
/// passed on: under a shunt it only seeds the next step, and the last solve hands its own ending to the caller.
fn step_outcome<M, P>(
    outcome: Result<IterationResult<M, P>, NonlinearError>,
) -> Result<Result<IterationResult<M, P>, String>, NonlinearError> {
    match outcome {
        Ok(res) if res.ending.settled() => Ok(Ok(res)),
        Ok(res) => Ok(Err(format!("Newton {}", res.outcome()))),
        Err(e @ (NonlinearError::Equation(_) | NonlinearError::TrialNotEvaluable(_))) => {
            Ok(Err(e.to_string()))
        }
        Err(e) => Err(e),
    }
}

impl GminSteppingStrategy {
    fn shunted_indices(&self, n: usize) -> Result<Vec<usize>, NonlinearError> {
        match &self.unknowns {
            ShuntedUnknowns::All => Ok((0..n).collect()),
            ShuntedUnknowns::Only(listed) => {
                if listed.is_empty() {
                    return Err(invalid("unknowns", "no unknown is shunted".to_owned()));
                }
                if let Some(&i) = listed.iter().find(|&&i| i >= n) {
                    return Err(invalid(
                        "unknowns",
                        format!("index {i} is outside the {n}-unknown system"),
                    ));
                }
                Ok(listed.clone())
            }
        }
    }

    fn check_schedule(&self) -> Result<(), NonlinearError> {
        if !(self.start.is_finite() && self.start > 0.0) {
            return Err(invalid(
                "start",
                format!("{} is not finite and > 0", self.start),
            ));
        }
        if !(self.floor.is_finite() && self.floor > 0.0 && self.floor <= self.start) {
            return Err(invalid(
                "floor",
                format!("{} is not in (0, start = {}]", self.floor, self.start),
            ));
        }
        if !(self.reduction.is_finite() && self.reduction > 1.0) {
            return Err(invalid(
                "reduction",
                format!("{} is not finite and > 1", self.reduction),
            ));
        }
        Ok(())
    }

    /// The conductance unit: 1, or the largest `|J_ii|` at `seed`.
    fn unit<S: NonlinearSystem>(
        &self,
        system: &mut S,
        seed: &[f64],
    ) -> Result<f64, NonlinearError> {
        if self.scale == GminScale::Absolute {
            return Ok(1.0);
        }
        let state = system.assemble(seed)?;
        let tangent =
            system
                .tangent(seed, &state)?
                .ok_or_else(|| NonlinearError::UnsupportedSystem {
                    strategy: NAME,
                    need: "a tangent (the Jacobian of the residual)".to_owned(),
                })?;
        let diagonal = system.tangent_diagonal(&tangent)?.ok_or_else(|| {
            NonlinearError::UnsupportedSystem {
                strategy: NAME,
                need: "NonlinearSystem::tangent_diagonal for GminScale::TangentDiagonal -- or \
                       select GminScale::Absolute"
                    .to_owned(),
            }
        })?;
        if diagonal.len() != seed.len() {
            return Err(NonlinearError::ShapeMismatch {
                expected: seed.len(),
                got: diagonal.len(),
            });
        }
        let largest = diagonal.iter().map(|d| d.abs()).fold(0.0, f64::max);
        if largest.is_finite() && largest > 0.0 {
            Ok(largest)
        } else {
            Err(invalid(
                "scale",
                format!(
                    "the seed tangent's largest diagonal is {largest}, so \
                     GminScale::TangentDiagonal gives no conductance -- select GminScale::Absolute"
                ),
            ))
        }
    }

    /// One Newton solve of the shunted system at `g`, seeded at `seed`.
    fn shunted_solve<S: NonlinearSystem>(
        &self,
        system: &mut S,
        indices: &[usize],
        g: f64,
        seed: &[f64],
        opts: &SolveOptions,
    ) -> Result<Result<ResultOf<S>, String>, NonlinearError> {
        let anchor = match self.anchor {
            GminAnchor::Ground => None,
            GminAnchor::PreviousStep => Some(seed),
        };
        let mut shunted = Shunted {
            system,
            unknowns: indices,
            g,
            anchor,
        };
        let sub_opts = SolveOptions {
            seed: Some(seed.to_vec()),
            ..opts.clone()
        };
        step_outcome(self.newton.solve(&mut shunted, &sub_opts))
    }
}

impl<S: NonlinearSystem> IterationStrategy<S> for GminSteppingStrategy {
    fn name(&self) -> &'static str {
        NAME
    }

    fn stop_rule(&self) -> StopRule {
        StopRule::Residual
    }

    fn solve(&self, system: &mut S, opts: &SolveOptions) -> Result<ResultOf<S>, NonlinearError> {
        self.check_schedule()?;
        let seed = opts.start(system);
        if system.is_linear() {
            // The shunt is linear, so it cannot regularize a linear system's singular tangent
            // into a different root: the plain solve is the whole answer.
            return self.newton.solve(system, opts);
        }
        let indices = self.shunted_indices(seed.len())?;
        let unit = self.unit(system, &seed)?;
        let floor = self.floor * unit;
        let stalled = |reached, attempted, halvings, cause| NonlinearError::ContinuationStalled {
            strategy: NAME,
            reached,
            attempted,
            halvings,
            cause,
        };

        let mut g = self.start * unit;
        let first = self.shunted_solve(system, &indices, g, &seed, opts)?;
        let first = first.map_err(|cause| stalled(None, g, 0, cause))?;
        let mut iterations = first.iterations;
        let mut x = first.x;
        while g > floor {
            let mut ratio = self.reduction;
            let mut halvings = 0;
            loop {
                let target = (g / ratio).max(floor);
                match self.shunted_solve(system, &indices, target, &x, opts)? {
                    Ok(step) => {
                        iterations += step.iterations;
                        x = step.x;
                        g = target;
                        break;
                    }
                    Err(cause) if halvings >= self.max_halvings => {
                        return Err(stalled(Some(g), target, halvings, cause));
                    }
                    Err(_) => {
                        ratio = ratio.sqrt();
                        halvings += 1;
                    }
                }
            }
        }

        let last = SolveOptions {
            seed: Some(x),
            ..opts.clone()
        };
        let root = step_outcome(self.newton.solve(system, &last))?
            .map_err(|cause| stalled(Some(g), 0.0, 0, cause))?;
        Ok(IterationResult {
            iterations: iterations + root.iterations,
            ..root
        })
    }
}

/// `system` with the shunt `g P (x - a)` added to its residual and `g P` to its tangent.
///
/// Its line-search norm is the plain norm of the shunted residual: a system that filters pinned
/// rows out of [`NonlinearSystem::residual_norm`] sees them counted during the shunted steps, and
/// the final `g = 0` solve runs on the system itself.
struct Shunted<'a, S> {
    system: &'a mut S,
    unknowns: &'a [usize],
    g: f64,
    anchor: Option<&'a [f64]>,
}

impl<S: NonlinearSystem> NonlinearSystem for Shunted<'_, S> {
    type Matrix = S::Matrix;
    type Payload = S::Payload;

    fn is_linear(&self) -> bool {
        self.system.is_linear()
    }

    fn initial_guess(&self) -> Vec<f64> {
        self.system.initial_guess()
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        self.system.assemble(x)
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Err(NonlinearError::UnsupportedSystem {
            strategy: NAME,
            need: "nothing a shunted step can offer: it runs Newton only".to_owned(),
        })
    }

    fn residual(&mut self, x: &[f64], state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let mut r = self.system.residual(x, state)?;
        if r.len() != x.len() {
            return Err(NonlinearError::ShapeMismatch {
                expected: x.len(),
                got: r.len(),
            });
        }
        for &i in self.unknowns {
            let a = self.anchor.map_or(0.0, |a| a[i]);
            r[i] += self.g * (x[i] - a);
        }
        Ok(r)
    }

    fn residual_norm(&mut self, x: &[f64], state: &StateOf<Self>) -> Result<f64, NonlinearError> {
        Ok(norm(&self.residual(x, state)?))
    }

    fn rhs_norm(&mut self, state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        self.system.rhs_norm(state)
    }

    fn operator_norm(&mut self, state: &StateOf<Self>) -> Result<Option<f64>, NonlinearError> {
        self.system.operator_norm(state)
    }

    fn local_values(&self, state: &StateOf<Self>) -> Result<LocalFields, NonlinearError> {
        self.system.local_values(state)
    }

    fn set_linear_tolerance(&mut self, atol: f64) -> Result<(), NonlinearError> {
        self.system.set_linear_tolerance(atol)
    }

    fn tangent(
        &mut self,
        x: &[f64],
        state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        match self.system.tangent(x, state)? {
            Some(matrix) => Ok(Some(self.system.shift_tangent_diagonal(
                matrix,
                self.unknowns,
                self.g,
            )?)),
            None => Ok(None),
        }
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        self.system.solve_system(matrix, rhs)
    }

    fn factorize(
        &mut self,
        matrix: &Self::Matrix,
    ) -> Result<Option<super::Factor>, NonlinearError> {
        self.system.factorize(matrix)
    }

    fn on_iteration(
        &mut self,
        i: usize,
        state: &StateOf<Self>,
        err: f64,
        alpha: f64,
        increment: f64,
    ) {
        self.system.on_iteration(i, state, err, alpha, increment);
    }
}
