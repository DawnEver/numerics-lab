//! THE CONVERGENCE RULE every strategy stops on: the norms, the energy and residual tests, and
//! the two watches (stagnation, a rising increment) that end a run which is no longer converging.
//! Split out of `mod.rs` on 2026-09-29, which crossed the 800-line band.

use super::{IterationResult, STAGNATION_MAX_MIN_RATIO, STAGNATION_WINDOW};
use std::collections::VecDeque;
use std::fmt;

/// Euclidean norm.
#[must_use]
pub fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// `||x_next - x|| / ||x||` — the SECOND half of [`has_converged`], on its own.
///
/// Split out so the number can be REPORTED, not only tested. A run that stops at `max_iter` used
/// to log the energy error alone, and the two states that produces are opposite: an energy plateau
/// at a genuine fixed point (the criterion is too strict) and an energy plateau the iterate is
/// still wandering across (the criterion is right and the solve has not converged). Measured
/// 2026-08-27, one heavy shard capped 104 solves at 100/100 while logging 0.00% energy error, and
/// the log could not distinguish those two — which is why this is observable now.
#[must_use]
pub fn increment_ratio(x: &[f64], x_next: &[f64]) -> f64 {
    let x_scale = norm(x).max(1e-12);
    let d = x_next
        .iter()
        .zip(x)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    d / x_scale
}

/// Relative energy change in PERCENT; infinite on the first pass, where there is no predecessor.
#[must_use]
pub fn energy_error_pct(total_energy: f64, last_energy: Option<f64>) -> f64 {
    match last_energy {
        None => f64::INFINITY,
        Some(last) => {
            let denom = total_energy.abs().max(last.abs()).max(1e-12);
            (total_energy - last).abs() / denom * 100.0
        }
    }
}

/// The ONE convergence rule: the energy has settled AND the iterate has stopped moving.
///
/// A FLAT ENERGY IS NOT A FIXED POINT. `total_energy` can sit on a near-flat plateau that is not
/// the solution — measured on a saturating-BH case, which read 0.00% energy change for 20+
/// iterations at an energy level ~14x the physical one before escaping and reaching the genuine
/// fixed point ~15 iterations later. On an energy-only test that is a `converged: true` return at
/// a wrong answer, and the caller cannot tell.
///
/// That failure mode is a property of the ENERGY CRITERION, not of any one strategy. It was
/// previously guarded inside the damped Picard alone, and even there only behind an earlier,
/// unrelated damping event — so it did not fire on an undamped run of the very strategy that owned
/// it, and the other eleven strategies never had it. Hence one function, consulted by all of them.
///
/// The second half is the direct fixed-point test `x_next == x`, immune to a flat-but-wrong energy
/// plateau, on the step the strategy is ABOUT to take. It costs nothing: every strategy has
/// already computed `x_next` by the time it asks. `rtol_energy_pct` is a PERCENT and the increment
/// is a FRACTION, so the `/ 100` is the unit conversion between them, not a second, tighter
/// tolerance.
#[must_use]
pub fn has_converged(err: f64, x: &[f64], x_next: &[f64], rtol_energy_pct: f64) -> bool {
    err < rtol_energy_pct && increment_ratio(x, x_next) < rtol_energy_pct / 100.0
}

/// The residual half of the ONE rule, for a strategy that holds the residual (the Newton family).
///
/// `residual_ratio = ||r(x_next)|| / max(||r(x_0)||, ||rhs||)` below `rtol_energy_pct / 100`,
/// AND the same increment half [`has_converged`] applies. Port of the Python `_has_converged`'s
/// `residual_ratio=` form (2026-09-25).
#[must_use]
pub fn has_converged_residual(
    x: &[f64],
    x_next: &[f64],
    rtol_energy_pct: f64,
    residual_ratio: f64,
) -> bool {
    let rtol = rtol_energy_pct / 100.0;
    residual_ratio < rtol && increment_ratio(x, x_next) < rtol
}

/// The measure [`NewtonStrategy`](super::NewtonStrategy)'s relative bar `rtol_energy_pct / 100` judges each
/// iterate by: one declared measure a caller can match to another solver's (a vendor's "solution change" or
/// "residual" convergence type). The default is the combined [`has_converged_residual`] test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConvergenceMeasure {
    /// The relative residual AND the relative increment ([`has_converged_residual`]).
    #[default]
    ResidualAndSolutionChange,
    /// The relative increment `||x_next - x|| / ||x||` ([`increment_ratio`]) alone.
    SolutionChange,
    /// The relative residual `||r(x_next)|| / max(||r(x_0)||, ||rhs||)` alone.
    Residual,
}

impl ConvergenceMeasure {
    /// Every measure, in its spelling.
    pub const WORDS: [&'static str; 3] = [
        "residual_and_solution_change",
        "solution_change",
        "residual",
    ];

    /// The measure spelled `word`, or `None` for a word no measure has.
    #[must_use]
    pub fn from_word(word: &str) -> Option<Self> {
        match word {
            "residual_and_solution_change" => Some(Self::ResidualAndSolutionChange),
            "solution_change" => Some(Self::SolutionChange),
            "residual" => Some(Self::Residual),
            _ => None,
        }
    }

    /// The measure's spelling.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::ResidualAndSolutionChange => "residual_and_solution_change",
            Self::SolutionChange => "solution_change",
            Self::Residual => "residual",
        }
    }

    /// Whether the step `x -> x_next` with relative residual `residual_ratio` is under the bar
    /// `rtol_energy_pct / 100` by this measure.
    #[must_use]
    pub fn judges(
        self,
        x: &[f64],
        x_next: &[f64],
        rtol_energy_pct: f64,
        residual_ratio: f64,
    ) -> bool {
        let rtol = rtol_energy_pct / 100.0;
        match self {
            Self::ResidualAndSolutionChange => {
                has_converged_residual(x, x_next, rtol_energy_pct, residual_ratio)
            }
            Self::SolutionChange => increment_ratio(x, x_next) < rtol,
            Self::Residual => residual_ratio < rtol,
        }
    }
}

/// The state-change half of the ONE rule: an equation's reported
/// [`super::AssembledState::state_change`] (a fraction) is below `rtol_energy_pct / 100`.
/// Combined by AND with every strategy's verdict, the stagnation break included -- a strategy
/// clears its [`StagnationWatch`] while this is false, as the iterate alone cannot see that state.
#[must_use]
pub fn state_settled(state_change: f64, rtol_energy_pct: f64) -> bool {
    state_change < rtol_energy_pct / 100.0
}

/// The stagnation break, consulted NEXT TO [`has_converged`] — never instead of it.
///
/// [`has_converged`] is the FAST break: energy settled AND the increment below `rtol/100`, checked
/// on the step about to be taken. It is unreachable when the increment has a stationary floor
/// ABOVE `rtol/100` that is not the iterate wandering — measured, the hanging-fold update pins it
/// at ~3.5e-4. This watch is the STAGNATION break for exactly that shape: the energy error has
/// been under rtol for [`STAGNATION_WINDOW`] CONSECUTIVE steps AND the increment is stationary
/// over the same window (`max/min <=` [`STAGNATION_MAX_MIN_RATIO`]).
///
/// The energy half is NOT weakened — every window step must independently satisfy `err < rtol`,
/// the same bar the fast break sets. What replaces the increment FLOOR is the increment
/// STATIONARITY test, and the wandering-increment false plateau fails it by construction: a
/// 20-step 0.00% energy plateau whose increment moves by more than the 2x band never fires this
/// break, which is the hazard [`has_converged`] measured and the reason the window is 25, not 5.
///
/// A sliding window, so "K consecutive" costs no explicit reset: one step over rtol (or one
/// wandering increment) sits INSIDE the window and blocks the break until it has aged out.
#[derive(Debug, Clone)]
pub struct StagnationWatch {
    rtol: f64,
    window: usize,
    errs: VecDeque<f64>,
    increments: VecDeque<f64>,
}

impl StagnationWatch {
    #[must_use]
    pub fn new(rtol_energy_pct: f64) -> Self {
        Self::with_window(rtol_energy_pct, STAGNATION_WINDOW)
    }

    #[must_use]
    pub fn with_window(rtol_energy_pct: f64, window: usize) -> Self {
        Self {
            rtol: rtol_energy_pct,
            window: window.max(1),
            errs: VecDeque::new(),
            increments: VecDeque::new(),
        }
    }

    /// Empty the window: state the iterate does not carry is still moving (the Python passes it
    /// as `state_change` and clears on it).
    pub fn clear(&mut self) {
        self.errs.clear();
        self.increments.clear();
    }

    /// Record one iteration's pair; `true` iff the full window is settled AND stationary
    /// (inside the band AND not trending upward - see the body).
    // Iteration counts convert to f64 exactly.
    #[allow(clippy::cast_precision_loss)]
    pub fn observe(&mut self, err: f64, increment: f64) -> bool {
        if self.errs.len() == self.window {
            self.errs.pop_front();
            self.increments.pop_front();
        }
        self.errs.push_back(err);
        self.increments.push_back(increment);
        if self.errs.len() < self.window {
            return false;
        }
        if !self.errs.iter().all(|&e| e < self.rtol) {
            return false;
        }
        let lo = self
            .increments
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let hi = self
            .increments
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if hi > STAGNATION_MAX_MIN_RATIO * lo.max(1e-300) {
            return false;
        }
        // STATIONARY IS NOT THE SAME AS INSIDE A BAND, and the max/min test alone cannot tell them
        // apart: an increment CREEPING UP by 0.7% a step stays inside a 2x band for 100 iterations
        // while diverging the whole time. MEASURED 2026-09-06 on `case_a mec:quad` -
        // 1.91e-3 -> 2.05e-3 across ten steps, band ratio 1.07, and the break fired and returned
        // `converged = true` at 20x the increment bar.
        let half = self.increments.len() / 2;
        let early: f64 = self.increments.iter().take(half).sum::<f64>() / half as f64;
        let late: f64 = self
            .increments
            .iter()
            .skip(self.increments.len() - half)
            .sum::<f64>()
            / half as f64;
        late <= early
    }
}

/// How a strategy's loop ended ([`IterationResult::ending`]).
///
/// The loop stops for reasons that say opposite things about its answer, and one `converged` flag cannot carry them:
/// a step under the bar, and a step that stands still ABOVE it, both ended the loop early and read the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ending {
    /// The last step met the strategy's bar.
    BarMet,
    /// The system is linear ([`super::NonlinearSystem::is_linear`]): one solve is its answer, whatever the bar reads.
    LinearSolve,
    /// The bar is not met and cannot be: the residual is no more than the rounding of the equation's own terms, so no
    /// step brings it lower. Asked only of a step that missed its bar, and only where the equation states its
    /// operator's norm ([`super::NonlinearSystem::operator_norm`]). The answer is a root, and its residual may stand
    /// ABOVE the bar, by up to [`IterationResult::floor`] over the bar: [`IterationResult::last`] carries the residual.
    RoundingFloor,
    /// The energy has settled and the step no longer shrinks, above the bar ([`StagnationWatch`]): a slow creep, or the
    /// rounding floor of an equation that states no operator norm or of a loop judged by its energy. Only the caller
    /// knows which: [`IterationResult::last`] says how far above the bar the solve stands.
    Stagnated,
    /// [`super::SolveOptions::max_iter`] steps ran and none met the bar.
    StepLimit,
    /// No step was judged: `max_iter = 0`, or a seed whose residual scale is not finite.
    Unjudged,
}

impl Ending {
    /// Whether the answer is a solution by the strategy's own rule: the bar met, a linear system solved, or a residual
    /// at its rounding floor.
    #[must_use]
    pub fn converged(self) -> bool {
        matches!(self, Self::BarMet | Self::LinearSolve | Self::RoundingFloor)
    }

    /// Whether the loop ended by its own judgment, before its step limit.
    #[must_use]
    pub fn settled(self) -> bool {
        self.converged() || self == Self::Stagnated
    }
}

impl fmt::Display for Ending {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BarMet => "met its bar",
            Self::LinearSolve => "solved a linear system once",
            Self::RoundingFloor => "reached its rounding floor",
            Self::Stagnated => "stagnated above its bar",
            Self::StepLimit => "ran into its step limit",
            Self::Unjudged => "judged no step",
        })
    }
}

/// One quantity a step is judged by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Judged {
    /// The energy change of [`energy_error_pct`], in percent as its bar.
    EnergyChange,
    /// The relative step of [`increment_ratio`].
    SolutionChange,
    /// The relative residual, against the solve's [`super::StopReference`].
    Residual,
    /// The equation's own [`super::AssembledState::state_change`].
    StateChange,
    /// The distance of relaxed coefficients to the ones the iterate implies (`coefficient-damped`).
    CoefficientLag,
    /// The change of the equation's local fields ([`super::NonlinearSystem::local_values`]).
    LocalChange,
}

impl Judged {
    /// The quantity in words.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::EnergyChange => "energy change (percent)",
            Self::SolutionChange => "solution change",
            Self::Residual => "relative residual",
            Self::StateChange => "state change",
            Self::CoefficientLag => "coefficient lag",
            Self::LocalChange => "local field change",
        }
    }
}

/// A judged quantity beside its bar, both in the quantity's own unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    pub judged: Judged,
    pub value: f64,
    pub bar: f64,
}

impl Reading {
    /// Whether the value lies under its bar; a value that is no number does not.
    #[must_use]
    pub fn met(&self) -> bool {
        self.value < self.bar
    }

    /// `value / bar`, infinite for a value that is no number.
    fn excess(&self) -> f64 {
        let ratio = self.value / self.bar;
        if ratio.is_nan() {
            f64::INFINITY
        } else {
            ratio
        }
    }
}

impl fmt::Display for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {:.3e} against a bar of {:.3e}",
            self.judged.word(),
            self.value,
            self.bar
        )
    }
}

/// What one step showed, for [`Judge::step`].
pub(crate) struct Shown<'a> {
    /// The energy change ([`energy_error_pct`]).
    pub energy_pct: f64,
    /// The relative step ([`increment_ratio`]).
    pub increment: f64,
    /// The measure and the relative residual of a residual-stopped strategy; `None` judges by the energy.
    pub residual: Option<(ConvergenceMeasure, f64)>,
    /// State the iterate does not carry, as fractions: while any of it moves the step is not judged settled.
    pub drift: &'a [(Judged, f64)],
    /// The change of the equation's local fields, `None` when it has none.
    pub local: Option<f64>,
    pub linear: bool,
}

/// The one judge of every strategy's loop: the bar, the stagnation watch beside it, and which of them ended it.
#[derive(Debug, Clone)]
pub(crate) struct Judge {
    rtol_pct: f64,
    watch: StagnationWatch,
    ending: Option<Ending>,
    last: Option<Reading>,
    floor: Option<f64>,
    /// Whether nothing but the bar held the last step back: its drift and its local fields had settled.
    resting: bool,
}

impl Judge {
    pub fn new(rtol_energy_pct: f64) -> Self {
        Self {
            rtol_pct: rtol_energy_pct,
            watch: StagnationWatch::new(rtol_energy_pct),
            ending: None,
            last: None,
            floor: None,
            resting: false,
        }
    }

    /// Whether a step has ended the loop.
    pub fn stops(&self) -> bool {
        self.ending.is_some()
    }

    /// Judge one step.
    pub fn step(&mut self, shown: &Shown<'_>) {
        let bar = self.rtol_pct / 100.0;
        let reading = |judged, value, bar| Reading { judged, value, bar };
        let drift: Vec<Reading> = (shown.drift.iter())
            .map(|&(judged, value)| reading(judged, value, bar))
            .collect();
        let step = reading(Judged::SolutionChange, shown.increment, bar);
        let rule = match shown.residual {
            None => vec![
                reading(Judged::EnergyChange, shown.energy_pct, self.rtol_pct),
                step,
            ],
            Some((measure, ratio)) => {
                let residual = reading(Judged::Residual, ratio, bar);
                match measure {
                    ConvergenceMeasure::ResidualAndSolutionChange => vec![residual, step],
                    ConvergenceMeasure::SolutionChange => vec![step],
                    ConvergenceMeasure::Residual => vec![residual],
                }
            }
        };
        let local = shown
            .local
            .map(|value| reading(Judged::LocalChange, value, bar));

        let settled = drift.iter().all(Reading::met);
        if !settled {
            self.watch.clear();
        }
        let met = settled && rule.iter().all(Reading::met);
        // Beside the bar, never instead of it: the watch sees only the steps the bar refused.
        let still = settled && !met && self.watch.observe(shown.energy_pct, shown.increment);
        let local_met = local.as_ref().is_none_or(Reading::met);
        self.resting = settled && local_met;
        self.ending = match (met && local_met, still && local_met) {
            (true, _) => Some(Ending::BarMet),
            _ if shown.linear => Some(Ending::LinearSolve),
            (_, true) => Some(Ending::Stagnated),
            _ => None,
        };
        self.last = drift
            .into_iter()
            .chain(rule)
            .chain(local)
            .max_by(|a, b| a.excess().total_cmp(&b.excess()));
    }

    /// Whether the last step's residual is worth asking for its rounding floor: the bar missed, all else at rest.
    pub fn may_rest_on_floor(&self) -> bool {
        self.resting && !self.ending.is_some_and(Ending::converged)
    }

    /// End the loop where the last step's relative `residual` is no more than its rounding `floor`, relative as well.
    pub fn rest_on_floor(&mut self, residual: f64, floor: f64) {
        if residual <= floor {
            self.ending = Some(Ending::RoundingFloor);
            self.floor = Some(floor);
            self.last = Some(Reading {
                judged: Judged::Residual,
                value: residual,
                bar: self.rtol_pct / 100.0,
            });
        }
    }

    /// The loop's result after `iterations` steps.
    pub fn result<M, P>(
        self,
        x: Vec<f64>,
        state: Option<super::AssembledState<M, P>>,
        iterations: usize,
    ) -> IterationResult<M, P> {
        let ending = self.ending.unwrap_or(if iterations == 0 {
            Ending::Unjudged
        } else {
            Ending::StepLimit
        });
        IterationResult {
            x,
            state,
            iterations,
            ending,
            last: self.last,
            floor: self.floor,
        }
    }
}

/// Consecutive steps of a RISING increment before the iterate is damped on the increment alone.
///
/// Symmetric with [`super::ALPHA_CALM_STEPS`] on purpose: the same amount of evidence that licenses a
/// recovery licenses a damping. One step is not enough - an increment jitters - and the measured
/// blow-out rose monotonically for ten.
pub const INCREMENT_RISE_STEPS: usize = 3;

/// What the ITERATE says about the step size - the channel the ENERGY goes deaf on.
///
/// THE ONE REGISTRY for "what should alpha do?" when the energy has nothing to say, consulted by
/// every damped Picard leg instead of each spelling its own half of it.
///
/// Both alpha SHRINK ratchets are gated on `meaningful` (`err >= rtol_energy_pct`) and that is
/// right and measured: under the tolerance the energy delta's SIGN is floating-point noise, and a
/// noise-driven shrink is what pinned alpha at 0.108 on `case_a`. But the recovery leg then
/// read the SAME deaf channel and drew the opposite conclusion from the same silence, so on an
/// energy plateau alpha grew every `ALPHA_CALM_STEPS` with nothing able to object.
///
/// MEASURED 2026-09-06 through `downstream run cases/case_a --select
/// mec,quad --max-num-iter 600`, the `[sparse]` leg on `picard-damped`. At iteration 119 the
/// increment was falling steadily toward the 1e-4 bar (2.03e-4 -> 1.95e-4 -> 1.89e-4) at alpha
/// 0.137. Recovery raised alpha to 0.205 then 0.308 and the increment blew out ~20x until the
/// damage finally reached the ENERGY and re-armed a shrink. At the production cap of 100 the solve
/// stops inside that cycle and reports `converged = false` on an iterate that was, twenty
/// iterations earlier, nearly converged.
///
/// BOTH DIRECTIONS, and blocking the growth alone was measured to be half a fix: with only
/// [`Self::permits_growth`] the same run parked at alpha 0.150 with the increment creeping UP
/// (1.91e-3 -> 2.05e-3 over ten steps) - no longer cycling, still not contracting, and nothing left
/// that could move alpha. So a SUSTAINED rise damps: [`Self::claim_damping`] is the increment's own
/// overshoot signal, the exact counterpart of `err > prev_err` for a plateau where `err` cannot
/// express it.
///
/// ASYMMETRIC EVIDENCE ON PURPOSE. One non-contracting step is enough to REFUSE a growth (refusing
/// costs a solve nothing but iterations at the current step size); [`INCREMENT_RISE_STEPS`]
/// consecutive rises are required to force a shrink (shrinking is what over-damping is made of).
#[derive(Debug, Clone, Copy, Default)]
pub struct IncrementTrend {
    last: Option<f64>,
    rising: usize,
}

impl IncrementTrend {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record this step's increment. Called once per iteration, after it is computed.
    pub fn observe(&mut self, increment: f64) {
        self.rising = match self.last {
            Some(last) if increment > last => self.rising + 1,
            _ => 0,
        };
        self.last = Some(increment);
    }

    /// May alpha grow? Only while the last step did not move the iterate MORE than the one before.
    ///
    /// No history reads as permission: refusing a recovery for want of evidence would throttle
    /// every solve's first steps, which is the crawl the recovery leg exists to remove.
    #[must_use]
    pub fn permits_growth(&self) -> bool {
        self.rising == 0
    }

    /// Has the increment risen for [`INCREMENT_RISE_STEPS`] running? CONSUMES the demand.
    ///
    /// Consuming is what makes one sustained rise cost ONE shrink rather than one per step for as
    /// long as the rise lasts - an unconsumed demand would drive alpha to its floor in three more
    /// iterations, which is precisely the over-damping the `meaningful` guard was added to stop.
    pub fn claim_damping(&mut self) -> bool {
        if self.rising < INCREMENT_RISE_STEPS {
            return false;
        }
        self.rising = 0;
        true
    }
}
