//! Event location, checkpoint/rollback and the variable-step BDF2 form — the Rust mirror of
//! `python/numerics_lab/time_integrators/events.py` and its driver's step machinery.
//!
//! A switch, a comparator, a contact: several physics have instants where the problem itself
//! changes, and a fixed-grid march past such an instant integrates a smeared version of it.
//! This module adds the machinery in the only shape `gauss` may honestly carry it — everything
//! here is OPAQUE to what it is marching:
//!
//! * **checkpoint/rollback of opaque state** — an [`IntegratorState`] plus the solution length
//!   and the last step size taken at the same instant. `gauss` owns the integrator history, so
//!   it owns rolling it back; the caller's own state (a device's on/off flag) is the caller's
//!   to snapshot through its own seam. Neither half knows anything about the other's.
//! * **a root-find on an opaque scalar event function** `g(u, t) -> f64`, whose zero is "an
//!   instant worth stopping at". The locator brackets a sign change across a step, bisects it
//!   to the tolerance and then polishes it (Illinois) to the first representable instant at
//!   which the function has flipped, every probe by RE-STEPPING from the checkpoint with a
//!   candidate step size — the probe states are marched, never interpolated, so the located
//!   state is one the integrator could actually have produced.
//!
//! # The nonuniform-history trap, and why this module carries its own BDF2 step form
//!
//! Landing on an event at `t*` and marching on means steps whose size differs from the spacing
//! of the history they differentiate against. Fixed-weight BDF2 assumes uniform spacing: with
//! step `dt` and history spacing `h` its derivative coefficient is off by a factor
//! `(3dt - h)/(2dt)` — an O(1) WRONG EQUATION, not an order reduction. It was measured in
//! development as a probe bisection converging to the bracket edge, locating a 1.0 s crossing
//! at 0.9 s.
//!
//! So any step whose size differs from the previous spacing is prepared with the standard
//! VARIABLE-step BDF2 formula, the derivative of the quadratic through three unevenly spaced
//! points (`Bdf2::prepare` reads the latest of the accepted `IntegratorState::steps`), which
//! reduces to the uniform weights at `h == dt` exactly.
//! Only BDF2 carries the assumption: BDF1 has no second state, and the second-order structural
//! schemes propagate `v`/`a` with formulas already valid at arbitrary `dt`. The variable form
//! is used ONLY when the spacings differ, so an event-free march is bit-identical to a plain
//! one.
//!
//! # The companion trap, which the variable form does NOT fix
//!
//! An event is an instant where the problem CHANGES, so the pre-event history estimates the
//! post-event derivative with contaminated data — the quadratic through the pre-toggle states
//! drags the OLD slope into the first post-event step. Measured on a slope-toggling ramp: the
//! step after the toggle errs by +9.5% of the true value; on a switched buck the inductor
//! ripple loses 1.4%.
//!
//! The honest treatment of a model discontinuity is to RESTART the history at the event. The
//! first post-event step is then BDF1, whose estimate `(u_new - u*) / h` carries no pre-event
//! slope at all — exact for the piecewise-linear-between-events physics a switch produces, and
//! one bounded O(dt^2) step for smooth physics. A ceremonial event (a callback that changes
//! nothing) pays that one BDF1 step for no benefit; that is the price of the semantics,
//! stated rather than hidden. For a second-order integrator the restart CARRIES the landing
//! step's `v`/`a` — continuous state is preserved, only the derivative HISTORY is dropped.

pub mod affine_first_order;
pub mod clock;
pub mod curvature;
pub mod cycle_correction;

use crate::integrators::{IntegratorError, IntegratorState, TimeIntegrator};
use std::fmt;

/// Events tolerated inside ONE nominal cell before the function is declared chattering.
///
/// A genuine circuit sees a handful of crossings per cell at most (a PWM edge and a state
/// ripple); past this the event function is re-triggering on its own zero, which no march can
/// progress past. Sized for the continuous-PI reproduction, where a drive samples its PI at
/// the march's step rate — ~200 legitimately-located samples per nominal cell, a dense but
/// genuine event stream the locator resolves rather than chatter.
pub const MAX_EVENTS_PER_CELL: usize = 512;

/// The locator's smallest probe, in spacings of the two numbers a step adds: no probe is shorter
/// than `MIN_STEP_SPACINGS * max(ulp(t0), ulp(dt_full))` (nor than `sqrt(f64::MIN_POSITIVE)`,
/// whose reciprocal squared stays finite).
///
/// One spacing is the least a step can advance `t`; a step of a single spacing has no interior
/// instant, so a scheme's stage instants `t0 + c * dt` collapse onto its ends. Four spacings put
/// a stage abscissa `c` in `(1/8, 7/8)` on an instant strictly inside the step while the floor
/// stays far below any locatable `tol` (four spacings of `t = 2 ms` are `9e-19 s`). The second
/// term keeps the floor at the resolution of the step size itself when `t0` is (near) zero.
const MIN_STEP_SPACINGS: f64 = 4.0;

/// Every way a march can refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum MarchError {
    /// The event function re-triggered on its own zero past the ceiling.
    Chattering {
        function: usize,
        events_in_cell: usize,
        ceiling: usize,
    },
    /// A bisection that could not narrow the bracket — a guard against an infinite loop, and
    /// a real answer: the crossing is not locatable to the requested tolerance.
    BisectionExhausted { function: usize, iterations: usize },
    /// A step the integrator itself refused.
    Integrator(IntegratorError),
}

impl fmt::Display for MarchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chattering {
                function,
                events_in_cell,
                ceiling,
            } => write!(
                f,
                "event function {function} located {events_in_cell} crossings inside one \
                 nominal cell (ceiling {ceiling}); it is re-triggering on its own zero, which \
                 no march can progress past. Widen the function's hysteresis rather than the \
                 ceiling -- a ceiling raised to admit chatter admits a march that never ends."
            ),
            Self::BisectionExhausted {
                function,
                iterations,
            } => write!(
                f,
                "event function {function}: the bracket did not narrow in {iterations} \
                 bisections, so the crossing is not locatable to the requested tolerance"
            ),
            Self::Integrator(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MarchError {}

impl From<IntegratorError> for MarchError {
    fn from(e: IntegratorError) -> Self {
        Self::Integrator(e)
    }
}

/// The march state at an instant, deep enough that probing past it cannot alias into it.
///
/// The previous spacing is part of the HISTORY — BDF2's weights read it — and it travels inside
/// the state (`IntegratorState::steps`), so a rollback cannot restore the right numbers against the
/// wrong spacing: there is no second copy of the spacing to forget.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    state: IntegratorState,
    n_points: usize,
}

impl Checkpoint {
    /// Snapshot the integrator history.
    ///
    /// The vectors are CLONED. Rust would not let a rollback restore an alias the way Python
    /// can, but the clone is still load-bearing: a probe step mutates its own copy, and a
    /// checkpoint sharing storage with the live march would be rewritten by the thing it
    /// exists to undo.
    #[must_use]
    pub fn take(state: &IntegratorState, n_points: usize) -> Self {
        Self {
            state: state.clone(),
            n_points,
        }
    }

    /// The history to resume from, its spacing included.
    #[must_use]
    pub fn restore(&self) -> IntegratorState {
        self.state.clone()
    }

    /// How many solution points existed when this checkpoint was taken — everything past it is
    /// retracted on rollback, because a retracted point is no longer a step OF the solution.
    #[must_use]
    pub const fn n_points(&self) -> usize {
        self.n_points
    }
}

/// The locator's sign bit: `g >= 0`. A landing exactly on zero reads as the FAR side, so a
/// probe that lands precisely on the crossing is accepted rather than bisected forever.
#[must_use]
pub fn event_sign(value: f64) -> bool {
    value >= 0.0
}

/// One located crossing: which event function, and when.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Event {
    pub function: usize,
    pub time: f64,
}

/// How hard the locator is allowed to work, and how close it must get.
///
/// A struct rather than two more positional floats: `tol` and a probe count are both numbers,
/// and a call site that transposed them would compile and then locate every crossing at the
/// bracket edge — the exact failure mode the variable-step form above exists to prevent, wearing
/// a different hat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bisection {
    /// Bracket width the bisection must reach, in units of TIME: the located instant is within
    /// it of the crossing even before the polish (see [`locate_event`]) narrows it to the first
    /// representable flipped instant. A `tol` finer than `t` can tell is met by its spacing: a
    /// bracket with no probe-able instant left inside is resolved, never exhausted.
    pub tol: f64,
    /// Probes allowed before the crossing is declared unlocatable. Bisection halves the bracket
    /// each probe, so it needs `log2(dt_full / tol)` rounded up; the polish spends what is left,
    /// a handful for a smooth `g`.
    pub max_probes: usize,
}

impl Default for Bisection {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_probes: 200,
        }
    }
}

/// Locate the earliest crossing of any event function inside a step, by RE-STEPPING.
///
/// `step_to(dt) -> u` marches one candidate step of size `dt` from the checkpointed history and
/// returns the resulting state; `g(u, t, i)` evaluates event function `i`. The caller owns both,
/// and this function learns nothing about either.
///
/// Every probe is a step SIZE, never a point on an interpolant: the located state is one the
/// integrator could actually have produced, so the caller's `on_event` sees a state consistent
/// with the scheme rather than a linear blend of two that straddle it. Each crossing is found in
/// two phases over the same probes:
///
/// 1. **bisection** narrows the sign-change bracket to `tol` wide — the GUARANTEE, robust to any
///    `g`, refused as [`MarchError::BisectionExhausted`] when `max_probes` cannot reach it;
/// 2. **polish**: Illinois regula falsi on the final bracket, with Brent's guard (two probes that
///    do not together halve the bracket earn a bisection), narrows it until no representable
///    instant lies strictly between its ends, spending the probes bisection left over. A smooth
///    `g` takes a handful of probes; a ragged one is bounded by the guard.
///
/// # The probes live on the instant grid
///
/// A state resolves the step size `dt` far below the spacing of `t` (at `t = 2 ms`, `ulp(t)` is
/// `2.2e-19 s` while `ulp(dt)` near `1 us` is `2e-22 s`), but the caller can only name an instant
/// by `t`. So every probe past the full step lands on an instant `t` with `t0 + dt == t` and
/// `t - t0 == dt`, both rounded: `Event::time - t0` re-steps to exactly the probe that found the
/// function flipped, and never to a neighbor on the unflipped side. The full step's own end
/// rounds too: when `t0 + dt_full` does not name `dt_full` back, the bracket ends on the first
/// step past it that does (one probe more), so a crossing between the step to the end instant
/// and `dt_full` lands on the instant past it, never on the unflipped end. And no probe is
/// shorter than four spacings of `t0` and of `dt_full` (nor `sqrt(f64::MIN_POSITIVE)`): the floor instant. A
/// step of a single spacing of `t` has no instant inside for a scheme's stages, and its state
/// increment drowns in the rounding of the state.
///
/// A crossing closer to the step's start than the floor is still this step's event (the start
/// reads unflipped, the end flipped; dropping it would lose it), and lands on the floor instant,
/// the earliest a step can reach. One exactly ON the start already reads flipped there (a zero
/// reads as `g >= 0`) and so was the previous step's event, not this one's.
///
/// # The returned instant
///
/// [`Event::time`] is the FIRST instant of that grid at which the indicator has flipped:
/// [`event_sign`] of `g` there differs from its sign at the step's start, and at the instant just
/// before it does not. So a caller recording limits at that instant gets both sides right — the
/// LEFT limit is the old segment, the RIGHT limit the new one — and a sample taken exactly at the
/// true crossing reads the side [`event_sign`] gives it (a zero reads as `g >= 0`). The right end
/// of a `tol`-wide bracket alone lands up to `tol` past the crossing, where a sample exactly at the
/// crossing reads the old segment. Should the polish run out of probes, the instant is still a
/// flipped one within `tol` of the crossing.
///
/// Returns `None` when no function changes sign across the full step.
///
/// # Errors
/// [`MarchError::BisectionExhausted`] when the bracket does not narrow to `tol` within
/// `max_probes`; whatever `step_to` refuses.
pub fn locate_event<S, G>(
    t0: f64,
    dt_full: f64,
    g_at_start: &[f64],
    mut step_to: S,
    mut g: G,
    n_functions: usize,
    bisection: Bisection,
) -> Result<Option<Event>, MarchError>
where
    S: FnMut(f64) -> Result<Vec<f64>, MarchError>,
    G: FnMut(&[f64], f64, usize) -> f64,
{
    let u_end = step_to(dt_full)?;
    let t_end = t0 + dt_full;
    let g_end: Vec<f64> = (0..n_functions).map(|i| g(&u_end, t_end, i)).collect();
    // The earliest crossing wins: two functions can both flip across one step and only the
    // first is a step the march may take.
    let crossed: Vec<usize> = (0..n_functions)
        .filter(|&i| event_sign(g_at_start[i]) != event_sign(g_end[i]))
        .collect();
    if crossed.is_empty() {
        return Ok(None);
    }

    // The full step need not be one `t` names back: `t0 + dt_full` rounds. The bracket's end is
    // then the first step past it that is ([`named_step_past`]), probed once for all.
    let named_end = match named_step_past(t0, dt_full) {
        Some(dt) => {
            let u = step_to(dt)?;
            let g_named: Vec<f64> = crossed.iter().map(|&i| g(&u, t0 + dt, i)).collect();
            Some((dt, g_named))
        }
        None => None,
    };

    let mut best: Option<Event> = None;
    for (k, i) in crossed.into_iter().enumerate() {
        // Flipped there, the named step is the bracket's end. Not flipped, the indicator flipped
        // back within one spacing of `t` past the full step, and the full step stays the end.
        let (hi, g_hi) = match &named_end {
            Some((dt, g_named)) if event_sign(g_named[k]) != event_sign(g_at_start[i]) => {
                (*dt, g_named[k])
            }
            _ => (dt_full, g_end[i]),
        };
        let mut bracket = Bracket {
            t0,
            lo: 0.0,
            g_lo: g_at_start[i],
            hi,
            g_hi,
            sign_lo: event_sign(g_at_start[i]),
            floor: floor_instant(t0, dt_full),
        };
        let mut probe = |dt: f64| -> Result<f64, MarchError> {
            let u = step_to(dt)?;
            Ok(g(&u, t0 + dt, i))
        };
        let spent = bracket.bisect(bisection, i, &mut probe)?;
        bracket.polish(bisection.max_probes - spent, &mut probe)?;
        // `hi` is the first step size at which the sign has FLIPPED, so it is the crossing.
        let candidate = Event {
            function: i,
            time: t0 + bracket.hi,
        };
        if best.is_none_or(|b| candidate.time < b.time) {
            best = Some(candidate);
        }
    }
    Ok(best)
}

/// One function's sign-change bracket, in step sizes from `t0`: `lo` reads the start's side, `hi`
/// the flipped one, and `g_lo`/`g_hi` the indicator there (Illinois scales them; the secant reads
/// only their ratio).
struct Bracket {
    t0: f64,
    lo: f64,
    g_lo: f64,
    hi: f64,
    g_hi: f64,
    sign_lo: bool,
    /// The earliest instant a probe may reach ([`floor_instant`]).
    floor: f64,
}

/// The step from `t0` that lands on instant `t` and that `t` names back: `dt` with
/// `t0 + dt == t` and `t - t0 == dt`, both rounded. `None` when rounding breaks the round trip
/// (at most one of two adjacent instants, a tie rounding to the even neighbor).
#[allow(clippy::float_cmp)] // the round trip is exact by definition
fn step_to_instant(t0: f64, t: f64) -> Option<f64> {
    let dt = t - t0;
    (dt > 0.0 && t0 + dt == t).then_some(dt)
}

/// When `t0 + dt` does not name `dt` back ([`step_to_instant`]), the first step past `dt` that
/// its instant does: the step to the instant `t0 + dt` rounds up to, or to the one past the
/// instant it rounds down to. `None` when `dt` is itself such a step.
#[allow(clippy::float_cmp)] // `dt` either round-trips exactly or does not
fn named_step_past(t0: f64, dt: f64) -> Option<f64> {
    if step_to_instant(t0, t0 + dt) == Some(dt) {
        return None;
    }
    let mut t = (t0 + dt).next_down();
    loop {
        match step_to_instant(t0, t) {
            Some(step) if step > dt => return Some(step),
            _ => t = t.next_up(),
        }
    }
}

/// The earliest instant a probe may reach: the first one whose step from `t0` is at least
/// [`MIN_STEP_SPACINGS`] spacings of `t0` and of `dt_full`, and at least `sqrt(MIN_POSITIVE)`.
fn floor_instant(t0: f64, dt_full: f64) -> f64 {
    let spacing = (t0.next_up() - t0).max(dt_full.next_up() - dt_full);
    let min_step = (MIN_STEP_SPACINGS * spacing).max(f64::MIN_POSITIVE.sqrt());
    let mut t = t0 + min_step;
    while step_to_instant(t0, t).is_none_or(|dt| dt < min_step) {
        t = t.next_up();
    }
    t
}

impl Bracket {
    /// Probe step size `dt` and keep the half that still changes sign. Returns whether `lo` moved.
    fn take<P>(&mut self, dt: f64, probe: &mut P) -> Result<bool, MarchError>
    where
        P: FnMut(f64) -> Result<f64, MarchError>,
    {
        let value = probe(dt)?;
        let moved_lo = event_sign(value) == self.sign_lo;
        if moved_lo {
            (self.lo, self.g_lo) = (dt, value);
        } else {
            (self.hi, self.g_hi) = (dt, value);
        }
        Ok(moved_lo)
    }

    /// Phase 1: halve the bracket to `tol` wide. Returns the probes spent.
    // `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
    #[allow(clippy::manual_midpoint)]
    fn bisect<P>(
        &mut self,
        bisection: Bisection,
        function: usize,
        probe: &mut P,
    ) -> Result<usize, MarchError>
    where
        P: FnMut(f64) -> Result<f64, MarchError>,
    {
        let mut spent = 0;
        while self.hi - self.lo > bisection.tol {
            // No instant left inside: resolved as finely as `t` can tell, whatever `tol` asked.
            let Some(dt) = self.probe_step(0.5 * (self.lo + self.hi)) else {
                break;
            };
            if spent == bisection.max_probes {
                return Err(MarchError::BisectionExhausted {
                    function,
                    iterations: bisection.max_probes,
                });
            }
            self.take(dt, probe)?;
            spent += 1;
        }
        Ok(spent)
    }

    /// The step a probe aimed at step size `aim` takes: to the instant nearest `t0 + aim` that
    /// lies strictly between the bracket's instants, no earlier than the floor, and names its
    /// step back ([`step_to_instant`]). Every probe thus narrows the bracket in `t`, never below
    /// the spacing of `t`, and `Event::time - t0` re-steps to the very probe that flipped.
    /// `None` once no such instant is left: the bracket is resolved.
    fn probe_step(&self, aim: f64) -> Option<f64> {
        let low = (self.t0 + self.lo).next_up().max(self.floor);
        let high = (self.t0 + self.hi).next_down();
        if low > high {
            return None;
        }
        let t = (self.t0 + aim).clamp(low, high);
        // A tie can break the round trip of one instant, never of both its neighbors.
        [t, t.next_up(), t.next_down()]
            .into_iter()
            .filter(|t| (low..=high).contains(t))
            .filter_map(|t| step_to_instant(self.t0, t))
            .find(|&dt| dt > self.lo && dt < self.hi)
    }

    /// Phase 2: Illinois regula falsi with Brent's guard, down to the resolved bracket, within
    /// `budget` probes.
    #[allow(clippy::manual_midpoint)]
    fn polish<P>(&mut self, budget: usize, probe: &mut P) -> Result<(), MarchError>
    where
        P: FnMut(f64) -> Result<f64, MarchError>,
    {
        // Which end moved last: when the same end moves twice, Illinois halves the OTHER end's
        // value so the secant stops creeping in from one side.
        let mut last_moved_lo: Option<bool> = None;
        // Widths since the guard last fired: two probes that did not together halve the bracket
        // earn a bisection, so a ragged `g` still narrows.
        let mut widths = vec![self.hi - self.lo];
        for _ in 0..budget {
            let width = self.hi - self.lo;
            let stalled = widths.len() >= 3 && width > 0.5 * widths[widths.len() - 3];
            let secant = self.hi - self.g_hi * width / (self.g_hi - self.g_lo);
            let aim = if stalled || !secant.is_finite() {
                widths.clear();
                0.5 * (self.lo + self.hi)
            } else {
                secant
            };
            // Strictly inside, so every probe narrows: a converged secant sitting on an end is
            // pulled one instant in, which is the probe that proves that end.
            let Some(dt) = self.probe_step(aim) else {
                break;
            };
            let moved_lo = self.take(dt, probe)?;
            if last_moved_lo == Some(moved_lo) {
                if moved_lo {
                    self.g_hi *= 0.5;
                } else {
                    self.g_lo *= 0.5;
                }
            }
            last_moved_lo = Some(moved_lo);
            widths.push(self.hi - self.lo);
        }
        Ok(())
    }
}

/// Counts crossings inside one nominal cell and refuses a function that re-triggers on its own
/// zero.
///
/// A ceiling rather than a bare counter, because the failure it catches is unbounded: without
/// it a chattering function makes the march take smaller and smaller steps forever, which reads
/// from outside as a hang rather than as a wrong answer.
#[derive(Debug, Clone)]
pub struct ChatterGuard {
    ceiling: usize,
    cell_index: usize,
    seen: usize,
}

impl Default for ChatterGuard {
    fn default() -> Self {
        Self::new(MAX_EVENTS_PER_CELL)
    }
}

impl ChatterGuard {
    #[must_use]
    pub const fn new(ceiling: usize) -> Self {
        Self {
            ceiling,
            cell_index: 0,
            seen: 0,
        }
    }

    /// Record one located event in nominal cell `cell_index`.
    ///
    /// # Errors
    /// [`MarchError::Chattering`] once one cell exceeds the ceiling.
    pub fn observe(&mut self, cell_index: usize, function: usize) -> Result<(), MarchError> {
        if cell_index != self.cell_index {
            self.cell_index = cell_index;
            self.seen = 0;
        }
        self.seen += 1;
        if self.seen > self.ceiling {
            return Err(MarchError::Chattering {
                function,
                events_in_cell: self.seen,
                ceiling: self.ceiling,
            });
        }
        Ok(())
    }

    /// Events counted so far in the current cell — the number the error would report.
    #[must_use]
    pub const fn seen_in_cell(&self) -> usize {
        self.seen
    }
}

/// Restart the history at an event, preserving continuous state and dropping the derivative
/// history.
///
/// This is the companion-trap treatment from the module docs, as a function rather than as a
/// paragraph: the first post-event step becomes BDF1, so no pre-event slope reaches it. For a
/// second-order integrator `v`/`a` are CARRIED — the physical state did not jump, only the
/// model did.
///
/// # Errors
/// Whatever the integrator's `start` refuses.
pub fn restart_at_event(
    integrator: &dyn TimeIntegrator,
    landed: &IntegratorState,
    t_event: f64,
) -> Result<IntegratorState, IntegratorError> {
    integrator.start(
        landed.last_u().to_vec(),
        t_event,
        landed.v.clone(),
        landed.a.clone(),
    )
}

#[cfg(test)]
mod tests;
