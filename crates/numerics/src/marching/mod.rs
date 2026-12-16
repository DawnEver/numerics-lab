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
//! points (`Bdf2::prepare` reads it off `IntegratorState::h`), which reduces to the uniform weights at `h == dt` exactly.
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
/// the state (`IntegratorState::h`), so a rollback cannot restore the right numbers against the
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
    /// representable flipped instant.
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
/// # The returned instant
///
/// [`Event::time`] is the FIRST representable instant at which the indicator has flipped:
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

    let mut best: Option<Event> = None;
    for i in crossed {
        let mut bracket = Bracket {
            t0,
            lo: 0.0,
            g_lo: g_at_start[i],
            hi: dt_full,
            g_hi: g_end[i],
            sign_lo: event_sign(g_at_start[i]),
            min_step: (dt_full * f64::EPSILON).max(f64::MIN_POSITIVE.sqrt()),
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
    /// Smallest positive step size polish will probe (`max(dt_full * eps, sqrt(MIN_POSITIVE))`),
    /// fixed from the nominal step so a crossing at `lo == 0` never shrinks to a subnormal step
    /// whose reciprocal squared overflows an implicit integrator's residual norm.
    min_step: f64,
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
            if spent == bisection.max_probes {
                return Err(MarchError::BisectionExhausted {
                    function,
                    iterations: bisection.max_probes,
                });
            }
            self.take(0.5 * (self.lo + self.hi), probe)?;
            spent += 1;
        }
        Ok(spent)
    }

    /// Strict interior bounds `(low, high)` for a polish probe: every `dt` in `[low, high]`
    /// strictly advances `t0 + lo`, stays strictly before `t0 + hi`, and stays above the
    /// subnormal floor so implicit integrators never overflow `1 / dt` (e.g. `0.0.next_up()`
    /// = `5e-324` when a crossing sits at `lo == 0.0`). Returns `None` when the bracket is
    /// already resolved.
    fn inner_bounds(&self) -> Option<(f64, f64)> {
        let t_lo = self.t0 + self.lo;
        let t_hi = self.t0 + self.hi;
        if self.lo.next_up() >= self.hi || t_lo.next_up() >= t_hi {
            return None;
        }
        let mut low = self
            .lo
            .next_up()
            .max(t_lo.next_up() - self.t0)
            .max(self.min_step);
        while low < self.hi && self.t0 + low <= t_lo {
            low = low.next_up();
        }
        let mut high = self.hi.next_down().min(t_hi.next_down() - self.t0);
        while high > low && self.t0 + high >= t_hi {
            high = high.next_down();
        }
        if low <= high && low > self.lo && high < self.hi {
            Some((low, high))
        } else {
            None
        }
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
            let Some((low, high)) = self.inner_bounds() else {
                break;
            };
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
            // pulled one representable instant in, which is the probe that proves that end.
            let dt = aim.clamp(low, high);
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
