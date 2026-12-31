"""Line searches along a given direction: backtracking, Armijo, strong Wolfe, and the energy-slope search.

Every search here asks only for the function along the ray, ``phi(step)`` (and ``phi'(step)`` where
the condition needs it); none knows what a residual, an energy or a design variable is. The Newton
strategies and the implicit time step are callers, not owners.

- :func:`backtracking` -- try ``1, shrink, shrink**2, ...`` and take the first trial the caller's
  predicate accepts. A trial may be UNEVALUABLE (the caller returns ``None``): it is rejected like
  any other and the search shrinks.
- :func:`sufficient_decrease` / :func:`armijo` -- the Armijo predicate
  ``phi(step) <= phi(0) + c1 step phi'(0)``, and the backtracking search over it.
- :func:`strong_wolfe` -- a step satisfying the strong Wolfe conditions (Nocedal and Wright,
  Algorithms 3.5 and 3.6, cubic interpolation in the zoom with a bisection safeguard).
- :func:`directional_line_search` -- the energy-slope search: the step minimizing a convex potential
  along the ray, judged on its derivative ``phi'(s) = R(u + s step) . step`` alone.

Every search is computed by the Rust core (``crates/numerics/src/nonlinear/line_search.rs``); this
module declares the Python surface and adapts the callbacks. The energy-slope search is
``numerics::nonlinear::line_search::directional_line_search``, spending at most
``numerics::nonlinear::line_search::DIRECTIONAL_EVALS`` secant evaluations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from numerics_lab import _native

__all__ = [
    'Backtrack',
    'TrialNotEvaluable',
    'WolfeSearchFailed',
    'WolfeStep',
    'armijo',
    'backtracking',
    'directional_line_search',
    'strong_wolfe',
    'sufficient_decrease',
]

T = TypeVar('T')


class TrialNotEvaluable(RuntimeError):
    """Raised by a problem's ``residual`` when a line-search TRIAL point has no value to give.

    A trial is speculative: an inner root that does not exist there (the condensed field-circuit residual), or a
    constitutive law that cannot certify its evaluation there. Every search here REJECTS such a trial exactly as
    one that fails its test, and shrinks -- only a point a search returns must evaluate.
    """


@dataclass(frozen=True)
class Backtrack[T]:
    """What a backtracking search found.

    ``accepted``: the predicate accepted ``trial`` at ``step``. Otherwise the search EXHAUSTED its
    tries: ``step`` is the NEXT, untried length (``shrink**tries``), and ``trial`` is the last trial
    evaluated, ``None`` when that one could not be evaluated. ``first`` is the full step's trial
    (``None`` if it could not be evaluated); a caller that falls back to the full step reads it here
    rather than evaluating it twice.
    """

    step: float
    trial: T | None
    accepted: bool
    first: T | None


def backtracking[T](
    trial: Callable[[float], T | None],
    accept: Callable[[float, T], bool],
    *,
    tries: int,
    shrink: float = 0.5,
) -> Backtrack[T]:
    """Evaluate ``trial(step)`` at ``1, shrink, shrink**2, ...`` (``tries`` of them); the first accepted wins.

    ``trial`` returns ``None`` for a point it cannot evaluate; that trial is rejected and the search
    shrinks. The step lengths are formed by repeated multiplication, so with ``shrink = 0.5`` every
    length is exact.
    """
    return Backtrack(*_native.backtracking(trial, accept, tries, shrink))


def sufficient_decrease(phi0: float, slope0: float, *, c1: float = 1e-4) -> Callable[[float, float], bool]:
    """The Armijo predicate ``(step, phi) -> phi`` finite and ``<= phi0 + c1 step slope0``.

    ``slope0`` is ``phi'(0)``, never positive: along an ascent direction no step decreases. A zero slope
    (a merit already at zero) asks only that the trial not rise; a non-finite one accepts nothing.
    """
    return _native.SufficientDecrease(phi0, slope0, c1)


def armijo(
    phi: Callable[[float], float | None],
    phi0: float,
    slope0: float,
    *,
    c1: float = 1e-4,
    shrink: float = 0.5,
    tries: int = 30,
) -> Backtrack[float]:
    """Backtrack along a descent direction until the Armijo sufficient-decrease condition holds."""
    return Backtrack(*_native.armijo(phi, phi0, slope0, c1, shrink, tries))


@dataclass(frozen=True)
class WolfeStep:
    """A step satisfying the strong Wolfe conditions, with ``phi`` and ``phi'`` there.

    ``capped`` marks More and Thuente's ``stpmax`` exit: the step IS ``max_step``, sufficient
    decrease holds there and ``phi`` still falls, so no larger step may be tried and the curvature
    condition is not met. A box-capped method (L-BFGS-B) takes it; an unbounded caller never sees it
    unless it set ``max_step``.
    """

    step: float
    phi: float
    slope: float
    evaluations: int
    capped: bool = False


#: No step satisfying the strong Wolfe conditions was found: the ray offers no descent, the evaluation budget ran
#: out, or the zoom bracket collapsed. Raised by the Rust core, which owns the class; the message names which.
WolfeSearchFailed = _native.WolfeSearchFailed


def strong_wolfe(
    phi_and_slope: Callable[[float], tuple[float, float]],
    phi0: float,
    slope0: float,
    *,
    c1: float = 1e-4,
    c2: float = 0.9,
    step: float = 1.0,
    max_step: float = 1e10,
    max_evaluations: int = 30,
) -> WolfeStep:
    """A step ``a`` with ``phi(a) <= phi0 + c1 a phi'(0)`` and ``|phi'(a)| <= c2 |phi'(0)|``.

    Nocedal and Wright, Algorithm 3.5 (bracketing, the step doubling up to ``max_step``) and 3.6
    (zoom: a cubic interpolant kept inside the central 80 % of the bracket, else bisection), in the
    Rust core. ``phi_and_slope(a)`` returns the tuple ``(phi(a), phi'(a))``; a non-finite ``phi`` fails
    sufficient decrease and is zoomed past. A step that reaches ``max_step`` still falling is returned
    ``capped`` (see :class:`WolfeStep`). Raises :class:`WolfeSearchFailed` when ``phi'(0)`` is not
    strictly negative (``-0.0``, ``0.0``, positive or NaN alike: there is no descent to search along --
    whether the point is converged is the caller's question, not the search's), when the budget runs
    out, or when the zoom bracket collapses (no float lies strictly inside it, as at a jump in
    ``phi``); ``ValueError`` unless ``0 < c1 < c2 < 1``; never returns an uncapped step that fails a
    condition. An exception ``phi_and_slope`` raises passes through unchanged.
    """
    found = _native.strong_wolfe(phi_and_slope, phi0, slope0, c1, c2, step, max_step, max_evaluations)
    return WolfeStep(*found)


def directional_line_search(residual, u, step, r0, *, curvature: float = 0.5, endpoint=None):
    """Minimize the step's ENERGY along ``step`` using only residuals: ``phi'(s) = R(u + s step) . step``.

    For a residual that IS the gradient of a convex potential (a magnetostatic step with a monotone
    law: the variational play, a monotone B-H curve, ``sigma/dt`` mass), ``phi`` is convex along the
    ray, so its minimizer is the root of the nondecreasing ``phi'``. Judging a step by ``|R|``
    instead is not a merit of that problem -- on a law with kinks the Newton direction need not
    lower ``|R|`` at all, measured on case_a with the hysteretic steel: full steps 4e2 -> 5e3,
    100 iterations at ~10 % each. Differences of the potential itself would cancel to round-off
    near the root; its DERIVATIVE does not. The full step is taken when ``phi'(1) <= 0``, or when
    ``0 < phi'(1) <= curvature |phi'(0)|`` and it lowers ``|R|`` (a smooth Newton finish); otherwise
    a bracketed Illinois secant stops at a LOW-side point ``-curvature |phi'(0)| <= phi'(s) <= 0``.
    A non-descent direction (``phi'(0) >= 0``) is taken whole: there is nothing to minimize along it.

    A trial the problem cannot evaluate (:class:`TrialNotEvaluable`) is REJECTED like an overshoot: it
    closes the bracket from above without a slope, and the next trial bisects toward the low end. Only a
    point that evaluated is ever returned; a step none of whose trials evaluates raises.

    An explicit bounded ``endpoint`` owns the direction (pass ``step=None``) and
    is retained exactly. Its segment is a convex combination, not a subtraction
    and re-addition of a discarded huge step. Ordinary finite dot/norm arithmetic
    is unchanged; an unrepresentable direction or overflow uses exact finite-input
    slope arithmetic, without discarding small components through rescaling.
    """
    if endpoint is not None:
        endpoint = np.asarray(endpoint)
        if endpoint.shape != np.shape(u) or not np.isrealobj(endpoint) or not np.isfinite(endpoint).all():
            msg = 'a directional endpoint must be a same-shape finite real state'
            raise ValueError(msg)
        if step is not None:
            msg = 'an explicit endpoint owns its direction; do not also supply a step'
            raise ValueError(msg)
        start = np.asarray(u)
        if start.shape != endpoint.shape or not np.isrealobj(start) or not np.isfinite(start).all():
            msg = 'a directional start must be a same-shape finite real state'
            raise ValueError(msg)
        flat_step, flat_endpoint = None, np.ravel(endpoint).astype(float)
    else:
        direction = np.asarray(step)
        if direction.shape != np.shape(u) or not np.isrealobj(direction) or not np.isfinite(direction).all():
            msg = 'a directional step must be a same-shape finite real vector'
            raise ValueError(msg)
        flat_step, flat_endpoint = np.ravel(direction).astype(float), None
    if np.size(r0) != np.size(u) or not np.isrealobj(r0) or not np.isfinite(r0).all():
        msg = 'a directional starting residual must be an aligned finite real vector'
        raise ValueError(msg)
    shape, size = np.shape(u), np.size(r0)

    def flat_residual(point):
        try:
            value = np.asarray(residual(point.reshape(shape)))
        except TrialNotEvaluable:
            return None
        if value.size != size or not np.isrealobj(value):
            msg = 'a directional trial residual must be an aligned real vector'
            raise ValueError(msg)
        return np.ravel(value)

    start = np.ravel(np.asarray(u, dtype=float))
    found = _native.directional_line_search(
        flat_residual, start, flat_step, flat_endpoint, np.ravel(np.asarray(r0, dtype=float)), curvature
    )
    if found is None:
        msg = 'no trial along the step evaluates'
        raise TrialNotEvaluable(msg)
    return found.reshape(shape)
