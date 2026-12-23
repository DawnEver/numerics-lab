"""Trust-region primitives: the agreement ratio, the radius update, and the dogleg step.

The model is ``m(p) = g . p + 1/2 p . B p`` inside ``||p|| <= radius``. Each primitive is computed by the Rust
core (``crates/numerics/src/nonlinear/trust_region.rs``, whose dogleg path is the one the least-squares dogleg
also walks) and declared here. The matrix-free subproblem solver, Steihaug-CG, lives with the other Krylov
methods (:func:`numerics_lab.linear.krylov.steihaug_cg`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from numerics_lab import _native

__all__ = ['agreement', 'dogleg', 'update_radius']

Vector = NDArray[np.float64]


def agreement(actual_reduction: float, predicted_reduction: float) -> float:
    """``rho = actual / predicted``; a non-positive prediction is no model at all and reads ``-inf``."""
    return _native.agreement(actual_reduction, predicted_reduction)


def update_radius(
    radius: float,
    rho: float,
    step_norm: float,
    *,
    max_radius: float,
    poor: float | None = None,
    good: float | None = None,
    shrink: float | None = None,
    grow: float | None = None,
) -> float:
    """The next radius (Nocedal and Wright, Algorithm 4.1).

    ``rho < poor`` shrinks to ``shrink * step_norm``; ``rho > good`` with the step ON the boundary grows to
    ``min(grow * radius, max_radius)``; otherwise the radius is kept. Whether to ACCEPT the step is the
    caller's separate decision (usually ``rho > eta`` for a small ``eta``). A threshold or factor left
    ``None`` is Nocedal and Wright's, as the Rust ``RadiusRule::new`` states it; thresholds not ordered
    ``0 < poor < good < 1`` are a ``ValueError``.
    """
    return _native.update_radius(radius, rho, step_norm, max_radius, poor, good, shrink, grow)


def dogleg(
    gradient: Vector,
    hessian_apply: Callable[[Vector], Vector],
    newton_step: Vector,
    radius: float,
) -> Vector:
    """The dogleg step for a POSITIVE DEFINITE model: Newton inside, else the path through the Cauchy point.

    ``newton_step`` is ``-B^{-1} g``, solved by the caller (the factorization is its choice); ``hessian_apply``
    is ``v -> B v``, called once and only when the Newton step does not fit. The path runs from 0 to the
    unconstrained Cauchy point ``-(g.g / g.Bg) g`` and on to the Newton step; the step is where it leaves the
    ball. A model with ``g . B g <= 0`` is a ``ValueError`` naming the indefinite-curvature door.
    """
    return _native.dogleg(gradient, hessian_apply, newton_step, radius)
