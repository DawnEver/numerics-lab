"""Matrix-free Krylov methods: CG, MINRES, and Steihaug's truncated CG, computed by the Rust core.

Each takes the operator as a callable ``v -> A v`` (or anything with ``@``), so an assembled matrix,
a ``LinearOperator`` and a Jacobian-free product all work. These are the PUBLIC primitives an
optimizer composes (a Newton-CG inner solve, a trust-region subproblem); the registry's ``cg`` and
``minres`` backends (:data:`numerics_lab.linear.LINEAR_SOLVER_REGISTRY`) are the solve seam's own
and are characterized by the linear goldens.

- :func:`conjugate_gradient` -- symmetric positive definite ``A``.
- :func:`minres` -- symmetric, possibly indefinite ``A`` (Paige and Saunders).
- :func:`steihaug_cg` -- the trust-region subproblem ``min g.p + 1/2 p.B p`` s.t. ``||p|| <= radius``,
  stopping on the boundary or at negative curvature.

Convergence is ``||b - A x|| <= max(rtol ||b||, atol)``. The recurrences are
``crates/numerics/src/linear/krylov.rs``'s, shared with the registry backends:
``numerics::linear::krylov::conjugate_gradient``, ``numerics::linear::krylov::minres`` and
``numerics::linear::krylov::steihaug_cg``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from numerics_lab import _native

__all__ = ['KrylovSolution', 'SteihaugStep', 'conjugate_gradient', 'minres', 'steihaug_cg']

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class KrylovSolution:
    """``x``, the iterations taken, and whether the residual met its bar (``residual_norm`` is the true one)."""

    x: Vector
    iterations: int
    converged: bool
    residual_norm: float


def _operator(a) -> Callable[[Vector], Vector]:
    if callable(a):
        return lambda v: np.asarray(a(v), dtype=float)
    return lambda v: np.asarray(a @ v, dtype=float)


def conjugate_gradient(
    a, b: Vector, *, x0: Vector | None = None, rtol: float = 1e-10, atol: float = 0.0, max_iterations: int | None = None
) -> KrylovSolution:
    """Hestenes-Stiefel CG for a symmetric positive definite ``a``."""
    return KrylovSolution(*_native.conjugate_gradient(_operator(a), b, x0, rtol, atol, max_iterations))


def minres(
    a, b: Vector, *, x0: Vector | None = None, rtol: float = 1e-10, atol: float = 0.0, max_iterations: int | None = None
) -> KrylovSolution:
    """MINRES (Paige and Saunders) for a symmetric, possibly indefinite ``a``: minimizes ``||b - A x||`` on the Krylov space."""
    return KrylovSolution(*_native.minres(_operator(a), b, x0, rtol, atol, max_iterations))


@dataclass(frozen=True)
class SteihaugStep:
    """The subproblem's step, why the iteration stopped, and how many CG iterations it took."""

    step: Vector
    stop: Literal['converged', 'boundary', 'negative_curvature', 'max_iterations']
    iterations: int


def steihaug_cg(
    hessian, gradient: Vector, radius: float, *, rtol: float = 1e-8, max_iterations: int | None = None
) -> SteihaugStep:
    """Steihaug-Toint truncated CG for ``min g.p + 1/2 p.B p`` subject to ``||p|| <= radius``.

    Stops when the model gradient ``g + B p`` falls below ``rtol ||g||``, when an iterate would leave
    the ball (the step is cut at the boundary), or when ``d.B d <= 0`` (the step follows ``d`` to the
    boundary: negative curvature is descent all the way out).
    """
    return SteihaugStep(*_native.steihaug_cg(_operator(hessian), gradient, radius, rtol, max_iterations))
