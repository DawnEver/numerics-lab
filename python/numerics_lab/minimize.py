"""The one unconstrained minimizer: limited-memory BFGS on an L-BFGS memory and a strong-Wolfe search, in Rust.

``minimize_lbfgs(fun_and_grad, x0)`` minimizes a smooth ``f`` with ``fun_and_grad(x) -> (f, grad)``.
The direction is the two-loop recursion over the last ``memory`` secant pairs on ``H0 = gamma I``
(``gamma = s.y / y.y`` of the newest pair); the step is a strong-Wolfe search. A pair whose curvature
``y.s`` is not positive is skipped, and a direction that is not descent is replaced by ``-grad``.

It stops CONVERGED when ``|grad|_inf <= rtol |grad(x0)|_inf`` (reason ``'rtol'``) or ``<= atol``
(``'atol'``), both declared by the caller; otherwise on ``max_iter`` or when the line search fails
(:class:`WolfeSearchFailed`), each named in ``reason`` and never reported as convergence. A step the
search returns ``capped`` is taken like any other (it satisfies sufficient decrease).

The descent runs in the Rust core (``crates/numerics/src/nonlinear/lbfgs.rs``), calling ``fun_and_grad`` back
for every point; ``fun_and_grad`` returns the tuple ``(f, grad)`` and an exception it raises passes through.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from numerics_lab import _native

__all__ = ['MinimizeResult', 'minimize_lbfgs']

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class MinimizeResult:
    """Where the descent stopped, ``f`` and its gradient there, the work spent, and why it stopped."""

    x: Vector
    fun: float
    grad: Vector
    iterations: int
    evaluations: int
    converged: bool
    reason: str


def minimize_lbfgs(
    fun_and_grad: Callable[[Vector], tuple[float, Vector]],
    x0: Vector,
    *,
    memory: int = 10,
    rtol: float = 1e-8,
    atol: float = 0.0,
    max_iter: int = 1000,
) -> MinimizeResult:
    """Minimize ``f`` from *x0*; see the module docstring for the stop rules.

    ``ValueError`` for ``memory < 1``, for tolerances that declare no bar, and for a gradient whose length is not
    the point's.
    """
    return MinimizeResult(*_native.minimize_lbfgs(fun_and_grad, x0, memory, rtol, atol, max_iter))
