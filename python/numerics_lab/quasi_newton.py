"""Quasi-Newton secant updates: the secant pair, the two-loop recursion and L-BFGS pair memory, and Broyden.

A secant pair is ``s = x_{k+1} - x_k`` and ``y = g_{k+1} - g_k`` (``g`` a gradient or a residual).
Every form here is MATRIX-FREE: :func:`two_loop` applies the BFGS inverse model ``H g`` over a list
of :class:`SecantPair` on top of a caller-supplied ``H0`` action; :class:`LbfgsMemory` is the pair
memory of an L-BFGS method, computed by the Rust core (``crates/numerics/src/nonlinear/lbfgs.rs``,
which also runs :func:`numerics_lab.minimize.minimize_lbfgs` on its own); :func:`broyden_apply` applies Broyden's
("good") inverse model as stored rank-1 :class:`BroydenUpdate` terms, and
:func:`broyden_inverse_update` is its dense form. The dense Hessian models of trust-region and SQP
strategies are optimi_lab's (``optimi_lab.operator.quasi_newton``).

Every update keeps its secant equation exactly in exact arithmetic (``H y = s``), and an update whose
denominator vanishes is SKIPPED (returns ``None`` or the model unchanged), never divided through.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from numerics_lab import _native

__all__ = [
    'CURVATURE_EPS',
    'SECANT_FLOOR',
    'BroydenUpdate',
    'LbfgsMemory',
    'SecantPair',
    'SingularCompactModel',
    'broyden_apply',
    'broyden_inverse_update',
    'broyden_update',
    'secant_pair',
    'two_loop',
]

#: A curvature ``y . s`` (BFGS) or denominator ``s . H y`` (Broyden) at or below this magnitude
#: carries no information; the pair is skipped. The Rust core's constant (``nonlinear::secant``).
SECANT_FLOOR: float = _native.SECANT_FLOOR

#: An L-BFGS pair is kept only if ``s . y > CURVATURE_EPS * y . y`` (Byrd, Lu, Nocedal and Zhu 1995):
#: a curvature that is roundoff against ``|y|^2`` would scale ``theta = y.y / s.y`` past float range.
#: The Rust core's constant (``nonlinear::lbfgs``).
CURVATURE_EPS: float = _native.CURVATURE_EPS

Vector = NDArray[np.float64]

#: The compact L-BFGS middle matrix is singular in floating point (a vanished pivot, or a reciprocal condition
#: number below machine epsilon); reset the memory. A ``numpy.linalg.LinAlgError``, raised by the Rust core.
SingularCompactModel = _native.SingularCompactModel


@dataclass(frozen=True)
class SecantPair:
    """One BFGS secant pair with ``rho = 1 / (y . s)``."""

    s: Vector
    y: Vector
    rho: float


def secant_pair(s: Vector, y: Vector, *, floor: float = SECANT_FLOOR) -> SecantPair | None:
    """The pair ``(s, y)`` with its ``rho``, or ``None`` when ``|y . s| <= floor``."""
    ys = float(y @ s)
    if abs(ys) > floor:
        return SecantPair(s.copy(), y, 1.0 / ys)
    return None


def two_loop(q: Vector, pairs: Sequence[SecantPair], apply_h0: Callable[[Vector], Vector]) -> Vector:
    """``H q`` by the L-BFGS two-loop recursion over ``pairs`` (oldest first), ``H0`` applied by ``apply_h0``.

    BFGS and L-BFGS differ only in how many pairs they keep, so this one body serves both.
    """
    q = q.copy()
    alphas = []
    for pair in reversed(pairs):
        a = pair.rho * float(pair.s @ q)
        q = q - a * pair.y
        alphas.append(a)
    z = apply_h0(q)
    for pair, a in zip(pairs, reversed(alphas), strict=True):
        b = pair.rho * float(pair.y @ z)
        z = z + (a - b) * pair.s
    return z


@dataclass(frozen=True)
class BroydenUpdate:
    """One rank-1 term of Broyden's inverse model: ``H <- H + u s^T H`` stored as ``(s, u)``."""

    s: Vector
    u: Vector


def broyden_update(s: Vector, h_y: Vector, *, floor: float = SECANT_FLOOR) -> BroydenUpdate | None:
    """Broyden's "good" inverse update from ``s`` and the current model's ``H y``; ``None`` if ``|s . H y| <= floor``.

    ``H+ = H + (s - H y) s^T H / (s^T H y)``, so ``H+ y = s``.
    """
    denominator = float(s @ h_y)
    if abs(denominator) > floor:
        return BroydenUpdate(s.copy(), (s - h_y) / denominator)
    return None


def broyden_apply(v: Vector, updates: Sequence[BroydenUpdate]) -> Vector:
    """Apply the stored updates (oldest first) to ``v = H0 r``: the model's ``H r``."""
    for update in updates:
        v = v + (update.s @ v) * update.u
    return v


def broyden_inverse_update(h: NDArray[np.float64], s: Vector, y: Vector) -> NDArray[np.float64]:
    """Dense Broyden "good" inverse update ``H + (s - H y) s^T H / (s^T H y)``; skipped on a vanishing denominator."""
    hy = h @ y
    denominator = float(s @ hy)
    if abs(denominator) <= SECANT_FLOOR:
        return h
    return h + np.outer(s - hy, s @ h) / denominator


class LbfgsMemory:
    """The L-BFGS pair memory: the ONE bookkeeping behind every limited-memory BFGS model here, held natively.

    Keeps the last ``size`` secant pairs (oldest first), SKIPS a pair whose curvature ``y . s`` is not above
    :data:`SECANT_FLOOR` and ``CURVATURE_EPS * y . y``, and scales by ``gamma = s.y / y.y`` of the newest kept pair
    (``1`` when empty). One model, two forms: :meth:`inverse_apply` is the two-loop ``H q`` on ``gamma I``;
    :meth:`compact_factors` is the compact direct form ``B = theta I - W M W^T`` with ``theta = 1 / gamma``
    (Byrd, Nocedal and Schnabel 1994, eq. 3.5), which a bound-constrained (Cauchy point) step needs. A vector
    of another dimension than the kept pairs is a ``ValueError``.
    """

    def __init__(self, size: int) -> None:
        self._memory = _native.LbfgsMemory(size)

    @property
    def size(self) -> int:
        """The most pairs kept."""
        return self._memory.size

    @property
    def pairs(self) -> tuple[SecantPair, ...]:
        """The kept pairs, oldest first (copies: the memory changes only through :meth:`push` and :meth:`clear`)."""
        return tuple(SecantPair(s, y, rho) for s, y, rho in self._memory.pairs())

    @property
    def gamma(self) -> float:
        """``s.y / y.y`` of the newest kept pair; ``1`` when empty."""
        return self._memory.gamma

    def push(self, s: Vector, y: Vector) -> bool:
        """Keep ``(s, y)`` if ``s.y`` clears both :data:`SECANT_FLOOR` and ``CURVATURE_EPS * y.y``; True if kept."""
        return self._memory.push(s, y)

    def clear(self) -> None:
        """Forget every pair (a restart): the model is the identity again."""
        self._memory.clear()

    def inverse_apply(self, q: Vector) -> Vector:
        """``H q``: the two-loop recursion over the kept pairs on ``H0 = gamma I``."""
        return self._memory.inverse_apply(q)

    def compact_factors(self) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """``(theta, W, M)`` with ``B = theta I - W M W^T``; ``W`` is ``n x 2m`` (``[Y, theta S]``).

        Raises :data:`SingularCompactModel` when the middle matrix is singular in floating point.
        """
        return self._memory.compact_factors()

    def hessian(self) -> NDArray[np.float64]:
        """The dense direct model ``B``: :meth:`compact_factors` expanded; for small ``n`` and for tests."""
        dimension = self._memory.dimension
        if dimension is None:
            msg = 'an L-BFGS memory that never saw a pair has no dimension: push a pair before asking for its model'
            raise ValueError(msg)
        theta, w, m = self.compact_factors()
        return theta * np.eye(dimension) - w @ m @ w.T
