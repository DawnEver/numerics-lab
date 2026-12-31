"""Quasi-Newton secant models: the L-BFGS pair memory and the dense BFGS, SR1 and Broyden updates.

A secant pair is ``s = x_{k+1} - x_k`` and ``y = g_{k+1} - g_k`` (``g`` a gradient or a residual). Every
model here is computed by the Rust core, ``crates/numerics/src/nonlinear/secant.rs`` (the one home of the
secant updates), and declared here:

- :class:`LbfgsMemory` -- the pair memory of an L-BFGS method (``crates/numerics/src/nonlinear/lbfgs.rs``,
  which also runs :func:`numerics_lab.minimize.minimize_lbfgs`): the matrix-free two-loop ``H q`` and the
  compact direct form.
- :func:`bfgs_update` (direct, with Powell's damping as an option), :func:`bfgs_inverse_update`,
  :func:`sr1_update` and :func:`broyden_inverse_update` -- the small DENSE model a trust-region or SQP
  strategy keeps.

The matrix-free two-loop recursion and Broyden's stored rank-1 terms behind the quasi-Newton root-finders
(``numerics_lab.nonlinear``'s ``bfgs``, ``l-bfgs`` and ``quasi-newton``) are Rust only:
``numerics::nonlinear::secant::two_loop``, ``numerics::nonlinear::secant::SecantPair::new``,
``numerics::nonlinear::secant::BroydenUpdate``, ``numerics::nonlinear::secant::broyden_update`` and
``numerics::nonlinear::secant::broyden_apply``.

Every update keeps its secant equation exactly in exact arithmetic (``H y = s`` or ``B s = y``), and an
update whose denominator fails its skip rule is SKIPPED: the caller's model comes back unchanged (the very
object), never divided through.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from numerics_lab import _native

__all__ = [
    'CURVATURE_EPS',
    'SECANT_FLOOR',
    'SR1_SKIP',
    'LbfgsMemory',
    'SecantPair',
    'SingularCompactModel',
    'bfgs_inverse_update',
    'bfgs_update',
    'broyden_inverse_update',
    'sr1_update',
]

#: A curvature ``y . s`` (BFGS) or denominator ``s . H y`` (Broyden) at or below this magnitude carries no
#: information; the pair is skipped. The Rust core's constant (``nonlinear::secant``).
SECANT_FLOOR: float = _native.SECANT_FLOOR

#: An L-BFGS pair is kept only if ``s . y > CURVATURE_EPS * y . y`` (Byrd, Lu, Nocedal and Zhu 1995):
#: a curvature that is roundoff against ``|y|^2`` would scale ``theta = y.y / s.y`` past float range.
#: The Rust core's constant (``nonlinear::lbfgs``).
CURVATURE_EPS: float = _native.CURVATURE_EPS

#: The SR1 skip ratio (Nocedal and Wright, eq. 6.26): skip when ``|(y - B s) . s| < SR1_SKIP |s| |y - B s|``.
#: The Rust core's constant (``nonlinear::secant``).
SR1_SKIP: float = _native.SR1_SKIP

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]

#: The compact L-BFGS middle matrix is singular in floating point (a vanished pivot, or a reciprocal condition
#: number below machine epsilon); reset the memory. A ``numpy.linalg.LinAlgError``, raised by the Rust core.
SingularCompactModel = _native.SingularCompactModel


@dataclass(frozen=True)
class SecantPair:
    """One BFGS secant pair with ``rho = 1 / (y . s)``, as :attr:`LbfgsMemory.pairs` reports it."""

    s: Vector
    y: Vector
    rho: float


def bfgs_update(b: Matrix, s: Vector, y: Vector, *, floor: float = SECANT_FLOOR, powell: float | None = None) -> Matrix:
    """The direct BFGS Hessian update ``B - B s s^T B / (s^T B s) + y y^T / (y^T s)``.

    ``b`` comes back unchanged unless both ``y . s`` and ``s . B s`` exceed ``floor``: a non-positive curvature
    would destroy positive definiteness. ``powell``, when given, is the floor ``theta`` in ``(0, 1)`` of
    Powell's damping (Nocedal and Wright, Procedure 18.2; ``0.2`` is theirs): ``y`` is replaced so that
    ``s . y >= theta s . B s``, so a Lagrangian's pair of negative curvature still updates and keeps ``B``
    positive definite. A damping floor outside ``(0, 1)`` or a shape that disagrees is a ``ValueError``.
    """
    updated = _native.bfgs_update(b, s, y, floor, powell)
    return b if updated is None else updated


def bfgs_inverse_update(h: Matrix, s: Vector, y: Vector, *, floor: float = SECANT_FLOOR) -> Matrix:
    """``(I - rho s y^T) H (I - rho y s^T) + rho s s^T``; ``h`` unchanged unless ``y . s > floor``.

    A non-positive curvature would destroy positive definiteness, so that pair is skipped.
    """
    updated = _native.bfgs_inverse_update(h, s, y, floor)
    return h if updated is None else updated


def sr1_update(b: Matrix, s: Vector, y: Vector, *, skip: float = SR1_SKIP) -> Matrix:
    """The symmetric rank-1 update ``B + (y - B s)(y - B s)^T / ((y - B s)^T s)``.

    Skipped (``b`` returned) when ``|(y - B s) . s| < skip ||s|| ||y - B s||`` (Nocedal and Wright,
    eq. 6.26) or the denominator is zero: it is then too small to trust. SR1 does not keep positive
    definiteness.
    """
    updated = _native.sr1_update(b, s, y, skip)
    return b if updated is None else updated


def broyden_inverse_update(h: Matrix, s: Vector, y: Vector, *, floor: float = SECANT_FLOOR) -> Matrix:
    """Dense Broyden "good" inverse update ``H + (s - H y) s^T H / (s^T H y)``.

    ``h`` comes back unchanged when the denominator's magnitude is at most ``floor``.
    """
    updated = _native.broyden_inverse_update(h, s, y, floor)
    return h if updated is None else updated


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
