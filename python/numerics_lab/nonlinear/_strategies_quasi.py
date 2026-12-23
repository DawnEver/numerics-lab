"""Multi-secant and quasi-Newton strategies: Anderson acceleration and the Broyden / BFGS / L-BFGS family --
none of which factorizes the tangent.

Each is DECLARED here and RUN by the Rust strategy of the same registry name
(``crates/numerics/src/nonlinear/quasi.rs``), which drives the Python system through the binding: every
``assemble`` / ``solve_linear`` / ``residual`` / ``solve_secant`` / ``on_iteration`` call is the system's
own, so a budget wrapper refuses exactly as it would under a Python loop, and a callback's exception reaches
the caller unchanged. The algorithms, their safeguards and their measured history are documented there.
"""

from __future__ import annotations

from numerics_lab import _native
from numerics_lab.nonlinear._seam import (
    _RTOL_ENERGY_PCT,
    IterationResult,
    NonlinearSystem,
    require_secant_system,
)

__all__ = [
    'AndersonStrategy',
    'BFGSStrategy',
    'BroydenStrategy',
    'LBFGSStrategy',
]


def _run(name: str, system: NonlinearSystem, max_iter: int, rtol_energy_pct: float, **options) -> IterationResult:
    x, state, iterations, converged = _native.run_quasi_strategy(name, system, max_iter, rtol_energy_pct, **options)
    return IterationResult(x=x, state=state, iterations=iterations, converged=converged)


class AndersonStrategy:
    """Anderson acceleration of the Picard fixed-point map ``g(x) = solve_linear(assemble(x))``.

    Mixes the last ``m`` iterates by the least-squares combination of their fixed-point residuals, using only
    ``assemble`` + ``solve_linear`` (so it drops onto MEC and FEA with no tangent), safeguarded and judged on
    its own residual ``g(x_k) - x_k``. ``beta`` is the mixing (relaxation) factor and ``m`` the history depth;
    ``None`` keeps the Rust default (``numerics::nonlinear::AndersonStrategy``'s ``Default``).
    """

    name = 'anderson'

    def __init__(self, m: int | None = None, beta: float | None = None) -> None:
        self.m = m
        self.beta = beta

    def solve(
        self, system: NonlinearSystem, *, max_iter: int, rtol_energy_pct: float = _RTOL_ENERGY_PCT
    ) -> IterationResult:
        return _run(self.name, system, max_iter, rtol_energy_pct, m=self.m, beta=self.beta)


class _SecantStrategy:
    """A quasi-Newton root-finder on ``residual`` whose ``H0`` action is one secant solve (``solve_secant``).

    ``m`` caps the stored secant history; ``None`` keeps the Rust default of the strategy. A system without
    ``solve_secant`` is refused before the first iteration.
    """

    name: str

    def __init__(self, m: int | None = None) -> None:
        self.m = m

    def solve(
        self, system: NonlinearSystem, *, max_iter: int, rtol_energy_pct: float = _RTOL_ENERGY_PCT
    ) -> IterationResult:
        require_secant_system(system)
        return _run(self.name, system, max_iter, rtol_energy_pct, m=self.m)


class BroydenStrategy(_SecantStrategy):
    """Quasi-Newton (Broyden good): a low-rank unsymmetric inverse Jacobian from the residual history."""

    name = 'quasi-newton'


class BFGSStrategy(_SecantStrategy):
    """Quasi-Newton (full BFGS): the symmetric inverse Jacobian, applied by the two-loop recursion."""

    name = 'bfgs'


class LBFGSStrategy(_SecantStrategy):
    """Quasi-Newton (limited-memory BFGS): BFGS's model on a bounded secant history."""

    name = 'l-bfgs'
