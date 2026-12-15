"""``newton-directional``: Newton whose step length minimizes the ENERGY along the Newton direction.

The fixture is ``r(x) = cbrt(x - c)``, the gradient of the convex potential ``W = 3/4 |x - c|^(4/3)``.
Its Newton step from any point lands at ``x - 3 (x - c)``, three times past the line minimum, so the
residual-norm Armijo search of ``newton`` halves every step and the iteration crawls at a
contraction of 1/2 -- the shape measured on a saturating nonlinear system, where the search accepted
0.002-0.031 of each step. The energy slope ``r(x + s dx) . dx`` finds the line minimum instead. The
Rust port carries the same two tests (``crates/numerics/src/nonlinear/tests/directional.rs``).
"""

from __future__ import annotations

import numpy as np

from numerics_lab.nonlinear import AssembledState, get_strategy, strategy_stops_on_residual

_C = np.array([8.0, 8.0])


class _Overshooting:
    is_linear = False

    def initial_guess(self) -> np.ndarray:
        return np.zeros_like(_C)

    def assemble(self, x, /) -> AssembledState:
        return AssembledState(system_matrix=None, total_energy=float(np.sum(0.75 * np.abs(x - _C) ** (4.0 / 3.0))))

    def residual(self, x, state, /) -> np.ndarray:
        return np.cbrt(np.asarray(x, dtype=float) - _C)

    def tangent(self, x, state, /):
        return np.abs(np.asarray(x, dtype=float) - _C) ** (-2.0 / 3.0) / 3.0

    def solve_system(self, matrix, rhs, /):
        return np.asarray(rhs, dtype=float) / matrix

    def solve_linear(self, state, /):
        return _C.copy()

    def on_iteration(self, i, state, err, alpha, increment, /) -> None:
        return None


class _Linear(_Overshooting):
    """``r(x) = x - c``: a linear law, whose first directional step is the whole Newton step."""

    def __init__(self) -> None:
        self.alphas: list[float] = []

    def residual(self, x, state, /) -> np.ndarray:
        return np.asarray(x, dtype=float) - _C

    def tangent(self, x, state, /):
        return np.ones_like(_C)

    def on_iteration(self, i, state, err, alpha, increment, /) -> None:
        self.alphas.append(alpha)


def test_the_energy_slope_reaches_an_overshooting_root_in_far_fewer_iterations_than_the_residual_norm():
    by_norm = get_strategy('newton').solve(_Overshooting(), max_iter=200, rtol_energy_pct=1e-4)
    by_energy = get_strategy('newton-directional').solve(_Overshooting(), max_iter=200, rtol_energy_pct=1e-4)
    assert by_energy.converged
    np.testing.assert_allclose(by_energy.x, _C, rtol=1e-6)
    np.testing.assert_allclose(by_norm.x, _C, rtol=1e-6)
    assert 4 * by_energy.iterations <= by_norm.iterations, (by_energy.iterations, by_norm.iterations)


def test_on_a_linear_law_the_first_directional_step_is_the_whole_newton_step_onto_the_root():
    system = _Linear()
    result = get_strategy('newton-directional').solve(system, max_iter=1)
    assert result.iterations == 1
    assert system.alphas == [1.0]
    np.testing.assert_array_equal(result.x, _C)


def test_newton_directional_stops_on_the_residual_like_every_newton():
    assert strategy_stops_on_residual('newton-directional')
