"""The Rust quasi-Newton strategies drive a Python system through the binding: every call is the system's own,
its exception reaches the caller unchanged, the returned state is the object its last ``assemble`` returned, and
each strategy option reaches the native strategy.
"""

from __future__ import annotations

import numpy as np
import pytest

from numerics_lab import _native
from numerics_lab.nonlinear import AssembledState, get_strategy
from numerics_lab.nonlinear._strategies_quasi import AndersonStrategy

_QUASI = ('anderson', 'quasi-newton', 'bfgs', 'l-bfgs')


class _Planted(Exception):
    pass


class _Affine:
    """``g(x) = 0.5 x + b``; residual ``x - g(x)``; the secant solve is ``H0 = I``. Records what it was handed."""

    is_linear = False

    def __init__(self, *, raise_in: str | None = None, at_call: int = 0) -> None:
        self.b = np.array([2.0, 4.0, 1.0])
        self.raise_in = raise_in
        self.at_call = at_call
        self.calls: dict[str, int] = {}
        self.states: list[AssembledState] = []
        self.alphas: list[float] = []

    def _count(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if name == self.raise_in and self.calls[name] > self.at_call:
            raise _Planted(name)

    def initial_guess(self):
        return np.zeros(3)

    def assemble(self, x, /):
        self._count('assemble')
        state = AssembledState(system_matrix=None, total_energy=float(np.sum(x**2)), payload=np.array(x, float))
        self.states.append(state)
        return state

    def solve_linear(self, state, /):
        self._count('solve_linear')
        assert any(state is s for s in self.states)
        return 0.5 * state.payload + self.b

    def residual(self, x, state, /):
        self._count('residual')
        assert any(state is s for s in self.states)
        return 0.5 * np.asarray(x) - self.b

    def solve_secant(self, state, rhs, /):
        self._count('solve_secant')
        return np.asarray(rhs, float)

    def on_iteration(self, i, state, err, alpha, increment, /):
        self._count('on_iteration')
        self.alphas.append(alpha)


@pytest.mark.parametrize('name', _QUASI)
def test_the_native_strategy_returns_the_last_python_state_at_the_fixed_point(name) -> None:
    system = _Affine()
    result = get_strategy(name).solve(system, max_iter=40)
    assert result.converged
    np.testing.assert_allclose(result.x, 2.0 * system.b, rtol=1e-6)
    assert result.state is system.states[-1]
    assert result.iterations == system.calls['assemble']


#: The calls each strategy makes: Anderson iterates the Picard map, the secant family the residual.
_CALLS = {
    'anderson': ('assemble', 'solve_linear', 'on_iteration'),
    **dict.fromkeys(('quasi-newton', 'bfgs', 'l-bfgs'), ('assemble', 'residual', 'solve_secant', 'on_iteration')),
}


@pytest.mark.parametrize(('name', 'where'), [(name, where) for name, calls in _CALLS.items() for where in calls])
def test_a_callbacks_own_exception_stops_the_solve_and_reaches_the_caller(name, where) -> None:
    system = _Affine(raise_in=where, at_call=1)
    with pytest.raises(_Planted, match=where):
        get_strategy(name).solve(system, max_iter=40)
    # Nothing ran after the raise: the call that raised is the last call of its kind.
    assert system.calls[where] == 2


def test_the_anderson_mixing_factor_reaches_the_native_strategy() -> None:
    system = _Affine()
    AndersonStrategy(beta=0.5).solve(system, max_iter=40)
    assert system.alphas[0] == 0.5
    default = _Affine()
    AndersonStrategy().solve(default, max_iter=40)
    assert default.alphas[0] == 1.0


def test_the_binding_names_the_strategies_it_runs() -> None:
    with pytest.raises(ValueError, match='anderson, quasi-newton, bfgs and l-bfgs'):
        _native.run_quasi_strategy('newton', _Affine(), 10, 0.01)
    with pytest.raises(ValueError, match='takes only m'):
        _native.run_quasi_strategy('bfgs', _Affine(), 10, 0.01, beta=0.5)
