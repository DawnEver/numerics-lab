"""Trust-region agreement, radius update and dogleg: hand-computed values and the model's own geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from numerics_lab.trust_region import agreement, dogleg, update_radius

_RNG = np.random.default_rng(11)
_N = 12
_M = _RNG.standard_normal((_N, _N))
_SPD = _M @ _M.T + _N * np.eye(_N)
_B = _RNG.standard_normal(_N)


def test_the_radius_shrinks_grows_or_holds_by_agreement() -> None:
    assert agreement(1.0, 2.0) == 0.5
    assert agreement(1.0, 0.0) == -math.inf
    assert update_radius(1.0, 0.1, 0.8, max_radius=10.0) == 0.25 * 0.8
    assert update_radius(1.0, 0.9, 1.0, max_radius=10.0) == 2.0
    assert update_radius(8.0, 0.9, 8.0, max_radius=10.0) == 10.0
    # Planted control: a good agreement INSIDE the ball is no reason to grow.
    assert update_radius(1.0, 0.9, 0.5, max_radius=10.0) == 1.0
    assert update_radius(1.0, 0.5, 1.0, max_radius=10.0) == 1.0
    # Every threshold and factor is an option.
    assert update_radius(1.0, 0.1, 0.8, max_radius=10.0, shrink=0.5) == 0.4
    assert update_radius(1.0, 0.9, 1.0, max_radius=10.0, grow=3.0) == 3.0
    assert update_radius(1.0, 0.5, 1.0, max_radius=10.0, good=0.4) == 2.0
    assert update_radius(1.0, 0.3, 0.8, max_radius=10.0, poor=0.35) == 0.25 * 0.8


def test_update_radius_refuses_disordered_thresholds() -> None:
    with pytest.raises(ValueError, match='0 < poor < good < 1'):
        update_radius(1.0, 0.5, 1.0, max_radius=10.0, poor=0.8, good=0.2)


def test_dogleg_takes_newton_inside_and_cuts_on_the_boundary() -> None:
    newton = -np.linalg.solve(_SPD, _B)
    np.testing.assert_allclose(dogleg(_B, lambda v: _SPD @ v, newton, 1e6), newton)
    for radius in (1e-4, 0.5 * float(np.linalg.norm(newton))):
        step = dogleg(_B, lambda v: _SPD @ v, newton, radius)
        assert math.isclose(float(np.linalg.norm(step)), radius, rel_tol=1e-10)
        assert float(_B @ step + 0.5 * step @ _SPD @ step) < 0.0


def test_dogleg_calls_the_model_only_when_newton_does_not_fit() -> None:
    newton = -np.linalg.solve(_SPD, _B)

    def untouched(_v):
        pytest.fail('the Newton step fits: the model product is not needed')

    np.testing.assert_allclose(dogleg(_B, untouched, newton, 1e6), newton)


def test_dogleg_refuses_a_nonconvex_model() -> None:
    with pytest.raises(ValueError, match='positive definite'):
        dogleg(np.ones(2), lambda v: -v, np.full(2, 10.0), 1.0)


def test_the_model_products_own_exception_reaches_the_caller() -> None:
    class Planted(Exception):
        pass

    def raising(_v):
        raise Planted

    with pytest.raises(Planted):
        dogleg(np.ones(2), raising, np.full(2, 10.0), 1.0)
