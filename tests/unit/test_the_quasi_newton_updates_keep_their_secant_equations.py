"""The dense BFGS (direct, inverse, damped), SR1 and Broyden updates: each keeps its secant equation, and skips a
degenerate pair by handing back the caller's own model.
"""

from __future__ import annotations

import numpy as np
import pytest

from numerics_lab.quasi_newton import (
    LbfgsMemory,
    bfgs_inverse_update,
    bfgs_update,
    broyden_inverse_update,
    sr1_update,
)

_RNG = np.random.default_rng(7)
_N = 5
_G = _RNG.standard_normal((_N, _N))
_SPD = _G @ _G.T + _N * np.eye(_N)


def _pairs(count):
    s = _RNG.standard_normal((count, _N))
    return s, s @ _SPD.T  # y = A s: curvature y . s > 0


def test_bfgs_inverse_update_keeps_the_secant_equation_and_symmetry() -> None:
    s, y = _pairs(1)
    h = bfgs_inverse_update(np.eye(_N), s[0], y[0])
    np.testing.assert_allclose(h @ y[0], s[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(h, h.T)
    assert np.all(np.linalg.eigvalsh(h) > 0.0)


def test_bfgs_direct_and_inverse_updates_are_inverses() -> None:
    s, y = _pairs(3)
    b, h = np.eye(_N), np.eye(_N)
    for k in range(3):
        b, h = bfgs_update(b, s[k], y[k]), bfgs_inverse_update(h, s[k], y[k])
        np.testing.assert_allclose(b @ s[k], y[k], rtol=1e-12)
    np.testing.assert_allclose(b @ h, np.eye(_N), atol=1e-10)


def test_a_negative_curvature_pair_is_skipped_unless_powell_damps_it() -> None:
    s = np.ones(_N)
    h = np.eye(_N)
    assert bfgs_inverse_update(h, s, -s) is h
    assert bfgs_update(h, s, -s) is h
    # Planted control: the same pair with positive curvature does update.
    assert bfgs_inverse_update(h, s, s) is not h
    # Powell's damping updates anyway: the damped curvature is theta s.B s, and B stays positive definite.
    b0 = 2.0 * np.eye(_N)
    b = bfgs_update(b0, s, -s, powell=0.2)
    assert float(s @ b @ s) == pytest.approx(0.2 * float(s @ b0 @ s), rel=1e-12)
    assert np.all(np.linalg.eigvalsh(b) > 0.0)


@pytest.mark.parametrize('theta', [0.0, 1.0, -0.5, float('nan')])
def test_a_damping_floor_outside_the_unit_interval_is_refused(theta) -> None:
    s, y = _pairs(1)
    with pytest.raises(ValueError, match=r'\(0, 1\)'):
        bfgs_update(np.eye(_N), s[0], y[0], powell=theta)


def test_the_l_bfgs_memory_applies_the_dense_inverse_bfgs_chain() -> None:
    s, y = _pairs(4)
    memory = LbfgsMemory(4)
    for k in range(4):
        assert memory.push(s[k], y[k])
    dense = memory.gamma * np.eye(_N)
    for k in range(4):
        dense = bfgs_inverse_update(dense, s[k], y[k])
    q = _RNG.standard_normal(_N)
    np.testing.assert_allclose(memory.inverse_apply(q), dense @ q, rtol=1e-10)


def test_sr1_keeps_the_secant_equation_and_skips_a_vanishing_denominator() -> None:
    s, y = _pairs(1)
    b = sr1_update(np.eye(_N), s[0], y[0])
    np.testing.assert_allclose(b @ s[0], y[0], rtol=1e-12)
    np.testing.assert_array_equal(b, b.T)
    # B s = y already: y - B s = 0, so there is nothing to update and B comes back unchanged.
    same = np.eye(_N)
    assert sr1_update(same, s[0], s[0]) is same


def test_the_dense_broyden_update_keeps_the_secant_equation_of_an_unsymmetric_jacobian() -> None:
    a = _SPD + np.triu(_RNG.standard_normal((_N, _N)))  # unsymmetric
    h = np.eye(_N)
    for _ in range(3):
        s = _RNG.standard_normal(_N)
        y = a @ s
        h = broyden_inverse_update(h, s, y)
        np.testing.assert_allclose(h @ y, s, rtol=1e-10)
    same = np.eye(2)
    assert broyden_inverse_update(same, np.array([1.0, 0.0]), np.array([0.0, 1.0])) is same


def test_a_model_of_the_wrong_order_is_refused_naming_the_shape() -> None:
    s, y = _pairs(1)
    with pytest.raises(ValueError, match='n x n'):
        bfgs_inverse_update(np.eye(_N - 1), s[0], y[0])
