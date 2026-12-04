"""``numerics_lab._native.pointwise_convergence`` across the binding, on analytic sequences.

The kernel is Rust (``crates/numerics/src/refinement``); this pins what crosses the boundary: the
three per-point arrays, a planted non-converging spike dropped with its deviation, the absolute form,
and each refusal arriving as a ``ValueError`` that names its cause.
"""

from __future__ import annotations

import numpy as np
import pytest
from numerics_lab._native import pointwise_convergence


def _second_order(n: int, h: float) -> np.ndarray:
    return np.sin(np.pi * np.linspace(0.0, 1.0, n)) + 0.5 * h * h


def test_an_h2_sequence_converges_and_a_planted_spike_is_dropped():
    coarse, refined = _second_order(9, 0.1), _second_order(9, 0.05)
    refined[4] += 0.2
    result = pointwise_convergence(coarse, refined, 1e-2)
    assert result['dropped'].tolist() == [4]
    assert result['converged'].dtype == np.bool_
    assert result['converged'].tolist() == [i != 4 for i in range(9)]
    peak = np.abs(refined).max()
    np.testing.assert_allclose(result['deviation'], np.abs(refined - coarse) / peak, rtol=0, atol=1e-15)


def test_the_absolute_form_is_a_scale_of_one():
    result = pointwise_convergence(np.array([0.0, 100.0]), np.array([1e-4, 100.5]), 1e-3, scale=1.0)
    assert result['dropped'].tolist() == [1]
    np.testing.assert_allclose(result['deviation'], [1e-4, 0.5], rtol=1e-12)


@pytest.mark.parametrize(
    ('coarse', 'refined', 'tol', 'scale', 'cause'),
    [
        ([1.0, 2.0], [1.0], 1e-3, None, 'same points'),
        ([1.0, np.nan], [1.0, 1.0], 1e-3, None, 'coarse[1] is not finite'),
        ([1.0], [1.0], 0.0, None, 'tolerance 0'),
        ([1.0], [1.0], 1e-3, -1.0, 'scale -1'),
        ([0.0], [0.0], 1e-3, None, 'peak |refined|'),
        ([0.0, 0.0], [1.0, 1.0], 1e-3, None, 'nothing converged'),
    ],
)
def test_each_refusal_names_its_cause(coarse, refined, tol, scale, cause):
    with pytest.raises(ValueError, match=cause.replace('[', r'\[').replace('|', r'\|')):
        pointwise_convergence(np.array(coarse), np.array(refined), tol, scale=scale)
