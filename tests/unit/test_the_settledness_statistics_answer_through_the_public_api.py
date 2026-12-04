"""The settledness and last-period statistics answer through ``numerics_lab.statistics`` as their Rust tests say.

The analytic cases are the Rust tests' (``crates/numerics/src/statistics/``); here the seam is checked: arrays in,
floats, tuples and a dict out, and every refusal a ``ValueError`` naming its cause.
"""

from __future__ import annotations

import numpy as np
import pytest

from numerics_lab import statistics


def _centered_cosine(n: int, periods: int, offset: float, amp: float) -> tuple[np.ndarray, np.ndarray]:
    """``n`` (odd) samples a period, each cycle symmetric about its peak sample: ripple ``amp (1 + cos(pi / n))``."""
    t = np.arange(periods * n + 1, dtype=float) / n
    return t, offset + amp * np.cos(2 * np.pi * (t - (n - 1) / (2 * n)))


def test_a_cosine_has_its_exact_envelope_and_no_drift() -> None:
    n = 401
    t, y = _centered_cosine(n, 10, 3.0, 2.0)
    ripple, drift = statistics.settled_cycle_envelope(t, y, 1.0)
    assert ripple == pytest.approx(2.0 * (1.0 + np.cos(np.pi / n)), abs=1e-12)  # dimensionless
    assert drift == pytest.approx(0.0, abs=1e-12)  # dimensionless
    assert statistics.settled_per_cycle_drift(t, y, 1.0, 2, 4) == pytest.approx(0.0, abs=1e-12)  # dimensionless
    with pytest.raises(ValueError, match='at least 4 blocks'):
        statistics.settled_per_cycle_drift(t, y, 1.0, 5, 4)
    with pytest.raises(ValueError, match='same length'):
        statistics.settled_cycle_envelope(t, y[:-1], 1.0)


def test_a_ramp_is_a_ramp_and_the_verdict_reads_the_end_medians() -> None:
    assert statistics.settled_midpoint_shape(np.arange(5, dtype=float)) == pytest.approx((1.0, 1.0))  # dimensionless
    assert np.isnan(statistics.settled_midpoint_shape(np.array([1.0, 2.0]))[0])
    ratios = np.array([0.8, 0.9, 0.7, 0.3, 0.1, 0.12])
    assert statistics.settled_verdict(ratios, 2.0, 1.0 / 3.0) == 'settles'
    assert statistics.settled_verdict(np.full(6, 0.4), 2.0, 1.0 / 3.0) == 'floor'
    with pytest.raises(ValueError, match='drop_factor'):
        statistics.settled_verdict(ratios, 1.0, 1.0 / 3.0)


def test_a_sweep_of_a_decaying_offset_settles() -> None:
    t, y = _centered_cosine(201, 40, 0.0, 1.0)
    y = y + 5.0 * np.exp(-t / 4.0)
    rows = statistics.settled_sweep_windows(t, y, 1.0, 4.0, 2.0)
    assert len(rows) == 19
    assert all(len(row) == 7 for row in rows)
    ratios = np.array([drift / max(ripple, drift) for _, _, _, ripple, drift, _, _ in rows])
    assert statistics.settled_verdict(ratios, 2.0, 1.0 / 3.0) == 'settles'
    with pytest.raises(ValueError, match='width and step'):
        statistics.settled_sweep_windows(t, y, 1.0, 0.0, 1.0)


def _leg(scale: float, per: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(3 * per + 1, dtype=float) / per
    angle = 2 * np.pi * t[:, None] + 2 * np.pi * np.arange(2)[None, :] / 3
    flows = scale * (2.0 * np.sin(angle) + 0.1 * np.sin(7 * 2 * np.pi * t)[:, None])
    efforts = 1.0 + np.sin(angle)
    load = 1.0 + 2.0 * np.sin(4 * np.pi * t)
    return t, flows, efforts, load


def test_steady_errors_are_zero_for_one_record_and_read_a_scaled_copy() -> None:
    reference = _leg(1.0)
    window = (2.0, 3.0)
    same = statistics.steady_last_period_errors(*reference, 3.0, *reference, 3.0, window, window, 1.0, 7)
    assert same == dict.fromkeys(same, 0.0)
    assert set(same) == {'flow', 'load', 'flow_harmonic', 'port_power', 'load_power', 'power_difference'}
    scaled = statistics.steady_last_period_errors(*_leg(1.1), 3.0, *reference, 3.0, window, window, 1.0, 7)
    assert scaled['flow'] == pytest.approx(0.1, abs=1e-12)  # dimensionless
    assert scaled['flow_harmonic'] == pytest.approx(0.1 * 0.1 / 2.0, abs=1e-12)  # dimensionless
    assert scaled['port_power'] == pytest.approx(0.1, abs=1e-12)  # dimensionless
    assert scaled['load_power'] == pytest.approx(0.0, abs=1e-12)  # dimensionless
    t, flows, efforts, load = reference
    one_port = (t, flows[:, :1], efforts[:, :1], load)
    with pytest.raises(ValueError, match='ports'):
        statistics.steady_last_period_errors(*one_port, 3.0, *reference, 3.0, window, window, 1.0, 7)
    with pytest.raises(ValueError, match='holds 0 sample'):
        statistics.steady_last_period_errors(*reference, 3.0, *reference, 3.0, (5.0, 6.0), window, 1.0, 7)
