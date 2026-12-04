"""The reference-grid kernels through the public module: exact on a linear field, planted outliers found."""

from __future__ import annotations

import numpy as np
import pytest

from numerics_lab.statistics import (
    reference_grid_resample,
    reference_local_spikes,
    reference_reconcile,
    reference_snap_torques,
    reference_spatial_outliers,
)


def _grid(f):
    key, x = np.meshgrid(np.arange(5) * 100.0, np.arange(7) * 10.0, indexing='ij')
    key, x = key.ravel(), x.ravel()
    return np.column_stack((key, x, f(key, x)))


def test_resampling_a_linear_field_is_exact_and_names_every_miss():
    rows = _grid(lambda k, x: 3.0 * x - 0.5 * k + 7.0)
    reference = np.array([[300.0, 55.0], [0.0, 12.5], [100.0, 61.0], [999.0, 5.0], [200.0, -2.0]])
    values, status = reference_grid_resample(rows[:, :2], [rows[:, 2]], reference, 1e-6, 1.0)
    assert values.shape == (1, 5)
    assert status == [
        (None, False),
        (None, False),
        ('above_source_range', False),
        ('speed_not_solved', False),
        ('below_source_range', False),
    ]
    expect = 3.0 * reference[:2, 1] - 0.5 * reference[:2, 0] + 7.0
    np.testing.assert_allclose(values[0, :2], expect, rtol=0, atol=1e-12)
    assert np.isnan(values[0, 2:]).all()


def test_snap_ties_to_the_even_rung_and_reconcile_drops_only_the_high_side():
    np.testing.assert_array_equal(
        reference_snap_torques(np.array([0.0, 20.0, 40.0, 60.0]), 20.0, 10.0), [10, 10, 50, 50]
    )
    a = np.array([[1.00000000049, 11.0, 30.0], [1.00000000051, 9.0, 30.0]])
    b = np.array([[1.0, 10.0, 4.0], [1.0, 9.0, 8.0], [1.0, 11.0, 90.0]])
    keep_a, keep_b = reference_reconcile(a, b, 20.0, 10.0, 0.25)
    assert keep_a.tolist() == [False, True]
    assert keep_b.tolist() == [True, True, False]


@pytest.mark.parametrize(('threshold', 'multiplicative'), [(0.5, False), (2.0, True)])
def test_a_planted_spike_is_found_and_a_smooth_field_has_none(threshold, multiplicative):
    smooth = _grid(lambda k, x: 1.0 + 0.01 * k + 0.02 * x)
    assert not reference_local_spikes(smooth, 1e-6, 2, threshold, multiplicative).any()
    spiked = smooth.copy()
    spiked[17, 2] *= 10.0
    assert np.flatnonzero(reference_local_spikes(spiked, 1e-6, 2, threshold, multiplicative)).tolist() == [17]


def test_a_planted_outlier_is_flagged_and_an_unsolved_point_takes_no_part():
    rows = _grid(lambda k, x: 0.001 * k + 0.05 * x)
    assert not reference_spatial_outliers(rows, 1.0, 6).any()
    rows[17, 2] += 5.0
    rows[3, 2] = np.nan
    assert np.flatnonzero(reference_spatial_outliers(rows, 1.0, 6)).tolist() == [17]


def test_a_vacuous_or_malformed_request_is_refused_by_name():
    with pytest.raises(ValueError, match='neighbor median'):
        reference_spatial_outliers(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0]]), 0.1, 2)
    with pytest.raises(ValueError, match='strictly positive'):
        reference_local_spikes(_grid(lambda _k, x: x), 0.0, 2, 2.0, True)
    with pytest.raises(ValueError, match='n x 3'):
        reference_local_spikes(np.zeros((4, 2)), 0.0, 2, 1.0, False)
    with pytest.raises(ValueError, match='nonnegative'):
        reference_grid_resample(np.zeros((2, 2)), [np.zeros(2)], np.zeros((1, 2)), 0.0, -1.0)
