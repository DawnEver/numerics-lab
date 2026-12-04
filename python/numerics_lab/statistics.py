"""Statistics of sampled data -- domain-free, native (``crates/numerics/src/statistics/``).

Inputs are float64 arrays: a time grid, samples and a period, or the rows of a scattered result grid. A refusal
(mismatched lengths, a non-positive period, too few points to answer) is a ``ValueError`` naming it, never a
plausible number.

* :func:`settled_cycle_envelope` -- ``(mean per-cycle detrended ripple, drift of the per-cycle midpoint)``.
* :func:`settled_per_cycle_drift` -- the spread of consecutive block means over their mean.
* :func:`settled_midpoint_shape` -- ``(trend over peak-to-peak, rising fraction)``: a RAMP or a SCATTER?
* :func:`settled_verdict` -- ``'settles'`` or ``'floor'`` from a sweep of drift ratios (end medians compared).
* :func:`settled_sweep_windows` -- one ``(start, end, mean, ripple, drift, trend, monotone_fraction)`` per window.
* :func:`steady_last_period_errors` -- a candidate record's last period against a reference's, phase-aligned on
  absolute time: ``flow``, ``load``, ``flow_harmonic``, ``port_power``, ``load_power``, ``power_difference``.
* :func:`reference_grid_resample` -- a source's columns onto reference ``(key, x)`` rows, per key over ``x``, with a
  below-range budget; one ``(miss_reason | None, extrapolated)`` per row, in reference order.
* :func:`reference_snap_torques` -- each ``x`` on its nearest rung of ``offset + i * step`` (ties to even).
* :func:`reference_reconcile` -- ``(keep_a, keep_b)``: rows the other run's ladder-cell median contradicts.
* :func:`reference_local_spikes` -- per key, deviations from a centered rolling median over ``x``.
* :func:`reference_spatial_outliers` -- deviations from the median of the ``k`` nearest normalized neighbors.
"""

from __future__ import annotations

from numerics_lab._native import (
    reference_grid_resample,
    reference_local_spikes,
    reference_reconcile,
    reference_snap_torques,
    reference_spatial_outliers,
    settled_cycle_envelope,
    settled_midpoint_shape,
    settled_per_cycle_drift,
    settled_sweep_windows,
    settled_verdict,
    steady_last_period_errors,
)

__all__ = [
    'reference_grid_resample',
    'reference_local_spikes',
    'reference_reconcile',
    'reference_snap_torques',
    'reference_spatial_outliers',
    'settled_cycle_envelope',
    'settled_midpoint_shape',
    'settled_per_cycle_drift',
    'settled_sweep_windows',
    'settled_verdict',
    'steady_last_period_errors',
]
