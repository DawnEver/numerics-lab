"""Statistics of sampled periodic signals -- domain-free, native (``crates/numerics/src/statistics/``).

Inputs are float64 arrays: a time grid, samples and a period. A refusal (mismatched lengths, a non-positive period,
too few blocks or windows to answer) is a ``ValueError`` naming it, never a plausible number.

* :func:`settled_cycle_envelope` -- ``(mean per-cycle detrended ripple, drift of the per-cycle midpoint)``.
* :func:`settled_per_cycle_drift` -- the spread of consecutive block means over their mean.
* :func:`settled_midpoint_shape` -- ``(trend over peak-to-peak, rising fraction)``: a RAMP or a SCATTER?
* :func:`settled_verdict` -- ``'settles'`` or ``'floor'`` from a sweep of drift ratios (end medians compared).
* :func:`settled_sweep_windows` -- one ``(start, end, mean, ripple, drift, trend, monotone_fraction)`` per window.
* :func:`steady_last_period_errors` -- a candidate record's last period against a reference's, phase-aligned on
  absolute time: ``flow``, ``load``, ``flow_harmonic``, ``port_power``, ``load_power``, ``power_difference``.
"""

from __future__ import annotations

from numerics_lab._native import (
    settled_cycle_envelope,
    settled_midpoint_shape,
    settled_per_cycle_drift,
    settled_sweep_windows,
    settled_verdict,
    steady_last_period_errors,
)

__all__ = [
    'settled_cycle_envelope',
    'settled_midpoint_shape',
    'settled_per_cycle_drift',
    'settled_sweep_windows',
    'settled_verdict',
    'steady_last_period_errors',
]
