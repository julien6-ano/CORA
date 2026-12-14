"""Exploratory predictable empirical-Bernstein bounds for paired returns.

Implements the fixed-horizon form of Waudby-Smith and Ramdas (2024), Theorem 2
and Remark 1, applied to differences in [-1,1] mapped to [0,1]. Rows may share
episode keys; for each contrast, successive columns must have a common
conditional mean and bounded support. No assumption or arithmetic is certified.
"""
from __future__ import annotations

import math
import numpy as np


def predictable_paired_intervals(returns, baseline, delta=0.05):
    """Return simultaneous, intersected fixed-horizon contrast intervals.

    ``returns`` has shape (organizations, episodes), with entries in [0,1].
    The horizon, order, support and the whole contrast family must be fixed
    before seeing outcomes. A union bound splits ``delta`` over the non-baseline
    rows. Each row uses only earlier observations to choose its next weight.

    The returned point ``center`` is a weighted mean at the final time, not
    the ordinary sample mean. The running intersection need not be symmetric
    around this center and may be empty on a coverage-failure event. A separate
    call for a different horizon is a different procedure and requires its own
    allocation if the horizon was selected using outcomes.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError('Need at least two organizations and two episodes')
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError('Returns must be finite and in [0,1]')
    if (isinstance(baseline, (bool, np.bool_)) or not isinstance(baseline, (int, np.integer))
            or not 0 <= baseline < len(x)):
        raise ValueError('Invalid baseline row')
    if (isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (float, int, np.floating, np.integer))
            or not math.isfinite(float(delta)) or not 0 < delta < 1):
        raise ValueError('delta must be finite and in (0,1)')

    indices = np.flatnonzero(np.arange(len(x)) != baseline)
    # Each paired contrast in [-1,1] maps to [0,1]; row dependence is allowed.
    y = (x[indices] - x[baseline] + 1.) / 2.
    m, n = y.shape
    log_term = math.log(2.) + math.log(m) - math.log(float(delta))
    cumulative = np.cumsum(y, axis=1)
    previous_sum = np.concatenate((np.zeros((m, 1)), cumulative[:, :-1]), axis=1)
    mean_previous = (.5 + previous_sum) / np.arange(1, n + 1)
    mean_current = (.5 + cumulative) / np.arange(2, n + 2)
    variance_current = (.25 + np.cumsum((y - mean_current) ** 2, axis=1)) / np.arange(2, n + 2)
    variance_previous = np.concatenate((np.full((m, 1), .25), variance_current[:, :-1]), axis=1)
    weight = np.minimum(.5, np.sqrt(2. * log_term / (n * variance_previous)))
    sum_weight = np.cumsum(weight, axis=1)
    center = np.cumsum(weight * y, axis=1) / sum_weight
    psi = -np.log1p(-weight) - weight
    penalty = np.cumsum((y - mean_previous) ** 2 * psi, axis=1)
    radius = (log_term + penalty) / sum_weight
    lower = np.maximum(0., np.max(center - radius, axis=1))
    upper = np.minimum(1., np.min(center + radius, axis=1))
    return {'indices': indices, 'center': 2. * center[:, -1] - 1.,
            'lower': 2. * lower - 1., 'upper': 2. * upper - 1.,
            'empty': lower > upper, 'horizon': n, 'family_error': float(delta),
            'horizon_fixed_in_advance_required': True,
            'support_and_common_conditional_mean_verified': False,
            'formal_arithmetic_verified': False, 'adoption_authorized': False}
