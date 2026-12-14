"""Exploratory paired H3 bounds from fixed-bet test martingales.

For each paired difference, map outcomes from [-1, 1] to [0, 1].  A fixed
bet produces one-sided tests of each candidate mean.  Confidence intervals
are inverted by bisection and a union bound covers all paired differences.
Only the assumed probability model yields coverage; floating-point arithmetic
and solver tolerances are not certified.  These functions do not authorize a
deployment or validate the assumptions.
"""
from __future__ import annotations

import math
import numpy as np

from .marginal_h3 import minimax_residual_bounds


def fixed_bet_paired_intervals(returns, baseline, delta=0.05, bet=0.99):
    """Simultaneous fixed-horizon intervals for differences to ``baseline``.

    Rows share each column's episode key.  Within each contrast, successive
    bounded outcomes must have the same conditional mean given the past.  A
    contrast's plus and minus products each receive delta/(2 * contrasts);
    no independence across organizations is required.  The family, horizon,
    bet and failure budget must be fixed in advance.  Selecting among bets,
    methods or horizons after looking at outcomes needs further allocation.
    """
    z = np.asarray(returns, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 1:
        raise ValueError('Need at least two organizations and one episode')
    if not np.isfinite(z).all() or np.any((z < 0) | (z > 1)):
        raise ValueError('Returns must be finite and in [0,1]')
    if (isinstance(baseline, (bool, np.bool_)) or not isinstance(baseline, (int, np.integer))
            or not 0 <= baseline < len(z)):
        raise ValueError('Invalid baseline')
    for value, name in ((delta, 'delta'), (bet, 'bet')):
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (float, int, np.floating, np.integer)) or
                not math.isfinite(float(value)) or not 0 < float(value) < 1):
            raise ValueError(f'{name} must be finite and in (0,1)')
    delta, bet = float(delta), float(bet)
    indices = np.flatnonzero(np.arange(len(z)) != baseline)
    x = (z[indices] - z[baseline] + 1.) / 2.
    family_size = len(indices)
    threshold = math.log(2.) + math.log(family_size) - math.log(delta)

    # Plus wealth decreases with the candidate mean; minus wealth increases.
    # Keep the rejected endpoints of each bisection bracket to round outward.
    lo, hi = np.zeros(family_size), np.ones(family_size)
    for _ in range(60):
        mid = (lo + hi) / 2.
        log_wealth = np.log((1. - bet) + bet * x / mid[:, None]).sum(axis=1)
        rejected = log_wealth >= threshold
        lo = np.where(rejected, mid, lo)
        hi = np.where(rejected, hi, mid)
    lower = np.where(np.any(x > 0, axis=1), lo, 0.)
    lo, hi = np.zeros(family_size), np.ones(family_size)
    for _ in range(60):
        mid = (lo + hi) / 2.
        # A midpoint can round to 1 after the interval reaches machine precision.
        denominator = np.maximum(1. - mid, np.finfo(float).tiny)
        log_wealth = np.log((1. - bet) + bet * (1. - x) / denominator[:, None]).sum(axis=1)
        rejected = log_wealth >= threshold
        hi = np.where(rejected, mid, hi)
        lo = np.where(rejected, lo, mid)
    upper = np.where(np.any(x < 1, axis=1), hi, 1.)
    return {'indices': indices, 'lower': 2. * lower - 1., 'upper': 2. * upper - 1.,
            'empty': lower > upper,
            'family_error': delta, 'bet': bet, 'horizon': z.shape[1],
            'fixed_family_and_bet_required': True, 'formal_arithmetic_verified': False,
            'adoption_authorized': False}


def fixed_bet_h3_bounds(features, returns, baseline, delta=0.05, bet=0.99):
    """Propagate fixed-bet difference boxes into a numerical H3 score bound.

    The features must have a column exactly equal to one, and all catalog
    returns, including untested ones, must lie in [0,1] for the support cap
    of 1/2.  Requiring an explicit column is conservative: a matrix whose
    span contains a constant only through other columns is also refused.
    The cap remains subject to numerical tolerances and support assumptions.
    """
    x = np.asarray(features, dtype=float)
    z = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('features must be a finite matrix with at least two rows')
    if z.ndim != 2 or z.shape[0] != len(x):
        raise ValueError('returns must have one row per feature row')
    contrasts = fixed_bet_paired_intervals(z, baseline, delta, bet)
    if np.any(contrasts['empty']):
        raise RuntimeError('Empty fixed-bet contrast interval')
    # A numerical near-match does not establish that the exact feature span
    # contains a constant; the universal support cap requires the latter.
    if not np.any(np.all(x == 1., axis=0)):
        raise ValueError('feature model must have an exact all-ones intercept column')
    idx = contrasts['indices']
    midpoint, radius = np.zeros(len(x)), np.zeros(len(x))
    midpoint[idx] = (contrasts['lower'] + contrasts['upper']) / 2.
    radius[idx] = (contrasts['upper'] - contrasts['lower']) / 2.
    centered = np.column_stack((x - x[baseline], np.ones(len(x))))
    result = minimax_residual_bounds(centered, midpoint, radius)
    result['upper'] = min(result['upper'], .5 + result['numerical_tolerance'])
    return {**result, 'baseline': int(baseline), 'delta': float(delta),
            'bet': float(bet), 'episodes': int(z.shape[1]),
            'contrast_indices': idx.tolist(), 'contrast_lower': contrasts['lower'].tolist(),
            'contrast_upper': contrasts['upper'].tolist(), 'formal_arithmetic_verified': False,
            'adoption_authorized': False}
