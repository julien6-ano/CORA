"""Finite-horizon, early-stopping diagnostic for a binary star design.

This separate prototype changes the fixed-count H5: the probes and horizon are
fixed in advance, but the stopping time may depend on the observations. It
assumes complete reachability, separable nonnegative costs, a separately valid
model-error bound and the stated sub-Gaussian observation model. It neither
checks those assumptions nor verifies floating-point arithmetic and does not
authorize deployment.
"""

import math

from .factorial_star_subgaussian import _finite_real


def star_anytime_diagnostic(baseline, means, costs, *, count, max_count,
                            sigma, eta, delta, epsilon):
    """Report a proposal and gap diagnostic at one synchronous checkpoint.

    ``baseline`` and each single-change mean must use ``count`` samples. Each
    subsequent checkpoint uses the same fixed probes and at most ``max_count``
    samples per probe. The return is numerical and conditional; a true flag for
    ``stop_recommended`` is not an operational certificate.
    """
    means, costs = list(means), list(costs)
    groups = len(means)
    if not 2 <= groups <= 4096 or len(costs) != groups:
        raise ValueError('require 2 to 4096 groups and one cost per group')
    if (isinstance(count, bool) or not isinstance(count, int) or count < 1
            or isinstance(max_count, bool) or not isinstance(max_count, int)
            or max_count < count):
        raise ValueError('require integer counts 1 <= count <= max_count')
    baseline = _finite_real(baseline, 'baseline')
    means = [_finite_real(x, 'mean') for x in means]
    costs = [_finite_real(x, 'cost') for x in costs]
    sigma = _finite_real(sigma, 'sigma')
    eta = _finite_real(eta, 'eta')
    delta = _finite_real(delta, 'delta')
    epsilon = _finite_real(epsilon, 'epsilon')
    if any(x < 0 for x in costs) or sigma < 0 or eta < 0 or not 0 < delta < 1 or epsilon <= 0:
        raise ValueError('require nonnegative costs, sigma and eta, 0 < delta < 1, epsilon > 0')
    log_term = math.log(2) + math.log(groups + 1) + math.log(max_count) - math.log(delta)
    radius = sigma * math.sqrt(2 * log_term / count)
    scores = [mean - baseline - cost for mean, cost in zip(means, costs)]
    if not math.isfinite(radius) or not all(math.isfinite(x) for x in scores):
        raise OverflowError('planning arithmetic exceeds floating-point range')
    order = sorted(range(groups), key=lambda i: (-scores[i], i))
    best_lower, best_upper, selected_k, cumulative = 0., 0., 0, 0.
    for k, index in enumerate(order, 1):
        cumulative += scores[index]
        width = 2 * k * radius + (2 * k * eta if k >= 2 else 0.)
        lower, upper = cumulative - width, cumulative + width
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise OverflowError('planning arithmetic exceeds floating-point range')
        if lower > best_lower:
            best_lower, selected_k = lower, k
        best_upper = max(best_upper, upper)
    gap = best_upper - best_lower
    if not math.isfinite(gap):
        raise OverflowError('planning arithmetic exceeds floating-point range')
    states = [0] * groups
    for index in order[:selected_k]:
        states[index] = 1
    return {'proposed_states': states, 'lower_bound_diagnostic': best_lower,
            'upper_max_diagnostic': best_upper, 'regret_gap_diagnostic': gap,
            'noise_radius': radius, 'stop_recommended': gap <= epsilon,
            'decision_observations': (groups + 1) * count,
            'max_decision_observations': (groups + 1) * max_count,
            'assumptions_verified': False, 'adoption_authorized': False,
            'operational_certificate': False,
            'scope': 'finite-horizon fixed-probe adaptive stopping; diagnostic only'}


def star_anytime_sufficient_count(groups, max_count, sigma, eta, delta, epsilon):
    """Return a sufficient per-probe count for the diagnostic gap to close.

    Failure of this upper bound does not establish impossibility. The output
    excludes all calibration, probe selection, graph construction and simulation
    overheads. In particular it assumes an independently justified eta. The
    result uses floating-point arithmetic: even near an integer boundary, the
    returned count is indicative, not a numerically certified sufficient count.
    """
    if isinstance(groups, bool) or not isinstance(groups, int) or not 2 <= groups <= 4096:
        raise ValueError('groups must be an integer between 2 and 4096')
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1:
        raise ValueError('max_count must be a positive integer')
    sigma, eta = _finite_real(sigma, 'sigma'), _finite_real(eta, 'eta')
    delta, epsilon = _finite_real(delta, 'delta'), _finite_real(epsilon, 'epsilon')
    if sigma < 0 or eta < 0 or not 0 < delta < 1 or epsilon <= 0:
        raise ValueError('require sigma, eta >= 0, 0 < delta < 1 and epsilon > 0')
    margin = epsilon / (4 * groups) - eta
    if margin <= 0:
        return {'sufficient_count': None, 'within_horizon': False,
                'decision_observations': None, 'includes_calibration': False,
                'count_numerically_certified': False}
    log_term = math.log(2) + math.log(groups + 1) + math.log(max_count) - math.log(delta)
    ratio = sigma / margin
    required = 2 * log_term * ratio * ratio
    if not math.isfinite(required):
        raise OverflowError('required sample count is outside floating-point range')
    count = max(1, math.ceil(required))
    return {'sufficient_count': count, 'within_horizon': count <= max_count,
            'decision_observations': (groups + 1) * count,
            'includes_calibration': False, 'count_numerically_certified': False}
