"""A structured star planner with unequal fixed sampling allocations.

This research prototype assumes binary groups, fully reachable combinations,
separable known costs, a valid model-error bound and independent sub-Gaussian
observations. It does not establish these assumptions or authorize deployment.
Its floating-point calculations are not formal numerical certificates.
"""

import math
import numbers
import sys


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return float(value)


def _parameters(groups, sigma, eta, delta):
    if isinstance(groups, bool) or not isinstance(groups, int) or not 2 <= groups <= 4096:
        raise ValueError('groups must be an integer between 2 and 4096')
    sigma, eta, delta = (_finite_real(sigma, 'sigma'), _finite_real(eta, 'eta'),
                         _finite_real(delta, 'delta'))
    if sigma < 0 or eta < 0 or not 0 < delta < 1:
        raise ValueError('require sigma, eta >= 0 and 0 < delta < 1')
    # log(2*(2**groups - 1)/delta), without constructing the full catalog.
    log_term = ((groups + 1) * math.log(2) + math.log1p(-math.ldexp(1., -groups))
                - math.log(delta))
    return sigma, eta, delta, log_term


def star_unequal_sample_budget(groups, sigma, eta, delta, epsilon):
    """Sufficient per-edit observations for fixed allocation n0=groups*n.

    Returns ``None`` for the per-edit count when this *sufficient bound* does
    not apply; this is not an impossibility claim. Decision observations alone
    are counted. The model/noise bounds, design and costs must be established
    independently of the data and their acquisition costs are not included.
    """
    sigma, eta, delta, log_term = _parameters(groups, sigma, eta, delta)
    epsilon = _finite_real(epsilon, 'epsilon')
    if epsilon <= 0:
        raise ValueError('epsilon must be positive')
    margin = epsilon - 4 * groups * eta
    if margin <= 0:
        return {'observations_per_edit': None, 'status_quo_observations': None,
                'decision_observations': None, 'includes_calibration': False}
    # Form the ratio first: squaring tiny, comparable values separately can
    # underflow both numerator and denominator to zero.
    ratio = sigma / margin
    scale = 16 * groups * log_term
    if not math.isfinite(ratio) or ratio > math.sqrt(sys.float_info.max / scale):
        raise OverflowError('required sample count is outside floating-point range')
    required = scale * ratio * ratio
    if not math.isfinite(required):
        raise OverflowError('required sample count is outside floating-point range')
    n = max(1, math.ceil(required))
    return {'observations_per_edit': n, 'status_quo_observations': groups * n,
            'decision_observations': 2 * groups * n, 'includes_calibration': False}


def subgaussian_star_plan(baseline, observations, costs, sigma, eta, delta, observations_per_edit):
    """Maximize this star design's simultaneous lower bound by sorting.

    Each input mean for a one-group change uses ``observations_per_edit``
    observations; the baseline mean uses ``groups * observations_per_edit``.
    The means, costs, sigma and eta must satisfy the module's assumptions. The
    estimates and bounds are not verified; no actual decision is authorized.
    """
    observations = list(observations)
    costs = list(costs)
    groups = len(observations)
    sigma, eta, delta, log_term = _parameters(groups, sigma, eta, delta)
    if len(costs) != groups:
        raise ValueError('one cost is required for each group')
    n = observations_per_edit
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError('observations_per_edit must be a positive integer')
    baseline = _finite_real(baseline, 'baseline')
    means = [_finite_real(x, 'observation') for x in observations]
    costs = [_finite_real(x, 'cost') for x in costs]
    if any(x < 0 for x in costs):
        raise ValueError('costs must be nonnegative')
    scores = [mean - baseline - cost for mean, cost in zip(means, costs)]
    order = sorted(range(groups), key=lambda i: (-scores[i], i))
    q_scale = sigma * math.sqrt(2 * log_term / n)
    if not math.isfinite(q_scale) or not all(math.isfinite(x) for x in scores):
        raise OverflowError('planning arithmetic exceeds floating-point range')
    best_lower, count, total = 0., 0, 0.
    for k, i in enumerate(order, 1):
        total += scores[i]
        radius = q_scale * math.sqrt(k + k * k / groups) + (2 * k * eta if k >= 2 else 0.)
        lower = total - radius
        if not math.isfinite(lower):
            raise OverflowError('planning arithmetic exceeds floating-point range')
        if lower > best_lower:
            best_lower, count = lower, k
    states = [0] * groups
    for i in order[:count]:
        states[i] = 1
    return {'proposed_states': states, 'conditional_lower_bound': best_lower,
            'decision_observations': 2 * groups * n,
            'assumptions_verified': False, 'adoption_authorized': False,
            'operational_certificate': False}
