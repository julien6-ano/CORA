"""Exact lower-bound selection for a fully factorized star design.

This specialized variant does not build the Cartesian catalogue. It assumes
the supplied individual costs are shortest-path costs in independent group
graphs and that every combination is both admissible and reachable. It does
not verify these assumptions, the model-error bound or observation coverage.
It never authorizes a deployment.
"""

from fractions import Fraction

from .exact_affine_witness import _rational, _sequence


MAX_GROUPS = 256
MAX_ALTERNATIVES = 8192


def factorial_star_plan(baseline, baseline_radius, observations, radii, costs, eta):
    """Maximize CORA's star-design box lower bound in exact arithmetic.

    ``observations[g][j]`` is the observed mean for changing group ``g``
    alone to its alternative ``j + 1``. The matching radius and shortest
    group-transition cost are in ``radii`` and ``costs``. The unchanged
    group state has index zero. The observation intervals are simultaneous,
    not independent; their validity and the model bound ``eta`` are supplied
    assumptions. Ties with the status quo favor it; ties among other targets
    are resolved deterministically but need not match another implementation.

    Arithmetic is exact for the input values, including the binary value of
    floating-point arguments. Its cost depends on their rational bit lengths.
    The claimed linearithmic operation count excludes obtaining shortest
    paths, observations, model-error and noise bounds, and controller costs.
    """
    baseline = _rational(baseline, 'baseline observation')
    baseline_radius = _rational(baseline_radius, 'baseline radius')
    eta = _rational(eta, 'model error bound')
    if baseline_radius < 0 or eta < 0:
        raise ValueError('radii and model error bound must be nonnegative')
    observations = _sequence(observations, 'observations')
    radii = _sequence(radii, 'radii')
    costs = _sequence(costs, 'costs')
    if not 1 <= len(observations) <= MAX_GROUPS:
        raise ValueError('unsupported number of groups')
    if len(radii) != len(observations) or len(costs) != len(observations):
        raise ValueError('group dimensions must agree')

    local_best = []
    alternatives = 0
    for group, (means, bounds, transitions) in enumerate(zip(observations, radii, costs)):
        means = _sequence(means, 'group observations')
        bounds = _sequence(bounds, 'group radii')
        transitions = _sequence(transitions, 'group costs')
        if len(means) != len(bounds) or len(means) != len(transitions):
            raise ValueError('alternative dimensions must agree')
        alternatives += len(means)
        if alternatives > MAX_ALTERNATIVES:
            raise ValueError('unsupported number of alternatives')
        best = None
        for state, (mean, radius, cost) in enumerate(zip(means, bounds, transitions), start=1):
            mean = _rational(mean, 'observation')
            radius = _rational(radius, 'radius')
            cost = _rational(cost, 'group shortest cost')
            if radius < 0 or cost < 0:
                raise ValueError('radii and group costs must be nonnegative')
            score = mean - baseline - radius - baseline_radius - cost
            if best is None or score > best[0]:
                best = (score, group, state, cost)
        if best is not None:
            local_best.append(best)

    # For any fixed number of changed groups, the best target selects each
    # group's best local alternative and then the largest group scores.
    local_best.sort(key=lambda item: (-item[0], item[1]))
    chosen_count = 0
    chosen_lower = Fraction(0)
    running_score = Fraction(0)
    for count, (score, _, _, _) in enumerate(local_best, start=1):
        running_score += score
        # A single change is directly observed: its model residual cancels.
        # For two or more, unique star weights amplify residuals by 2*count.
        lower = running_score if count == 1 else running_score - 2 * count * eta
        if lower > chosen_lower:
            chosen_count, chosen_lower = count, lower

    target = [0] * len(observations)
    total_cost = Fraction(0)
    for _, group, state, cost in local_best[:chosen_count]:
        target[group] = state
        total_cost += cost
    return {
        'proposed_states': target,
        'conditional_lower_bound': str(chosen_lower),
        'proposed_cost': str(total_cost),
        'probes': alternatives + 1,
        'hypotheses_verified': False,
        'observation_coverage_verified': False,
        'graph_and_costs_verified': False,
        'adoption_authorized': False,
        'operational_certificate': False,
    }
