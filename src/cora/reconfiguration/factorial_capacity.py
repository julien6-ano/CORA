"""Conditional exact star-bound selection with one shared integer resource.

This development prototype assumes every supplied single-group change is a
testable, directly executable edit from the baseline. Its nonnegative integer
resource use and edit cost are fixed independently of other groups. A target
is admissible exactly when the sum of its resource uses does not exceed the
capacity. The declared edits change each group at most once, directly from its
baseline state. Each direct edit is available at its stated cost from every
admissible global state in which the group is unchanged, with no intermediate
resource spike. A feasible order executes resource-releasing edits first.
The prototype checks the arithmetic, not these assumptions,
the observation boxes or the model-error bound. It never authorizes adoption.
"""

from fractions import Fraction
from numbers import Integral

from .exact_affine_witness import _rational, _sequence
from .factorial_star import MAX_ALTERNATIVES, MAX_GROUPS


MAX_DP_STATES = 250_000
MAX_DP_TRANSITIONS = 2_000_000


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def factorial_capacity_plan(baseline, baseline_radius, observations, radii,
                            costs, resource_uses, capacity, eta, *,
                            baseline_resource_uses=None):
    """Maximize star lower bounds over resource-feasible organizations.

    Arrays have one row per group and one element per non-baseline local
    state. Resource uses are absolute per-group consumptions, including the
    optional baseline consumptions (zero by default). Each listed singleton
    must fit the shared capacity and be testable.
    The edit graph contains only direct baseline-to-state edits; a group can
    be changed at most once. Costs do not describe arbitrary shortest paths
    whose intermediate states may require additional resources.

    The dynamic program retains changed-group counts because model residuals
    cancel for one change and can amplify by ``2*k`` for ``k >= 2``. It uses
    exact rational arithmetic for supplied numerical inputs. Its operation
    count is pseudo-polynomial in capacity; input collection, verification,
    physical execution and rational bit complexity are excluded.
    """
    baseline = _rational(baseline, 'baseline observation')
    baseline_radius = _rational(baseline_radius, 'baseline radius')
    eta = _rational(eta, 'model error bound')
    if baseline_radius < 0 or eta < 0:
        raise ValueError('radii and model error bound must be nonnegative')
    capacity = _integer(capacity, 'capacity')
    arrays = [_sequence(x, name) for x, name in (
        (observations, 'observations'), (radii, 'radii'),
        (costs, 'costs'), (resource_uses, 'resource uses'))]
    groups = len(arrays[0])
    if not 1 <= groups <= MAX_GROUPS or any(len(a) != groups for a in arrays):
        raise ValueError('unsupported or inconsistent group dimensions')
    # Sum of the worst-case number of states across all group prefixes.
    if (groups + 1) * (groups + 2) // 2 * (capacity + 1) > MAX_DP_STATES:
        raise ValueError('capacity and group count exceed the DP state limit')
    if baseline_resource_uses is None:
        baseline_uses = [0] * groups
    else:
        baseline_uses = [_integer(x, 'baseline resource use') for x in
                         _sequence(baseline_resource_uses, 'baseline resource uses')]
        if len(baseline_uses) != groups:
            raise ValueError('baseline resource dimensions must agree')
    baseline_total = sum(baseline_uses)
    if baseline_total > capacity:
        raise ValueError('baseline exceeds capacity')

    choices = []
    alternative_count = 0
    for group, rows in enumerate(zip(*arrays)):
        means, bounds, transitions, uses = [
            _sequence(row, name) for row, name in zip(
                rows, ('group observations', 'group radii', 'group costs', 'group resource uses'))]
        if len({len(means), len(bounds), len(transitions), len(uses)}) != 1:
            raise ValueError('alternative dimensions must agree')
        alternative_count += len(means)
        if alternative_count > MAX_ALTERNATIVES:
            raise ValueError('unsupported number of alternatives')
        alternatives = [(0, baseline_uses[group], Fraction(0), Fraction(0))]
        for state, (mean, radius, cost, use) in enumerate(zip(means, bounds, transitions, uses), 1):
            mean = _rational(mean, 'observation')
            radius = _rational(radius, 'radius')
            cost = _rational(cost, 'edit cost')
            use = _integer(use, 'resource use')
            if radius < 0 or cost < 0:
                raise ValueError('radii and edit costs must be nonnegative')
            if baseline_total - baseline_uses[group] + use > capacity:
                raise ValueError('a listed singleton exceeds capacity and cannot be a star probe')
            score = mean - baseline - radius - baseline_radius - cost
            alternatives.append((state, use, score, cost))
        choices.append(alternatives)

    # Conservative work guard for this prototype. It is not a complexity
    # bound for other implementations or a physical-resource guarantee.
    worst_transitions = sum((g + 1) * (capacity + 1) * len(row)
                            for g, row in enumerate(choices))
    if worst_transitions > MAX_DP_TRANSITIONS:
        raise ValueError('capacity and alternatives exceed the DP work limit')

    # Each node contains (score, parent, chosen local state). It is retained
    # for traceback without copying the complete state vector at each update.
    root = (Fraction(0), None, 0)
    current = {(0, 0): root}
    for alternatives in choices:
        following = {}
        for (count, used), node in current.items():
            for state, use, score, _ in alternatives:
                next_used = used + use
                if next_used > capacity:
                    continue
                key = (count + int(state != 0), next_used)
                value = node[0] + score
                if key not in following or value > following[key][0]:
                    following[key] = (value, node, state)
        current = following

    best_lower, best_node, best_resource = Fraction(0), None, baseline_total
    for (count, used), node in current.items():
        lower = node[0] - (2 * count * eta if count >= 2 else 0)
        if lower > best_lower:
            best_lower, best_node, best_resource = lower, node, used

    selected = [0] * groups
    if best_node is not None:
        for group in range(groups - 1, -1, -1):
            selected[group] = best_node[2]
            best_node = best_node[1]
    total_cost = sum((choices[g][state][3] for g, state in enumerate(selected)), Fraction(0))
    return {
        'proposed_states': selected,
        'conditional_lower_bound': str(best_lower),
        'proposed_cost': str(total_cost),
        'resource_used': best_resource,
        'probes': alternative_count + 1,
        'hypotheses_verified': False,
        'observation_coverage_verified': False,
        'resource_and_edits_verified': False,
        'adoption_authorized': False,
        'operational_certificate': False,
    }
