"""Check the specialized planner against independently enumerated bounds."""

from fractions import Fraction as Q
from itertools import product
from random import Random

import pytest

from cora.reconfiguration.exact_affine_witness import exact_affine_witness
from cora.reconfiguration.factorial_star import factorial_star_plan


def _features(state, sizes):
    return [1] + [int(value == alt) for value, size in zip(state, sizes)
                  for alt in range(1, size)]


def _enumerated_bounds(base, base_radius, means, radii, costs, eta):
    sizes = [len(row) + 1 for row in means]
    states = list(product(*(range(n) for n in sizes)))
    features = [_features(state, sizes) for state in states]
    probes = [i for i, state in enumerate(states) if sum(s != 0 for s in state) <= 1]
    obs = [base if not any(states[i]) else means[next(g for g, s in enumerate(states[i]) if s)][max(states[i]) - 1]
           for i in probes]
    box = [base_radius if not any(states[i]) else radii[next(g for g, s in enumerate(states[i]) if s)][max(states[i]) - 1]
           for i in probes]
    result = {}
    for i, state in enumerate(states):
        cost = sum((costs[g][s - 1] for g, s in enumerate(state) if s), Q(0))
        result[state] = Q(exact_affine_witness(features, probes, obs, box, eta, 0, i, cost)['lower'])
    return result


@pytest.mark.parametrize('sizes', [(2, 2), (3, 2), (2, 2, 2), (1, 3, 2)])
def test_optimized_target_matches_every_enumerated_witness(sizes):
    rng = Random(9900 + sum(sizes))
    for _ in range(20):
        base = Q(rng.randrange(-4, 5), 7)
        base_radius = Q(rng.randrange(4), 20)
        means = [[Q(rng.randrange(-8, 15), 7) for _ in range(n - 1)] for n in sizes]
        radii = [[Q(rng.randrange(4), 20) for _ in range(n - 1)] for n in sizes]
        costs = [[Q(rng.randrange(5), 20) for _ in range(n - 1)] for n in sizes]
        eta = Q(rng.randrange(4), 20)
        result = factorial_star_plan(base, base_radius, means, radii, costs, eta)
        reference = _enumerated_bounds(base, base_radius, means, radii, costs, eta)
        assert Q(result['conditional_lower_bound']) == max(reference.values())
        assert reference[tuple(result['proposed_states'])] == max(reference.values())
        assert not result['adoption_authorized'] and not result['operational_certificate']


def test_one_change_is_direct_even_with_large_model_error():
    result = factorial_star_plan(0, 0, [[Q(3, 4)], [Q(1, 2)]], [[0], [0]], [[0], [0]], Q(1))
    assert result['proposed_states'] == [1, 0]
    assert Q(result['conditional_lower_bound']) == Q(3, 4)


def test_two_changes_can_beat_every_tested_singleton():
    result = factorial_star_plan(0, 0, [[Q(7, 10)], [Q(6, 10)]], [[0], [0]], [[0], [0]], Q(1, 10))
    assert result['proposed_states'] == [1, 1]
    assert Q(result['conditional_lower_bound']) == Q(9, 10)


def test_tie_with_status_quo_favors_status_quo():
    result = factorial_star_plan(0, 0, [[Q(1, 2)], [Q(-1, 2)]], [[0], [0]], [[Q(1, 2)], [0]], 0)
    assert result['proposed_states'] == [0, 0]
    assert Q(result['conditional_lower_bound']) == 0


@pytest.mark.parametrize('kwargs', [
    dict(baseline_radius=-1), dict(eta=-1), dict(radii=[[-1], [0]]),
    dict(costs=[[0], [-1]]), dict(observations=[[0]], radii=[[0], [0]]),
    dict(observations=[[0, 1], [0]], radii=[[0], [0]]),
    dict(baseline=float('nan')), dict(eta=True), dict(observations=[]),
])
def test_invalid_inputs_fail_closed(kwargs):
    args = dict(baseline=0, baseline_radius=0, observations=[[0], [0]],
                radii=[[0], [0]], costs=[[0], [0]], eta=0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        factorial_star_plan(**args)


def test_no_catalogue_enumeration_is_required():
    groups = 100
    result = factorial_star_plan(0, 0, [[Q(1, 10)]] * groups,
                                 [[0]] * groups, [[0]] * groups, Q(1, 100))
    assert result['proposed_states'] == [1] * groups
    assert result['probes'] == groups + 1
    assert Q(result['conditional_lower_bound']) == 8


def test_conditional_safety_across_finite_model_and_noise_corners():
    states = list(product(range(2), repeat=3))
    features = [_features(state, [2, 2, 2]) for state in states]
    probes = [0, 4, 2, 1]
    eta, radius = Q(1, 10), Q(1, 20)
    theta = [Q(0), Q(3, 10), Q(2, 5), Q(3, 5)]
    costs = [[Q(1, 10)], [Q(1, 20)], [0]]
    for signs in product((-1, 1), repeat=len(states)):
        values = [sum((Q(x) * y for x, y in zip(row, theta)), Q(0)) + eta * sign
                  for row, sign in zip(features, signs)]
        for noise in product((-1, 1), repeat=len(probes)):
            observed = [values[p] + radius * sign for p, sign in zip(probes, noise)]
            plan = factorial_star_plan(observed[0], radius, [[x] for x in observed[1:]],
                                       [[radius]] * 3, costs, eta)
            state = tuple(plan['proposed_states'])
            gain = values[states.index(state)] - values[0]
            gain -= sum((costs[g][s - 1] for g, s in enumerate(state) if s), Q(0))
            assert gain >= Q(plan['conditional_lower_bound']) >= 0
