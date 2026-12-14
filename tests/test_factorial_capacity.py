"""Check shared-resource decisions against exact enumerated witnesses."""

from fractions import Fraction as Q
from itertools import product
from random import Random

import pytest

from cora.reconfiguration.exact_affine_witness import exact_affine_witness
from cora.reconfiguration.factorial_capacity import factorial_capacity_plan


def reference_bounds(base, base_radius, means, radii, costs, uses, capacity, eta,
                     baseline_uses=None):
    sizes = [len(row) + 1 for row in means]
    if baseline_uses is None:
        baseline_uses = [0] * len(sizes)
    states = [state for state in product(*(range(n) for n in sizes))
              if sum(uses[g][s - 1] if s else baseline_uses[g]
                     for g, s in enumerate(state)) <= capacity]
    features = [[1] + [int(s == alt) for s, n in zip(state, sizes)
                       for alt in range(1, n)] for state in states]
    probes = [i for i, state in enumerate(states) if sum(s != 0 for s in state) <= 1]
    obs, boxes = [], []
    for i in probes:
        state = states[i]
        if not any(state):
            obs.append(base)
            boxes.append(base_radius)
        else:
            group = next(g for g, s in enumerate(state) if s)
            obs.append(means[group][state[group] - 1])
            boxes.append(radii[group][state[group] - 1])
    bounds = {}
    for i, state in enumerate(states):
        cost = sum((costs[g][s - 1] for g, s in enumerate(state) if s), Q(0))
        witness = exact_affine_witness(features, probes, obs, boxes, eta, 0, i, cost)
        bounds[state] = Q(witness['lower'])
    return bounds


@pytest.mark.parametrize('sizes', [(2, 2), (3, 2), (2, 2, 2), (3, 2, 2)])
def test_resource_dp_matches_all_feasible_exact_witnesses(sizes):
    rng = Random(4850 + sum(sizes))
    for _ in range(20):
        cap = rng.randrange(1, 5)
        base, base_radius = Q(rng.randrange(-4, 5), 7), Q(rng.randrange(4), 20)
        means = [[Q(rng.randrange(-8, 15), 7) for _ in range(n - 1)] for n in sizes]
        radii = [[Q(rng.randrange(4), 20) for _ in range(n - 1)] for n in sizes]
        costs = [[Q(rng.randrange(5), 20) for _ in range(n - 1)] for n in sizes]
        uses = [[rng.randrange(cap + 1) for _ in range(n - 1)] for n in sizes]
        eta = Q(rng.randrange(4), 20)
        result = factorial_capacity_plan(base, base_radius, means, radii, costs, uses, cap, eta)
        reference = reference_bounds(base, base_radius, means, radii, costs, uses, cap, eta)
        state = tuple(result['proposed_states'])
        assert Q(result['conditional_lower_bound']) == max(reference.values())
        assert reference[state] == max(reference.values())
        assert result['resource_used'] == sum(uses[g][s - 1] for g, s in enumerate(state) if s)
        assert not result['adoption_authorized'] and not result['operational_certificate']


def test_capacity_can_favor_a_lower_scoring_local_state_and_an_untested_combination():
    result = factorial_capacity_plan(0, 0, [[Q(9, 10), Q(6, 10)], [Q(6, 10)]],
                                     [[0, 0], [0]], [[0, 0], [0]],
                                     [[2, 1], [1]], 2, Q(1, 20))
    assert result['proposed_states'] == [2, 1]
    assert Q(result['conditional_lower_bound']) == 1
    assert result['resource_used'] == 2


def test_status_quo_wins_a_zero_tie_even_at_zero_capacity():
    result = factorial_capacity_plan(0, 0, [[Q(1, 2)]], [[0]], [[Q(1, 2)]], [[0]], 0, 0)
    assert result['proposed_states'] == [0]
    assert Q(result['conditional_lower_bound']) == 0


def test_resource_conflict_excludes_an_otherwise_better_combination():
    result = factorial_capacity_plan(0, 0, [[Q(4, 5)], [Q(7, 10)]],
                                     [[0], [0]], [[0], [0]], [[1], [1]], 1, 0)
    assert result['proposed_states'] == [1, 0]
    assert Q(result['conditional_lower_bound']) == Q(4, 5)
    assert result['resource_used'] == 1


def test_nonzero_baseline_can_release_resource_before_other_changes():
    baseline_uses = [1, 1, 0]
    uses = [[0], [2], [1]]
    means = [[Q(3, 5)], [Q(3, 5)], [Q(3, 5)]]
    radii, costs = [[0], [0], [0]], [[0], [0], [0]]
    result = factorial_capacity_plan(0, 0, means, radii, costs, uses, 3, Q(1, 50),
                                     baseline_resource_uses=baseline_uses)
    reference = reference_bounds(0, 0, means, radii, costs, uses, 3, Q(1, 50), baseline_uses)
    assert result['proposed_states'] == [1, 1, 1]
    assert Q(result['conditional_lower_bound']) == max(reference.values())
    assert result['resource_used'] == 3
    # Increasing both groups first would exceed capacity; releasing group 0
    # first yields the feasible occupancies 1 -> 2 -> 3.
    assert sum(baseline_uses) + 1 + 1 > 3
    assert [sum(baseline_uses) - 1 + k for k in (0, 1, 2)] == [1, 2, 3]


def test_status_quo_retains_its_nonzero_baseline_resource():
    result = factorial_capacity_plan(0, 0, [[-1]], [[0]], [[0]], [[0]], 2, 0,
                                     baseline_resource_uses=[2])
    assert result['proposed_states'] == [0] and result['resource_used'] == 2


def test_nonzero_baselines_match_enumerated_exact_witnesses():
    rng = Random(485013)
    sizes = (3, 2, 2)
    for _ in range(25):
        baseline_uses = [rng.randrange(3) for _ in sizes]
        total = sum(baseline_uses)
        cap = total + rng.randrange(3)
        uses = [[rng.randrange(cap - total + baseline_uses[g] + 1)
                 for _ in range(size - 1)] for g, size in enumerate(sizes)]
        means = [[Q(rng.randrange(-4, 12), 7) for _ in range(n - 1)] for n in sizes]
        radii = [[Q(rng.randrange(4), 20) for _ in range(n - 1)] for n in sizes]
        costs = [[Q(rng.randrange(5), 20) for _ in range(n - 1)] for n in sizes]
        eta = Q(rng.randrange(3), 20)
        result = factorial_capacity_plan(0, 0, means, radii, costs, uses, cap, eta,
                                         baseline_resource_uses=baseline_uses)
        reference = reference_bounds(0, 0, means, radii, costs, uses, cap, eta, baseline_uses)
        selected = tuple(result['proposed_states'])
        assert Q(result['conditional_lower_bound']) == max(reference.values())
        assert reference[selected] == max(reference.values())
        assert result['resource_used'] == sum(uses[g][s - 1] if s else baseline_uses[g]
                                              for g, s in enumerate(selected))


@pytest.mark.parametrize('capacity', [1, 2])
def test_conditional_safety_on_bounded_model_and_observation_corners(capacity):
    states = list(product(range(2), repeat=2))
    probes = [(0, 0), (1, 0), (0, 1)]
    eta, rho = Q(1, 10), Q(1, 20)
    costs = [[Q(1, 10)], [Q(1, 20)]]
    for residual_signs in product((-1, 1), repeat=len(states)):
        values = {state: Q(2, 5) * state[0] + Q(3, 5) * state[1] + eta * sign
                  for state, sign in zip(states, residual_signs)}
        for noise_signs in product((-1, 1), repeat=len(probes)):
            observed = [values[state] + rho * sign for state, sign in zip(probes, noise_signs)]
            result = factorial_capacity_plan(observed[0], rho,
                [[observed[1]], [observed[2]]], [[rho], [rho]], costs,
                [[1], [1]], capacity, eta)
            target = tuple(result['proposed_states'])
            true_gain = values[target] - values[(0, 0)]
            true_gain -= sum((costs[g][s - 1] for g, s in enumerate(target) if s), Q(0))
            assert true_gain >= Q(result['conditional_lower_bound']) >= 0


def test_work_guard_rejects_an_oversized_dynamic_program():
    count = 2_000
    with pytest.raises(ValueError, match='work limit'):
        factorial_capacity_plan(0, 0, [[0] * count], [[0] * count],
                                [[0] * count], [[0] * count], 1_000, 0)


@pytest.mark.parametrize('changes', [
    {'capacity': True}, {'capacity': -1}, {'capacity': 1.5},
    {'resource_uses': [[True], [0]]}, {'resource_uses': [[-1], [0]]},
    {'resource_uses': [[2], [0]]}, {'resource_uses': [[0, 1], [0]]},
    {'baseline_resource_uses': [1]}, {'baseline_resource_uses': [2, 0]},
    {'baseline_resource_uses': [True, 0]},
    {'baseline_resource_uses': [0, 1], 'resource_uses': [[1], [1]]},
    {'radii': [[-1], [0]]}, {'eta': -1}, {'costs': [[0], [-1]]},
    {'observations': [[0]]}, {'capacity': 250_000},
])
def test_invalid_or_infeasible_star_inputs_fail_closed(changes):
    args = dict(baseline=0, baseline_radius=0, observations=[[0], [0]],
                radii=[[0], [0]], costs=[[0], [0]], resource_uses=[[0], [0]],
                capacity=1, eta=0)
    args.update(changes)
    with pytest.raises(ValueError):
        factorial_capacity_plan(**args)
