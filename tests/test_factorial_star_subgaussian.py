"""Check non-enumerating bounds against independently enumerated targets."""

from itertools import product
import math
from random import Random

import pytest

from cora.reconfiguration.factorial_star_subgaussian import (
    star_unequal_sample_budget, subgaussian_star_plan,
)


def brute_bounds(baseline, means, costs, sigma, eta, delta, n):
    g = len(means)
    scale = sigma * math.sqrt(2 * math.log(2 * (2**g - 1) / delta) / n)
    out = {}
    for states in product((0, 1), repeat=g):
        k = sum(states)
        center = sum((means[i] - baseline - costs[i]) * x for i, x in enumerate(states))
        radius = scale * math.sqrt(k + k * k / g) + (2 * k * eta if k >= 2 else 0)
        out[states] = center - radius
    return out


@pytest.mark.parametrize('groups', [2, 3, 5, 8])
def test_sorted_selection_matches_every_enumerated_target(groups):
    rng = Random(829 + groups)
    for _ in range(25):
        baseline = rng.uniform(-1, 1)
        means = [rng.uniform(-1, 2) for _ in range(groups)]
        costs = [rng.uniform(0, .5) for _ in range(groups)]
        sigma, eta, delta, n = .1, .02, .05, 7
        result = subgaussian_star_plan(baseline, means, costs, sigma, eta, delta, n)
        expected = brute_bounds(baseline, means, costs, sigma, eta, delta, n)
        assert result['conditional_lower_bound'] == pytest.approx(max(expected.values()))
        assert expected[tuple(result['proposed_states'])] == pytest.approx(max(expected.values()))
        assert result['decision_observations'] == 2 * groups * n
        assert not result['adoption_authorized'] and not result['operational_certificate']


def test_sufficient_budget_controls_all_radii_without_enumeration():
    for groups in (2, 3, 20, 200):
        for eta in (0., .001):
            sigma, delta, epsilon = .25, .05, 2.
            out = star_unequal_sample_budget(groups, sigma, eta, delta, epsilon)
            n = out['observations_per_edit']
            log_term = ((groups + 1) * math.log(2) + math.log1p(-math.ldexp(1., -groups))
                        - math.log(delta))
            for k in range(1, groups + 1):
                radius = (sigma * math.sqrt(2 * log_term * (k + k * k / groups) / n)
                          + (2 * k * eta if k >= 2 else 0.))
                assert 2 * radius <= epsilon + 1e-12
            assert out['status_quo_observations'] == groups * n
            assert out['decision_observations'] == 2 * groups * n
            assert out['includes_calibration'] is False


def test_safety_and_regret_on_all_small_model_and_noise_corners():
    groups, sigma, eta, delta, epsilon = 3, .15, .02, .1, 2.
    n = star_unequal_sample_budget(groups, sigma, eta, delta, epsilon)['observations_per_edit']
    states = list(product((0, 1), repeat=groups))
    probes = [states.index(tuple(int(i == j) for i in range(groups))) for j in range(groups)]
    theta, costs = (.3, .5, .2), (.1, .05, .02)
    log_term = math.log(2 * (2**groups - 1) / delta)
    for model_signs in product((-1., 1.), repeat=len(states)):
        values = [sum(t * s for t, s in zip(theta, state)) + eta * sign
                  for state, sign in zip(states, model_signs)]
        gains = [value - values[0] - sum(c * s for c, s in zip(costs, state))
                 for value, state in zip(values, states)]
        for signs in product((-1., 1.), repeat=groups + 1):
            errors = [sigma * signs[0] / math.sqrt(groups * n)] + [
                sigma * s / math.sqrt(n) for s in signs[1:]]
            if any(abs(sum(errors[i + 1] * x for i, x in enumerate(state)) - sum(state) * errors[0])
                   > sigma * math.sqrt(2 * log_term * (sum(state) + sum(state)**2 / groups) / n)
                   + 1e-12 for state in states):
                continue
            result = subgaussian_star_plan(values[0] + errors[0],
                [values[p] + e for p, e in zip(probes, errors[1:])], costs,
                sigma, eta, delta, n)
            selected = states.index(tuple(result['proposed_states']))
            assert gains[selected] >= result['conditional_lower_bound'] - 1e-12
            assert gains[selected] >= -1e-12
            assert max(gains) - gains[selected] <= epsilon + 1e-12


def test_unattainable_bound_is_not_a_general_impossibility_claim():
    out = star_unequal_sample_budget(3, .1, .1, .05, 1.)
    assert out['observations_per_edit'] is None
    assert out['decision_observations'] is None


def test_extreme_but_comparable_noise_and_tolerance_do_not_underflow():
    # Squaring each value first rounds both squares to zero in binary64.
    small = star_unequal_sample_budget(2, 1e-200, 0., .05, 1e-200)
    unit = star_unequal_sample_budget(2, 1., 0., .05, 1.)
    assert small['decision_observations'] == unit['decision_observations']
    noiseless = star_unequal_sample_budget(2, 0., 0., .05, 1e-200)
    assert noiseless['observations_per_edit'] == 1
    with pytest.raises(OverflowError):
        star_unequal_sample_budget(2, 1., 0., .05, 1e-200)


@pytest.mark.parametrize('groups,sigma,eta,delta,epsilon', [
    (1, .1, 0., .05, 1.), (True, .1, 0., .05, 1.),
    (2, -1., 0., .05, 1.), (2, .1, -1., .05, 1.),
    (2, .1, 0., .5, 0.), (2, .1, 0., 1., 1.),
])
def test_bad_budget_inputs_are_rejected(groups, sigma, eta, delta, epsilon):
    with pytest.raises(ValueError):
        star_unequal_sample_budget(groups, sigma, eta, delta, epsilon)


def test_large_instance_does_not_construct_full_catalog():
    groups = 1000
    result = subgaussian_star_plan(0., [1.] * groups, [0.] * groups, 0., .01, .05, 1)
    assert result['proposed_states'] == [1] * groups
    assert result['conditional_lower_bound'] == pytest.approx(980.)
