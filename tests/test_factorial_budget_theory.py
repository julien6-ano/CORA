"""Finite checks for the conditional full-factorial sampling argument.

These checks do not prove a sub-Gaussian tail bound or validate a physical
environment. They cover overlap of probes and the regret implication.
"""

from itertools import product
from math import ceil, log, sqrt

import numpy as np
import pytest

from cora.constrained.features import BlockFeatures


def _star(sizes):
    states = tuple(product(*(range(size) for size in sizes)))
    probes = [index for index, state in enumerate(states) if sum(v != 0 for v in state) <= 1]
    probe_index = {states[index]: pos for pos, index in enumerate(probes)}
    weights = np.zeros((len(states), len(probes)), dtype=int)
    for index, state in enumerate(states):
        changes = [g for g, value in enumerate(state) if value != 0]
        for g in changes:
            individual = tuple(value if h == g else 0 for h, value in enumerate(state))
            weights[index, probe_index[individual]] = 1
        weights[index, probe_index[tuple(0 for _ in sizes)]] = -len(changes)
    return states, probes, weights


@pytest.mark.parametrize("sizes", [(2, 2), (2, 3), (2, 2, 2), (3, 2, 2)])
def test_star_weights_reconstruct_every_factorial_contrast(sizes):
    states, probes, weights = _star(sizes)
    features = BlockFeatures(sizes).matrix(states)
    assert len(probes) == 1 + sum(size - 1 for size in sizes)
    np.testing.assert_array_equal(weights @ features[probes], features - features[0])
    for index, state in enumerate(states):
        k = sum(value != 0 for value in state)
        assert weights[index] @ weights[index] == k * (k + 1)
        residual_coeff = np.zeros(len(states), dtype=int)
        residual_coeff[probes] = weights[index]
        residual_coeff[index] -= 1
        residual_coeff[0] += 1
        assert np.abs(residual_coeff).sum() == (2 * k if k >= 2 else 0)


def test_regret_bounds_for_both_sufficient_budgets_on_finite_worlds():
    sizes = (2, 2)
    states, probes, weights = _star(sizes)
    features = BlockFeatures(sizes).matrix(states)
    k_total, groups = len(states), len(sizes)
    eta, sigma, delta, epsilon = .01, .1, .1, .5
    assert epsilon > 4 * groups * eta
    log_term = log(2 * (k_total - 1) / delta)
    star_n = max(1, ceil(8 * sigma**2 * groups * (groups + 1) * log_term
                         / (epsilon - 4 * groups * eta)**2))
    all_n = max(1, ceil(16 * sigma**2 * log_term / epsilon**2))
    noise_factor = sqrt(2 * log_term)
    q_star = np.array([eta * (2 * k if k >= 2 else 0)
                       + noise_factor * sigma * sqrt(k * (k + 1) / star_n)
                       for state in states for k in [sum(v != 0 for v in state)]])
    q_all = np.array([0.] + [noise_factor * sigma * sqrt(2 / all_n)] * (k_total - 1))
    assert 2 * max(q_star) <= epsilon
    assert 2 * max(q_all) <= epsilon
    costs = np.array([0., .05, .1, .2])
    for theta in ([0., .1, .6], [0., -.2, .5], [0., .7, .2]):
        for residual_signs in product((-1., 1.), repeat=k_total):
            values = features @ theta + eta * np.array(residual_signs)
            gains = values - values[0] - costs
            for noise_signs in product((-1., 1.), repeat=len(probes)):
                observed = values[probes] + np.array(noise_signs) * sigma / sqrt(star_n)
                lower = weights @ observed - costs - q_star
                lower[0] = 0.
                chosen = int(np.argmax(lower))
                assert gains[chosen] >= -1e-12
                assert max(gains) - gains[chosen] <= epsilon + 1e-12
            for noise_signs in product((-1., 1.), repeat=k_total):
                observed = values + np.array(noise_signs) * sigma / sqrt(all_n)
                lower = observed - observed[0] - costs - q_all
                lower[0] = 0.
                chosen = int(np.argmax(lower))
                assert gains[chosen] >= -1e-12
                assert max(gains) - gains[chosen] <= epsilon + 1e-12
